//! GPU lowering records the communication it emits for a cooperative thread array (CTA) in a [`CtaSynchronization`].
//! Each thread has an ordered sequence of [`SynchronizationEvent`]s. Each event names the [`InstructionId`] that
//! emitted it. Calls to [`CtaSynchronization::record`] check participation and resolve static selections to physical
//! byte ranges. Aliases must use the same canonical [`ValueId`].
//!
//! [`CtaSynchronization::simulate`] replays one CTA. [`CtaSynchronization::simulate_cluster`] replays a pair. In each
//! round, every thread may execute one local operation. Local barriers match by site, kind and pending group count.
//! Cluster barriers also match the source instruction. A round without progress is a deadlock. The trace records
//! every participating thread in execution order, even for operations recorded once for the whole CTA.
//!
//! Asynchronous work reserves its inputs until completion. Replay checks each access against those reservations and
//! against the history of accesses by other threads. A CTA barrier publishes completed writes and clears their history.
//! Pending copies retain their history so that a later wait alone cannot make them visible to a peer.
//!
//! Replay covers transfers, selected scratch reads, matrix operations and synchronization. Ordinary computation,
//! packing writes and result stores remain lowering obligations. Portable verification and complete transport writes
//! establish initialization. Lowering records both branches in sequence and one iteration of a loop. This requires
//! uniform execution, drained copies at each region exit and publication before storage reuse on every path. A barrier
//! recorded for another branch or a later iteration cannot establish that ordering. A loop that refills its slots with
//! bulk copies also records the first refill, which must not overtake the readers and waits of any thread. If two CTAs
//! share the tiles, this includes the threads of the other CTA.
//!
//! Each thread keeps at most eight committed `cp.async` groups in flight. A wait completes a FIFO prefix for that
//! thread and a CTA barrier publishes the completed writes. The remaining groups retain their reservations across the
//! barrier, so a later wait still requires a barrier for other threads. The simulator checks relative copy offsets and
//! widths. Lowering must also prove the global and shared address spaces and base alignment. Refer to the
//! [NVGPU copy contract](https://mlir.llvm.org/docs/Dialects/NVGPU/#nvgpudevice_async_copy-nvgpudeviceasynccopyop)
//! and the [PTX memory model](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model)
//! for more information.
//!
//! TMA transaction barriers track the copy token and count the exact bytes transferred. A wait acquires the transfers
//! of one generation for the waiting thread. A subsequent CTA barrier publishes that completion to the other threads.
//! Other pending transfers keep their reservations across the CTA barrier. Reuse and invalidation require every thread
//! to have acquired completion. They also require a CTA barrier after the waits of other threads, because the hardware
//! does not order these waits with the thread that changes the barrier. The simulator distinguishes stale generations
//! even when their native parity matches. Lowering checks address spaces, descriptors, swizzles and alignment and emits
//! the TMA proxy fence. A [multicast copy](SynchronizationEvent::MulticastCopy) writes to both CTAs of a cluster and
//! counts toward the barriers of both. Replay requires a cluster barrier between such a copy and every conflicting
//! access of the other CTA.
//!
//! WGMMA requires all 128 threads of one warpgroup to reach the same fence, issue, commit and wait instructions. An
//! ordinary read or write of the accumulator requires a new register fence before the next issue. The asynchronous
//! proxy fence orders shared writes to the packed inputs. A TMA transaction of the same block writes through the same
//! proxy as the matrix instruction, so its inputs need no other fence and only its published completion orders them. A
//! partial wait releases the oldest completed matrix groups. The remaining inputs stay reserved across unrelated copy
//! waits. All matrix work must finish before a CTA barrier. Canonical input owners identify the packed storage.
//! Lowering handles descriptor encoding and accumulation.
//!
//! The first warp allocates and releases tensor memory. The elected thread issues and commits matrix operations. It
//! also waits for them, or all 128 threads of a CTA do. A CTA barrier publishes each allocation, collective store and
//! completed result. Allocation leaves the contents undefined, so accumulation requires a completed overwrite. Every
//! product except a block-scaled sparse one can reserve its left-hand side input in tensor memory until completion.
//! Each completion token must be committed once, and each waiting thread waits on it once. An operation can stay in
//! flight across CTA barriers. Until the first barrier after its wait, no thread can access its destination, unless
//! every thread has waited. Only a thread that waited can overwrite its inputs. A product can accumulate into the
//! destination of an uncommitted one from the same thread, and its commit then covers both. The computation warps can
//! load any other completed allocation. The four computation warps load their own selections. A CTA barrier orders
//! those reads before an overwrite or release. Lowering emits the proxy, load and store fences.
//!
//! `ProductRoles` in `scheduling::roles` names the threads that compute, issue products, hold their sums and copy
//! tiles. Emission reads the same roles to select these threads. With 128 threads, thread zero issues tensor memory
//! products. In a specialized CTA of 192 or 320 threads, thread 128 or 256 issues them and the last warp copies the
//! next tiles. If a warp elects its issuer, these threads represent the elected one in the replay. The 128 threads that
//! hold the sum of a WGMMA product issue it together, even if the CTA also has a copy warp. Each tile stays reserved
//! until its producer waits and the CTA publishes the copy. Reuse also requires a barrier after the last reader,
//! including a product that reads the tile directly. With 256 threads the first 128 run the product ring. The second
//! warpgroup reads the preceding result from one half of the allocation while the next product writes to the other
//! half. CTA replay checks the logical load, which precedes the next product. A separate replay of the deferred store
//! checks when the physical load reads each half.
//!
//! The compiler's private pipeline for dependent products uses per-slot publication between warps. Replay checks
//! physical column ranges and the generation of each handoff for every possible tail of the copy ring.
//!
//! Cluster replay keeps each CTA's storage and pending resources separate. Each cluster barrier follows a local
//! completion barrier. Distributed row copies involve both CTAs between these barriers. The simulator compares byte
//! ranges to detect conflicting accesses to the same physical storage. A tensor instruction recorded in the elected CTA
//! updates both allocation states. Each CTA acquires its own completion and reads its own half of the result rows. The
//! local barrier after that wait is enough for the read, because the commit completes in both CTAs. The next access to
//! the peer's storage still requires a cluster barrier. Shared scale copies initialize both destinations with a single
//! issue in the elected CTA.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::Arc;

use thiserror::Error;

use ryft_core::{
    ArrayAddressing, ArrayReferenceTransform, ArrayReferenceTransformPath, ArraySliceAxis, ArrayType, InstructionId,
    ProgramError, ReferenceAccessMode, ValueId,
};

use crate::kernels::gpu::scheduling::roles::{AccumulatorStorage, ProductRoles};
use crate::kernels::gpu::{MAXIMUM_COPY_GROUPS, TmemSlice, WGMMA_MAXIMUM_STAGES};

/// Maximum cost of a communication replay or of the finite prefixes used to prove a collective loop.
pub(super) const MAXIMUM_EVENTS: usize = 65_536;

/// Invalid communication, unsynchronized access or incomplete CTA progress.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum SynchronizationError {
    #[error("synchronization exceeds the supported {resource} limit {maximum}")]
    Limit { resource: &'static str, maximum: usize },

    #[error("thread {thread} is outside the declared CTA participant range 0..{participants}")]
    Thread { thread: u32, participants: u32 },

    #[error("memory event names unknown storage {} in {}", value.atom(), value.region())]
    Storage { value: ValueId },

    #[error("storage {} in {} has an unsupported static selection", value.atom(), value.region())]
    Selection { value: ValueId },

    #[error(transparent)]
    Geometry(#[from] ProgramError),

    #[error("async copy requires matching contiguous aligned 4-, 8-, or 16-byte selections")]
    CopyAlignment,

    #[error("synchronization does not support `{mode}` memory accesses")]
    AccessMode { mode: ReferenceAccessMode },

    #[error(
        "thread {thread} at {instruction} accesses storage {} in {} before its async copy is waited",
        value.atom(),
        value.region(),
    )]
    PendingAccess { thread: u32, instruction: InstructionId, value: ValueId },

    #[error(
        "threads {first_thread} at {first} and {second_thread} at {second} race on storage {} in {}",
        value.atom(),
        value.region(),
    )]
    Race { value: ValueId, first_thread: u32, first: InstructionId, second_thread: u32, second: InstructionId },

    #[error("barrier deadlock among participants {waiting:?}")]
    Deadlock {
        /// Thread, barrier site and instruction for each blocked participant.
        waiting: Vec<(u32, usize, InstructionId)>,
    },

    #[error("cluster CTAs declare different participant counts ({first} and {second})")]
    ClusterParticipants { first: u32, second: u32 },

    #[error("cluster CTAs declare different storage for {} in {}", value.atom(), value.region())]
    ClusterStorage { value: ValueId },

    #[error("cluster barrier deadlock among participants {waiting:?}")]
    ClusterDeadlock {
        /// Block, thread, barrier site and instruction for each blocked participant.
        waiting: Vec<(u32, u32, usize, InstructionId)>,
    },

    #[error("pair of CTAs at {instruction} {reason}")]
    ClusterBarrier { instruction: InstructionId, reason: &'static str },

    #[error(
        "a cluster barrier does not order the accesses to parameter {} in {}, which can conflict",
        parameter.atom(),
        parameter.region(),
    )]
    GlobalOrder { parameter: ValueId },

    #[error("cluster copy at {instruction} {reason}")]
    ClusterCopy { instruction: InstructionId, reason: &'static str },

    #[error(
        "cluster CTA {first_block} thread {first_thread} and CTA {second_block} thread {second_thread} \
         race on {} in {} at {instruction}",
        value.atom(),
        value.region(),
    )]
    ClusterRace {
        instruction: InstructionId,
        value: ValueId,
        first_block: u32,
        first_thread: u32,
        second_block: u32,
        second_thread: u32,
    },

    #[error("thread {thread} reaches barrier {site} at {instruction} before its async copies are waited")]
    PendingBarrier { instruction: InstructionId, thread: u32, site: usize },

    #[error("barrier at {instruction} {reason}")]
    Barrier { instruction: InstructionId, reason: &'static str },

    #[error("copy at {instruction} {reason}")]
    Copy { instruction: InstructionId, reason: &'static str },

    #[error("warpgroup at {instruction} {reason}")]
    Wgmma { instruction: InstructionId, reason: &'static str },

    #[error("tensor memory resource {} in {} at {instruction} {reason}", value.atom(), value.region())]
    TensorMemory { value: ValueId, instruction: InstructionId, reason: &'static str },

    #[error("transaction barrier {} in {} at {instruction} {reason}", barrier.atom(), barrier.region())]
    TransactionBarrier { barrier: ValueId, instruction: InstructionId, reason: &'static str },

    #[error("transaction barrier deadlock among participants {waiting:?}")]
    TransactionDeadlock {
        /// Thread, barrier owner, generation and instruction for each blocked participant.
        waiting: Vec<(u32, ValueId, u64, InstructionId)>,
    },

    #[error(
        "transaction barrier {} in {} initialized at {instruction} is still in use at exit",
        barrier.atom(),
        barrier.region(),
    )]
    TransactionExit { instruction: InstructionId, barrier: ValueId },

    #[error("thread {thread} exits with {copies} uncompleted async copies starting at {instruction}")]
    PendingExit { instruction: InstructionId, thread: u32, copies: usize },
}

impl SynchronizationError {
    /// Returns the instruction responsible for a replay failure. For a deadlock, this is the first blocked
    /// participant's instruction. Recording errors without an explicit instruction belong to the caller's event.
    pub fn instruction(&self) -> Option<InstructionId> {
        match self {
            Self::Limit { .. }
            | Self::Thread { .. }
            | Self::Storage { .. }
            | Self::Selection { .. }
            | Self::Geometry(_)
            | Self::CopyAlignment
            | Self::AccessMode { .. }
            | Self::ClusterParticipants { .. }
            | Self::ClusterStorage { .. }
            | Self::GlobalOrder { .. } => None,
            Self::Race { second, .. } => Some(*second),
            Self::Deadlock { waiting } => waiting.first().map(|entry| entry.2),
            Self::ClusterDeadlock { waiting } => waiting.first().map(|entry| entry.3),
            Self::TransactionDeadlock { waiting } => waiting.first().map(|entry| entry.3),
            Self::PendingAccess { instruction, .. }
            | Self::ClusterBarrier { instruction, .. }
            | Self::ClusterCopy { instruction, .. }
            | Self::ClusterRace { instruction, .. }
            | Self::PendingBarrier { instruction, .. }
            | Self::Barrier { instruction, .. }
            | Self::Copy { instruction, .. }
            | Self::Wgmma { instruction, .. }
            | Self::TensorMemory { instruction, .. }
            | Self::TransactionBarrier { instruction, .. }
            | Self::TransactionExit { instruction, .. }
            | Self::PendingExit { instruction, .. } => Some(*instruction),
        }
    }
}

/// One communication operation emitted for a particular CTA thread.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SynchronizationEvent {
    /// Read or write through a canonical static transform of a buffer owned by lowering.
    Access {
        /// Canonical owner of the buffer, shared by all aliases.
        value: ValueId,

        /// Static selection of the elements this thread accesses in the buffer.
        transform: ArrayReferenceTransform,

        /// Access to the selected elements, either [`ReferenceAccessMode::Read`] or [`ReferenceAccessMode::Write`].
        mode: ReferenceAccessMode,
    },

    /// One native `cp.async` transfer, pending until its committed group is waited.
    AsyncCopy {
        /// Global buffer owner and aligned, contiguous selection of 4, 8 or 16 bytes to read.
        source: (ValueId, ArrayReferenceTransform),

        /// Shared buffer owner and contiguous selection of the same size, aligned to the transfer width.
        destination: (ValueId, ArrayReferenceTransform),
    },

    /// Commits the issuing thread's preceding uncommitted transfers, including an empty group.
    CommitGroup,

    /// Completes the oldest committed groups, leaving up to seven newer groups outstanding.
    WaitGroup {
        /// Maximum number of committed copy groups this thread may leave pending, from 0 through 7.
        remaining: usize,
    },

    /// Publishes preceding generic shared writes to the asynchronous proxy in every warpgroup thread.
    AsyncProxyFence,

    /// Orders prior accesses to the accumulator registers before asynchronous WGMMA accesses.
    WgmmaFence {
        /// Canonical owner of the accumulator registers covered by the fence.
        accumulator: ValueId,
    },

    /// Issues one collective matrix operation using the canonical inputs and accumulator owner.
    WgmmaIssue {
        /// Canonical owner of the entire accumulator written by the warpgroup.
        accumulator: ValueId,

        /// Buffer owner and static selection of the left-hand side input for this contraction group.
        left: (ValueId, ArrayReferenceTransform),

        /// Buffer owner and static selection of the right-hand side input for this contraction group.
        right: (ValueId, ArrayReferenceTransform),
    },

    /// Commits preceding collectively issued matrix operations as one FIFO group.
    WgmmaCommit,

    /// Completes oldest committed groups until at most `remaining` groups are outstanding.
    WgmmaWait {
        /// Maximum number of committed matrix groups the warpgroup may leave pending, from 0 through 7.
        remaining: usize,
    },

    /// Allocates one canonical tensor memory root collectively in threads 0 through 31.
    AllocateTensorMemory {
        /// Canonical owner of the new allocation, whose contents are initially undefined.
        value: ValueId,
    },

    /// Issues one logical matrix operation and its canonical completion token from the elected thread. Both scale
    /// inputs may read the same allocation. Neither may alias the destination.
    IssueTensorMemory {
        /// Unique completion token used to commit this operation and wait for its result.
        token: ValueId,

        /// Tensor memory allocation that holds the accumulator.
        destination: ValueId,

        /// Buffer owner and static selection of the left-hand side input. Every product except a block-scaled sparse
        /// one can read an initialized tensor memory allocation distinct from the destination.
        left: (ValueId, ArrayReferenceTransform),

        /// Buffer owner and static selection of the right-hand side input.
        right: (ValueId, ArrayReferenceTransform),

        /// Whether the product always adds to the initialized accumulator. A runtime choice counts as `false`
        /// because kernel verification checks its initialization.
        accumulate: bool,

        /// The two scale allocations of a scaled product in input order.
        scales: Option<[ValueId; 2]>,

        /// Allocation that holds the selectors of a sparse product.
        metadata: Option<ValueId>,
    },

    /// Overwrites a shared buffer with a packed input of a product. The elected thread records it for the whole CTA.
    /// The buffer stays reserved until the CTA has published the completion of that product.
    PackTensorInput {
        /// Completion token of the product, which the CTA issues later.
        token: ValueId,

        /// Instruction that owns the buffer and the position among its buffers.
        buffer: (InstructionId, usize),
    },

    /// Copies shared scales or sparse metadata into tensor memory under a canonical completion token.
    CopyTensorMemory {
        /// Unique completion token used to commit this copy and wait for its completion.
        token: ValueId,

        /// Shared buffer owner and static selection of the bytes to read.
        source: (ValueId, ArrayReferenceTransform),

        /// Tensor memory allocation to fill with the selected bytes.
        destination: ValueId,
    },

    /// Issues one two-CTA matrix instruction from CTA zero, retaining each CTA's actual input selections. A cluster
    /// barrier must come directly before. One with [`ClusterOrder::Nothing`] only suffices for a product ring, which
    /// [initializes its barriers](Self::InitializeSignals) before it and whose inputs come from copies that complete
    /// at these barriers.
    IssueTensorMemoryCluster {
        /// Completion token that CTA zero commits once. Both CTAs wait on it.
        token: ValueId,

        /// Canonical owner of the accumulator, with a separate allocation in each CTA.
        destination: ValueId,

        /// Buffer owner and static selection of the left-hand side input for each CTA, indexed by rank. Every product
        /// except a block-scaled sparse one can read each CTA's rows of an initialized tensor memory allocation
        /// distinct from the destination.
        left: [(ValueId, ArrayReferenceTransform); 2],

        /// Buffer owner and static selection of the right-hand side input for each CTA, indexed by CTA rank.
        right: [(ValueId, ArrayReferenceTransform); 2],

        /// Whether the product always adds to each CTA's initialized rows. A runtime choice counts as `false`
        /// because kernel verification checks its initialization.
        accumulate: bool,

        /// The two scale allocations of a scaled product in input order. Each CTA resolves the IDs in its own tensor
        /// memory.
        scales: Option<[ValueId; 2]>,

        /// Allocation that holds the selectors of a sparse product. Each CTA resolves the ID in its own tensor memory.
        metadata: Option<ValueId>,
    },

    /// One elected thread issues the copy. Each CTA reads its own scales or metadata into local tensor memory.
    CopyTensorMemoryCluster {
        /// Completion token that CTA zero commits once. Both CTAs wait on it.
        token: ValueId,

        /// Buffer owner and static selection applied to each CTA's own shared scales or metadata.
        source: (ValueId, ArrayReferenceTransform),

        /// Canonical owner of the tensor memory allocation that receives the scales or metadata in each CTA.
        destination: ValueId,
    },

    /// Multicasts completion of a cluster issue or scale copy to both local hardware barriers.
    CommitTensorMemoryCluster {
        /// Completion token of the matrix operation or scale copy issued on behalf of both CTAs.
        token: ValueId,
    },

    /// Attaches one local issue or scale copy to its hardware barrier exactly once.
    CommitTensorMemory {
        /// Completion token of the matrix operation or scale copy issued by this CTA.
        token: ValueId,
    },

    /// Acquires a committed tensor memory completion before CTA publication, either in the elected thread or in every
    /// thread of a CTA with 128 threads. In the second case, the threads can load the destination without a barrier.
    WaitTensorMemory {
        /// Committed token whose completion this CTA acquires.
        token: ValueId,
    },

    /// Initializes or invalidates a hardware completion barrier. Several operations can share its storage, so the event
    /// names no barrier and concerns every operation that is not published yet. No other thread may wait for one of
    /// them until a CTA barrier has joined all threads. The elected thread knows the order of its own steps, so replay
    /// does not check its later waits. In a cluster, product rings and streams record [`Self::InitializeSignals`] when
    /// they initialize their barriers.
    ResetCompletionBarrier,

    /// Reads this thread's tensor memory selection as part of a uniform load by the four computation warps.
    LoadTensorMemory {
        /// Canonical owner of the tensor memory allocation to read.
        value: ValueId,

        /// Static selection read by this thread. In a cluster the selection must lie within this CTA's rows or cover
        /// all rows of an allocation that a [`Self::CopyTensorMemoryCluster`] writes.
        transform: ArrayReferenceTransform,
    },

    /// The four computation warps overwrite this CTA's rows. A CTA barrier publishes their stores.
    StoreTensorMemory {
        /// Canonical owner of the tensor memory allocation to initialize or overwrite.
        value: ValueId,
    },

    /// Releases a completed allocation collectively in threads 0 through 31.
    ReleaseTensorMemory {
        /// Canonical owner of the tensor memory allocation to release.
        value: ValueId,
    },

    /// Initializes a transaction barrier owned by a canonical copy token. Record the issuing thread only.
    InitializeBarrier {
        /// Copy token that identifies the transaction barrier across all generations.
        barrier: ValueId,

        /// Positive number of arrivals required for each generation to complete.
        arrival_count: u32,
    },

    /// Arrives once and adds the exact expected transfer bytes to the current barrier generation.
    ArriveExpectTransaction {
        /// Copy token identifying the transaction barrier that receives this arrival.
        barrier: ValueId,

        /// Number of bytes this arrival adds to the total expected for the current generation.
        bytes: usize,
    },

    /// Issues a TMA transfer whose completion counts toward the current transaction barrier generation.
    TmaCopy {
        /// Copy token identifying the transaction barrier that tracks the transferred bytes.
        barrier: ValueId,

        /// Global buffer owner and non-empty static selection to read.
        source: (ValueId, ArrayReferenceTransform),

        /// Shared buffer owner and static selection with the same byte count as the source.
        destination: (ValueId, ArrayReferenceTransform),
    },

    /// Issues a TMA transfer that writes the same selection in both CTAs of a cluster. Its completion counts toward the
    /// current generation of the named transaction barrier in each of them.
    MulticastCopy {
        /// Copy token identifying the transaction barrier that tracks the transferred bytes in each CTA.
        barrier: ValueId,

        /// Global buffer owner and non-empty static selection to read.
        source: (ValueId, ArrayReferenceTransform),

        /// Shared buffer owner and static selection with the same byte count as the source.
        destination: (ValueId, ArrayReferenceTransform),
    },

    /// Acquires one completed generation for this thread. Native parity is the low bit of `generation`.
    WaitBarrier {
        /// Copy token identifying the transaction barrier to wait on.
        barrier: ValueId,

        /// Zero-based generation to acquire. The full count distinguishes stale waits with the same parity.
        generation: u64,
    },

    /// Invalidates a completed barrier after completion has been acquired by the declared CTA.
    InvalidateBarrier {
        /// Copy token identifying the transaction barrier to invalidate.
        barrier: ValueId,
    },

    /// CTA rendezvous at a native barrier site, shared by every participating thread.
    Barrier {
        /// Identifier of the barrier site that all threads in this CTA must reach.
        site: usize,
    },

    /// Publishes completed writes while preserving exactly the same number of pending groups per thread.
    PipelineBarrier {
        /// Identifier of the barrier site that all threads in this CTA must reach.
        site: usize,

        /// Exact number of committed copy groups each thread must leave pending, from 1 through 8.
        remaining: usize,
    },

    /// Copies this thread's shared selection from the named peer CTA into local shared storage. Every CTA thread
    /// participates at the same instruction, immediately between cluster publication barriers.
    DistributedCopy {
        /// Rank of the other CTA in the cluster, either 0 or 1.
        source_block: u32,

        /// Shared buffer owner and contiguous selection to read in the peer CTA.
        source: (ValueId, ArrayReferenceTransform),

        /// Shared buffer owner and contiguous selection of the same size to write in this CTA.
        destination: (ValueId, ArrayReferenceTransform),
    },

    /// Rendezvous with the peer CTA after the preceding local completion barrier.
    ClusterBarrier {
        /// Barrier site identifier that must match across both CTAs along with the issuing instruction.
        site: usize,

        /// Memory whose earlier accesses the barrier publishes to the peer.
        order: ClusterOrder,
    },

    /// Allocates tensor memory columns together with the other CTA. The other CTA must be running, which an earlier
    /// cluster barrier proves. [`Self::AllocateTensorMemory`] describes the lifetime of the columns instead.
    AllocateTensorColumns,

    /// Deallocates tensor memory columns together with the other CTA. A cluster barrier must come directly before, so
    /// that the other CTA has finished its accesses.
    DeallocateTensorColumns,

    /// Initializes hardware barriers of this CTA at which the other one arrives. A cluster barrier has to follow
    /// before a [cluster matrix operation](Self::IssueTensorMemoryCluster) or [`Self::SignalPeer`]. The replay of
    /// each protocol checks the arrivals themselves. An explicit cluster operation resets its
    /// [completion barrier](Self::ResetCompletionBarrier) instead, because its inputs still
    /// need a cluster barrier that publishes them.
    InitializeSignals,

    /// Starts a protocol in which the CTAs arrive at the hardware barriers of each other, without recording its steps.
    /// A cluster barrier after the [initialization](Self::InitializeSignals) must come directly before.
    SignalPeer,
}

impl SynchronizationEvent {
    /// Returns the allocation and number of participating threads in a tensor memory collective.
    fn tensor_collective(&self) -> Option<(ValueId, usize)> {
        match self {
            Self::AllocateTensorMemory { value } | Self::ReleaseTensorMemory { value } => Some((*value, 32)),
            Self::LoadTensorMemory { value, .. } | Self::StoreTensorMemory { value } => Some((*value, 128)),
            _ => None,
        }
    }

    /// Whether this event is a cluster barrier that publishes accesses of each CTA to its own shared memory.
    fn publishes_to_peer(&self) -> bool {
        matches!(self, Self::ClusterBarrier { order: ClusterOrder::Shared | ClusterOrder::Global, .. })
    }

    /// Whether this event requires the entire warpgroup to execute one instruction.
    fn is_wgmma(&self) -> bool {
        matches!(
            self,
            Self::AsyncProxyFence
                | Self::WgmmaFence { .. }
                | Self::WgmmaIssue { .. }
                | Self::WgmmaCommit
                | Self::WgmmaWait { .. },
        )
    }
}

/// Memory whose accesses an arrival at cluster scope orders before those that follow the matching wait. The accesses
/// include those of other threads that the arriving thread has joined, but not asynchronous ones that are still
/// running.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ClusterOrder {
    /// No memory. Both blocks only meet, so data needs a fence of its own before the arrival. The initialization of
    /// a barrier includes one.
    Nothing,

    /// Shared memory of the arriving block. The arrival is relaxed and directly follows a release fence for this
    /// memory, which together form a [release pattern]. Both need PTX 8.6 and compute capability 9.0.
    ///
    /// This does not order accesses to global memory or to the shared memory of another block. Accesses to tensor
    /// memory need their own `tcgen05.fence` before the arrival.
    ///
    /// [release pattern]: https://docs.nvidia.com/cuda/parallel-thread-execution/#release-acquire-patterns
    Shared,

    /// Shared and global memory. The arrival has release semantics, which is the default of `mbarrier.arrive` and
    /// `barrier.cluster.arrive`. The arriving thread waits until its earlier stores to global memory have completed,
    /// which can take more than a microsecond.
    Global,
}

/// The communication events for one CTA, excluded from portable kernel identity. Record the actual events of each
/// thread in order. To check storage reuse in a specific loop trace, include each iteration of interest.
#[derive(Clone, Debug)]
pub struct CtaSynchronization {
    /// Declared target CTA membership.
    participants: NonZeroU32,

    /// Canonical types of all global and shared transport buffers.
    storage: HashMap<ValueId, ArrayType>,

    /// Threads that compute, issue products and copy tiles.
    roles: ProductRoles,

    /// Whether the CTAs of a cluster run separate programs and share nothing except multicast copies.
    independent: bool,

    /// Logical columns selected by a load or written by an asynchronous tensor memory instruction. Only the
    /// compiler can narrow these ranges, after checking every possible offset against the allocation.
    tensor_slices: HashMap<InstructionId, TmemSlice>,

    /// Checked operations. Each uniform event has one shared record.
    records: Vec<RecordedEvent>,

    /// Indices of records in execution order for each thread.
    events: Vec<Vec<usize>>,

    /// Replay budget consumed by individual and uniform events.
    cost: usize,

    /// Total recorded event count, bounded before growth.
    event_count: usize,
}

impl CtaSynchronization {
    /// Declares a CTA of at most 1,024 threads with statically addressable storage. The simulator validates relative
    /// byte ranges. Lowering must establish the alignment of each allocation's base address.
    ///
    /// # Errors
    ///
    /// Returns [`SynchronizationError::Limit`] for more than 1,024 participants or [`SynchronizationError::Geometry`]
    /// for an array without valid static addressing.
    pub fn new(participants: NonZeroU32, storage: HashMap<ValueId, ArrayType>) -> Result<Self, SynchronizationError> {
        if participants.get() > 1024 {
            return Err(SynchronizationError::Limit { resource: "participant", maximum: 1024 });
        }

        for r#type in storage.values() {
            ArrayAddressing::new(r#type.clone())?;
        }

        Ok(Self {
            participants,
            storage,
            roles: ProductRoles::shared(AccumulatorStorage::TensorMemory, participants.get()),
            independent: false,
            tensor_slices: HashMap::new(),
            records: vec![],
            cost: 0,
            events: vec![vec![]; participants.get() as usize],
            event_count: 0,
        })
    }

    /// Associates the instruction with the columns selected at its destination or by its load.
    pub(super) fn record_tensor_slice(&mut self, instruction: InstructionId, slice: TmemSlice) {
        self.tensor_slices.insert(instruction, slice);
    }

    /// Replaces the default [`ProductRoles::shared`] before recording events. The roles must cover the same CTA.
    pub(super) fn with_roles(mut self, roles: ProductRoles) -> Self {
        debug_assert_eq!(roles.threads(), self.participants.get());
        self.roles = roles;
        self
    }

    /// Lets each CTA of a cluster keep its own `cp.async` groups pending across barriers. The other CTA never reads
    /// their destinations if it runs a separate program. Cooperating CTAs read each other's storage and have to drain
    /// first.
    pub(super) fn with_independent_programs(mut self, independent: bool) -> Self {
        self.independent = independent;
        self
    }

    /// Returns the declared CTA participant count.
    #[inline]
    pub fn participants(&self) -> NonZeroU32 {
        self.participants
    }

    /// Returns the threads that compute, issue products and copy tiles.
    pub(super) fn roles(&self) -> &ProductRoles {
        &self.roles
    }

    /// Checks that every thread of the CTA reaches a block barrier that only the `active` threads execute.
    ///
    /// The replay records a block barrier for all threads. If a role reaches one that the other threads skip, the GPU
    /// waits forever, so the emission has to call this function for each native barrier.
    pub(super) fn validate_block_barrier(
        &self,
        instruction: InstructionId,
        active: &Range<u32>,
    ) -> Result<(), SynchronizationError> {
        if active.start == 0 && active.end >= self.participants.get() {
            return Ok(());
        }
        Err(SynchronizationError::Barrier { instruction, reason: "requires every thread of the block to reach it" })
    }

    /// Returns whether any thread has communicated since the last CTA barrier.
    pub(super) fn needs_barrier(&self) -> bool {
        self.events.iter().any(|events| {
            events.last().is_some_and(|index| {
                let event = &self.records[*index].operation.1;
                !matches!(event, SynchronizationEvent::Barrier { .. } | SynchronizationEvent::PipelineBarrier { .. })
            })
        })
    }

    /// Records the logical matrix that an issue reads when packing evaluates a view directly. The pack event
    /// separately reserves the shared buffer that holds its elements until the product finishes.
    pub(super) fn describe_matrix_input(&mut self, owner: ValueId, array: &ArrayType) {
        self.storage.entry(owner).or_insert_with(|| array.clone());
    }

    /// Describes the next logical tile in a reserved scale allocation. Recording checks the copy size against this
    /// tile. Replay tracks the same allocation across tiles so changing the shape cannot hide a pending reader.
    pub(super) fn describe_scale(&mut self, owner: ValueId, array: ArrayType) {
        *self.storage.get_mut(&owner).unwrap() = array;
    }

    /// Records the events of earlier `records` again, in the same threads, after applying `edit` to each of them.
    /// Use this to replay another iteration of a loop from the events that its emission has recorded.
    pub(super) fn repeat(
        &mut self,
        records: Range<usize>,
        edit: impl Fn(&mut SynchronizationEvent),
    ) -> Result<(), SynchronizationError> {
        for index in records {
            let (instruction, mut event) = self.records[index].operation.clone();
            edit(&mut event);

            // One record always belongs to consecutive threads.
            let recorded = |thread: &usize| self.events[*thread].binary_search(&index).is_ok();
            let threads = (0..self.events.len()).filter(recorded).collect::<Vec<_>>();
            self.record_threads(threads[0]..threads[0] + threads.len(), instruction, event)?;
        }

        Ok(())
    }

    /// Returns the same events without the cluster barriers, as a lowering that forgets them would record.
    #[cfg(test)]
    pub(super) fn without_cluster_barriers(&self) -> Self {
        let mut synchronization = self.clone();
        for events in &mut synchronization.events {
            events.retain(|&index| {
                !matches!(self.records[index].operation.1, SynchronizationEvent::ClusterBarrier { .. })
            });
        }
        synchronization
    }

    /// Returns the recorded events in order. A uniform event counts once.
    #[cfg(test)]
    pub(super) fn events(&self) -> impl Iterator<Item = &SynchronizationEvent> {
        self.records.iter().map(|record| &record.operation.1)
    }

    /// Returns the number of records so far, which delimits the range of a later [`Self::repeat`].
    pub(super) fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Records one operation for one thread. The CTA budget is 65,536 units. Each selection may span at most 4,096
    /// contiguous ranges. An event costs one unit per range in its most fragmented selection, with a minimum cost of
    /// one unit. Validation failures leave the recording unchanged.
    ///
    /// # Errors
    ///
    /// Returns a [`SynchronizationError`] for an invalid participant, storage selection or event, or when recording
    /// would exceed the budget. [Replay](Self::simulate) checks ordering across events.
    pub fn record(
        &mut self,
        thread: u32,
        instruction: InstructionId,
        event: SynchronizationEvent,
    ) -> Result<(), SynchronizationError> {
        if thread >= self.participants.get() {
            return Err(SynchronizationError::Thread { thread, participants: self.participants.get() });
        }
        self.record_threads(thread as usize..thread as usize + 1, instruction, event)
    }

    /// Records the same event in every participating thread. Ordinary accesses, tensor memory stores and WGMMA events
    /// only involve the computation threads. Commit, wait, barrier, tensor memory store and WGMMA events consume one
    /// budget unit per warp. Ordinary accesses cost one unit per thread because replay checks each reader independently
    /// against the live reservations and access history.
    pub(super) fn record_uniform(
        &mut self,
        instruction: InstructionId,
        event: SynchronizationEvent,
    ) -> Result<(), SynchronizationError> {
        let threads = if event.is_wgmma()
            || matches!(event, SynchronizationEvent::Access { .. } | SynchronizationEvent::StoreTensorMemory { .. })
        {
            let computation = self.roles.computation();
            computation.start as usize..computation.end as usize
        } else {
            0..self.events.len()
        };
        self.record_threads(threads, instruction, event)
    }

    /// Replays the recorded events in deterministic rounds and returns the thread and instruction of each event.
    /// The simulator compares conflicting accesses between barriers regardless of traversal order.
    ///
    /// A copy group wait completes only the issuing thread's copies. A transaction wait acquires its exact generation
    /// once the recorded arrivals and transfer bytes match. A CTA barrier publishes that completion. The simulator
    /// reports a deadlock if no thread can progress. An independent CTA can exit with a transaction barrier
    /// once all threads have acquired its last generation. Reuse and cluster exit still require invalidation.
    ///
    /// # Errors
    ///
    /// Returns a [`SynchronizationError`] for a conflicting access, an invalid synchronization sequence, a
    /// deadlock or unfinished work. Use [`Self::simulate_cluster`] for events involving a second CTA.
    pub fn simulate(&self) -> Result<Vec<(u32, InstructionId)>, SynchronizationError> {
        let mut state = CtaState::new(self);
        while state.trace.len() < self.event_count {
            if !state.step(self, false)? {
                return Err(state.cluster_error(self).unwrap_or_else(|| SynchronizationError::ClusterDeadlock {
                    waiting: state.cluster_waiting(self, 0),
                }));
            }
        }
        state.finish(false)
    }

    /// Replays two CTAs with matching participant counts and storage types. Each CTA owns independent local storage and
    /// resources. Each cluster barrier follows a local barrier in every thread, which requires both CTAs to complete
    /// their own outstanding copies. A tensor memory operation can stay in flight across both barriers and keeps its
    /// inputs and destination reserved. Cluster loads divide a rank-2 tensor memory allocation into equal non-empty
    /// sets of rows. Each CTA reads only its own rows, or all rows of a scale allocation. Either load requires its own
    /// wait and local barrier but no cluster barrier. An elected issue reserves both blocks' inputs as soon as the
    /// cluster barrier completes, before the peer can advance to its next instruction.
    ///
    /// A multicast copy also writes to the other CTA. A cluster barrier must therefore separate it from the
    /// initialization of the other CTA's transaction barrier and from all conflicting accesses there. Another one has
    /// to follow once both CTAs have observed its completion, before either of them ends.
    ///
    /// Cluster barriers also have to precede the first [allocation](SynchronizationEvent::AllocateTensorColumns)
    /// of tensor memory, each [release](SynchronizationEvent::DeallocateTensorColumns) of it and the first
    /// [arrival](SynchronizationEvent::SignalPeer) at new hardware barriers of the other CTA. Every allocation needs
    /// a release and new hardware barriers need an arrival. Otherwise, a lowering that forgets to record one of two
    /// related events would turn off the rules for the other one.
    ///
    /// Replay does not see accesses to global memory that lowering does not record. Lowering must order them.
    ///
    /// # Errors
    ///
    /// In addition to the [single-block checks](Self::simulate), returns a [`SynchronizationError`] if the
    /// participants or storage disagree, a collective fails to rendezvous or an access violates CTA ownership.
    pub fn simulate_cluster(&self, peer: &Self) -> Result<Vec<(u32, u32, InstructionId)>, SynchronizationError> {
        if self.participants != peer.participants {
            return Err(SynchronizationError::ClusterParticipants {
                first: self.participants.get(),
                second: peer.participants.get(),
            });
        }

        if let Some(value) = self
            .storage
            .keys()
            .chain(peer.storage.keys())
            .filter(|value| self.storage.get(value) != peer.storage.get(value))
            .min()
        {
            return Err(SynchronizationError::ClusterStorage { value: *value });
        }

        let ctas = [self, peer];
        let mut states = [CtaState::new(self), CtaState::new(peer)];
        let mut trace = Vec::with_capacity(self.event_count + peer.event_count);

        loop {
            let mut progressed = false;
            for (block, (synchronization, state)) in ctas.iter().zip(&mut states).enumerate() {
                if state.trace.len() < synchronization.event_count {
                    let previous = state.trace.len();
                    progressed |= state.step(synchronization, true)?;
                    trace.extend(
                        state.trace[previous..]
                            .iter()
                            .map(|(thread, instruction)| (block as u32, *thread, *instruction)),
                    );
                }
            }

            if states
                .iter()
                .zip(ctas)
                .all(|(state, synchronization)| state.trace.len() == synchronization.event_count)
            {
                for state in states {
                    let multicast = state.multicasts.first().map(|(_, instruction)| *instruction);
                    for (instruction, reason) in [
                        (multicast, "can exit while a multicast copy is still running"),
                        (state.tensor_columns.last().copied(), "never releases the tensor memory that it allocates"),
                        (state.signals, "initializes hardware barriers that the other CTA never signals"),
                    ] {
                        if let Some(instruction) = instruction {
                            return Err(SynchronizationError::ClusterBarrier { instruction, reason });
                        }
                    }

                    state.finish(true)?;
                }

                return Ok(trace);
            }

            if let Some((instruction, event)) = self.event(0, states[0].positions[0])
                && let Some((value, participants)) = event.tensor_collective()
                && states.iter().zip(ctas).all(|(state, synchronization)| {
                    state.is_uniform(synchronization, *instruction, event, 0..participants)
                })
            {
                // Each CTA can hold all rows of an allocation that a cluster copy writes, i.e., of scales. The copy
                // records the complete source even if each CTA holds only its own rows, so replay cannot tell the two
                // layouts apart. The first CTA records all cluster copies.
                let replicated = matches!(event, SynchronizationEvent::LoadTensorMemory { .. })
                    && self.records.iter().any(|record| {
                        matches!(
                            record.operation.1,
                            SynchronizationEvent::CopyTensorMemoryCluster { destination, .. } if destination == value
                        )
                    });

                for (block, (state, synchronization)) in states.iter_mut().zip(ctas).enumerate() {
                    if matches!(event, SynchronizationEvent::LoadTensorMemory { .. }) {
                        let dimensions = synchronization.storage[&value].static_shape().unwrap();
                        let rows = match dimensions.dimensions() {
                            [rows, _] if *rows > 0 && rows.is_multiple_of(2) => rows / 2,
                            _ => {
                                return Err(SynchronizationError::TensorMemory {
                                    value,
                                    instruction: *instruction,
                                    reason: "cluster loads require a rank-2 array with a positive even row count",
                                });
                            }
                        };

                        for (thread, position) in state.positions.iter().take(participants).enumerate() {
                            let (_, SynchronizationEvent::LoadTensorMemory { transform, .. }) =
                                synchronization.event(thread, *position).unwrap()
                            else {
                                unreachable!()
                            };

                            let axes = ArrayReferenceTransformPath::root()
                                .with_transform(transform.clone())
                                .root_slice_axes(&synchronization.storage[&value])
                                .unwrap();
                            if !(replicated && axes[0].size() == 2 * rows)
                                && (axes[0].start() < block * rows
                                    || axes[0].start() + axes[0].size() > (block + 1) * rows)
                            {
                                return Err(SynchronizationError::TensorMemory {
                                    value,
                                    instruction: *instruction,
                                    reason: "load exceeds this CTA's allocated tensor memory rows",
                                });
                            }
                        }
                    }

                    state.tensor_collective(value, *instruction, event)?;

                    for thread in 0..participants {
                        state.positions[thread] += 1;
                        state.trace.push((thread as u32, *instruction));
                        trace.push((block as u32, thread as u32, *instruction));
                    }
                }

                progressed = true;
            }

            let waiting = states
                .iter()
                .zip(ctas)
                .enumerate()
                .flat_map(|(block, (state, synchronization))| state.cluster_waiting(synchronization, block as u32))
                .collect::<Vec<_>>();
            let participant_count = self.participants.get() as usize + peer.participants.get() as usize;
            if waiting.len() == participant_count
                && waiting
                    .iter()
                    .all(|(_, _, site, instruction)| (*site, *instruction) == (waiting[0].2, waiting[0].3))
            {
                if waiting.iter().any(|(block, thread, _, _)| {
                    let position = states[*block as usize].positions[*thread as usize];
                    position == 0
                        || !matches!(
                            ctas[*block as usize].event(*thread as usize, position - 1).unwrap().1,
                            SynchronizationEvent::Barrier { .. } | SynchronizationEvent::PipelineBarrier { .. },
                        )
                }) {
                    return Err(SynchronizationError::ClusterDeadlock { waiting });
                }

                let mut publishes = true;
                for (block, thread, _, instruction) in &waiting {
                    let state = &mut states[*block as usize];
                    let (_, event) =
                        ctas[*block as usize].event(*thread as usize, state.positions[*thread as usize]).unwrap();
                    publishes &= event.publishes_to_peer();
                    state.positions[*thread as usize] += 1;
                    state.trace.push((*thread, *instruction));
                    trace.push((*block, *thread, *instruction));
                }

                // Both CTAs have now observed the completion of every multicast copy that none of them still expects.
                let expects = |barrier| states.iter().any(|state| state.active_generation(barrier).is_some());
                let pending = states.each_ref().map(|state| {
                    let pending = state.multicasts.iter().filter(|(barrier, _)| expects(*barrier));
                    pending.copied().collect::<Vec<_>>()
                });

                for (state, pending) in states.iter_mut().zip(pending) {
                    state.multicasts = pending;
                    state.joined = true;
                    if publishes {
                        state.published.clear();
                    }

                    for barrier in state.transactions.values_mut() {
                        barrier.cluster_published = true;
                    }
                }

                progressed = true;
            }

            // Reserve both CTAs' inputs before the peer can execute a conflicting access or pass its local completion
            // barrier.
            progressed |= self.step_cluster_issue(&mut states, &mut trace)?;
            progressed |= self.step_distributed_copy(peer, &mut states, &mut trace)?;
            progressed |= self.step_multicast_copies(peer, &mut states, &mut trace)?;

            if !progressed {
                for (state, synchronization) in states.iter().zip(ctas) {
                    if let Some(error) = state.cluster_error(synchronization) {
                        return Err(error);
                    }
                }

                return Err(SynchronizationError::ClusterDeadlock { waiting });
            }
        }
    }

    /// Records the event in the participating threads after checking all event-local requirements.
    fn record_threads(
        &mut self,
        threads: Range<usize>,
        instruction: InstructionId,
        event: SynchronizationEvent,
    ) -> Result<(), SynchronizationError> {
        let mut cost = match event {
            SynchronizationEvent::CommitGroup
            | SynchronizationEvent::WaitGroup { .. }
            | SynchronizationEvent::StoreTensorMemory { .. }
            | SynchronizationEvent::Barrier { .. }
            | SynchronizationEvent::PipelineBarrier { .. }
            | SynchronizationEvent::ClusterBarrier { .. } => threads.len().div_ceil(32),
            _ if event.is_wgmma() => threads.len().div_ceil(32),
            _ => threads.len(),
        };

        let participants = self.participants.get();
        let computation = self.roles.computation();
        let computes = computation.start as usize <= threads.start && threads.end <= computation.end as usize;

        // A block of one warpgroup can hold the sums of either family. Larger blocks only hold those of their roles.
        let supports = |accumulator| participants == 128 || self.roles.accumulator() == accumulator;
        let supports_tensor_memory =
            (participants == 128 || self.roles.limits_computation()) && supports(AccumulatorStorage::TensorMemory);
        let supports_wgmma = computes && computation.len() == 128 && supports(AccumulatorStorage::Registers);
        let last_thread = threads.end as u32 - 1;
        let mut accesses = vec![];
        match &event {
            SynchronizationEvent::WaitGroup { remaining } if *remaining >= MAXIMUM_COPY_GROUPS => {
                return Err(SynchronizationError::Copy { instruction, reason: "wait group count must be in [0, 7]" });
            }
            SynchronizationEvent::PipelineBarrier { remaining, .. }
                if !(1..=MAXIMUM_COPY_GROUPS).contains(remaining) =>
            {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "requires between one and eight outstanding copy groups",
                });
            }
            event if event.is_wgmma() && !supports_wgmma => {
                return Err(SynchronizationError::Wgmma {
                    instruction,
                    reason: "requires exactly one complete 128-thread warpgroup",
                });
            }
            SynchronizationEvent::WgmmaWait { remaining } if *remaining >= WGMMA_MAXIMUM_STAGES => {
                return Err(SynchronizationError::Wgmma { instruction, reason: "wait group count must be in [0, 7]" });
            }
            SynchronizationEvent::WgmmaFence { accumulator } if !self.storage.contains_key(accumulator) => {
                return Err(SynchronizationError::Storage { value: *accumulator });
            }
            SynchronizationEvent::WgmmaIssue { accumulator, left, right } => {
                // The issue writes the entire accumulator, including every range of a strided layout.
                let r#type =
                    self.storage.get(accumulator).ok_or(SynchronizationError::Storage { value: *accumulator })?;
                let shape = r#type.static_shape().unwrap();
                let axes = shape.dimensions().iter().map(|extent| ArraySliceAxis::new(0, *extent, 1)).collect();
                accesses = vec![
                    self.resolve_access(left.0, &left.1, false)?,
                    self.resolve_access(right.0, &right.1, false)?,
                    self.resolve_access(*accumulator, &ArrayReferenceTransform::Slice { axes }, true)?,
                ];
            }
            SynchronizationEvent::AllocateTensorMemory { value }
            | SynchronizationEvent::ReleaseTensorMemory { value }
            | SynchronizationEvent::StoreTensorMemory { value }
            | SynchronizationEvent::LoadTensorMemory { value, .. } => {
                if !supports_tensor_memory || !computes {
                    return Err(SynchronizationError::TensorMemory {
                        value: *value,
                        instruction,
                        reason: "requires a computation warp in a 128-thread or specialized CTA",
                    });
                }

                if !self.storage.contains_key(value) {
                    return Err(SynchronizationError::Storage { value: *value });
                }

                if matches!(
                    &event,
                    SynchronizationEvent::AllocateTensorMemory { .. }
                        | SynchronizationEvent::ReleaseTensorMemory { .. },
                ) && last_thread >= 32
                {
                    return Err(SynchronizationError::TensorMemory {
                        value: *value,
                        instruction,
                        reason: "allocation and release require the first warp",
                    });
                }

                if let SynchronizationEvent::LoadTensorMemory { transform, .. } = &event {
                    // Charge the range count for this thread. Replay checks the full column selection at the load.
                    cost = cost.max(self.resolve_access(*value, transform, false)?.ranges.len());
                }
            }
            SynchronizationEvent::WaitTensorMemory { .. } if participants == 128 && threads.len() == 128 => {
                // Every thread can also wait for the completion itself.
            }
            SynchronizationEvent::IssueTensorMemory { token, .. }
            | SynchronizationEvent::IssueTensorMemoryCluster { token, .. }
            | SynchronizationEvent::CopyTensorMemory { token, .. }
            | SynchronizationEvent::CopyTensorMemoryCluster { token, .. }
            | SynchronizationEvent::CommitTensorMemory { token }
            | SynchronizationEvent::CommitTensorMemoryCluster { token }
            | SynchronizationEvent::WaitTensorMemory { token }
            | SynchronizationEvent::PackTensorInput { token, .. }
                if !supports_tensor_memory || threads != self.issuers() =>
            {
                return Err(SynchronizationError::TensorMemory {
                    value: *token,
                    instruction,
                    reason: "issue, commit, and wait require the elected CTA thread",
                });
            }
            SynchronizationEvent::IssueTensorMemory { destination, scales, metadata, .. }
            | SynchronizationEvent::IssueTensorMemoryCluster { destination, scales, metadata, .. } => {
                if !self.storage.contains_key(destination) {
                    return Err(SynchronizationError::Storage { value: *destination });
                }

                let scales =
                    scales.iter().flatten().map(|value| (value, "scale storage aliases the matrix accumulator"));
                let metadata = metadata.iter().map(|value| (value, "sparse metadata aliases the matrix accumulator"));
                for (value, reason) in scales.chain(metadata) {
                    if !self.storage.contains_key(value) {
                        return Err(SynchronizationError::Storage { value: *value });
                    }

                    if value == destination {
                        return Err(SynchronizationError::TensorMemory { value: *destination, instruction, reason });
                    }
                }

                match &event {
                    SynchronizationEvent::IssueTensorMemory { left, right, .. } => {
                        accesses = vec![
                            self.resolve_access(left.0, &left.1, false)?,
                            self.resolve_access(right.0, &right.1, false)?,
                        ];
                    }
                    SynchronizationEvent::IssueTensorMemoryCluster { left, right, .. } => {
                        for (left, right) in left.iter().zip(right) {
                            accesses.push(self.resolve_access(left.0, &left.1, false)?);
                            accesses.push(self.resolve_access(right.0, &right.1, false)?);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            SynchronizationEvent::CopyTensorMemory { token, source, destination }
            | SynchronizationEvent::CopyTensorMemoryCluster { token, source, destination } => {
                let source = self.resolve_access(source.0, &source.1, false)?;
                let destination =
                    self.storage.get(destination).ok_or(SynchronizationError::Storage { value: *destination })?;

                // A runtime index can move the copy, but its byte count is still the size of one selection.
                let mut selected = destination.clone();
                if let Some(slice) = self.tensor_slices.get(&instruction) {
                    let rows = destination.dimension(0).value().unwrap();
                    selected = selected.with_shape([rows, usize::from(slice.columns())]);
                }

                let size = ArrayAddressing::new(selected)?.logical_byte_len();
                if size == 0 || source.ranges.iter().map(Range::len).sum::<usize>() != size {
                    return Err(SynchronizationError::TensorMemory {
                        value: *token,
                        instruction,
                        reason: "copy requires matching non-empty logical byte counts",
                    });
                }

                accesses.push(source);
            }
            SynchronizationEvent::Access { value, transform, mode } => {
                if !matches!(mode, ReferenceAccessMode::Read | ReferenceAccessMode::Write) {
                    return Err(SynchronizationError::AccessMode { mode: *mode });
                }

                if !computes {
                    return Err(SynchronizationError::Copy {
                        instruction,
                        reason: "ordinary tile accesses require a computation warp",
                    });
                }

                accesses.push(self.resolve_access(*value, transform, *mode == ReferenceAccessMode::Write)?);
            }
            SynchronizationEvent::AsyncCopy { source, destination } => {
                let copies = self.roles.copies();
                if self.roles.limits_computation()
                    && (threads.start < copies.start as usize || threads.end > copies.end as usize)
                {
                    return Err(SynchronizationError::Copy {
                        instruction,
                        reason: "asynchronous copies require the last warp of a specialized CTA",
                    });
                }

                let source = self.resolve_access(source.0, &source.1, false)?;
                let destination = self.resolve_access(destination.0, &destination.1, true)?;
                if source.ranges.len() != 1 || destination.ranges.len() != 1 {
                    return Err(SynchronizationError::CopyAlignment);
                }

                accesses = vec![source, destination];
                let source = &accesses[0].ranges[0];
                let destination = &accesses[1].ranges[0];
                let width = source.len();
                if !matches!(width, 4 | 8 | 16)
                    || width != destination.len()
                    || source.start % width != 0
                    || destination.start % width != 0
                {
                    return Err(SynchronizationError::CopyAlignment);
                }
            }
            SynchronizationEvent::InitializeBarrier { barrier, arrival_count } if *arrival_count == 0 => {
                return Err(SynchronizationError::TransactionBarrier {
                    barrier: *barrier,
                    instruction,
                    reason: "requires a positive arrival count",
                });
            }
            SynchronizationEvent::TmaCopy { barrier, source, destination }
            | SynchronizationEvent::MulticastCopy { barrier, source, destination } => {
                let source = self.resolve_access(source.0, &source.1, false)?;
                let destination = self.resolve_access(destination.0, &destination.1, true)?;
                let source_bytes = source.ranges.iter().map(Range::len).sum::<usize>();
                let destination_bytes = destination.ranges.iter().map(Range::len).sum::<usize>();
                if source_bytes == 0 || source_bytes != destination_bytes {
                    return Err(SynchronizationError::TransactionBarrier {
                        barrier: *barrier,
                        instruction,
                        reason: "requires matching non-empty transfer selections",
                    });
                }
                accesses = vec![source, destination];
            }
            SynchronizationEvent::DistributedCopy { source_block, source, destination } => {
                if *source_block > 1 {
                    return Err(SynchronizationError::ClusterCopy {
                        instruction,
                        reason: "requires the other CTA as its source",
                    });
                }

                let source = self.resolve_access(source.0, &source.1, false)?;
                let destination = self.resolve_access(destination.0, &destination.1, true)?;

                // A thread without elements to copy still takes part in the exchange.
                if source.ranges.len() > 1 || destination.ranges.len() > 1 {
                    return Err(SynchronizationError::ClusterCopy {
                        instruction,
                        reason: "requires contiguous source and destination selections",
                    });
                }

                if source.ranges.first().map(Range::len) != destination.ranges.first().map(Range::len) {
                    return Err(SynchronizationError::ClusterCopy {
                        instruction,
                        reason: "requires matching source and destination byte counts",
                    });
                }

                // Equal offsets in different CTAs refer to independent storage.
                accesses = vec![source, destination];
            }
            _ => {}
        }

        if matches!(
            event,
            SynchronizationEvent::AsyncCopy { .. }
                | SynchronizationEvent::TmaCopy { .. }
                | SynchronizationEvent::MulticastCopy { .. }
        ) && let [source, destination] = &accesses[..]
            && source.overlaps(destination)
        {
            return Err(SynchronizationError::Copy {
                instruction,
                reason: "requires disjoint source and destination selections",
            });
        }

        // Each record retains its ranges across barriers. Bound that storage as well as the work to replay it.
        let cost = accesses.iter().fold(cost, |cost, access| cost.max(access.ranges.len()));
        if self.cost + cost > MAXIMUM_EVENTS {
            return Err(SynchronizationError::Limit { resource: "event", maximum: MAXIMUM_EVENTS });
        }

        self.cost += cost;
        self.event_count += threads.len();

        for events in &mut self.events[threads] {
            events.push(self.records.len());
        }

        self.records.push(RecordedEvent { operation: (instruction, event), accesses });

        Ok(())
    }

    /// Applies a matrix issue, scale copy or commit from the elected thread to the resources of both CTAs.
    fn step_cluster_issue<'o>(
        &'o self,
        states: &mut [CtaState<'o>; 2],
        trace: &mut Vec<(u32, u32, InstructionId)>,
    ) -> Result<bool, SynchronizationError> {
        let position = states[0].positions[0];
        let Some((instruction, event)) = self.event(0, position) else {
            return Ok(false);
        };

        match event {
            SynchronizationEvent::CommitTensorMemoryCluster { token } => {
                for state in states.iter_mut() {
                    state.commit_tensor(*token, *instruction, true)?;
                }
            }
            SynchronizationEvent::IssueTensorMemoryCluster { token, .. }
            | SynchronizationEvent::CopyTensorMemoryCluster { token, .. } => {
                let source_record = &self.records[self.events[0][position]];
                if position == 0
                    || !matches!(self.event(0, position - 1).unwrap().1, SynchronizationEvent::ClusterBarrier { .. })
                {
                    return Err(SynchronizationError::TensorMemory {
                        value: *token,
                        instruction: *instruction,
                        reason: "collective issue requires a preceding cluster publication barrier",
                    });
                }

                // Only the copies of a product ring publish their data at barriers of their own.
                if !self.event(0, position - 1).unwrap().1.publishes_to_peer()
                    && !self.initializes_signals(0, position - 1)
                {
                    return Err(SynchronizationError::TensorMemory {
                        value: *token,
                        instruction: *instruction,
                        reason: "collective issue requires a cluster barrier that publishes its inputs",
                    });
                }

                if let SynchronizationEvent::IssueTensorMemoryCluster { left, .. } = event
                    && left.iter().any(|(value, _)| states[0].tensor_roots.contains(value))
                {
                    // A single tensor memory address names the two CTAs' respective groups of 128 rows.
                    for (rank, (value, transform)) in left.iter().enumerate() {
                        let axes = ArrayReferenceTransformPath::root()
                            .with_transform(transform.clone())
                            .root_slice_axes(&self.storage[value])
                            .unwrap();
                        if *value != left[0].0 || axes.len() != 2 || axes[0] != ArraySliceAxis::new(rank * 128, 128, 1)
                        {
                            return Err(SynchronizationError::TensorMemory {
                                value: *value,
                                instruction: *instruction,
                                reason: "cluster product requires each CTA's rows of the same tensor memory input",
                            });
                        }
                    }
                }

                for (block, state) in states.iter_mut().enumerate() {
                    state.issue_tensor(0, Some(block), source_record)?;
                    state.signals = None;
                }
            }
            _ => return Ok(false),
        }

        states[0].positions[0] += 1;
        states[0].trace.push((0, *instruction));
        trace.push((0, 0, *instruction));

        Ok(true)
    }

    /// Checks all peer reads and local writes before advancing the two CTAs together.
    fn step_distributed_copy(
        &self,
        peer: &Self,
        states: &mut [CtaState<'_>; 2],
        trace: &mut Vec<(u32, u32, InstructionId)>,
    ) -> Result<bool, SynchronizationError> {
        let ctas = [self, peer];
        let copies = states
            .iter()
            .zip(ctas)
            .enumerate()
            .flat_map(|(block, (state, synchronization))| {
                state.positions.iter().enumerate().filter_map(move |(thread, position)| {
                    let (instruction, event @ SynchronizationEvent::DistributedCopy { .. }) =
                        synchronization.event(thread, *position)?
                    else {
                        return None;
                    };
                    Some((block, thread, *instruction, event))
                })
            })
            .collect::<Vec<_>>();
        if copies.len() == 2 * self.participants.get() as usize {
            let instruction = copies[0].2;
            let mut accesses = Vec::new();
            for (block, thread, other_instruction, event) in &copies {
                let position = states[*block].positions[*thread];
                let synchronization = ctas[*block];
                if *other_instruction != instruction
                    || position == 0
                    || !synchronization.event(*thread, position - 1).unwrap().1.publishes_to_peer()
                    || !matches!(
                        synchronization.event(*thread, position + 1),
                        Some((_, SynchronizationEvent::Barrier { .. })),
                    )
                    || !matches!(
                        synchronization.event(*thread, position + 2),
                        Some((_, SynchronizationEvent::ClusterBarrier { .. })),
                    )
                {
                    return Err(SynchronizationError::ClusterCopy {
                        instruction,
                        reason: "requires uniform participation between cluster publication barriers",
                    });
                }

                // The copy accesses the shared memory of the other CTA, which the lighter order does not cover.
                let after = synchronization.event(*thread, position + 2);
                if !matches!(after, Some((_, SynchronizationEvent::ClusterBarrier { order: ClusterOrder::Global, .. })))
                {
                    return Err(SynchronizationError::ClusterCopy {
                        instruction,
                        reason: "requires a cluster barrier that orders the shared memory of the other CTA",
                    });
                }

                let SynchronizationEvent::DistributedCopy { source_block, .. } = event else { unreachable!() };

                if *source_block as usize != 1 - *block {
                    return Err(SynchronizationError::ClusterCopy {
                        instruction,
                        reason: "requires the other CTA as its source",
                    });
                }

                let record = &synchronization.records[synchronization.events[*thread][position]];
                let [source_access, destination_access] = record.accesses.as_slice() else { unreachable!() };
                for (storage_block, access) in [(*source_block, source_access), (*block as u32, destination_access)] {
                    let owner = &mut states[storage_block as usize];
                    owner.invalidate_fences(access, instruction, false)?;

                    // The preceding local barrier published only the transactions and tensor memory operations that the
                    // storage owner waited on.
                    owner.validate_reservations(*thread, access, instruction)?;

                    if owner.transactions.iter().any(|(barrier, state)| {
                        !state.invalidated
                            && !owner.acquired.contains_key(&(*barrier, state.generation))
                            && state.copies.iter().any(|copy| access.conflicts_with(copy))
                    }) {
                        return Err(SynchronizationError::ClusterCopy {
                            instruction,
                            reason: "accesses an unpublished transaction",
                        });
                    }

                    for (other_storage, other_block, other_thread, other_access) in &accesses {
                        if *other_storage == storage_block
                            && access.overlaps(other_access)
                            && (access.writes || other_access.writes)
                        {
                            return Err(SynchronizationError::ClusterRace {
                                instruction,
                                value: access.value,
                                first_block: *other_block,
                                first_thread: *other_thread,
                                second_block: *block as u32,
                                second_thread: *thread as u32,
                            });
                        }
                    }

                    accesses.push((storage_block, *block as u32, *thread as u32, access.clone()));
                }
            }

            for (block, thread, instruction, _) in copies {
                states[block].positions[thread] += 1;
                states[block].trace.push((thread as u32, instruction));
                trace.push((block as u32, thread as u32, instruction));
            }

            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Issues each multicast copy once both CTAs expect its bytes and records its accesses in both of them.
    fn step_multicast_copies(
        &self,
        peer: &Self,
        states: &mut [CtaState<'_>; 2],
        trace: &mut Vec<(u32, u32, InstructionId)>,
    ) -> Result<bool, SynchronizationError> {
        let mut progressed = false;
        for (block, synchronization) in [self, peer].into_iter().enumerate() {
            for thread in 0..synchronization.events.len() {
                let position = states[block].positions[thread];
                let Some((instruction, SynchronizationEvent::MulticastCopy { barrier, .. })) =
                    synchronization.event(thread, position)
                else {
                    continue;
                };

                let [Some(first), Some(second)] = states.each_ref().map(|state| state.active_generation(*barrier))
                else {
                    continue;
                };

                let record = &synchronization.records[synchronization.events[thread][position]];
                let other = &states[1 - block];
                if !other.transactions[barrier].cluster_published {
                    return Err(SynchronizationError::TransactionBarrier {
                        barrier: *barrier,
                        instruction: *instruction,
                        reason: "initialization is not published to the other CTA",
                    });
                }

                // A block barrier of the other CTA orders its accesses only within that CTA.
                let accesses = other.history.iter().map(|(thread, _, access, _)| (*thread, access));
                let accesses = accesses.chain(other.published.iter().map(|(thread, access)| (*thread, access)));
                for (other_thread, access) in accesses {
                    if access.overlaps(&record.accesses[1]) {
                        return Err(SynchronizationError::ClusterRace {
                            instruction: *instruction,
                            value: access.value,
                            first_block: 1 - block as u32,
                            first_thread: other_thread,
                            second_block: block as u32,
                            second_thread: thread as u32,
                        });
                    }
                }

                for (state, generation) in states.iter_mut().zip([first, second]) {
                    let completion = Completion::Transaction(*barrier, generation);
                    state.record_accesses(thread, *instruction, &record.accesses, Some(completion))?;
                }

                states[1 - block].proxy_fenced = false;
                states[block].multicasts.push((*barrier, *instruction));
                states[block].positions[thread] += 1;
                states[block].trace.push((thread as u32, *instruction));
                trace.push((block as u32, thread as u32, *instruction));

                progressed = true;
            }
        }

        Ok(progressed)
    }

    /// Returns whether `thread` initializes hardware barriers between the cluster barrier at `position` and the one
    /// before it.
    fn initializes_signals(&self, thread: usize, position: usize) -> bool {
        self.events[thread][..position]
            .iter()
            .rev()
            .map(|&index| &self.records[index].operation.1)
            .take_while(|event| !matches!(event, SynchronizationEvent::ClusterBarrier { .. }))
            .any(|event| matches!(event, SynchronizationEvent::InitializeSignals))
    }

    /// Returns the indices of the threads that issue, commit and wait for a tensor memory operation.
    fn issuers(&self) -> Range<usize> {
        let issuers = self.roles.issuers();
        issuers.start as usize..issuers.end as usize
    }

    /// Looks up the operation at the given thread's current position.
    fn event(&self, thread: usize, position: usize) -> Option<&(InstructionId, SynchronizationEvent)> {
        self.events[thread].get(position).map(|index| &self.records[*index].operation)
    }

    /// Resolves a static transform to physical byte ranges of the canonical storage owner.
    fn resolve_access(
        &self,
        value: ValueId,
        transform: &ArrayReferenceTransform,
        writes: bool,
    ) -> Result<Access, SynchronizationError> {
        const MAXIMUM_SELECTION_RANGES: usize = 4096;

        let r#type = self.storage.get(&value).ok_or(SynchronizationError::Storage { value })?;
        let path = ArrayReferenceTransformPath::root().with_transform(transform.clone());
        let Some(axes) = path.root_slice_axes(r#type) else {
            return Err(SynchronizationError::Selection { value });
        };

        // A mapped matrix input can reserve an entire dense parameter. Coalesce its complete trailing axes
        // before computing byte offsets so recording scales with the number of contiguous ranges.
        let addressing = ArrayAddressing::new(r#type.clone())?;
        let ranges = if addressing.is_dense_row_major() {
            let width = addressing.element_byte_width();
            addressing
                .logical_element_ranges(&axes)?
                .take(MAXIMUM_SELECTION_RANGES + 1)
                .map(|range| range.start * width..range.end * width)
                .collect::<Vec<_>>()
        } else {
            addressing.ranges(&axes)?.take(MAXIMUM_SELECTION_RANGES + 1).map(|range| range.bytes()).collect()
        };

        if ranges.len() > MAXIMUM_SELECTION_RANGES {
            return Err(SynchronizationError::Limit { resource: "selection range", maximum: MAXIMUM_SELECTION_RANGES });
        }

        Ok(Access { value, ranges: ranges.into(), writes })
    }
}

/// A validated instruction and its physical accesses, resolved once before replay.
#[derive(Clone, Debug)]
struct RecordedEvent {
    /// Instruction and event participating in collective equality checks.
    operation: (InstructionId, SynchronizationEvent),

    /// Source selections followed by the destination, if any. A cluster issue holds a pair of inputs for each
    /// CTA in rank order. Tensor memory allocations are reserved by identity.
    accesses: Vec<Access>,
}

/// One canonical tensor memory allocation and its publication and initialization state.
#[derive(Clone, Debug)]
struct TensorMemory {
    /// Instruction that allocated this storage.
    allocation: InstructionId,

    /// Whether the allocation and any subsequent store have crossed a CTA barrier.
    published: bool,

    /// Whether a store or completed asynchronous write initialized its contents.
    initialized: bool,

    /// Columns of a matrix result awaiting publication to the CTA.
    pending: Option<Range<usize>>,

    /// Whether any warp may still be reading this allocation.
    loaded: bool,

    /// Whether the allocating warp has released this allocation.
    released: bool,
}

impl TensorMemory {
    /// Checks whether the allocation is available for a read, an overwrite or release.
    fn validate_access(
        &self,
        value: ValueId,
        instruction: InstructionId,
        read: Option<Range<usize>>,
    ) -> Result<(), SynchronizationError> {
        if self.released {
            return Err(SynchronizationError::TensorMemory { value, instruction, reason: "is released" });
        }

        if !self.published {
            return Err(SynchronizationError::TensorMemory {
                value,
                instruction,
                reason: "allocation is not published to the CTA",
            });
        }

        if let Some(write) = &self.pending
            && read.as_ref().is_none_or(|read| read.start < write.end && write.start < read.end)
        {
            return Err(SynchronizationError::TensorMemory {
                value,
                instruction,
                reason: "matrix completion is not published to the CTA",
            });
        }

        if read.is_some() && !self.initialized {
            return Err(SynchronizationError::TensorMemory {
                value,
                instruction,
                reason: "is loaded before initialization",
            });
        }

        if self.loaded && read.is_none() {
            return Err(SynchronizationError::TensorMemory {
                value,
                instruction,
                reason: "requires a CTA barrier after loading tensor memory",
            });
        }

        Ok(())
    }
}

/// A tensor memory operation tied to one canonical completion token.
#[derive(Clone, Debug)]
struct TensorOperation<'o> {
    /// Instruction that created the reservation.
    instruction: InstructionId,

    /// Canonical destination allocation.
    destination: ValueId,

    /// Input selections borrowed from the recorded issue, preceded by those of earlier products that share its commit.
    /// A tensor memory input reserves its entire allocation.
    sources: Vec<&'o Access>,

    /// Scale allocations, each reserved as a whole.
    scales: Option<[ValueId; 2]>,

    /// Sparse metadata allocation, reserved as a whole.
    metadata: Option<ValueId>,

    /// Progress of the waiting threads and the CTA through the completion protocol.
    completion: TensorCompletion,

    /// Threads that have acquired the completion.
    waited: Vec<usize>,
}

impl TensorOperation<'_> {
    /// Returns whether this operation prevents an overwrite or release of the allocation.
    fn reserves(&self, value: ValueId) -> bool {
        self.completion != TensorCompletion::Published
            && (self.scales.iter().flatten().chain(&self.metadata).any(|&input| input == value)
                || self.sources.iter().any(|source| source.value == value))
    }

    /// Only a thread that has waited itself observes the completion before CTA publication.
    fn visible_to(&self, thread: usize) -> bool {
        self.completion == TensorCompletion::Published || self.waited.contains(&thread)
    }
}

/// Each tensor operation advances once through commit, wait and publication.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TensorCompletion {
    /// The commit must cover the same CTAs as the issue.
    Issued { cluster: bool },

    /// The elected thread attached the issue to its completion barrier.
    Committed,

    /// At least one thread acquired completion.
    Waited,

    /// All threads crossed the CTA barrier after completion.
    Published,
}

/// Resumable communication state for one CTA, shared by standalone and clustered replay.
#[derive(Clone, Debug)]
struct CtaState<'o> {
    /// Next recorded event in each thread.
    positions: Vec<usize>,

    /// Uncommitted copies for each thread.
    uncommitted: Vec<Vec<PendingCopy>>,

    /// Committed copy groups for each thread.
    groups: Vec<Vec<Vec<PendingCopy>>>,

    /// Monotonic group generation per thread, including committed empty groups.
    committed: Vec<usize>,

    /// Accesses since the relevant synchronization boundary.
    history: Vec<(u32, InstructionId, Access, Option<Completion>)>,

    /// Accesses that left the history since the last cluster barrier that publishes them. They are ordered within this
    /// CTA but not with the accesses of the other one. Only the replay of a cluster reads and clears them.
    published: Vec<(u32, Access)>,

    /// Matrix issues not yet committed.
    wgmma_uncommitted: Vec<PendingWgmma<'o>>,

    /// FIFO matrix groups and their completion generations.
    wgmma_groups: Vec<(u64, Vec<PendingWgmma<'o>>)>,

    /// Generation assigned to the next matrix group.
    wgmma_group: u64,

    /// Accumulators whose register dependencies are fenced.
    wgmma_fenced: BTreeSet<ValueId>,

    /// Whether a proxy fence orders preceding shared writes.
    proxy_fenced: bool,

    /// Whether this CTA has met the other one at a cluster barrier.
    joined: bool,

    /// Transaction barrier and instruction of each multicast copy that this CTA issued, until both CTAs have observed
    /// its completion and met at a cluster barrier.
    multicasts: Vec<(ValueId, InstructionId)>,

    /// Instructions of the tensor memory allocations that this CTA has not released.
    tensor_columns: Vec<InstructionId>,

    /// Instruction that initialized hardware barriers which the other CTA has not used since.
    signals: Option<InstructionId>,

    /// Canonical tensor memory roots, including allocations that have not yet executed.
    tensor_roots: BTreeSet<ValueId>,

    /// Column ranges established by the compiler for the CTA's explicit tensor memory accesses.
    tensor_slices: &'o HashMap<InstructionId, TmemSlice>,

    /// Canonical tensor memory allocation states.
    tensor_memory: BTreeMap<ValueId, TensorMemory>,

    /// Canonical tensor memory completion tokens.
    tensor_operations: BTreeMap<ValueId, TensorOperation<'o>>,

    /// Product that last filled each shared buffer with a packed input.
    packed_inputs: BTreeMap<(InstructionId, usize), ValueId>,

    /// Whether a hardware completion barrier has been [reset](SynchronizationEvent::ResetCompletionBarrier) since
    /// the last CTA barrier. Until the next one, only the elected thread can wait for one safely.
    completion_barrier_reset: bool,

    /// Transaction barrier generations and reservations.
    transactions: BTreeMap<ValueId, TransactionBarrier>,

    /// Threads that acquired each transaction generation.
    acquired: BTreeMap<(ValueId, u64), Vec<bool>>,

    /// Executed communication events in deterministic order.
    trace: Vec<(u32, InstructionId)>,
}

impl<'o> CtaState<'o> {
    /// Creates empty communication state for a checked CTA trace.
    fn new(synchronization: &'o CtaSynchronization) -> Self {
        // Thread zero participates in every allocation. Other warps can reach an access before that rendezvous.
        let tensor_roots = synchronization.events[0]
            .iter()
            .filter_map(|&index| match synchronization.records[index].operation.1 {
                SynchronizationEvent::AllocateTensorMemory { value } => Some(value),
                _ => None,
            })
            .collect();
        let count = synchronization.participants.get() as usize;
        Self {
            positions: vec![0; count],
            uncommitted: vec![vec![]; count],
            groups: vec![vec![]; count],
            committed: vec![0; count],
            history: Vec::new(),
            published: Vec::new(),
            wgmma_uncommitted: Vec::new(),
            wgmma_groups: Vec::new(),
            wgmma_group: 0,
            wgmma_fenced: BTreeSet::new(),
            proxy_fenced: false,
            joined: false,
            multicasts: Vec::new(),
            tensor_columns: Vec::new(),
            signals: None,
            tensor_roots,
            tensor_slices: &synchronization.tensor_slices,
            tensor_memory: BTreeMap::new(),
            tensor_operations: BTreeMap::new(),
            packed_inputs: BTreeMap::new(),
            completion_barrier_reset: false,
            transactions: BTreeMap::new(),
            acquired: BTreeMap::new(),
            trace: Vec::with_capacity(synchronization.event_count),
        }
    }

    /// Advances one deterministic round while preserving every pending resource and access history.
    fn step(&mut self, synchronization: &'o CtaSynchronization, clustered: bool) -> Result<bool, SynchronizationError> {
        let count = synchronization.participants.get() as usize;
        let mut progressed = false;
        for (thread, events) in synchronization.events.iter().enumerate() {
            let Self {
                positions,
                uncommitted,
                groups,
                committed,
                tensor_memory,
                tensor_operations,
                packed_inputs,
                completion_barrier_reset,
                transactions,
                acquired,
                ..
            } = self;
            let Some(index) = events.get(positions[thread]) else {
                continue;
            };
            let record = &synchronization.records[*index];
            let (instruction, ref event) = record.operation;
            match event {
                SynchronizationEvent::Barrier { .. }
                | SynchronizationEvent::PipelineBarrier { .. }
                | SynchronizationEvent::ClusterBarrier { .. }
                | SynchronizationEvent::DistributedCopy { .. }
                | SynchronizationEvent::MulticastCopy { .. }
                | SynchronizationEvent::IssueTensorMemoryCluster { .. }
                | SynchronizationEvent::CopyTensorMemoryCluster { .. }
                | SynchronizationEvent::CommitTensorMemoryCluster { .. }
                | SynchronizationEvent::AsyncProxyFence
                | SynchronizationEvent::WgmmaFence { .. }
                | SynchronizationEvent::WgmmaIssue { .. }
                | SynchronizationEvent::WgmmaCommit
                | SynchronizationEvent::WgmmaWait { .. }
                | SynchronizationEvent::AllocateTensorMemory { .. }
                | SynchronizationEvent::ReleaseTensorMemory { .. }
                | SynchronizationEvent::StoreTensorMemory { .. }
                | SynchronizationEvent::LoadTensorMemory { .. } => continue,
                SynchronizationEvent::IssueTensorMemory { .. } | SynchronizationEvent::CopyTensorMemory { .. } => {
                    self.issue_tensor(thread, None, record)?;
                }
                SynchronizationEvent::CommitTensorMemory { token } => self.commit_tensor(*token, instruction, false)?,
                SynchronizationEvent::WaitTensorMemory { token } => {
                    // A peer or another thread may reach its wait before the elected thread has issued or committed
                    // the operation.
                    let elected = synchronization.issuers().contains(&thread);
                    let Some(operation) = tensor_operations.get_mut(token) else {
                        if clustered || !elected {
                            continue;
                        }

                        return Err(SynchronizationError::TensorMemory {
                            value: *token,
                            instruction,
                            reason: "is not issued",
                        });
                    };

                    match operation.completion {
                        TensorCompletion::Issued { cluster } if cluster || !elected => continue,
                        TensorCompletion::Issued { .. } => {
                            return Err(SynchronizationError::TensorMemory {
                                value: *token,
                                instruction,
                                reason: "is waited before commit",
                            });
                        }
                        TensorCompletion::Committed | TensorCompletion::Waited
                            if !operation.waited.contains(&thread) =>
                        {
                            if *completion_barrier_reset && !elected {
                                return Err(SynchronizationError::TensorMemory {
                                    value: *token,
                                    instruction,
                                    reason: "is waited after its completion barrier changed",
                                });
                            }

                            operation.completion = TensorCompletion::Waited;
                            operation.waited.push(thread);
                        }
                        _ => {
                            return Err(SynchronizationError::TensorMemory {
                                value: *token,
                                instruction,
                                reason: "is waited more than once",
                            });
                        }
                    }

                    let memory = tensor_memory.get_mut(&operation.destination).unwrap();
                    memory.initialized = true;
                    if operation.waited.len() == positions.len() {
                        memory.pending = None;
                    }
                }
                SynchronizationEvent::PackTensorInput { token, buffer } => {
                    // A product that is not issued yet needs the previous contents as much as one that still runs.
                    if let Some(previous) = packed_inputs.insert(*buffer, *token)
                        && !tensor_operations
                            .get(&previous)
                            .is_some_and(|operation| operation.completion == TensorCompletion::Published)
                    {
                        return Err(SynchronizationError::TensorMemory {
                            value: previous,
                            instruction,
                            reason: "packed input is overwritten before its product completes",
                        });
                    }
                }
                SynchronizationEvent::ResetCompletionBarrier => {
                    // The hardware does not order this thread and the waits of the others until the next CTA barrier.
                    // Reject both a wait that replay has already seen and one that it reaches later.
                    if let Some((token, _)) = tensor_operations.iter().find(|(_, operation)| {
                        operation.completion == TensorCompletion::Waited
                            && operation.waited.iter().any(|&waiter| waiter != thread)
                    }) {
                        return Err(SynchronizationError::TensorMemory {
                            value: *token,
                            instruction,
                            reason: "completion barrier changes while other threads can wait",
                        });
                    }

                    *completion_barrier_reset = true;
                }
                SynchronizationEvent::InitializeBarrier { barrier, arrival_count } => {
                    if transactions.contains_key(barrier) {
                        return Err(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "is initialized more than once",
                        });
                    }

                    transactions.insert(
                        *barrier,
                        TransactionBarrier {
                            instruction,
                            initialized_by: thread as u32,
                            initialization_published: false,
                            cluster_published: false,
                            arrival_count: *arrival_count,
                            generation: 0,
                            arrivals: 0,
                            expected_bytes: 0,
                            transferred_bytes: 0,
                            copies: vec![],
                            waiters: vec![],
                            invalidated: false,
                        },
                    );
                }
                SynchronizationEvent::ArriveExpectTransaction { barrier, bytes } => {
                    let state = TransactionBarrier::lookup(transactions, *barrier, thread, instruction)?;
                    if let Some(observers) = acquired.get(&(*barrier, state.generation)) {
                        if !observers.iter().all(|observed| *observed) {
                            return Err(SynchronizationError::TransactionBarrier {
                                barrier: *barrier,
                                instruction,
                                reason: "is reused before completion is published",
                            });
                        }

                        if state.waits_elsewhere(thread) {
                            return Err(SynchronizationError::TransactionBarrier {
                                barrier: *barrier,
                                instruction,
                                reason: "is reused while another thread can still wait on it",
                            });
                        }

                        state.generation =
                            state.generation.checked_add(1).ok_or(SynchronizationError::TransactionBarrier {
                                barrier: *barrier,
                                instruction,
                                reason: "generation overflows",
                            })?;
                        state.arrivals = 0;
                        state.expected_bytes = 0;
                        state.transferred_bytes = 0;
                        state.copies.clear();
                    }

                    if state.arrivals == state.arrival_count {
                        return Err(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "has too many arrivals",
                        });
                    }

                    state.arrivals += 1;
                    state.expected_bytes =
                        state.expected_bytes.checked_add(*bytes).ok_or(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "expected byte count overflows",
                        })?;
                }
                SynchronizationEvent::TmaCopy { barrier, .. } => {
                    TransactionBarrier::lookup(transactions, *barrier, thread, instruction)?;
                    let generation =
                        self.active_generation(*barrier).ok_or(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "transfer is outside an active arrival phase",
                        })?;
                    let completion = Completion::Transaction(*barrier, generation);
                    self.record_accesses(thread, instruction, &record.accesses, Some(completion))?;
                }
                SynchronizationEvent::WaitBarrier { barrier, generation } => {
                    let state = TransactionBarrier::lookup(transactions, *barrier, thread, instruction)?;
                    if *generation != state.generation {
                        return Err(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "wait names a stale or unissued generation",
                        });
                    }

                    if state.arrivals != state.arrival_count || state.transferred_bytes != state.expected_bytes {
                        continue;
                    }

                    acquired.entry((*barrier, *generation)).or_insert_with(|| vec![false; count])[thread] = true;
                    state.waiters.push(thread);
                }
                SynchronizationEvent::InvalidateBarrier { barrier } => {
                    let state = TransactionBarrier::lookup(transactions, *barrier, thread, instruction)?;
                    if state.arrivals != 0
                        && acquired
                            .get(&(*barrier, state.generation))
                            .is_none_or(|observers| !observers.iter().all(|observed| *observed))
                    {
                        return Err(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "is invalidated before completion is published",
                        });
                    }

                    if state.waits_elsewhere(thread) {
                        return Err(SynchronizationError::TransactionBarrier {
                            barrier: *barrier,
                            instruction,
                            reason: "is invalidated while another thread can still wait on it",
                        });
                    }

                    state.invalidated = true;
                }
                SynchronizationEvent::AllocateTensorColumns => {
                    if clustered && !self.joined {
                        return Err(SynchronizationError::ClusterBarrier {
                            instruction,
                            reason: "allocates tensor memory before a cluster barrier",
                        });
                    }

                    self.tensor_columns.push(instruction);
                }
                SynchronizationEvent::DeallocateTensorColumns => {
                    // The logical releases of the same columns can lie between the barrier and the native instruction.
                    let previous = events[..positions[thread]]
                        .iter()
                        .map(|index| &synchronization.records[*index].operation.1)
                        .rfind(|event| !matches!(event, SynchronizationEvent::ReleaseTensorMemory { .. }));
                    if clustered && !matches!(previous, Some(SynchronizationEvent::ClusterBarrier { .. })) {
                        return Err(SynchronizationError::ClusterBarrier {
                            instruction,
                            reason: "releases tensor memory without a cluster barrier directly before",
                        });
                    }

                    if clustered && self.tensor_columns.pop().is_none() {
                        return Err(SynchronizationError::ClusterBarrier {
                            instruction,
                            reason: "releases tensor memory that it has not allocated",
                        });
                    }
                }
                SynchronizationEvent::InitializeSignals => self.signals = Some(instruction),
                SynchronizationEvent::SignalPeer => {
                    let previous = positions[thread].checked_sub(1);
                    let previous = previous.and_then(|position| synchronization.event(thread, position));
                    if clustered && !matches!(previous, Some((_, SynchronizationEvent::ClusterBarrier { .. }))) {
                        return Err(SynchronizationError::ClusterBarrier {
                            instruction,
                            reason: "signals the other CTA without a cluster barrier directly before",
                        });
                    }

                    if clustered && !synchronization.initializes_signals(thread, positions[thread] - 1) {
                        return Err(SynchronizationError::ClusterBarrier {
                            instruction,
                            reason: "signals the other CTA before its hardware barriers are initialized",
                        });
                    }

                    self.signals = None;
                }
                SynchronizationEvent::CommitGroup => {
                    if groups[thread].len() == MAXIMUM_COPY_GROUPS {
                        return Err(SynchronizationError::Copy {
                            instruction,
                            reason: "exceeds eight outstanding committed copy groups",
                        });
                    }
                    groups[thread].push(std::mem::take(&mut uncommitted[thread]));
                    committed[thread] += 1;
                }
                SynchronizationEvent::WaitGroup { remaining } => {
                    let completed = groups[thread].len().saturating_sub(*remaining);
                    groups[thread].drain(..completed);
                }
                SynchronizationEvent::Access { .. } => {
                    self.record_accesses(thread, instruction, &record.accesses, None)?;
                }
                SynchronizationEvent::AsyncCopy { .. } => {
                    let completion = Completion::Copy(committed[thread]);
                    self.record_accesses(thread, instruction, &record.accesses, Some(completion))?;
                }
            }

            self.positions[thread] += 1;
            self.trace.push((thread as u32, instruction));
            progressed = true;
        }

        progressed |= self.step_wgmma(synchronization)?;

        if !clustered
            && let Some((instruction, event)) = synchronization.event(0, self.positions[0])
            && let Some((value, participants)) = event.tensor_collective()
            && self.is_uniform(synchronization, *instruction, event, 0..participants)
        {
            self.tensor_collective(value, *instruction, event)?;
            for (thread, position) in self.positions.iter_mut().enumerate().take(participants) {
                *position += 1;
                self.trace.push((thread as u32, *instruction));
            }
            progressed = true;
        }

        self.publish(synchronization, clustered, progressed)
    }

    /// Returns the generation of a transaction barrier that expects transfers, or `None` before its first arrival and
    /// after its completion has been acquired.
    fn active_generation(&self, barrier: ValueId) -> Option<u64> {
        let state = self.transactions.get(&barrier)?;
        (state.arrivals != 0 && !state.invalidated && !self.acquired.contains_key(&(barrier, state.generation)))
            .then_some(state.generation)
    }

    /// A load can precede a pending write's completion only if their columns are disjoint at every possible offset.
    /// Events without a compiler-checked slice cover the whole allocation.
    fn tensor_columns(&self, instruction: InstructionId) -> Range<usize> {
        let Some(slice) = self.tensor_slices.get(&instruction) else { return 0..usize::MAX };
        let start = usize::from(slice.start());
        let shift = slice.index().map_or(0, |(stride, count)| usize::from(stride) * usize::from(count - 1));
        start..start + shift + usize::from(slice.columns())
    }

    /// Applies the storage transition after the native allocation, load, store or release participants rendezvous.
    fn tensor_collective(
        &mut self,
        value: ValueId,
        instruction: InstructionId,
        event: &SynchronizationEvent,
    ) -> Result<(), SynchronizationError> {
        if matches!(event, SynchronizationEvent::AllocateTensorMemory { .. }) {
            if self.tensor_memory.contains_key(&value) {
                return Err(SynchronizationError::TensorMemory {
                    value,
                    instruction,
                    reason: "is allocated more than once",
                });
            }

            self.tensor_memory.insert(
                value,
                TensorMemory {
                    allocation: instruction,
                    published: false,
                    initialized: false,
                    pending: None,
                    loaded: false,
                    released: false,
                },
            );
        } else {
            let loading = matches!(event, SynchronizationEvent::LoadTensorMemory { .. });
            let read = loading.then(|| self.tensor_columns(instruction));
            let memory = self.tensor_memory.get_mut(&value).ok_or(SynchronizationError::TensorMemory {
                value,
                instruction,
                reason: "is not allocated",
            })?;

            memory.validate_access(value, instruction, read)?;

            if loading {
                // A native load synchronizes each warp separately. Only a CTA barrier orders the last reader in every
                // warp before the first warp releases the allocation or an elected thread reuses it.
                memory.loaded = true;
            } else {
                if self.tensor_operations.values().any(|operation| operation.reserves(value)) {
                    return Err(SynchronizationError::TensorMemory {
                        value,
                        instruction,
                        reason: "input is reserved by unfinished matrix work",
                    });
                }

                if matches!(event, SynchronizationEvent::StoreTensorMemory { .. }) {
                    memory.initialized = true;
                    memory.published = false;
                } else {
                    memory.released = true;
                }
            }
        }

        Ok(())
    }

    /// Applies one CTA's actual storage effects of a local or collective native tensor instruction.
    fn issue_tensor(
        &mut self,
        issuer: usize,
        block: Option<usize>,
        record: &'o RecordedEvent,
    ) -> Result<(), SynchronizationError> {
        let (instruction, ref event) = record.operation;
        let (token, destination, accumulate, scales, metadata) = match event {
            SynchronizationEvent::IssueTensorMemory { token, destination, accumulate, scales, metadata, .. }
            | SynchronizationEvent::IssueTensorMemoryCluster {
                token, destination, accumulate, scales, metadata, ..
            } => (token, destination, *accumulate, *scales, *metadata),
            SynchronizationEvent::CopyTensorMemory { token, destination, .. }
            | SynchronizationEvent::CopyTensorMemoryCluster { token, destination, .. } => {
                (token, destination, false, None, None)
            }
            _ => unreachable!(),
        };

        // The hardware runs two products of one thread and shape in order, even if the second one reads what the first
        // one writes. The commit covers both, so the second token takes over all reservations of the first one, which
        // can no longer be committed or waited for. Lowering checks that the shapes match. A copy has only one source.
        let columns = self.tensor_columns(instruction);
        let mut reserved = Vec::new();
        if accumulate
            && block.is_none()
            && scales.is_none()
            && metadata.is_none()
            && let Some(first) = self.tensor_operations.iter().find_map(|(first, operation)| {
                (operation.completion == TensorCompletion::Issued { cluster: false }
                    && operation.destination == *destination
                    && operation.sources.len() > 1
                    && operation.scales.is_none()
                    && operation.metadata.is_none())
                .then_some(*first)
            })
            && let Some(memory) = self.tensor_memory.get_mut(destination)
            && memory.pending.as_ref() == Some(&columns)
        {
            memory.pending = None;
            memory.initialized = true;
            reserved = self.tensor_operations.remove(&first).unwrap().sources;

            for (_, _, _, completion) in &mut self.history {
                if *completion == Some(Completion::Tensor(first)) {
                    *completion = Some(Completion::Tensor(*token));
                }
            }

            for owner in self.packed_inputs.values_mut().filter(|owner| **owner == first) {
                *owner = *token;
            }
        }

        let memory = self.tensor_memory.get(destination).ok_or(SynchronizationError::TensorMemory {
            value: *destination,
            instruction,
            reason: "is not allocated",
        })?;

        memory.validate_access(*destination, instruction, None)?;

        if accumulate && !memory.initialized {
            return Err(SynchronizationError::TensorMemory {
                value: *destination,
                instruction,
                reason: "accumulates before initialization",
            });
        }

        if self.tensor_operations.contains_key(token) {
            return Err(SynchronizationError::TensorMemory {
                value: *token,
                instruction,
                reason: "completion token is reused",
            });
        }

        if self.tensor_operations.values().any(|operation| operation.reserves(*destination)) {
            return Err(SynchronizationError::TensorMemory {
                value: *destination,
                instruction,
                reason: "input is reserved by unfinished matrix work",
            });
        }

        let sources = match (event, block) {
            (SynchronizationEvent::IssueTensorMemoryCluster { .. }, Some(rank)) => {
                &record.accesses[2 * rank..2 * rank + 2]
            }
            _ => record.accesses.as_slice(),
        };

        // Keep both inputs reserved until completion. Only shared storage participates in the byte-range history.
        let shared = if let [left, _] = sources
            && (scales.is_none() || metadata.is_none())
            && left.value != *destination
            && self.tensor_roots.contains(&left.value)
        {
            let memory = self.tensor_memory.get(&left.value).ok_or(SynchronizationError::TensorMemory {
                value: left.value,
                instruction,
                reason: "is not allocated",
            })?;
            memory.validate_access(left.value, instruction, Some(0..usize::MAX))?;
            &sources[1..]
        } else {
            sources
        };

        if shared.iter().any(|source| self.tensor_roots.contains(&source.value)) {
            return Err(SynchronizationError::TensorMemory {
                value: *destination,
                instruction,
                reason: "matrix inputs require shared transport storage",
            });
        }

        let scale_inputs = scales
            .iter()
            .flatten()
            .map(|value| (value, "scale is not allocated", "scale initialization is not published to the CTA"));
        let metadata_input = metadata
            .iter()
            .map(|value| (value, "sparse metadata is not allocated", "sparse metadata is not published to the CTA"));
        for (value, unallocated, unpublished) in scale_inputs.chain(metadata_input) {
            let memory = self.tensor_memory.get(value).ok_or(SynchronizationError::TensorMemory {
                value: *destination,
                instruction,
                reason: unallocated,
            })?;
            if memory.released || !memory.published || !memory.initialized || memory.pending.is_some() {
                return Err(SynchronizationError::TensorMemory {
                    value: *destination,
                    instruction,
                    reason: unpublished,
                });
            }
        }

        reserved.extend(sources);
        self.tensor_memory.get_mut(destination).unwrap().pending = Some(columns);
        self.tensor_operations.insert(
            *token,
            TensorOperation {
                instruction,
                destination: *destination,
                sources: reserved,
                scales,
                metadata,
                completion: TensorCompletion::Issued { cluster: block.is_some() },
                waited: vec![],
            },
        );

        self.record_accesses(issuer, instruction, shared, Some(Completion::Tensor(*token)))
    }

    /// Attaches an issued completion token to its native barrier exactly once.
    fn commit_tensor(
        &mut self,
        token: ValueId,
        instruction: InstructionId,
        cluster: bool,
    ) -> Result<(), SynchronizationError> {
        let operation = self.tensor_operations.get_mut(&token).ok_or(SynchronizationError::TensorMemory {
            value: token,
            instruction,
            reason: "is not issued",
        })?;

        let TensorCompletion::Issued { cluster: issued } = operation.completion else {
            return Err(SynchronizationError::TensorMemory {
                value: token,
                instruction,
                reason: "is committed more than once",
            });
        };

        if cluster != issued {
            return Err(SynchronizationError::TensorMemory {
                value: token,
                instruction,
                reason: "commit scope differs from the issued operation",
            });
        }

        operation.completion = TensorCompletion::Committed;

        Ok(())
    }

    /// Executes a warpgroup instruction only when the full warpgroup agrees on its inputs.
    fn step_wgmma(&mut self, synchronization: &'o CtaSynchronization) -> Result<bool, SynchronizationError> {
        // The registers of these threads hold the accumulator, so only they issue the product and wait for it.
        let computation = synchronization.roles.computation();
        let computation = computation.start as usize..computation.end as usize;
        let first = computation.start;
        if let Some(&(instruction, ref event)) = synchronization.event(first, self.positions[first])
            && event.is_wgmma()
            && self.is_uniform(synchronization, instruction, event, computation.clone())
        {
            match event {
                SynchronizationEvent::AsyncProxyFence => self.proxy_fenced = true,
                SynchronizationEvent::WgmmaFence { accumulator } => {
                    if self
                        .wgmma_uncommitted
                        .iter()
                        .chain(self.wgmma_groups.iter().flat_map(|(_, operations)| operations))
                        .any(|pending| pending.destination.value == *accumulator)
                    {
                        return Err(SynchronizationError::Wgmma {
                            instruction,
                            reason: "fences accumulator registers before matrix completion",
                        });
                    }
                    self.wgmma_fenced.insert(*accumulator);
                }
                SynchronizationEvent::WgmmaIssue { accumulator, .. } => {
                    if !self.proxy_fenced {
                        return Err(SynchronizationError::Wgmma {
                            instruction,
                            reason: "requires a shared asynchronous proxy fence before issue",
                        });
                    }

                    if !self.wgmma_fenced.contains(accumulator) {
                        return Err(SynchronizationError::Wgmma {
                            instruction,
                            reason: "requires an accumulator register fence before issue",
                        });
                    }

                    let record = &synchronization.records[synchronization.events[first][self.positions[first]]];
                    let [left, right, destination] = record.accesses.as_slice() else { unreachable!() };
                    if left.overlaps(destination) || right.overlaps(destination) {
                        return Err(SynchronizationError::Wgmma {
                            instruction,
                            reason: "input aliases the matrix accumulator",
                        });
                    }

                    for access in &record.accesses {
                        access.validate_storage(&self.tensor_roots, instruction)?;
                        for copy in self.uncommitted.iter().flatten().chain(self.groups.iter().flatten().flatten()) {
                            if access.conflicts_with(copy) {
                                return Err(SynchronizationError::Wgmma {
                                    instruction,
                                    reason: "matrix issue accesses an unfinished asynchronous copy",
                                });
                            }
                        }

                        for (barrier, state) in self.transactions.iter() {
                            if !state.invalidated
                                && self.acquired.get(&(*barrier, state.generation)).is_none_or(|observers| {
                                    !observers[computation.clone()].iter().all(|observed| *observed)
                                })
                                && state.copies.iter().any(|copy| access.conflicts_with(copy))
                            {
                                return Err(SynchronizationError::Wgmma {
                                    instruction,
                                    reason: "matrix issue accesses an unpublished transaction",
                                });
                            }
                        }

                        for pending in self
                            .wgmma_uncommitted
                            .iter()
                            .chain(self.wgmma_groups.iter().flat_map(|(_, operations)| operations))
                        {
                            if !access.writes && access.overlaps(pending.destination)
                                || access.writes && pending.sources.iter().any(|source| access.overlaps(source))
                            {
                                return Err(SynchronizationError::Wgmma {
                                    instruction,
                                    reason: "matrix issue accesses a reserved input",
                                });
                            }
                        }

                        for (_, _, previous, completion) in self.history.iter() {
                            if !matches!(completion, Some(Completion::Wgmma(_)))
                                && (access.writes || previous.writes)
                                && access.overlaps(previous)
                            {
                                return Err(SynchronizationError::Wgmma {
                                    instruction,
                                    reason: "matrix inputs lack a separating CTA barrier",
                                });
                            }
                        }
                    }

                    self.history.extend(
                        record.accesses.iter().cloned().map(|access| {
                            (first as u32, instruction, access, Some(Completion::Wgmma(self.wgmma_group)))
                        }),
                    );

                    self.wgmma_uncommitted.push(PendingWgmma { instruction, sources: [left, right], destination });
                }
                SynchronizationEvent::WgmmaCommit => {
                    if self.wgmma_groups.len() == WGMMA_MAXIMUM_STAGES {
                        return Err(SynchronizationError::Wgmma {
                            instruction,
                            reason: "exceeds eight outstanding committed matrix groups",
                        });
                    }
                    self.wgmma_groups.push((self.wgmma_group, std::mem::take(&mut self.wgmma_uncommitted)));
                    self.wgmma_group += 1;
                }
                SynchronizationEvent::WgmmaWait { remaining } => {
                    let completed = self.wgmma_groups.len().saturating_sub(*remaining);
                    for (group, _) in self.wgmma_groups.drain(..completed) {
                        let accesses = self
                            .history
                            .extract_if(.., |(_, _, _, completion)| *completion == Some(Completion::Wgmma(group)));
                        self.published.extend(accesses.map(|(thread, _, access, _)| (thread, access)));
                    }
                }
                _ => unreachable!(),
            }

            for thread in computation {
                self.positions[thread] += 1;
                self.trace.push((thread as u32, instruction));
            }

            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Checks participation without requiring each thread's tensor load to select the same rows.
    fn is_uniform(
        &self,
        synchronization: &CtaSynchronization,
        instruction: InstructionId,
        event: &SynchronizationEvent,
        mut participants: Range<usize>,
    ) -> bool {
        participants.all(|thread| {
            synchronization.event(thread, self.positions[thread]).is_some_and(|(other_instruction, other)| {
                instruction == *other_instruction
                    && match (event, other) {
                        (
                            SynchronizationEvent::LoadTensorMemory { value, .. },
                            SynchronizationEvent::LoadTensorMemory { value: other, .. },
                        ) => value == other,
                        _ => event == other,
                    }
            })
        })
    }

    /// Publishes completed work once all threads reach the same barrier. Returns whether this round made progress.
    fn publish(
        &mut self,
        synchronization: &CtaSynchronization,
        clustered: bool,
        mut progressed: bool,
    ) -> Result<bool, SynchronizationError> {
        let Self {
            positions,
            uncommitted,
            groups,
            committed,
            history,
            published,
            wgmma_uncommitted,
            wgmma_groups,
            tensor_memory,
            tensor_operations,
            completion_barrier_reset,
            transactions,
            acquired,
            trace,
            ..
        } = self;
        let count = synchronization.events.len();

        let waiting = (0..count)
            .filter_map(|thread| {
                let (
                    instruction,
                    SynchronizationEvent::Barrier { site } | SynchronizationEvent::PipelineBarrier { site, .. },
                ) = synchronization.event(thread, positions[thread])?
                else {
                    return None;
                };
                Some((thread as u32, *site, *instruction))
            })
            .collect::<Vec<_>>();
        if waiting.len() == count && waiting.iter().all(|(_, site, _)| *site == waiting[0].1) {
            if !wgmma_uncommitted.is_empty() || wgmma_groups.iter().any(|(_, operations)| !operations.is_empty()) {
                return Err(SynchronizationError::Wgmma {
                    instruction: waiting[0].2,
                    reason: "reaches a CTA barrier before matrix groups are waited",
                });
            }

            let barrier = &synchronization.event(0, positions[0]).unwrap().1;
            for &(thread, site, instruction) in &waiting {
                let position = thread as usize;
                let event = &synchronization.event(position, positions[position]).unwrap().1;
                if event != barrier {
                    return Err(SynchronizationError::Barrier {
                        instruction,
                        reason: "requires matching barrier kinds and wait depths in every thread",
                    });
                }

                if let SynchronizationEvent::PipelineBarrier { remaining, .. } = event {
                    if clustered && !synchronization.independent {
                        return Err(SynchronizationError::Barrier {
                            instruction,
                            reason: "requires a full local drain before cluster publication",
                        });
                    }

                    if *remaining != groups[position].len() || committed[position] != committed[0] {
                        return Err(SynchronizationError::Barrier {
                            instruction,
                            reason: "requires matching copy group counts and generations in every thread",
                        });
                    }
                }

                if !uncommitted[position].is_empty()
                    || matches!(event, SynchronizationEvent::Barrier { .. })
                        && groups[position].iter().any(|group| !group.is_empty())
                {
                    return Err(SynchronizationError::PendingBarrier { instruction, thread, site });
                }

                positions[position] += 1;

                trace.push((thread, instruction));
            }

            // The barrier publishes only the operations that some thread has waited for. All others keep their
            // destinations and inputs reserved, so work on other allocations can synchronize the CTA in the meantime.
            for operation in tensor_operations.values_mut() {
                if operation.completion == TensorCompletion::Waited {
                    operation.completion = TensorCompletion::Published;
                    tensor_memory.get_mut(&operation.destination).unwrap().pending = None;
                }
            }

            *completion_barrier_reset = false;

            for memory in tensor_memory.values_mut() {
                memory.published = true;
                memory.loaded = false;
            }

            for (barrier, state) in transactions.iter_mut() {
                state.initialization_published = true;
                state.waiters.clear();
                if !state.invalidated
                    && let Some(observers) = acquired.get_mut(&(*barrier, state.generation))
                {
                    observers.fill(true);
                }
            }

            // This rendezvous does not order a pending write with a future read on a different thread.
            // Even after the issuing thread waits, retain that dependency until the next rendezvous.
            let accesses = history.extract_if(.., |(thread, _, _, completion)| {
                let thread = *thread as usize;
                !matches!(completion, Some(Completion::Copy(index))
                    if *index >= committed[thread] - groups[thread].len())
            });
            published.extend(accesses.map(|(thread, _, access, _)| (thread, access)));

            progressed = true;
        }

        if !progressed {
            if positions.iter().enumerate().any(|(thread, position)| {
                synchronization.event(thread, *position).is_some_and(|(_, event)| {
                    matches!(
                        event,
                        SynchronizationEvent::IssueTensorMemoryCluster { .. }
                            | SynchronizationEvent::CopyTensorMemoryCluster { .. }
                            | SynchronizationEvent::CommitTensorMemoryCluster { .. }
                            | SynchronizationEvent::ClusterBarrier { .. }
                            | SynchronizationEvent::DistributedCopy { .. }
                            | SynchronizationEvent::MulticastCopy { .. }
                    ) || clustered
                        && (event.tensor_collective().is_some()
                            || matches!(event, SynchronizationEvent::WaitTensorMemory { .. }))
                })
            }) {
                return Ok(false);
            }

            for (thread, position) in positions.iter().enumerate() {
                let Some((instruction, event)) = synchronization.event(thread, *position) else {
                    continue;
                };

                let reason = "deadlocks on non-uniform collective participation";

                if let Some((value, _)) = event.tensor_collective() {
                    return Err(SynchronizationError::TensorMemory { value, instruction: *instruction, reason });
                }

                if event.is_wgmma() {
                    return Err(SynchronizationError::Wgmma { instruction: *instruction, reason });
                }
            }

            let transactions = (0..count)
                .filter_map(|thread| {
                    let (instruction, SynchronizationEvent::WaitBarrier { barrier, generation }) =
                        synchronization.event(thread, positions[thread])?
                    else {
                        return None;
                    };
                    Some((thread as u32, *barrier, *generation, *instruction))
                })
                .collect::<Vec<_>>();
            if !transactions.is_empty() {
                return Err(SynchronizationError::TransactionDeadlock { waiting: transactions });
            }

            Err(SynchronizationError::Deadlock { waiting })
        } else {
            Ok(progressed)
        }
    }

    /// An ordinary access to accumulator registers requires a new register fence. Shared writes also require a
    /// new proxy fence, including writes from another block through distributed shared memory. The writes of a TMA
    /// `transaction` that this block issued do not. WGMMA reads its inputs through the same asynchronous proxy, and
    /// the completion of the transaction orders its writes before these reads once a block barrier has published it.
    fn invalidate_fences(
        &mut self,
        access: &Access,
        instruction: InstructionId,
        transaction: bool,
    ) -> Result<(), SynchronizationError> {
        access.validate_storage(&self.tensor_roots, instruction)?;
        self.wgmma_fenced.remove(&access.value);
        if access.writes && !transaction {
            self.proxy_fenced = false;
        }
        Ok(())
    }

    /// Rejects a write that overlaps an input of a tensor memory operation that `thread` has not observed as complete.
    fn validate_reservations(
        &self,
        thread: usize,
        access: &Access,
        instruction: InstructionId,
    ) -> Result<(), SynchronizationError> {
        if self.tensor_operations.values().any(|operation| {
            !operation.visible_to(thread)
                && access.writes
                && operation.sources.iter().any(|source| access.overlaps(source))
        }) {
            return Err(SynchronizationError::TensorMemory {
                value: access.value,
                instruction,
                reason: "input is reserved by unfinished matrix work",
            });
        }

        Ok(())
    }

    /// Checks a single instruction's physical accesses against live reservations and all accesses since publication.
    /// Keep the accesses in the issuing CTA's history until a barrier publishes their completion.
    fn record_accesses(
        &mut self,
        thread: usize,
        instruction: InstructionId,
        accesses: &[Access],
        completion: Option<Completion>,
    ) -> Result<(), SynchronizationError> {
        let transaction = matches!(completion, Some(Completion::Transaction(..)));
        for access in accesses {
            self.invalidate_fences(access, instruction, transaction)?;
            self.validate_reservations(thread, access, instruction)?;

            for pending in
                self.wgmma_uncommitted.iter().chain(self.wgmma_groups.iter().flat_map(|(_, operations)| operations))
            {
                if access.overlaps(pending.destination)
                    || access.writes && pending.sources.iter().any(|source| access.overlaps(source))
                {
                    return Err(SynchronizationError::Wgmma {
                        instruction,
                        reason: "accesses reserved inputs before matrix completion",
                    });
                }
            }

            for copy in self.uncommitted.iter().flatten().chain(self.groups.iter().flatten().flatten()) {
                if access.conflicts_with(copy) {
                    return Err(SynchronizationError::PendingAccess {
                        thread: thread as u32,
                        instruction,
                        value: access.value,
                    });
                }
            }

            for (barrier, state) in &self.transactions {
                if state.invalidated
                    || self.acquired.get(&(*barrier, state.generation)).is_some_and(|observers| observers[thread])
                {
                    continue;
                }

                for copy in &state.copies {
                    if access.conflicts_with(copy) {
                        return Err(SynchronizationError::PendingAccess {
                            thread: thread as u32,
                            instruction,
                            value: access.value,
                        });
                    }
                }
            }

            for (previous_thread, previous, previous_access, previous_completion) in &self.history {
                let visible = match previous_completion {
                    Some(Completion::Transaction(barrier, generation)) => {
                        self.acquired.get(&(*barrier, *generation)).is_some_and(|observers| observers[thread])
                    }
                    Some(Completion::Tensor(token)) => {
                        self.tensor_operations.get(token).is_some_and(|operation| operation.visible_to(thread))
                    }
                    _ => false,
                };

                if !visible
                    && *previous_thread != thread as u32
                    && (access.writes || previous_access.writes)
                    && access.overlaps(previous_access)
                {
                    return Err(SynchronizationError::Race {
                        value: access.value,
                        first_thread: *previous_thread,
                        first: *previous,
                        second_thread: thread as u32,
                        second: instruction,
                    });
                }
            }
        }

        if matches!(completion, Some(Completion::Copy(_) | Completion::Transaction(_, _))) {
            let copy = PendingCopy { instruction, source: accesses[0].clone(), destination: accesses[1].clone() };
            if let Some(Completion::Transaction(barrier, _)) = completion {
                let state = self.transactions.get_mut(&barrier).unwrap();
                let bytes = copy.source.ranges.iter().map(Range::len).sum::<usize>();

                state.transferred_bytes =
                    state.transferred_bytes.checked_add(bytes).ok_or(SynchronizationError::TransactionBarrier {
                        barrier,
                        instruction,
                        reason: "transfer byte count overflows",
                    })?;

                if state.transferred_bytes > state.expected_bytes && state.arrivals == state.arrival_count {
                    return Err(SynchronizationError::TransactionBarrier {
                        barrier,
                        instruction,
                        reason: "transfers exceed the expected byte count",
                    });
                }

                state.copies.push(copy);
            } else {
                self.uncommitted[thread].push(copy);
            }
        }

        self.history
            .extend(accesses.iter().cloned().map(|access| (thread as u32, instruction, access, completion)));

        Ok(())
    }

    /// Identifies an incomplete cluster operation when the participants cannot advance.
    fn cluster_error(&self, synchronization: &CtaSynchronization) -> Option<SynchronizationError> {
        self.positions.iter().enumerate().find_map(|(thread, position)| {
            let (instruction, event) = synchronization.event(thread, *position)?;
            let instruction = *instruction;
            match event {
                SynchronizationEvent::DistributedCopy { .. } => Some(SynchronizationError::ClusterCopy {
                    instruction,
                    reason: "requires every thread of both CTAs to participate",
                }),
                SynchronizationEvent::MulticastCopy { .. } => Some(SynchronizationError::ClusterCopy {
                    instruction,
                    reason: "requires both CTAs to expect the transfer",
                }),
                SynchronizationEvent::WaitTensorMemory { token } => Some(SynchronizationError::TensorMemory {
                    value: *token,
                    instruction,
                    reason: "collective wait has no committed issue",
                }),
                SynchronizationEvent::IssueTensorMemoryCluster { token, .. }
                | SynchronizationEvent::CopyTensorMemoryCluster { token, .. }
                | SynchronizationEvent::CommitTensorMemoryCluster { token } => {
                    Some(SynchronizationError::TensorMemory {
                        value: *token,
                        instruction,
                        reason: "requires the elected thread in the first CTA of a cluster",
                    })
                }
                _ => event.tensor_collective().map(|(value, _)| SynchronizationError::TensorMemory {
                    value,
                    instruction,
                    reason: "deadlocks on non-uniform collective participation",
                }),
            }
        })
    }

    /// Returns the exact blocked participants for the cluster driver's rendezvous and diagnostics.
    fn cluster_waiting(
        &self,
        synchronization: &CtaSynchronization,
        block: u32,
    ) -> Vec<(u32, u32, usize, InstructionId)> {
        self.positions
            .iter()
            .enumerate()
            .filter_map(|(thread, position)| {
                let (instruction, SynchronizationEvent::ClusterBarrier { site, .. }) =
                    synchronization.event(thread, *position)?
                else {
                    return None;
                };
                Some((block, thread as u32, *site, *instruction))
            })
            .collect()
    }

    /// Verifies resource lifetimes after the last event and returns the completed trace.
    fn finish(self, clustered: bool) -> Result<Vec<(u32, InstructionId)>, SynchronizationError> {
        let Self {
            uncommitted,
            groups,
            wgmma_uncommitted,
            wgmma_groups,
            tensor_operations,
            tensor_memory,
            transactions,
            acquired,
            trace,
            ..
        } = self;
        let count = uncommitted.len();

        if let Some((token, operation)) = tensor_operations
            .iter()
            .filter(|(_, operation)| operation.completion != TensorCompletion::Published)
            .min_by_key(|(_, operation)| operation.instruction)
        {
            return Err(SynchronizationError::TensorMemory {
                value: *token,
                instruction: operation.instruction,
                reason: "exits without publishing matrix completion",
            });
        }

        if let Some((value, memory)) = tensor_memory
            .iter()
            .filter(|(_, memory)| !memory.released)
            .min_by_key(|(_, memory)| memory.allocation)
        {
            return Err(SynchronizationError::TensorMemory {
                value: *value,
                instruction: memory.allocation,
                reason: "exits without release",
            });
        }

        if let Some(issue) = wgmma_groups.iter().flat_map(|(_, group)| group).chain(&wgmma_uncommitted).next() {
            return Err(SynchronizationError::Wgmma {
                instruction: issue.instruction,
                reason: "exits with unfinished matrix groups",
            });
        }

        for thread in 0..count {
            let copies = uncommitted[thread].len() + groups[thread].iter().map(Vec::len).sum::<usize>();
            if let Some(first) = groups[thread].iter().flatten().chain(&uncommitted[thread]).next() {
                return Err(SynchronizationError::PendingExit {
                    instruction: first.instruction,
                    thread: thread as u32,
                    copies,
                });
            }
        }

        if let Some((barrier, state)) = transactions
            .iter()
            .filter(|(barrier, state)| {
                !state.invalidated
                    && (clustered
                        || acquired
                            .get(&(**barrier, state.generation))
                            .is_none_or(|observers| !observers.iter().all(|observed| *observed)))
            })
            .min_by_key(|(_, state)| state.instruction)
        {
            return Err(SynchronizationError::TransactionExit { instruction: state.instruction, barrier: *barrier });
        }

        Ok(trace)
    }
}

/// Barrier arrays for dependent products. The copy ring can be deeper than the two intermediate slots.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ProductBarrier {
    /// All computation warps have published the invariant input and the current sum.
    Initial,

    /// The copy issuer has published the metadata and the transfers for one input slot have finished.
    Input,

    /// The projections have written their intermediate tiles for the computation warps to read. A ring of explicit
    /// products has no projections and uses these barriers for the early release of its left-hand side inputs.
    Projection,

    /// All computation warps have published the converted rows and any changes to the sum.
    Rows,

    /// The accumulating product has updated the sum and released its input slot.
    Release,
}

impl ProductBarrier {
    /// Returns the total number of barriers required by the loop.
    pub(super) const fn count(stages: usize) -> usize {
        Self::Release.offset(stages) + stages
    }

    /// Number of physical barriers in the array.
    pub(super) const fn slots(self, stages: usize) -> usize {
        match self {
            Self::Initial => 1,
            Self::Input | Self::Release => stages,
            Self::Projection | Self::Rows => 2,
        }
    }

    /// First slot in the shared array of eight-byte barriers.
    pub(super) const fn offset(self, stages: usize) -> usize {
        match self {
            Self::Initial => 0,
            Self::Input => 1,
            Self::Projection => 1 + stages,
            Self::Rows => 3 + stages,
            Self::Release => 5 + stages,
        }
    }
}

/// One synchronization site in the copy issuer, matrix issuer or computation warps, in their respective program orders.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ProductAction {
    /// The copy issuer waits for the accumulating product to finish reading a slot before refilling it.
    WaitForReuse,

    /// The copy issuer publishes one slot. A padded tile contributes no bytes to either count at runtime.
    Copy {
        /// Maximum byte count assigned to the transaction barrier before accounting for padding.
        expected: usize,

        /// Sum of the planned transfer sizes before subtracting skipped tiles.
        transferred: usize,
    },

    /// The copy issuer waits for an explicit product to finish reading its left-hand side input. The product can still
    /// read the right-hand side input of the same slot.
    WaitForLeft,

    /// The copy issuer starts to refill the left-hand side input of a slot. [`Self::Copy`] publishes the whole slot.
    CopyLeft,

    /// The matrix issuer waits for the invariant input and the initial sum.
    WaitForInitial,

    /// The matrix issuer acquires the input slot for the projections.
    WaitForInput,

    /// The matrix issuer starts the projections in the next intermediate slot.
    Project,

    /// The matrix issuer waits for all converted rows before starting the accumulating product.
    WaitForRows,

    /// The matrix issuer starts a product without releasing the shared input. A second issue follows it.
    Multiply,

    /// The matrix issuer signals the last read of the left-hand side input by the instructions that it has started.
    ReleaseLeft,

    /// The accumulating product adds to the sum and signals the release of its input slot on completion.
    Accumulate,

    /// Without a second product, the matrix issuer releases the input slot once all computation warps have read it.
    Release,

    /// The computation warps publish the starting contents of tensor memory.
    Initialize {
        /// Number of warps contributing one arrival each to the initial barrier.
        warps: usize,
    },

    /// The computation warps acquire the intermediate tiles written by the projections.
    WaitForProjection,

    /// The computation warps acquire the same input slot as the matrix issuer for their own row calculations.
    WaitForData,

    /// The computation warps wait for an earlier accumulation before writing its input, rescaling the sum or
    /// invalidating a release barrier after the loop.
    WaitForPrevious {
        /// Number of iterations between the accumulation and the waiting rows. One completes every earlier update of
        /// the sum. Two only frees the alternating input tile, so the previous accumulation can still be running.
        distance: usize,
    },

    /// The computation warps publish the converted input and any rescaled sum.
    Publish {
        /// Number of warps contributing one arrival each to the row barrier.
        warps: usize,
    },

    /// The copy issuer acquires the last early release of every slot before the loop releases its storage.
    DrainLeft,

    /// The computation warps acquire the last accumulation before the loop releases its storage. In a ring of explicit
    /// products, the copy issuer acquires the last accumulation of every slot instead.
    Drain,
}

impl ProductAction {
    /// The same barrier identifies the publication and all of its consumers.
    pub(super) fn barrier(self) -> ProductBarrier {
        match self {
            Self::WaitForReuse | Self::Accumulate | Self::Release | Self::WaitForPrevious { .. } | Self::Drain => {
                ProductBarrier::Release
            }
            Self::Copy { .. } | Self::CopyLeft | Self::WaitForInput | Self::Multiply | Self::WaitForData => {
                ProductBarrier::Input
            }
            Self::WaitForInitial | Self::Initialize { .. } => ProductBarrier::Initial,
            Self::Project | Self::WaitForProjection | Self::WaitForLeft | Self::ReleaseLeft | Self::DrainLeft => {
                ProductBarrier::Projection
            }
            Self::WaitForRows | Self::Publish { .. } => ProductBarrier::Rows,
        }
    }

    /// Number of iterations between the issuing loop step and the slot it accesses. Lowering and replay count the
    /// final drain as the step just past the last iteration.
    pub(super) fn distance(self, stages: usize) -> usize {
        match self {
            Self::WaitForReuse | Self::WaitForLeft => stages,
            Self::WaitForRows | Self::Accumulate | Self::Release | Self::DrainLeft | Self::Drain => 1,
            Self::WaitForPrevious { distance } => distance,
            Self::Copy { .. }
            | Self::CopyLeft
            | Self::WaitForInitial
            | Self::WaitForInput
            | Self::Project
            | Self::Multiply
            | Self::ReleaseLeft
            | Self::Initialize { .. }
            | Self::WaitForProjection
            | Self::WaitForData
            | Self::Publish { .. } => 0,
        }
    }

    /// Whether this site acquires a publication.
    pub(super) fn is_wait(self) -> bool {
        matches!(
            self,
            Self::WaitForReuse
                | Self::WaitForLeft
                | Self::WaitForInitial
                | Self::WaitForInput
                | Self::WaitForRows
                | Self::WaitForProjection
                | Self::WaitForData
                | Self::WaitForPrevious { .. }
                | Self::DrainLeft
                | Self::Drain,
        )
    }
}

/// Issuing warp of a ring of explicit products.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ProductRole {
    /// The warp that issues the copies, waits for the last products and invalidates the barriers.
    Copy,

    /// The warp that issues the products.
    Product,
}

/// A private product pipeline has a fixed set of participants. Record each role once, then replay enough iterations to
/// cover all slot and parity combinations. Explicit tensor memory operations retain the ordinary CTA publication rules.
/// A ring of explicit products replaces only the copies and waits within its loop, so it has no computation warps.
pub(super) struct ProductSynchronization {
    /// Position among the row sites and byte range within the input slot written by the row warps.
    packed_store: Option<(usize, Range<usize>)>,

    /// Position among the matrix sites and byte range within the same slot read by the update.
    packed_load: Option<(usize, Range<usize>)>,

    /// Source loop instruction used to attribute synchronization failures.
    instruction: InstructionId,

    /// Number of slots in the input ring. The intermediate tiles always alternate between two slots.
    stages: usize,

    /// Owners of the copies, products and rows, which determine the arrivals at every barrier.
    roles: ProductRoles,

    /// Waits and transfers in the order emitted for the copy issuer.
    copies: Vec<ProductAction>,

    /// Waits and matrix instructions in the order emitted for the matrix issuer.
    products: Vec<ProductAction>,

    /// Initialization, row updates and final drain in the order shared by all computation warps. A ring of explicit
    /// products only has the final waits, which its copy warp performs.
    rows: Vec<ProductAction>,

    /// Whether each [`ProductRole`] of a ring has waited since its last election.
    waited: [bool; 2],

    /// Whether a role had an effect after a wait without an election in between.
    unelected: bool,
}

impl ProductSynchronization {
    /// Starts an empty record for one loop with `stages` input slots in a block with the given `roles`.
    pub(super) fn new(instruction: InstructionId, stages: usize, roles: ProductRoles) -> Self {
        Self {
            instruction,
            stages,
            roles,
            packed_store: None,
            packed_load: None,
            copies: Vec::new(),
            products: Vec::new(),
            rows: Vec::new(),
            waited: [false; 2],
            unelected: false,
        }
    }

    /// Returns the number of slots in the input ring.
    pub(super) fn stages(&self) -> usize {
        self.stages
    }

    /// Checks the physical block before replaying the waits and publications of a single-block pipeline. The roles must
    /// separate the warps that serve the given `rows`, and every barrier must expect one arrival from each of its
    /// owners. A scale transfer has one issuer.
    ///
    /// # Parameters
    ///
    ///   - `threads`: Number of threads in the emitted block.
    ///   - `matrix`: Number of threads in the matrix warp that execute the emitted products.
    ///   - `rows`: Number of computation threads that the placement of the products requires.
    ///   - `scales`: Barriers of the scale transfers and whether the update has one, for block-scaled products.
    ///   - `arrivals`: Arrival count of each emitted barrier in physical order.
    pub(super) fn validate_participants(
        &self,
        threads: u32,
        matrix: u32,
        rows: usize,
        scales: Option<(Range<usize>, bool)>,
        arrivals: impl Iterator<Item = usize>,
    ) -> Result<(), SynchronizationError> {
        let width = if rows == 256 || scales.is_some() { 32 } else { 1 };
        if !matches!(rows, 128 | 256)
            || self.roles != ProductRoles::separate(AccumulatorStorage::TensorMemory, rows as u32)
            || self.roles.threads() != threads
            || matrix != width
        {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires separate matrix and copy warps after the computation warps",
            });
        }

        let mut transfers = 0;
        if let Some((slots, update)) = scales {
            let first = ProductBarrier::count(self.stages);
            transfers = 1 + usize::from(update);
            if rows != 128 || self.stages != 2 || slots != (first..first + transfers) {
                return Err(SynchronizationError::Barrier {
                    instruction: self.instruction,
                    reason: "requires separate scale transfers after two input slots and their barriers",
                });
            }
        }

        // Emission addresses the barriers by these offsets. Derive the owners of each slot from them and not from the
        // emitted order or the arrivals of the roles, which this check has to verify.
        let barriers = [
            (ProductBarrier::Initial, rows / 32),
            (ProductBarrier::Input, 1),
            (ProductBarrier::Projection, 1),
            (ProductBarrier::Rows, 128 / 32),
            (ProductBarrier::Release, 1),
        ];
        let mut expected = vec![1; ProductBarrier::count(self.stages) + transfers];
        for (barrier, owners) in barriers {
            let first = barrier.offset(self.stages);
            expected[first..first + barrier.slots(self.stages)].fill(owners);
        }
        if !arrivals.eq(expected) {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires an arrival from each owner of every product barrier",
            });
        }
        Ok(())
    }

    /// Checks the block of a ring whose products keep their sums in registers. The first `warps` warps compute, and the
    /// next one copies. The copy issuer arrives at every input barrier and each computation warp at every release
    /// barrier.
    ///
    /// # Parameters
    ///
    ///   - `threads`: Number of threads in the emitted block.
    ///   - `warps`: Number of computation warps that the layout of the products requires.
    ///   - `arrivals`: Slot and arrival count of each emitted barrier.
    pub(super) fn validate_register_participants(
        &self,
        threads: u32,
        warps: usize,
        arrivals: impl Iterator<Item = (usize, usize)>,
    ) -> Result<(), SynchronizationError> {
        if self.roles != ProductRoles::separate(AccumulatorStorage::Registers, 32 * warps as u32)
            || self.roles.threads() != threads
        {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires a separate copy warp after the computation warps",
            });
        }

        // As in `Self::validate_participants`, derive the owners without the arrivals of the roles.
        let expected = [(ProductBarrier::Input, 1), (ProductBarrier::Release, warps)];
        let expected = expected.into_iter().flat_map(|(barrier, owners)| {
            (0..barrier.slots(self.stages)).map(move |slot| (barrier.offset(self.stages) + slot, owners))
        });
        if !arrivals.eq(expected) {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires an arrival from each owner of every product barrier",
            });
        }
        Ok(())
    }

    /// The invariant, intermediate slots and sum are simultaneously live. A pipeline without a projection or
    /// without an update has no invariant or no sum. Each slot must fit all projections or the packed input alone
    /// when there are no projections.
    pub(super) fn validate_columns(
        &self,
        allocated: usize,
        invariant: Option<Range<usize>>,
        intermediates: impl AsRef<[Range<usize>]>,
        sum: Option<Range<usize>>,
        required: usize,
    ) -> Result<(), SynchronizationError> {
        let intermediates = intermediates.as_ref();
        if !(32..=512).contains(&allocated)
            || !allocated.is_power_of_two()
            || !(1..=2).contains(&intermediates.len())
            || required == 0
            || intermediates.iter().any(|slot| slot.len() != intermediates[0].len() || required > slot.len())
        {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires one or two equally sized intermediate slots large enough for the product rows",
            });
        }

        let ranges = invariant.into_iter().chain(intermediates.iter().cloned()).chain(sum).collect::<Vec<_>>();
        for (index, range) in ranges.iter().enumerate() {
            if range.is_empty()
                || range.end > allocated
                || ranges[..index].iter().any(|other| range.start < other.end && other.start < range.end)
            {
                return Err(SynchronizationError::Barrier {
                    instruction: self.instruction,
                    reason: "requires disjoint product tiles within the tensor memory allocation",
                });
            }
        }

        Ok(())
    }

    /// Returns a swizzled subrange of one retired input. All offsets are relative to a copy slot. The final slot has
    /// no trailing stride padding. Its payload must end before the barriers.
    pub(super) fn reclaim(
        retired: Range<usize>,
        live: Range<usize>,
        bytes: usize,
        stride: usize,
        payload: usize,
        stages: usize,
        barriers: usize,
    ) -> Option<Range<usize>> {
        let end = retired.start.checked_add(bytes)?;
        let last = stages.checked_sub(1)?.checked_mul(stride)?.checked_add(payload)?;
        if bytes == 0
            || live.is_empty()
            || end > retired.end
            || retired.end > payload
            || live.end > payload
            || retired.start < live.end && live.start < retired.end
            || !retired.start.is_multiple_of(256)
            || !stride.is_multiple_of(256)
            || stride < payload
            || last > barriers
        {
            return None;
        }

        Some(retired.start..end)
    }

    /// Record a store after the async proxy fence and before publication.
    pub(super) fn packed_store(&mut self, range: Range<usize>) -> Result<(), SynchronizationError> {
        if self.packed_store.replace((self.rows.len(), range)).is_some() {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires one packed write per visit",
            });
        }
        Ok(())
    }

    /// The matrix site is recorded when computing its release address, before emitting the native issues.
    pub(super) fn packed_load(&mut self, range: Range<usize>) -> Result<(), SynchronizationError> {
        if self.packed_load.replace((self.products.len(), range)).is_some() {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires one packed input per update",
            });
        }
        Ok(())
    }

    /// Replay the ordinary protocol including short loops and drains. Reusing a projection input additionally requires
    /// matching physical slots and a write between projection completion and publication. The update consumes those
    /// bytes after publication and releases the slot only when both native issues finish.
    pub(super) fn validate_reclaimed_input(&self, expected: Option<Range<usize>>) -> Result<(), SynchronizationError> {
        self.simulate()?;
        if let (Some((write, destination)), Some((read, source))) = (&self.packed_store, &self.packed_load)
            && expected.as_ref() == Some(source)
            && source == destination
            && self.rows.get(..*write).is_some_and(|prior| prior.contains(&ProductAction::WaitForProjection))
            && self.rows.get(*write) == Some(&ProductAction::Publish { warps: 4 })
            && self
                .products
                .get(..*read)
                .is_some_and(|prior| prior.ends_with(&[ProductAction::WaitForRows, ProductAction::Accumulate]))
            && self.copies.first() == Some(&ProductAction::WaitForReuse)
        {
            return Ok(());
        }

        Err(SynchronizationError::Barrier {
            instruction: self.instruction,
            reason: "requires matching packed input accesses between projection completion and input release",
        })
    }

    /// The three role bodies may be emitted in any order. Preserve the order of each role's actual sites.
    pub(super) fn record(&mut self, action: ProductAction) {
        let (role, actions) = match action {
            ProductAction::WaitForReuse
            | ProductAction::WaitForLeft
            | ProductAction::CopyLeft
            | ProductAction::Copy { .. } => (ProductRole::Copy, &mut self.copies),
            ProductAction::WaitForInitial
            | ProductAction::WaitForInput
            | ProductAction::Project
            | ProductAction::WaitForRows
            | ProductAction::Release
            | ProductAction::Multiply
            | ProductAction::ReleaseLeft
            | ProductAction::Accumulate => (ProductRole::Product, &mut self.products),
            ProductAction::Initialize { .. }
            | ProductAction::WaitForProjection
            | ProductAction::WaitForData
            | ProductAction::WaitForPrevious { .. }
            | ProductAction::Publish { .. }
            | ProductAction::DrainLeft
            | ProductAction::Drain => (ProductRole::Copy, &mut self.rows),
        };

        // Only a ring checks elections. There the copy warp performs the final waits, so `rows` counts as its role.
        actions.push(action);
        if action.is_wait() {
            self.waited[role as usize] = true;
        } else {
            self.record_effect(role);
        }
    }

    /// Records that the warp with this role in a ring elects a thread, which all its threads must reach first.
    ///
    /// In a ring of explicit products, every thread of an issuing warp waits, but only the elected one has an effect on
    /// the barriers. All threads must have passed a wait before that effect, because the barrier can then complete
    /// another phase. A slower thread could not tell that phase from the one it waits for. The other product loops need
    /// no record. Their issuers are single threads, or a warp that meets at a barrier after it packs block-scaled
    /// inputs.
    pub(super) fn record_election(&mut self, role: ProductRole) {
        self.waited[role as usize] = false;
    }

    /// Records an effect of the elected thread on the barriers of a ring. [`Self::record`] does this for every action
    /// that is not a wait, so only the invalidation of the barriers needs a separate call.
    pub(super) fn record_effect(&mut self, role: ProductRole) {
        self.unelected |= self.waited[role as usize];
    }

    /// Check the order of the emitted sites within each role, then replay their handoffs with a full copy ring.
    pub(super) fn simulate(&self) -> Result<(), SynchronizationError> {
        if !(2..=MAXIMUM_COPY_GROUPS).contains(&self.stages) {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "requires between two and eight input slots",
            });
        }

        let instruction = self.instruction;
        let reuse = ProductAction::WaitForReuse;
        let (copy, expected, transferred, early) = match self.copies[..] {
            [ProductAction::WaitForReuse, copy @ ProductAction::Copy { expected, transferred }] => {
                (copy, expected, transferred, false)
            }
            [
                ProductAction::WaitForLeft,
                ProductAction::CopyLeft,
                ProductAction::WaitForReuse,
                copy @ ProductAction::Copy { expected, transferred },
            ] if self.stages == ProductBarrier::Projection.slots(self.stages) => (copy, expected, transferred, true),
            _ => {
                // The early release has one barrier for each of the two projection slots.
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "requires input release before reuse",
                });
            }
        };
        check_transaction(instruction, expected, transferred)?;

        if early || self.products == [ProductAction::WaitForInput, ProductAction::Accumulate] {
            return self.simulate_explicit(copy, early);
        }

        if self.roles.arrivals(ProductBarrier::Initial) == 8 {
            return self.simulate_paired_rows(copy);
        }

        // A pipeline can omit either product. The computation warps then read only staged inputs or only store tiles.
        let input = ProductAction::WaitForInput;
        let rows = ProductAction::WaitForRows;
        let (initial, project, accumulate, update_first) = match self.products[..] {
            [
                initial @ ProductAction::WaitForInitial,
                ProductAction::WaitForInput,
                project @ ProductAction::Project,
                ProductAction::WaitForRows,
                accumulate @ ProductAction::Accumulate,
            ] => (initial, Some(project), Some(accumulate), false),
            [
                initial @ ProductAction::WaitForInitial,
                ProductAction::WaitForRows,
                accumulate @ ProductAction::Accumulate,
                ProductAction::WaitForInput,
                project @ ProductAction::Project,
            ] if self.stages == 2 => (initial, Some(project), Some(accumulate), true),
            [
                initial @ ProductAction::WaitForInitial,
                ProductAction::WaitForInput,
                ProductAction::WaitForRows,
                accumulate @ ProductAction::Accumulate,
            ] => (initial, None, Some(accumulate), false),
            [
                initial @ ProductAction::WaitForInitial,
                ProductAction::WaitForRows,
                ProductAction::Release,
                ProductAction::WaitForInput,
                project @ ProductAction::Project,
            ] => (initial, Some(project), None, false),
            _ => {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "requires ordered product issues and waits",
                });
            }
        };

        let data = ProductAction::WaitForData;
        let projection = ProductAction::WaitForProjection;
        let waits = if update_first { [data, projection] } else { [projection, data] };
        let waits = if project.is_some() { &waits[..] } else { &waits[1..] };
        let sites = match self.rows.as_slice() {
            &[initialize @ ProductAction::Initialize { warps: initial_warps }, ref rest @ ..]
                if rest.starts_with(waits) =>
            {
                match (accumulate, &rest[waits.len()..]) {
                    (
                        Some(_),
                        &[
                            ProductAction::WaitForPrevious { distance: distance @ (1 | 2) },
                            publish @ ProductAction::Publish { warps },
                            ref tail @ ..,
                        ],
                    ) if Self::drains(tail, distance) => Some((initialize, initial_warps, publish, warps, distance)),
                    (None, &[publish @ ProductAction::Publish { warps }]) => {
                        Some((initialize, initial_warps, publish, warps, 0))
                    }
                    _ => None,
                }
            }
            _ => None,
        };

        let Some((initialize, initial_warps, publish, warps, distance)) = sites else {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "requires ordered row accesses and drain",
            });
        };

        if initial_warps != self.roles.arrivals(initialize.barrier()) || warps != self.roles.arrivals(publish.barrier())
        {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "requires publication by all four warps",
            });
        }

        // Try each possible drain point. Four rotations restore parity of both rings even for an odd stage count.
        // Padded visits still publish and acquire a slot, including when no transfer contributes bytes.
        for count in 0..=4 * self.stages + 1 {
            let mut slots = [ProductSlot::default(); ProductBarrier::count(MAXIMUM_COPY_GROUPS)];
            let mut apply = |action: ProductAction, step: usize| {
                let iteration =
                    step.checked_sub(action.distance(self.stages)).ok_or(SynchronizationError::Barrier {
                        instruction,
                        reason: "accesses a product slot before the first iteration",
                    })?;
                let barrier = action.barrier();
                let width = barrier.slots(self.stages);
                let index = barrier.offset(self.stages) + iteration % width;
                let reused = matches!(action, ProductAction::Copy { .. }) || iteration + self.stages < count;
                slots[index].apply(instruction, action, iteration / width, true, reused)
            };

            apply(initialize, 0)?;
            apply(initial, 0)?;
            for iteration in 0..count.min(self.stages) {
                apply(copy, iteration)?;
            }

            // Without a second product, the rows of an earlier iteration release both its intermediate tile and its
            // input slot before the next product reuses them.
            let Some(accumulate) = accumulate else {
                for step in 0..count + 2 {
                    if let Some(iteration) = step.checked_sub(2).filter(|&iteration| iteration < count) {
                        apply(rows, iteration + 1)?;
                        apply(ProductAction::Release, iteration + 1)?;
                        if iteration + self.stages < count {
                            apply(reuse, iteration + self.stages)?;
                            apply(copy, iteration + self.stages)?;
                        }
                    }
                    if step < count {
                        apply(input, step)?;
                        apply(project.unwrap(), step)?;
                        apply(ProductAction::WaitForProjection, step)?;
                        apply(data, step)?;
                        apply(publish, step)?;
                    }
                }
                if slots.iter().any(|slot| slot.readers != [false; 2]) {
                    return Err(SynchronizationError::Barrier {
                        instruction,
                        reason: "exits with an unobserved product publication",
                    });
                }
                continue;
            };

            // The first step only projects and the last only accumulates. Replay the recorded order in between. An
            // update can release an input slot before the issuer waits on the next projection.
            for step in 0..=count {
                if let Some(project) = project
                    && step < count
                    && (!update_first || step == 0)
                {
                    apply(input, step)?;
                    apply(project, step)?;
                }

                if step == 0 {
                    continue;
                }

                let iteration = step - 1;

                if project.is_none() {
                    apply(input, iteration)?;
                }

                for &wait in waits {
                    apply(wait, iteration)?;
                }

                if iteration >= distance {
                    apply(ProductAction::WaitForPrevious { distance }, iteration)?;
                }

                apply(publish, iteration)?;
                apply(rows, step)?;
                apply(accumulate, step)?;

                let next = iteration + self.stages;
                if next < count {
                    apply(reuse, next)?;
                    apply(copy, next)?;
                }

                if update_first && step < count {
                    apply(input, step)?;
                    apply(project.unwrap(), step)?;
                }
            }

            for &action in &self.rows[self.rows.len() - distance..] {
                if count >= action.distance(self.stages) {
                    apply(action, count)?;
                }
            }

            if slots.iter().any(|slot| slot.readers != [false; 2]) {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "exits with an unobserved product publication",
                });
            }
        }

        Ok(())
    }

    /// The unrolled drain waits for each outstanding release once, from oldest to newest. At runtime the loop count
    /// guards each wait, so a short loop cannot wait for a generation that was never issued.
    fn drains(actions: &[ProductAction], pending: usize) -> bool {
        actions.len() == pending
            && actions.last() == Some(&ProductAction::Drain)
            && actions
                .iter()
                .zip((2..=pending).rev())
                .all(|(&action, distance)| action == ProductAction::WaitForPrevious { distance })
    }

    /// Replays two row groups sharing one copy per iteration. A joint projection alternates its completion
    /// barrier by iteration. Separate projections each keep their own barrier. In either case each group publishes
    /// independently and the second update releases the shared input of both groups.
    fn simulate_paired_rows(&self, copy: ProductAction) -> Result<(), SynchronizationError> {
        use ProductAction::{
            Accumulate, Drain, Initialize, Multiply, Project, Publish, WaitForInitial, WaitForInput, WaitForProjection,
            WaitForReuse, WaitForRows,
        };

        let instruction = self.instruction;
        let initialize = Initialize { warps: 8 };
        let publish = Publish { warps: 4 };
        let previous = ProductAction::WaitForPrevious { distance: 1 };
        let project_first = self.rows == [initialize, WaitForProjection, previous, publish, Drain];
        let issues: &[ProductAction] = if project_first {
            &[WaitForInput, Project, WaitForRows, Multiply, WaitForRows, Accumulate]
        } else {
            &[Project, WaitForRows, Multiply, WaitForInput, Project, WaitForRows, Accumulate, Project]
        };
        let pending = if project_first { 1 } else { self.stages };
        if !self.products.starts_with(&[WaitForInitial, WaitForInput, Project])
            || &self.products[3..] != issues
            || !project_first
                && !self
                    .rows
                    .strip_prefix(&[initialize, WaitForProjection, publish])
                    .is_some_and(|tail| Self::drains(tail, pending))
        {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "requires the row waits and publications to match the paired projection order",
            });
        }

        for count in 0..=4 * self.stages + 1 {
            let mut slots = [ProductSlot::default(); ProductBarrier::count(MAXIMUM_COPY_GROUPS)];
            let mut apply = |action: ProductAction, step: usize| {
                let iteration = step - action.distance(self.stages);
                let barrier = action.barrier();
                let width = barrier.slots(self.stages);
                let index = barrier.offset(self.stages) + iteration % width;
                let reused = action == Accumulate && iteration + self.stages < count;
                let observed = !reused || project_first;
                slots[index].apply(instruction, action, iteration / width, observed, reused)
            };

            apply(initialize, 0)?;
            apply(WaitForInitial, 0)?;
            for iteration in 0..count.min(self.stages) {
                apply(copy, iteration)?;
            }
            if count == 0 {
                continue;
            }

            apply(WaitForInput, 0)?;
            apply(Project, 0)?;
            if !project_first {
                apply(Project, 1)?;
            }

            for iteration in 0..count {
                if project_first {
                    if iteration + 1 < count {
                        apply(WaitForInput, iteration + 1)?;
                        apply(Project, iteration + 1)?;
                    }

                    // Both groups acquire the same projection and the previous update.
                    apply(WaitForProjection, iteration)?;
                    if iteration > 0 {
                        apply(previous, iteration)?;
                    }
                }

                for group in 0..2 {
                    let ordinal = 2 * iteration + group;
                    if !project_first {
                        apply(WaitForProjection, ordinal)?;
                    }
                    apply(publish, ordinal)?;
                    apply(WaitForRows, ordinal + 1)?;
                    if group == 1 {
                        apply(Accumulate, iteration + 1)?;
                        if iteration + self.stages < count {
                            apply(WaitForReuse, iteration + self.stages)?;
                            apply(copy, iteration + self.stages)?;
                        }
                    }
                    if !project_first && iteration + 1 < count {
                        if group == 0 {
                            apply(WaitForInput, iteration + 1)?;
                        }
                        apply(Project, ordinal + 2)?;
                    }
                }
            }
            for &action in &self.rows[self.rows.len() - pending..] {
                if count >= action.distance(self.stages) {
                    apply(action, count)?;
                }
            }
            if slots.iter().any(|slot| slot.readers != [false; 2]) {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "exits with an unobserved product publication",
                });
            }
        }

        Ok(())
    }

    /// Replays a ring of explicit products, which read the input slots without any help from computation warps. The
    /// copy warp waits for each accumulation exactly once, either before it refills the slot or in the final drain.
    /// With an `early` release, it also waits exactly once for the last read of each left-hand side input. Each issuing
    /// warp must [elect](Self::record_election) a thread between its waits and its next effect, so that the replay can
    /// treat the warp as one thread.
    fn simulate_explicit(&self, copy: ProductAction, early: bool) -> Result<(), SynchronizationError> {
        let instruction = self.instruction;
        if self.unelected {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "requires an election between the waits of a warp and its next effect",
            });
        }

        if early
            && self.products
                != [
                    ProductAction::WaitForInput,
                    ProductAction::Multiply,
                    ProductAction::ReleaseLeft,
                    ProductAction::Accumulate,
                ]
        {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "requires ordered product issues and waits",
            });
        }

        let drains = [ProductAction::DrainLeft, ProductAction::Drain];
        let drains = if early { &drains[..] } else { &drains[1..] };
        if self.rows != drains {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "requires ordered row accesses and drain",
            });
        }

        for count in 0..=4 * self.stages + 1 {
            let mut slots = [ProductSlot::default(); ProductBarrier::count(MAXIMUM_COPY_GROUPS)];
            let mut apply = |action: ProductAction, step: usize| {
                let iteration = step - action.distance(self.stages);
                let index = action.barrier().offset(self.stages) + iteration % self.stages;
                let reused = action == ProductAction::Accumulate && iteration + self.stages < count;
                slots[index].apply(instruction, action, iteration / self.stages, !reused, reused)
            };

            for iteration in 0..count.min(self.stages) {
                apply(copy, iteration)?;
            }

            for iteration in 0..count {
                apply(ProductAction::WaitForInput, iteration)?;

                // The copy issuer can acquire the early release while the rest of the product still runs.
                let next = iteration + self.stages;
                if early {
                    apply(ProductAction::ReleaseLeft, iteration)?;
                    if next < count {
                        apply(ProductAction::WaitForLeft, next)?;
                    }
                }

                apply(ProductAction::Accumulate, iteration + 1)?;

                if next < count {
                    apply(ProductAction::WaitForReuse, next)?;
                    apply(copy, next)?;
                }
            }

            for iteration in count.saturating_sub(self.stages)..count {
                for &drain in drains {
                    apply(drain, iteration + 1)?;
                }
            }

            if slots.iter().any(|slot| slot.readers != [false; 2]) {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "exits with an unobserved product publication",
                });
            }
        }

        Ok(())
    }
}

/// One step of the handoff between a product ring and the second warpgroup, which stores the preceding result. The two
/// halves of one tensor memory allocation trade places after every program. The steps that do not concern the threads
/// of a single block apply to both blocks of a pair.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum StoreAction {
    /// The next program starts. Its products write the half that the previous program did not use.
    BeginProgram,

    /// The body of a loop of masked updates starts. Its products write the half that the program did not use so far.
    BeginUpdates,

    /// The loop of masked updates ends. The rest of the program uses its original half again.
    EndUpdates,

    /// The last program has ended.
    BeginDrain,

    /// The matrix issuer starts to write the current half.
    Multiply,

    /// The matrix issuer waits for all products that write the current half.
    Wait,

    /// The program leaves its complete result in the current half instead of storing it.
    Defer,

    /// The second warpgroup reads the pending result from the opposite half, if there is one, and stores it.
    Load,

    /// All threads of each block join. The second warpgroup has then finished its reads.
    Join,

    /// Both blocks of a pair join after their own threads.
    JoinPair,

    /// The first warp releases both halves.
    Release,
}

/// Accesses to global memory that the lowering of a launch with cluster barriers emitted.
///
/// Its check protects two decisions. If a cluster barrier does not order global memory, then no program may exchange
/// data through global memory. If lowering omits the join after a store, then no other instruction may access the same
/// parameter before the next join. The check does not follow the paths between accesses, so it cannot find any other
/// missing barrier in a launch whose barriers order global memory.
#[derive(Default)]
pub(super) struct GlobalAccesses {
    /// Parameter, source instruction and mode of each native access that lowering emitted.
    accesses: BTreeSet<(ValueId, InstructionId, ReferenceAccessMode)>,

    /// Parameter and instruction of each store since the last join that has no join of its own.
    unordered: BTreeSet<(ValueId, InstructionId)>,

    /// First parameter that another instruction accessed before the join that orders such a store.
    conflict: Option<ValueId>,

    /// Whether a sequential grid axis repeats each program.
    repeated: bool,

    /// Whether a cluster barrier that publishes data does not order global memory.
    weakened: bool,
}

impl GlobalAccesses {
    /// Records a native access of `instruction` to `parameter`, which is an input of the entry region. Several native
    /// accesses of one instruction count once.
    pub(super) fn record(&mut self, parameter: ValueId, instruction: InstructionId, mode: ReferenceAccessMode) {
        if self.unordered.iter().any(|&(written, store)| written == parameter && store != instruction) {
            self.conflict.get_or_insert(parameter);
        }

        self.accesses.insert((parameter, instruction, mode));
    }

    /// Records that lowering omits the join after the writes of `store`.
    pub(super) fn omit_join(&mut self, store: InstructionId) {
        let writes = self.accesses.iter().filter(|(_, instruction, _)| *instruction == store);
        self.unordered.extend(writes.map(|&(parameter, instruction, _)| (parameter, instruction)));
    }

    /// Records a join of all participating threads, which are those of both blocks in a pair.
    pub(super) fn join(&mut self) {
        self.unordered.clear();
    }

    /// Records a sequential grid axis with more than one step.
    pub(super) fn repeat(&mut self) {
        self.repeated = true;
    }

    /// Records a cluster barrier that publishes data but does not order global memory.
    pub(super) fn weaken(&mut self) {
        self.weakened = true;
    }

    /// Checks that no two accesses can conflict if an omitted join or a weaker cluster barrier does not order them. A
    /// single instruction only writes disjoint elements unless it can run more than once in a program or a sequential
    /// axis repeats the program.
    ///
    /// # Parameters
    ///
    ///   - `written`: Parameters that the kernel declares as written and whether it can also read their entering
    ///     values. Lowering must have recorded a write of each one.
    pub(super) fn check(&self, written: impl IntoIterator<Item = (ValueId, bool)>) -> Result<(), SynchronizationError> {
        if let Some(parameter) = self.conflict {
            return Err(SynchronizationError::GlobalOrder { parameter });
        }

        if !self.weakened {
            return Ok(());
        }

        for (parameter, read) in written {
            let mut accesses = self.accesses.iter().filter(|(value, _, _)| *value == parameter);
            let first = accesses.next();
            let single = matches!(
                first,
                Some((_, instruction, ReferenceAccessMode::Write)) if instruction.region() == parameter.region()
            );
            if read || self.repeated || !single || accesses.next().is_some() {
                return Err(SynchronizationError::GlobalOrder { parameter });
            }
        }

        Ok(())
    }
}

/// Record of the [`StoreAction`]s of one launch. Lowering emits the programs and updates of a launch once as the bodies
/// of loops, so replay repeats the recorded sections. It covers every order of programs with no update, one update or
/// several updates.
pub(super) struct StoreSynchronization {
    /// Load whose store is deferred, used to attribute synchronization failures.
    instruction: InstructionId,

    /// Whether two blocks compute each result together.
    pair: bool,

    /// Steps in emission order.
    actions: Vec<StoreAction>,
}

impl StoreSynchronization {
    /// Starts an empty record for the deferred store of `instruction`.
    pub(super) fn new(instruction: InstructionId, pair: bool) -> Self {
        Self { instruction, pair, actions: Vec::new() }
    }

    /// Returns the load whose store is deferred.
    pub(super) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Appends the next step in emission order.
    pub(super) fn record(&mut self, action: StoreAction) {
        self.actions.push(action);
    }

    /// Checks that no product overwrites a result before the second warpgroup has read it and that the final drain
    /// stores the last result before the release.
    pub(super) fn simulate(&self) -> Result<(), SynchronizationError> {
        let sections = self
            .actions
            .split_inclusive(|action| {
                matches!(
                    action,
                    StoreAction::BeginProgram
                        | StoreAction::BeginUpdates
                        | StoreAction::EndUpdates
                        | StoreAction::BeginDrain
                )
            })
            .collect::<Vec<_>>();
        let markers = sections.iter().filter_map(|section| section.last().copied()).collect::<Vec<_>>();
        let [program, updates, rest, drain] = match (&markers[..], &sections[..]) {
            ([StoreAction::BeginProgram, StoreAction::BeginDrain, _], &[_, program, drain]) => {
                [program, &[], &[], drain]
            }
            (
                [
                    StoreAction::BeginProgram,
                    StoreAction::BeginUpdates,
                    StoreAction::EndUpdates,
                    StoreAction::BeginDrain,
                    _,
                ],
                &[_, program, updates, rest, drain],
            ) => [program, updates, rest, drain],
            _ => {
                return Err(SynchronizationError::Barrier {
                    instruction: self.instruction,
                    reason: "requires one recorded program and a final drain",
                });
            }
        };

        // The last launch contains each ordered pair of these update counts in consecutive programs.
        for launch in [&[][..], &[0], &[1], &[2], &[0, 0, 1, 0, 2, 1, 1, 2, 2, 0]] {
            let mut halves = StoreHalves::default();
            for (index, &count) in launch.iter().enumerate() {
                let current = index % 2;
                self.replay(&mut halves, program, current)?;

                // A program without masked updates has no section to repeat.
                let count = if updates.is_empty() { 0 } else { count };
                for _ in 0..count {
                    self.replay(&mut halves, updates, 1 - current)?;

                    // The updates replace rows of the full result, so its store cannot follow any of them.
                    if halves.pending.is_some() {
                        return Err(SynchronizationError::Barrier {
                            instruction: self.instruction,
                            reason: "leaves a deferred result pending after a masked update",
                        });
                    }
                }

                self.replay(&mut halves, rest, current)?;
            }
            self.replay(&mut halves, drain, launch.len() % 2)?;
        }

        Ok(())
    }

    /// Applies the steps of one section, whose products write the half at `current`.
    fn replay(
        &self,
        halves: &mut StoreHalves,
        actions: &[StoreAction],
        current: usize,
    ) -> Result<(), SynchronizationError> {
        let opposite = 1 - current;
        for action in actions {
            let error = match action {
                StoreAction::Multiply => {
                    let idle = halves.states[current] == StoreHalf::Idle && halves.pending != Some(current);
                    halves.states[current] = StoreHalf::Writing;
                    (!idle).then_some("overwrites a tensor memory half before its result is stored")
                }
                StoreAction::Wait => {
                    if halves.states[current] == StoreHalf::Writing {
                        halves.states[current] = StoreHalf::Written;
                    }
                    None
                }
                StoreAction::Defer => {
                    let complete = halves.states[current] == StoreHalf::Idle && halves.pending.is_none();
                    halves.pending = Some(current);
                    (!complete).then_some("defers a result before it is complete or the previous one is stored")
                }
                StoreAction::Load => match halves.pending.take() {
                    Some(half) => {
                        let visible = half == opposite && halves.states[half] == StoreHalf::Idle;
                        halves.states[half] = StoreHalf::Reading;
                        (!visible).then_some("stores a deferred result from the wrong tensor memory half")
                    }
                    None => None,
                },
                StoreAction::Join => {
                    for state in &mut halves.states {
                        *state = match *state {
                            StoreHalf::Written => StoreHalf::Idle,
                            StoreHalf::Reading if self.pair => StoreHalf::Read,
                            StoreHalf::Reading => StoreHalf::Idle,
                            state @ (StoreHalf::Idle | StoreHalf::Writing | StoreHalf::Read) => state,
                        };
                    }
                    None
                }
                StoreAction::JoinPair => {
                    for state in &mut halves.states {
                        if *state == StoreHalf::Read {
                            *state = StoreHalf::Idle;
                        }
                    }
                    None
                }
                StoreAction::Release => {
                    let idle = halves.states == [StoreHalf::Idle; 2] && halves.pending.is_none();
                    (!idle).then_some("releases tensor memory before the last result is stored")
                }
                StoreAction::BeginProgram
                | StoreAction::BeginUpdates
                | StoreAction::EndUpdates
                | StoreAction::BeginDrain => None,
            };
            if let Some(reason) = error {
                return Err(SynchronizationError::Barrier { instruction: self.instruction, reason });
            }
        }

        Ok(())
    }
}

/// Use of one tensor memory half by a product or by the store of its result.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum StoreHalf {
    /// No thread or product accesses the half. It can still hold a pending result.
    #[default]
    Idle,

    /// Products write the half.
    Writing,

    /// The matrix issuer has waited for the products, but the other threads cannot read the result yet.
    Written,

    /// The second warpgroup reads the half.
    Reading,

    /// This block has finished its reads. Products of the pair write to both blocks, so the peer must finish as well.
    Read,
}

/// Replay state of both tensor memory halves.
#[derive(Default)]
struct StoreHalves {
    /// Current use of each half.
    states: [StoreHalf; 2],

    /// Half that holds a result whose store has not started.
    pending: Option<usize>,
}

/// Checks that a transaction barrier can count the bytes that it expects and that the copies transfer exactly as many.
pub(super) fn check_transaction(
    instruction: InstructionId,
    expected: usize,
    transferred: usize,
) -> Result<(), SynchronizationError> {
    if expected != transferred || !expected.is_multiple_of(16) || expected >= 1 << 20 {
        return Err(SynchronizationError::Copy { instruction, reason: "requires matching aligned transaction bytes" });
    }
    Ok(())
}

/// Pending readers of a single physical slot. The matrix issuer and computation warps both wait for the input. The
/// computation warps and copy issuer both wait for a completed sum before reusing its slot. Full generations catch
/// stale waits even when their native parity agrees.
#[derive(Copy, Clone, Default)]
struct ProductSlot {
    /// Next generation that may be published, counting all rotations even when the barrier parity repeats.
    next_generation: usize,

    /// Readers still waiting for the current generation. The second flag tracks an additional wait by the computation
    /// warps for input data or by the copy issuer for a slot it will reuse.
    readers: [bool; 2],
}

impl ProductSlot {
    /// Publishes a generation or consumes one of its outstanding waits. The first reader observes a completion that the
    /// computation warps need. With separate projections the copy issuer can be the only reader of a release before
    /// reuse. A copied slot needs another reader only if the computation warps also read the input.
    fn apply(
        &mut self,
        instruction: InstructionId,
        action: ProductAction,
        generation: usize,
        observed: bool,
        reused: bool,
    ) -> Result<(), SynchronizationError> {
        if action.is_wait() {
            let reader = usize::from(matches!(action, ProductAction::WaitForReuse | ProductAction::WaitForData));

            if self.next_generation != generation + 1 || !self.readers[reader] {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "wait names a stale or unissued product generation",
                });
            }

            self.readers[reader] = false;
        } else {
            if self.next_generation != generation || self.readers != [false; 2] {
                return Err(SynchronizationError::Barrier {
                    instruction,
                    reason: "reuses an unobserved product generation",
                });
            }

            self.next_generation += 1;

            let shared =
                matches!(action, ProductAction::Copy { .. } | ProductAction::Accumulate | ProductAction::Release);

            self.readers = [observed && action != ProductAction::Release, shared && reused];
        }

        Ok(())
    }
}

/// One checked access, retaining physical ranges derived by canonical array addressing.
#[derive(Clone, Debug)]
struct Access {
    /// Canonical owner shared by aliases.
    value: ValueId,

    /// Physical byte ranges selected within that owner.
    ranges: Arc<[Range<usize>]>,

    /// Whether the access changes selected memory.
    writes: bool,
}

impl Access {
    /// Ordinary accesses cannot use a tensor memory root, even before allocation or after release.
    fn validate_storage(
        &self,
        tensor_roots: &BTreeSet<ValueId>,
        instruction: InstructionId,
    ) -> Result<(), SynchronizationError> {
        if tensor_roots.contains(&self.value) {
            return Err(SynchronizationError::TensorMemory {
                value: self.value,
                instruction,
                reason: "requires a tensor memory operation",
            });
        }
        Ok(())
    }

    /// A pending copy permits concurrent reads of its source and reserves its entire destination.
    fn conflicts_with(&self, copy: &PendingCopy) -> bool {
        self.overlaps(&copy.destination) || self.writes && self.overlaps(&copy.source)
    }

    /// Returns whether two canonical selections address any common physical bytes of the same storage owner.
    fn overlaps(&self, other: &Self) -> bool {
        self.value == other.value
            && self
                .ranges
                .iter()
                .any(|left| other.ranges.iter().any(|right| left.start < right.end && right.start < left.end))
    }
}

/// One pending native copy whose source and destination remain reserved.
#[derive(Clone, Debug)]
struct PendingCopy {
    /// Instruction that created the reservation.
    instruction: InstructionId,

    /// Source bytes that cannot be overwritten before completion.
    source: Access,

    /// Destination bytes that cannot be accessed before completion.
    destination: Access,
}

/// One live transaction barrier, retaining its exact arrival and byte contract and reserved transfer selections.
#[derive(Clone, Debug)]
struct TransactionBarrier {
    /// Instruction that created the reservation.
    instruction: InstructionId,

    /// Thread that initialized this object before publishing it to the CTA.
    initialized_by: u32,

    /// Whether a CTA barrier has made initialization visible to the remaining participants.
    initialization_published: bool,

    /// Whether a cluster barrier has made initialization visible to the other CTA.
    cluster_published: bool,

    /// Number of arrivals required by each generation.
    arrival_count: u32,

    /// Monotonically increasing generation. Native parity alone cannot identify stale waits.
    generation: u64,

    /// Arrivals recorded for the current generation.
    arrivals: u32,

    /// Total bytes promised by those arrivals.
    expected_bytes: usize,

    /// Total bytes covered by issued transfers.
    transferred_bytes: usize,

    /// Transfers whose completion and visibility are acquired by a matching wait.
    copies: Vec<PendingCopy>,

    /// Threads that have waited on this barrier since the last CTA barrier. Each of them can still execute its wait
    /// after another one has observed the completion.
    waiters: Vec<usize>,

    /// Whether the owner has invalidated this barrier.
    invalidated: bool,
}

impl TransactionBarrier {
    /// Returns whether a thread other than `thread` can still execute a wait on this barrier.
    fn waits_elsewhere(&self, thread: usize) -> bool {
        self.waiters.iter().any(|waiter| *waiter != thread)
    }

    /// Looks up an initialized transaction barrier that is visible to this thread.
    fn lookup(
        transactions: &mut BTreeMap<ValueId, Self>,
        barrier: ValueId,
        thread: usize,
        instruction: InstructionId,
    ) -> Result<&mut Self, SynchronizationError> {
        let state = transactions.get_mut(&barrier).ok_or(SynchronizationError::TransactionBarrier {
            barrier,
            instruction,
            reason: "is not initialized",
        })?;

        if state.invalidated {
            return Err(SynchronizationError::TransactionBarrier { barrier, instruction, reason: "is invalidated" });
        }

        if state.initialized_by != thread as u32 && !state.initialization_published {
            return Err(SynchronizationError::TransactionBarrier {
                barrier,
                instruction,
                reason: "initialization is not published to this thread",
            });
        }

        Ok(state)
    }
}

/// Completion identity attached only to accesses made by an asynchronous operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Completion {
    /// Generation of a committed copy group.
    Copy(usize),

    /// Canonical barrier owner and its monotonic generation.
    Transaction(ValueId, u64),

    /// FIFO WGMMA group number within the one declared warpgroup.
    Wgmma(u64),

    /// One canonical tensor memory completion token.
    Tensor(ValueId),
}

/// Input reservations for one collectively issued matrix operation.
#[derive(Clone, Debug)]
struct PendingWgmma<'o> {
    /// Instruction that created the reservation.
    instruction: InstructionId,

    /// Shared input selections whose contents must remain stable until completion.
    sources: [&'o Access; 2],

    /// Logical accumulator whose ordinary accesses must wait for asynchronous completion.
    destination: &'o Access,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{AtomId, DataType, Layout, RegionId, StridedLayout};

    use crate::kernels::gpu::scheduling::{WarpLayout, WarpRole};

    use super::StoreAction::{
        BeginDrain, BeginProgram, BeginUpdates, Defer, EndUpdates, Join, JoinPair, Load, Multiply, Release, Wait,
    };
    use super::SynchronizationEvent::{AllocateTensorColumns, DeallocateTensorColumns, InitializeSignals, SignalPeer};
    use super::*;

    /// Identifies a source instruction in the fixture's single canonical region.
    fn instruction(index: usize) -> InstructionId {
        InstructionId::new(RegionId::new(0), index)
    }

    /// Identifies a buffer owned by lowering in the same canonical region.
    fn value(index: usize) -> ValueId {
        ValueId::new(RegionId::new(0), AtomId::new(index))
    }

    /// Selects an exact byte interval in the fixture's byte buffers.
    fn transform(start: usize, size: usize) -> ArrayReferenceTransform {
        ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(start, size, 1)] }
    }

    /// Returns the roles of a block with `rows` computation threads, a matrix warp and a copy warp.
    fn specialized_roles(rows: u32) -> ProductRoles {
        ProductRoles::separate(AccumulatorStorage::TensorMemory, rows)
    }

    /// Declares both byte buffers and auxiliary scratch for an independent copy.
    fn fixture(participants: u32) -> CtaSynchronization {
        with_storage(participants, [])
    }

    /// Adds or replaces a fixture's storage before checking its addressing.
    fn with_storage<const N: usize>(participants: u32, extra: [(ValueId, ArrayType); N]) -> CtaSynchronization {
        let bytes = ArrayType::new_static(DataType::U8, [16]);
        let mut storage = HashMap::from([(value(0), bytes.clone()), (value(1), bytes.clone()), (value(3), bytes)]);
        storage.extend(extra);
        CtaSynchronization::new(NonZeroU32::new(participants).unwrap(), storage).unwrap()
    }

    /// Records initialization by the elected thread, CTA publication and a pending 16-byte TMA transfer.
    fn issue_transaction(
        synchronization: &mut CtaSynchronization,
        index: usize,
        destination: ValueId,
        barrier: ValueId,
    ) {
        synchronization
            .record(0, instruction(index), SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 })
            .unwrap();
        collective(synchronization, index + 1, SynchronizationEvent::Barrier { site: index });
        synchronization
            .record(0, instruction(index + 2), SynchronizationEvent::ArriveExpectTransaction { barrier, bytes: 16 })
            .unwrap();
        synchronization
            .record(
                0,
                instruction(index + 3),
                SynchronizationEvent::TmaCopy {
                    barrier,
                    source: (value(0), transform(0, 16)),
                    destination: (destination, transform(0, 16)),
                },
            )
            .unwrap();
    }

    /// Leaves one TMA transfer outstanding on the first transaction barrier.
    fn transaction_plan(participants: u32) -> CtaSynchronization {
        let mut synchronization = fixture(participants);
        issue_transaction(&mut synchronization, 0, value(1), value(2));
        synchronization
    }

    /// Records a uniform collective at one canonical instruction for every declared participant.
    fn collective(synchronization: &mut CtaSynchronization, index: usize, event: SynchronizationEvent) {
        synchronization.record_uniform(instruction(index), event).unwrap();
    }

    /// Returns a cluster barrier that orders all memory.
    fn cluster_barrier(site: usize) -> SynchronizationEvent {
        SynchronizationEvent::ClusterBarrier { site, order: ClusterOrder::Global }
    }

    /// Uses both byte buffers as shared inputs and a separate accumulator.
    fn matrix_issue() -> SynchronizationEvent {
        SynchronizationEvent::WgmmaIssue {
            accumulator: value(2),
            left: (value(0), transform(0, 16)),
            right: (value(1), transform(0, 16)),
        }
    }

    /// Records one committed matrix group with its required fences.
    fn matrix_plan() -> CtaSynchronization {
        let mut synchronization = with_storage(128, [(value(2), ArrayType::new_static(DataType::U8, [16]))]);
        collective(&mut synchronization, 0, SynchronizationEvent::AsyncProxyFence);
        collective(&mut synchronization, 1, SynchronizationEvent::WgmmaFence { accumulator: value(2) });
        collective(&mut synchronization, 2, matrix_issue());
        collective(&mut synchronization, 3, SynchronizationEvent::WgmmaCommit);
        synchronization
    }

    /// Declares tensor memory storage and completes its allocating warp's CTA publication.
    fn tensor_plan() -> CtaSynchronization {
        let mut synchronization = with_storage(
            128,
            [
                (value(2), ArrayType::new_static(DataType::F32, [128, 8])),
                (value(3), ArrayType::new_static(DataType::F32, [128, 8])),
                (value(4), ArrayType::new_static(DataType::F8E8M0FNU, [16])),
            ],
        );
        for thread in 0..32 {
            synchronization
                .record(thread, instruction(0), SynchronizationEvent::AllocateTensorMemory { value: value(2) })
                .unwrap();
        }
        collective(&mut synchronization, 1, SynchronizationEvent::Barrier { site: 0 });
        synchronization
    }

    /// Allocates and publishes one tile of scales copied from shared memory.
    fn tensor_scale(synchronization: &mut CtaSynchronization, start: usize, destination: ValueId, token: ValueId) {
        for thread in 0..32 {
            synchronization
                .record(thread, instruction(start), SynchronizationEvent::AllocateTensorMemory { value: destination })
                .unwrap();
        }
        collective(synchronization, start + 1, SynchronizationEvent::Barrier { site: start + 1 });

        synchronization
            .record(
                0,
                instruction(start + 2),
                SynchronizationEvent::CopyTensorMemory { token, source: (value(0), transform(0, 16)), destination },
            )
            .unwrap();
        synchronization
            .record(0, instruction(start + 3), SynchronizationEvent::CommitTensorMemory { token })
            .unwrap();
        synchronization
            .record(0, instruction(start + 4), SynchronizationEvent::WaitTensorMemory { token })
            .unwrap();
        collective(synchronization, start + 5, SynchronizationEvent::Barrier { site: start + 5 });
    }

    /// Records an issue, commit and wait by the elected thread followed by CTA publication.
    fn tensor_completion(synchronization: &mut CtaSynchronization, start: usize, token: ValueId, accumulate: bool) {
        let issuer = synchronization.roles().issuers().start;
        synchronization
            .record(
                issuer,
                instruction(start),
                SynchronizationEvent::IssueTensorMemory {
                    token,
                    destination: value(2),
                    left: (value(0), transform(0, 16)),
                    right: (value(1), transform(0, 16)),
                    accumulate,
                    scales: None,
                    metadata: None,
                },
            )
            .unwrap();
        synchronization
            .record(issuer, instruction(start + 1), SynchronizationEvent::CommitTensorMemory { token })
            .unwrap();
        synchronization
            .record(issuer, instruction(start + 2), SynchronizationEvent::WaitTensorMemory { token })
            .unwrap();
        collective(synchronization, start + 3, SynchronizationEvent::Barrier { site: start });
    }

    /// Records the allocating warp's collective release.
    fn tensor_release(synchronization: &mut CtaSynchronization, index: usize) {
        for thread in 0..32 {
            synchronization
                .record(thread, instruction(index), SynchronizationEvent::ReleaseTensorMemory { value: value(2) })
                .unwrap();
        }
    }

    /// Rebuilds a variant of a complete recording through the same validation as the original.
    fn replay_with(
        original: &CtaSynchronization,
        mut edit: impl FnMut(&mut CtaSynchronization, u32, InstructionId, &mut SynchronizationEvent) -> bool,
    ) -> CtaSynchronization {
        let mut result = CtaSynchronization::new(original.participants(), original.storage.clone())
            .unwrap()
            .with_roles(original.roles.clone());
        for (thread, events) in original.events.iter().enumerate() {
            for index in events {
                let (instruction, event) = &original.records[*index].operation;
                let mut event = event.clone();
                if edit(&mut result, thread as u32, *instruction, &mut event) {
                    result.record(thread as u32, *instruction, event).unwrap();
                }
            }
        }
        result
    }

    /// Adds a write after publication while the elected thread's issue is pending.
    fn with_cluster_write(
        synchronization: &CtaSynchronization,
        writer: u32,
        transform: ArrayReferenceTransform,
    ) -> CtaSynchronization {
        replay_with(synchronization, |result, thread, source, event| {
            if thread == writer && source == instruction(2) {
                result.record(writer, source, event.clone()).unwrap();
                let write = SynchronizationEvent::Access {
                    value: value(0),
                    transform: transform.clone(),
                    mode: ReferenceAccessMode::Write,
                };
                result.record(writer, instruction(12), write).unwrap();
                return false;
            }
            true
        })
    }

    #[test]
    fn test_synchronization_error_instruction() {
        assert_eq!(SynchronizationError::CopyAlignment.instruction(), None);
        let stalled =
            SynchronizationError::Deadlock { waiting: vec![(1, 0, instruction(17)), (2, 1, instruction(19))] };
        assert_eq!(stalled.instruction(), Some(instruction(17)));
        let error = tensor_plan().simulate().unwrap_err();
        assert_eq!(error.instruction(), Some(instruction(0)));
    }

    #[test]
    fn test_cta_synchronization_new() {
        assert_eq!(fixture(1).simulate(), Ok(vec![]));
        assert_eq!(
            CtaSynchronization::new(NonZeroU32::new(1025).unwrap(), HashMap::new()).unwrap_err(),
            SynchronizationError::Limit { resource: "participant", maximum: 1024 },
        );
    }

    #[test]
    fn test_cta_synchronization_participants() {
        assert_eq!(fixture(128).participants(), NonZeroU32::new(128).unwrap());
    }

    #[test]
    fn test_cta_synchronization_validate_block_barrier() {
        let synchronization = fixture(160);
        assert_eq!(synchronization.validate_block_barrier(instruction(1), &(0..160)), Ok(()));
        for active in [0..128, 128..160, 0..1] {
            assert_eq!(
                synchronization.validate_block_barrier(instruction(1), &active),
                Err(SynchronizationError::Barrier {
                    instruction: instruction(1),
                    reason: "requires every thread of the block to reach it",
                }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_needs_barrier() {
        let mut synchronization = fixture(2);
        assert!(!synchronization.needs_barrier());
        synchronization.record(0, instruction(0), SynchronizationEvent::CommitGroup).unwrap();
        assert!(synchronization.needs_barrier());
        synchronization.record(1, instruction(0), SynchronizationEvent::CommitGroup).unwrap();
        collective(&mut synchronization, 1, SynchronizationEvent::PipelineBarrier { site: 1, remaining: 1 });
        assert!(!synchronization.needs_barrier());
        collective(&mut synchronization, 2, SynchronizationEvent::WaitGroup { remaining: 0 });
        assert!(synchronization.needs_barrier());
        collective(&mut synchronization, 3, SynchronizationEvent::Barrier { site: 3 });
        assert!(!synchronization.needs_barrier());
    }

    #[test]
    fn test_cta_synchronization_repeat() {
        let mut synchronization = fixture(4);
        let (barrier, bytes) = (value(2), 16);
        let arrival = |bytes| SynchronizationEvent::ArriveExpectTransaction { barrier, bytes };
        synchronization.record(0, instruction(0), arrival(8)).unwrap();
        synchronization.record(2, instruction(1), arrival(8)).unwrap();
        collective(&mut synchronization, 2, SynchronizationEvent::Barrier { site: 0 });
        assert_eq!(synchronization.record_count(), 3);
        synchronization
            .repeat(1..3, |event| {
                if let SynchronizationEvent::ArriveExpectTransaction { bytes: expected, .. } = event {
                    *expected = bytes;
                }
            })
            .unwrap();
        assert_eq!(synchronization.record_count(), 5);
        assert_eq!(synchronization.events, [vec![0, 2, 4], vec![2, 4], vec![1, 2, 3, 4], vec![2, 4]]);
        assert_eq!(synchronization.records[3].operation, (instruction(1), arrival(bytes)));
        assert_eq!(synchronization.records[4].operation, synchronization.records[2].operation);
    }

    #[test]
    fn test_cta_synchronization_record() {
        let mut synchronization = fixture(1);
        assert_eq!(synchronization.record(0, instruction(0), SynchronizationEvent::CommitGroup), Ok(()));

        let error = synchronization
            .record(1, instruction(1), SynchronizationEvent::WaitGroup { remaining: 0 })
            .unwrap_err();
        assert_eq!(error, SynchronizationError::Thread { thread: 1, participants: 1 });
        assert_eq!(error.to_string(), "thread 1 is outside the declared CTA participant range 0..1");

        let error = synchronization
            .record(
                0,
                instruction(1),
                SynchronizationEvent::Access {
                    value: value(2),
                    transform: transform(0, 4),
                    mode: ReferenceAccessMode::Read,
                },
            )
            .unwrap_err();
        assert_eq!(error, SynchronizationError::Storage { value: value(2) });

        let error = synchronization
            .record(
                0,
                instruction(1),
                SynchronizationEvent::Access {
                    value: value(0),
                    transform: transform(0, 4),
                    mode: ReferenceAccessMode::AtomicAccumulate,
                },
            )
            .unwrap_err();
        assert_eq!(error, SynchronizationError::AccessMode { mode: ReferenceAccessMode::AtomicAccumulate });
    }

    #[test]
    fn test_cta_synchronization_record_copy_alignment() {
        for width in [4, 8, 16] {
            assert_eq!(
                fixture(1).record(
                    0,
                    instruction(0),
                    SynchronizationEvent::AsyncCopy {
                        source: (value(0), transform(0, width)),
                        destination: (value(1), transform(0, width)),
                    },
                ),
                Ok(()),
            );
        }
        for (start, source_width, destination_width) in [(1, 4, 4), (0, 3, 3), (0, 4, 8)] {
            let error = fixture(1)
                .record(
                    0,
                    instruction(0),
                    SynchronizationEvent::AsyncCopy {
                        source: (value(0), transform(start, source_width)),
                        destination: (value(1), transform(0, destination_width)),
                    },
                )
                .unwrap_err();
            assert_eq!(error, SynchronizationError::CopyAlignment);
            assert_eq!(
                error.to_string(),
                "async copy requires matching contiguous aligned 4-, 8-, or 16-byte selections",
            );
        }
    }

    #[test]
    fn test_cta_synchronization_record_overlapping_copy() {
        let mut synchronization = fixture(1);
        let selection = (value(0), transform(0, 4));
        for event in [
            SynchronizationEvent::AsyncCopy { source: selection.clone(), destination: selection.clone() },
            SynchronizationEvent::TmaCopy {
                barrier: value(2),
                source: selection.clone(),
                destination: selection.clone(),
            },
        ] {
            assert_eq!(
                synchronization.record(0, instruction(0), event),
                Err(SynchronizationError::Copy {
                    instruction: instruction(0),
                    reason: "requires disjoint source and destination selections",
                }),
            );
        }
        assert_eq!(synchronization.simulate(), Ok(vec![]));
    }

    #[test]
    fn test_cta_synchronization_record_distributed_copy() {
        let mut synchronization = with_storage(2, [(value(0), ArrayType::new_static(DataType::U8, [4, 4]))]);
        let selected = (
            value(0),
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1), ArraySliceAxis::new(0, 2, 1)] },
        );
        let event =
            SynchronizationEvent::DistributedCopy { source_block: 1, source: selected.clone(), destination: selected };
        assert_eq!(
            synchronization.record(0, instruction(2), event),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(2),
                reason: "requires contiguous source and destination selections",
            }),
        );
        let mismatch = SynchronizationEvent::DistributedCopy {
            source_block: 1,
            source: (value(1), transform(0, 4)),
            destination: (value(1), transform(0, 8)),
        };
        assert_eq!(
            synchronization.record(0, instruction(3), mismatch),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(3),
                reason: "requires matching source and destination byte counts",
            }),
        );

        // A thread can take part in an exchange without copying anything.
        let empty = SynchronizationEvent::DistributedCopy {
            source_block: 1,
            source: (value(1), transform(0, 0)),
            destination: (value(1), transform(0, 0)),
        };
        assert_eq!(synchronization.record(0, instruction(4), empty), Ok(()));
    }

    #[test]
    fn test_cta_synchronization_record_transaction_selections() {
        assert_eq!(
            fixture(1).record(
                0,
                instruction(0),
                SynchronizationEvent::InitializeBarrier { barrier: value(2), arrival_count: 0 },
            ),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(0),
                reason: "requires a positive arrival count",
            }),
        );
        for size in [0, 8] {
            assert_eq!(
                fixture(1).record(
                    0,
                    instruction(0),
                    SynchronizationEvent::TmaCopy {
                        barrier: value(2),
                        source: (value(0), transform(0, 16)),
                        destination: (value(1), transform(0, size)),
                    },
                ),
                Err(SynchronizationError::TransactionBarrier {
                    barrier: value(2),
                    instruction: instruction(0),
                    reason: "requires matching non-empty transfer selections",
                }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_record_wgmma_membership_and_wait_count() {
        let mut incomplete = fixture(127);
        assert_eq!(
            incomplete.record(0, instruction(0), SynchronizationEvent::AsyncProxyFence),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(0),
                reason: "requires exactly one complete 128-thread warpgroup",
            }),
        );

        let mut complete = fixture(128);
        assert_eq!(
            complete.record(0, instruction(0), SynchronizationEvent::WgmmaWait { remaining: 8 }),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(0),
                reason: "wait group count must be in [0, 7]",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_record_tensor_memory_membership() {
        let mut synchronization = tensor_plan();
        assert_eq!(
            synchronization.record(32, instruction(2), SynchronizationEvent::ReleaseTensorMemory { value: value(2) }),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(2),
                reason: "allocation and release require the first warp",
            }),
        );
        assert_eq!(
            synchronization.record(1, instruction(2), SynchronizationEvent::WaitTensorMemory { token: value(3) }),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(2),
                reason: "issue, commit, and wait require the elected CTA thread",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_record_specialized_warps() {
        let copy = SynchronizationEvent::AsyncCopy {
            source: (value(0), transform(0, 16)),
            destination: (value(1), transform(0, 16)),
        };
        assert_eq!(fixture(192).record(159, instruction(0), copy.clone()), Ok(()));

        // With specialization the issue warp no longer copies tiles or stores results.
        let mut synchronization = fixture(192).with_roles(specialized_roles(128));
        assert_eq!(
            synchronization.record(159, instruction(0), copy),
            Err(SynchronizationError::Copy {
                instruction: instruction(0),
                reason: "asynchronous copies require the last warp of a specialized CTA",
            }),
        );
        assert_eq!(
            synchronization.record(128, instruction(1), SynchronizationEvent::StoreTensorMemory { value: value(3) }),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(1),
                reason: "requires a computation warp in a 128-thread or specialized CTA",
            }),
        );

        let read = SynchronizationEvent::Access {
            value: value(1),
            transform: transform(0, 16),
            mode: ReferenceAccessMode::Read,
        };
        assert_eq!(
            synchronization.record(160, instruction(2), read),
            Err(SynchronizationError::Copy {
                instruction: instruction(2),
                reason: "ordinary tile accesses require a computation warp",
            }),
        );

        // The computation threads cannot wait here, neither one of them nor all together.
        for threads in [0..1, 0..128] {
            let wait = SynchronizationEvent::WaitTensorMemory { token: value(4) };
            assert_eq!(
                synchronization.record_threads(threads, instruction(3), wait),
                Err(SynchronizationError::TensorMemory {
                    value: value(4),
                    instruction: instruction(3),
                    reason: "issue, commit, and wait require the elected CTA thread",
                }),
            );
        }

        // A second group of row warps moves the matrix warp past both groups.
        for (threads, issuer) in [(192, 128), (320, 256)] {
            let mut synchronization = fixture(threads).with_roles(specialized_roles(issuer));
            let wait = SynchronizationEvent::WaitTensorMemory { token: value(4) };
            assert_eq!(synchronization.record(issuer, instruction(3), wait), Ok(()));
        }
    }

    #[test]
    fn test_cta_synchronization_record_copy_warp() {
        // Ring copies of a product with a deferred store come from the last warp of the first warpgroup.
        let copy = SynchronizationEvent::AsyncCopy {
            source: (value(0), transform(0, 16)),
            destination: (value(1), transform(0, 16)),
        };
        let deferred = ProductRoles::shared(AccumulatorStorage::TensorMemory, 128).with_store_warpgroup();
        let hopper = ProductRoles::separate(AccumulatorStorage::Registers, 128);
        let warps = ProductRoles::separate(AccumulatorStorage::Registers, 64);
        for (roles, copies) in [(deferred, 96..128), (hopper, 128..160), (warps, 64..96)] {
            // The producers that lowering selects must satisfy the check for every count.
            let mut synchronization = fixture(roles.threads()).with_roles(roles.clone());
            for count in [32, 64, roles.threads()] {
                let producers = roles.copy_threads(count);
                assert_eq!(producers, copies);
                let producers = producers.start as usize..producers.end as usize;
                assert_eq!(synchronization.record_threads(producers, instruction(0), copy.clone()), Ok(()));
            }

            for thread in [copies.start - 1, copies.end].into_iter().filter(|&thread| thread < roles.threads()) {
                assert_eq!(
                    synchronization.record(thread, instruction(1), copy.clone()),
                    Err(SynchronizationError::Copy {
                        instruction: instruction(1),
                        reason: "asynchronous copies require the last warp of a specialized CTA",
                    }),
                );
            }
        }
    }

    #[test]
    fn test_cta_synchronization_record_accumulator_storage() {
        // A block larger than one warpgroup holds the sums of one family only.
        let deferred = ProductRoles::shared(AccumulatorStorage::TensorMemory, 128).with_store_warpgroup();
        for roles in [specialized_roles(128), specialized_roles(256), deferred] {
            let mut synchronization = fixture(roles.threads()).with_roles(roles);
            assert_eq!(
                synchronization.record_threads(0..128, instruction(0), SynchronizationEvent::WgmmaCommit),
                Err(SynchronizationError::Wgmma {
                    instruction: instruction(0),
                    reason: "requires exactly one complete 128-thread warpgroup",
                }),
            );
        }

        let mut synchronization = fixture(160).with_roles(ProductRoles::separate(AccumulatorStorage::Registers, 128));
        assert_eq!(
            synchronization.record(0, instruction(0), SynchronizationEvent::StoreTensorMemory { value: value(3) }),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(0),
                reason: "requires a computation warp in a 128-thread or specialized CTA",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_record_selection_range_limit() {
        // The same logical slice occupies one contiguous range in the dense array and 4,097 in the padded one.
        let dense = ArrayType::new_static(DataType::U8, [4097]);
        let padded = dense.clone().with_layout(Layout::Strided(StridedLayout::new(vec![2])));
        let mut synchronization = with_storage(128, [(value(2), padded), (value(3), dense)]);
        synchronization
            .record(
                0,
                instruction(0),
                SynchronizationEvent::Access {
                    value: value(3),
                    transform: transform(0, 4097),
                    mode: ReferenceAccessMode::Read,
                },
            )
            .unwrap();

        // An issue implicitly writes the entire accumulator. Reject it before it enters the trace.
        assert_eq!(
            synchronization.record_uniform(instruction(1), matrix_issue()),
            Err(SynchronizationError::Limit { resource: "selection range", maximum: 4096 }),
        );
        assert_eq!(synchronization.simulate().unwrap(), vec![(0, instruction(0))]);
    }

    #[test]
    fn test_cta_synchronization_record_range_budget() {
        // A full column spans 4,096 disjoint byte ranges.
        let storage = HashMap::from([(value(0), ArrayType::new_static(DataType::U8, [4096, 2]))]);
        let mut synchronization = CtaSynchronization::new(NonZeroU32::new(128).unwrap(), storage).unwrap();
        let [first, column, remaining] = [1, 4096, 4095].map(|rows| ArrayReferenceTransform::Slice {
            axes: vec![ArraySliceAxis::new(0, rows, 1), ArraySliceAxis::new(1, 1, 1)],
        });
        let first = SynchronizationEvent::Access { value: value(0), transform: first, mode: ReferenceAccessMode::Read };
        synchronization.record(0, instruction(0), first).unwrap();
        for index in 1..16 {
            let read = SynchronizationEvent::Access {
                value: value(0),
                transform: column.clone(),
                mode: ReferenceAccessMode::Read,
            };
            synchronization.record(0, instruction(index), read).unwrap();
        }

        // The load exceeds the budget by one range. Rejecting it must leave all 4,095 remaining units available.
        let load = SynchronizationEvent::LoadTensorMemory { value: value(0), transform: column };
        assert_eq!(
            synchronization.record(0, instruction(16), load),
            Err(SynchronizationError::Limit { resource: "event", maximum: 65_536 }),
        );
        let read =
            SynchronizationEvent::Access { value: value(0), transform: remaining, mode: ReferenceAccessMode::Read };
        synchronization.record(0, instruction(16), read).unwrap();
        assert_eq!(
            synchronization.simulate().unwrap(),
            (0..17).map(|index| (0, instruction(index))).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn test_cta_synchronization_record_uniform() {
        // Sixteen short copy sequences exceed 65,536 thread events. Replay must preserve the idle threads' empty
        // groups, waits and publication even though the CTA records each uniform operation only once.
        let mut synchronization = fixture(1024);
        for index in 0..16 {
            synchronization
                .record(
                    0,
                    instruction(index),
                    SynchronizationEvent::AsyncCopy {
                        source: (value(0), transform(0, 4)),
                        destination: (value(1), transform(0, 4)),
                    },
                )
                .unwrap();
            collective(&mut synchronization, index, SynchronizationEvent::CommitGroup);
            collective(&mut synchronization, index, SynchronizationEvent::WaitGroup { remaining: 0 });
            collective(&mut synchronization, index, SynchronizationEvent::Barrier { site: 2 * index });
            synchronization
                .record(
                    0,
                    instruction(index),
                    SynchronizationEvent::Access {
                        value: value(1),
                        transform: transform(0, 4),
                        mode: ReferenceAccessMode::Read,
                    },
                )
                .unwrap();
            collective(&mut synchronization, index, SynchronizationEvent::Barrier { site: 2 * index + 1 });
        }

        let trace = synchronization.simulate().unwrap();
        assert_eq!(trace.len(), 65_568);
        assert_eq!(&trace[trace.len() - 1024..], (0..1024).map(|thread| (thread, instruction(15))).collect::<Vec<_>>());
    }

    #[test]
    fn test_cta_synchronization_record_uniform_limit() {
        let mut synchronization = fixture(1024);
        let read = SynchronizationEvent::Access {
            value: value(0),
            transform: transform(0, 4),
            mode: ReferenceAccessMode::Read,
        };
        for index in 0..64 {
            collective(&mut synchronization, index, read.clone());
        }
        assert_eq!(
            synchronization.record_uniform(instruction(64), read),
            Err(SynchronizationError::Limit { resource: "event", maximum: 65_536 }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate() {
        let mut synchronization = fixture(2);
        for thread in 0..2 {
            synchronization
                .record(
                    thread,
                    instruction(0),
                    SynchronizationEvent::AsyncCopy {
                        source: (value(0), transform(thread as usize * 4, 4)),
                        destination: (value(1), transform(thread as usize * 4, 4)),
                    },
                )
                .unwrap();
            synchronization.record(thread, instruction(1), SynchronizationEvent::CommitGroup).unwrap();
            synchronization
                .record(thread, instruction(2), SynchronizationEvent::WaitGroup { remaining: 0 })
                .unwrap();
            synchronization.record(thread, instruction(3), SynchronizationEvent::Barrier { site: 0 }).unwrap();
            synchronization
                .record(
                    thread,
                    instruction(4),
                    SynchronizationEvent::Access {
                        value: value(1),
                        transform: transform(0, 8),
                        mode: ReferenceAccessMode::Read,
                    },
                )
                .unwrap();
        }

        let expected = (0..5).flat_map(|index| [(0, instruction(index)), (1, instruction(index))]).collect::<Vec<_>>();
        assert_eq!(synchronization.simulate(), Ok(expected));
    }

    #[test]
    fn test_cta_synchronization_simulate_pending_access() {
        for (owner, mode) in [(value(0), ReferenceAccessMode::Write), (value(1), ReferenceAccessMode::Read)] {
            let mut synchronization = fixture(1);
            synchronization
                .record(
                    0,
                    instruction(0),
                    SynchronizationEvent::AsyncCopy {
                        source: (value(0), transform(0, 4)),
                        destination: (value(1), transform(0, 4)),
                    },
                )
                .unwrap();
            synchronization
                .record(
                    0,
                    instruction(1),
                    SynchronizationEvent::Access { value: owner, transform: transform(0, 4), mode },
                )
                .unwrap();
            assert_eq!(
                synchronization.simulate(),
                Err(SynchronizationError::PendingAccess { thread: 0, instruction: instruction(1), value: owner }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_wait_requires_commit_and_barrier() {
        let mut uncommitted = fixture(1);
        uncommitted
            .record(
                0,
                instruction(0),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 4)),
                    destination: (value(1), transform(0, 4)),
                },
            )
            .unwrap();
        uncommitted.record(0, instruction(1), SynchronizationEvent::WaitGroup { remaining: 0 }).unwrap();
        assert_eq!(
            uncommitted.simulate(),
            Err(SynchronizationError::PendingExit { instruction: instruction(0), thread: 0, copies: 1 }),
        );

        let mut unsynchronized = fixture(2);
        unsynchronized
            .record(
                0,
                instruction(0),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 4)),
                    destination: (value(1), transform(0, 4)),
                },
            )
            .unwrap();
        unsynchronized.record(0, instruction(1), SynchronizationEvent::CommitGroup).unwrap();
        unsynchronized.record(0, instruction(2), SynchronizationEvent::WaitGroup { remaining: 0 }).unwrap();
        unsynchronized.record(1, instruction(3), SynchronizationEvent::CommitGroup).unwrap();
        unsynchronized.record(1, instruction(4), SynchronizationEvent::CommitGroup).unwrap();
        unsynchronized
            .record(
                1,
                instruction(5),
                SynchronizationEvent::Access {
                    value: value(1),
                    transform: transform(0, 4),
                    mode: ReferenceAccessMode::Read,
                },
            )
            .unwrap();
        assert_eq!(
            unsynchronized.simulate(),
            Err(SynchronizationError::Race {
                value: value(1),
                first_thread: 0,
                first: instruction(0),
                second_thread: 1,
                second: instruction(5),
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_barrier_does_not_complete_copies() {
        let mut synchronization = fixture(2);
        synchronization
            .record(
                0,
                instruction(0),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 4)),
                    destination: (value(1), transform(0, 4)),
                },
            )
            .unwrap();
        synchronization.record(0, instruction(1), SynchronizationEvent::Barrier { site: 0 }).unwrap();
        synchronization.record(1, instruction(1), SynchronizationEvent::Barrier { site: 0 }).unwrap();
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::PendingBarrier { instruction: instruction(1), thread: 0, site: 0 }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_pipeline_barrier() {
        let mut synchronization = fixture(2);

        // The second thread commits empty groups. The first writes two disjoint selections of one root.
        for (index, start) in [(0, 0), (2, 8)] {
            synchronization
                .record(
                    0,
                    instruction(index),
                    SynchronizationEvent::AsyncCopy {
                        source: (value(0), transform(start, 8)),
                        destination: (value(1), transform(start, 8)),
                    },
                )
                .unwrap();
            collective(&mut synchronization, index + 1, SynchronizationEvent::CommitGroup);
        }
        collective(&mut synchronization, 4, SynchronizationEvent::WaitGroup { remaining: 1 });
        collective(&mut synchronization, 5, SynchronizationEvent::PipelineBarrier { site: 0, remaining: 1 });
        synchronization
            .record(
                1,
                instruction(6),
                SynchronizationEvent::Access {
                    value: value(1),
                    transform: transform(4, 4),
                    mode: ReferenceAccessMode::Read,
                },
            )
            .unwrap();
        collective(&mut synchronization, 7, SynchronizationEvent::PipelineBarrier { site: 1, remaining: 1 });
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::PendingExit { instruction: instruction(2), thread: 0, copies: 1 }),
        );

        let read = SynchronizationEvent::Access {
            value: value(1),
            transform: transform(12, 4),
            mode: ReferenceAccessMode::Read,
        };
        let mut early = synchronization.clone();
        early.record(1, instruction(8), read.clone()).unwrap();
        assert_eq!(
            early.simulate(),
            Err(SynchronizationError::PendingAccess { thread: 1, instruction: instruction(8), value: value(1) }),
        );

        collective(&mut synchronization, 8, SynchronizationEvent::WaitGroup { remaining: 0 });
        let mut unpublished = synchronization.clone();
        unpublished.record(1, instruction(9), read.clone()).unwrap();
        assert_eq!(
            unpublished.simulate(),
            Err(SynchronizationError::Race {
                value: value(1),
                first_thread: 0,
                first: instruction(2),
                second_thread: 1,
                second: instruction(9),
            }),
        );

        collective(&mut synchronization, 9, SynchronizationEvent::Barrier { site: 2 });
        synchronization.record(1, instruction(10), read).unwrap();
        let trace = synchronization.simulate().unwrap();
        assert_eq!(&trace[trace.len() - 3..], &[(0, instruction(9)), (1, instruction(9)), (1, instruction(10))]);
    }

    #[test]
    fn test_cta_synchronization_simulate_pipeline_membership() {
        let mut incomplete = fixture(2);
        incomplete.record(0, instruction(0), SynchronizationEvent::CommitGroup).unwrap();
        collective(&mut incomplete, 1, SynchronizationEvent::PipelineBarrier { site: 0, remaining: 1 });
        assert_eq!(
            incomplete.simulate(),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires matching copy group counts and generations in every thread",
            }),
        );

        // Equal outstanding counts cannot hide a missed generation by one participant.
        let mut stale = fixture(2);
        stale.record(0, instruction(0), SynchronizationEvent::CommitGroup).unwrap();
        stale.record(0, instruction(1), SynchronizationEvent::WaitGroup { remaining: 0 }).unwrap();
        collective(&mut stale, 2, SynchronizationEvent::CommitGroup);
        collective(&mut stale, 3, SynchronizationEvent::PipelineBarrier { site: 0, remaining: 1 });
        assert_eq!(
            stale.simulate(),
            Err(SynchronizationError::Barrier {
                instruction: instruction(3),
                reason: "requires matching copy group counts and generations in every thread",
            }),
        );

        let mut mismatch = fixture(2);
        collective(&mut mismatch, 0, SynchronizationEvent::CommitGroup);
        mismatch
            .record(0, instruction(1), SynchronizationEvent::PipelineBarrier { site: 0, remaining: 1 })
            .unwrap();
        mismatch.record(1, instruction(1), SynchronizationEvent::Barrier { site: 0 }).unwrap();
        assert_eq!(
            mismatch.simulate(),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires matching barrier kinds and wait depths in every thread",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_specialized_tile_reuse() {
        let mut synchronization = with_storage(192, [(value(2), ArrayType::new_static(DataType::F32, [128, 8]))])
            .with_roles(specialized_roles(128));

        for thread in 0..32 {
            synchronization
                .record(thread, instruction(0), SynchronizationEvent::AllocateTensorMemory { value: value(2) })
                .unwrap();
        }
        collective(&mut synchronization, 1, SynchronizationEvent::Barrier { site: 1 });

        // Two transfers reuse the same slot. Computation reads the first tile and a matrix issue consumes the second.
        let copy = SynchronizationEvent::AsyncCopy {
            source: (value(0), transform(0, 16)),
            destination: (value(1), transform(0, 16)),
        };
        synchronization.record(160, instruction(2), copy.clone()).unwrap();
        collective(&mut synchronization, 3, SynchronizationEvent::CommitGroup);
        collective(&mut synchronization, 4, SynchronizationEvent::WaitGroup { remaining: 0 });
        collective(&mut synchronization, 5, SynchronizationEvent::Barrier { site: 5 });

        let read = SynchronizationEvent::Access {
            value: value(1),
            transform: transform(0, 16),
            mode: ReferenceAccessMode::Read,
        };
        collective(&mut synchronization, 6, read);
        collective(&mut synchronization, 7, SynchronizationEvent::Barrier { site: 7 });

        synchronization.record(191, instruction(8), copy).unwrap();
        collective(&mut synchronization, 9, SynchronizationEvent::CommitGroup);
        collective(&mut synchronization, 10, SynchronizationEvent::WaitGroup { remaining: 0 });
        collective(&mut synchronization, 11, SynchronizationEvent::Barrier { site: 11 });

        collective(&mut synchronization, 12, SynchronizationEvent::StoreTensorMemory { value: value(2) });
        collective(&mut synchronization, 13, SynchronizationEvent::Barrier { site: 13 });
        tensor_completion(&mut synchronization, 14, value(3), true);
        tensor_release(&mut synchronization, 18);

        let trace = synchronization.simulate().unwrap();
        let readers = trace.iter().filter_map(|&(thread, id)| (id == instruction(6)).then_some(thread));
        assert_eq!(readers.collect::<Vec<_>>(), (0..128).collect::<Vec<_>>());
        let issuers = trace.iter().filter_map(|&(thread, id)| (id == instruction(14)).then_some(thread));
        assert_eq!(issuers.collect::<Vec<_>>(), [128]);

        // The copy warp must finish the first transfer, and every reader must finish before reuse.
        let pending = replay_with(&synchronization, |_, _, id, _| id != instruction(4));
        assert_eq!(
            pending.simulate(),
            Err(SynchronizationError::PendingBarrier { instruction: instruction(5), thread: 160, site: 5 }),
        );
        let raced = replay_with(&synchronization, |_, _, id, _| id != instruction(7));
        assert_eq!(
            raced.simulate(),
            Err(SynchronizationError::Race {
                value: value(1),
                first_thread: 0,
                first: instruction(6),
                second_thread: 191,
                second: instruction(8),
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_copy_depth() {
        let mut synchronization = fixture(1);
        for index in 0..8 {
            collective(&mut synchronization, index, SynchronizationEvent::CommitGroup);
        }

        let mut overflow = synchronization.clone();
        collective(&mut overflow, 8, SynchronizationEvent::CommitGroup);
        assert_eq!(
            overflow.simulate(),
            Err(SynchronizationError::Copy {
                instruction: instruction(8),
                reason: "exceeds eight outstanding committed copy groups",
            }),
        );

        assert_eq!(
            synchronization.record(0, instruction(8), SynchronizationEvent::WaitGroup { remaining: 8 }),
            Err(SynchronizationError::Copy {
                instruction: instruction(8),
                reason: "wait group count must be in [0, 7]",
            }),
        );

        collective(&mut synchronization, 8, SynchronizationEvent::WaitGroup { remaining: 7 });
        collective(&mut synchronization, 9, SynchronizationEvent::CommitGroup);
        collective(&mut synchronization, 10, SynchronizationEvent::WaitGroup { remaining: 0 });
        collective(&mut synchronization, 11, SynchronizationEvent::Barrier { site: 0 });
        assert_eq!(synchronization.simulate().unwrap(), (0..12).map(|i| (0, instruction(i))).collect::<Vec<_>>());
    }

    #[test]
    fn test_cta_synchronization_simulate_deadlock() {
        let mut divergent = fixture(2);
        divergent.record(0, instruction(0), SynchronizationEvent::Barrier { site: 0 }).unwrap();
        divergent.record(1, instruction(1), SynchronizationEvent::Barrier { site: 1 }).unwrap();
        assert_eq!(
            divergent.simulate(),
            Err(SynchronizationError::Deadlock { waiting: vec![(0, 0, instruction(0)), (1, 1, instruction(1))] }),
        );

        let mut missing = fixture(2);
        missing.record(0, instruction(0), SynchronizationEvent::Barrier { site: 0 }).unwrap();
        assert_eq!(missing.simulate(), Err(SynchronizationError::Deadlock { waiting: vec![(0, 0, instruction(0))] }));
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction() {
        let mut synchronization = transaction_plan(2);
        synchronization
            .record(0, instruction(4), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        for thread in 0..2 {
            synchronization.record(thread, instruction(5), SynchronizationEvent::Barrier { site: 1 }).unwrap();
        }
        synchronization
            .record(0, instruction(6), SynchronizationEvent::InvalidateBarrier { barrier: value(2) })
            .unwrap();
        for thread in 0..2 {
            synchronization.record(thread, instruction(7), SynchronizationEvent::Barrier { site: 2 }).unwrap();
        }
        synchronization
            .record(
                1,
                instruction(8),
                SynchronizationEvent::Access {
                    value: value(1),
                    transform: transform(0, 16),
                    mode: ReferenceAccessMode::Read,
                },
            )
            .unwrap();

        let expected = vec![
            (0, instruction(0)),
            (0, instruction(1)),
            (1, instruction(1)),
            (0, instruction(2)),
            (0, instruction(3)),
            (0, instruction(4)),
            (0, instruction(5)),
            (1, instruction(5)),
            (0, instruction(6)),
            (0, instruction(7)),
            (1, instruction(7)),
            (1, instruction(8)),
        ];
        assert_eq!(synchronization.simulate(), Ok(expected));
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_generations() {
        let mut synchronization = transaction_plan(1);
        synchronization
            .record(0, instruction(4), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        synchronization
            .record(0, instruction(5), SynchronizationEvent::ArriveExpectTransaction { barrier: value(2), bytes: 16 })
            .unwrap();
        synchronization
            .record(
                0,
                instruction(6),
                SynchronizationEvent::TmaCopy {
                    barrier: value(2),
                    source: (value(0), transform(0, 16)),
                    destination: (value(1), transform(0, 16)),
                },
            )
            .unwrap();
        synchronization
            .record(0, instruction(7), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 1 })
            .unwrap();
        synchronization
            .record(0, instruction(8), SynchronizationEvent::InvalidateBarrier { barrier: value(2) })
            .unwrap();
        assert_eq!(synchronization.simulate(), Ok((0..9).map(|index| (0, instruction(index))).collect()));

        let synchronization = replay_with(&synchronization, |_, _, source, event| {
            if source == instruction(7) {
                *event = SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 };
            }
            true
        });
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(7),
                reason: "wait names a stale or unissued generation",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_incomplete() {
        for (arrival_count, expected_bytes) in [(2, 16), (1, 32)] {
            let mut synchronization = replay_with(&transaction_plan(1), |_, _, _, event| {
                match event {
                    SynchronizationEvent::InitializeBarrier { arrival_count: count, .. } => *count = arrival_count,
                    SynchronizationEvent::ArriveExpectTransaction { bytes, .. } => *bytes = expected_bytes,
                    _ => {}
                }
                true
            });
            synchronization
                .record(0, instruction(4), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
                .unwrap();
            assert_eq!(
                synchronization.simulate(),
                Err(SynchronizationError::TransactionDeadlock { waiting: vec![(0, value(2), 0, instruction(4))] }),
            );
        }

        let synchronization = replay_with(&transaction_plan(1), |_, _, _, event| {
            if let SynchronizationEvent::ArriveExpectTransaction { bytes, .. } = event {
                *bytes = 8;
            }
            true
        });
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(3),
                reason: "transfers exceed the expected byte count",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_lifetime() {
        assert_eq!(
            transaction_plan(1).simulate(),
            Err(SynchronizationError::TransactionExit { instruction: instruction(0), barrier: value(2) }),
        );

        let mut pending = transaction_plan(1);
        pending
            .record(0, instruction(4), SynchronizationEvent::InvalidateBarrier { barrier: value(2) })
            .unwrap();
        assert_eq!(
            pending.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(4),
                reason: "is invalidated before completion is published",
            }),
        );

        let mut completed = transaction_plan(1);
        completed
            .record(0, instruction(4), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        completed
            .record(0, instruction(5), SynchronizationEvent::InvalidateBarrier { barrier: value(2) })
            .unwrap();
        completed
            .record(0, instruction(6), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        assert_eq!(
            completed.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(6),
                reason: "is invalidated",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_visibility() {
        let mut unpublished = transaction_plan(2);
        unpublished
            .record(0, instruction(4), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        assert_eq!(
            unpublished.simulate(),
            Err(SynchronizationError::TransactionExit { instruction: instruction(0), barrier: value(2) }),
        );

        let mut reused = unpublished.clone();
        unpublished
            .record(0, instruction(5), SynchronizationEvent::InvalidateBarrier { barrier: value(2) })
            .unwrap();
        assert_eq!(
            unpublished.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(5),
                reason: "is invalidated before completion is published",
            }),
        );

        reused
            .record(0, instruction(5), SynchronizationEvent::ArriveExpectTransaction { barrier: value(2), bytes: 16 })
            .unwrap();
        assert_eq!(
            reused.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(5),
                reason: "is reused before completion is published",
            }),
        );

        // Every thread has acquired the completion itself, but another one can still execute its wait on the hardware.
        let barrier = value(2);
        let invalidation = SynchronizationEvent::InvalidateBarrier { barrier };
        let mut waited = transaction_plan(2);
        collective(&mut waited, 4, SynchronizationEvent::WaitBarrier { barrier, generation: 0 });
        assert!(waited.simulate().is_ok());

        let mut invalidated = waited.clone();
        invalidated.record(0, instruction(5), invalidation.clone()).unwrap();
        assert_eq!(
            invalidated.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier,
                instruction: instruction(5),
                reason: "is invalidated while another thread can still wait on it",
            }),
        );

        let mut reused = waited.clone();
        reused
            .record(0, instruction(5), SynchronizationEvent::ArriveExpectTransaction { barrier, bytes: 16 })
            .unwrap();
        assert_eq!(
            reused.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier,
                instruction: instruction(5),
                reason: "is reused while another thread can still wait on it",
            }),
        );

        // A CTA barrier retires the waits.
        collective(&mut waited, 5, SynchronizationEvent::Barrier { site: 5 });
        waited.record(0, instruction(6), invalidation).unwrap();
        assert!(waited.simulate().is_ok());
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_reservations() {
        let mut pending = transaction_plan(2);
        issue_transaction(&mut pending, 4, value(3), value(4));
        pending
            .record(0, instruction(8), SynchronizationEvent::WaitBarrier { barrier: value(4), generation: 0 })
            .unwrap();
        collective(&mut pending, 9, SynchronizationEvent::Barrier { site: 9 });

        // Publishing the second transaction leaves the first source and destination reserved.
        for (owner, mode) in [
            (value(0), ReferenceAccessMode::Write),
            (value(1), ReferenceAccessMode::Read),
            (value(1), ReferenceAccessMode::Write),
        ] {
            let mut synchronization = pending.clone();
            synchronization
                .record(
                    1,
                    instruction(10),
                    SynchronizationEvent::Access { value: owner, transform: transform(0, 16), mode },
                )
                .unwrap();
            assert_eq!(
                synchronization.simulate(),
                Err(SynchronizationError::PendingAccess { thread: 1, instruction: instruction(10), value: owner }),
            );
        }

        // The disjoint copy writes into the pending transaction's source.
        let mut synchronization = transaction_plan(1);
        synchronization
            .record(
                0,
                instruction(4),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 4)),
                    destination: (value(0), transform(8, 4)),
                },
            )
            .unwrap();
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::PendingAccess { thread: 0, instruction: instruction(4), value: value(0) }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_initialization() {
        let mut unknown = fixture(1);
        unknown
            .record(0, instruction(0), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        let error = SynchronizationError::TransactionBarrier {
            barrier: value(2),
            instruction: instruction(0),
            reason: "is not initialized",
        };
        assert_eq!(unknown.simulate(), Err(error.clone()));
        assert_eq!(error.to_string(), "transaction barrier %2 in ^0 at ^0[0] is not initialized");

        let mut duplicate = transaction_plan(1);
        duplicate
            .record(0, instruction(4), SynchronizationEvent::InitializeBarrier { barrier: value(2), arrival_count: 1 })
            .unwrap();
        assert_eq!(
            duplicate.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(4),
                reason: "is initialized more than once",
            }),
        );

        let mut unpublished = fixture(2);
        unpublished
            .record(0, instruction(0), SynchronizationEvent::InitializeBarrier { barrier: value(2), arrival_count: 1 })
            .unwrap();
        unpublished
            .record(1, instruction(1), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        assert_eq!(
            unpublished.simulate(),
            Err(SynchronizationError::TransactionBarrier {
                barrier: value(2),
                instruction: instruction(1),
                reason: "initialization is not published to this thread",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_transaction_wait_does_not_complete_copy_groups() {
        let mut synchronization = transaction_plan(1);
        synchronization
            .record(
                0,
                instruction(4),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 4)),
                    destination: (value(3), transform(0, 4)),
                },
            )
            .unwrap();
        synchronization.record(0, instruction(5), SynchronizationEvent::CommitGroup).unwrap();
        synchronization
            .record(0, instruction(6), SynchronizationEvent::WaitBarrier { barrier: value(2), generation: 0 })
            .unwrap();
        synchronization.record(0, instruction(7), SynchronizationEvent::Barrier { site: 1 }).unwrap();
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::PendingBarrier { instruction: instruction(7), thread: 0, site: 1 }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_completion() {
        let mut synchronization = matrix_plan();
        collective(&mut synchronization, 4, SynchronizationEvent::WgmmaWait { remaining: 0 });
        synchronization
            .record(
                1,
                instruction(5),
                SynchronizationEvent::Access {
                    value: value(2),
                    transform: transform(0, 16),
                    mode: ReferenceAccessMode::Read,
                },
            )
            .unwrap();

        let mut expected = (0..5)
            .flat_map(|index| (0..128).map(move |thread| (thread, instruction(index))))
            .collect::<Vec<_>>();
        expected.push((1, instruction(5)));
        assert_eq!(synchronization.simulate(), Ok(expected));

        // A CTA barrier after the read cannot replace the accumulator register fence for a new issue.
        collective(&mut synchronization, 6, SynchronizationEvent::Barrier { site: 0 });
        collective(&mut synchronization, 7, matrix_issue());
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(7),
                reason: "requires an accumulator register fence before issue",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_input_visibility() {
        let mut copy = with_storage(128, [(value(2), ArrayType::new_static(DataType::U8, [16]))]);
        copy.record(
            0,
            instruction(0),
            SynchronizationEvent::AsyncCopy {
                source: (value(0), transform(0, 4)),
                destination: (value(1), transform(0, 4)),
            },
        )
        .unwrap();
        collective(&mut copy, 1, SynchronizationEvent::CommitGroup);

        let mut waited = copy.clone();
        collective(&mut waited, 2, SynchronizationEvent::WaitGroup { remaining: 0 });

        let mut transaction = with_storage(128, [(value(2), ArrayType::new_static(DataType::U8, [16]))]);
        issue_transaction(&mut transaction, 0, value(1), value(5));

        // The wait of the first thread does not publish the transaction to the other threads of the warpgroup.
        let mut unpublished = transaction.clone();
        let wait = SynchronizationEvent::WaitBarrier { barrier: value(5), generation: 0 };
        unpublished.record(0, instruction(4), wait).unwrap();

        for (mut synchronization, reason) in [
            (copy, "matrix issue accesses an unfinished asynchronous copy"),
            (waited, "matrix inputs lack a separating CTA barrier"),
            (transaction, "matrix issue accesses an unpublished transaction"),
            (unpublished, "matrix issue accesses an unpublished transaction"),
        ] {
            collective(&mut synchronization, 4, SynchronizationEvent::AsyncProxyFence);
            collective(&mut synchronization, 5, SynchronizationEvent::WgmmaFence { accumulator: value(2) });
            collective(&mut synchronization, 6, matrix_issue());
            assert_eq!(
                synchronization.simulate(),
                Err(SynchronizationError::Wgmma { instruction: instruction(6), reason }),
            );
        }

        // A published transaction needs no fence after its wait. An ordinary write to the same input does.
        for ordinary in [false, true] {
            let mut published = with_storage(128, [(value(2), ArrayType::new_static(DataType::U8, [16]))]);
            collective(&mut published, 0, SynchronizationEvent::AsyncProxyFence);
            issue_transaction(&mut published, 1, value(1), value(5));
            let wait = SynchronizationEvent::WaitBarrier { barrier: value(5), generation: 0 };
            published.record(0, instruction(5), wait).unwrap();
            collective(&mut published, 6, SynchronizationEvent::Barrier { site: 6 });
            let invalidate = SynchronizationEvent::InvalidateBarrier { barrier: value(5) };
            published.record(0, instruction(7), invalidate).unwrap();
            if ordinary {
                let write = SynchronizationEvent::Access {
                    value: value(1),
                    transform: transform(0, 4),
                    mode: ReferenceAccessMode::Write,
                };
                published.record(0, instruction(8), write).unwrap();
                collective(&mut published, 9, SynchronizationEvent::Barrier { site: 9 });
            }
            collective(&mut published, 10, SynchronizationEvent::WgmmaFence { accumulator: value(2) });
            collective(&mut published, 11, matrix_issue());
            collective(&mut published, 12, SynchronizationEvent::WgmmaCommit);
            collective(&mut published, 13, SynchronizationEvent::WgmmaWait { remaining: 0 });
            let result = published.simulate().map(|_| ());
            let reason = "requires a shared asynchronous proxy fence before issue";
            let missing = Err(SynchronizationError::Wgmma { instruction: instruction(11), reason });
            assert_eq!(result, if ordinary { missing } else { Ok(()) });
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_tensor_memory_accumulator() {
        let mut synchronization = tensor_plan();
        collective(&mut synchronization, 2, SynchronizationEvent::AsyncProxyFence);
        collective(&mut synchronization, 3, SynchronizationEvent::WgmmaFence { accumulator: value(2) });
        collective(&mut synchronization, 4, matrix_issue());

        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(4),
                reason: "requires a tensor memory operation",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_partial_wait_retains_reservations() {
        let mut synchronization = matrix_plan();
        // Both groups update the same accumulator but read different left inputs.
        collective(
            &mut synchronization,
            4,
            SynchronizationEvent::WgmmaIssue {
                accumulator: value(2),
                left: (value(3), transform(0, 16)),
                right: (value(1), transform(0, 16)),
            },
        );
        collective(&mut synchronization, 5, SynchronizationEvent::WgmmaCommit);
        collective(&mut synchronization, 6, SynchronizationEvent::WgmmaWait { remaining: 1 });

        // The oldest group's left input can now be overwritten. The newer one remains reserved.
        for input in [value(0), value(3)] {
            let mut updated = synchronization.clone();
            updated
                .record(
                    0,
                    instruction(7),
                    SynchronizationEvent::Access {
                        value: input,
                        transform: transform(0, 16),
                        mode: ReferenceAccessMode::Write,
                    },
                )
                .unwrap();
            collective(&mut updated, 8, SynchronizationEvent::WgmmaWait { remaining: 0 });
            if input == value(0) {
                let trace = updated.simulate().unwrap();
                assert_eq!(trace[7 * 128], (0, instruction(7)));
                assert_eq!(trace.last(), Some(&(127, instruction(8))));
            } else {
                assert_eq!(
                    updated.simulate(),
                    Err(SynchronizationError::Wgmma {
                        instruction: instruction(7),
                        reason: "accesses reserved inputs before matrix completion",
                    }),
                );
            }
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_missing_fences() {
        let synchronization = replay_with(&matrix_plan(), |_, _, source, _| source != instruction(0));
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(2),
                reason: "requires a shared asynchronous proxy fence before issue",
            }),
        );

        let synchronization = replay_with(&matrix_plan(), |_, _, source, _| source != instruction(1));
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(2),
                reason: "requires an accumulator register fence before issue",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_non_uniform_and_unfinished_groups() {
        let mut synchronization = matrix_plan();
        for thread in 0..127 {
            synchronization
                .record(thread, instruction(4), SynchronizationEvent::WgmmaWait { remaining: 0 })
                .unwrap();
        }
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(4),
                reason: "deadlocks on non-uniform collective participation",
            }),
        );

        let mut synchronization = matrix_plan();
        collective(&mut synchronization, 4, SynchronizationEvent::Barrier { site: 0 });
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(4),
                reason: "reaches a CTA barrier before matrix groups are waited",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_copy_warp() {
        // The copy warp owns the transaction barrier. The 128 threads that hold the sum wait for the tile and issue the
        // product, which the copy warp never does.
        let record = |waits: bool, issuing: Range<usize>| {
            let accumulator = ArrayType::new_static(DataType::U8, [16]);
            let roles = ProductRoles::separate(AccumulatorStorage::Registers, 128);
            let copies = roles.copy_issuer();
            let mut synchronization = with_storage(160, [(value(2), accumulator)]).with_roles(roles);
            let barrier = value(5);
            let initialize = SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 };
            let expect = SynchronizationEvent::ArriveExpectTransaction { barrier, bytes: 16 };
            let copy = SynchronizationEvent::TmaCopy {
                barrier,
                source: (value(0), transform(0, 16)),
                destination: (value(1), transform(0, 16)),
            };
            let wait = SynchronizationEvent::WaitBarrier { barrier, generation: 0 };
            let invalidate = SynchronizationEvent::InvalidateBarrier { barrier };
            synchronization.record_uniform(instruction(0), SynchronizationEvent::AsyncProxyFence)?;
            synchronization.record(copies, instruction(1), initialize)?;
            synchronization.record_uniform(instruction(2), SynchronizationEvent::Barrier { site: 2 })?;
            synchronization.record(copies, instruction(3), expect)?;
            synchronization.record(copies, instruction(4), copy)?;
            if waits {
                synchronization.record_threads(0..128, instruction(5), wait)?;
            }
            synchronization.record_uniform(instruction(6), SynchronizationEvent::Barrier { site: 6 })?;
            synchronization
                .record_uniform(instruction(7), SynchronizationEvent::WgmmaFence { accumulator: value(2) })?;
            synchronization.record_threads(issuing, instruction(8), matrix_issue())?;
            synchronization.record_uniform(instruction(9), SynchronizationEvent::WgmmaCommit)?;
            synchronization.record_uniform(instruction(10), SynchronizationEvent::WgmmaWait { remaining: 0 })?;
            synchronization.record_uniform(instruction(11), SynchronizationEvent::Barrier { site: 11 })?;
            synchronization.record(copies, instruction(12), invalidate)?;
            synchronization.simulate().map(|trace| trace.len())
        };

        // Six events of each computation thread, three barriers of the block and four events of the copy warp.
        assert_eq!(record(true, 0..128), Ok(6 * 128 + 3 * 160 + 4));

        // A barrier of the block does not replace the wait for the tile.
        assert_eq!(
            record(false, 0..128),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(8),
                reason: "matrix issue accesses an unpublished transaction",
            }),
        );

        // A product needs all threads that hold the sum and no others.
        assert_eq!(
            record(true, 0..96),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(8),
                reason: "deadlocks on non-uniform collective participation",
            }),
        );
        for issuing in [0..160, 128..160] {
            assert_eq!(
                record(true, issuing),
                Err(SynchronizationError::Wgmma {
                    instruction: instruction(8),
                    reason: "requires exactly one complete 128-thread warpgroup",
                }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_requires_commit_and_bounded_groups() {
        let mut uncommitted = replay_with(&matrix_plan(), |_, _, source, _| source != instruction(3));
        collective(&mut uncommitted, 4, SynchronizationEvent::WgmmaWait { remaining: 0 });
        assert_eq!(
            uncommitted.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(2),
                reason: "exits with unfinished matrix groups",
            }),
        );

        let mut overflow = matrix_plan();
        for index in 4..12 {
            collective(&mut overflow, index, SynchronizationEvent::WgmmaCommit);
        }
        assert_eq!(
            overflow.simulate(),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(11),
                reason: "exceeds eight outstanding committed matrix groups",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_wgmma_wait_preserves_copy_groups() {
        let mut synchronization = matrix_plan();
        synchronization
            .record(
                0,
                instruction(4),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 4)),
                    destination: (value(3), transform(0, 4)),
                },
            )
            .unwrap();
        synchronization.record(0, instruction(5), SynchronizationEvent::CommitGroup).unwrap();
        collective(&mut synchronization, 6, SynchronizationEvent::WgmmaWait { remaining: 0 });
        collective(&mut synchronization, 7, SynchronizationEvent::Barrier { site: 0 });
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::PendingBarrier { instruction: instruction(7), thread: 0, site: 0 }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory() {
        let mut synchronization = tensor_plan();
        tensor_completion(&mut synchronization, 2, value(3), false);
        tensor_completion(&mut synchronization, 6, value(4), true);
        for thread in 0..128 {
            synchronization
                .record(
                    thread,
                    instruction(10),
                    SynchronizationEvent::LoadTensorMemory {
                        value: value(2),
                        transform: ArrayReferenceTransform::Slice {
                            axes: vec![ArraySliceAxis::new(thread as usize, 1, 1), ArraySliceAxis::new(0, 8, 1)],
                        },
                    },
                )
                .unwrap();
        }
        let mut early_release = synchronization.clone();
        tensor_release(&mut early_release, 11);
        assert_eq!(
            early_release.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(11),
                reason: "requires a CTA barrier after loading tensor memory",
            }),
        );

        let mut early_issue = synchronization.clone();
        tensor_completion(&mut early_issue, 11, value(5), false);
        tensor_release(&mut early_issue, 15);
        assert_eq!(
            early_issue.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(11),
                reason: "requires a CTA barrier after loading tensor memory",
            }),
        );

        collective(&mut synchronization, 11, SynchronizationEvent::Barrier { site: 11 });
        tensor_release(&mut synchronization, 12);

        let trace = synchronization.simulate().unwrap();
        assert_eq!(&trace[trace.len() - 32..], (0..32).map(|thread| (thread, instruction(12))).collect::<Vec<_>>());
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_initialization_and_lifetime() {
        // A thread outside the allocating warp can reach its first access before the allocation rendezvous.
        let mut ordinary = replay_with(&tensor_plan(), |result, thread, _, _| {
            if thread == 32 {
                let write = SynchronizationEvent::Access {
                    value: value(2),
                    transform: ArrayReferenceTransform::Slice {
                        axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 8, 1)],
                    },
                    mode: ReferenceAccessMode::Write,
                };
                result.record(thread, instruction(2), write).unwrap();
            }
            true
        });
        tensor_release(&mut ordinary, 3);
        assert_eq!(
            ordinary.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(2),
                reason: "requires a tensor memory operation",
            }),
        );

        let mut accumulate = tensor_plan();
        tensor_completion(&mut accumulate, 2, value(3), true);
        assert_eq!(
            accumulate.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(2),
                reason: "accumulates before initialization",
            }),
        );

        let mut load = tensor_plan();
        collective(
            &mut load,
            2,
            SynchronizationEvent::LoadTensorMemory {
                value: value(2),
                transform: ArrayReferenceTransform::Slice {
                    axes: vec![ArraySliceAxis::new(0, 128, 1), ArraySliceAxis::new(0, 8, 1)],
                },
            },
        );
        assert_eq!(
            load.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(2),
                reason: "is loaded before initialization",
            }),
        );

        let leaked = tensor_plan();
        assert_eq!(
            leaked.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(0),
                reason: "exits without release",
            }),
        );

        let mut released = tensor_plan();
        tensor_release(&mut released, 2);
        tensor_completion(&mut released, 3, value(3), false);
        assert_eq!(
            released.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(3),
                reason: "is released",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_store() {
        let mut synchronization = with_storage(
            128,
            [
                (value(0), ArrayType::new_static(DataType::BF16, [128, 32])),
                (value(1), ArrayType::new_static(DataType::BF16, [32, 32])),
                (value(2), ArrayType::new_static(DataType::F32, [128, 32])),
            ],
        );
        for thread in 0..32 {
            synchronization
                .record(thread, instruction(0), SynchronizationEvent::AllocateTensorMemory { value: value(2) })
                .unwrap();
            synchronization
                .record(thread, instruction(1), SynchronizationEvent::AllocateTensorMemory { value: value(0) })
                .unwrap();
        }
        collective(&mut synchronization, 2, SynchronizationEvent::Barrier { site: 2 });
        collective(&mut synchronization, 3, SynchronizationEvent::StoreTensorMemory { value: value(2) });
        collective(&mut synchronization, 4, SynchronizationEvent::Barrier { site: 4 });
        collective(&mut synchronization, 5, SynchronizationEvent::StoreTensorMemory { value: value(0) });
        collective(&mut synchronization, 6, SynchronizationEvent::Barrier { site: 6 });
        synchronization
            .record(
                0,
                instruction(7),
                SynchronizationEvent::IssueTensorMemory {
                    token: value(3),
                    destination: value(2),
                    left: (
                        value(0),
                        ArrayReferenceTransform::Slice {
                            axes: vec![ArraySliceAxis::new(0, 128, 1), ArraySliceAxis::new(0, 32, 1)],
                        },
                    ),
                    right: (value(1), ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 32, 1); 2] }),
                    accumulate: true,
                    scales: None,
                    metadata: None,
                },
            )
            .unwrap();

        // Publishing the accumulator does not initialize the left-hand side input or publish its store.
        let uninitialized = replay_with(&synchronization, |_, _, source, _| source != instruction(5));
        assert_eq!(
            uninitialized.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(0),
                instruction: instruction(7),
                reason: "is loaded before initialization",
            }),
        );
        let unpublished = replay_with(&synchronization, |_, _, source, _| source != instruction(6));
        assert_eq!(
            unpublished.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(0),
                instruction: instruction(7),
                reason: "allocation is not published to the CTA",
            }),
        );

        // The elected thread's wait alone cannot permit all warps to overwrite the input.
        synchronization
            .record(0, instruction(8), SynchronizationEvent::CommitTensorMemory { token: value(3) })
            .unwrap();
        synchronization
            .record(0, instruction(9), SynchronizationEvent::WaitTensorMemory { token: value(3) })
            .unwrap();
        let mut early = synchronization.clone();
        collective(&mut early, 10, SynchronizationEvent::StoreTensorMemory { value: value(0) });
        assert_eq!(
            early.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(0),
                instruction: instruction(10),
                reason: "input is reserved by unfinished matrix work",
            }),
        );

        collective(&mut synchronization, 10, SynchronizationEvent::Barrier { site: 10 });
        collective(&mut synchronization, 11, SynchronizationEvent::StoreTensorMemory { value: value(0) });
        collective(&mut synchronization, 12, SynchronizationEvent::Barrier { site: 12 });
        for thread in 0..32 {
            synchronization
                .record(thread, instruction(13), SynchronizationEvent::ReleaseTensorMemory { value: value(0) })
                .unwrap();
        }
        tensor_release(&mut synchronization, 14);
        assert_eq!(synchronization.simulate().unwrap().last(), Some(&(31, instruction(14))));
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_in_flight() {
        let mut pending = tensor_plan();
        let issue = SynchronizationEvent::IssueTensorMemory {
            token: value(3),
            destination: value(2),
            left: (value(0), transform(0, 16)),
            right: (value(1), transform(0, 16)),
            accumulate: false,
            scales: None,
            metadata: None,
        };
        pending.record(0, instruction(2), issue.clone()).unwrap();
        pending
            .record(0, instruction(3), SynchronizationEvent::CommitTensorMemory { token: value(3) })
            .unwrap();
        assert_eq!(
            pending.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(2),
                reason: "exits without publishing matrix completion",
            }),
        );

        let mut overwrite = pending.clone();
        tensor_completion(&mut overwrite, 4, value(4), false);
        assert_eq!(
            overwrite.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(4),
                reason: "matrix completion is not published to the CTA",
            }),
        );

        pending
            .record(0, instruction(4), SynchronizationEvent::WaitTensorMemory { token: value(3) })
            .unwrap();
        collective(&mut pending, 5, SynchronizationEvent::Barrier { site: 5 });
        pending.record(0, instruction(6), issue).unwrap();
        assert_eq!(
            pending.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(6),
                reason: "completion token is reused",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_joint_products() {
        // Products that accumulate read the second half of the left-hand side input and the others read the first half.
        let issue = |token, accumulate| SynchronizationEvent::IssueTensorMemory {
            token,
            destination: value(2),
            left: (value(0), transform(8 * usize::from(accumulate), 8)),
            right: (value(1), transform(0, 16)),
            accumulate,
            scales: None,
            metadata: None,
        };
        let pack = |token| SynchronizationEvent::PackTensorInput { token, buffer: (instruction(2), 0) };
        let commit = |token| SynchronizationEvent::CommitTensorMemory { token };
        let wait = |token| SynchronizationEvent::WaitTensorMemory { token };
        let simulate = |events: Vec<SynchronizationEvent>| {
            let mut synchronization = tensor_plan();
            let end = events.len() + 2;
            for (index, event) in events.into_iter().enumerate() {
                if matches!(event, SynchronizationEvent::Barrier { .. }) {
                    collective(&mut synchronization, index + 2, event);
                } else {
                    synchronization.record(0, instruction(index + 2), event).unwrap();
                }
            }
            tensor_release(&mut synchronization, end);
            synchronization.simulate().map(|_| ())
        };

        let error = |value, index, reason| {
            Err(SynchronizationError::TensorMemory { value, instruction: instruction(index), reason })
        };

        let barrier = SynchronizationEvent::Barrier { site: 5 };
        let [first, second, third] = [3, 4, 5].map(value);

        // One commit covers both products. The next pack can then replace the inputs of either one.
        let pair =
            vec![pack(first), issue(first, false), issue(second, true), commit(second), wait(second), barrier.clone()];
        assert_eq!(simulate(pair.clone()), Ok(()));
        let last = [pack(third), issue(third, true), commit(third), wait(third), barrier.clone()];
        assert_eq!(simulate([pair.as_slice(), &last].concat()), Ok(()));

        // The second product takes over the first one, whose token has no completion of its own.
        for event in [commit(first), wait(first)] {
            let events = vec![issue(first, false), issue(second, true), event];
            assert_eq!(simulate(events), error(first, 4, "is not issued"));
        }

        // The completion of the second product releases the inputs of both to every thread that waits for it.
        let write = SynchronizationEvent::Access {
            value: value(0),
            transform: transform(0, 8),
            mode: ReferenceAccessMode::Write,
        };
        let reserved = "input is reserved by unfinished matrix work";
        for count in 3..5 {
            let events = [&pair[..count], std::slice::from_ref(&write)].concat();
            assert_eq!(simulate(events), error(value(0), count + 2, reserved));
        }

        let mut released = tensor_plan();
        for (index, event) in [issue(first, false), issue(second, true), commit(second)].into_iter().enumerate() {
            released.record(0, instruction(index + 2), event).unwrap();
        }

        released.record_threads(0..128, instruction(5), wait(second)).unwrap();
        released.record(1, instruction(6), write).unwrap();
        collective(&mut released, 7, barrier.clone());
        tensor_release(&mut released, 8);
        assert_eq!(released.simulate().map(|_| ()), Ok(()));

        // The products must accumulate in one commit.
        let pending = "matrix completion is not published to the CTA";
        assert_eq!(simulate(vec![issue(first, false), issue(second, false)]), error(value(2), 3, pending));
        let events = vec![issue(first, false), commit(first), issue(second, true)];
        assert_eq!(simulate(events), error(value(2), 4, pending));
        let mut columns = tensor_plan();
        columns.record_tensor_slice(instruction(3), TmemSlice::new(0, 8).unwrap());
        columns.record(0, instruction(2), issue(first, false)).unwrap();
        columns.record(0, instruction(3), issue(second, true)).unwrap();
        assert_eq!(columns.simulate().map(|_| ()), error(value(2), 3, pending));

        // A buffer keeps its contents until its product is complete, even if that product is not issued yet.
        let overwritten = "packed input is overwritten before its product completes";
        assert_eq!(simulate(vec![pack(first), pack(second)]), error(first, 3, overwritten));
        for count in 3..6 {
            let events = [&pair[..count], &last[..1]].concat();
            assert_eq!(simulate(events), error(second, count + 2, overwritten));
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_commit_and_wait() {
        let mut missing = tensor_plan();
        missing
            .record(
                0,
                instruction(2),
                SynchronizationEvent::IssueTensorMemory {
                    token: value(3),
                    destination: value(2),
                    left: (value(0), transform(0, 16)),
                    right: (value(1), transform(0, 16)),
                    accumulate: false,
                    scales: None,
                    metadata: None,
                },
            )
            .unwrap();
        missing
            .record(0, instruction(3), SynchronizationEvent::WaitTensorMemory { token: value(3) })
            .unwrap();
        assert_eq!(
            missing.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(3),
                reason: "is waited before commit",
            }),
        );

        let mut duplicate = tensor_plan();
        tensor_completion(&mut duplicate, 2, value(3), false);
        duplicate
            .record(0, instruction(6), SynchronizationEvent::WaitTensorMemory { token: value(3) })
            .unwrap();
        assert_eq!(
            duplicate.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(6),
                reason: "is waited more than once",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_wait_in_every_thread() {
        // Threads `0..waits` wait and all threads load. The first thread changes a completion barrier right before
        // instruction `change`. The CTA barrier follows the loads.
        let mut original = tensor_plan();
        tensor_completion(&mut original, 2, value(3), false);
        let committed = replay_with(&original, |_, _, source, _| source < instruction(4));
        let record = |waits, change| {
            let mut synchronization = committed.clone();
            let step = |synchronization: &mut CtaSynchronization, threads, index, event| {
                if change == index {
                    synchronization
                        .record(0, instruction(index), SynchronizationEvent::ResetCompletionBarrier)
                        .unwrap();
                }

                synchronization.record_threads(threads, instruction(index), event).unwrap();
            };

            step(&mut synchronization, 0..waits, 4, SynchronizationEvent::WaitTensorMemory { token: value(3) });
            for thread in 0..128 {
                let axes = vec![ArraySliceAxis::new(thread, 1, 1), ArraySliceAxis::new(0, 8, 1)];
                let transform = ArrayReferenceTransform::Slice { axes };
                let load = SynchronizationEvent::LoadTensorMemory { value: value(2), transform };
                synchronization.record(thread as u32, instruction(5), load).unwrap();
            }

            step(&mut synchronization, 0..128, 6, SynchronizationEvent::Barrier { site: 6 });
            step(&mut synchronization, 0..32, 7, SynchronizationEvent::ReleaseTensorMemory { value: value(2) });
            synchronization
        };

        let error = |token, index, reason| {
            Err(SynchronizationError::TensorMemory { value: value(token), instruction: instruction(index), reason })
        };

        // The load needs no barrier of its own if every thread waits.
        assert!(record(128, 7).simulate().is_ok());
        assert_eq!(record(1, 7).simulate().map(drop), error(2, 5, "matrix completion is not published to the CTA"));

        // Other threads can still wait until the CTA barrier, even if the first thread has already loaded.
        assert_eq!(
            record(128, 6).simulate().map(drop),
            error(3, 6, "completion barrier changes while other threads can wait")
        );

        // The first thread can also change the barrier before the issue or while the operation is in flight, before any
        // thread waits. That is only safe if a CTA barrier separates the change from the waits.
        let [initialized, early] = [2, 3].map(|index| {
            replay_with(&committed, |result, thread, source, _| {
                if thread == 0 && source == instruction(index) {
                    result.record(0, instruction(2), SynchronizationEvent::ResetCompletionBarrier).unwrap();
                }

                true
            })
        });

        let mut separated = early.clone();
        collective(&mut separated, 4, SynchronizationEvent::Barrier { site: 4 });
        let changed = error(3, 5, "is waited after its completion barrier changed");
        for (mut synchronization, expected) in [(initialized, changed.clone()), (early, changed), (separated, Ok(()))] {
            collective(&mut synchronization, 5, SynchronizationEvent::WaitTensorMemory { token: value(3) });
            collective(&mut synchronization, 6, SynchronizationEvent::Barrier { site: 6 });
            synchronization
                .record_threads(0..32, instruction(7), SynchronizationEvent::ReleaseTensorMemory { value: value(2) })
                .unwrap();
            assert_eq!(synchronization.simulate().map(drop), expected);
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_pending_reservations() {
        let mut synchronization = tensor_plan();
        synchronization
            .record(
                0,
                instruction(2),
                SynchronizationEvent::IssueTensorMemory {
                    token: value(3),
                    destination: value(2),
                    left: (value(0), transform(0, 16)),
                    right: (value(1), transform(0, 16)),
                    accumulate: false,
                    scales: None,
                    metadata: None,
                },
            )
            .unwrap();

        let mut raced = synchronization.clone();
        raced
            .record(
                0,
                instruction(3),
                SynchronizationEvent::Access {
                    value: value(0),
                    transform: transform(0, 16),
                    mode: ReferenceAccessMode::Write,
                },
            )
            .unwrap();
        assert_eq!(
            raced.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(0),
                instruction: instruction(3),
                reason: "input is reserved by unfinished matrix work",
            }),
        );

        // A barrier does not complete the product.
        collective(&mut synchronization, 3, SynchronizationEvent::Barrier { site: 1 });
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(2),
                reason: "exits without publishing matrix completion",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_load_during_product() {
        let load = |synchronization: &mut CtaSynchronization, index, allocation, columns| {
            for thread in 0..128 {
                let axes = vec![ArraySliceAxis::new(thread as usize, 1, 1), ArraySliceAxis::new(0, columns, 1)];
                let transform = ArrayReferenceTransform::Slice { axes };
                let event = SynchronizationEvent::LoadTensorMemory { value: allocation, transform };
                synchronization.record(thread, instruction(index), event).unwrap();
            }
        };

        // Initialize a second allocation and then start a product into the first one.
        let mut synchronization = tensor_plan();
        for thread in 0..32 {
            let event = SynchronizationEvent::AllocateTensorMemory { value: value(3) };
            synchronization.record(thread, instruction(2), event).unwrap();
        }
        collective(&mut synchronization, 3, SynchronizationEvent::Barrier { site: 3 });
        for thread in 0..128 {
            let event = SynchronizationEvent::StoreTensorMemory { value: value(3) };
            synchronization.record(thread, instruction(4), event).unwrap();
        }
        collective(&mut synchronization, 5, SynchronizationEvent::Barrier { site: 5 });
        let issue = SynchronizationEvent::IssueTensorMemory {
            token: value(5),
            destination: value(2),
            left: (value(0), transform(0, 16)),
            right: (value(1), transform(0, 16)),
            accumulate: false,
            scales: None,
            metadata: None,
        };
        synchronization.record(0, instruction(6), issue).unwrap();
        let commit = SynchronizationEvent::CommitTensorMemory { token: value(5) };
        synchronization.record(0, instruction(7), commit).unwrap();

        // The other allocation is complete, so its load and the following barrier can precede the wait.
        let mut disjoint = synchronization.clone();
        load(&mut disjoint, 8, value(3), 8);
        collective(&mut disjoint, 9, SynchronizationEvent::Barrier { site: 9 });
        let pending = disjoint.clone();
        let wait = SynchronizationEvent::WaitTensorMemory { token: value(5) };
        disjoint.record(0, instruction(10), wait).unwrap();
        collective(&mut disjoint, 11, SynchronizationEvent::Barrier { site: 11 });
        load(&mut disjoint, 12, value(2), 8);
        collective(&mut disjoint, 13, SynchronizationEvent::Barrier { site: 13 });
        tensor_release(&mut disjoint, 14);
        for thread in 0..32 {
            let event = SynchronizationEvent::ReleaseTensorMemory { value: value(3) };
            disjoint.record(thread, instruction(15), event).unwrap();
        }
        assert_eq!(disjoint.simulate().unwrap().last(), Some(&(31, instruction(15))));

        // The barrier completes neither the product nor the reads of its inputs. This product writes the whole
        // destination, so even a partial load must wait.
        for columns in [8, 4] {
            let mut destination = pending.clone();
            load(&mut destination, 10, value(2), columns);
            assert_eq!(
                destination.simulate(),
                Err(SynchronizationError::TensorMemory {
                    value: value(2),
                    instruction: instruction(10),
                    reason: "matrix completion is not published to the CTA",
                }),
            );
        }

        let mut overwrite = pending;
        let event = SynchronizationEvent::Access {
            value: value(0),
            transform: transform(0, 16),
            mode: ReferenceAccessMode::Write,
        };
        overwrite.record(1, instruction(10), event).unwrap();
        assert_eq!(
            overwrite.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(0),
                instruction: instruction(10),
                reason: "input is reserved by unfinished matrix work",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_record_tensor_slice() {
        // The first product initializes the allocation. The second replaces the selected columns while the load runs.
        let run = |issue: TmemSlice, load: TmemSlice| {
            let mut synchronization = tensor_plan();
            for thread in 0..128 {
                let event = SynchronizationEvent::StoreTensorMemory { value: value(2) };
                synchronization.record(thread, instruction(2), event).unwrap();
            }
            collective(&mut synchronization, 3, SynchronizationEvent::Barrier { site: 3 });

            let event = SynchronizationEvent::IssueTensorMemory {
                token: value(5),
                destination: value(2),
                left: (value(0), transform(0, 16)),
                right: (value(1), transform(0, 16)),
                accumulate: false,
                scales: None,
                metadata: None,
            };
            synchronization.record_tensor_slice(instruction(4), issue);
            synchronization.record(0, instruction(4), event).unwrap();
            let commit = SynchronizationEvent::CommitTensorMemory { token: value(5) };
            synchronization.record(0, instruction(5), commit).unwrap();

            synchronization.record_tensor_slice(instruction(6), load);
            for thread in 0..128 {
                let columns = ArraySliceAxis::new(0, usize::from(load.columns()), 1);
                let axes = vec![ArraySliceAxis::new(thread as usize, 1, 1), columns];
                let transform = ArrayReferenceTransform::Slice { axes };
                let event = SynchronizationEvent::LoadTensorMemory { value: value(2), transform };
                synchronization.record(thread, instruction(6), event).unwrap();
            }
            collective(&mut synchronization, 7, SynchronizationEvent::Barrier { site: 7 });

            let wait = SynchronizationEvent::WaitTensorMemory { token: value(5) };
            synchronization.record(0, instruction(8), wait).unwrap();
            collective(&mut synchronization, 9, SynchronizationEvent::Barrier { site: 9 });
            tensor_release(&mut synchronization, 10);
            synchronization.simulate().map(|_| ())
        };
        let slice = |start, columns| TmemSlice::new(start, columns).unwrap();
        let pending = Err(SynchronizationError::TensorMemory {
            value: value(2),
            instruction: instruction(6),
            reason: "matrix completion is not published to the CTA",
        });

        // Adjacent selections share no column. Partial overlaps conflict in either order.
        assert_eq!(run(slice(0, 4), slice(4, 4)), Ok(()));
        assert_eq!(run(slice(4, 4), slice(0, 4)), Ok(()));
        assert_eq!(run(slice(0, 4), slice(2, 4)), pending);
        assert_eq!(run(slice(2, 4), slice(0, 4)), pending);

        // An index with two values at a distance of two columns can select any of the first four columns.
        let indexed = slice(0, 2).with_index(2, 2).unwrap();
        assert_eq!(run(indexed, slice(4, 4)), Ok(()));
        assert_eq!(run(indexed, slice(2, 2)), pending);
        assert_eq!(run(slice(2, 2), indexed), pending);
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_collective_deadlock() {
        let mut synchronization = with_storage(128, [(value(2), ArrayType::new_static(DataType::F32, [128, 8]))]);
        for thread in 0..31 {
            synchronization
                .record(thread, instruction(0), SynchronizationEvent::AllocateTensorMemory { value: value(2) })
                .unwrap();
        }
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(0),
                reason: "deadlocks on non-uniform collective participation",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_scale_copy() {
        // The two scales can share a read-only allocation. Neither the scales nor the metadata can be the accumulator.
        for (scales, metadata, aliased) in [
            (Some([value(4); 2]), None, "scale storage aliases the matrix accumulator"),
            (None, Some(value(4)), "sparse metadata aliases the matrix accumulator"),
        ] {
            let mut synchronization = tensor_plan();
            tensor_scale(&mut synchronization, 2, value(4), value(5));

            assert_eq!(
                synchronization.record(
                    0,
                    instruction(8),
                    SynchronizationEvent::IssueTensorMemory {
                        token: value(6),
                        destination: value(4),
                        left: (value(0), transform(0, 16)),
                        right: (value(1), transform(0, 16)),
                        accumulate: false,
                        scales,
                        metadata,
                    },
                ),
                Err(SynchronizationError::TensorMemory {
                    value: value(4),
                    instruction: instruction(8),
                    reason: aliased,
                }),
            );
            synchronization
                .record(
                    0,
                    instruction(8),
                    SynchronizationEvent::IssueTensorMemory {
                        token: value(6),
                        destination: value(2),
                        left: (value(0), transform(0, 16)),
                        right: (value(1), transform(0, 16)),
                        accumulate: false,
                        scales,
                        metadata,
                    },
                )
                .unwrap();

            let mut released = synchronization.clone();
            for thread in 0..32 {
                released
                    .record(thread, instruction(9), SynchronizationEvent::ReleaseTensorMemory { value: value(4) })
                    .unwrap();
            }
            assert_eq!(
                released.simulate(),
                Err(SynchronizationError::TensorMemory {
                    value: value(4),
                    instruction: instruction(9),
                    reason: "input is reserved by unfinished matrix work",
                }),
            );

            let mut overwritten = synchronization.clone();
            overwritten
                .record(
                    0,
                    instruction(9),
                    SynchronizationEvent::CopyTensorMemory {
                        token: value(7),
                        source: (value(0), transform(0, 16)),
                        destination: value(4),
                    },
                )
                .unwrap();
            assert_eq!(
                overwritten.simulate(),
                Err(SynchronizationError::TensorMemory {
                    value: value(4),
                    instruction: instruction(9),
                    reason: "input is reserved by unfinished matrix work",
                }),
            );

            synchronization
                .record(0, instruction(9), SynchronizationEvent::CommitTensorMemory { token: value(6) })
                .unwrap();
            synchronization
                .record(0, instruction(10), SynchronizationEvent::WaitTensorMemory { token: value(6) })
                .unwrap();
            collective(&mut synchronization, 11, SynchronizationEvent::Barrier { site: 11 });
            tensor_release(&mut synchronization, 12);
            for thread in 0..32 {
                synchronization
                    .record(thread, instruction(13), SynchronizationEvent::ReleaseTensorMemory { value: value(4) })
                    .unwrap();
            }

            let trace = synchronization.simulate().unwrap();
            assert_eq!(&trace[320..323], &[(0, instruction(4)), (0, instruction(5)), (0, instruction(6))]);
            assert_eq!(trace.last(), Some(&(31, instruction(13))));
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_uninitialized_inputs() {
        for (scales, metadata, unallocated, unpublished) in [
            (Some([value(4); 2]), None, "scale is not allocated", "scale initialization is not published to the CTA"),
            (None, Some(value(4)), "sparse metadata is not allocated", "sparse metadata is not published to the CTA"),
        ] {
            for (allocated, reason) in [(false, unallocated), (true, unpublished)] {
                let mut synchronization = tensor_plan();
                if allocated {
                    let allocate = SynchronizationEvent::AllocateTensorMemory { value: value(4) };
                    for thread in 0..32 {
                        synchronization.record(thread, instruction(2), allocate.clone()).unwrap();
                    }
                    collective(&mut synchronization, 3, SynchronizationEvent::Barrier { site: 3 });
                }

                let issue = SynchronizationEvent::IssueTensorMemory {
                    token: value(6),
                    destination: value(2),
                    left: (value(0), transform(0, 16)),
                    right: (value(1), transform(0, 16)),
                    accumulate: false,
                    scales,
                    metadata,
                };
                synchronization.record(0, instruction(4), issue).unwrap();
                assert_eq!(
                    synchronization.simulate(),
                    Err(SynchronizationError::TensorMemory { value: value(2), instruction: instruction(4), reason }),
                );
            }
        }

        // Only a block-scaled sparse product cannot read its left input from tensor memory.
        for (scales, metadata, input, reason) in [
            (None, Some(value(3)), value(4), "allocation is not published to the CTA"),
            (Some([value(3); 2]), None, value(4), "allocation is not published to the CTA"),
            (Some([value(3); 2]), Some(value(3)), value(2), "matrix inputs require shared transport storage"),
        ] {
            let mut synchronization = tensor_plan();
            let allocate = SynchronizationEvent::AllocateTensorMemory { value: value(4) };
            for thread in 0..32 {
                synchronization.record(thread, instruction(2), allocate.clone()).unwrap();
            }
            let issue = SynchronizationEvent::IssueTensorMemory {
                token: value(6),
                destination: value(2),
                left: (value(4), transform(0, 16)),
                right: (value(1), transform(0, 16)),
                accumulate: false,
                scales,
                metadata,
            };
            synchronization.record(0, instruction(4), issue).unwrap();
            assert_eq!(
                synchronization.simulate(),
                Err(SynchronizationError::TensorMemory { value: input, instruction: instruction(4), reason }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_tensor_memory_scale_reuse() {
        let mut synchronization = tensor_plan();
        synchronization.describe_scale(value(3), ArrayType::new_static(DataType::F8E8M0FNU, [16]));
        tensor_scale(&mut synchronization, 2, value(3), value(5));
        tensor_scale(&mut synchronization, 8, value(4), value(6));

        // A narrower product reuses the left scales and replaces only the right scales.
        synchronization.describe_scale(value(4), ArrayType::new_static(DataType::F8E8M0FNU, [8]));
        synchronization
            .record(
                0,
                instruction(14),
                SynchronizationEvent::CopyTensorMemory {
                    token: value(7),
                    source: (value(1), transform(8, 8)),
                    destination: value(4),
                },
            )
            .unwrap();
        synchronization
            .record(0, instruction(15), SynchronizationEvent::CommitTensorMemory { token: value(7) })
            .unwrap();

        // The next prefetch cannot overwrite the shared source until the scale copy completes.
        let mut overwritten = synchronization.clone();
        overwritten
            .record(
                0,
                instruction(16),
                SynchronizationEvent::AsyncCopy {
                    source: (value(0), transform(0, 8)),
                    destination: (value(1), transform(8, 8)),
                },
            )
            .unwrap();
        assert_eq!(
            overwritten.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(1),
                instruction: instruction(16),
                reason: "input is reserved by unfinished matrix work",
            }),
        );

        // The old initialization cannot satisfy the product before publication of the replacement.
        synchronization
            .record(0, instruction(16), SynchronizationEvent::WaitTensorMemory { token: value(7) })
            .unwrap();
        synchronization
            .record(
                0,
                instruction(17),
                SynchronizationEvent::IssueTensorMemory {
                    token: value(8),
                    destination: value(2),
                    left: (value(0), transform(0, 16)),
                    right: (value(1), transform(0, 8)),
                    accumulate: false,
                    scales: Some([value(3), value(4)]),
                    metadata: None,
                },
            )
            .unwrap();
        assert_eq!(
            synchronization.simulate(),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(17),
                reason: "scale initialization is not published to the CTA",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_events() {
        let mut left = fixture(2);
        collective(&mut left, 0, SynchronizationEvent::Barrier { site: 0 });
        collective(&mut left, 1, cluster_barrier(1));
        assert_eq!(
            left.simulate(),
            Err(SynchronizationError::ClusterDeadlock {
                waiting: vec![(0, 0, 1, instruction(1)), (0, 1, 1, instruction(1))],
            }),
        );

        let mut copy = fixture(2);
        copy.record(
            1,
            instruction(2),
            SynchronizationEvent::DistributedCopy {
                source_block: 1,
                source: (value(0), transform(0, 4)),
                destination: (value(0), transform(0, 4)),
            },
        )
        .unwrap();
        assert_eq!(
            copy.simulate(),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(2),
                reason: "requires every thread of both CTAs to participate",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster() {
        let mut left = fixture(2);
        collective(&mut left, 0, SynchronizationEvent::Barrier { site: 0 });
        collective(&mut left, 1, cluster_barrier(1));
        let mut right = left.clone();

        // The same canonical owner denotes independent CTA-local storage.
        left.record(
            0,
            instruction(2),
            SynchronizationEvent::Access {
                value: value(0),
                transform: transform(0, 16),
                mode: ReferenceAccessMode::Write,
            },
        )
        .unwrap();
        right
            .record(
                1,
                instruction(2),
                SynchronizationEvent::Access {
                    value: value(0),
                    transform: transform(0, 16),
                    mode: ReferenceAccessMode::Write,
                },
            )
            .unwrap();
        assert_eq!(
            left.simulate_cluster(&right),
            Ok(vec![
                (0, 0, instruction(0)),
                (0, 1, instruction(0)),
                (1, 0, instruction(0)),
                (1, 1, instruction(0)),
                (0, 0, instruction(1)),
                (0, 1, instruction(1)),
                (1, 0, instruction(1)),
                (1, 1, instruction(1)),
                (0, 0, instruction(2)),
                (1, 1, instruction(2)),
            ]),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_membership() {
        let left = fixture(2);
        assert_eq!(
            left.simulate_cluster(&fixture(1)),
            Err(SynchronizationError::ClusterParticipants { first: 2, second: 1 }),
        );
        let peer = with_storage(2, [(value(1), ArrayType::new_static(DataType::U8, [8]))]);
        assert_eq!(left.simulate_cluster(&peer), Err(SynchronizationError::ClusterStorage { value: value(1) }));

        let mut incomplete = fixture(2);
        collective(&mut incomplete, 0, cluster_barrier(0));
        assert_eq!(
            incomplete.simulate_cluster(&incomplete),
            Err(SynchronizationError::ClusterDeadlock {
                waiting: vec![
                    (0, 0, 0, instruction(0)),
                    (0, 1, 0, instruction(0)),
                    (1, 0, 0, instruction(0)),
                    (1, 1, 0, instruction(0))
                ],
            }),
        );

        let mut pending = fixture(2);
        collective(&mut pending, 0, SynchronizationEvent::CommitGroup);
        collective(&mut pending, 1, SynchronizationEvent::PipelineBarrier { site: 1, remaining: 1 });
        assert_eq!(
            pending.simulate_cluster(&pending),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires a full local drain before cluster publication",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_independent_programs() {
        // Neither CTA reads the other one's copies, so a pending group can cross both kinds of barriers.
        let mut synchronization = fixture(2).with_independent_programs(true);
        collective(&mut synchronization, 0, SynchronizationEvent::CommitGroup);
        collective(&mut synchronization, 1, SynchronizationEvent::PipelineBarrier { site: 1, remaining: 1 });
        collective(&mut synchronization, 2, cluster_barrier(2));
        collective(&mut synchronization, 3, SynchronizationEvent::WaitGroup { remaining: 0 });
        assert_eq!(synchronization.simulate_cluster(&synchronization).unwrap().len(), 4 * 4);
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_multicast_copy() {
        // Each CTA copies one half of a tile to both of them. The second generation overwrites the tile that all
        // threads have read. Leaving out one event gives the traces of incorrect kernels.
        let barrier = value(2);
        let replay_with = |omitted: Option<usize>, order| {
            let ctas = [0, 8].map(|start| {
                let issue = |events: &mut Vec<(bool, _)>| {
                    events.push((false, SynchronizationEvent::ArriveExpectTransaction { barrier, bytes: 16 }));
                    let source = (value(0), transform(start, 8));
                    let destination = (value(1), transform(start, 8));
                    events.push((false, SynchronizationEvent::MulticastCopy { barrier, source, destination }));
                };

                let mut events = vec![(false, SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 })];
                events.push((true, SynchronizationEvent::Barrier { site: 0 }));
                events.push((true, cluster_barrier(1)));
                issue(&mut events);
                events.push((false, SynchronizationEvent::WaitBarrier { barrier, generation: 0 }));
                events.push((true, SynchronizationEvent::Barrier { site: 2 }));
                let (value, transform, mode) = (value(1), transform(0, 16), ReferenceAccessMode::Read);
                events.push((true, SynchronizationEvent::Access { value, transform, mode }));
                events.push((true, SynchronizationEvent::Barrier { site: 3 }));
                events.push((true, SynchronizationEvent::ClusterBarrier { site: 4, order }));
                issue(&mut events);
                events.push((false, SynchronizationEvent::WaitBarrier { barrier, generation: 1 }));
                events.push((true, SynchronizationEvent::Barrier { site: 5 }));
                events.push((false, SynchronizationEvent::InvalidateBarrier { barrier }));
                events.push((true, SynchronizationEvent::Barrier { site: 6 }));
                events.push((true, SynchronizationEvent::ClusterBarrier { site: 7, order: ClusterOrder::Shared }));

                let mut synchronization = fixture(2);
                for (index, (uniform, event)) in events.into_iter().enumerate() {
                    if omitted == Some(index) {
                        continue;
                    }
                    if uniform {
                        collective(&mut synchronization, index, event);
                    } else {
                        synchronization.record(0, instruction(index), event).unwrap();
                    }
                }
                synchronization
            });
            ctas[0].simulate_cluster(&ctas[1])
        };
        let replay = |omitted| replay_with(omitted, ClusterOrder::Shared);

        assert_eq!(replay(None).unwrap().len(), 2 * (8 + 2 * 9));

        // The other CTA might not have initialized its transaction barrier yet.
        assert_eq!(
            replay(Some(2)),
            Err(SynchronizationError::TransactionBarrier {
                barrier,
                instruction: instruction(4),
                reason: "initialization is not published to the other CTA",
            }),
        );

        // The other CTA might still read the first tile. A cluster barrier that orders nothing does not prevent this.
        for result in [replay(Some(9)), replay_with(None, ClusterOrder::Nothing)] {
            assert_eq!(
                result,
                Err(SynchronizationError::ClusterRace {
                    instruction: instruction(11),
                    value: value(1),
                    first_block: 1,
                    first_thread: 0,
                    second_block: 0,
                    second_thread: 0,
                }),
            );
        }

        // A copy has to wait until the transaction barriers of both CTAs expect its bytes.
        assert_eq!(
            replay(Some(3)),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(4),
                reason: "requires both CTAs to expect the transfer",
            }),
        );

        // Each CTA has only observed the completion at its own barrier. The copies of the first generation do not
        // matter, because both CTAs have met since then.
        assert_eq!(
            replay(Some(16)),
            Err(SynchronizationError::ClusterBarrier {
                instruction: instruction(11),
                reason: "can exit while a multicast copy is still running",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_late_completion() {
        // The wait of each CTA either precedes or follows the only cluster barrier after the copies.
        let barrier = value(2);
        let replay = |late: [bool; 2]| {
            let ctas = [0, 1].map(|rank| {
                let start = rank * 8;
                let mut synchronization = fixture(2);
                let first = |synchronization: &mut CtaSynchronization, index, event| {
                    synchronization.record(0, instruction(index), event).unwrap();
                };

                let initialize = SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 };
                first(&mut synchronization, 0, initialize);
                collective(&mut synchronization, 1, SynchronizationEvent::Barrier { site: 1 });
                let join = |site| SynchronizationEvent::ClusterBarrier { site, order: ClusterOrder::Shared };
                collective(&mut synchronization, 2, join(2));
                let expect = SynchronizationEvent::ArriveExpectTransaction { barrier, bytes: 16 };
                first(&mut synchronization, 3, expect);
                let source = (value(0), transform(start, 8));
                let destination = (value(1), transform(start, 8));
                let copy = SynchronizationEvent::MulticastCopy { barrier, source, destination };
                first(&mut synchronization, 4, copy);

                let wait = SynchronizationEvent::WaitBarrier { barrier, generation: 0 };
                if !late[rank] {
                    first(&mut synchronization, 5, wait.clone());
                }

                collective(&mut synchronization, 6, SynchronizationEvent::Barrier { site: 6 });
                collective(&mut synchronization, 7, join(7));

                if late[rank] {
                    first(&mut synchronization, 5, wait);
                }

                collective(&mut synchronization, 8, SynchronizationEvent::Barrier { site: 8 });
                first(&mut synchronization, 9, SynchronizationEvent::InvalidateBarrier { barrier });
                synchronization
            });

            ctas[0].simulate_cluster(&ctas[1]).map(|_| ())
        };

        assert_eq!(replay([false, false]), Ok(()));
        for late in [[true, true], [true, false], [false, true]] {
            assert_eq!(
                replay(late),
                Err(SynchronizationError::ClusterBarrier {
                    instruction: instruction(4),
                    reason: "can exit while a multicast copy is still running",
                }),
                "{late:?}",
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_product_order() {
        let replay = |orders: &[ClusterOrder], signals: bool| {
            let mut ctas = std::array::from_fn::<_, 2, _>(|_| {
                with_storage(
                    128,
                    [
                        (value(0), ArrayType::new_static(DataType::F16, [256, 16])),
                        (value(1), ArrayType::new_static(DataType::F16, [16, 16])),
                        (value(2), ArrayType::new_static(DataType::F32, [256, 16])),
                    ],
                )
            });

            let slice = |rows: usize, count, column, columns| ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(rows, count, 1), ArraySliceAxis::new(column, columns, 1)],
            };

            for (rank, synchronization) in ctas.iter_mut().enumerate() {
                for thread in 0..32 {
                    let allocate = SynchronizationEvent::AllocateTensorMemory { value: value(2) };
                    synchronization.record(thread, instruction(0), allocate).unwrap();
                }

                for thread in 0..128 {
                    let transform = slice(rank * 128 + thread as usize, 1, 0, 16);
                    let mode = ReferenceAccessMode::Write;
                    let write = SynchronizationEvent::Access { value: value(0), transform, mode };
                    synchronization.record(thread, instruction(1), write).unwrap();
                }

                for (index, &order) in orders.iter().enumerate() {
                    let site = 2 + 2 * index;
                    if signals && index + 1 == orders.len() {
                        synchronization.record(0, instruction(19), SynchronizationEvent::InitializeSignals).unwrap();
                    }

                    collective(synchronization, site, SynchronizationEvent::Barrier { site });
                    let join = SynchronizationEvent::ClusterBarrier { site: site + 1, order };
                    collective(synchronization, site + 1, join);
                }
            }

            let issue = SynchronizationEvent::IssueTensorMemoryCluster {
                token: value(3),
                destination: value(2),
                left: [0, 128].map(|start| (value(0), slice(start, 128, 0, 16))),
                right: [0, 8].map(|start| (value(1), slice(0, 16, start, 8))),
                accumulate: false,
                scales: None,
                metadata: None,
            };

            ctas[0].record(0, instruction(20), issue).unwrap();
            let commit = SynchronizationEvent::CommitTensorMemoryCluster { token: value(3) };
            ctas[0].record(0, instruction(21), commit).unwrap();

            for synchronization in &mut ctas {
                let wait = SynchronizationEvent::WaitTensorMemory { token: value(3) };
                synchronization.record(0, instruction(22), wait).unwrap();
                collective(synchronization, 23, SynchronizationEvent::Barrier { site: 23 });
                tensor_release(synchronization, 24);
            }

            ctas[0].simulate_cluster(&ctas[1]).map(|_| ())
        };

        // A barrier that orders nothing suffices after the initialization of a product ring, but not for other inputs.
        assert_eq!(replay(&[ClusterOrder::Shared], false), Ok(()));
        assert_eq!(replay(&[ClusterOrder::Shared, ClusterOrder::Nothing], true), Ok(()));
        for orders in [&[ClusterOrder::Nothing][..], &[ClusterOrder::Shared, ClusterOrder::Nothing]] {
            assert_eq!(
                replay(orders, false),
                Err(SynchronizationError::TensorMemory {
                    value: value(3),
                    instruction: instruction(20),
                    reason: "collective issue requires a cluster barrier that publishes its inputs",
                }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_cooperation() {
        // Without an event, a step stands for a block barrier and a cluster barrier.
        let replay = |steps: &[Option<SynchronizationEvent>]| {
            let mut synchronization = fixture(32);
            for (index, step) in steps.iter().enumerate() {
                if let Some(event) = step {
                    synchronization.record(0, instruction(index), event.clone()).unwrap();
                } else {
                    collective(&mut synchronization, index, SynchronizationEvent::Barrier { site: 2 * index });
                    collective(&mut synchronization, index, cluster_barrier(2 * index + 1));
                }
            }

            synchronization.simulate_cluster(&synchronization).map(|_| ())
        };

        let error =
            |index, reason| Err(SynchronizationError::ClusterBarrier { instruction: instruction(index), reason });

        // One cluster barrier at the start covers the signals and all allocations.
        let complete = [
            Some(InitializeSignals),
            None,
            Some(SignalPeer),
            Some(AllocateTensorColumns),
            None,
            Some(DeallocateTensorColumns),
        ];
        assert_eq!(replay(&complete), Ok(()));
        let next = [Some(AllocateTensorColumns), None, Some(DeallocateTensorColumns)];
        assert_eq!(replay(&[&complete[..], &next].concat()), Ok(()));

        // The other CTA might not run yet, still use the columns or not have initialized its hardware barriers.
        let allocation = "allocates tensor memory before a cluster barrier";
        let release = "releases tensor memory without a cluster barrier directly before";
        let signals = "signals the other CTA without a cluster barrier directly before";
        assert_eq!(replay(&[Some(AllocateTensorColumns), None, Some(DeallocateTensorColumns)]), error(0, allocation));
        assert_eq!(replay(&[None, Some(AllocateTensorColumns), Some(DeallocateTensorColumns)]), error(2, release));
        assert_eq!(replay(&[Some(InitializeSignals), Some(SignalPeer), None]), error(1, signals));
        assert_eq!(replay(&[None, Some(InitializeSignals), Some(SignalPeer), None]), error(2, signals));

        let initialization = "signals the other CTA before its hardware barriers are initialized";
        assert_eq!(replay(&[None, Some(SignalPeer), None]), error(1, initialization));

        // A lowering that forgets to record one of two related events must not turn off the rules for the other one.
        let unallocated = "releases tensor memory that it has not allocated";
        assert_eq!(replay(&[None, Some(DeallocateTensorColumns)]), error(1, unallocated));
        let unreleased = "never releases the tensor memory that it allocates";
        assert_eq!(replay(&[None, Some(AllocateTensorColumns), None]), error(1, unreleased));
        let unused = "initializes hardware barriers that the other CTA never signals";
        assert_eq!(replay(&[Some(InitializeSignals), None]), error(0, unused));
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_multicast_copy_before_wgmma() {
        // Each CTA copies one half of an input to both of them. Only a proxy fence after the half of the other CTA lets
        // the matrix instruction read it.
        let barrier = value(5);
        for fenced in [false, true] {
            let ctas = [0, 8].map(|start| {
                let mut synchronization = with_storage(128, [(value(2), ArrayType::new_static(DataType::U8, [16]))]);
                let elected = |synchronization: &mut CtaSynchronization, index, event| {
                    synchronization.record(0, instruction(index), event).unwrap();
                };
                collective(&mut synchronization, 0, SynchronizationEvent::AsyncProxyFence);
                let initialize = SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 };
                elected(&mut synchronization, 1, initialize);
                collective(&mut synchronization, 2, SynchronizationEvent::Barrier { site: 2 });
                collective(&mut synchronization, 3, cluster_barrier(3));
                let expect = SynchronizationEvent::ArriveExpectTransaction { barrier, bytes: 16 };
                elected(&mut synchronization, 4, expect);
                let source = (value(3), transform(start, 8));
                let destination = (value(1), transform(start, 8));
                elected(&mut synchronization, 5, SynchronizationEvent::MulticastCopy { barrier, source, destination });
                elected(&mut synchronization, 6, SynchronizationEvent::WaitBarrier { barrier, generation: 0 });
                collective(&mut synchronization, 7, SynchronizationEvent::Barrier { site: 7 });
                elected(&mut synchronization, 8, SynchronizationEvent::InvalidateBarrier { barrier });
                if fenced {
                    collective(&mut synchronization, 9, SynchronizationEvent::AsyncProxyFence);
                }
                collective(&mut synchronization, 10, SynchronizationEvent::WgmmaFence { accumulator: value(2) });
                collective(&mut synchronization, 11, matrix_issue());
                collective(&mut synchronization, 12, SynchronizationEvent::WgmmaCommit);
                collective(&mut synchronization, 13, SynchronizationEvent::WgmmaWait { remaining: 0 });
                collective(&mut synchronization, 14, SynchronizationEvent::Barrier { site: 14 });
                collective(
                    &mut synchronization,
                    15,
                    SynchronizationEvent::ClusterBarrier { site: 15, order: ClusterOrder::Shared },
                );
                synchronization
            });

            let reason = "requires a shared asynchronous proxy fence before issue";
            let missing = Err(SynchronizationError::Wgmma { instruction: instruction(11), reason });
            assert_eq!(ctas[0].simulate_cluster(&ctas[1]).map(|_| ()), if fenced { Ok(()) } else { missing });
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_deadlock() {
        let mut left = fixture(2);
        collective(&mut left, 0, SynchronizationEvent::Barrier { site: 0 });
        collective(&mut left, 1, cluster_barrier(1));
        assert_eq!(
            left.simulate_cluster(&fixture(2)),
            Err(SynchronizationError::ClusterDeadlock {
                waiting: vec![(0, 0, 1, instruction(1)), (0, 1, 1, instruction(1))],
            }),
        );
        let mut right = fixture(2);
        collective(&mut right, 0, SynchronizationEvent::Barrier { site: 0 });
        collective(&mut right, 1, cluster_barrier(2));
        assert_eq!(
            left.simulate_cluster(&right),
            Err(SynchronizationError::ClusterDeadlock {
                waiting: vec![
                    (0, 0, 1, instruction(1)),
                    (0, 1, 1, instruction(1)),
                    (1, 0, 2, instruction(1)),
                    (1, 1, 2, instruction(1)),
                ],
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_distributed_copy() {
        let mut left = fixture(2);
        let mut right = fixture(2);
        for (block, synchronization) in [&mut left, &mut right].into_iter().enumerate() {
            collective(synchronization, 0, SynchronizationEvent::Barrier { site: 0 });
            collective(synchronization, 1, cluster_barrier(1));
            for thread in 0..2 {
                let selected = transform((1 - block) * 8 + thread as usize * 4, 4);
                synchronization
                    .record(
                        thread,
                        instruction(2),
                        SynchronizationEvent::DistributedCopy {
                            source_block: (1 - block) as u32,
                            source: (value(0), selected.clone()),
                            destination: (value(0), selected),
                        },
                    )
                    .unwrap();
            }
            collective(synchronization, 3, SynchronizationEvent::Barrier { site: 3 });
            collective(synchronization, 4, cluster_barrier(4));
        }

        let trace = left.simulate_cluster(&right).unwrap();
        assert_eq!(
            &trace[8..12],
            &[(0, 0, instruction(2)), (0, 1, instruction(2)), (1, 0, instruction(2)), (1, 1, instruction(2)),],
        );

        let raced = replay_with(&right, |_, thread, _, event| {
            if thread == 0
                && let SynchronizationEvent::DistributedCopy { destination, .. } = event
            {
                destination.1 = transform(8, 4);
            }
            true
        });
        assert_eq!(
            left.simulate_cluster(&raced),
            Err(SynchronizationError::ClusterRace {
                instruction: instruction(2),
                value: value(0),
                first_block: 0,
                first_thread: 0,
                second_block: 1,
                second_thread: 0,
            }),
        );

        let incomplete = replay_with(&right, |_, thread, source, _| thread != 1 || source != instruction(2));
        assert_eq!(
            left.simulate_cluster(&incomplete),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(2),
                reason: "requires every thread of both CTAs to participate",
            }),
        );

        let unprotected = replay_with(&right, |_, _, source, _| source.index() < 3);
        assert_eq!(
            left.simulate_cluster(&unprotected),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(2),
                reason: "requires uniform participation between cluster publication barriers",
            }),
        );

        // The rows of the other CTA might not be visible yet, or it could overwrite them while this one still reads
        // them.
        for (after, weaker, reason) in [
            (false, ClusterOrder::Nothing, "requires uniform participation between cluster publication barriers"),
            (true, ClusterOrder::Shared, "requires a cluster barrier that orders the shared memory of the other CTA"),
        ] {
            let weakened = replay_with(&right, |_, _, source, event| {
                if (source.index() > 2) == after
                    && let SynchronizationEvent::ClusterBarrier { order, .. } = event
                {
                    *order = weaker;
                }

                true
            });

            assert_eq!(
                left.simulate_cluster(&weakened),
                Err(SynchronizationError::ClusterCopy { instruction: instruction(2), reason }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_distributed_copy_before_wgmma() {
        let mut ctas = std::array::from_fn::<_, 2, _>(|_| {
            with_storage(
                128,
                [
                    (value(0), ArrayType::new_static(DataType::U8, [128])),
                    (value(2), ArrayType::new_static(DataType::U8, [16])),
                    (value(3), ArrayType::new_static(DataType::U8, [128])),
                ],
            )
        });
        for (block, synchronization) in ctas.iter_mut().enumerate() {
            collective(synchronization, 0, SynchronizationEvent::AsyncProxyFence);
            collective(synchronization, 1, SynchronizationEvent::WgmmaFence { accumulator: value(2) });
            collective(synchronization, 2, SynchronizationEvent::Barrier { site: 2 });
            collective(synchronization, 3, cluster_barrier(3));

            // The copy replaces an input after the proxy fence. Neither publication barrier renews the fence.
            for thread in 0..128 {
                let byte = transform(thread as usize, 1);
                synchronization
                    .record(
                        thread,
                        instruction(4),
                        SynchronizationEvent::DistributedCopy {
                            source_block: (1 - block) as u32,
                            source: (value(3), byte.clone()),
                            destination: (value(0), byte),
                        },
                    )
                    .unwrap();
            }

            collective(synchronization, 5, SynchronizationEvent::Barrier { site: 5 });
            collective(synchronization, 6, cluster_barrier(6));
            collective(synchronization, 7, matrix_issue());
            collective(synchronization, 8, SynchronizationEvent::WgmmaCommit);
            collective(synchronization, 9, SynchronizationEvent::WgmmaWait { remaining: 0 });
        }

        assert_eq!(
            ctas[0].simulate_cluster(&ctas[1]),
            Err(SynchronizationError::Wgmma {
                instruction: instruction(7),
                reason: "requires a shared asynchronous proxy fence before issue",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_distributed_copy_from_tensor_memory() {
        let mut ctas = [tensor_plan(), tensor_plan()];
        for (block, synchronization) in ctas.iter_mut().enumerate() {
            collective(synchronization, 2, cluster_barrier(2));

            for thread in 0..128 {
                let row = ArrayReferenceTransform::Slice {
                    axes: vec![ArraySliceAxis::new(thread as usize, 1, 1), ArraySliceAxis::new(0, 8, 1)],
                };
                synchronization
                    .record(
                        thread,
                        instruction(3),
                        SynchronizationEvent::DistributedCopy {
                            source_block: (1 - block) as u32,
                            source: (value(2), row.clone()),
                            destination: (value(3), row),
                        },
                    )
                    .unwrap();
            }

            collective(synchronization, 4, SynchronizationEvent::Barrier { site: 4 });
            collective(synchronization, 5, cluster_barrier(5));
            tensor_release(synchronization, 6);
        }

        assert_eq!(
            ctas[0].simulate_cluster(&ctas[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(3),
                reason: "requires a tensor memory operation",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_pending_transaction() {
        let mut reader = fixture(1);
        let mut owner = transaction_plan(1);
        for (block, synchronization) in [&mut reader, &mut owner].into_iter().enumerate() {
            collective(synchronization, 4, SynchronizationEvent::Barrier { site: 4 });
            collective(synchronization, 5, cluster_barrier(5));
            collective(
                synchronization,
                6,
                SynchronizationEvent::DistributedCopy {
                    source_block: (1 - block) as u32,
                    source: (value(1), transform(0, 16)),
                    destination: (value(3), transform(0, 16)),
                },
            );
            collective(synchronization, 7, SynchronizationEvent::Barrier { site: 7 });
            collective(synchronization, 8, cluster_barrier(8));
        }
        assert_eq!(
            reader.simulate_cluster(&owner),
            Err(SynchronizationError::ClusterCopy {
                instruction: instruction(6),
                reason: "accesses an unpublished transaction",
            }),
        );
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_tensor_memory() {
        let mut ctas = std::array::from_fn::<_, 2, _>(|_| {
            with_storage(
                128,
                [
                    (value(0), ArrayType::new_static(DataType::F16, [256, 16])),
                    (value(1), ArrayType::new_static(DataType::F16, [16, 16])),
                    (value(2), ArrayType::new_static(DataType::F32, [256, 16])),
                ],
            )
        });
        for synchronization in &mut ctas {
            for thread in 0..32 {
                synchronization
                    .record(thread, instruction(0), SynchronizationEvent::AllocateTensorMemory { value: value(2) })
                    .unwrap();
            }
            collective(synchronization, 1, SynchronizationEvent::Barrier { site: 1 });
            collective(synchronization, 2, cluster_barrier(2));
        }
        ctas[0]
            .record(
                0,
                instruction(3),
                SynchronizationEvent::IssueTensorMemoryCluster {
                    token: value(3),
                    destination: value(2),
                    left: [0, 128].map(|start| {
                        (
                            value(0),
                            ArrayReferenceTransform::Slice {
                                axes: vec![ArraySliceAxis::new(start, 128, 1), ArraySliceAxis::new(0, 16, 1)],
                            },
                        )
                    }),
                    right: [0, 8].map(|start| {
                        (
                            value(1),
                            ArrayReferenceTransform::Slice {
                                axes: vec![ArraySliceAxis::new(0, 16, 1), ArraySliceAxis::new(start, 8, 1)],
                            },
                        )
                    }),
                    accumulate: false,
                    scales: None,
                    metadata: None,
                },
            )
            .unwrap();
        ctas[0]
            .record(0, instruction(4), SynchronizationEvent::CommitTensorMemoryCluster { token: value(3) })
            .unwrap();
        for (block, synchronization) in ctas.iter_mut().enumerate() {
            synchronization
                .record(0, instruction(5), SynchronizationEvent::WaitTensorMemory { token: value(3) })
                .unwrap();

            // The commit completes in both CTAs, so each of them can load its rows after its own wait and barrier.
            collective(synchronization, 6, SynchronizationEvent::Barrier { site: 6 });
            for thread in 0..128 {
                synchronization
                    .record(
                        thread,
                        instruction(8),
                        SynchronizationEvent::LoadTensorMemory {
                            value: value(2),
                            transform: ArrayReferenceTransform::Slice {
                                axes: vec![
                                    ArraySliceAxis::new(block * 128 + thread as usize, 1, 1),
                                    ArraySliceAxis::new(0, 16, 1),
                                ],
                            },
                        },
                    )
                    .unwrap();
            }
        }

        let mut early = ctas.clone();
        for synchronization in &mut early {
            tensor_release(synchronization, 9);
        }
        assert_eq!(
            early[0].simulate_cluster(&early[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(9),
                reason: "requires a CTA barrier after loading tensor memory",
            }),
        );

        for synchronization in &mut ctas {
            collective(synchronization, 9, SynchronizationEvent::Barrier { site: 9 });
            collective(synchronization, 10, cluster_barrier(10));
        }

        // The single pair of barriers after the loads also covers a second product with the same destination. That
        // product writes the rows of both CTAs, so it requires the cluster barrier.
        let mut repeated = ctas.clone();
        let issue = ctas[0].event(0, 3).unwrap().1.clone();
        let SynchronizationEvent::IssueTensorMemoryCluster { destination, left, right, .. } = issue else {
            unreachable!()
        };
        let issue = SynchronizationEvent::IssueTensorMemoryCluster {
            token: value(4),
            destination,
            left,
            right,
            accumulate: true,
            scales: None,
            metadata: None,
        };
        repeated[0].record(0, instruction(20), issue).unwrap();
        repeated[0]
            .record(0, instruction(21), SynchronizationEvent::CommitTensorMemoryCluster { token: value(4) })
            .unwrap();
        for synchronization in &mut repeated {
            synchronization
                .record(0, instruction(22), SynchronizationEvent::WaitTensorMemory { token: value(4) })
                .unwrap();
            collective(synchronization, 23, SynchronizationEvent::Barrier { site: 23 });
            collective(synchronization, 24, cluster_barrier(24));
            tensor_release(synchronization, 25);
        }
        assert_eq!(repeated[0].simulate_cluster(&repeated[1]).map(|_| ()), Ok(()));

        let unordered = repeated.each_ref().map(|cta| replay_with(cta, |_, _, source, _| source != instruction(10)));
        assert_eq!(
            unordered[0].simulate_cluster(&unordered[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(4),
                instruction: instruction(20),
                reason: "collective issue requires a preceding cluster publication barrier",
            }),
        );

        for synchronization in &mut ctas {
            tensor_release(synchronization, 11);
        }
        let trace = ctas[0].simulate_cluster(&ctas[1]).unwrap();
        assert_eq!(
            trace.iter().filter(|(_, _, source)| *source == instruction(3)).copied().collect::<Vec<_>>(),
            vec![(0, 0, instruction(3))],
        );
        assert_eq!(
            trace.iter().filter(|(_, _, source)| *source == instruction(4)).copied().collect::<Vec<_>>(),
            vec![(0, 0, instruction(4))],
        );

        // A local commit cannot publish an issue that reserves both CTAs' inputs.
        let local = replay_with(&ctas[0], |_, _, source, event| {
            if source == instruction(4) {
                *event = SynchronizationEvent::CommitTensorMemory { token: value(3) };
            }
            true
        });
        assert_eq!(
            local.simulate_cluster(&ctas[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(4),
                reason: "commit scope differs from the issued operation",
            }),
        );

        // CTA zero reads rows 0 through 127 of its local left input. A concurrent write to row 128 is independent.
        let row_128 = ArrayReferenceTransform::Slice {
            axes: vec![ArraySliceAxis::new(128, 1, 1), ArraySliceAxis::new(0, 16, 1)],
        };
        let disjoint = with_cluster_write(&ctas[0], 1, row_128.clone());
        let updated = disjoint.simulate_cluster(&ctas[1]).unwrap();
        assert_eq!(updated.into_iter().filter(|entry| *entry != (0, 1, instruction(12))).collect::<Vec<_>>(), trace);

        let overlapping = with_cluster_write(
            &ctas[0],
            1,
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 16, 1)] },
        );
        let conflict = SynchronizationError::TensorMemory {
            value: value(0),
            instruction: instruction(12),
            reason: "input is reserved by unfinished matrix work",
        };
        assert_eq!(overlapping.simulate_cluster(&ctas[1]), Err(conflict.clone()));

        // The same row 128 belongs to the peer's selection.
        let peer = with_cluster_write(&ctas[1], 1, row_128);
        assert_eq!(ctas[0].simulate_cluster(&peer), Err(conflict));

        // A row exchange before the wait can overwrite the rows that the product reads from the peer, but not the rows
        // that it reads from the local block.
        for (offset, expected) in [
            (128, Ok(())),
            (
                0,
                Err(SynchronizationError::TensorMemory {
                    value: value(0),
                    instruction: instruction(15),
                    reason: "input is reserved by unfinished matrix work",
                }),
            ),
        ] {
            let mut block = 0;
            let exchanged = ctas.each_ref().map(|cta| {
                let result = replay_with(cta, |result, thread, source, _| {
                    // Only thread zero waits for the product before all threads reach the next barrier.
                    if source == instruction(if thread == 0 { 5 } else { 6 }) {
                        let row = (block * 128 + offset) % 256 + thread as usize;
                        let axes = vec![ArraySliceAxis::new(row, 1, 1), ArraySliceAxis::new(0, 16, 1)];
                        let selection = (value(0), ArrayReferenceTransform::Slice { axes });
                        for (index, event) in [
                            (13, SynchronizationEvent::Barrier { site: 13 }),
                            (14, cluster_barrier(14)),
                            (
                                15,
                                SynchronizationEvent::DistributedCopy {
                                    source_block: 1 - block as u32,
                                    source: selection.clone(),
                                    destination: selection,
                                },
                            ),
                            (16, SynchronizationEvent::Barrier { site: 16 }),
                            (17, cluster_barrier(17)),
                        ] {
                            result.record(thread, instruction(index), event).unwrap();
                        }
                    }
                    true
                });
                block += 1;
                result
            });
            assert_eq!(exchanged[0].simulate_cluster(&exchanged[1]).map(|_| ()), expected);
        }

        // Thread zero in the peer may perform independent work before waiting for the elected issue.
        let peer = with_cluster_write(
            &ctas[1],
            0,
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 16, 1)] },
        );
        let peer_trace = ctas[0].simulate_cluster(&peer).unwrap();
        let issue = peer_trace.iter().position(|entry| *entry == (0, 0, instruction(3))).unwrap();
        let write = peer_trace.iter().position(|entry| *entry == (1, 0, instruction(12))).unwrap();
        let wait = peer_trace.iter().position(|entry| *entry == (1, 0, instruction(5))).unwrap();
        assert!(issue < write && write < wait);

        // A tensor memory product must read the local allocation's rows in each CTA.
        let reversed = ctas.each_ref().map(|cta| {
            replay_with(cta, |result, thread, source, event| {
                if source == instruction(0) {
                    result
                        .record(thread, instruction(13), SynchronizationEvent::AllocateTensorMemory { value: value(0) })
                        .unwrap();
                }
                if source == instruction(2) {
                    result
                        .record(thread, instruction(14), SynchronizationEvent::StoreTensorMemory { value: value(0) })
                        .unwrap();
                    result.record(thread, instruction(15), SynchronizationEvent::Barrier { site: 15 }).unwrap();
                }
                if let SynchronizationEvent::IssueTensorMemoryCluster { left, .. } = event {
                    left.swap(0, 1);
                }
                true
            })
        });
        assert_eq!(
            reversed[0].simulate_cluster(&reversed[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(0),
                instruction: instruction(3),
                reason: "cluster product requires each CTA's rows of the same tensor memory input",
            }),
        );

        // Each CTA holds only its own rows of an accumulator or a left input, whose elements can have the type of
        // scales.
        let mut complete = ctas.each_ref().map(|cta| {
            replay_with(cta, |_, _, _, event| {
                if let SynchronizationEvent::LoadTensorMemory { transform, .. } = event {
                    let axes = vec![ArraySliceAxis::new(0, 256, 1), ArraySliceAxis::new(0, 16, 1)];
                    *transform = ArrayReferenceTransform::Slice { axes };
                }
                true
            })
        });
        for data_type in [DataType::F32, DataType::F8E4M3FN] {
            for cta in &mut complete {
                cta.storage.insert(value(2), ArrayType::new_static(data_type, [256, 16]));
            }
            assert_eq!(
                complete[0].simulate_cluster(&complete[1]),
                Err(SynchronizationError::TensorMemory {
                    value: value(2),
                    instruction: instruction(8),
                    reason: "load exceeds this CTA's allocated tensor memory rows",
                }),
            );
        }

        // Check both ends of the partition. A load starting on the last local row can still cross the boundary.
        for (block, rows) in [(0, ArraySliceAxis::new(127, 2, 1)), (1, ArraySliceAxis::new(0, 1, 1))] {
            let mut wrong_rows = ctas.clone();
            wrong_rows[block] = replay_with(&ctas[block], |_, thread, _, event| {
                if thread == 0
                    && let SynchronizationEvent::LoadTensorMemory { transform, .. } = event
                {
                    *transform = ArrayReferenceTransform::Slice { axes: vec![rows, ArraySliceAxis::new(0, 16, 1)] };
                }
                true
            });
            assert_eq!(
                wrong_rows[0].simulate_cluster(&wrong_rows[1]),
                Err(SynchronizationError::TensorMemory {
                    value: value(2),
                    instruction: instruction(8),
                    reason: "load exceeds this CTA's allocated tensor memory rows",
                }),
            );
        }

        let incomplete = replay_with(&ctas[1], |_, thread, source, _| thread != 31 || source != instruction(8));
        assert_eq!(
            ctas[0].simulate_cluster(&incomplete),
            Err(SynchronizationError::TensorMemory {
                value: value(2),
                instruction: instruction(8),
                reason: "deadlocks on non-uniform collective participation",
            }),
        );

        // Neither the wait nor the local barrier of one CTA can replace those of the other.
        for (block, missing) in [(0, 5), (0, 6), (1, 5), (1, 6)] {
            let mut unpublished = ctas.clone();
            unpublished[block] = replay_with(&ctas[block], |_, _, source, _| source != instruction(missing));
            assert_eq!(
                unpublished[0].simulate_cluster(&unpublished[1]),
                Err(SynchronizationError::TensorMemory {
                    value: value(2),
                    instruction: instruction(8),
                    reason: "matrix completion is not published to the CTA",
                }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_tensor_memory_load_shape() {
        for shape in [vec![], vec![255, 16]] {
            let axes = shape.iter().map(|extent| ArraySliceAxis::new(0, *extent, 1)).collect();
            let mut synchronization = with_storage(128, [(value(2), ArrayType::new_static(DataType::F32, shape))]);
            collective(
                &mut synchronization,
                0,
                SynchronizationEvent::LoadTensorMemory {
                    value: value(2),
                    transform: ArrayReferenceTransform::Slice { axes },
                },
            );

            assert_eq!(
                synchronization.simulate_cluster(&synchronization),
                Err(SynchronizationError::TensorMemory {
                    value: value(2),
                    instruction: instruction(0),
                    reason: "cluster loads require a rank-2 array with a positive even row count",
                }),
            );
        }
    }

    #[test]
    fn test_cta_synchronization_simulate_cluster_tensor_memory_copy() {
        let scale_type = ArrayType::new_static(DataType::F8E8M0FNU, [128, 4]);
        let mut ctas = std::array::from_fn::<_, 2, _>(|_| {
            with_storage(128, [(value(0), scale_type.clone()), (value(2), scale_type.clone())])
        });
        let whole =
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 128, 1), ArraySliceAxis::new(0, 4, 1)] };
        for synchronization in &mut ctas {
            for thread in 0..32 {
                synchronization
                    .record(thread, instruction(0), SynchronizationEvent::AllocateTensorMemory { value: value(2) })
                    .unwrap();
            }
            collective(synchronization, 1, SynchronizationEvent::Barrier { site: 1 });
            collective(synchronization, 2, cluster_barrier(2));
        }
        ctas[0]
            .record(
                0,
                instruction(3),
                SynchronizationEvent::CopyTensorMemoryCluster {
                    token: value(3),
                    source: (value(0), whole.clone()),
                    destination: value(2),
                },
            )
            .unwrap();
        ctas[0]
            .record(0, instruction(4), SynchronizationEvent::CommitTensorMemoryCluster { token: value(3) })
            .unwrap();
        for synchronization in &mut ctas {
            synchronization
                .record(0, instruction(5), SynchronizationEvent::WaitTensorMemory { token: value(3) })
                .unwrap();
            collective(synchronization, 6, SynchronizationEvent::Barrier { site: 6 });
            collective(synchronization, 7, cluster_barrier(7));
            tensor_release(synchronization, 8);
        }

        let trace = ctas[0].simulate_cluster(&ctas[1]).unwrap();
        assert_eq!(
            trace.iter().filter(|(_, _, source)| *source == instruction(3)).copied().collect::<Vec<_>>(),
            vec![(0, 0, instruction(3))],
        );

        // Each CTA can load all rows of the scales.
        let loaded = ctas.each_ref().map(|cta| {
            replay_with(cta, |result, thread, source, _| {
                if source == instruction(7) {
                    let event = SynchronizationEvent::LoadTensorMemory { value: value(2), transform: whole.clone() };
                    result.record(thread, instruction(9), event).unwrap();
                    result.record(thread, instruction(10), SynchronizationEvent::Barrier { site: 10 }).unwrap();
                }
                true
            })
        });
        assert_eq!(loaded[0].simulate_cluster(&loaded[1]).map(|_| ()), Ok(()));

        // Both CTAs read their local scales, even though only one thread issues the copy.
        for block in 0..2 {
            let mut conflicting = ctas.clone();
            conflicting[block] = with_cluster_write(&ctas[block], 1, whole.clone());
            assert_eq!(
                conflicting[0].simulate_cluster(&conflicting[1]),
                Err(SynchronizationError::TensorMemory {
                    value: value(0),
                    instruction: instruction(12),
                    reason: "input is reserved by unfinished matrix work",
                }),
            );
        }

        let duplicate_commit = replay_with(&ctas[0], |result, thread, source, event| {
            if source == instruction(4) {
                result.record(thread, source, event.clone()).unwrap();
            }
            true
        });
        assert_eq!(
            duplicate_commit.simulate_cluster(&ctas[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(4),
                reason: "is committed more than once",
            }),
        );

        let uncommitted = replay_with(&ctas[0], |_, _, source, _| source != instruction(4));
        assert_eq!(
            uncommitted.simulate_cluster(&ctas[1]),
            Err(SynchronizationError::TensorMemory {
                value: value(3),
                instruction: instruction(5),
                reason: "collective wait has no committed issue",
            }),
        );
    }

    #[test]
    fn test_product_synchronization_validate_register_participants() {
        let roles = ProductRoles::separate(AccumulatorStorage::Registers, 128);
        let pipeline = ProductSynchronization::new(instruction(1), 2, roles);

        // Each of the two slots has an input barrier and a release barrier.
        let offsets = [ProductBarrier::Input, ProductBarrier::Release].map(|barrier| barrier.offset(2));
        let arrivals = |input, release| {
            offsets
                .into_iter()
                .zip([input, release])
                .flat_map(|(first, count)| [(first, count), (first + 1, count)])
        };
        assert_eq!(pipeline.validate_register_participants(160, 4, arrivals(1, 4)), Ok(()));
        let error = |reason| Err(SynchronizationError::Barrier { instruction: instruction(1), reason });
        let arrivals_error = error("requires an arrival from each owner of every product barrier");
        for (input, release) in [(2, 4), (1, 3), (1, 5), (4, 1)] {
            assert_eq!(pipeline.validate_register_participants(160, 4, arrivals(input, release)), arrivals_error);
        }
        assert_eq!(pipeline.validate_register_participants(160, 4, [].into_iter()), arrivals_error);

        // The block must have the computation warps of the layout and one more.
        let roles_error = error("requires a separate copy warp after the computation warps");
        assert_eq!(pipeline.validate_register_participants(128, 4, arrivals(1, 4)), roles_error);
        assert_eq!(pipeline.validate_register_participants(160, 2, arrivals(1, 2)), roles_error);
        let shared = ProductRoles::shared(AccumulatorStorage::Registers, 160);
        let shared = ProductSynchronization::new(instruction(1), 2, shared);
        assert_eq!(shared.validate_register_participants(160, 4, arrivals(1, 4)), roles_error);
    }

    #[test]
    fn test_product_synchronization_validate_participants() {
        let mut pipeline = ProductSynchronization::new(instruction(1), 2, specialized_roles(128));
        let check = |pipeline: &ProductSynchronization, matrix, scales, counts: &[usize]| {
            pipeline.validate_participants(192, matrix, 128, scales, counts.iter().copied())
        };

        // Initial, two inputs, two projections, two sets of rows, two releases and two scale copies.
        let mut counts = [4, 1, 1, 1, 1, 4, 4, 1, 1, 1, 1];
        let scaled = || Some((9..11, true));
        assert_eq!(check(&pipeline, 1, None, &counts[..9]), Ok(()));
        assert_eq!(check(&pipeline, 32, scaled(), &counts), Ok(()));
        assert_eq!(check(&pipeline, 32, Some((9..10, false)), &counts[..10]), Ok(()));
        assert!(check(&pipeline, 32, None, &counts[..9]).is_err());
        assert!(check(&pipeline, 1, scaled(), &counts).is_err());
        assert!(check(&pipeline, 32, Some((8..10, true)), &counts).is_err());
        assert!(check(&pipeline, 32, Some((9..12, true)), &counts).is_err());
        assert!(check(&pipeline, 32, scaled(), &counts[..10]).is_err());
        for slot in 0..counts.len() {
            counts[slot] += 1;
            assert!(check(&pipeline, 32, scaled(), &counts).is_err());
            counts[slot] -= 1;
        }

        // Counts of the right groups in the wrong order would make the projections wait for four warps.
        let mut exchanged = counts;
        exchanged[3..7].rotate_left(2);
        let arrivals_error = Err(SynchronizationError::Barrier {
            instruction: instruction(1),
            reason: "requires an arrival from each owner of every product barrier",
        });
        assert_eq!(check(&pipeline, 1, None, &exchanged[..9]), arrivals_error);
        assert_eq!(check(&pipeline, 32, scaled(), &exchanged), arrivals_error);

        // The warps that serve the rows must be separate and in the expected order.
        let swapped = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Rows, 0..4)?;
            roles.assign(WarpRole::Copy, 4..5)?;
            roles.assign(WarpRole::Matrix, 5..6)
        });
        for roles in [
            ProductRoles::shared(AccumulatorStorage::TensorMemory, 192),
            specialized_roles(128).with_layout(&swapped.unwrap()),
        ] {
            pipeline.roles = roles;
            assert_eq!(
                check(&pipeline, 1, None, &counts[..9]),
                Err(SynchronizationError::Barrier {
                    instruction: instruction(1),
                    reason: "requires separate matrix and copy warps after the computation warps",
                }),
            );
        }

        pipeline.roles = specialized_roles(256);
        let paired =
            |threads, counts: &[usize]| pipeline.validate_participants(threads, 32, 256, None, counts.iter().copied());
        assert!(paired(320, &counts[..9]).is_err());
        counts[0] = 8;
        assert_eq!(paired(320, &counts[..9]), Ok(()));
        assert!(paired(192, &counts[..9]).is_err());
        let three = ProductSynchronization::new(instruction(1), 3, specialized_roles(128));
        let arrivals = [4, 1, 1, 1, 1, 1, 4, 4, 1, 1, 1, 1].into_iter();
        assert!(three.validate_participants(192, 32, 128, Some((11..12, false)), arrivals).is_err());
    }

    #[test]
    fn test_product_synchronization_reclaimed_input() {
        let reserve = |retired, live, bytes, stride, payload, barriers| {
            ProductSynchronization::reclaim(retired, live, bytes, stride, payload, 3, barriers)
        };
        let packed = 0..2048;
        assert_eq!(reserve(0..4096, 4096..8192, 2048, 9216, 8200, 26632), Some(packed.clone()));
        assert_eq!(reserve(4096..8192, 0..4096, 2048, 8192, 8192, 24576), Some(4096..6144));
        assert_eq!(reserve(0..4096, 3072..8192, 2048, 8192, 8192, 24576), None);
        assert_eq!(reserve(0..1024, 4096..8192, 2048, 8192, 8192, 24576), None);
        assert_eq!(reserve(128..4096, 4096..8192, 2048, 8192, 8192, 24576), None);
        assert_eq!(reserve(0..4096, 4096..8192, 2048, 8192, 8192, 24575), None);
        assert_eq!(reserve(0..4096, 4096..8192, 2048, 8192, 8200, 24584), None);
        assert_eq!(reserve(0..4096, 4096..8192, usize::MAX, 8192, 8192, 24576), None);

        let mut sync = ProductSynchronization::new(instruction(1), 3, specialized_roles(128));
        for action in [
            ProductAction::WaitForReuse,
            ProductAction::Copy { expected: 8192, transferred: 8192 },
            ProductAction::WaitForInitial,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::WaitForRows,
            ProductAction::Accumulate,
        ] {
            sync.record(action);
        }
        sync.packed_load(packed.clone()).unwrap();
        for action in [
            ProductAction::Initialize { warps: 4 },
            ProductAction::WaitForProjection,
            ProductAction::WaitForData,
            ProductAction::WaitForPrevious { distance: 1 },
        ] {
            sync.record(action);
        }
        sync.packed_store(packed.clone()).unwrap();
        sync.record(ProductAction::Publish { warps: 4 });
        sync.record(ProductAction::Drain);
        let valid = |sync: &ProductSynchronization| sync.validate_reclaimed_input(Some(packed.clone()));
        assert_eq!(valid(&sync), Ok(()));
        assert!(sync.validate_reclaimed_input(None).is_err());
        assert!(sync.validate_reclaimed_input(Some(1024..3072)).is_err());
        sync.packed_store.as_mut().unwrap().0 = usize::MAX;
        assert!(valid(&sync).is_err());
        sync.packed_store.as_mut().unwrap().0 = 1;
        assert!(valid(&sync).is_err());
        sync.packed_store.as_mut().unwrap().0 = 4;
        sync.packed_load.as_mut().unwrap().0 -= 1;
        assert!(valid(&sync).is_err());
        sync.packed_load.as_mut().unwrap().0 += 1;
        sync.packed_load.as_mut().unwrap().1 = 256..2304;
        assert!(valid(&sync).is_err());
        sync.packed_load.as_mut().unwrap().1 = packed.clone();
        assert_eq!(valid(&sync), Ok(()));
        sync.copies.remove(0);
        assert!(valid(&sync).is_err());
        assert!(sync.packed_store(packed.clone()).is_err());
        assert!(sync.packed_load(packed).is_err());
    }

    #[test]
    fn test_product_synchronization_validate_columns() {
        let pipeline = ProductSynchronization::new(instruction(1), 2, specialized_roles(128));
        let sum = Some(128..256);
        assert_eq!(pipeline.validate_columns(256, Some(0..64), [64..96, 96..128], sum.clone(), 32), Ok(()));

        // The packed input fits in either slot, but two simultaneous projections need all 64 columns.
        assert_eq!(
            pipeline.validate_columns(256, Some(0..64), [64..96, 96..128], sum.clone(), 64),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires one or two equally sized intermediate slots large enough for the product rows",
            }),
        );

        // The second intermediate tile is still live while the previous product reads the first.
        assert_eq!(
            pipeline.validate_columns(256, Some(0..64), [64..96, 80..112], sum, 32),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires disjoint product tiles within the tensor memory allocation",
            }),
        );
    }

    #[test]
    fn test_product_synchronization_simulate() {
        let mut pipeline = ProductSynchronization::new(instruction(1), 3, specialized_roles(128));
        for action in [
            ProductAction::WaitForReuse,
            ProductAction::Copy { expected: 128, transferred: 128 },
            ProductAction::WaitForInitial,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::WaitForRows,
            ProductAction::Accumulate,
            ProductAction::Initialize { warps: 4 },
            ProductAction::WaitForProjection,
            ProductAction::WaitForData,
            ProductAction::WaitForPrevious { distance: 1 },
            ProductAction::Publish { warps: 4 },
            ProductAction::Drain,
        ] {
            pipeline.record(action);
        }
        assert_eq!(pipeline.simulate(), Ok(()));

        // The smallest ring must have room for the next projection before issuing the current accumulation.
        pipeline.stages = 2;
        assert_eq!(pipeline.simulate(), Ok(()));

        // Issuing the update before waiting for the next input must still prime and drain both slots.
        pipeline.products[1..].rotate_left(2);
        pipeline.rows.swap(1, 2);
        assert_eq!(pipeline.simulate(), Ok(()));
        pipeline.rows.swap(1, 2);
        pipeline.products[1..].rotate_right(2);

        pipeline.copies[1] = ProductAction::Copy { expected: 128, transferred: 112 };
        assert_eq!(
            pipeline.simulate(),
            Err(SynchronizationError::Copy {
                instruction: instruction(1),
                reason: "requires matching aligned transaction bytes",
            }),
        );

        // Even an entirely padded visit advances the barrier in the deepest ring.
        pipeline.stages = MAXIMUM_COPY_GROUPS;
        pipeline.copies[1] = ProductAction::Copy { expected: 0, transferred: 0 };
        assert_eq!(pipeline.simulate(), Ok(()));

        pipeline.rows[4] = ProductAction::Publish { warps: 3 };
        assert_eq!(
            pipeline.simulate(),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires publication by all four warps",
            }),
        );
    }

    #[test]
    fn test_product_synchronization_simulate_single_product() {
        let copies = [ProductAction::WaitForReuse, ProductAction::Copy { expected: 128, transferred: 128 }];
        let run = |stages, actions: &[ProductAction]| {
            let mut pipeline = ProductSynchronization::new(instruction(1), stages, specialized_roles(128));
            for &action in copies.iter().chain(actions) {
                pipeline.record(action);
            }
            pipeline.simulate()
        };

        // The computation warps read only staged inputs. The previous accumulation can overlap the next rows.
        let accumulate = |distance| {
            [
                ProductAction::WaitForInitial,
                ProductAction::WaitForInput,
                ProductAction::WaitForRows,
                ProductAction::Accumulate,
                ProductAction::Initialize { warps: 4 },
                ProductAction::WaitForData,
                ProductAction::WaitForPrevious { distance },
                ProductAction::Publish { warps: 4 },
                ProductAction::Drain,
            ]
        };
        for stages in 2..=8 {
            assert_eq!(run(stages, &accumulate(1)), Ok(()));
            let mut delayed = accumulate(2).to_vec();
            assert!(run(stages, &delayed).is_err());
            delayed.insert(delayed.len() - 1, ProductAction::WaitForPrevious { distance: 2 });
            assert_eq!(run(stages, &delayed), Ok(()));
        }

        // Waiting for the third most recent accumulation would let the rows overwrite an input that is still in use.
        assert_eq!(
            run(4, &accumulate(3)),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires ordered row accesses and drain",
            }),
        );

        // The computation warps only store tiles, so the matrix issuer releases each input slot on their behalf.
        let store = [
            ProductAction::WaitForInitial,
            ProductAction::WaitForRows,
            ProductAction::Release,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::Initialize { warps: 4 },
            ProductAction::WaitForProjection,
            ProductAction::WaitForData,
            ProductAction::Publish { warps: 4 },
        ];
        for stages in 2..=8 {
            assert_eq!(run(stages, &store), Ok(()));
        }
    }

    #[test]
    fn test_product_synchronization_simulate_paired_rows() {
        let mut pipeline = ProductSynchronization::new(instruction(1), 3, specialized_roles(256));
        for action in [
            ProductAction::WaitForReuse,
            ProductAction::Copy { expected: 128, transferred: 128 },
            ProductAction::WaitForInitial,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::WaitForRows,
            ProductAction::Multiply,
            ProductAction::WaitForRows,
            ProductAction::Accumulate,
            ProductAction::Initialize { warps: 8 },
            ProductAction::WaitForProjection,
            ProductAction::WaitForPrevious { distance: 1 },
            ProductAction::Publish { warps: 4 },
            ProductAction::Drain,
        ] {
            pipeline.record(action);
        }
        assert_eq!(pipeline.simulate(), Ok(()));

        // Acquiring the next joint projection alone does not release the sum for rescaling.
        pipeline.rows.remove(2);
        assert_eq!(
            pipeline.simulate(),
            Err(SynchronizationError::Barrier {
                instruction: instruction(1),
                reason: "requires the row waits and publications to match the paired projection order",
            }),
        );

        // With separate projections only the copy issuer acquires releases during the loop. The row warps must acquire
        // every remaining release before invalidation, even if the sum is already available.
        pipeline.products = vec![
            ProductAction::WaitForInitial,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::Project,
            ProductAction::WaitForRows,
            ProductAction::Multiply,
            ProductAction::WaitForInput,
            ProductAction::Project,
            ProductAction::WaitForRows,
            ProductAction::Accumulate,
            ProductAction::Project,
        ];
        for stages in 2..=MAXIMUM_COPY_GROUPS {
            pipeline.stages = stages;
            pipeline.rows.truncate(3);
            pipeline.rows.extend((2..=stages).rev().map(|distance| ProductAction::WaitForPrevious { distance }));
            pipeline.rows.push(ProductAction::Drain);
            assert_eq!(pipeline.simulate(), Ok(()));
            pipeline.rows.remove(3);
            assert!(pipeline.simulate().is_err());
            pipeline.rows.insert(3, ProductAction::WaitForPrevious { distance: 1 });
            assert!(pipeline.simulate().is_err());
        }
    }

    #[test]
    fn test_product_synchronization_simulate_explicit() {
        let reuse = ProductAction::WaitForReuse;
        let copy = ProductAction::Copy { expected: 256, transferred: 256 };
        let input = ProductAction::WaitForInput;
        let accumulate = ProductAction::Accumulate;
        let drain = ProductAction::Drain;
        let run = |stages, actions: &[ProductAction]| {
            let mut ring = ProductSynchronization::new(instruction(1), stages, specialized_roles(128));
            for &action in actions {
                ring.record(action);
                ring.record_election(ProductRole::Copy);
                ring.record_election(ProductRole::Product);
            }
            ring.simulate()
        };
        let barrier = |reason| Err(SynchronizationError::Barrier { instruction: instruction(1), reason });
        let unelected = barrier("requires an election between the waits of a warp and its next effect");

        // Without one of the elections, a slow thread of the issuing warp could still wait while the elected thread
        // signals or invalidates the barriers. The actions are in the order of emission, so an election of the product
        // warp follows the last wait of the copy warp.
        for missing in [reuse, drain, input] {
            let mut ring = ProductSynchronization::new(instruction(1), 2, specialized_roles(128));
            for action in [reuse, copy, drain, input, accumulate] {
                ring.record(action);
                if action.is_wait() && action != missing {
                    ring.record_election(if action == input { ProductRole::Product } else { ProductRole::Copy });
                }
                if action == drain {
                    ring.record_effect(ProductRole::Copy);
                }
            }
            assert_eq!(ring.simulate(), unelected);
        }

        // An election of one warp does not hold the threads of the other one.
        let mut ring = ProductSynchronization::new(instruction(1), 2, specialized_roles(128));
        ring.record(reuse);
        ring.record_election(ProductRole::Product);
        for action in [copy, drain, input] {
            ring.record(action);
        }
        ring.record_election(ProductRole::Copy);
        ring.record_election(ProductRole::Product);
        ring.record(accumulate);
        assert_eq!(ring.simulate(), unelected);

        for stages in 2..=8 {
            assert_eq!(run(stages, &[reuse, copy, input, accumulate, drain]), Ok(()));

            // Without this wait, a copy overwrites a slot that an earlier product may still read.
            let missing_reuse = barrier("requires input release before reuse");
            assert_eq!(run(stages, &[copy, input, accumulate, drain]), missing_reuse);
            assert_eq!(run(stages, &[copy, reuse, input, accumulate, drain]), missing_reuse);

            // Without this wait, the product reads a slot before its copies arrive.
            let missing_input = barrier("requires ordered product issues and waits");
            assert_eq!(run(stages, &[reuse, copy, accumulate, drain]), missing_input);
            assert_eq!(run(stages, &[reuse, copy, accumulate, input, drain]), missing_input);

            // Without this wait, the last products can signal barriers whose storage the loop already released.
            let missing_drain = barrier("requires ordered row accesses and drain");
            assert_eq!(run(stages, &[reuse, copy, input, accumulate]), missing_drain);
            assert_eq!(run(stages, &[reuse, copy, input, accumulate, drain, drain]), missing_drain);
        }

        // In a cluster, both blocks credit the same barrier. Expecting only the bytes of one block would release the
        // product while the other block still copies its part.
        assert_eq!(
            run(2, &[reuse, ProductAction::Copy { expected: 128, transferred: 256 }, input, accumulate, drain]),
            Err(SynchronizationError::Copy {
                instruction: instruction(1),
                reason: "requires matching aligned transaction bytes",
            }),
        );
        assert_eq!(
            run(1, &[reuse, copy, input, accumulate, drain]),
            barrier("requires between two and eight input slots")
        );
    }

    #[test]
    fn test_product_synchronization_simulate_early_release() {
        let reuse = ProductAction::WaitForReuse;
        let left = ProductAction::WaitForLeft;
        let copy_left = ProductAction::CopyLeft;
        let copy = ProductAction::Copy { expected: 256, transferred: 256 };
        let input = ProductAction::WaitForInput;
        let multiply = ProductAction::Multiply;
        let release = ProductAction::ReleaseLeft;
        let accumulate = ProductAction::Accumulate;
        let drain_left = ProductAction::DrainLeft;
        let drain = ProductAction::Drain;
        let run = |stages, copies: &[ProductAction], products: &[ProductAction], drains: &[ProductAction]| {
            let mut ring = ProductSynchronization::new(instruction(1), stages, specialized_roles(128));
            for &action in [copies, products, drains].into_iter().flatten() {
                ring.record(action);
                ring.record_election(ProductRole::Copy);
                ring.record_election(ProductRole::Product);
            }
            ring.simulate()
        };
        let barrier = |reason| Err(SynchronizationError::Barrier { instruction: instruction(1), reason });

        let copies = [left, copy_left, reuse, copy];
        let products = [input, multiply, release, accumulate];
        let drains = [drain_left, drain];
        assert_eq!(run(2, &copies, &products, &drains), Ok(()));

        // The copy warp waits again before it refills the right input, which takes a second election.
        for missing in [left, reuse, input, drain] {
            let mut ring = ProductSynchronization::new(instruction(1), 2, specialized_roles(128));
            for action in copies.into_iter().chain(drains).chain(products) {
                ring.record(action);
                if action.is_wait() && ![missing, drain_left].contains(&action) {
                    ring.record_election(if action == input { ProductRole::Product } else { ProductRole::Copy });
                }
                if action == drain {
                    ring.record_effect(ProductRole::Copy);
                }
            }
            assert_eq!(
                ring.simulate(),
                barrier("requires an election between the waits of a warp and its next effect"),
            );
        }

        // The left copy overwrites an input that the product still reads, or the right copy does.
        for copies in [
            &[copy_left, left, reuse, copy][..],
            &[copy_left, reuse, copy],
            &[left, copy_left, copy, reuse],
            &[left, copy_left, copy],
        ] {
            assert_eq!(run(2, copies, &products, &drains), barrier("requires input release before reuse"));
        }

        // A commit covers only the instructions before it, so this release would not wait for the product.
        for products in [
            &[input, release, multiply, accumulate][..],
            &[input, multiply, accumulate, release],
            &[input, multiply, accumulate],
            &[multiply, release, input, accumulate],
        ] {
            assert_eq!(run(2, &copies, products, &drains), barrier("requires ordered product issues and waits"));
        }

        // The last releases must arrive before the loop gives up the storage of their barriers.
        for drains in [&[drain][..], &[drain_left], &[drain, drain_left]] {
            assert_eq!(run(2, &copies, &products, drains), barrier("requires ordered row accesses and drain"));
        }

        // Only two barriers serve the early release, and a ring that does not wait for them cannot signal them.
        assert_eq!(run(3, &copies, &products, &drains), barrier("requires input release before reuse"));
        assert_eq!(run(2, &[reuse, copy], &products, &[drain]), barrier("requires ordered product issues and waits"));
    }

    #[test]
    fn test_global_accesses_check() {
        let outer = InstructionId::new(RegionId::new(7), 0);
        let check = |accesses: &[(InstructionId, ReferenceAccessMode)], read, repeated, weakened| {
            let mut record = GlobalAccesses::default();
            for &(instruction, mode) in accesses {
                record.record(value(0), instruction, mode);
            }

            if repeated {
                record.repeat();
            }

            if weakened {
                record.weaken();
            }

            record.check([(value(0), read)])
        };

        // One instruction writes each element once, no matter how many native stores it needs.
        let write = (instruction(0), ReferenceAccessMode::Write);
        assert_eq!(check(&[write, write], false, false, true), Ok(()));

        // A second instruction, a loop or a sequential axis can access the same elements again. A parameter without any
        // recorded write points to an emitter that does not record its accesses.
        let conflict = Err(SynchronizationError::GlobalOrder { parameter: value(0) });
        for (accesses, read, repeated) in [
            (&[write, (instruction(1), ReferenceAccessMode::Write)][..], false, false),
            (&[write, (instruction(1), ReferenceAccessMode::Read)], false, false),
            (&[write, (instruction(0), ReferenceAccessMode::Read)], false, false),
            (&[(outer, ReferenceAccessMode::Write)], false, false),
            (&[write], false, true),
            (&[write], true, false),
            (&[], false, false),
        ] {
            assert_eq!(check(accesses, read, repeated, true), conflict, "{accesses:?} {read} {repeated}");
            assert_eq!(check(accesses, read, repeated, false), Ok(()));
        }

        // Without its join, a store may only be followed by accesses to other parameters until the next join.
        for (parameter, mode, joined, expected) in [
            (1, ReferenceAccessMode::Write, false, Ok(())),
            (0, ReferenceAccessMode::Write, true, Ok(())),
            (0, ReferenceAccessMode::Write, false, conflict.clone()),
            (0, ReferenceAccessMode::Read, false, conflict),
        ] {
            let mut record = GlobalAccesses::default();
            record.record(value(0), instruction(0), ReferenceAccessMode::Write);
            record.omit_join(instruction(0));
            if joined {
                record.join();
            }

            record.record(value(parameter), instruction(1), mode);
            assert_eq!(record.check([]), expected);
        }
    }

    #[test]
    fn test_store_synchronization_simulate() {
        let run = |pair, actions: &[StoreAction]| {
            let mut store = StoreSynchronization::new(instruction(1), pair);
            for &action in actions {
                store.record(action);
            }
            store.simulate()
        };
        let barrier = |reason| Err(SynchronizationError::Barrier { instruction: instruction(1), reason });
        let overwritten = barrier("overwrites a tensor memory half before its result is stored");
        let released = barrier("releases tensor memory before the last result is stored");

        // The store overlaps the next product, whose wait joins both warpgroups.
        let program = [BeginProgram, Join, Load, Multiply, Wait, Join, Defer];
        let drain = [BeginDrain, Load, Join, Release];
        assert_eq!(run(false, &[&program[..], &drain].concat()), Ok(()));

        // The product must finish and all threads must join before the result counts as complete.
        let incomplete = barrier("defers a result before it is complete or the previous one is stored");
        for program in [
            &[BeginProgram, Join, Load, Multiply, Join, Defer][..],
            &[BeginProgram, Join, Load, Multiply, Wait, Defer, Join],
        ] {
            assert_eq!(run(false, &[program, &drain].concat()), incomplete);
        }

        // Without a store during the next product, that product replaces the only pending offset.
        assert_eq!(run(false, &[&[BeginProgram, Multiply, Wait, Join, Defer][..], &drain].concat()), incomplete);

        // The store of a program must precede the point where the program defers its own result.
        assert_eq!(
            run(false, &[&[BeginProgram, Join, Multiply, Wait, Join, Defer, Load][..], &drain].concat()),
            barrier("stores a deferred result from the wrong tensor memory half"),
        );

        // The allocation holds the last result until the second warpgroup has read it.
        for drain in
            [&[BeginDrain, Join, Release][..], &[BeginDrain, Load, Release], &[BeginDrain, Join, Release, Load]]
        {
            assert_eq!(run(false, &[&program[..], drain].concat()), released);
        }

        // In a pair, the next product also writes to the peer, which may still be reading.
        let paired = [BeginProgram, Join, JoinPair, Load, Multiply, Wait, Join, Defer];
        let paired_drain = [BeginDrain, Load, Join, JoinPair, Release];
        assert_eq!(run(true, &[&paired[..], &paired_drain].concat()), Ok(()));
        assert_eq!(run(true, &[&program[..], &paired_drain].concat()), overwritten);
        assert_eq!(run(true, &[&paired[..], &drain].concat()), released);

        assert_eq!(run(false, &program), barrier("requires one recorded program and a final drain"));
    }

    #[test]
    fn test_store_synchronization_simulate_updates() {
        let run = |updates: &[StoreAction]| {
            let mut store = StoreSynchronization::new(instruction(1), false);
            let program = [BeginProgram, Join, Load, Multiply, Wait, Join, Defer, BeginUpdates];
            for &action in program.iter().chain(updates).chain(&[EndUpdates, BeginDrain, Load, Join, Release]) {
                store.record(action);
            }
            store.simulate()
        };

        // The first update stores the full result. The others find nothing pending and reuse the same half.
        assert_eq!(run(&[Join, Load, Multiply, Wait, Join]), Ok(()));

        // A later store of the full result would undo the update, and an update cannot defer its own rows.
        let pending = Err(SynchronizationError::Barrier {
            instruction: instruction(1),
            reason: "leaves a deferred result pending after a masked update",
        });
        assert_eq!(run(&[Join, Multiply, Wait, Join]), pending);
        assert_eq!(run(&[Join, Load, Multiply, Wait, Join, Defer]), pending);
    }

    #[test]
    fn test_product_slot_apply() {
        let mut release = ProductSlot::default();
        let id = instruction(1);
        release.apply(id, ProductAction::Accumulate, 0, true, true).unwrap();
        release.apply(id, ProductAction::WaitForReuse, 0, true, true).unwrap();

        // The copy issuer can reuse the input, but the computation warps still need the previous sum.
        assert_eq!(
            release.apply(id, ProductAction::Accumulate, 1, true, false),
            Err(SynchronizationError::Barrier { instruction: id, reason: "reuses an unobserved product generation" }),
        );
        release.apply(id, ProductAction::WaitForPrevious { distance: 1 }, 0, true, true).unwrap();
        release.apply(id, ProductAction::Accumulate, 1, true, false).unwrap();
        release.apply(id, ProductAction::WaitForPrevious { distance: 1 }, 1, true, false).unwrap();
        release.apply(id, ProductAction::Accumulate, 2, true, false).unwrap();

        // The native parity has wrapped, so generation zero would have the same low bit.
        assert_eq!(
            release.apply(id, ProductAction::Drain, 0, true, false),
            Err(SynchronizationError::Barrier {
                instruction: id,
                reason: "wait names a stale or unissued product generation",
            }),
        );
        assert_eq!(release.apply(id, ProductAction::Drain, 2, true, false), Ok(()));
    }

    #[test]
    fn test_product_slot_apply_input_reuse() {
        let mut input = ProductSlot::default();
        let id = instruction(1);
        let copy = ProductAction::Copy { expected: 128, transferred: 128 };
        let padding = ProductAction::Copy { expected: 0, transferred: 0 };
        input.apply(id, copy, 0, true, true).unwrap();
        input.apply(id, ProductAction::WaitForInput, 0, true, true).unwrap();

        // Padding still overwrites the tile while the computation warps may be reading it.
        assert_eq!(
            input.apply(id, padding, 1, true, true),
            Err(SynchronizationError::Barrier { instruction: id, reason: "reuses an unobserved product generation" }),
        );
        input.apply(id, ProductAction::WaitForData, 0, true, true).unwrap();
        input.apply(id, padding, 1, true, true).unwrap();
        input.apply(id, ProductAction::WaitForData, 1, true, true).unwrap();
        input.apply(id, ProductAction::WaitForInput, 1, true, true).unwrap();
        input.apply(id, copy, 2, true, false).unwrap();

        // An explicit product is the only reader of its slot.
        input.apply(id, ProductAction::WaitForInput, 2, true, true).unwrap();
        assert_eq!(input.apply(id, copy, 3, true, false), Ok(()));
    }
}
