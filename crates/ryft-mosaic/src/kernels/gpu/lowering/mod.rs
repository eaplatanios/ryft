//! Plans and emits the device code that runs a verified kernel in CUDA thread blocks.
//!
//! The [compiler](crate::kernels::gpu::Compiler) lowers a kernel in two phases. Planning checks each operation and its
//! access requirements, then decides where every value lives, how each loop is scheduled and which native matrix
//! transfers it needs. Planning creates no MLIR, so [admission](ryft_kernels::KernelCompiler::admit) and
//! [reports](ryft_kernels::KernelCompiler::report) end there. Emission uses the plan to assign each kernel parameter a
//! [native buffer slot](crate::kernels::gpu::CompiledKernel::parameter_slots) and to build the kernel body. It tracks
//! asynchronous copies and their completion tokens, packs matrix inputs for native instructions and records every
//! communication between threads. Before serialization, the compiler simulates that communication within a
//! [block](CtaSynchronization::simulate) or [cluster](CtaSynchronization::simulate_cluster). Use
//! [`Compiler::module`](crate::kernels::gpu::Compiler::module) to inspect the MLIR, including the host entry point that
//! loads the input and output buffer pointers.
//!
//! ```text
//!     verified kernel, `Target`, `Options`, `KernelSchedule`
//!          │
//!          ▼
//! ┌─ planning ───────────────────────────────────────────────────────────────────────────┐
//! │  admit each instruction             `validation`, with checks from other modules     │
//! │  choose a schedule for each loop    `pipeline`, `products`, `dual`                   │
//! │  size explicit tensor memory        `allocations`                                    │
//! │  place and read matrix products     `placement`, `tiles`                             │
//! │  store results without a copy       `stores`                                         │
//! │  give each value its storage        `validation`                                     │
//! └──────────────────────────────────────────────────────────────────────────────────────┘
//!          │ plan ┄┄┄┄▶ admission and the compiler report stop here
//!          ▼
//! ┌─ emission ───────────────────────────────────────────────────────────────────────────┐
//! │  host entry point and launch        `module`                                         │
//! │  grid, regions, reference access    this module                                      │
//! │  array and dimension operations     `arrays`, `dimensions`                           │
//! │  copies and bulk stores             `memory`                                         │
//! │  matrix products                    `mma`, `nvfp4`, `tmem`, `packing`                │
//! │  block quantization                 `quantization`                                   │
//! │  scheduled loops                    `products`, `rows`, `epilogue`, `scaled`, `dual` │
//! │  overlapping programs               `stores`, `streams`                              │
//! └──────────────────────────────────────────────────────────────────────────────────────┘
//!          │ MLIR module and the recorded communication of each block
//!          ▼
//! ┌─ checking ───────────────────────────────────────────────────────────────────────────┐
//! │  simulate the block or cluster      `synchronization`                                │
//! │  lower NVGPU operations, serialize  `module`                                         │
//! └──────────────────────────────────────────────────────────────────────────────────────┘
//!          │
//!          ▼
//!     Mosaic GPU bytecode
//! ```
//!
//! The plan is immutable and the emission state is mutable. In the source, the function that starts each phase
//! documents the order of its steps. The sections below introduce the ideas that every submodule relies on.
//!
//! # Programs, Blocks and Threads
//!
//! Each logical program is one point of the parallel grid axes. It decodes those axes from the launch index and loops
//! over the sequential axes. At each grid point, the block mappings select a window of each parameter before the body
//! runs. A program runs in one block, or in a pair of blocks that replicate the local arrays, stay in step through
//! barriers and leave ordinary global writes to the first block. A cluster can contain up to four such pairs. Each
//! pair synchronizes independently during the program.
//!
//! All threads of a block run the same code. The elements of an output are independent, so the computing threads divide
//! them in rounds. In each round, a thread gets neighboring elements that fill eight bytes, so that the device compiler
//! can combine their accesses. With `T` computing threads and `F32` elements, thread `t` computes the flat elements
//! `2t` and `2t + 1`, then `2T + 2t` and `2T + 2t + 1`, and so on.
//!
//! ```text
//!   Round      0                                 1
//!   Element    0    1    2    3   ...   2T-1     2T   2T+1  2T+2  2T+3  ...   4T-1
//!   Thread     0    0    1    1   ...   T-1      0    0     1     1     ...   T-1
//! ```
//!
//! One iteration of the loop of a thread covers up to 16 elements from consecutive rounds. It loads the inputs of all
//! of them before it stores the first result, so that these loads are in flight together. If the elements do not divide
//! evenly, the groups are smaller. Other loops, such as those of atomic updates, masked stores and stores by selected
//! warps, handle a single element per iteration. Thread `t` then handles the elements `t`, `t + T`, `t + 2T` and so on.
//!
//! Work that only some threads perform sits in a branch on the thread index, and the barriers stay outside such
//! branches. A thread that owns no elements therefore still participates in the barriers that publish outputs to its
//! peers.
//!
//! A warp is 32 threads. In a block of 128 threads, thread zero issues the tensor memory products. A block of 192
//! threads assigns separate warps to matrix instructions and copies.
//!
//!   | Threads per Block | Threads 0 to 127  | Threads 128 to 159 | Threads 160 to 191 |
//!   | ----------------- | ----------------- | ------------------ | ------------------ |
//!   | 128               | Computation warps |                    |                    |
//!   | 192               | Computation warps | Matrix warp        | Copy warp          |
//!
//! Thread 128, the first of the matrix warp, issues the tensor memory products. The copy warp issues the `cp.async`
//! copies, and one elected thread of it issues the bulk copies of a pipeline. In a product ring, each of the two warps
//! elects its issuing thread. In a pair, the thread that issues tensor memory products belongs to the first block.
//! With 256 threads, the first 128 run the product ring and the other 128 store the preceding tile. With 192 threads
//! per block, one block or a pair can run a separate copy of the program for each of the three roles, as `streams`
//! describes. The split-product schedule of `dual` defaults to 448 threads per block. A verified
//! [warp layout](WarpLayout) locates the pointwise work, reduction and issuing warps. Contiguous
//! groups of warps with equal register limits can execute their roles on separate control paths.
//!
//! # Where Values Live
//!
//!   | Space         | Scope                 | Contents                                                            |
//!   | ------------- | --------------------- | ------------------------------------------------------------------- |
//!   | Global memory | Launch                | Kernel parameters, i.e., the input and output buffers               |
//!   | Shared memory | Block                 | Materialized arrays, copy slots, packed matrix inputs and barriers  |
//!   | Registers     | Thread                | Dimensions, uniform scalars, deferred expressions and product rows  |
//!   | Tensor memory | Block, Blackwell only | Product accumulators, packed left-hand side inputs and block scales |
//!
//! Planning gives each materialized array one owner and one shared buffer. Buffers with disjoint lifetimes can occupy
//! the same bytes. A value needs no buffer when every thread already holds it, as for a uniform scalar, or when a
//! consumer can evaluate it at the element it needs, as for a deferred expression. A reference is a view into global or
//! shared memory with an offset, strides and the valid extent of each axis. [Reference Access](#reference-access)
//! describes how reads and writes use that validity.
//!
//! Tensor memory holds 128 rows per block and the compiler places at most 512 columns of 32 bits. The computation warps
//! usually load and store it one row per thread. A matrix product therefore moves data through all four spaces.
//!
//! ```text
//!                   copy                  product                  load
//!   global memory ────────▶ shared memory ─────────▶ tensor memory ──────▶ registers
//!         ▲                       ▲                                            │
//!         │                       │        pack, quantize or store             │
//!         └───────────────────────┴────────────────────────────────────────────┘
//! ```
//!
//! # Asynchronous Work and Barriers
//!
//! Copies and matrix products run asynchronously. The thread that issues one commits it to a completion signal and
//! later waits on that signal. A wait makes the result visible to the waiting thread. A following block barrier
//! publishes it to the rest of the block.
//!
//!   | Operation                           | Module     | Completion Signal                    |
//!   | ----------------------------------- | ---------- | ------------------------------------ |
//!   | `cp.async` copy                     | [`memory`] | Copy group of the issuing thread     |
//!   | TMA or bulk copy into shared memory | [`memory`] | Transaction barrier in shared memory |
//!   | WGMMA product                       | [`mma`]    | Commit group of the warpgroup        |
//!   | Tensor memory product or scale copy | [`tmem`]   | Completion barrier in shared memory  |
//!
//! Three different objects are called barriers. A block barrier synchronizes all threads of a block and makes their
//! shared memory writes visible to each other. A cluster barrier joins the blocks of a pair. A transaction barrier
//! or completion barrier is a native object in shared memory that an asynchronous operation signals when it finishes.
//!
//! The two blocks of a pair have to meet before one of them relies on what the other one has done. Meeting is cheap.
//! Waiting until earlier stores to global memory have completed is not, so the barriers of a kernel only do so if its
//! programs can exchange data through it. [`ClusterOrder`] names the choice.
//!
//!   | Function                | Joins                      | Orders                       | Used                    |
//!   | ----------------------- | -------------------------- | ---------------------------- | ----------------------- |
//!   | `block_barrier`         | Threads of each block      | Shared memory of the block   | Within each block       |
//!   | `barrier`               | Also both blocks of a pair | What the kernel needs        | Before the peer goes on |
//!   | `global_barrier`        | Also both blocks of a pair | All shared and global memory | After accesses to peers |
//!   | `rendezvous`            | Also both blocks of a pair | Nothing                      | Before an allocation    |
//!   | `whole_cluster_barrier` | All blocks and idle pairs  | What the caller selects      | Launch, claims and end  |
//!
//! Emission records each of these events for the thread that performs it. The
//! [simulation](crate::kernels::gpu::synchronization) replays the events of every thread. It rejects a protocol that
//! can deadlock, and one in which a thread accesses storage that pending asynchronous work still reserves or that
//! another thread accessed without a block barrier in between.
//!
//! # Loop Schedules
//!
//! Planning selects one schedule for each loop. The copy pipeline and the product pipeline run in a single block, and
//! dual products need a cluster. The last two also require [`Mma::Tmem`](crate::kernels::gpu::Mma::Tmem). The register
//! pipeline is the counterpart of the product pipeline for [`Mma::Wgmma`](crate::kernels::gpu::Mma::Wgmma). A product
//! ring runs in one block or in a cluster of two. A product stream extends the product rings of a whole kernel.
//!
//!   | Schedule          | Selected When                                                 | Module      |
//!   | ----------------- | ------------------------------------------------------------- | ----------- |
//!   | Ordinary          | No other schedule applies                                     | This one    |
//!   | Copy Pipeline     | Two or more pipeline stages and tile loads that can run ahead | `pipeline`  |
//!   | Product Ring      | Two or more pipeline stages and one explicit product of tiles | `products`  |
//!   | Product Pipeline  | 192 or 320 threads and projections that feed an update        | `products`  |
//!   | Register Pipeline | One loop with a WGMMA projection, a WGMMA update or both      | `registers` |
//!   | Fragment Pipeline | One loop of `mma.sync` products and a target of 12.0 or 12.1  | `fragments` |
//!   | Product Stream    | 192 threads per block and explicit products in product rings  | `streams`   |
//!   | Dual Products     | 128 or 448 threads, two projections, two sums and a reduction | `dual`      |
//!
//! An ordinary loop runs its body as written and omits the predicate when planning proves the counter range. A copy
//! pipeline keeps one shared slot per stage for each tile and issues the copy for a later iteration while the current
//! one computes. A product ring also issues the products of later iterations without waiting for earlier ones. A
//! product pipeline overlaps three kinds of work. The copy warp stages tiles, the matrix warp issues the products in
//! tensor memory and each computation thread turns its row of one product into its row of the next. A product stream
//! also overlaps the products and copies of one program with the stores of the preceding one. Dual products split that
//! work across the two blocks of a cluster.
//!
//! When a kernel does not meet the requirements of a schedule, planning keeps the ordinary lowering. A loop that sets
//! its own stage count instead receives an error at the load that cannot run ahead. The compiler report lists the copy
//! mechanism of each load and the resources of each loop, and it marks the product pipeline when planning selects it.
//! For each loop that accumulates explicit products, it also gives the stages of the ring or the reason against one.
//!
//! # Module Map
//!
//! Most modules hold both halves of one feature, i.e., the type that planning builds and the functions that emit it.
//!
//!   | Module            | Role                                                                                 |
//!   | ----------------- | ------------------------------------------------------------------------------------ |
//!   | [`validation`]    | Builds the plan, admits each instruction and lays out storage and shared memory      |
//!   | [`mod@module`]    | Builds the host entry point and the launch, initializes TMA descriptors, serializes  |
//!   | [`arrays`]        | Lowers portable array operations to scalar code on flat buffers                      |
//!   | [`dimensions`]    | Lowers dimension arithmetic, checked scalar conversions and block mappings           |
//!   | [`memory`]        | Plans and emits asynchronous copies and bulk stores between global and shared memory |
//!   | `pipeline`        | Proves which tile loads of a loop can run ahead and describes their slots            |
//!   | [`mma`]           | Emits warp and WGMMA products and the shared layout and descriptors of their inputs  |
//!   | [`nvfp4`]         | Emits native `NVFP4` products in one Blackwell warp                                  |
//!   | [`tmem`]          | Emits tensor memory allocation, products, loads, stores and scale copies             |
//!   | `allocations`     | Plans explicit tensor memory allocations and checks the operations that access them  |
//!   | `placement`       | Assigns tensor memory columns to the products that the compiler manages              |
//!   | `tiles`           | Finds shared tiles that tensor cores can read without packing them again             |
//!   | `products`        | Plans and emits the product pipeline and product rings                               |
//!   | `registers`       | Plans and emits the pipeline whose sums stay in the registers of WGMMA products      |
//!   | `stores`          | Plans the stores of results and overlaps a stored tile with the next product         |
//!   | `streams`         | Plans and emits the overlap of explicit products with the stores of earlier ones     |
//!   | `rows`            | Plans and emits the arithmetic of each computation thread on its own row             |
//!   | `epilogue`        | Supplies the initial values of a product loop and the stores after it                |
//!   | `scaled`          | Describes the block-scaled inputs of a product pipeline                              |
//!   | `packing`         | Packs elements and scales for block-scaled matrix instructions                       |
//!   | [`quantization`]  | Encodes and reconstructs block-quantized tiles                                       |
//!   | `report`          | Reports the loop schedules that planning resolved                                    |
//!   | `dual`            | Plans and emits dual products, with one schedule per submodule                       |
//!
//! # Reference Access
//!
//! A reference view tracks the valid extent of each axis. Indexing removes an axis but preserves a predicate for the
//! selected coordinate. A [window mask](ryft_kernels::WindowMaskOperation) exposes this validity for each element
//! without reading the underlying storage.
//!
//! Reads, writes, swaps and add updates access only valid elements. [Masked loads](ryft_kernels::MaskedLoadOperation),
//! [stores](ryft_kernels::MaskedStoreOperation) and [swaps](ryft_kernels::MaskedSwapOperation) also check their
//! explicit mask. A masked load or swap takes the corresponding element of its `other` input for every excluded
//! element. An ordinary read uses zero. A swap snapshots a live result before writing. If verification shows that
//! the previous value is unused, the compiler issues only the store.
//!
//! A global parameter receiving atomic updates admits only atomic accesses with the same combiner. For a whole `F32`
//! scalar, thread zero or the first thread of the assigned warp role issues the addition. For `F32` or `U32` tile
//! additions and [elementwise updates](AtomicOperation), the participating threads divide the elements among
//! themselves. Each block updates its own initialized scratch. Outside a role, a single full `U32` tile update per
//! parallel program can use a TMA reduction from aligned shared memory. Only the first block of a pair updates global
//! memory. All threads participate in the barrier before the update's shared storage can be reused.
//!
//! [Tile loads](ryft_kernels::TileLoadOperation) use explicit padding. [Tile stores](ryft_kernels::TileStoreOperation)
//! clip each write to the valid part of the destination. Admission checks that tile limits fit the canonical dimension
//! width and that in-bounds windows fit their views. Checked scalar conversions retain their own traps.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::replace;
use std::num::NonZeroU32;
use std::ops::Range;
use std::rc::Rc;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, Atom, AtomId, ConstantOperation, DataType, EffectClass,
    Instruction, InstructionId, Operation as CoreOperation, ReferenceAccessMode, ReferenceAccessOperation,
    ReferenceTransform, RegionId, RegionRef, Typed, ValueId, ZeroOperation, validated_reference_access_descriptors,
};
use ryft_kernels::{
    GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, KernelSchedule, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf};
use ryft_mlir::{
    Attribute, Block, Context, DetachedBlock, DetachedOp, Module, Operation, OperationRef, Type, TypeRef,
    UnknownLocationRef, Value, ValueRef,
};

use crate::kernels::gpu::lowering::allocations::tmem_operation;
use crate::kernels::gpu::lowering::claims::{InputClaim, Progress};
use crate::kernels::gpu::lowering::dual::DualProducts;
use crate::kernels::gpu::lowering::fragments::FragmentPipeline;
use crate::kernels::gpu::lowering::memory::{BulkStore, CopyRole, CopyToken, TmaCopyPlan};
use crate::kernels::gpu::lowering::module::{TmaWindow, build, element_type, register_limit};
use crate::kernels::gpu::lowering::packed_store::PackedStore;
use crate::kernels::gpu::lowering::pipeline::{MatrixCopy, Pipeline, PipelineLoad};
use crate::kernels::gpu::lowering::placement::{Placement, ProductOutput, Products};
use crate::kernels::gpu::lowering::products::{ProductPipeline, ProductRing};
use crate::kernels::gpu::lowering::registers::RegisterPipeline;
use crate::kernels::gpu::lowering::streams::{ProductStream, Stream};
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::tmem::{Accumulate, ProductInput, RowOperation, Tmem, TmemToken, Transport};
use crate::kernels::gpu::lowering::transfers::Transfers;
use crate::kernels::gpu::operations::{AtomicOperation, GpuExtension, GpuOperation};
use crate::kernels::gpu::scheduling::explicit::{OrdinaryChoices, RowRole, ordered};
use crate::kernels::gpu::scheduling::{WarpLayout, WarpRole};
use crate::kernels::gpu::synchronization::{
    ClusterOrder, CtaSynchronization, GlobalAccesses, StoreAction, StoreSynchronization, SynchronizationEvent,
};
use crate::kernels::gpu::tmem::{Accumulation, TmemOperation};
use crate::kernels::gpu::{Error, Exponential, Launch, Options, RowReduction, Target, WGMMA_MAXIMUM_STAGES};

#[cfg(feature = "xla")]
use crate::kernels::gpu::lowering::peers::PeerSteps;

pub mod arrays;
pub mod dimensions;
pub mod memory;
pub mod mma;
pub mod module;
pub mod nvfp4;
pub mod quantization;
pub mod tmem;
pub mod validation;

pub(crate) mod report;

#[cfg(feature = "xla")]
pub(crate) mod peers;

mod allocations;
mod claims;
mod dual;
mod epilogue;
mod fragments;
mod packed_store;
mod packing;
mod paired_ring;
mod pairs;
mod pipeline;
mod placement;
mod products;
mod registers;
mod rows;
mod scaled;
mod stores;
mod streams;
mod tiles;
mod transfers;

pub(super) use module::serialize;

/// A value whose owning MLIR context outlives every region built by this lowering.
type KernelValue<'c, 't> = ValueRef<'c, 'c, 't>;

/// Every storage and scheduling decision for one kernel, made before any MLIR exists.
///
/// [`Plan::new`] builds the plan. Admission and the compiler report stop there, while [`module()`] goes on to emit
/// code from it. The plan names values by [`ValueId`] and instructions by [`InstructionId`], so it holds no MLIR.
///
/// A value without an entry in [`Self::storage`] has no shared allocation of its own. A single-use expression can be
/// evaluated by its consumer (refer to [`ScalarView`]) and the update of an exclusively owned accumulator can overwrite
/// the array it adds to. Both avoid allocating a second copy of the same elements.
///
/// [`Self::entry`] selects exactly one implementation. A specialized schedule replaces the storage and copy pipelines
/// planned for the ordinary walk with its own.
pub(super) struct Plan {
    /// Physical dimensions chosen for this kernel, shared by admission, reporting and code generation.
    launch: Launch,

    /// Physical roles accepted by the selected implementation after checking all its participants.
    warp_layout: Option<WarpLayout>,

    /// Owner and type of every value with its own shared buffer, sorted by [`ValueId`] (i.e., by region and then by
    /// atom).
    ///
    /// The entries cover materialized arrays, scratch allocations, the copy rings of [`Self::pipelines`], the
    /// transaction barriers of TMA copies, and the address slots and completion barriers of tensor memory operations.
    /// `Plan::plan_body` collects them. A product pipeline or dual products keep only what their setup instructions
    /// need and add their own slots. These buffers come first in [`Self::shared_memory`], in the same order, which
    /// [`module()`] uses to fill [`Lowering::storage`].
    storage: Vec<(ValueId, ArrayType)>,

    /// Loops that lower to a counted `scf.for`, with the position of the induction variable in the loop inputs and the
    /// range of its values before applying a runtime start or limit.
    ///
    /// `Plan::plan_body` fills this from the verified loop bounds and [`Lowering::while_loop`] reads it. Every other
    /// loop keeps its predicate.
    counted_loops: HashMap<InstructionId, (usize, Range<usize>)>,

    /// Position of the invariant runtime limit in the loop inputs for each counted loop without a copy pipeline, keyed
    /// by the loop body. Each such body has a single caller, and every thread holds the invariant scalars of the loop
    /// in registers.
    loop_limits: HashMap<RegionId, usize>,

    /// Scalar reads and single-element tile loads from read-only parameters that every thread can keep in a
    /// register. These results need neither shared memory nor a barrier.
    scalar_loads: HashSet<ValueId>,

    /// Image reads and indexed row transfers that use a native tensor map.
    transfers: Transfers,

    /// Global half-precision updates whose mapped rows start and end on complete, aligned pairs.
    paired_atomics: HashSet<InstructionId>,

    /// Copy pipelines keyed by the loop body that consumes their tiles. Each such body has a single caller.
    ///
    /// `Plan::plan_body` fills this. [`Lowering::while_loop`] issues and waits for the copies and [`Lowering::region`]
    /// binds the invariant scalars of the body. The map is empty for a product pipeline and for dual products, which
    /// own their copies.
    pipelines: HashMap<RegionId, Pipeline>,

    /// Decision for each loop that accumulates explicit tensor memory products and requests more than one stage. The
    /// loop either overlaps its copies and products in a [`ProductRing`] or keeps its other schedule for the given
    /// reason, which the compiler report quotes. Loops without such a product or request have no entry.
    ///
    /// `Plan::plan_body` fills this and [`Lowering::while_loop`] emits the rings.
    product_rings: BTreeMap<InstructionId, Result<ProductRing, &'static str>>,

    /// Number of issues in two adjacent independent WGMMA products that share a final wait. The key is the first
    /// product. The pair packs common inputs once and keeps separate accumulators and outputs.
    wgmma_pairs: BTreeMap<InstructionId, usize>,

    /// How to execute the entry region. Dual products determine which product checks apply before planning the body. A
    /// single-block product pipeline can replace the ordinary walk after the copy and placement checks.
    entry: EntrySchedule,

    /// Validated choices of an explicit ordinary schedule. Every other request leaves them at their defaults.
    ///
    /// The commit orders exclude each one that repeats the default groups of its pipeline.
    choices: OrdinaryChoices,

    /// Global tiles that one thread prefetches into L2 before entering the kernel body.
    l2_prefetches: Vec<L2Prefetch>,

    /// Shared buffer for the response and completion barrier of a dynamic grid.
    grid_claim: Option<usize>,

    /// Shared storage for row exchanges and, in clusters with multiple pairs, the pair barriers and their counter.
    pair_barriers: Option<usize>,

    /// Decision to run separate programs for the copies, the products and the stores of a block or cluster, or [`None`]
    /// if all threads run the same program.
    stream: Option<ProductStream>,

    /// Shared buffer for the responses and barriers of [`Self::stream`].
    stream_storage: Option<usize>,

    /// Instruction that prevented a product schedule and the first unmet scheduling constraint.
    ///
    /// [`Plan::plan_product_pipeline`] fills this when it declines. The compiler report and the error for a product
    /// without an ordinary lowering quote the reason.
    product_fallback: Option<(InstructionId, &'static str)>,

    /// Reasons the compiler skipped higher-ranked implementations. Excluded from the tuning key.
    rejected_schedule: Option<String>,

    /// Whether every region with products stores all of its arrays except literal masks and fills. The plan only uses
    /// this for WGMMA products that do not fit in shared memory with deferred arrays.
    stores_arrays: bool,

    /// Index in [`Self::shared_memory`] of the buffer that holds the transaction barriers of bulk copies.
    ///
    /// For an ordinary walk the buffer holds one 8-byte barrier per ring slot, and `None` means that the copy pipelines
    /// use copy groups. A product pipeline and dual products always have this buffer and also keep their copy ring in
    /// it, ahead of the barriers. Emission reads it through [`Lowering::pipeline_barriers`].
    pipeline_barriers: Option<usize>,

    /// Decision for each tile load in a loop that requests lookahead (i.e., more than one stage), including loads in
    /// its predicate and nested branches. Loads in other loops have no entry.
    ///
    /// The compiler report reads every decision. Emission only checks for [`LoopLoad::Prefetched`].
    pipeline_loads: HashMap<InstructionId, LoopLoad>,

    /// Number of stages for loops without their own stage count, including such loops nested in a loop that has one.
    /// Without a kernel hint, product schedules try two stages and ordinary lowering starts with one.
    default_stages: usize,

    /// Sums that overwrite the loop input they add to. Each entry maps the sum to the atom of that input in the same
    /// loop body.
    ///
    /// `Plan::plan_body` fills this when the addition is the only use of the input and the sum returns to the same
    /// position. [`Lowering::instruction`] then uses the buffer of the input as the output.
    accumulators: HashMap<ValueId, AtomId>,

    /// Input buffer types followed by output buffer types, including both entries for each read-write parameter.
    buffer_types: Vec<ArrayType>,

    /// Index into [`Self::buffer_types`] for each kernel parameter. A parameter with an output uses its output buffer.
    /// The indices do not account for the assertion token that XLA inserts between the inputs and the outputs, which
    /// [`module()`] adds.
    buffer_indices: Vec<usize>,

    /// Placement of every shared buffer of a block. The buffers appear in the order [`Self::storage`],
    /// [`Self::instruction_scratch`], [`Self::pipeline_barriers`], where each part can be empty.
    shared_memory: SharedMemory,

    /// Static extents of the logical grid axes in source order, including sequential axes.
    grid_extents: Vec<usize>,

    /// Number of programs in the flattened launch. This is the product of the parallel grid extents multiplied by the
    /// number of [`Self::channel_groups`].
    parallel_count: usize,

    /// Number of channel groups per logical program and the output columns in each group, or `None` if one block (or
    /// cluster) computes every output column.
    ///
    /// Planning splits a program this way when its full sum does not fit. Each group runs in its own block or cluster,
    /// repeats the read-only work and computes an independent interval of the output columns. [`module()`] decodes the
    /// group into [`Lowering::first_channel`].
    channel_groups: Option<(usize, usize)>,

    /// Body of the final loop when channel groups split both its sum and its reduction stores.
    /// Its temporaries can reuse the storage of earlier sums after their last use.
    partitioned_update: Option<RegionId>,

    /// Explicit copies that use TMA, in canonical instruction order. Each one owns a descriptor and a transaction
    /// barrier. The list is empty unless the options select TMA.
    tma_copies: Vec<TmaCopyPlan>,

    /// First of two independent pointwise stores that can share one loop over the output window.
    pointwise_stores: Option<InstructionId>,

    /// Final store whose two blocks can each compute and write half the window from their own copies.
    partitioned_store: Option<InstructionId>,

    /// Every ordinary copy and every deferred expression has the same row partition as the final store.
    partitioned_copies: bool,

    /// Stores without a join of their own, because the next instruction is an independent store that ends with one.
    unjoined_stores: HashSet<InstructionId>,

    /// In an ordinary warp program with private, immutable tiles, lists the array writes that a later
    /// instruction publishes. A condition can also publish all its result copies with one barrier.
    unjoined_arrays: Option<HashSet<InstructionId>>,

    /// Stores of complete global windows that can transfer directly from shared memory instead of writing one element
    /// at a time. [`Lowering::region`] can pair adjacent stores. Each source needs a shared allocation.
    bulk_stores: HashMap<InstructionId, BulkStore>,

    /// A streamed load whose output a second warpgroup can store during the next program's product ring.
    deferred_store: Option<InstructionId>,

    /// Shared buffers that hold the packed inputs of each native matrix instruction or scale transfer, aligned to 256
    /// bytes, or to [`MATRIX_ALIGNMENT`](pipeline::MATRIX_ALIGNMENT) if TMA writes them. A WGMMA product with such
    /// transfers also lists its transaction barrier. A WGMMA pair lists common inputs and the barrier only on its first
    /// product. An instruction with a native transfer in [`Self::transfers`] lists only the transaction barrier. Tensor
    /// memory instructions that borrow all the buffers of another instruction appear in [`MatrixPlan::transports`]
    /// instead.
    ///
    /// `Plan::plan_body` fills this. Emission reads it through [`Lowering::instruction_scratch`].
    instruction_scratch: Vec<(InstructionId, Vec<ArrayType>)>,

    /// Whether the kernel uses tensor memory. If so, the block relinquishes its allocation permit after its last
    /// allocation or its last grid iteration (refer to [`Lowering::tmem_relinquish`]), and a block with 192 threads
    /// specializes its last two warps (refer to [`Plan::specialized`]).
    uses_tmem: bool,

    /// Placement of matrix products, their inputs and their scales.
    matrix: MatrixPlan,

    /// Number of trailing threads that copy each prefetched matrix input (refer to [`MatrixPlan::prefetches`]). This is
    /// the whole block unless [`KernelSchedule::producer_warps`] selects one to three warps. A block with specialized
    /// warps ignores it and copies with its last warp.
    producers: u32,
}

impl Plan {
    /// Returns the launch that the compiler validated for this plan.
    pub(super) fn launch(&self) -> Launch {
        self.launch
    }

    /// Returns the number of issues that the product `id` shares with the next WGMMA product, if it starts a pair.
    pub(super) fn wgmma_pair(&self, id: InstructionId) -> Option<usize> {
        self.wgmma_pairs.get(&id).copied()
    }

    /// Returns the owner, buffer index and window of each tensor map initialized on the host. Peer admission checks
    /// this same list because only the device body can redirect a buffer to another rank.
    fn tensor_maps<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> impl Iterator<Item = (ValueId, usize, TmaWindow)> {
        let copies = self
            .tma_copies
            .iter()
            .map(|copy| (copy.token(), self.buffer_indices[copy.source_parameter()], TmaWindow::Whole));

        // The rings of a cluster also copy strided tiles with descriptors. Hash maps do not define an order for them.
        let mut pipelines = self.pipelines.iter().collect::<Vec<_>>();
        pipelines.sort_by_key(|(region, _)| **region);

        // Matrix transfers and streamed stores share a descriptor for each parameter and panel shape.
        let mut descriptors = HashSet::new();
        let matrices = self
            .entry
            .pipeline()
            .into_iter()
            .flat_map(|pipeline| pipeline.matrices().iter().copied())
            .chain(self.registers().into_iter().flat_map(|pipeline| pipeline.matrices().iter().copied()))
            .chain(self.entry.dual().into_iter().flat_map(|products| products.matrices()))
            .chain(self.matrix.transfers.values().flatten().copied())
            .chain(self.matrix.stores.values().copied())
            .chain(match &self.entry {
                EntrySchedule::Packed(packed) => Some(packed.store().matrix()),
                _ => None,
            })
            .chain(self.entry.fragments().into_iter().flat_map(|products| products.matrices()))
            .chain(pipelines.into_iter().flat_map(|(_, pipeline)| pipeline.loads()).filter_map(PipelineLoad::matrix))
            .filter(move |matrix| descriptors.insert((matrix.input(), matrix.window())))
            .map(|matrix| (matrix.input(), self.buffer_indices[matrix.parameter()], matrix.window()));

        let reduction = self
            .bulk_stores
            .values()
            .find_map(|&store| match store {
                BulkStore::Add(reduction) => Some(reduction),
                BulkStore::Copy(_) => None,
            })
            .or_else(|| self.entry.dual().and_then(|products| products.reduction()))
            .map(|reduction| {
                let (index, window) = reduction.descriptor();
                let entry = kernel.definition().body().entry_region_ref();
                (ValueId::new(entry.id(), entry.input_ids()[index]), self.buffer_indices[index], window)
            });

        let loads = self
            .transfers
            .loads()
            .iter()
            .map(|(&owner, transfer)| (owner, self.buffer_indices[transfer.parameter()], transfer.window()));
        copies.chain(matrices).chain(reduction).chain(loads)
    }
}

/// The implementation that owns the entry region, including its setup and final stores.
enum EntrySchedule {
    /// Walk each instruction in program order, optionally pipelining ordinary tile loads.
    Ordinary,

    /// Read a permuted tile, pack it into shared storage and publish the complete output once.
    Packed(Box<PackedStore>),

    /// Keep the sum in tensor memory across one or more loops in a single block.
    Pipeline(Box<ProductPipeline>),

    /// Keep the sum in the registers of WGMMA products and copy the tiles of later iterations in another warp.
    Registers(Box<RegisterPipeline>),

    /// Share the transformed rows of two projections between two blocks.
    Dual(Box<DualProducts>),

    /// Keep the results of `mma.sync` products in registers while a copy warp loads the next tiles.
    Fragments(Box<FragmentPipeline>),
}

impl EntrySchedule {
    /// Returns the single-block pipeline when it owns the entry region.
    fn pipeline(&self) -> Option<&ProductPipeline> {
        match self {
            Self::Ordinary | Self::Dual(_) | Self::Packed(_) | Self::Registers(_) | Self::Fragments(_) => None,
            Self::Pipeline(products) => Some(products),
        }
    }

    /// Returns the two-block schedule when it owns the entry region.
    fn dual(&self) -> Option<&DualProducts> {
        match self {
            Self::Ordinary | Self::Pipeline(_) | Self::Packed(_) | Self::Registers(_) | Self::Fragments(_) => None,
            Self::Dual(products) => Some(products),
        }
    }

    /// Returns the pipeline of `mma.sync` products when it owns the entry region.
    fn fragments(&self) -> Option<&FragmentPipeline> {
        match self {
            Self::Ordinary | Self::Pipeline(_) | Self::Registers(_) | Self::Dual(_) | Self::Packed(_) => None,
            Self::Fragments(products) => Some(products),
        }
    }
}

/// How a tile load participates in loop lookahead.
///
/// Planning starts from [`Self::Ordinary`], [`Self::Fallback`] or [`Self::Required`] and replaces the decision once a
/// copy pipeline, a product pipeline or dual products accept the load.
#[derive(Copy, Clone, PartialEq, Eq)]
enum LoopLoad {
    /// The load runs in its own iteration. Only the kernel default requested lookahead, so this is an error only if the
    /// blocks of a cluster run separate programs.
    Ordinary,

    /// The load runs in its own iteration for the given reason, which the compiler report quotes.
    Fallback(&'static str),

    /// The loop itself requests lookahead but no schedule has accepted this load yet. The reason is present if the copy
    /// planner recorded one. [`Plan::new`] fails if any load is still in this state after it tries every schedule.
    Required(Option<&'static str>),

    /// The load reads a table entry that selects the tiles of the same iteration. Issuing a copy for a future iteration
    /// reads the entry of that iteration.
    Index,

    /// The tile is already in its ring slot when the iteration starts, so the load emits nothing.
    Prefetched,

    /// The copy transfers a matrix directly into a swizzled slot for the tensor cores. Product pipelines, dual products
    /// and product rings use this layout.
    Matrix,
}

/// One contiguous range of a read-only parameter window to prefetch into L2 at each grid point.
struct L2Prefetch {
    /// Original tile load, used to identify the request in the compiler report.
    instruction: InstructionId,

    /// Position of the source parameter in the kernel call.
    parameter: usize,

    /// Byte offset relative to the start of this grid point's mapped window.
    offset: usize,

    /// Number of bytes to prefetch. Both the size and the offset are multiples of 16.
    bytes: u32,
}

/// The shared memory layout admitted for a launch.
///
/// A block has a single dynamic shared allocation. [`module::build`] creates one typed view per buffer at its offset.
/// Buffers of sibling loops can overlap because each loop finishes with its storage before the next one starts.
///
/// ```text
/// offsets[1] = 0     offsets[0]     offsets[2]
/// ▼                  ▼              ▼
/// ┌──────────────────┬──────────┬┄┄┄┬──────────┐
/// │ buffer 1         │ buffer 0 ┆gap┆ buffer 2 │
/// └──────────────────┴──────────┴┄┄┄┴──────────┘
/// ◀────────────────── bytes ───────────────────▶
/// ```
#[derive(Default)]
struct SharedMemory {
    /// Type and byte alignment of each buffer in declaration order.
    buffers: Vec<(ArrayType, usize)>,

    /// Byte offset of each buffer relative to the aligned base of the allocation. The offsets follow the order of
    /// [`Self::buffers`], although stricter alignments are usually placed first.
    offsets: Vec<usize>,

    /// Region whose drain releases each buffer, or `None` for storage reserved across regions.
    regions: Vec<Option<usize>>,

    /// Index of the buffer whose bytes this view reuses. Trailing private buffers have no entries.
    slots: Vec<Option<usize>>,

    /// Byte alignment of the base, which is the strictest alignment of any buffer and at least 16.
    alignment: usize,

    /// Total size in bytes, including the gaps between buffers.
    bytes: usize,
}

/// A lowered kernel, which consists of its MLIR module and the facts about its launch that the adapter needs.
pub(super) struct LoweredKernel<'c, 't> {
    /// Module with the host entry point and the launch. It has not been serialized.
    module: Module<'c, 't>,

    /// Type of every native buffer, with the inputs before the outputs and without the assertion token.
    buffer_types: Vec<ArrayType>,

    /// Slot of each kernel parameter in the native buffer list, which does count the assertion token.
    parameter_slots: Vec<usize>,

    /// Shared memory requirement of one block in bytes, including alignment padding.
    shared_memory_bytes: usize,

    /// Launch dimensions used to emit the module.
    launch: Launch,
}

impl<'c, 't> LoweredKernel<'c, 't> {
    /// Returns the module with the host entry point and the launch.
    pub(super) fn module(&self) -> &Module<'c, 't> {
        &self.module
    }

    /// Returns the type of every native buffer, with the inputs before the outputs and without the assertion token.
    pub(super) fn buffer_types(&self) -> &[ArrayType] {
        &self.buffer_types
    }

    /// Returns the slot of each kernel parameter in the native buffer list, which does count the assertion token.
    pub(super) fn parameter_slots(&self) -> &[usize] {
        &self.parameter_slots
    }

    /// Returns the shared memory requirement of one block in bytes, including alignment padding.
    pub(super) fn shared_memory_bytes(&self) -> usize {
        self.shared_memory_bytes
    }

    /// Returns the launch dimensions used to emit the module.
    pub(super) fn launch(&self) -> Launch {
        self.launch
    }

    /// Returns the module and drops the other facts about the launch.
    pub(super) fn into_module(self) -> Module<'c, 't> {
        self.module
    }
}

/// Plans a verified kernel, emits its MLIR module and checks the recorded synchronization.
///
/// # Launch Arguments
///
/// The block and cluster vary along X. A multidimensional grid linearizes block or cluster IDs with X fastest.
///
///   | Argument | Native value   | Use                                                          |
///   | -------- | -------------- | ------------------------------------------------------------ |
///   | 0        | `block_id.x`   | Worker index for a single block or physical block coordinate  |
///   | 3        | `thread_id.x`  | [`Lowering::thread`]                                         |
///   | 9        | `block_dim.x`  | [`Lowering::threads`]                                        |
///   | 12       | `cluster_id.x` | Physical cluster index                                       |
///
/// The body decodes the program index from the fastest varying component to the slowest. Sequential axes do not take
/// part because [`Lowering::grid`] loops over them inside the program.
///
/// ```text
/// pair rank       = block_id.x % 2             only for paired blocks
/// pair index      = (block_id.x % blocks_per_cluster) / 2
/// worker          = linear_cluster * pairs_per_cluster + pair index
///                  or linear_block for a single block
/// remaining       = worker                    plus the iteration offset for persistent workers
///
/// channel group   = remaining % groups         only with `Plan::channel_groups`
/// remaining       = remaining / groups
///
/// coordinate[k]   = remaining % extent[k]      for each parallel axis k, last axis first
/// remaining       = remaining / extent[k]
/// ```
///
/// The first axis varies fastest instead if a [deferred store](Plan::deferred_store) or a
/// [product stream](Plan::stream) writes a grid of product tiles with fewer rows than columns. Traversing the shorter
/// axis first limits the number of distinct inputs in each pass.
///
/// A persistent worker starts at its launch index and advances by the worker count before decoding the next program.
/// An empty parallel grid still produces a valid module. It launches one program with an empty body.
///
/// # Errors
///
/// Returns the error of [`Plan::new`] if the kernel is not admissible and any error from MLIR construction.
/// A synchronization error means that the emitted protocol is unsafe. It carries the provenance of the instruction that
/// emitted the failing event, if there is one.
pub(super) fn module<'c, 't, Extension: GpuExtension>(
    mlir_context: &'c Context<'t>,
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<LoweredKernel<'c, 't>, Error> {
    if let Some(result) =
        ordered(kernel, options, |ordered, options, _| module(mlir_context, ordered, target, options, schedule))
    {
        return result;
    }

    let plan = Plan::new(kernel, target, options, schedule)?;
    let launch = plan.launch();
    let call = kernel.definition().operation();
    let parallel_count = plan.parallel_count();
    let workers = plan.persistent_workers(schedule).map_or(parallel_count, |workers| workers.get());

    // XLA inserts the ordered assertion token between the input and output buffers.
    let has_assertions = kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion);
    let input_count = call.parameter_input_types().count();
    let buffer_layout = plan
        .buffer_types
        .iter()
        .enumerate()
        .map(|(index, r#type)| (index + usize::from(has_assertions && index >= input_count), r#type.clone()))
        .collect::<Vec<_>>();
    let parameter_slots = plan.buffer_indices.iter().map(|&index| buffer_layout[index].0).collect();

    // The adapter inserts its private counter array after the ordinary inputs. Keep the logical parameter slots above
    // independent of the extra native arguments used to address remote buffers.
    #[cfg(feature = "xla")]
    let buffer_layout = match &options.peers {
        Some(peers) => peers.buffer_layout(buffer_layout, input_count),
        None => buffer_layout,
    };

    let blocks = plan.launch_blocks(schedule)?;

    #[cfg(feature = "xla")]
    let blocks = options
        .peers
        .as_ref()
        .and_then(|peers| plan.transfer_blocks(peers, target, schedule))
        .map_or(blocks, |(blocks, _)| blocks);

    let (owners, sources): (Vec<_>, Vec<_>) =
        plan.tensor_maps(kernel).map(|(owner, buffer, window)| ((owner, window), (buffer, window))).unzip();

    let body = |block: &mut DetachedBlock<'c, 't>,
                globals: &[KernelValue<'c, 't>],
                shared: &[KernelValue<'c, 't>],
                descriptors: &[KernelValue<'c, 't>]| {
        if parallel_count == 0 {
            return Ok(());
        }

        let location = mlir_context.unknown_location();
        // `gpu.launch` supplies triples of block IDs, thread IDs, grid sizes and block sizes, followed by cluster IDs
        // when present. Cluster ranks always use the physical X coordinate.
        let thread = block.argument(3)?.as_ref();
        let threads = block.argument(9)?.as_ref();
        let block_id = block.argument(0)?.as_ref();
        let paired = launch.blocks_per_program() == 2;
        let base = if paired { 12 } else { 0 };
        let mut worker = block.argument(base)?.as_ref();
        if let Some([x, y, z]) = options.native_grid()
            && (y > 1 || z > 1)
        {
            let width = if paired { x / launch.blocks_per_cluster() as usize } else { x };
            let constant = |size: usize| {
                arith::constant(mlir_context.integer_attribute(mlir_context.index_type(), size as i64), location)
            };
            let mut row = block.argument(base + 1)?.as_ref();
            if z > 1 {
                let plane = block.argument(base + 2)?.as_ref();
                let height = append(block, constant(y)?)?;
                let offset = append(block, arith::muli(plane, height, location)?)?;
                row = append(block, arith::addi(row, offset, location)?)?;
            }
            let width = append(block, constant(width)?)?;
            let offset = append(block, arith::muli(row, width, location)?)?;
            worker = append(block, arith::addi(worker, offset, location)?)?;
        }
        let emit = |block: &mut DetachedBlock<'c, 't>, path: Option<Range<usize>>| -> Result<(), Error> {
            let mut synchronization_storage = plan.storage.iter().cloned().collect::<HashMap<_, _>>();
            let region = kernel.definition().body().entry_region_ref();

            for (index, parameter) in call.parameters().iter().enumerate() {
                synchronization_storage
                    .insert(ValueId::new(region.id(), region.input_ids()[index]), parameter.r#type().into_owned());
            }

            // The plan sizes a copy ring in bytes, but the simulator needs typed selections. Describe each ring as one
            // array whose leading axis stacks the tiles of all stages, so that the slots are disjoint ranges. The
            // simulator replays one rotation of the ring.
            for pipeline in plan.pipelines.values() {
                for load in pipeline.loads() {
                    let mut dimensions = shape(load.tile())?;
                    dimensions[0] *= pipeline.stages();
                    synchronization_storage
                        .insert(load.output(), ArrayType::new_static(load.tile().data_type(), dimensions));
                }
            }

            // The matrices that TMA writes for a WGMMA product have no buffer of their own, but its events name them.
            synchronization_storage
                .extend(plan.matrix.wgmma_inputs.iter().map(|(&value, r#type)| (value, r#type.clone())));

            // An allocation in tensor memory owns a shared slot that holds only its address. Events name the allocation
            // by the same owner, so replace the type of the slot with the type of the tensor memory it points to. This
            // includes allocations in loop bodies.
            for &owner in plan.matrix.columns.keys() {
                let Some(storage) = synchronization_storage.get_mut(&owner) else { continue };
                let region = kernel.definition().body().region(owner.region())?;
                let r#type = region.atoms()[owner.atom().index()].r#type();
                let ArrayIrType::Reference(reference) = r#type.as_ref() else { unreachable!() };
                *storage = reference.referent().clone();
            }

            if !plan.pairs_products() {
                plan.matrix.placement.describe_storage(&mut synchronization_storage);
            }
            let synchronization =
                CtaSynchronization::new(NonZeroU32::new(launch.threads_per_block()).unwrap(), synchronization_storage)?
                    .with_roles(plan.product_roles())
                    .with_independent_programs(launch.shares_tiles());

            let mut lowering = Lowering {
                mlir_context,
                location,
                thread,
                threads,
                register_path: path.clone(),
                warp_layout: plan.warp_layout.clone(),
                native_grid: options.native_grid(),
                grid_order: options.grid_order().map(<[usize]>::to_vec),
                split_registers: false,
                drain_threads: None,
                native_f32_atomic_add: target.supports_atomic_f32_add(),
                early_tmem_release: target.supports_early_tmem_release(),
                native_tmem_load_reduce: target.supports_tmem_load_reduce(),
                isolated_atomic: call.grid().axes().iter().all(|axis| axis.execution() == GridExecution::Parallel)
                    && memory::sole_atomic(kernel).is_some_and(|id| {
                        id.region() == kernel.definition().body().entry_region_ref().id()
                            && !plan.choices.rows().contains_key(&id)
                    }),
                exponential: options.exponential(),
                fused_log_add: options.fused_log_add() && plan.can_fuse_log_add(),
                row_reduction: match options.row_reduction() {
                    RowReduction::Four if !plan.can_reassociate_rows(RowReduction::Four) => RowReduction::Ordered,
                    order => order,
                },
                precise_reciprocal: options.precise_reciprocal() && plan.has_row_reciprocal(),
                pair_rank: None,
                warp: None,
                active_threads: 0..launch.threads_per_block(),
                cluster_rank: None,
                pair_base: None,
                pair_scratch: None,
                first_channel: None,
                tma_descriptors: owners.iter().cloned().zip(descriptors.iter().copied()).collect(),
                instruction_scratch: {
                    let mut offset = plan.storage.len();
                    plan.instruction_scratch
                        .iter()
                        .map(|(instruction, types)| {
                            let values = shared[offset..offset + types.len()].to_vec();
                            offset += types.len();
                            (*instruction, values)
                        })
                        .collect()
                },
                prefetched_product: None,
                packed_product: None,
                copy_depth: plan.copy_depth(schedule).get(),
                copy_groups: Vec::new(),
                pipeline_barriers: plan.pipeline_barriers.map(|index| shared[index]),
                pipeline_groups: 0,
                copy_destinations: HashSet::new(),
                products: Products::default(),
                launch_tmem: HashMap::new(),
                deferred_store: None,
                mma_stages: schedule.pipeline_stages().map_or(1, |stages| stages.get()),
                synchronization: vec![synchronization; launch.blocks_per_cluster().min(2) as usize],
                current_instruction: None,
                next_barrier: 0,
                // Ordering global memory can cost a microsecond per barrier, so only do it if the programs need it or
                // if the toolchain cannot restrict the fence to shared memory. Dual products always need it, and peers
                // reject clusters.
                cluster_order: if plan.exchanges_global_memory(kernel) || !target.supports_one_sided_fences() {
                    ClusterOrder::Global
                } else {
                    ClusterOrder::Shared
                },
                global_accesses: RefCell::default(),
                unjoined_stores: plan.unjoined_stores.clone(),
                copy_reads: RefCell::default(),
                retire_copy_barriers: launch.blocks_per_cluster() > 1
                    || plan.repeats_programs(schedule)
                    || call.grid().axes().iter().any(|axis| axis.execution() == GridExecution::Sequential),
                completed_copies: Vec::new(),
                local_pipeline: false,
                last_barrier: None,
                last_allocation: None,
                input_claim: None,
                progress: None,
                stream: None,
                #[cfg(feature = "xla")]
                one_sided_fences: target.supports_one_sided_fences(),
                #[cfg(feature = "xla")]
                peers: None,
                storage: plan
                    .storage
                    .iter()
                    .zip(shared)
                    .map(|((id, r#type), &value)| {
                        (*id, Buffer { owner: *id, storage: Storage::Shared(value), r#type: r#type.clone() })
                    })
                    .collect(),
            };

            if let Some(layout) = &plan.warp_layout
                && let Some(limits) = layout.register_limits()
            {
                let threads = if layout.has_per_warp_limits() { 32 } else { 128 };

                // Only a single, unconditional visit can move a request past the setup rendezvous. Keep the entry
                // transfer when a role would have to span two budget paths.
                let aligned = path.is_none()
                    && layout.assignments().all(|(_, warps)| {
                        let range = warps.start * 32 / threads..=(warps.end * 32 - 1) / threads;
                        limits[range].iter().all(|&limit| limit == limits[warps.start * 32 / threads])
                    });
                if aligned
                    && limits.iter().any(|&limit| limit != limits[0])
                    && plan.entry.dual().is_some_and(DualProducts::is_split_products)
                    && launch.blocks_per_cluster() == 2
                    && launch.programs_per_cluster() == 1
                    && plan.grid_claim.is_none()
                    && plan.persistent_workers(schedule).is_none()
                    && call.grid().axes().iter().all(|axis| axis.execution() == GridExecution::Parallel)
                {
                    lowering.split_registers = true;
                } else if path.is_none() {
                    lowering.register_groups(block, 0, limits, layout.initial_registers().unwrap(), threads)?;
                }
            } else if let Some(limits) = plan.choices.register_limits() {
                lowering.redistribute_registers(block, &limits)?;
            }

            // The warp of the elected thread fences each bulk refill together. If two blocks share tiles, all threads
            // have already done so before the blocks meet, and one fixed thread issues the copies. An election also
            // waits for all threads that its mask names, so every warp must be complete.
            let elects = !launch.shares_tiles()
                && launch.threads_per_block().is_multiple_of(32)
                && plan.pipelines.values().any(|pipeline| lowering.bulk_transfer(pipeline).is_some());

            if elects || plan.product_rings.values().any(Result::is_ok) {
                let width = lowering.index(block, 32)?;
                let warp = append(block, arith::divui(lowering.thread, width, location)?)?;
                let word = mlir_context.signless_integer_type(32);
                let warp = append(block, arith::index_cast(warp, word, location)?)?;
                let mask = lowering.integer(block, 32, u32::MAX.into())?;
                let source = lowering.integer(block, 32, 0)?;
                let limit = lowering.integer(block, 32, 31)?;
                let inputs = [mask, warp, source, limit];
                let warp = lowering.integer_intrinsic(block, "llvm.nvvm.shfl.sync.idx.i32", &inputs, 32)?;
                let index = append(block, arith::index_cast(warp, mlir_context.index_type(), location)?)?;
                let elected =
                    elects.then(|| append(block, nvvm::elect_sync(&[mask], &[], &[], true, location)?)).transpose()?;
                lowering.warp = Some(Warp { index, elected });
            }

            // Each thread waits before the first global access. The block barrier keeps even independent parameter
            // reads on the consuming side of the wait.
            if plan.choices.launch_store().is_some() {
                lowering.void_intrinsic(block, "llvm.nvvm.griddepcontrol.wait", &[])?;
                lowering.barrier(block)?;
            }

            if paired {
                let size = lowering.index(block, launch.blocks_per_program() as usize)?;
                let rank = append(block, arith::remui(block_id, size, location)?)?;
                lowering.pair_rank = Some(rank);

                if let Some(slot) = plan.pair_barriers {
                    lowering.pair_scratch = Some(lowering.shared_pointer(block, shared[slot])?);
                }

                // Every block joins the initial rendezvous, even if the last pair has no work. Afterward, ranks 2p and
                // 2p + 1 synchronize only with each other until the next grid claim or final drain. A single pair needs
                // the rendezvous before it allocates tensor memory. A stream has its own and the two blocks of whole
                // products allocate separately.
                if launch.programs_per_cluster() > 1 {
                    let blocks = lowering.index(block, launch.blocks_per_cluster() as usize)?;
                    let physical = append(block, arith::remui(block_id, blocks, location)?)?;
                    lowering.pair_base = Some(append(block, arith::subi(physical, rank, location)?)?);
                    lowering.initialize_pair(block)?;
                    lowering.block_barrier(block)?;
                    lowering.whole_cluster_barrier(block, lowering.cluster_order)?;
                } else if plan.uses_tmem
                    && plan.stream.is_none()
                    && plan.entry.dual().is_none_or(DualProducts::is_split_products)
                {
                    lowering.rendezvous(block)?;
                }
            } else if launch.shares_tiles() {
                let blocks = lowering.index(block, launch.blocks_per_cluster() as usize)?;
                lowering.cluster_rank = Some(append(block, arith::remui(block_id, blocks, location)?)?);
            }
            let remaining = worker;

            let run = |lowering: &mut Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>, first| {
                #[cfg(feature = "xla")]
                if let Some(peers) = &options.peers {
                    let program = |lowering: &mut Lowering<'c, 't>, body: &mut _, globals: &[_], first| {
                        lowering.program(body, kernel, &plan, globals, first)
                    };

                    return peers.emit(lowering, block, &plan, globals, input_count, (first, blocks), program);
                }

                if workers == parallel_count
                    || plan.stream.as_ref().is_some_and(|stream| stream.shared_workers().is_some())
                {
                    return lowering.program(block, kernel, &plan, globals, first);
                }

                // A worker owns all programs with its index modulo the worker count. Both blocks of a pair advance
                // together and finish reading the previous program's storage before reusing it. The signals of a stream
                // protect its storage instead.
                let stride = lowering.index(block, workers)?;
                let run = |lowering: &mut Lowering<'c, 't>, body: &mut DetachedBlock<'c, 't>, program| {
                    lowering.program(body, kernel, &plan, globals, program)?;

                    // A paired program already finishes each grid point with a barrier.
                    if lowering.pair_rank.is_none() && lowering.stream.is_none() {
                        lowering.block_barrier(body)?;
                    }

                    Ok(())
                };
                if lowering.deferred_store.is_some() {
                    lowering.persistent_grid(block, first, parallel_count, stride, run)
                } else {
                    lowering.strided(block, first, parallel_count, stride, run)
                }
            };

            let run = |lowering: &mut Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>, cluster| {
                let Some(base) = lowering.pair_base else { return run(lowering, block, cluster) };
                let programs = launch.programs_per_cluster() as usize;
                let count = lowering.index(block, programs)?;
                let two = lowering.index(block, 2)?;
                let pair = append(block, arith::divui(base, two, location)?)?;
                let first = append(block, arith::muli(cluster, count, location)?)?;
                let worker = append(block, arith::addi(first, pair, location)?)?;
                if workers.is_multiple_of(programs) {
                    return run(lowering, block, worker);
                }

                // Compare with the number of workers. An extra worker in a persistent grid would duplicate
                // the programs that an earlier worker visits on its next stride.
                let limit = lowering.index(block, workers)?;
                let active = arith::cmpi(worker, limit, IntegerComparisonPredicate::UnsignedLessThan, location)?;
                let active = append(block, active)?;
                lowering.when_active(block, active, |lowering, body| run(lowering, body, worker))
            };

            // Programs that share a block also share the columns of its managed products. Allocating the widest one
            // again for the next program would increase the width. Explicit allocations have equal widths, so sharing
            // them only saves the barriers of an allocation and a release for each program. A stream allocates its
            // accumulators itself.
            let shares_products =
                plan.repeats_programs(schedule) && !plan.pairs_products() && plan.stream_storage.is_none();
            if shares_products {
                lowering.allocate_products(block, &plan.matrix.placement)?;
                lowering.allocate_launch_tmem(block, &plan, region)?;
                if let Some(load) = plan.deferred_store {
                    let slab = plan.matrix.stores[&load];
                    let index = slab.parameter();
                    let root = Buffer {
                        owner: slab.input(),
                        storage: Storage::Global(globals[plan.buffer_indices[index]]),
                        r#type: call.parameters()[index].r#type().into_owned(),
                    };
                    let shape = call.parameters()[index].mapping().block_shape();
                    lowering.begin_stores(block, &plan, load, root, shape)?;
                }
            }

            if let Some(slot) = plan.stream_storage {
                lowering.product_stream(block, &plan, region, shared[slot], remaining, run)?;
            } else if let Some(slot) = plan.grid_claim {
                if options.loop_schedule().independent_progress() {
                    let continuous = options.loop_schedule().continuous_inputs();
                    lowering.independent_grid(block, &plan, remaining, shared[slot], continuous, run)?;
                } else {
                    let after_inputs = plan.entry.pipeline().is_some();
                    lowering.dynamic_grid(block, launch, remaining, shared[slot], after_inputs, run)?;
                }
            } else {
                run(&mut lowering, block, remaining)?;
            }

            if lowering.split_registers {
                return Err(Error::Invalid { message: "split role register transfer was never emitted".into() });
            }

            if shares_products {
                if lowering.deferred_store.is_some() {
                    lowering.end_stores(block, &plan)?;
                } else {
                    lowering.release_launch_tmem(block, &plan)?;
                }
                lowering.release_products(block, &plan.matrix.placement)?;
            }

            if plan.uses_tmem {
                lowering.tmem_relinquish(block)?;
            }

            if lowering.pair_base.is_some() {
                lowering.block_barrier(block)?;
                lowering.whole_cluster_barrier(block, lowering.cluster_order)?;
                lowering.release_pair(block)?;
            } else if plan.pipelines.values().any(Pipeline::shares_tiles) {
                // The PTX ISA only requires that the block that receives a copy still exists (section 2.2.2). It leaves
                // open whether the one that issued the copy may already exit, so both blocks meet once more. The blocks
                // of a pair have already met after their last copy.
                lowering.block_barrier(block)?;
                lowering.whole_cluster_barrier(block, lowering.cluster_order)?;
            }

            // No event has to follow the last reads.
            lowering.record_copy_reads()?;

            // Clusters have disjoint storage, and so do independent pairs. All of them follow the same protocol,
            // so simulate two blocks that cooperate or share tiles.
            let result = match &lowering.synchronization[..] {
                [first, second] => first.simulate_cluster(second).map(|_| ()),
                synchronization => synchronization[0].simulate().map(|_| ()),
            };

            let definition = kernel.definition();
            let entry = definition.body().entry_region_ref();
            let parameters = definition.operation().parameters().iter().zip(entry.input_ids());
            let written = parameters
                .filter(|(parameter, _)| parameter.access() != KernelParameterAccess::ReadOnly)
                .filter(|(parameter, _)| {
                    // The kernel does not have to write a parameter without elements.
                    !matches!(parameter.r#type().element_count(), Ok(Some(0)))
                })
                .map(|(parameter, &id)| {
                    (ValueId::new(entry.id(), id), parameter.access() == KernelParameterAccess::ReadWrite)
                });

            let result = result.and_then(|()| lowering.global_accesses.borrow().check(written));

            result.map_err(|error| {
                let instruction = error.instruction();
                let error = Error::from(error);
                if let Some(id) = instruction
                    && let Ok(source) = kernel.definition().body().instruction(id)
                {
                    error.at_instruction(id, source.provenance())
                } else {
                    error
                }
            })?;

            Ok(())
        };

        let Some(layout) = plan.warp_layout.as_ref().filter(|layout| {
            layout.warps(WarpRole::Correction).is_some()
                && plan.entry.pipeline().is_some()
                && launch.blocks_per_cluster() == 1
                && plan.stream_storage.is_none()
        }) else {
            return emit(block, None);
        };

        let Some(limits) = layout.register_limits() else { return emit(block, None) };
        let width = if layout.has_per_warp_limits() { 32 } else { 128 };
        let paths = register_paths(limits, width);
        if paths.len() < 2 {
            return emit(block, None);
        }

        emit_register_paths(mlir_context, block, thread, &paths, &|block, path| {
            let path = path.unwrap();
            let limit = limits[path.start / width];

            register_limit(mlir_context, block, limit, layout.initial_registers().unwrap())?;

            if !options.loop_schedule().independent_progress() {
                return emit(block, Some(path));
            }

            // Separate the work loops only after the warpgroup has released its registers. The matrix descriptors then
            // stay local to the issuer across grid claims.
            let roles = role_paths(layout, path);

            emit_register_paths(mlir_context, block, thread, &roles, &emit)
        })
    };

    let module = build(
        mlir_context,
        target,
        launch,
        "ryft_kernel",
        &buffer_layout,
        &plan.shared_memory,
        &sources,
        options.native_grid().unwrap_or([blocks, 1, 1]),
        body,
    )?;

    arrays::declare_remainder_functions(&module, kernel)?;

    // The runtime checks multicast support before loading a module that uses symmetric addresses.
    #[cfg(feature = "xla")]
    if options.peers.as_ref().is_some_and(|peers| peers.symmetric_counters()) {
        module.as_operation()?.set_attribute("mosaic_gpu.multimem_used", mlir_context.unit_attribute());
    }

    // Mosaic reads this attribute when building the CUDA launch configuration. The flag allows the stream to start this
    // grid once its predecessor has signaled from every block.
    if plan.choices.launch_store().is_some() {
        module.as_operation()?.set_attribute("mosaic_gpu.uses_pdl", mlir_context.unit_attribute());
    }

    Ok(LoweredKernel {
        module,
        buffer_types: plan.buffer_types,
        parameter_slots,
        shared_memory_bytes: plan.shared_memory.bytes,
        launch,
    })
}

/// An adjustment to the destination of a [direct](MatrixPlan::direct) tensor memory load.
enum StoreWindow {
    /// Write an aligned slice of the output window, preserving the original strides.
    Slice(ArrayReferenceTransform),

    /// Select rows with a Boolean column in the same region as the load.
    Masked(AtomId),

    /// Write the rounded values to a second complete window after widening them to `F32`.
    Widened(AtomId),
}

/// The immutable operands of two consecutive products on one tensor allocation. Each entry
/// records the parameter to read and the shared snapshot that the product will consume.
struct CellPair {
    allocation: ValueId,
    first_issue: ValueId,
    operands: [[(AtomId, ValueId); 2]; 2],
}

impl MatrixPlan {
    fn uses_cells(&self, value: ValueId) -> bool {
        self.cell_pair
            .as_ref()
            .is_some_and(|pair| pair.operands.iter().flatten().any(|&(_, id)| id == value))
    }
}

/// The part of a [`Plan`] that describes matrix products, where their inputs and results live and which buffers they
/// share. Values that do not appear here keep their separate storage.
///
/// `Plan::plan_body` chooses the matrix operations. [`Plan::share_transports`] then adds to [`Self::transports`]
/// and `Plan::plan_launch_allocations` determines which allocations can stay live across programs.
///
/// The compiler distinguishes *portable products* (an array dot product or a block-scaled product that the compiler
/// places in tensor memory itself) from *explicit* tensor memory operations, which the kernel stages with its own
/// allocations.
#[derive(Default)]
struct MatrixPlan {
    /// Whether portable products use `mma.sync`, which keeps the fragments of each warp in its registers.
    /// [`Lowering::instruction`] then sends dot products to [`Lowering::warp_matmul`].
    warp: bool,

    /// Tensor memory reserved for portable products and reused across their disjoint lifetimes.
    placement: Placement,

    /// Width of each explicit tensor memory allocation in physical columns, including packing and padding. The aliases
    /// of an allocation in loop bodies and loop outputs have their own entries. [`Lowering::instruction`] passes the
    /// width to the native allocation.
    columns: HashMap<ValueId, usize>,

    /// Explicit accumulators and left-hand side inputs that a block allocates once for all of its programs, in the
    /// order of their instructions. The allocation and release instructions of these values emit nothing.
    launch_allocations: Vec<(InstructionId, ValueId)>,

    /// Peak number of columns that explicit allocations hold at once in each region, including allocations carried into
    /// the region. Only the compiler report reads it.
    live_columns: HashMap<RegionId, usize>,

    /// Explicit allocations for left-hand side scales whose rows are split between both blocks of a cluster, together
    /// with their loop aliases. A scale copy into such an allocation transfers only the rows of each block.
    partitioned: HashSet<ValueId>,

    /// Left-hand side scales stored with one row in each of the 128 tensor memory lanes, including loop aliases.
    row_scales: HashSet<ValueId>,

    /// Explicit allocations for right-hand side scales of products with 64 rows per block, together with their loop
    /// aliases. Each warp pair of a block receives the scales of a different half of the output columns.
    column_halves: HashSet<ValueId>,

    /// Explicit allocations for left-hand side inputs and their loop aliases. An accumulator with `F16` or `F32`
    /// elements can have the same reference type, so validation needs this set to tell the allocations apart.
    packed: HashSet<ValueId>,

    /// Matrix inputs and results that use a global window without a shared copy. Each entry maps the value to
    /// the atom of the kernel parameter in the entry region.
    ///
    /// The read or write instruction for such a value emits nothing because the matrix instruction or the tensor memory
    /// load accesses the parameter itself.
    direct: HashMap<ValueId, AtomId>,

    /// Tile loads whose only consumer transfers both inputs directly into its shared packing buffers.
    staged: HashSet<InstructionId>,

    /// Tensor maps for each pair of shared buffers, ordered by their owning product for a stable kernel signature.
    /// Other tensor memory products with the same maps reuse the buffers through [`Self::transports`].
    transfers: BTreeMap<InstructionId, [MatrixCopy; 2]>,

    /// Matrix inputs of the WGMMA products in [`Self::transfers`] with their types. The read or load of such a value
    /// emits nothing because the product transfers its global window.
    wgmma_inputs: HashMap<ValueId, ArrayType>,

    /// Pointwise operations applied to each row of a direct matrix result in evaluation order. The key is the
    /// result of the product or tensor memory load. The individual instructions then emit nothing.
    store_operations: HashMap<ValueId, Vec<RowOperation<AtomId>>>,

    /// Adjustments to a [direct](Self::direct) output window, keyed by the result of the tensor memory load.
    store_windows: HashMap<ValueId, StoreWindow>,

    /// Tensor memory loads that stream their [direct](Self::direct) result to global memory with TMA instead of storing
    /// it from every thread, with the slab that each transfer writes. All of them stage their slabs in the
    /// [scratch](Plan::instruction_scratch) of the first one, because each store drains its transfers.
    stores: BTreeMap<InstructionId, MatrixCopy>,

    /// Shared snapshots of the next two matrix inputs that are copied while the preceding product runs, between its
    /// commit and its wait. [`Lowering::instruction`] lowers their reads to `cp.async` copies.
    prefetches: HashSet<ValueId>,

    /// Inputs copied directly into eight-row cells before allocating the accumulator.
    cell_pair: Option<CellPair>,

    /// Tokens of explicit products that the next product issues together with its own. The first product of such a
    /// joint pair only packs its inputs. Its commit and wait emit nothing because those of the second one cover it.
    joint_products: HashSet<ValueId>,

    /// Scale snapshots that both blocks of a pair receive from one transfer. Each read borrows the completion
    /// barrier of its unique consumer until both blocks have waited for their copy.
    multicast_scales: HashMap<ValueId, ValueId>,

    /// Products whose right-hand side input can use the original shared tile without rearranging its elements. The
    /// layout tells the matrix instruction how to address the tile. No packing buffer is needed for that input.
    tiles: HashMap<InstructionId, TileLayout>,

    /// Products that could read a tile directly, but only if a product pipeline or dual products share it across
    /// readers or swizzle it during the copy. The ordinary walk ignores these entries and packs the input.
    shared_tiles: HashMap<InstructionId, TileLayout>,

    /// Values that reuse the buffer of an earlier value after its lifetime ends. Each entry maps a matrix input, result
    /// or completion barrier to the owner of the buffer in [`Plan::storage`].
    slots: HashMap<ValueId, ValueId>,

    /// Products that reuse the packed input buffers of an earlier product, which has been waited on in full. Each entry
    /// maps the product to the owner of the buffers in [`Plan::instruction_scratch`].
    transports: HashMap<InstructionId, InstructionId>,
}

/// A logical array during emission, together with the place where its elements can be found.
///
/// A flat row-major index addresses each element. [`Lowering::load`] reads an element for any kind of storage, whereas
/// [`Lowering::store`] and native transfers need a physical allocation.
#[derive(Clone)]
struct Buffer<'c, 't> {
    /// Canonical owner shared by every alias of an allocation. Synchronization events name storage by this owner.
    owner: ValueId,

    /// Physical storage or the inputs needed to calculate an element on demand.
    storage: Storage<'c, 't>,

    /// Logical shape, element type, and placement constraints.
    r#type: ArrayType,
}

impl<'c, 't> Buffer<'c, 't> {
    /// Returns the scalar if every thread already has its value in a register, and `None` if reading the array requires
    /// a load or a computation.
    fn uniform_scalar(&self) -> Option<KernelValue<'c, 't>> {
        if let Storage::View(view) = &self.storage
            && let ScalarView::Uniform(value) = view.as_ref()
        {
            Some(*value)
        } else {
            None
        }
    }

    /// Returns the number of 32-bit words that the calculation of one element loads, or `None` if it contains a loop.
    /// An array that the calculation reads several times at the index of the element counts once. Every read behind a
    /// rearrangement (e.g., a slice) counts, because it can select a different element of the same array.
    fn loaded_words(&self) -> Option<usize> {
        let mut words = 0;
        let mut loaded = HashSet::new();
        let mut pending = vec![(self, false)];
        while let Some((buffer, rearranged)) = pending.pop() {
            if let Storage::View(view) = &buffer.storage {
                match view.as_ref() {
                    ScalarView::Uniform(_) => continue,
                    ScalarView::Tile { .. } => {}
                    ScalarView::Array { operation: ArrayOperation::ArgMax(_) | ArrayOperation::Dot(_), .. } => {
                        return None;
                    }
                    ScalarView::Array { operation: ArrayOperation::Reduce(reduction), .. }
                        if !reduction.axes().is_empty() =>
                    {
                        return None;
                    }
                    ScalarView::Array { operation, inputs } => {
                        let keeps_index =
                            arrays::is_pointwise(operation) || matches!(operation, ArrayOperation::Reshape(_));
                        pending.extend(inputs.iter().map(|input| (input, rearranged || !keeps_index)));
                        continue;
                    }
                }
            }

            if rearranged || loaded.insert(buffer.owner) {
                words += ArrayAddressing::element_byte_width_for_data_type(buffer.r#type.data_type()).div_ceil(4);
            }
        }

        Some(words)
    }

    /// Splits the two inputs of an addition into the inputs of a deferred matrix product and the other term.
    ///
    /// This lets a warp product accumulate into the other term with one instruction sequence. Returns `None` if neither
    /// input is a deferred dot product. If both are, the left-hand side input is the product.
    fn accumulated_product(inputs: &[Self]) -> Option<(&[Self], [usize; 2], &Self)> {
        let [left, right] = inputs else { return None };
        for (product, sum) in [(left, right), (right, left)] {
            if let Storage::View(view) = &product.storage
                && let ScalarView::Array { operation: ArrayOperation::Dot(operation), inputs } = view.as_ref()
            {
                return Some((inputs, mma::matrix_axes(operation).unwrap(), sum));
            }
        }
        None
    }

    /// Returns the flat memref of a global or shared allocation for destinations, references and native transport
    /// buffers.
    ///
    /// A [`Storage::View`] has no memref and causes a panic. Planning gives an allocation to every value that reaches
    /// this function, and consumers that accept deferred values must resolve them first.
    fn memref(&self) -> KernelValue<'c, 't> {
        match self.storage {
            Storage::Global(value) | Storage::Shared(value) => value,
            Storage::View(_) => unreachable!("a scalar view cannot serve as physical storage"),
        }
    }
}

/// Where the elements of a [`Buffer`] live.
///
/// The plan makes the choice. A value with an entry in [`Plan::storage`] is written to shared memory by the instruction
/// that produces it, and a block barrier publishes it to the other threads. A value without an entry (or another
/// buffer to borrow) becomes a [`Self::View`]. Its instruction emits no loop, no store and no barrier for the elements,
/// and each consuming thread evaluates the elements that it needs.
#[derive(Clone)]
enum Storage<'c, 't> {
    /// A global input or output buffer. A read-write parameter uses its aliased output buffer.
    Global(KernelValue<'c, 't>),

    /// A buffer in the shared memory of the block, which holds a materialized array or a scratch reference.
    Shared(KernelValue<'c, 't>),

    /// A value in registers or an expression to evaluate on demand, with no corresponding allocation.
    View(Rc<ScalarView<'c, 't>>),
}

/// The definition of an array that has no allocation.
///
/// [`Lowering::load`] evaluates one element at the logical index requested by the consumer and emits the necessary code
/// at that point, in the thread that asked for the element. Evaluating a nested expression recurses through its inputs.
/// Planning bounds the depth of deferred expressions and only defers an expression when repeated evaluation cannot
/// multiply its cost. The inputs remain valid through every use in the same region.
enum ScalarView<'c, 't> {
    /// A single element with the same value in every thread, which each thread already holds in a register.
    Uniform(KernelValue<'c, 't>),

    /// A window read with explicit padding for a tile load and zero padding for a reference read.
    /// The read is inside a branch, so it never touches an invalid address.
    Tile { window: Reference<'c, 't>, padding: Option<Buffer<'c, 't>> },

    /// An array operation without side effects, applied to the elements of `inputs` that determine the requested one.
    Array { operation: ArrayOperation<Array>, inputs: Vec<Buffer<'c, 't>> },
}

/// An array operation that the computation warps can run while the tensor cores work on the next product.
///
/// [`Lowering::instruction`] holds the operation back when [`Placement::can_overlap`] allows it and passes it to
/// [`Lowering::product`]. The operation then runs between the commit and the wait of the product, whose barrier
/// publishes both results.
struct IndependentArray<'o, 'c, 't> {
    /// Source operation deferred until the following product has been issued.
    operation: &'o ArrayOperation<Array>,

    /// Inputs that remain available while the product runs.
    inputs: Vec<Buffer<'c, 't>>,

    /// Destination reserved for the deferred operation.
    output: Buffer<'c, 't>,
}

/// A view of an allocation, which may extend past the end of the array that it selects from.
///
/// [`Lowering::reference`] creates a view of a whole allocation. [`Lowering::window`] and [`Lowering::apply_transform`]
/// derive smaller views from it without copying. [`Lowering::address`] turns an index in the view into an offset in the
/// allocation and a predicate, and every element access checks the predicate before it touches memory.
///
/// # Example
///
/// A window of shape `[2, 4]` starts at `[3, 4]` in a parameter of shape `[4, 6]`. The numbers are the flat offsets of
/// the elements. Only two of the eight elements in the window exist.
///
/// ```text
///  column     0    1    2    3    4    5    6    7
///          ┌────┬────┬────┬────┬────┬────┐
///  row 2   │ 12 │ 13 │ 14 │ 15 │ 16 │ 17 │
///          ├────┼────┼────┼────┼────┼────┼┄┄┄┄┬┄┄┄┄┐
///  row 3   │ 18 │ 19 │ 20 │ 21 │ 22 │ 23 │    ┆    ┆     `offset`         22
///          └────┴────┴────┴────┼┄┄┄┄┼┄┄┄┄┼┄┄┄┄┼┄┄┄┄┤     `strides`        [6, 1]
///  row 4                       ┆    ┆    ┆    ┆    ┆     `shape`          [2, 4]
///                              └┄┄┄┄┴┄┄┄┄┴┄┄┄┄┴┄┄┄┄┘     `valid_extents`  [1, 2]
/// ```
#[derive(Clone)]
struct Reference<'c, 't> {
    /// Static selection relative to the whole allocation, which names the accessed elements in synchronization events.
    ///
    /// A view with a runtime origin has `None`. A read-only copy from such a view uses a representative aligned tile
    /// instead. Address generation never reads this field. It always uses the actual offset, shape and strides.
    static_transform: Option<ArrayReferenceTransform>,

    /// Validity of the coordinates that were selected on axes removed by indexing, or `None` if no axis was removed. If
    /// it is false, then no element of the view is valid. This also covers scalar views of masked windows.
    predicate: Option<KernelValue<'c, 't>>,

    /// Underlying allocation, with the type of the whole allocation instead of the type of the view.
    buffer: Buffer<'c, 't>,

    /// Extent of each axis of the view, including elements that are not valid.
    shape: Vec<usize>,

    /// Flat offset of the first element of the view in the allocation, in elements.
    offset: KernelValue<'c, 't>,

    /// Distance between consecutive coordinates of each view axis in the allocation, in elements.
    strides: Vec<usize>,

    /// Number of valid elements on each view axis. They always form a prefix of the axis.
    valid_extents: Vec<KernelValue<'c, 't>>,
}

/// The emitted form of one kernel value.
///
/// [`Lowering::region`] keeps one entry per atom. Verification has already checked the kind of every instruction input,
/// so a mismatch in the accessors is a compiler bug and panics.
#[derive(Clone)]
enum Lowered<'c, 't> {
    /// An immutable array backed by a buffer or a scalar expression evaluated on demand.
    Array(Buffer<'c, 't>),

    /// An extent or grid coordinate represented by an MLIR `index` value.
    Dimension(KernelValue<'c, 't>),

    /// A view into global or shared memory with the strides and bounds needed to access its elements.
    Reference(Reference<'c, 't>),

    /// The copy group or transaction barrier that a wait uses to make copied data visible.
    Token(CopyToken<'c, 't>),

    /// A tensor memory allocation for matrix accumulators or block scales.
    Tmem(Tmem<'c, 't>),

    /// The completion barrier for a matrix multiplication or scale copy in tensor memory.
    TmemToken(TmemToken<'c, 't>),
}

impl<'c, 't> Lowered<'c, 't> {
    /// Returns the array, assuming that verification established this kind of input.
    fn array(&self) -> &Buffer<'c, 't> {
        let Self::Array(value) = self else { unreachable!() };
        value
    }

    /// Returns the `index` value of a dimension, assuming that verification established this kind of input.
    fn dimension(&self) -> KernelValue<'c, 't> {
        let Self::Dimension(value) = self else { unreachable!() };
        *value
    }

    /// Returns the reference, assuming that verification established this kind of input. A reference to tensor memory
    /// is a [`Self::Tmem`] instead.
    fn reference(&self) -> &Reference<'c, 't> {
        let Self::Reference(value) = self else { unreachable!() };
        value
    }
}

/// How [`Lowering::write`] combines a value with the destination. Only a sum reduction permits relaxed ordering.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AtomicUpdate {
    /// Strict scalar or tile addition.
    Add,

    /// A tile sum whose result is observed after the kernel finishes.
    ReduceSum,

    /// A strict [GPU update](GpuOperation::Atomic) of the entire mapped block.
    Elementwise(AtomicOperation),
}

/// Values that each warp computes once at the start of the kernel.
#[derive(Copy, Clone)]
struct Warp<'c, 't> {
    /// Index of the current warp in its block, as an MLIR `index` value that thread zero of the warp broadcasts. The
    /// [module documentation of rings](products) explains why the roles of whole warps use it instead of the thread.
    index: KernelValue<'c, 't>,

    /// Predicate that holds in the same thread of the warp throughout the kernel, unlike [`Lowering::elected`], which
    /// elects at every step. The elected thread in the warp of the [copy issuer](Lowering::copy_issuer) issues the
    /// [bulk copies](Lowering::bulk_transfer) of all loops. The predicate is `None` if no loop has such copies, if two
    /// blocks share tiles or if a warp is incomplete.
    elected: Option<KernelValue<'c, 't>>,
}

/// State of the one streamed output that the grid can carry between programs.
struct DeferredStore<'c, 't> {
    /// Owner of the allocation spanning both halves.
    owner: ValueId,

    /// Descriptor of the output tile, which every program reuses.
    slab: MatrixCopy,

    /// Shared memory slots that hold the tile between its read from tensor memory and its bulk store.
    slots: KernelValue<'c, 't>,

    /// Global window of the output. Only its offset changes between programs.
    destination: Reference<'c, 't>,

    /// One past the end of the output. A valid, non-empty tile cannot start here.
    empty: KernelValue<'c, 't>,

    /// Start of the pending tile in elements, or [`Self::empty`] when it has already been stored.
    offset: KernelValue<'c, 't>,

    /// Zero or one, selecting the half that the next product writes.
    phase: KernelValue<'c, 't>,

    /// Order in which the products and the stores use the two halves, for the replay at the end of the launch.
    synchronization: StoreSynchronization,
}

/// The threads that execute a piece of emitted code, which [`Lowering::with_participants`] turns into a branch.
///
/// Every thread runs the same program, so work for a subset of the threads needs a predicate on the thread index. The
/// selection depends on the [roles](crate::kernels::gpu::scheduling::roles::ProductRoles) of the block and, for the
/// three variants that act once per pair, on [`Lowering::pair_rank`].
///
///   | Variant                 | Ordinary block | Specialized block (192 threads) | Pair of blocks             |
///   | ----------------------- | -------------- | ------------------------------- | -------------------------- |
///   | [`Self::Compute`]       | All threads    | 0 to 127                        | All threads of both        |
///   | [`Self::TensorIssuer`]  | 0              | 128                             | 0 of the first block       |
///   | [`Self::CopyIssuer`]    | 0              | 160                             | 0 of each block            |
///   | [`Self::ProductWarp`]   | 0 to 31        | 128 to 159                      | 0 to 31 of the first block |
///   | [`Self::CopyWarp`]      | 96 to 127      | 160 to 191                      | 96 to 127 of each block    |
///   | [`Self::FirstWarp`]     | 0 to 31        | 0 to 31                         | 0 to 31 of each block      |
///   | [`Self::FirstThread`]   | 0              | 0                               | 0 of each block            |
///   | [`Self::PairLeader`]    | 0              | 0                               | 0 of the first block       |
///
/// An ordinary block has 128 threads if it uses tensor memory. Otherwise it can have any admitted thread count. The
/// blocks of a cluster only specialize their warps in a [product stream](Plan::stream), with the thread indices of the
/// specialized block. With paired rows, a second group of 128 threads computes rows before the two issuing
/// warps, so the product warp starts at thread 256 and the copy warp at thread 288. Dual products choose
/// their own threads and blocks with explicit predicates.
///
/// [`Self::ProductWarp`] and [`Self::CopyWarp`] select the warps that issue the products and the copies of a
/// [product ring](ProductRing) or a [product stream](Plan::stream). Prefer them to a single thread for code that waits
/// for completion barriers in a loop. All threads of the warp run the loop and its waits, and [`Lowering::elected`]
/// picks one of them for each step that must happen once. A single thread was slower, as the
/// [module documentation of rings](products) explains.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Participants {
    /// Every thread assigned to this role in the current block.
    Role(WarpRole),

    /// Only the first thread of the assigned range.
    Issuer(WarpRole),

    /// The threads computing array elements and transferring tensor memory rows. A single-block product layout uses the
    /// first four row warps for operations with a fixed 128-thread stride.
    Compute,

    /// The thread that issues and commits tensor memory products. In a cluster, one issue covers both blocks of a pair.
    TensorIssuer,

    /// The [thread](Lowering::copy_issuer) that owns the transaction barriers of a copy pipeline and issues the copies
    /// of a product pipeline, which is the first one in the copy warp if there is one.
    CopyIssuer,

    /// The whole warp that issues the products of a ring, or that of a product pipeline, which also packs block-scaled
    /// inputs. The pipeline calls it the matrix warp. In a cluster, only the first block of a pair has one.
    ProductWarp,

    /// The whole warp that issues the copies of a ring, which is the last one before any store warpgroup.
    /// Unlike [`Self::CopyIssuer`], it never contains thread zero, which can issue the products.
    CopyWarp,

    /// One thread in each block, e.g., for a transfer, wait or scalar atomic addition assigned to a particular warp.
    Thread(u32),

    /// All threads in warp zero of each block, which allocate and release tensor memory together.
    FirstWarp,

    /// Thread zero of each block, for work that each block does once in its own shared memory.
    FirstThread,

    /// Thread zero of the first block, for global effects that only one block of a pair may perform.
    PairLeader,
}

/// Mutable state while emitting the body of one logical program.
///
/// [`module()`] creates one instance per kernel. The emitted code is the same for every thread and block, so the
/// instance describes all of them at once. Some fields only hold handles to launch values and buffers. The others track
/// what is outstanding at the current point of the emitted code, and the emission functions must keep them in step with
/// the operations that they append.
///
///   | Field                      | Invariant at each point of the emission                               |
///   | -------------------------- | --------------------------------------------------------------------- |
///   | [`Self::copy_groups`]      | Groups of explicit copies that are committed but not waited on        |
///   | [`Self::pipeline_groups`]  | Groups of a copy pipeline that remain after its latest wait           |
///   | [`Self::synchronization`]  | All communication emitted so far                                      |
///   | [`Self::next_barrier`]     | Identifier of the next recorded barrier                               |
struct Lowering<'c, 't> {
    /// Owner of every generated operation and type.
    mlir_context: &'c Context<'t>,

    /// Source location used for generated operations.
    location: UnknownLocationRef<'c, 't>,

    /// Index of the current thread in its block, as an MLIR `index` value.
    thread: KernelValue<'c, 't>,

    /// Number of threads in the block, as an MLIR `index` value.
    threads: KernelValue<'c, 't>,

    /// Physical warp ranges of the selected implementation, if explicitly assigned.
    warp_layout: Option<WarpLayout>,

    /// Thread indices reaching this copy of the grid loop. Unsplit launches use the whole block.
    register_path: Option<Range<usize>>,

    /// Emit register transfers after the common setup of one verified split product.
    split_registers: bool,

    /// Physical block extents for decoding successful grid claims.
    native_grid: Option<[usize; 3]>,

    /// Parallel grid axes from fastest to slowest, or `None` for automatic traversal.
    grid_order: Option<Vec<usize>>,

    /// Threads still participating after terminal reserve warps leave the block.
    drain_threads: Option<usize>,

    /// Whether global `F32` atomic addition can preserve subnormals in hardware, which requires compute capability 9.0
    /// and PTX 9.4.
    native_f32_atomic_add: bool,

    /// Whether the pinned compiler and target support `tcgen05.ld.red` on the same architecture.
    native_tmem_load_reduce: bool,

    /// Whether a product can publish completion of its left input reads separately.
    early_tmem_release: bool,

    /// Whether a program executes just one atomic instruction outside a role, with no loop or sequential grid step.
    isolated_atomic: bool,

    /// Policy for default-accuracy `F32` exponentials, including paired row differences.
    exponential: Exponential,

    /// Order of eligible row reductions.
    row_reduction: RowReduction,

    /// Whether to round the normalization reciprocal to nearest.
    precise_reciprocal: bool,

    /// Combine final row additions with the logarithm of their second operand in base two.
    fused_log_add: bool,

    /// Rank of the current block in its cooperating pair, or `None` for a single block.
    ///
    /// Functions that find a rank synchronize with the other block and restrict global writes to the first one. The
    /// whole-product schedule of dual products removes the rank while each block works on its own and restores it only
    /// for barriers that join both blocks.
    pair_rank: Option<KernelValue<'c, 't>>,

    /// Current warp. Only kernels with a [product ring](ProductRing), a [product stream](Plan::stream) or an
    /// [elected thread](Warp::elected) have it. [`Self::with_participants`] otherwise computes the index of the warp
    /// from the thread.
    warp: Option<Warp<'c, 't>>,

    /// Threads of the block that run the code being emitted. [`Self::with_participants`] and [`Self::elected`] narrow
    /// this range. A single thread counts as the first one. Every block barrier
    /// [must reach all threads](CtaSynchronization::validate_block_barrier).
    active_threads: Range<u32>,

    /// Rank of the current block in a cluster whose blocks
    /// [run one program each](Launch::with_blocks_per_program), or `None` for any other launch. Such blocks only meet
    /// around the copies of shared tiles, so all other functions treat them like single blocks.
    cluster_rank: Option<KernelValue<'c, 't>>,

    /// Physical rank of this pair's first block in a cluster containing several pairs.
    pair_base: Option<KernelValue<'c, 't>>,

    /// Shared pointer to this block's reservation for [pair synchronization](pairs).
    pair_scratch: Option<KernelValue<'c, 't>>,

    /// First output column owned by this program if the plan has [channel groups](Plan::channel_groups).
    first_channel: Option<KernelValue<'c, 't>>,

    /// Shared buffer of each entry in [`Plan::storage`].
    ///
    /// While a loop body with a copy pipeline is being emitted, the entry of each prefetched load changes from the
    /// whole ring to the slot of the current iteration.
    storage: HashMap<ValueId, Buffer<'c, 't>>,

    /// Native TMA descriptors keyed by their owner and the layout of the transferred window.
    tma_descriptors: HashMap<(ValueId, TmaWindow), KernelValue<'c, 't>>,

    /// Maximum number of groups of explicit copies that can be outstanding in each thread. Issuing another copy at this
    /// limit first waits for the oldest group.
    copy_depth: usize,

    /// Groups of explicit copies and matrix prefetches that are committed but not waited on, from oldest to newest,
    /// with the token or snapshot that owns each one. Every thread commits every group, even if it moves no data.
    ///
    /// A block barrier leaves these groups outstanding and records how many there are. In a pair it drains them
    /// first. Nested regions, native operations and compiler-managed products also start with an empty list.
    copy_groups: Vec<(ValueId, KernelValue<'c, 't>)>,

    /// Shared buffer with the transaction barriers of bulk copies, or `None` if copy pipelines use copy groups. All
    /// bulk copies for one iteration share the barrier of its ring slot. Refer to [`Plan::pipeline_barriers`].
    pipeline_barriers: Option<KernelValue<'c, 't>>,

    /// Number of copy groups that the latest wait of a copy pipeline left outstanding. They belong to the loop instead
    /// of an explicit copy token.
    ///
    /// Only pipelines that use copy groups change this count, and it returns to zero when the loop drains. A nested
    /// loop drains the groups of its parent before it starts. A block barrier records the sum of this count and the
    /// length of [`Self::copy_groups`].
    pipeline_groups: usize,

    /// Owners of the shared buffers that have been the destination of a copy. Later reads of these buffers are recorded
    /// as events, so that the simulator can prove that the copy was complete and published.
    copy_destinations: HashSet<ValueId>,

    /// Shared buffers for packed inputs, keyed by the instruction that owns them in [`Plan::instruction_scratch`].
    instruction_scratch: HashMap<InstructionId, Vec<KernelValue<'c, 't>>>,

    /// Joint pair whose operand copies start before its adjacent explicit allocation. Its
    /// allocation will publish the inputs and completion slot in its own block join.
    prefetched_product: Option<ValueId>,

    /// First product of a [joint pair](MatrixPlan::joint_products) after its packing, until the second one issues both.
    /// It consists of both native inputs and the choice whether to accumulate.
    packed_product: Option<(ProductInput<'c, 't>, KernelValue<'c, 't>, Accumulate<'c, 't>)>,

    /// Tensor memory allocations that portable matrix products reuse across all grid iterations.
    products: Products<'c, 't>,

    /// Explicit tensor memory allocations that all programs of the block share. Refer to
    /// [`MatrixPlan::launch_allocations`].
    launch_tmem: HashMap<ValueId, Tmem<'c, 't>>,

    /// The previous program's output and the phase selecting the current accumulator, when the grid overlaps them.
    deferred_store: Option<DeferredStore<'c, 't>>,

    /// Maximum number of committed WGMMA groups that can be outstanding. [`Self::while_loop`] sets it to the stage
    /// count of the loop while it emits that loop.
    mma_stages: usize,

    /// Communication events in emission order for a single block or one representative pair. [`module()`] simulates
    /// them after the body is complete.
    synchronization: Vec<CtaSynchronization>,

    /// Instruction being lowered, which recorded events name as their source. It is `None` while emitting code that
    /// belongs to the launch.
    current_instruction: Option<InstructionId>,

    /// Identifier for the next recorded barrier. The simulator uses it to check that all threads meet at the same one.
    next_barrier: usize,

    /// Memory that the cluster barriers of a launch order. [`ClusterOrder::Shared`] suffices if the blocks do not
    /// [exchange global memory](Plan::exchanges_global_memory). A join after accesses to the shared memory of the other
    /// block needs [`Self::global_barrier`] in any case. The end of the launch still completes all stores to global
    /// memory.
    cluster_order: ClusterOrder,

    /// Emitted accesses to global memory, which justify [`Self::cluster_order`]. The functions that emit single
    /// accesses do not modify the lowering otherwise, hence the cell.
    global_accesses: RefCell<GlobalAccesses>,

    /// Copy of [`Plan::unjoined_stores`] for [`Self::store_barrier`].
    unjoined_stores: HashSet<InstructionId>,

    /// Reads of [`Self::copy_destinations`] that were emitted after the last recorded event, each with its instruction
    /// and the type of the destination. [`Self::record_copy_reads`] turns them into events.
    copy_reads: RefCell<Vec<(InstructionId, ValueId, ArrayType)>>,

    /// Whether another grid step can reuse the transaction barriers or another block can access them.
    retire_copy_barriers: bool,

    /// Transaction barriers of the copies that every thread has waited for, each with its owner.
    completed_copies: Vec<(KernelValue<'c, 't>, ValueId)>,

    /// Whether the current pipeline only accesses the [local ring and carries](Plan::block_local_pipeline).
    local_pipeline: bool,

    /// Final operation of the last barrier that joined both blocks. A subsequent wait or the end of the program
    /// can reuse it if it still [ends the current block](Self::ends_with_barrier).
    last_barrier: Option<OperationRef<'c, 'c, 't>>,

    /// Latest native [tensor memory allocation](Self::tmem_allocate_columns), or [`None`] if it takes the whole tensor
    /// memory. [`Self::tmem_relinquish`] places the end of the allocation permit after it.
    last_allocation: Option<OperationRef<'c, 'c, 't>>,

    /// While emitting a single-block program that claims its next grid point from the copy issuer, tracks the one
    /// branch allowed to issue the request.
    input_claim: Option<InputClaim<'c, 't>>,

    /// Per-thread state of a pipeline that can start another program before the other roles finish.
    progress: Option<Progress<'c, 't>>,

    /// Role of a [product stream](streams) whose program is being emitted. It is [`None`] for code that all threads of
    /// the block execute.
    ///
    /// In the program of a role, [`Self::synchronization`] receives no events, because it describes a single sequence
    /// of events for the whole block. The stream records and checks the communication of its roles instead.
    stream: Option<Stream<'c, 't>>,

    /// Whether a [system fence](Lowering::fence_system) of a peer protocol only releases or only acquires.
    #[cfg(feature = "xla")]
    one_sided_fences: bool,

    /// Steps of the peer protocol that remain to be emitted, or `None` for a kernel on a single device.
    #[cfg(feature = "xla")]
    peers: Option<PeerSteps<'c, 't>>,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits an index constant after admission has checked native integer representability.
    fn index(&self, block: &mut DetachedBlock<'c, 't>, value: usize) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            arith::constant(
                self.mlir_context.integer_attribute(self.mlir_context.index_type(), value as i64),
                self.location,
            )?,
        )
    }

    /// Emits an integer constant with the exact bit pattern required by the native instruction.
    fn integer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        width: usize,
        bits: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let value = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(width), bits as i64);
        append(block, arith::constant(value, self.location)?)
    }

    /// Collects `elements` of the given type in one register vector.
    fn register_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        elements: &[KernelValue<'c, 't>],
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let element = element_type(self.mlir_context, data_type)?;
        let dimensions = [VectorTypeDimension::Fixed(elements.len())];
        let vector = self.mlir_context.vector_type(element, &dimensions, self.location)?;
        let mut result = append(block, llvm::undef(vector, self.location)?)?;
        for (position, &value) in elements.iter().enumerate() {
            let index = self.integer(block, 32, position as u64)?;
            result = append(block, llvm::insert_element(result, value, index, vector.as_ref(), self.location)?)?;
        }

        Ok(result)
    }

    /// Emits a native integer result for operations without a round-trippable NVVM wrapper.
    fn integer_intrinsic(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        name: &str,
        inputs: &[KernelValue<'c, 't>],
        width: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.intrinsic(block, name, inputs, self.mlir_context.signless_integer_type(width).as_ref())
    }

    /// Emits a single-result intrinsic without a round-trippable NVVM wrapper.
    fn intrinsic(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        name: &str,
        inputs: &[KernelValue<'c, 't>],
        result: TypeRef<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            llvm::call_intrinsic(
                inputs,
                &[],
                Some(result),
                self.mlir_context.string_attribute(name).as_ref(),
                None,
                None,
                None,
                None,
                None,
                self.location,
            )?,
        )
    }

    /// Emits PTX that LLVM can neither remove nor merge with another copy, and returns the value of `$0`.
    ///
    /// # Parameters
    ///
    ///   - `assembly`: Instructions, in which `$1` stands for the first entry of `inputs`.
    ///   - `constraints`: Register classes of the result and the inputs. The `~{memory}` clobber also keeps LLVM from
    ///     moving other memory accesses across the instructions.
    fn inline_assembly(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        assembly: &str,
        constraints: &str,
        inputs: &[KernelValue<'c, 't>],
        result: TypeRef<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            llvm::inline_asm(
                inputs,
                result,
                self.mlir_context.string_attribute(assembly).as_ref(),
                self.mlir_context.string_attribute(constraints).as_ref(),
                true,
                false,
                None,
                None,
                None,
                self.location,
            )?,
        )
    }

    /// Emits a call to the LLVM intrinsic `name`, which must not return a value.
    fn void_intrinsic(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        name: &str,
        inputs: &[KernelValue<'c, 't>],
    ) -> Result<(), Error> {
        block.append_operation(llvm::call_intrinsic(
            inputs,
            &[],
            None,
            self.mlir_context.string_attribute(name).as_ref(),
            None,
            None,
            None,
            None,
            None,
            self.location,
        )?)?;
        Ok(())
    }

    /// Returns the 64-bit byte address of the start of a shared memref, which shared memory descriptors and pointers
    /// use.
    fn shared_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = append(block, memref::extract_aligned_pointer_as_index(value, self.location)?)?;
        append(block, arith::index_castui(address, self.mlir_context.signless_integer_type(64), self.location)?)
    }

    /// Adds a constant to a native 32-bit address. The offset uses the unit of the address, which is a byte for shared
    /// memory and a column for tensor memory.
    fn add_offset(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        offset: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if offset == 0 {
            return Ok(address);
        }
        let offset = self.integer(block, 32, offset as u64)?;
        append(block, arith::addi(address, offset, self.location)?)
    }

    /// Converts the shared address to the pointer used by native copies and barriers.
    fn shared_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.shared_address(block, value)?;
        self.shared_pointer_at(block, address)
    }

    /// Forms a pointer to an element, slot or barrier at a computed byte address in shared memory.
    fn shared_pointer_at(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(3)?, self.location)?)
    }

    /// Returns one element of an array, wherever it lives.
    ///
    /// An allocation emits a load. A [`Storage::View`] emits its expression at this point instead, which can recurse
    /// into its inputs. Callers must establish bounds on the logical index. A tile view separately guards its physical
    /// access, so a padded element never reads beyond its source.
    fn load(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if let Storage::View(view) = &buffer.storage {
            return match view.as_ref() {
                ScalarView::Uniform(value) => Ok(*value),
                ScalarView::Tile { window, padding } => self.read_element(block, window, index, padding.as_ref(), None),
                ScalarView::Array { operation, inputs } => {
                    self.view_element(block, operation, inputs, &buffer.r#type, index)
                }
            };
        }
        self.record_access(buffer, ReferenceAccessMode::Read);
        append(
            block,
            memref::load(
                buffer.memref(),
                &[index],
                element_type(self.mlir_context, buffer.r#type.data_type())?,
                false,
                None,
                self.location,
            )?,
        )
    }

    /// Stores one element of a global or shared allocation. Callers must ensure that the index is in bounds and that no
    /// other thread accesses the same element before the next barrier.
    fn store(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_access(buffer, ReferenceAccessMode::Write);
        block.append_operation(memref::store(value, buffer.memref(), &[index], false, None, self.location)?)?;
        Ok(())
    }

    /// Computes a lane's position within one role. Threads outside its range must discard the value.
    fn role_thread(&self, block: &mut DetachedBlock<'c, 't>, role: WarpRole) -> Result<KernelValue<'c, 't>, Error> {
        let start = self.role_threads(role)?.start;
        if start == 0 {
            return Ok(self.thread);
        }
        let first = self.index(block, start)?;
        append(block, arith::subi(self.thread, first, self.location)?)
    }

    /// Returns the validated thread indices used to build the role predicate and rebase its lanes.
    fn role_threads(&self, role: WarpRole) -> Result<Range<usize>, Error> {
        self.warp_layout
            .as_ref()
            .and_then(|layout| layout.threads(role))
            .ok_or_else(|| Error::Invalid { message: format!("no warps assigned to {role:?}") })
    }

    /// Emits the code of `function` for the selected threads only. Refer to [`Participants`] for the threads of each
    /// variant.
    ///
    /// All threads continue after the branch, so callers place the block barrier that publishes the result there. No
    /// branch is necessary for [`Participants::Compute`] unless the block specializes its warps.
    fn with_participants<F>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        participants: Participants,
        function: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    {
        // The subtraction is unsigned. Both lanes before the range and lanes past it fail the same comparison. The
        // issuer is the first lane of the selected role.
        let rows = self.pair_rank.is_none()
            && self.warp_layout.as_ref().is_some_and(|layout| layout.warps(WarpRole::Rows).is_some());
        let participants = if rows {
            match participants {
                Participants::ProductWarp => Participants::Role(WarpRole::Matrix),
                Participants::TensorIssuer => Participants::Issuer(WarpRole::Matrix),
                Participants::CopyWarp => Participants::Role(WarpRole::Copy),
                Participants::CopyIssuer => Participants::Issuer(WarpRole::Copy),
                other => other,
            }
        } else {
            participants
        };
        let roles = self.synchronization[0].roles();
        let mut thread = self.thread;
        let (limit, comparison) = match participants {
            Participants::Role(role) => {
                thread = self.role_thread(block, role)?;
                (self.role_threads(role)?.len(), IntegerComparisonPredicate::UnsignedLessThan)
            }
            Participants::Issuer(role) => (self.role_threads(role)?.start, IntegerComparisonPredicate::Equal),
            Participants::Compute if rows => {
                if self.role_threads(WarpRole::Rows)?.len() < 128 {
                    return Err(Error::Invalid { message: "packing a matrix needs four row warps".into() });
                }
                thread = self.role_thread(block, WarpRole::Rows)?;
                (128, IntegerComparisonPredicate::UnsignedLessThan)
            }
            Participants::Compute if !roles.limits_computation() => return function(self, block),
            Participants::Compute => (roles.computation().len(), IntegerComparisonPredicate::UnsignedLessThan),
            Participants::TensorIssuer if roles.has_matrix_warp() => {
                (roles.issuers().start as usize, IntegerComparisonPredicate::Equal)
            }
            Participants::CopyIssuer => (roles.copy_issuer() as usize, IntegerComparisonPredicate::Equal),
            Participants::ProductWarp | Participants::CopyWarp => {
                let warp = if participants == Participants::CopyWarp { roles.copies() } else { roles.issuers() };
                thread = match self.warp {
                    Some(warp) => warp.index,
                    None => {
                        let width = self.index(block, 32)?;
                        append(block, arith::divui(thread, width, self.location)?)?
                    }
                };
                (warp.start as usize / 32, IntegerComparisonPredicate::Equal)
            }
            Participants::Thread(index) => (index as usize, IntegerComparisonPredicate::Equal),
            Participants::FirstWarp => (32, IntegerComparisonPredicate::UnsignedLessThan),
            Participants::FirstThread | Participants::PairLeader | Participants::TensorIssuer => {
                (1, IntegerComparisonPredicate::UnsignedLessThan)
            }
        };

        let limit = self.index(block, limit)?;
        let predicate = append(block, arith::cmpi(thread, limit, comparison, self.location)?)?;
        let predicate = if let Some(rank) = self.pair_rank
            && matches!(participants, Participants::PairLeader | Participants::TensorIssuer | Participants::ProductWarp)
        {
            let zero = self.index(block, 0)?;
            let elected = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
            append(block, arith::andi(predicate, elected, self.location)?)?
        } else {
            predicate
        };

        let roles = self.synchronization[0].roles();
        let active = match participants {
            Participants::Role(role) => {
                let threads = self.role_threads(role)?;
                threads.start as u32..threads.end as u32
            }
            Participants::Compute if rows => 0..128,
            Participants::Compute => roles.computation(),
            Participants::ProductWarp => roles.issuers(),
            Participants::CopyWarp => roles.copies(),
            Participants::FirstWarp => 0..32,
            Participants::Issuer(_)
            | Participants::TensorIssuer
            | Participants::CopyIssuer
            | Participants::Thread(_)
            | Participants::FirstThread
            | Participants::PairLeader => 0..1,
        };
        let active = if active.len() < self.active_threads.len() { active } else { self.active_threads.clone() };
        let parent = replace(&mut self.active_threads, active);

        // Keep emitting all participants for the synchronization simulator. Fold only predicates whose complete range
        // misses this path. A role may span multiple budgets, even within a warpgroup.
        let predicate = if let Some(path) = &self.register_path {
            let range = match participants {
                Participants::Role(role) => self.role_threads(role)?,
                Participants::Issuer(role) => {
                    let start = self.role_threads(role)?.start;
                    start..start + 1
                }
                Participants::Compute if rows => {
                    let start = self.role_threads(WarpRole::Rows)?.start;
                    start..start + 128
                }
                _ => 0..usize::MAX,
            };
            if range.end <= path.start || path.end <= range.start { self.integer(block, 1, 0)? } else { predicate }
        } else {
            predicate
        };

        let result = if rows && participants == Participants::Compute {
            let physical = self.thread;
            self.thread = thread;
            // Nested predicates use row-relative indices. Retain counted joins but discard physical bounds.
            let path = self.register_path.as_mut().map(|range| replace(range, 0..128));
            let result = self.when_active(block, predicate, function);
            self.register_path = path;
            self.thread = physical;
            result
        } else {
            self.when_active(block, predicate, function)
        };
        self.active_threads = parent;
        result
    }

    /// Emits the code of `function` for one thread of the calling warp, which is the same thread every time.
    ///
    /// All 32 threads of the warp must reach this code. The election also holds each of them until the last one
    /// arrives. A role that runs on a whole warp depends on this. A wait can only tell the current phase of a
    /// completion barrier from the preceding one. If the elected thread went on to reuse a barrier while another thread
    /// still waited for its earlier phase, that thread could wait forever. The election does not order accesses to
    /// memory.
    fn elected(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        function: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mask = self.integer(block, 32, u32::MAX.into())?;
        let elected = append(block, nvvm::elect_sync(&[mask], &[], &[], true, self.location)?)?;
        let parent = replace(&mut self.active_threads, 0..1);
        let result = self.when_active(block, elected, function);
        self.active_threads = parent;
        result
    }

    /// Emits a branch for the threads that satisfy `predicate`. The body can change the synchronization state (e.g., to
    /// issue and complete local transfers), unlike the body of [`Self::when`].
    fn when_active(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        predicate: KernelValue<'c, 't>,
        function: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut body = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        function(self, &mut body)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#if(predicate, &[], body.try_into()?, None, self.location)?)?;

        Ok(())
    }

    /// Emits a branch whose body does not change the synchronization state of the compiler. The closure cannot record
    /// events because it does not receive the lowering.
    fn when(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        predicate: KernelValue<'c, 't>,
        emit: impl FnOnce(&mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut body = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        emit(&mut body)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#if(predicate, &[], body.try_into()?, None, self.location)?)?;
        Ok(())
    }

    /// Distributes `count` flat elements cyclically across the computation threads and emits `function` for each one.
    ///
    /// With `n` computation threads, thread `t` processes the elements `t`, `t + n`, `t + 2n` and so on. Each element
    /// has exactly one thread, so the elements must be independent, and results keep their positions. The caller emits
    /// the barrier that publishes them.
    fn distributed<F>(&mut self, block: &mut DetachedBlock<'c, 't>, count: usize, function: F) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    {
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let roles = lowering.synchronization[0].roles();
            let stride = if roles.limits_computation() {
                lowering.index(body, roles.computation().len())?
            } else {
                lowering.threads
            };
            lowering.strided(body, lowering.thread, count, stride, function)
        })
    }

    /// Distributes `count` flat elements like [`Self::distributed`] but handles a group of up to 16 of them in each
    /// iteration. An iteration calls `load` for every element of its group before it calls `store` for the first one.
    ///
    /// Each thread gets neighboring elements that fill eight bytes, so that LLVM can combine their accesses. The
    /// elements of a group come from as many rounds of the block as necessary. The groups are smaller, down to a single
    /// element, if they would not divide the elements evenly.
    ///
    /// Two conditions limit the groups further:
    ///
    ///   - A group loads at most 64 words of 32 bits, because the values of all its elements can be live at once.
    ///     Without this limit, a sum of six quotients of `F64` elements needed more than the 255 registers of a thread
    ///     and spilled. The limit leaves registers for values of the kernel that stay live across the loop. It does not
    ///     count the intermediate values of a calculation, so it cannot rule out spills.
    ///   - An element whose calculation contains a loop is a group of its own. The loops of several elements would run
    ///     one after another and only increase the size of the code.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block to emit the loop into.
    ///   - `count`: Number of elements.
    ///   - `source`: Array that stands for the values that `load` returns. Its element type and its calculation
    ///     determine the size of the groups.
    ///   - `load`: Loads or computes the element at an index.
    ///   - `store`: Stores the value that `load` returned for an index.
    fn distributed_groups<Loaded>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        count: usize,
        source: &Buffer<'c, 't>,
        load: impl Fn(&Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<Loaded, Error>,
        store: impl Fn(&Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>, Loaded) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let threads = lowering.synchronization[0].roles().computation().len();

            let elements = if count.is_multiple_of(threads) { count / threads } else { 1 };
            let limit = source.loaded_words().map_or(1, |words| (64 / words.max(1)).clamp(1, 16));
            let group = 1 << elements.trailing_zeros().min(limit.ilog2());
            let bytes = ArrayAddressing::element_byte_width_for_data_type(source.r#type.data_type());
            let width = (8 / bytes).clamp(1, group);
            lowering.strided_rounds(body, count, threads, width, group / width, None, |lowering, body, indices| {
                let mut values = Vec::with_capacity(indices.len());
                for &index in indices {
                    values.push(load(lowering, body, index)?);
                }

                for (&index, value) in indices.iter().zip(values) {
                    store(lowering, body, index, value)?;
                }

                Ok(())
            })
        })
    }

    /// Emits a loop like [`Self::strided`] in which each iteration covers `rounds` rounds of `threads` threads with
    /// `width` neighboring elements per thread.
    ///
    /// The calling thread `t` passes the elements `width * t`, `width * t + 1` and so on of each round to `emit`, which
    /// can load all of them before it stores the first one. If an iteration covers more than one element, `count` must
    /// be a multiple of `width * rounds * threads`. With `share`, the calling block visits only the groups that belong
    /// to its index among several blocks.
    #[allow(clippy::too_many_arguments)]
    fn strided_rounds(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        count: usize,
        threads: usize,
        width: usize,
        rounds: usize,
        share: Option<(KernelValue<'c, 't>, usize)>,
        emit: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, &[KernelValue<'c, 't>]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let group = width * rounds * threads;
        let stride = self.index(block, group * share.map_or(1, |(_, blocks)| blocks))?;
        let mut first = self.thread;
        if width != 1 {
            let width = self.index(block, width)?;
            first = append(block, arith::muli(first, width, self.location)?)?;
        }

        if let Some((index, _)) = share {
            let size = self.index(block, group)?;
            let start = append(block, arith::muli(index, size, self.location)?)?;
            first = append(block, arith::addi(start, first, self.location)?)?;
        }

        self.strided(block, first, count, stride, |lowering, body, first| {
            let mut indices = vec![first; width * rounds];
            for (position, index) in indices.iter_mut().enumerate().skip(1) {
                let offset = lowering.index(body, position / width * width * threads + position % width)?;
                *index = append(body, arith::addi(first, offset, lowering.location)?)?;
            }

            emit(lowering, body, &indices)
        })
    }

    /// Assigns consecutive strips to a contiguous group of warps. Subtracting the first thread wraps for earlier warps,
    /// so a single unsigned comparison excludes all other threads. The caller publishes any writes after the warps
    /// rejoin.
    fn row_role(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        role: &RowRole,
        count: usize,
        emit: impl Fn(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let start = self.index(block, 32 * role.warps().start as usize)?;
        let stride = self.index(block, 32 * role.warps().len())?;
        let first = append(block, arith::subi(self.thread, start, self.location)?)?;
        let active =
            append(block, arith::cmpi(first, stride, IntegerComparisonPredicate::UnsignedLessThan, self.location)?)?;
        self.when_active(block, active, |lowering, block| {
            lowering.strided(block, first, count / role.columns(), stride, |lowering, block, strip| {
                let start = if role.columns() == 1 {
                    strip
                } else {
                    let width = lowering.index(block, role.columns())?;
                    append(block, arith::muli(strip, width, lowering.location)?)?
                };
                for column in 0..role.columns() {
                    let index = if column == 0 {
                        start
                    } else {
                        let offset = lowering.index(block, column)?;
                        append(block, arith::addi(start, offset, lowering.location)?)?
                    };
                    emit(lowering, block, index)?;
                }
                Ok(())
            })
        })
    }

    /// Emits a loop over the indices below `count` that starts at `first` and advances by `stride`. A thread whose
    /// first index is out of bounds skips the loop and still participates in any following collective.
    fn strided<F>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        first: KernelValue<'c, 't>,
        count: usize,
        stride: KernelValue<'c, 't>,
        function: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    {
        let upper = self.index(block, count)?;
        let mut body = self.mlir_context.block(&[(self.mlir_context.index_type().as_ref(), self.location)]);
        let index = body.argument(0)?.as_ref();
        function(self, &mut body, index)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(first, upper, stride, &[], false, body.try_into()?, self.location)?)?;
        Ok(())
    }

    /// Publishes completed writes with a [block barrier](Self::block_barrier). Paired blocks also meet at a
    /// [cluster barrier](Self::cluster_barrier) outside a [block-local pipeline](Plan::block_local_pipeline).
    fn barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.block_barrier(block)?;
        if !self.local_pipeline {
            self.cluster_barrier(block, self.cluster_order)?;
        }
        Ok(())
    }

    /// Ends a store with a [barrier](Self::barrier), unless the [next store](Plan::unjoined_stores) ends with one that
    /// covers both. The record of global accesses then rejects other accesses to the destination before that barrier.
    fn store_barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let store = self.event_instruction();
        if self.unjoined_stores.contains(&store) {
            self.global_accesses.get_mut().omit_join(store);
            return Ok(());
        }

        self.barrier(block)
    }

    /// Joins the same threads as [`Self::barrier`] but always with [`ClusterOrder::Global`]. Use this after a block has
    /// accessed the shared memory of the other one, which [`ClusterOrder::Shared`] does not cover.
    fn global_barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.block_barrier(block)?;
        self.cluster_barrier(block, ClusterOrder::Global)
    }

    /// Joins the threads of each block and then both blocks of a pair without ordering any memory accesses. Use this
    /// after a cluster release fence on newly initialized barriers or before the first allocation of tensor memory.
    /// Neither step transfers data to the other block, so the simulator rejects later copies that rely on this barrier
    /// for data. Independent pairs meet at an ordinary [pair barrier](Self::pair_barrier), since a native cluster wait
    /// would also wait for idle pairs.
    fn rendezvous(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.block_barrier(block)?;
        if self.pair_base.is_some() {
            self.cluster_barrier(block, self.cluster_order)?;
        } else if self.pair_rank.is_some() {
            self.whole_cluster_barrier(block, ClusterOrder::Nothing)?;
        }
        Ok(())
    }

    /// Synchronizes a fixed set of whole warps in one block. The aligned `nvvm.barrier` operation would require every
    /// thread in the block to execute the same instruction.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operation.
    ///   - `id`: Native barrier index, which must be below 16. Groups of warps that synchronize independently need
    ///     different indices.
    ///   - `threads`: Number of threads that must arrive, which must be a non-zero multiple of 32.
    fn warp_barrier(&self, block: &mut DetachedBlock<'c, 't>, id: usize, threads: usize) -> Result<(), Error> {
        debug_assert!(id < 16 && threads != 0 && threads.is_multiple_of(32));
        let id = self.integer(block, 32, id as u64)?;
        let threads = self.integer(block, 32, threads as u64)?;
        self.void_intrinsic(block, "llvm.nvvm.barrier.cta.sync.count", &[id, threads])
    }

    /// Emits a block barrier, which publishes completed shared memory writes before other threads read them. It does
    /// not order the accesses of the other block in a cluster. Use [`Self::barrier`] unless every later access of one
    /// block to the storage of the other one follows a cluster barrier of its own.
    ///
    /// The native barrier is always present in the output. The recorded event, which only the simulator reads, depends
    /// on the state of the emission.
    ///
    ///   | State                                                    | Recorded event                            |
    ///   | -------------------------------------------------------- | ----------------------------------------- |
    ///   | Single block without communication since the last barrier | None                                      |
    ///   | No outstanding copy groups                               | [`SynchronizationEvent::Barrier`]         |
    ///   | Outstanding copy groups                                  | [`SynchronizationEvent::PipelineBarrier`] |
    ///
    /// A block barrier does not complete a copy group. The last event therefore carries the number of outstanding
    /// groups ([`Self::copy_groups`] and [`Self::pipeline_groups`] together), whose destinations remain unavailable
    /// to all readers. A cluster waits for all of its explicit copies before the barrier instead.
    fn block_barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if self.pair_rank.is_some() && !self.copy_groups.is_empty() {
            // The peer observes shared storage only after a full local drain.
            self.wait_groups(block, 0)?;
        }

        self.record_copy_reads()?;

        // The simulator only needs a block barrier that orders new communication, so skip the event of any other one.
        // A cluster always records the event because a cluster barrier that follows needs both blocks to arrive.
        if self.pair_rank.is_some() || self.synchronization[0].needs_barrier() {
            let site = self.next_barrier;
            let remaining = self.copy_groups.len() + self.pipeline_groups;
            let event = if remaining == 0 {
                SynchronizationEvent::Barrier { site }
            } else {
                SynchronizationEvent::PipelineBarrier { site, remaining }
            };
            self.record_uniform_synchronization(event)?;
            self.next_barrier += 1;
        }

        if self.pair_rank.is_none() {
            self.global_accesses.get_mut().join();
        }

        self.record_store(StoreAction::Join);
        self.join_threads(block)
    }

    /// Emits a cluster barrier, which keeps both blocks at the same point of the program and publishes the completed
    /// writes that `order` covers. It emits nothing for a single block.
    ///
    /// A single pair uses native cluster arrival and wait. Larger clusters use [`Self::pair_barrier`] so that pairs
    /// can make progress independently. Both forms record one [`SynchronizationEvent::ClusterBarrier`].
    /// Writes of other threads in the same block need a block barrier first, which [`Self::barrier`] emits.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `order`: Memory whose accesses the barrier orders.
    fn cluster_barrier(&mut self, block: &mut DetachedBlock<'c, 't>, order: ClusterOrder) -> Result<(), Error> {
        if self.pair_rank.is_none() || self.stream.is_some() {
            return Ok(());
        }

        self.last_barrier = Some(if self.pair_base.is_none() {
            self.whole_cluster_barrier(block, order)?
        } else {
            self.record_cluster_barrier(order)?;
            self.pair_barrier(block, order)?
        });

        Ok(())
    }

    /// Returns whether the last cluster join ends this block. A join in a nested branch or loop does not qualify.
    fn ends_with_barrier(&self, block: &DetachedBlock<'c, 't>) -> Result<bool, Error> {
        let Some(barrier) = self.last_barrier else { return Ok(false) };
        Ok(barrier.parent_block()? == Some(block.as_ref()) && block.operations_after(&barrier)?.next().is_none())
    }

    /// Checks that both blocks reach the same site after their local barriers.
    fn record_cluster_barrier(&mut self, order: ClusterOrder) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::ClusterBarrier { site: self.next_barrier, order })?;
        self.global_accesses.get_mut().join();
        self.record_store(StoreAction::JoinPair);
        self.next_barrier += 1;
        Ok(())
    }

    /// Joins all physical blocks, including idle pairs. Only unconditional launch and grid operations may
    /// use this barrier when the cluster contains more than one pair.
    ///
    /// Every thread arrives. With [`ClusterOrder::Shared`], each of them therefore emits its own fence, which directly
    /// precedes the arrival and so also covers what the preceding block barrier joined.
    fn whole_cluster_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        order: ClusterOrder,
    ) -> Result<OperationRef<'c, 'c, 't>, Error> {
        self.record_cluster_barrier(order)?;
        if order == ClusterOrder::Shared {
            self.global_accesses.borrow_mut().weaken();
            self.fence_shared_release(block)?;
        }

        if order == ClusterOrder::Global {
            block.append_operation(nvvm::cluster_arrive(&[], &[], &[], false, self.location)?)?;
        } else {
            block.append_operation(nvvm::cluster_arrive_relaxed(&[], &[], &[], false, self.location)?)?;
        }

        Ok(block.append_operation(nvvm::cluster_wait(&[], &[], &[], false, self.location)?)?)
    }

    /// Records an event for a single thread, either in every block or only in the one that `cta_index` selects.
    ///
    /// Recording emits no code. The caller must append the matching native operation at the same point and restrict it
    /// to the same thread. A recorded event always has a source instruction, so this function panics if no instruction
    /// is being lowered.
    fn record_synchronization(
        &mut self,
        cta_index: Option<usize>,
        thread: u32,
        event: SynchronizationEvent,
    ) -> Result<(), Error> {
        if self.stream.is_some() {
            return Ok(());
        }

        self.record_copy_reads()?;

        let instruction = self.current_instruction.unwrap();
        for (index, plan) in self.synchronization.iter_mut().enumerate() {
            if cta_index.is_none_or(|cta| cta == index) {
                plan.record(thread, instruction, event.clone())?;
            }
        }
        Ok(())
    }

    /// Records the same event for every thread in every block. If the block specializes its warps, then only the
    /// computation threads take part in memory accesses.
    ///
    /// As in [`Self::record_synchronization`], the caller emits the native operation. Barriers of the launch and the
    /// epilogue have no source instruction.
    fn record_uniform_synchronization(&mut self, event: SynchronizationEvent) -> Result<(), Error> {
        if self.stream.is_some() {
            return Ok(());
        }

        self.record_copy_reads()?;

        let instruction = self.event_instruction();
        for plan in &mut self.synchronization {
            plan.record_uniform(instruction, event.clone())?;
        }
        Ok(())
    }

    /// Records an event for the first thread of each block. Unlike [`Self::record_synchronization`], this also works
    /// for steps of the launch itself, which have no source instruction. The caller emits the native operation.
    fn record_first_thread(&mut self, event: SynchronizationEvent) -> Result<(), Error> {
        self.record_leader(0, event)
    }

    /// Records a launch operation on the selected thread of each block.
    fn record_leader(&mut self, thread: u32, event: SynchronizationEvent) -> Result<(), Error> {
        if self.stream.is_some() {
            return Ok(());
        }

        self.record_copy_reads()?;

        let instruction = self.event_instruction();
        for plan in &mut self.synchronization {
            plan.record(thread, instruction, event.clone())?;
        }

        Ok(())
    }

    /// Records a step taken by both blocks on the leading lane of the issuing warp. It does nothing for a single block,
    /// while the blocks compute separate products and in the program of a [role](Self::stream).
    ///
    /// As in [`Self::record_synchronization`], the caller emits the native operations.
    fn record_pair_event(&mut self, event: SynchronizationEvent) -> Result<(), Error> {
        if self.pair_rank.is_none() {
            return Ok(());
        }

        let thread = match event {
            SynchronizationEvent::AllocateTensorColumns | SynchronizationEvent::DeallocateTensorColumns => {
                self.allocation_warp().map_or(0, |range| range.start as u32)
            }
            _ => 0,
        };

        self.record_leader(thread, event)
    }

    /// Returns the instruction that identifies an event in the simulator. Events of the launch itself have no source
    /// instruction and use a reserved region outside of the program.
    fn event_instruction(&self) -> InstructionId {
        self.current_instruction.unwrap_or_else(|| InstructionId::new(RegionId::new(usize::MAX), 0))
    }

    /// Records a native access to `buffer` if it lives in global memory or reads the destination of a copy.
    ///
    /// Every function that emits a native load or store of a [`Buffer`] must call this one at the same place, because
    /// the checks cannot notice an access that nobody recorded. [`Self::load`] and [`Self::store`] already do. An
    /// operation that evaluates its inputs through [`Self::load`] therefore needs nothing else, and an expression that
    /// its consumer evaluates later is recorded where the consumer loads it. A matrix instruction that reads a tile
    /// itself records a [`SynchronizationEvent::Access`] in its issuing thread instead.
    ///
    /// The functions that emit loads only borrow the lowering. This function therefore only notes the reads of copy
    /// destinations, and [`Self::record_copy_reads`] turns them into events.
    fn record_access(&self, buffer: &Buffer<'c, 't>, mode: ReferenceAccessMode) {
        if matches!(buffer.storage, Storage::Global(_)) {
            self.global_accesses.borrow_mut().record(buffer.owner, self.event_instruction(), mode);
        } else if mode == ReferenceAccessMode::Read && self.copy_destinations.contains(&buffer.owner) {
            let read = (self.event_instruction(), buffer.owner, buffer.r#type.clone());
            let mut reads = self.copy_reads.borrow_mut();
            if !reads.contains(&read) {
                reads.push(read);
            }
        }
    }

    /// Records the reads that [`Self::record_access`] has noted as events of every thread.
    ///
    /// The functions that record events call this one first, so that each read keeps its place between the preceding
    /// and the following event. Code that adds events to [`Self::synchronization`] directly must do the same. Each
    /// event covers the complete destination, even if the read selects a part of it, because the destination remains
    /// reserved as a whole until the wait.
    fn record_copy_reads(&mut self) -> Result<(), Error> {
        for (instruction, value, r#type) in self.copy_reads.take() {
            let axes = shape(&r#type)?.into_iter().map(|size| ArraySliceAxis::new(0, size, 1)).collect();
            let event = SynchronizationEvent::Access {
                value,
                transform: ArrayReferenceTransform::Slice { axes },
                mode: ReferenceAccessMode::Read,
            };

            for plan in &mut self.synchronization {
                plan.record_uniform(instruction, event.clone())?;
            }
        }

        Ok(())
    }

    /// Emits the sequential part of the grid inside one parallel program and lowers the entry region in its innermost
    /// loop.
    ///
    /// The function handles one axis and recurses for the next one, starting from `axis`. The launch body in
    /// [`module()`] has already decoded the coordinates of parallel axes. Each sequential axis with more than one step
    /// becomes a loop in source order, and its induction variable replaces the entry in `coordinates`. The coordinate
    /// of an axis with one step is zero. After the last axis, each kernel parameter becomes a window at the position
    /// that its mapping computes from the coordinates. The entry region receives these windows followed by all
    /// coordinates.
    ///
    /// ```text
    /// grid axes: [parallel 4, sequential 3, sequential 2]
    ///
    /// coordinates[0] = decoded by the launch
    /// for coordinates[1] in 0..3
    ///   for coordinates[2] in 0..2
    ///     windows = one per kernel parameter
    ///     entry region(windows..., coordinates[0], coordinates[1], coordinates[2])
    ///     block and cluster barriers, only for a cluster
    /// ```
    ///
    /// An ordinary program on a single pair, a bulk product store or a partitioned window store can supply
    /// the last two barriers when the entry region already ends with the same join.
    fn grid<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &Plan,
        globals: &[KernelValue<'c, 't>],
        coordinates: &mut [KernelValue<'c, 't>],
        axis: usize,
    ) -> Result<(), Error> {
        let call = kernel.definition().operation();
        if axis < coordinates.len() {
            if call.grid().axes()[axis].execution() == GridExecution::Parallel {
                return self.grid(block, kernel, plan, globals, coordinates, axis + 1);
            }

            // A loop with one step would hide that the block runs the entry region only once, for example from
            // `Self::tmem_relinquish`.
            let lower = self.index(block, 0)?;
            if plan.grid_extents[axis] == 1 {
                coordinates[axis] = lower;
                return self.grid(block, kernel, plan, globals, coordinates, axis + 1);
            }

            let upper = self.index(block, plan.grid_extents[axis])?;
            let step = self.index(block, 1)?;
            self.global_accesses.get_mut().repeat();
            let mut body = self.mlir_context.block(&[(self.mlir_context.index_type().as_ref(), self.location)]);
            coordinates[axis] = body.argument(0)?.as_ref();
            self.grid(&mut body, kernel, plan, globals, coordinates, axis + 1)?;
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#for(lower, upper, step, &[], false, body.try_into()?, self.location)?)?;
            return Ok(());
        }

        let mut inputs = Vec::new();
        for (index, (parameter, &buffer_index)) in call.parameters().iter().zip(&plan.buffer_indices).enumerate() {
            let starts = self.mapping(block, parameter.mapping(), coordinates)?;
            let root = self.reference(
                block,
                Buffer {
                    owner: ValueId::new(
                        kernel.definition().body().entry_region_ref().id(),
                        kernel.definition().body().input_ids()[index],
                    ),
                    storage: Storage::Global(globals[buffer_index]),
                    r#type: parameter.r#type().into_owned(),
                },
            )?;
            let mut window = self.window(block, &root, &starts, parameter.mapping().block_shape())?;

            // The start of the window is a runtime value, which hides the static selection. Restore it if the window
            // covers the whole parameter and the only grid point along each tiling axis is zero.
            if parameter.mapping().block_shape() == root.shape.as_slice()
                && parameter.mapping().tiling_axes().is_some_and(|axes| {
                    axes.iter().all(|axis| axis.is_none_or(|grid_axis| plan.grid_extents[grid_axis] == 1))
                })
            {
                window.static_transform = root.static_transform.clone();
            }
            inputs.push(Lowered::Reference(window));
        }

        // Each window now has its grid-dependent base. The offsets within it were proved at admission. A cache hint has
        // no shared destination or completion signal, so the other threads can enter the body immediately.
        if !plan.l2_prefetches.is_empty() {
            self.with_participants(block, Participants::PairLeader, |lowering, block| {
                for prefetch in &plan.l2_prefetches {
                    let source = inputs[prefetch.parameter].reference();
                    let width = source.buffer.r#type.data_type().bit_width() / 8;
                    let offset = lowering.index(block, prefetch.offset / width)?;
                    let start = append(block, arith::addi(source.offset, offset, lowering.location)?)?;
                    let pointer = lowering.element_pointer(block, source.buffer.memref(), start, width, 1)?;
                    let size = lowering.integer(block, 32, prefetch.bytes.into())?;
                    block.append_operation(nvvm::cp_async_bulk_prefetch(
                        &[pointer, size],
                        &[],
                        &[],
                        false,
                        lowering.location,
                    )?)?;
                }
                Ok(())
            })?;
        }

        inputs.extend(coordinates.iter().copied().map(Lowered::Dimension));

        // One join publishes the transaction barriers of all explicit copies and native transfers, wherever the program
        // issues them.
        let tokens = plan.tma_copies.iter().map(TmaCopyPlan::token);
        let mut barriers = tokens.map(|token| (token, self.storage[&token].memref())).collect::<Vec<_>>();
        for (&owner, transfer) in plan.transfers.loads() {
            barriers.push((owner, self.instruction_scratch[&transfer.instruction()][0]));
        }

        if !barriers.is_empty() {
            self.initialize_copies(block, &barriers)?;
        }

        self.region(block, plan, kernel.definition().body().entry_region_ref(), &inputs)?;

        // An ordinary write, a bulk product store or a partitioned window store can end with the required join.
        // A streamed product has no sequential grid axes. Its dynamic grid can join both blocks once, after reading the
        // claim, since the response and the product have separate storage. The roles of a stream only meet at its
        // signals.
        let joins_after_claim = plan.grid_claim.is_some() && plan.deferred_store.is_some();

        // A single partitioned program has private scratch and disjoint outputs. Neither block accesses the other
        // block's storage, and no later program reuses the scratch.
        if self.pair_rank.is_some() && !joins_after_claim && self.stream.is_none() && !plan.partitioned_copies {
            let ordinary = !plan.uses_tmem && self.pair_base.is_none() && matches!(plan.entry, EntrySchedule::Ordinary);
            let ordered = (ordinary || !plan.matrix.stores.is_empty() || plan.partitioned_store.is_some())
                && self.ends_with_barrier(block)?;
            if !ordered {
                self.barrier(block)?;
            }
        }

        // Every thread has waited for its copies. When the block exits here, their barriers die with shared
        // memory. Before reuse or a cluster exit, join the waiters before the first thread invalidates a barrier.
        if self.retire_copy_barriers && !self.completed_copies.is_empty() {
            if !self.ends_with_barrier(block)? {
                self.barrier(block)?;
            }
            self.retire_copies(block)?;
        }

        Ok(())
    }

    /// Creates a view of a whole allocation with row-major strides, in which every element is valid.
    fn reference(&self, block: &mut DetachedBlock<'c, 't>, buffer: Buffer<'c, 't>) -> Result<Reference<'c, 't>, Error> {
        let shape = shape(&buffer.r#type)?;

        // Empty arrays have no addressable elements. A suffix of their shape can exceed the native index range.
        let mut strides = vec![0; shape.len()];
        if !shape.contains(&0) {
            let mut stride = 1usize;
            for (slot, extent) in strides.iter_mut().zip(&shape).rev() {
                *slot = stride;
                // Admission bounds the full product for every non-empty shape.
                stride *= extent;
            }
        }

        let valid_extents = shape.iter().map(|extent| self.index(block, *extent)).collect::<Result<Vec<_>, _>>()?;

        Ok(Reference {
            static_transform: Some(ArrayReferenceTransform::Slice {
                axes: shape.iter().map(|extent| ArraySliceAxis::new(0, *extent, 1)).collect(),
            }),
            buffer,
            shape,
            offset: self.index(block, 0)?,
            strides,
            valid_extents,
            predicate: None,
        })
    }

    /// Selects a window of `shape` at `starts` from another view of the same rank, without accessing memory.
    ///
    /// The window can extend past the valid part of `source`. For each axis, the function computes the following
    /// values, where the inner minimum prevents an unsigned underflow when the window starts past the end.
    ///
    /// ```text
    /// offset += start × stride
    /// valid   = min(extent, source_valid - min(start, source_valid))
    /// ```
    ///
    /// The result has no static selection because the starts are runtime values. Refer to [`Reference`] for an example.
    fn window(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        starts: &[KernelValue<'c, 't>],
        shape: &[usize],
    ) -> Result<Reference<'c, 't>, Error> {
        let mut result = source.clone();
        result.static_transform = None;
        result.shape = shape.to_vec();
        for axis in 0..shape.len() {
            let stride = self.index(block, source.strides[axis])?;
            let offset = append(block, arith::muli(starts[axis], stride, self.location)?)?;
            result.offset = append(block, arith::addi(result.offset, offset, self.location)?)?;

            let clipped = append(block, arith::minui(starts[axis], source.valid_extents[axis], self.location)?)?;
            let remaining = append(block, arith::subi(source.valid_extents[axis], clipped, self.location)?)?;
            let extent = self.index(block, shape[axis])?;
            result.valid_extents[axis] = append(block, arith::minui(remaining, extent, self.location)?)?;
        }
        Ok(result)
    }

    /// Computes the flat offset of one view element in its allocation and a predicate that tells whether it is valid.
    ///
    /// The logical `index` counts the elements of the view in row-major order. The function recovers the coordinates
    /// from the last axis to the first, adds `coordinate × stride` to the offset for each one, and requires that each
    /// coordinate is less than the valid extent of its axis. The predicate also includes [`Reference::predicate`]. The
    /// function does not access memory. If the predicate is false, then the offset can be out of bounds and the caller
    /// must not use it.
    ///
    /// The following rows continue the example in [`Reference`], where the view has the offset 22, the shape `[2, 4]`,
    /// the strides `[6, 1]` and the valid extents `[1, 2]`.
    ///
    ///   | `index` | Coordinates | Offset            | Valid |
    ///   | ------- | ----------- | ----------------- | ----- |
    ///   | 1       | (0, 1)      | 22 + 0 × 6 + 1    | Yes   |
    ///   | 2       | (0, 2)      | 22 + 0 × 6 + 2    | No    |
    ///   | 5       | (1, 1)      | 22 + 1 × 6 + 1    | No    |
    fn address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let mut remaining = index;
        let mut offset = reference.offset;
        let mut valid = append(
            block,
            arith::constant(
                self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(1), 1),
                self.location,
            )?,
        )?;

        if let Some(predicate) = reference.predicate {
            valid = append(block, arith::andi(valid, predicate, self.location)?)?;
        }

        for axis in (0..reference.shape.len()).rev() {
            // An empty axis makes every access invalid. Keep the index calculation defined even on that path.
            let extent = self.index(block, reference.shape[axis].max(1))?;
            let coordinate = append(block, arith::remui(remaining, extent, self.location)?)?;
            remaining = append(block, arith::divui(remaining, extent, self.location)?)?;
            let in_bounds = append(
                block,
                arith::cmpi(
                    coordinate,
                    reference.valid_extents[axis],
                    IntegerComparisonPredicate::UnsignedLessThan,
                    self.location,
                )?,
            )?;
            valid = append(block, arith::andi(valid, in_bounds, self.location)?)?;

            let stride = self.index(block, reference.strides[axis])?;
            let contribution = append(block, arith::muli(coordinate, stride, self.location)?)?;
            offset = append(block, arith::addi(offset, contribution, self.location)?)?;
        }

        Ok((offset, valid))
    }

    /// Reads one element of a view if it is valid and selected by `mask`, and otherwise returns the element of `other`.
    ///
    /// The result is zero for an element that is not selected if `other` is `None`. A rank-0 `other` supplies the same
    /// value for all elements. The load is inside a branch, so masked elements and clipped tiles cannot issue
    /// speculative out-of-bounds accesses, including when the read is part of another operation.
    fn read_element(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        other: Option<&Buffer<'c, 't>>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let (offset, mut valid) = self.address(block, reference, index)?;

        if let Some(mask) = mask {
            let selected = self.load(block, mask, index)?;
            valid = append(block, arith::andi(valid, selected, self.location)?)?;
        }

        let mut selected = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let value = self.load(&mut selected, &reference.buffer, offset)?;
        selected.append_operation(scf::r#yield(&[value], self.location)?)?;

        let mut unselected = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let data_type = reference.buffer.r#type.data_type();
        let fallback = if let Some(other) = other {
            let other_index = if other.r#type.rank() == 0 { self.index(&mut unselected, 0)? } else { index };
            self.load(&mut unselected, other, other_index)?
        } else {
            self.literal(&mut unselected, data_type, 0)?
        };

        unselected.append_operation(scf::r#yield(&[fallback], self.location)?)?;

        append(
            block,
            scf::r#if(
                valid,
                &[element_type(self.mlir_context, data_type)?],
                selected.try_into()?,
                Some(unselected.try_into()?),
                self.location,
            )?,
        )
    }

    /// Reads a dynamically indexed `F16` or `BF16` matrix from global to shared memory with fewer dependent loads than
    /// [`Self::read`].
    ///
    /// Each thread issues up to eight loads before storing their results, so the loads within a batch can overlap.
    /// The element count per thread selects one of the following forms.
    ///
    ///   | Elements per Thread              | Form                                                             |
    ///   | -------------------------------- | ---------------------------------------------------------------- |
    ///   | 2 to 8                           | One scalar load per element                                      |
    ///   | 16 to 64, in multiples of 8      | One 16-byte vector load per group of 8 consecutive elements      |
    ///   | 128                              | Two batches of eight 16-byte vector loads                        |
    ///   | Any other count                  | [`Self::read`]                                                   |
    ///
    /// The vector form requires that every group lies in one aligned row, although the rows may have a larger physical
    /// stride. The function checks at runtime that the window is complete and aligned and otherwise branches to scalar
    /// reads. A block with specialized warps and any other type of array or storage also use [`Self::read`].
    fn read_matrix(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
        padding: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        let count = output.r#type.element_count()?.unwrap();
        let threads = self.synchronization[0].participants().get() as usize;
        if self.synchronization[0].roles().limits_computation()
            || !matches!(reference.buffer.storage, Storage::Global(_))
            || !matches!(output.storage, Storage::Shared(_))
            || reference.shape.len() != 2
            || !matches!(output.r#type.data_type(), DataType::F16 | DataType::BF16)
            || !count.is_multiple_of(threads)
        {
            return self.read(block, reference, output, padding, None);
        }

        let elements = count / threads;
        if (2..=8).contains(&elements) {
            let mut values = Vec::with_capacity(elements);
            for offset in (0..count).step_by(threads) {
                let offset = self.index(block, offset)?;
                let index = append(block, arith::addi(self.thread, offset, self.location)?)?;
                values.push((index, self.read_element(block, reference, index, padding, None)?));
            }

            for (index, value) in values {
                self.store(block, output, index, value)?;
            }
            return self.barrier(block);
        }

        if !elements.is_multiple_of(8)
            || !matches!(elements, 16..=64 | 128)
            || !reference.shape[1].is_multiple_of(8)
            || !reference.strides[0].is_multiple_of(8)
            || reference.strides[1] != 1
        {
            return self.read(block, reference, output, padding, None);
        }

        // The valid elements of a view form a prefix on each axis, so the view is complete if its last element is
        // valid. This check also accounts for axes removed by indexing. The global allocation and the shared
        // destination both start on 16-byte boundaries, so an offset that is a multiple of eight elements is aligned.
        let last = self.index(block, count - 1)?;
        let (_, complete) = self.address(block, reference, last)?;
        let width = self.index(block, 8)?;
        let remainder = append(block, arith::remui(reference.offset, width, self.location)?)?;
        let zero = self.index(block, 0)?;
        let aligned = append(block, arith::cmpi(remainder, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
        let wide = append(block, arith::andi(complete, aligned, self.location)?)?;

        let mut selected = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);

        // With a 256 × 64 tile and 128 threads, each thread transfers 16 vectors. Store the first eight before loading
        // the next eight so the wider tile does not double the number of live values.
        let vectors = elements / 8;
        let mut values = Vec::with_capacity(vectors.min(8));
        for first in (0..vectors).step_by(8) {
            for group in first..(first + 8).min(vectors) {
                let offset = self.index(&mut selected, group * threads * 8)?;
                let index = self.row_major_index(&mut selected, self.thread, width, offset)?;
                let (source, _) = self.address(&mut selected, reference, index)?;
                values.push((index, self.load_global_vector(&mut selected, reference, source, 4)?));
            }

            for (index, value) in values.drain(..) {
                let pointer = self.element_pointer(&mut selected, output.memref(), index, 2, 3)?;
                selected.append_operation(llvm::store(value, pointer, Some(16), false, self.location)?)?;
            }
        }

        selected.append_operation(scf::r#yield(&[], self.location)?)?;

        let mut fallback = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        self.read_elements(&mut fallback, reference, output, padding, None)?;
        fallback.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#if(
            wide,
            &[],
            selected.try_into()?,
            Some(fallback.try_into()?),
            self.location,
        )?)?;
        self.barrier(block)
    }

    /// Reads a view into `output` and publishes it with a block barrier. Elements that are not valid or not selected by
    /// `mask` come from `other`, as in [`Self::read_element`].
    fn read(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
        other: Option<&Buffer<'c, 't>>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        self.read_elements(block, reference, output, other, mask)?;
        self.barrier(block)
    }

    /// Distributes the scalar reads of [`Self::read`] without a barrier. The caller publishes the results after all
    /// paths rejoin.
    fn read_elements(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
        other: Option<&Buffer<'c, 't>>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        let count = output.r#type.element_count()?.unwrap();
        self.distributed_groups(
            block,
            count,
            output,
            |lowering, body, index| lowering.read_element(body, reference, index, other, mask),
            |lowering, body, index, value| lowering.store(body, output, index, value),
        )
    }

    /// Computes the [address](Self::address) of an element to write or update.
    ///
    /// Both blocks of a pair run the same program, so the predicate restricts a global write to the first block.
    /// Writes to shared memory have no such restriction because each block owns its local storage.
    fn write_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let (offset, mut valid) = self.address(block, reference, index)?;
        if let Some(leader) = self.leader(block, reference)? {
            valid = append(block, arith::andi(valid, leader, self.location)?)?;
        }

        Ok((offset, valid))
    }

    /// Returns whether this block is the first one of its pair if the view selects from global memory, which only that
    /// block writes. Returns `None` if every block writes.
    fn leader(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
    ) -> Result<Option<KernelValue<'c, 't>>, Error> {
        let Some(rank) = self.pair_rank.filter(|_| matches!(reference.buffer.storage, Storage::Global(_))) else {
            return Ok(None);
        };

        let zero = self.index(block, 0)?;
        append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, self.location)?).map(Some)
    }

    /// Writes the elements of `input` that are valid in the view and selected by `mask`, followed by a
    /// [barrier](Self::store_barrier).
    ///
    /// Each element belongs to a single thread in the program. An atomic `update` allows other programs to contribute
    /// to the same destination.
    fn write(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        input: &Buffer<'c, 't>,
        mask: Option<&Buffer<'c, 't>>,
        update: Option<AtomicUpdate>,
        role: Option<&RowRole>,
    ) -> Result<(), Error> {
        let count = input.r#type.element_count()?.unwrap();
        if role.is_none() && update.is_none() && mask.is_none() {
            // The first block of a pair and the predicate of the view select all elements or none. Checking them once
            // keeps the other block from evaluating the input.
            let mut window = reference.clone();
            let selected = match (window.predicate.take(), self.leader(block, reference)?) {
                (Some(predicate), Some(leader)) => Some(append(block, arith::andi(predicate, leader, self.location)?)?),
                (predicate, leader) => predicate.or(leader),
            };

            let emit = |lowering: &mut Self, body: &mut DetachedBlock<'c, 't>| {
                lowering.distributed_groups(
                    body,
                    count,
                    input,
                    |lowering, body, index| lowering.load(body, input, index),
                    |lowering, body, index, value| {
                        let (offset, valid) = lowering.address(body, &window, index)?;
                        lowering.when(body, valid, |body| lowering.store(body, &window.buffer, offset, value))
                    },
                )
            };

            match selected {
                Some(selected) => self.when_active(block, selected, emit)?,
                None => emit(self, block)?,
            }

            return self.store_barrier(block);
        }

        let emit = |lowering: &mut Self, body: &mut DetachedBlock<'c, 't>, index| {
            lowering.write_element(body, reference, input, index, mask, update)
        };
        if let Some(role) = role {
            self.row_role(block, role, count, emit)?;
        } else {
            self.distributed(block, count, emit)?;
        }

        self.store_barrier(block)
    }

    /// Writes one half of a complete window per block. A partitioned copy has already selected that half in the source,
    /// so `local` starts its shared reads at zero. Assigning disjoint indices to the two blocks lets both write to
    /// global memory without the leader check in [`Self::write_address`].
    fn write_partition(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        input: &Buffer<'c, 't>,
        local: bool,
    ) -> Result<(), Error> {
        let count = input.r#type.element_count()?.unwrap() / 2;
        let half = self.index(block, count)?;
        let start = append(block, arith::muli(self.pair_rank.unwrap(), half, self.location)?)?;

        self.distributed_groups(
            block,
            count,
            input,
            |lowering, body, index| {
                let output = append(body, arith::addi(start, index, lowering.location)?)?;
                Ok((output, lowering.load(body, input, if local { index } else { output })?))
            },
            |lowering, body, _, (index, value)| {
                let (offset, valid) = lowering.address(body, reference, index)?;
                lowering.when(body, valid, |body| lowering.store(body, &reference.buffer, offset, value))
            },
        )?;

        if local { Ok(()) } else { self.store_barrier(block) }
    }

    /// Loads both expressions before either write, so their common inputs can stay in registers.
    fn write_pair(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        stores: [(&Reference<'c, 't>, &Buffer<'c, 't>); 2],
    ) -> Result<(), Error> {
        let count = stores[0].1.r#type.element_count()?.unwrap();
        self.distributed(block, count, |lowering, body, index| {
            let left = lowering.load(body, stores[0].1, index)?;
            let right = lowering.load(body, stores[1].1, index)?;
            for ((destination, _), value) in stores.into_iter().zip([left, right]) {
                let (offset, valid) = lowering.write_address(body, destination, index)?;
                lowering.when(body, valid, |body| lowering.store(body, &destination.buffer, offset, value))?;
            }
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Writes one selected element. Both an assigned warp and the entire block use the same bounds and mask.
    fn write_element(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        input: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
        mask: Option<&Buffer<'c, 't>>,
        update: Option<AtomicUpdate>,
    ) -> Result<(), Error> {
        let (offset, mut valid) = self.write_address(block, reference, index)?;
        if let Some(mask) = mask {
            let selected = self.load(block, mask, index)?;
            valid = append(block, arith::andi(valid, selected, self.location)?)?;
        }

        self.when(block, valid, |body| {
            let value = self.load(body, input, index)?;
            if let Some(update) = update {
                self.atomic_update(body, &reference.buffer, offset, value, update)
            } else {
                self.store(body, &reference.buffer, offset, value)
            }
        })
    }

    /// Records one event in the program's contiguous window of unsigned 64-bit words. The barriers bracket the
    /// timestamp and append so that all threads observe the marker at the same point in the program. Outstanding
    /// asynchronous copies still require their own waits.
    ///
    /// ```text
    /// word     0      1      2      3      4
    ///      ┌───────┬─────┬───────┬─────┬───────┐
    ///      │ count │ id₀ │ time₀ │ id₁ │ time₁ │   capacity = 2, overflow = 3
    ///      └───────┴─────┴───────┴─────┴───────┘
    /// ```
    fn trace_event(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        id: u32,
    ) -> Result<(), Error> {
        self.barrier(block)?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let last = lowering.index(body, window.shape[0] - 1)?;
            let (_, complete) = lowering.address(body, window, last)?;
            lowering.when(body, complete, |body| {
                let location = lowering.location;
                let word = lowering.mlir_context.signless_integer_type(64).as_ref();
                let time = lowering.inline_assembly(body, "mov.u64 $0, %globaltimer;", "=l,~{memory}", &[], word)?;
                let count = lowering.load(body, &window.buffer, window.offset)?;
                let capacity = lowering.integer(body, 64, (window.shape[0] / 2) as u64)?;
                let less = IntegerComparisonPredicate::UnsignedLessThan;
                let room = append(body, arith::cmpi(count, capacity, less, location)?)?;
                lowering.when(body, room, |body| {
                    let index =
                        append(body, arith::index_castui(count, lowering.mlir_context.index_type(), location)?)?;
                    let one = lowering.index(body, 1)?;
                    let two = lowering.index(body, 2)?;
                    let base = lowering.row_major_index(body, index, two, window.offset)?;
                    let event = append(body, arith::addi(base, one, location)?)?;
                    let timestamp = append(body, arith::addi(base, two, location)?)?;
                    let id = lowering.integer(body, 64, u64::from(id))?;
                    lowering.store(body, &window.buffer, event, id)?;
                    lowering.store(body, &window.buffer, timestamp, time)
                })?;

                // Clamp before incrementing so even an entering count of `u64::MAX` records sticky overflow.
                let count = append(body, arith::minui(count, capacity, location)?)?;
                let one = lowering.integer(body, 64, 1)?;
                let next = append(body, arith::addi(count, one, location)?)?;
                lowering.store(body, &window.buffer, window.offset, next)
            })
        })?;

        self.barrier(block)
    }

    /// Broadcasts `update` and adds it to the valid elements of the view, followed by a block barrier.
    ///
    /// Each thread owns its elements for the entire read, addition and write. Concurrent updates from other programs
    /// require an atomic operation.
    fn add_update(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        update: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let update_shape = shape(&update.r#type)?;
        let data_type = reference.buffer.r#type.data_type();
        self.distributed(block, element_count(&reference.shape), |lowering, body, index| {
            let (offset, valid) = lowering.write_address(body, reference, index)?;

            let mut selected = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);

            // Unit and missing leading update axes broadcast, as they do for the elementwise array operations.
            let source = if update_shape == reference.shape {
                index
            } else {
                let coordinates = lowering.coordinates(&mut selected, index, &reference.shape)?;
                let leading = reference.shape.len() - update_shape.len();
                let mut source_coordinates = Vec::with_capacity(update_shape.len());
                for (axis, extent) in update_shape.iter().enumerate() {
                    source_coordinates.push(if *extent == 1 {
                        lowering.index(&mut selected, 0)?
                    } else {
                        coordinates[leading + axis]
                    });
                }
                lowering.flat_index(&mut selected, &source_coordinates, &update_shape)?
            };

            let current = lowering.load(&mut selected, &reference.buffer, offset)?;
            let addend = lowering.load(&mut selected, update, source)?;
            let sum = lowering.add(&mut selected, data_type, current, addend)?;

            lowering.store(&mut selected, &reference.buffer, offset, sum)?;
            selected.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#if(valid, &[], selected.try_into()?, None, lowering.location)?)?;

            Ok(())
        })?;

        self.barrier(block)
    }

    /// Stores the validity of every element of a view into a Boolean output, without accessing the view. This is the
    /// predicate that [`Self::read`] and [`Self::write`] check before accessing that element.
    fn window_mask(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        self.distributed(block, output.r#type.element_count()?.unwrap(), |lowering, body, index| {
            let (_, valid) = lowering.address(body, reference, index)?;
            lowering.store(body, output, index, valid)
        })?;
        self.barrier(block)
    }

    /// Copies a complete array into `destination`, evaluating any deferred source. When `publish` is false,
    /// the caller must publish all independent copies with one block barrier.
    ///
    /// Nothing is emitted if both already share the same buffer, which is the case for a sum that overwrote its own
    /// loop input.
    fn copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Buffer<'c, 't>,
        destination: &Buffer<'c, 't>,
        publish: bool,
    ) -> Result<(), Error> {
        if matches!(source.storage, Storage::Shared(_)) && source.memref() == destination.memref() {
            return Ok(());
        }

        let count = destination.r#type.element_count()?.unwrap();
        self.distributed_groups(
            block,
            count,
            source,
            |lowering, body, index| lowering.load(body, source, index),
            |lowering, body, index, value| lowering.store(body, destination, index, value),
        )?;

        if publish { self.barrier(block) } else { Ok(()) }
    }

    /// Emits one region of the kernel into `block` and returns its outputs. This is the main walk of the emission.
    ///
    /// The function keeps one [`Lowered`] value per atom and proceeds in the following order.
    ///
    ///   1. It binds the inputs and materializes the constants with [`Self::region_values`].
    ///   2. It lowers each instruction in source order with [`Self::instruction`], which preserves the order of
    ///      reference effects. Errors receive the provenance of the instruction.
    ///   3. If the plan has a product pipeline, a register pipeline, dual products or fragments, then step 2 only covers
    ///      their setup instructions. The specialized schedule emits everything else, including all stores, so the
    ///      region returns no outputs.
    ///
    /// Nested regions of conditions and loops recurse through [`Self::condition`] and [`Self::while_loop`].
    fn region<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[Lowered<'c, 't>],
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let mut values = self.region_values(block, plan, region, inputs)?;

        // Constants of a nested region are attributed to the condition or loop that owns it, which is still the current
        // instruction at this point. Restore it after each instruction, because the owner then copies the outputs.
        let mut independent = None;
        let mut skip = false;
        for (index, instruction) in region.instructions().iter().enumerate() {
            // The first instruction of a pair emits both operations.
            if skip {
                skip = false;
                continue;
            }

            match &plan.entry {
                EntrySchedule::Ordinary => {}
                EntrySchedule::Packed(_) => continue,
                EntrySchedule::Pipeline(products) if !products.setup(index) => continue,
                EntrySchedule::Registers(products) if !products.setup(index) => continue,
                EntrySchedule::Dual(products) if !products.setup(index) => continue,
                EntrySchedule::Fragments(products) if !products.setup(index) => continue,
                EntrySchedule::Pipeline(_)
                | EntrySchedule::Registers(_)
                | EntrySchedule::Dual(_)
                | EntrySchedule::Fragments(_) => {}
            }
            let id = InstructionId::new(region.id(), index);
            if plan.leads_product_ring(id) || self.skips_instruction(plan, region, id, &mut values) {
                continue;
            }
            if plan.choices.launch_store() == Some(id) {
                self.void_intrinsic(block, "llvm.nvvm.griddepcontrol.launch.dependents", &[])?;
            }
            let parent = self.current_instruction.replace(id);
            let result = if let Some(&groups) = plan.wgmma_pairs.get(&id) {
                skip = true;
                self.wgmma_pair(block, plan, region, index, &mut values, groups)
            } else if plan.pointwise_stores == Some(id) {
                skip = true;
                let store = |index: usize| {
                    let inputs = region.instructions()[index].inputs();
                    (
                        values[inputs[0].index()].as_ref().unwrap().reference(),
                        values[inputs[1].index()].as_ref().unwrap().array(),
                    )
                };
                self.write_pair(block, [store(index), store(index + 1)])
            } else if let Some(transfers) = self.bulk_store_pair(plan, id, region.instructions(), &values) {
                skip = true;
                self.bulk_store(block, &transfers)
            } else if let Some((destination, tiles)) = self.tmem_store_pair(plan, id, region.instructions(), &values) {
                skip = true;
                self.tmem_store_slices(block, destination, tiles)
            } else {
                self.instruction(block, plan, region, index, &mut values, &mut independent)
            };
            self.current_instruction = parent;
            result.map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }

        debug_assert!(independent.is_none());

        match &plan.entry {
            EntrySchedule::Ordinary => {
                // The issuing threads of a stream only have the outputs that a loop forwards, and its counter is
                // unused.
                if self.keeps_invariants(plan, region, &values) || self.issues_stream() {
                    return Ok(Vec::new());
                }
                return Ok(region.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect());
            }
            EntrySchedule::Packed(packed) => {
                let store = InstructionId::new(region.id(), region.instructions().len() - 1);
                let [source, destination] = packed.references();
                let source = values[source.index()].as_ref().unwrap().reference();
                let destination = values[destination.index()].as_ref().unwrap().reference();
                let scratch = self.instruction_scratch[&store][0];
                self.store_permutation(block, packed, source, destination, scratch)?;
            }
            EntrySchedule::Pipeline(products) => self.product_pipeline(block, products, region, &values)?,
            EntrySchedule::Registers(products) => self.register_pipeline(block, products, region, &values)?,
            EntrySchedule::Dual(products) => products.emit(self, block, region, &values)?,
            EntrySchedule::Fragments(products) => self.fragment_pipeline(block, plan, products, region, &values)?,
        }

        Ok(Vec::new())
    }

    /// Returns the values of a region that exist before its first instruction, indexed by atom.
    ///
    /// The function first binds the inputs. In a loop body whose copies run ahead, it also loads forwarded scalars into
    /// registers. It then materializes the constants. Scalars and dimensions stay in registers.
    fn region_values<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[Lowered<'c, 't>],
    ) -> Result<Vec<Option<Lowered<'c, 't>>>, Error> {
        let mut values = vec![None; region.atoms().len()];
        let invariants = plan.loads_invariants(region.id());
        for (position, (&id, input)) in region.input_ids().iter().zip(inputs).enumerate() {
            // A scalar that the body forwards unchanged is an invariant of the loop. Load it into a register here. No
            // barrier needs to follow, because the pipeline keeps the slot of the invariant until its final drain, even
            // for a loop that executes zero times.
            values[id.index()] = Some(
                if invariants
                    && region.output_ids()[position] == id
                    && let Lowered::Array(input) = input
                    && input.r#type.rank() == 0
                    && input.uniform_scalar().is_none()
                {
                    let zero = self.index(block, 0)?;
                    let value = self.load(block, input, zero)?;
                    let storage = Storage::View(Rc::new(ScalarView::Uniform(value)));
                    Lowered::Array(Buffer { storage, ..input.clone() })
                } else {
                    input.clone()
                },
            );
        }

        for (index, atom) in region.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                values[index] = Some(match value {
                    ArrayIrValue::Dimension(value) => Lowered::Dimension(self.index(block, value.extent())?),
                    ArrayIrValue::Array(value) if value.r#type().rank() == 0 => {
                        let bits = arrays::element_bits(value.storage_bytes());
                        let scalar = self.literal(block, value.r#type().data_type(), bits)?;
                        Lowered::Array(Buffer {
                            owner: ValueId::new(region.id(), AtomId::new(index)),
                            storage: Storage::View(Rc::new(ScalarView::Uniform(scalar))),
                            r#type: value.r#type().into_owned(),
                        })
                    }
                    ArrayIrValue::Array(_) if plan.pairs_products() || self.omits_arrays() => continue,
                    ArrayIrValue::Array(value) => {
                        let buffer = self.storage[&ValueId::new(region.id(), AtomId::new(index))].clone();
                        self.array(
                            block,
                            &ArrayOperation::Constant(ConstantOperation::new(value.clone())),
                            &[],
                            &buffer,
                        )?;
                        self.barrier(block)?;
                        Lowered::Array(buffer)
                    }
                    ArrayIrValue::Reference(_) => {
                        return Err(Error::Unsupported {
                            operation: "constant",
                            reason: "a captured reference must be passed as a kernel parameter".to_owned(),
                        });
                    }
                });
            }
        }

        Ok(values)
    }

    /// Emits one instruction and binds its outputs in `values`.
    ///
    /// This function resolves everything that the plan decided about the instruction and leaves the code generation to
    /// the function for the operation. It proceeds in the following order.
    ///
    ///   1. A resident scaled sum can consume the instruction, in which case nothing else happens.
    ///   2. Outstanding copy groups are drained before nested regions, native operations and compiler-managed products.
    ///   3. Each reference input with an access path is replaced by the view that it selects, and the dynamic indices
    ///      of the path are removed from the inputs.
    ///   4. Each output is assigned a buffer. The first match wins among the window of a direct kernel parameter, the
    ///      loop input that a sum overwrites, and the planned shared storage. An output without any of them becomes a
    ///      [`Storage::View`].
    ///   5. The operation is dispatched according to the following table.
    ///
    ///   | Operation                                | Emitted by                                                    |
    ///   | ---------------------------------------- | ------------------------------------------------------------- |
    ///   | Compiler-managed product                 | [`Self::product`]                                             |
    ///   | Array operation with a buffer            | [`Self::warp_matmul`], [`Self::wgmma`] or [`Self::array`]     |
    ///   | Array operation without a buffer         | Nothing, or registers for a scalar that all threads share     |
    ///   | Reference and tile access                | [`Self::read`], [`Self::write`] and their specialized forms   |
    ///   | Asynchronous copy and wait               | [`Self::issue_copy`] and [`Self::wait`]                       |
    ///   | Condition and loop                       | [`Self::condition`] and [`Self::while_loop`]                  |
    ///   | Explicit tensor memory operation         | The `tmem_*` functions                                        |
    ///   | Quantization or `NVFP4` product          | [`Self::quantization`] or [`Self::nvfp4`]                     |
    ///
    /// Instructions that a neighbor already covers (e.g., the addition of an accumulating product or a prefetched tile
    /// load) emit nothing and only bind the buffer that holds their result. `independent` passes a deferred
    /// [`IndependentArray`] from one instruction to the next.
    fn instruction<'o, Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'o, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_index: usize,
        values: &mut [Option<Lowered<'c, 't>>],
        independent: &mut Option<IndependentArray<'o, 'c, 't>>,
    ) -> Result<(), Error> {
        let instruction = &region.instructions()[instruction_index];
        if let [atom] = instruction.outputs() {
            let owner = ValueId::new(region.id(), *atom);
            if plan.transfers.rows().contains(&owner) {
                // The only user gathers these rows directly into its output.
                return Ok(());
            }
            if let Some(transfer) = plan.transfers.loads().get(&owner) {
                let output = self.storage[&owner].clone();
                let source = values[region.input_ids()[transfer.parameter()].index()].as_ref().unwrap();
                self.transfer(block, transfer, &source.reference().buffer, values, &output)?;
                values[atom.index()] = Some(Lowered::Array(output));
                return Ok(());
            }
        }

        if let Some(sum) = plan.matrix.placement.scaled_sum()
            && self.scaled_sum_instruction(block, sum, instruction, values)?
        {
            return Ok(());
        }

        let mut inputs = instruction.inputs().iter().map(|id| values[id.index()].clone().unwrap()).collect::<Vec<_>>();
        let operation = instruction.operation();
        let id = self.current_instruction.unwrap();

        // A partial wait cannot be moved into a nested path. Drain before any region that some threads might not enter
        // and before any native operation with its own synchronization protocol.
        if !self.copy_groups.is_empty()
            && (!instruction.regions().is_empty()
                || matches!(operation, KernelOperation::Extension(_))
                || plan.matrix.placement.contains(id))
        {
            // The plan only prefetches a pair of matrix inputs if the wait of the preceding product follows them. Drain
            // the copies here and skip the block barrier, because the one in that wait publishes the snapshots together
            // with the completed matrix work.
            let prefetch = self.copy_groups.iter().all(|(owner, _)| plan.matrix.prefetches.contains(owner));
            self.wait_groups(block, 0)?;
            if !prefetch {
                self.barrier(block)?;
            }
        }

        // Resolve each access path before lowering the memory operation. Dynamic bindings are trailing inputs.
        // Replace the base reference with its view and remove those bindings before dispatch.
        let mut has_reference_access = false;
        for (input_index, descriptor) in
            validated_reference_access_descriptors(operation, instruction.inputs().len())?.iter().enumerate()
        {
            if let Some(descriptor) = descriptor {
                has_reference_access = true;

                // References to tensor memory have an empty path and no ordinary view. An asynchronous copy resolves
                // the selection of its source separately to preserve the physical rank.
                if descriptor.transforms().is_empty() || matches!(operation, KernelOperation::AsyncCopy(_)) {
                    continue;
                }
                inputs[input_index] = Lowered::Reference(self.apply_transforms(
                    block,
                    inputs[input_index].reference(),
                    descriptor.transforms(),
                    &inputs[descriptor.bindings()],
                )?);
            }
        }

        if has_reference_access && !matches!(operation, KernelOperation::AsyncCopy(_)) {
            inputs.truncate(operation.base_input_count());
        }

        // A tensor memory slice selects columns of an allocation, leaving the original value intact for release.
        // Resolve its trailing selectors now so the native operation sees only its ordinary inputs.
        let native = if let KernelOperation::Extension(extension) = operation {
            let native = extension.operation();
            if let GpuOperation::Tmem(access) = native
                && access.is_sliced()
            {
                self.tmem_inputs(block, &plan.matrix, access, &mut inputs, |input| {
                    allocations::tmem_index(region, instruction.inputs()[input], None)
                })?;
            }
            Some(native)
        } else {
            None
        };

        let output_ids = instruction.outputs().iter().map(|atom| ValueId::new(region.id(), *atom)).collect::<Vec<_>>();
        let output_buffers = output_ids
            .iter()
            .map(|id| {
                if let Some(input) = plan.matrix.direct.get(id) {
                    Some(values[input.index()].as_ref().unwrap().reference().buffer.clone())
                } else if let Some(input) = plan.accumulator(*id) {
                    Some(values[input.index()].as_ref().unwrap().array().clone())
                } else {
                    self.storage.get(plan.matrix.slots.get(id).unwrap_or(id)).cloned()
                }
            })
            .collect::<Vec<_>>();

        let output = output_buffers.first().and_then(Option::as_ref);

        // Bind an output without an allocation to a register or a deferred expression.
        let view = |position: usize, expression| {
            let r#type = region.atoms()[instruction.outputs()[position].index()].r#type();
            let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };

            // With channel groups, the sum holds only the columns of its own group. A conversion or normalization at
            // the store must keep that shape instead of the logical one.
            let r#type = if plan.channel_groups.is_some() && validation::store_view(region, instruction) {
                inputs[0].array().r#type.clone().with_data_type(r#type.data_type())
            } else if plan.channel_groups.is_some()
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(transpose))) =
                    operation
                && inputs[0].array().r#type.shape() != validation::array_type(region, instruction.inputs()[0]).shape()
            {
                let shape = shape(&inputs[0].array().r#type).unwrap();
                let axes = transpose.permutation().normalize(2).unwrap();
                ArrayType::new_static(r#type.data_type(), [shape[axes[0]], shape[axes[1]]])
            } else {
                r#type.clone()
            };

            Lowered::Array(Buffer { owner: output_ids[position], storage: Storage::View(Rc::new(expression)), r#type })
        };

        // Find the window that a matrix instruction reads. In order of preference, this is the original tile behind the
        // right-hand side input, the window of a kernel parameter, or the array itself.
        let mut matrix_input = |index: usize| {
            if index == 1
                && let Some(layout) = plan.matrix.tiles.get(&id)
            {
                return self.reference(block, self.storage[&layout.source()].clone());
            }

            let id = ValueId::new(region.id(), instruction.inputs()[index]);
            match plan.matrix.direct.get(&id) {
                Some(input) => Ok(values[input.index()].as_ref().unwrap().reference().clone()),
                None => self.matrix_reference(block, &inputs[index]),
            }
        };

        // Resolve the read-only columns that a direct matrix store combines with its rows.
        let store_operations = || {
            plan.matrix
                .store_operations
                .get(&output_ids[0])
                .into_iter()
                .flatten()
                .map(|operation| operation.map_column(|input| values[input.index()].as_ref().unwrap().reference()))
                .collect::<Vec<_>>()
        };

        let role = plan.choices.rows().get(&id);
        let results = match operation {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
            | KernelOperation::Extension(_)
                if plan.matrix.placement.contains(id) =>
            {
                let left = matrix_input(0)?;
                let right = matrix_input(1)?;
                let scales = if inputs.len() == 4 { Some([matrix_input(2)?, matrix_input(3)?]) } else { None };
                let destination =
                    if let Some(sum) = plan.matrix.placement.scaled_sum().and_then(|sum| sum.destination(id, values)) {
                        sum
                    } else {
                        let array = match plan.matrix.direct.get(&output_ids[0]) {
                            Some(input) => values[input.index()].as_ref().unwrap().reference().clone(),
                            None => {
                                let buffer = match plan.matrix.placement.accumulator(id) {
                                    Some(input) => values[input.index()].as_ref().unwrap().array(),
                                    None => output.unwrap(),
                                };
                                self.reference(block, buffer.clone())?
                            }
                        };
                        ProductOutput::Array(array, store_operations())
                    };
                vec![self.product(block, &plan.matrix, [left, right], scales, destination, independent.take())?]
            }
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Add(_)
                | ArrayOperation::Mul(_)
                | ArrayOperation::ConvertElementType(_)
                | ArrayOperation::Broadcast(_),
            )) if plan.matrix.direct.contains_key(&output_ids[0]) => {
                // The tensor memory load applies the arithmetic, final conversion and mask to each vector.
                vec![Lowered::Array(output.unwrap().clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_)))
                if instruction_index > 0
                    && plan
                        .matrix
                        .placement
                        .accumulator(InstructionId::new(region.id(), instruction_index - 1))
                        .is_some() =>
            {
                // The preceding product wrote directly into this sum's exclusive loop carry.
                vec![Lowered::Array(output.unwrap().clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant)))
                if constant.value().r#type().rank() == 0 =>
            {
                let value = constant.value();
                let bits = arrays::element_bits(value.storage_bytes());
                vec![view(0, ScalarView::Uniform(self.literal(block, value.r#type().data_type(), bits)?))]
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation))
                if let Some(role) = role.filter(|role| role.publishes()) =>
            {
                let output = output.unwrap();
                let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                let count = element_count(&shape(&output.r#type)?);
                self.row_role(block, role, count, |lowering, body, index| {
                    let value = lowering.view_element(body, operation, &arrays, &output.r#type, index)?;
                    lowering.store(body, output, index, value)
                })?;

                // Between a commit and its wait, the wait itself publishes the shared result.
                if !validation::overlaps_tensor_memory(region.instructions(), instruction_index) {
                    self.barrier(block)?;
                }

                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) if output.is_none() => {
                let inputs = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                let r#type = region.atoms()[instruction.outputs()[0].index()].r#type();
                let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                let threads = self.synchronization[0].participants().get();
                if let ArrayOperation::Reduce(reduction) = operation
                    && let Some(count) = arrays::warp_extremum_width(threads, &inputs[0].r#type, reduction)
                {
                    let result = self.warp_extremum(block, &inputs[0], reduction.kind(), count)?;

                    // The result is in registers, so nothing else keeps the shared input alive. Wait until all threads
                    // have read the input before later code can overwrite it. If the reduction overlaps tensor memory
                    // work, then the wait for that work has the barrier.
                    if !validation::overlaps_tensor_memory(region.instructions(), instruction_index) {
                        self.barrier(block)?;
                    }
                    vec![view(0, ScalarView::Uniform(result))]
                } else if r#type.rank() == 0 && inputs.iter().all(|input| input.uniform_scalar().is_some()) {
                    let zero = self.index(block, 0)?;
                    let scalar = self.view_element(block, operation, &inputs, r#type, zero)?;
                    vec![view(0, ScalarView::Uniform(scalar))]
                } else {
                    vec![view(0, ScalarView::Array { operation: operation.clone(), inputs })]
                }
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                let output = output.unwrap();
                let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                let publish = !plan.unjoined_arrays.as_ref().is_some_and(|arrays| arrays.contains(&id));
                if plan.channel_groups.is_some() && matches!(operation, ArrayOperation::Zero(_)) {
                    let zero = ArrayOperation::Zero(ZeroOperation::new(output.r#type.clone()));
                    self.array(block, &zero, &[], output)?;
                    self.barrier(block)?;
                } else if plan.matrix.warp
                    && let ArrayOperation::Dot(operation) = operation
                {
                    self.warp_matmul(block, &arrays, mma::matrix_axes(operation).unwrap(), None, output)?;
                    if publish {
                        self.barrier(block)?;
                    }
                } else if plan.matrix.warp
                    && matches!(operation, ArrayOperation::Add(_))
                    && let Some((product, axes, sum)) = Buffer::accumulated_product(&arrays)
                {
                    self.warp_matmul(block, product, axes, Some(sum), output)?;
                    if publish {
                        self.barrier(block)?;
                    }
                } else if self.instruction_scratch.contains_key(&self.current_instruction.unwrap()) {
                    let scales = if let ArrayOperation::ScaledDot(operation) = operation {
                        [
                            operation.has_lhs_scale().then(|| &arrays[2]),
                            operation.has_rhs_scale().then(|| &arrays[2 + usize::from(operation.has_lhs_scale())]),
                        ]
                    } else {
                        [None, None]
                    };
                    self.wgmma(block, plan, &arrays[..2], None, output, scales)?;
                } else if independent.is_none()
                    && self.storage.contains_key(&output_ids[0])
                    && plan.matrix.placement.can_overlap(region, instruction_index)
                {
                    *independent = Some(IndependentArray { operation, inputs: arrays, output: output.clone() });
                } else {
                    self.array(block, operation, &arrays, output)?;
                    if publish && !validation::overlaps_tensor_memory(region.instructions(), instruction_index) {
                        self.barrier(block)?;
                    }
                }
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Concatenate(concat)) => {
                let output = output.unwrap();
                let (_, arrays) = inputs.split_last().unwrap();
                let arrays = arrays.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                self.array(block, &ArrayOperation::Concatenate(concat.clone().into()), &arrays, output)?;
                self.barrier(block)?;
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                let dimensions = inputs.iter().map(Lowered::dimension).collect::<Vec<_>>();
                vec![Lowered::Dimension(self.dimension(block, operation, &dimensions)?)]
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                let extent = inputs[0].array().r#type.shape().dimensions()[operation.axis()].value().unwrap();
                vec![Lowered::Dimension(self.index(block, extent)?)]
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                vec![Lowered::Dimension(self.dimension_from_scalar(block, operation, inputs[0].array())?)]
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                let integer = self.mlir_context.signless_integer_type(64);
                let value = append(block, arith::index_cast(inputs[0].dimension(), integer, self.location)?)?;
                vec![view(0, ScalarView::Uniform(value))]
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) if let Some(role) = role => {
                let reference = inputs[0].reference();
                let output = output.unwrap();
                let count = output.r#type.element_count()?.unwrap();
                self.row_role(block, role, count, |lowering, body, index| {
                    let value = lowering.read_element(body, reference, index, None, None)?;
                    lowering.store(body, output, index, value)
                })?;
                self.barrier(block)?;
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) if output.is_none() => {
                let window = inputs[0].reference().clone();
                if plan.scalar_loads.contains(&output_ids[0]) {
                    let zero = self.index(block, 0)?;
                    let index = self.read_element(block, &window, zero, None, None)?;
                    vec![view(0, ScalarView::Uniform(index))]
                } else {
                    vec![view(0, ScalarView::Tile { window, padding: None })]
                }
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_) | ArrayIrOperation::ReferenceFreeze(_)) => {
                let output = output.unwrap();
                if let Some(&owner) = plan.matrix.multicast_scales.get(&output_ids[0]) {
                    let source = self.copy_source(block, inputs[0].reference(), &[], &[])?;
                    let destination = self.reference(block, output.clone())?;
                    let token = self.issue_copy(block, &source, &destination, owner, Some(CopyRole::Scales))?;
                    self.wait(block, token)?;
                    self.block_barrier(block)?;
                    self.retire_copies(block)?;
                    self.barrier(block)?;
                } else if plan.matrix.uses_cells(output_ids[0]) {
                    // The accumulator allocation stages all four immutable operands together.
                } else if plan.matrix.prefetches.contains(&output_ids[0]) {
                    let source = self.copy_source(block, inputs[0].reference(), &[], &[])?;
                    let destination = self.reference(block, output.clone())?;
                    self.issue_copy(
                        block,
                        &source,
                        &destination,
                        output_ids[0],
                        Some(CopyRole::Matrix(plan.producers)),
                    )?;
                } else if instruction.inputs().len() > inputs.len() {
                    // Resolving a dynamic view removed the trailing index bindings from the inputs.
                    self.read_matrix(block, inputs[0].reference(), output, None)?;
                } else if !plan.matrix.direct.contains_key(&output_ids[0]) {
                    self.read(block, inputs[0].reference(), output, None, None)?;
                }
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                if let Some(first) = self.first_channel {
                    let input = inputs[1].array();
                    let destination = inputs[0].reference();
                    let zero = self.index(block, 0)?;
                    let dimensions = shape(&input.r#type)?;
                    let window = if dimensions == destination.shape {
                        // All channel groups compute the same value for an output with its full shape (e.g., row
                        // statistics). Only the first group may write it.
                        let mut window = destination.clone();
                        window.predicate = Some(append(
                            block,
                            arith::cmpi(first, zero, IntegerComparisonPredicate::Equal, self.location)?,
                        )?);
                        window
                    } else {
                        self.window(block, destination, &[zero, first], &dimensions)?
                    };
                    self.write(block, &window, input, None, None, role)?;
                } else if plan.partitioned_store == Some(id) {
                    self.write_partition(block, inputs[0].reference(), inputs[1].array(), plan.partitioned_copies)?;
                } else if let Some(&store) = plan.bulk_stores.get(&id)
                    && matches!(inputs[1].array().storage, Storage::Shared(_))
                {
                    self.bulk_store(block, &[(inputs[1].array(), inputs[0].reference(), store)])?;
                } else if !plan.matrix.direct.contains_key(&ValueId::new(region.id(), instruction.inputs()[1])) {
                    self.write(block, inputs[0].reference(), inputs[1].array(), None, None, role)?;
                }
                vec![]
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) | KernelOperation::MaskedSwap(_) => {
                let mask = inputs.get(2).map(Lowered::array);
                let old = output_buffers[0].as_ref();
                if let Some(old) = old {
                    self.read(block, inputs[0].reference(), old, inputs.get(3).map(Lowered::array), mask)?;
                }
                self.write(block, inputs[0].reference(), inputs[1].array(), mask, None, role)?;
                old.cloned().map(Lowered::Array).into_iter().collect()
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)) => {
                self.add_update(block, inputs[0].reference(), inputs[1].array())?;
                vec![]
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(_)) => {
                let destination = inputs[0].reference();
                let issuer =
                    role.map_or(Participants::PairLeader, |role| Participants::Thread(32 * role.warps().start));
                self.with_participants(block, issuer, |lowering, body| {
                    let zero = lowering.index(body, 0)?;
                    let update = lowering.load(body, inputs[1].array(), zero)?;
                    lowering.atomic_update(body, &destination.buffer, destination.offset, update, AtomicUpdate::Add)
                })?;
                self.barrier(block)?;
                vec![]
            }
            KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                let output = output.unwrap();
                self.compare_dimensions(
                    block,
                    inputs[0].dimension(),
                    operation.direction(),
                    inputs[1].dimension(),
                    output,
                )?;
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                self.condition(block, plan, region, instruction, &inputs, output_buffers)?
            }
            KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                // Preserve the physical offset and row stride of each borrowed matrix window.
                for (&input, value) in instruction.inputs().iter().zip(&mut inputs) {
                    if let Some(parameter) = plan.matrix.direct.get(&ValueId::new(region.id(), input)) {
                        *value = values[parameter.index()].clone().unwrap();
                    }
                }
                self.while_loop(block, plan, region, instruction_index, inputs, &output_buffers)?
            }
            KernelOperation::Scratch(_) => vec![Lowered::Reference(self.reference(block, output.unwrap().clone())?)],
            KernelOperation::TileLoad(_)
                if plan.pipeline_loads.get(&InstructionId::new(region.id(), instruction_index))
                    == Some(&LoopLoad::Prefetched) =>
            {
                vec![Lowered::Array(output.unwrap().clone())]
            }
            KernelOperation::TileLoad(operation) => {
                let rank = operation.block_shape().len();
                let mut starts = inputs[1..rank + 1].iter().map(Lowered::dimension).collect::<Vec<_>>();
                let padding = inputs[rank + 1].array();
                if let Some(output) = output {
                    let dimensions = shape(&output.r#type)?;
                    if let Some((_, width)) = plan.channel_groups
                        && dimensions != operation.block_shape()
                    {
                        self.shift_channels(block, &mut starts, dimensions[1] / width)?;
                    }
                    let window = self.window(block, inputs[0].reference(), &starts, &dimensions)?;
                    let dynamic = instruction.inputs().len() > inputs.len()
                        || instruction.inputs()[1..rank + 1]
                            .iter()
                            .any(|id| !matches!(region.atoms()[id.index()], Atom::Constant(_)));
                    if dynamic {
                        self.read_matrix(block, &window, output, Some(padding))?;
                    } else {
                        self.read(block, &window, output, Some(padding), None)?;
                    }
                    vec![Lowered::Array(output.clone())]
                } else {
                    let window = self.window(block, inputs[0].reference(), &starts, operation.block_shape())?;
                    if plan.stages_matrix(id) {
                        vec![Lowered::Reference(window)]
                    } else if plan.scalar_loads.contains(&output_ids[0]) {
                        let zero = self.index(block, 0)?;
                        let entry = self.read_element(block, &window, zero, Some(padding), None)?;
                        vec![view(0, ScalarView::Uniform(entry))]
                    } else {
                        vec![view(0, ScalarView::Tile { window, padding: Some(padding.clone()) })]
                    }
                }
            }
            KernelOperation::TileStore(operation) => {
                let rank = operation.block_shape().len();
                let mut starts = inputs[1..rank + 1].iter().map(Lowered::dimension).collect::<Vec<_>>();
                let input = inputs[rank + 1].array();
                let dimensions = shape(&input.r#type)?;
                if plan.channel_groups.is_some() && dimensions != operation.block_shape() {
                    self.shift_channels(block, &mut starts, 1)?;
                }

                let window = self.window(block, inputs[0].reference(), &starts, &dimensions)?;
                if let Some(&store) = plan.bulk_stores.get(&id)
                    && matches!(input.storage, Storage::Shared(_))
                {
                    self.bulk_store(block, &[(input, &window, store)])?;
                } else {
                    let update = if operation.is_reduction() {
                        Some(AtomicUpdate::ReduceSum)
                    } else {
                        operation.is_atomic().then_some(AtomicUpdate::Add)
                    };
                    self.write(block, &window, input, None, update, role)?;
                }

                vec![]
            }
            KernelOperation::AsyncCopy(operation) => {
                // The transaction barriers are ready since the start of the program. However, all threads must first
                // finish with the previous contents of a destination that an earlier operation uses. The destination is
                // the allocation itself, so an operation that reaches it through a view has to follow one that names it.
                let destination = instruction.inputs()[1];
                if self.tma_descriptors.contains_key(&(output_ids[0], TmaWindow::Whole))
                    && region.instructions()[..instruction_index].iter().any(|row| row.inputs().contains(&destination))
                {
                    self.fence_async_shared(block)?;
                    self.barrier(block)?;
                }

                let source =
                    self.copy_source(block, inputs[0].reference(), operation.source_transforms(), &inputs[2..])?;
                let role = if plan.partitioned_copies {
                    Some(CopyRole::Partitioned)
                } else {
                    plan.transfer_threads(id).map(CopyRole::Threads)
                };

                let token = self.issue_copy(block, &source, inputs[1].reference(), output_ids[0], role)?;
                vec![Lowered::Token(token)]
            }
            KernelOperation::Wait(_) => {
                let Lowered::Token(token) = &inputs[0] else { unreachable!() };
                self.wait(block, *token)?;
                vec![]
            }
            KernelOperation::MaskedLoad(_) => {
                let output = output.unwrap();
                self.read(block, inputs[0].reference(), output, Some(inputs[2].array()), Some(inputs[1].array()))?;
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::MaskedStore(_) => {
                if !plan.matrix.direct.contains_key(&ValueId::new(region.id(), instruction.inputs()[1])) {
                    self.write(block, inputs[0].reference(), inputs[1].array(), Some(inputs[2].array()), None, role)?;
                }
                vec![]
            }
            KernelOperation::WindowMask(mask) => {
                // Computing validity has no memory effect, so the access descriptors leave the view intact.
                let Lowered::Reference(reference) = &inputs[0] else {
                    return Err(Error::Unsupported {
                        operation: instruction.operation().name(),
                        reason: "window masks require an ordinary memory reference".to_owned(),
                    });
                };
                let view = self.apply_transforms(block, reference, mask.transforms(), &inputs[1..])?;
                let output = output.unwrap();
                self.window_mask(block, &view, output)?;
                vec![Lowered::Array(output.clone())]
            }
            KernelOperation::Extension(_) => match native.unwrap() {
                GpuOperation::Tmem(access) => match access.operation() {
                    TmemOperation::Allocate { .. } | TmemOperation::AllocateInput { .. }
                        if let Some(allocation) = self.launch_tmem.get(&output_ids[0]) =>
                    {
                        let view = if self.deferred_store.is_some() {
                            self.store_accumulator(block, false)?
                        } else {
                            allocation.clone()
                        };
                        vec![Lowered::Tmem(view)]
                    }
                    TmemOperation::Allocate { .. }
                    | TmemOperation::AllocateInput { .. }
                    | TmemOperation::AllocateScales { .. }
                    | TmemOperation::AllocateSparseMetadata { .. } => {
                        let scales = if let TmemOperation::AllocateScales { rows, blocks, data_type } =
                            access.operation()
                        {
                            let signs = (data_type == DataType::F8E4M3FN).then(|| Buffer {
                                owner: output_ids[0],
                                storage: Storage::Shared(self.instruction_scratch[&id][0]),
                                r#type: ArrayType::new_static(DataType::U8, [usize::from(rows), usize::from(blocks)]),
                            });
                            Some((plan.matrix.scale_copy(output_ids[0]), signs))
                        } else {
                            None
                        };

                        if let Some(pair) = &plan.matrix.cell_pair
                            && pair.allocation == output_ids[0]
                        {
                            for operands in pair.operands {
                                for (parameter, snapshot) in operands {
                                    let input = values[parameter.index()].as_ref().unwrap().reference();
                                    let source = self.copy_source(block, input, &[], &[])?;
                                    let target = self.reference(block, self.storage[&snapshot].clone())?;
                                    self.stage_cell_input(block, &source, &target, plan.producers)?;
                                }
                                self.commit_copy_group(block, operands[0].1)?;
                            }
                            self.prefetched_product = Some(pair.first_issue);
                        }

                        vec![Lowered::Tmem(self.tmem_allocate_explicit(
                            block,
                            access.operation(),
                            output_ids[0],
                            plan.matrix.columns[&output_ids[0]],
                            output.unwrap().memref(),
                            scales,
                        )?)]
                    }
                    TmemOperation::CopyScales => {
                        let Lowered::Tmem(destination) = &inputs[1] else { unreachable!() };
                        let source = self.reference(block, inputs[0].array().clone())?;
                        vec![Lowered::TmemToken(self.tmem_scale_copy(
                            block,
                            &source,
                            destination,
                            output_ids[0],
                            output.unwrap().memref(),
                            self.instruction_scratch[&id][0],
                            plan.matrix.scale_copy(ValueId::new(region.id(), instruction.inputs()[1])),
                        )?)]
                    }
                    TmemOperation::Copy | TmemOperation::CopySparseMetadata => {
                        let Lowered::Tmem(destination) = &inputs[1] else { unreachable!() };
                        let source = matrix_input(0)?;
                        vec![Lowered::TmemToken(self.tmem_copy(
                            block,
                            &source,
                            destination,
                            output_ids[0],
                            output.unwrap().memref(),
                            self.instruction_scratch[&id][0],
                        )?)]
                    }
                    TmemOperation::Mma { accumulate, .. }
                    | TmemOperation::MmaSparse { accumulate, .. }
                    | TmemOperation::MmaSparseBlockScaled { accumulate }
                    | TmemOperation::MmaBlockScaled { accumulate, .. }
                    | TmemOperation::MmaNvfp4 { accumulate, .. } => {
                        let operation = access.operation();
                        let index = operation.destination_index();
                        let Lowered::Tmem(destination) = &inputs[index] else { unreachable!() };
                        let metadata = if operation.sparse() {
                            let Lowered::Tmem(metadata) = &inputs[index - 1] else { unreachable!() };
                            Some(metadata)
                        } else {
                            None
                        };
                        let scales = if operation.block_scaled() {
                            let (Lowered::Tmem(left), Lowered::Tmem(right)) = (&inputs[2], &inputs[3]) else {
                                unreachable!()
                            };
                            Some(([left.clone(), right.clone()], right.scale_shape().unwrap()))
                        } else {
                            None
                        };
                        let transport = plan.matrix.transports.get(&id).copied().unwrap_or(id);
                        let left =
                            if operation.left_in_tmem() { &inputs[0] } else { &Lowered::Reference(matrix_input(0)?) };
                        let right = matrix_input(1)?;

                        // A predicate in shared memory needs a block barrier before the issuing thread takes over.
                        let accumulate = match accumulate {
                            Accumulation::Constant(value) => Accumulate::Constant(value),
                            Accumulation::Runtime => {
                                Accumulate::Runtime(self.read_scalar(block, inputs[index + 1].array())?)
                            }
                        };
                        let transport = Transport::new(transport)
                            .with_cells(plan.matrix.uses_cells(right.buffer.owner))
                            .with_tile(plan.matrix.tiles.get(&id).copied())
                            .with_transfers(plan.matrix.transfers.get(&transport).copied());
                        vec![Lowered::TmemToken(self.tmem_mma(
                            block,
                            left,
                            &right,
                            destination,
                            output_ids[0],
                            output.unwrap().memref(),
                            transport,
                            accumulate,
                            scales.as_ref().map(|(scales, shape)| (scales, *shape)),
                            metadata,
                            plan.matrix.joint_products.contains(&output_ids[0]),
                        )?)]
                    }
                    TmemOperation::Commit | TmemOperation::Wait
                        if plan.matrix.joint_products.contains(&ValueId::new(region.id(), instruction.inputs()[0])) =>
                    {
                        // The second product of the joint pair commits and waits for both.
                        Vec::new()
                    }
                    TmemOperation::Commit => {
                        let Lowered::TmemToken(token) = &inputs[0] else { unreachable!() };
                        self.tmem_commit(block, token, Participants::TensorIssuer)?;
                        Vec::new()
                    }
                    TmemOperation::Wait => {
                        let Lowered::TmemToken(token) = &inputs[0] else { unreachable!() };
                        if plan.waits_in_every_thread(region, instruction_index) {
                            self.tmem_wait_in_every_thread(block, token)?;
                        } else {
                            self.tmem_wait(block, token, plan.choices.barrier_tests())?;
                        }
                        Vec::new()
                    }
                    TmemOperation::Load
                        if plan.matrix.holds_scales(
                            ValueId::new(region.id(), instruction.inputs()[0]),
                            output.unwrap().r#type.data_type(),
                        ) =>
                    {
                        let output = output.unwrap();
                        let Lowered::Tmem(source) = &inputs[0] else { unreachable!() };
                        let layout = plan.matrix.scale_copy(ValueId::new(region.id(), instruction.inputs()[0]));
                        self.tmem_load_scales(block, source, output, layout)?;
                        vec![Lowered::Array(output.clone())]
                    }
                    TmemOperation::Load | TmemOperation::LoadReduce { .. } => {
                        let output = output.unwrap();
                        let Lowered::Tmem(source) = &inputs[0] else { unreachable!() };
                        let source = &self.stream_accumulator(block, plan, source)?;
                        let (destination, mask, widened) = match plan.matrix.direct.get(&output_ids[0]) {
                            Some(input) => {
                                let window = values[input.index()].as_ref().unwrap().reference();
                                match plan.matrix.store_windows.get(&output_ids[0]) {
                                    Some(StoreWindow::Slice(slice)) => {
                                        (self.apply_transform(block, window, slice, &[])?, None, None)
                                    }
                                    Some(StoreWindow::Masked(mask)) => {
                                        (window.clone(), Some(values[mask.index()].as_ref().unwrap().array()), None)
                                    }
                                    Some(StoreWindow::Widened(second)) => (
                                        window.clone(),
                                        None,
                                        Some(values[second.index()].as_ref().unwrap().reference()),
                                    ),
                                    None => (window.clone(), None, None),
                                }
                            }
                            None => (self.reference(block, output.clone())?, None, None),
                        };
                        let reduction = match access.operation() {
                            TmemOperation::LoadReduce { kind, absolute } => {
                                Some((kind, absolute, output_buffers[1].as_ref().unwrap()))
                            }
                            _ => None,
                        };
                        if plan.deferred_store == Some(id) {
                            // Check the logical read at the program's store. The physical read uses the other half
                            // of the allocation in the next iteration or the drain.
                            self.record_tmem_load(source)?;
                            self.record_store(StoreAction::Defer);
                            self.deferred_store.as_mut().unwrap().offset = destination.offset;
                        } else if let Some(&slab) = plan.matrix.stores.get(&id) {
                            let (owner, _) = plan.matrix.stores.first_key_value().unwrap();
                            let slots = self.instruction_scratch[owner][0];
                            self.store_product(block, slab, slots, source, &destination, &store_operations())?;
                        } else {
                            self.tmem_load(
                                block,
                                source,
                                (&destination, widened),
                                &store_operations(),
                                mask,
                                reduction,
                            )?;

                            // Every thread waited for this result. The barrier of the load has now joined them.
                            if let Some(index) = instruction_index.checked_sub(1)
                                && let wait = &region.instructions()[index]
                                && tmem_operation(wait) == Some(TmemOperation::Wait)
                                && plan.waits_in_every_thread(region, index)
                            {
                                let token = values[wait.inputs()[0].index()].as_ref().unwrap();
                                let Lowered::TmemToken(token) = token else { unreachable!() };
                                self.tmem_retire(block, token)?;
                            }
                        }
                        self.release_stream_accumulator(block)?;
                        self.cluster_gather_rows(block, &destination.buffer)?;
                        if let Some((_, _, reduced)) = reduction {
                            self.cluster_gather_rows(block, reduced)?;
                        }
                        output_buffers.into_iter().map(|buffer| Lowered::Array(buffer.unwrap())).collect()
                    }
                    TmemOperation::Store => {
                        let Lowered::Tmem(destination) = &inputs[1] else { unreachable!() };
                        let source = matrix_input(0)?;
                        self.tmem_store(block, &source, destination)?;
                        self.barrier(block)?;
                        Vec::new()
                    }
                    TmemOperation::Release => {
                        let Lowered::Tmem(source) = &inputs[0] else { unreachable!() };
                        if !self.launch_tmem.contains_key(&source.owner()) {
                            self.tmem_release(block, source)?;
                        }
                        Vec::new()
                    }
                },
                GpuOperation::Quantization(operation) => {
                    self.quantization(block, operation, &inputs, &output_buffers)?
                }
                GpuOperation::Trace { id } => {
                    self.trace_event(block, inputs[0].reference(), id)?;
                    vec![]
                }
                GpuOperation::Atomic(operation) => {
                    let destination = inputs[0].reference();
                    let input = inputs[1].array();
                    if plan.paired_atomics.contains(&id) {
                        self.atomic_pairs(block, destination, input, operation)?;
                    } else {
                        self.write(block, destination, input, None, Some(AtomicUpdate::Elementwise(operation)), role)?;
                    }
                    vec![]
                }
                GpuOperation::BlockScaledMatmul => unreachable!(),
                GpuOperation::Native(native) => {
                    let output = output.unwrap();
                    let count = element_count(&shape(&output.r#type)?);
                    self.distributed(block, count, |lowering, body, index| {
                        let mut registers = Vec::with_capacity(inputs.len() + native.calls().len());
                        for input in &inputs {
                            registers.push(lowering.load(body, input.array(), index)?);
                        }

                        let result = registers[0].r#type()?;
                        let mut arguments = Vec::new();
                        for call in native.calls() {
                            arguments.clear();
                            arguments.extend(call.inputs().iter().map(|&input| registers[input]));
                            registers.push(lowering.intrinsic(body, call.name(), &arguments, result)?);
                        }

                        lowering.store(body, output, index, *registers.last().unwrap())
                    })?;
                    self.barrier(block)?;
                    vec![Lowered::Array(output.clone())]
                }
                GpuOperation::Swizzle { bytes, inverse } => {
                    let input = inputs[0].array();
                    let output = output.unwrap();
                    let dimensions = shape(&output.r#type)?;
                    let width = self.index(block, dimensions[1])?;
                    let element_bytes = output.r#type.data_type().bit_width() / 8;
                    self.distributed(block, element_count(&dimensions), |lowering, body, index| {
                        let row = append(body, arith::divui(index, width, lowering.location)?)?;
                        let column = append(body, arith::remui(index, width, lowering.location)?)?;
                        let packed = lowering.swizzled_index(
                            body,
                            row,
                            column,
                            dimensions[1],
                            element_bytes,
                            usize::from(bytes),
                        )?;
                        let (from, to) = if inverse { (packed, index) } else { (index, packed) };
                        let value = lowering.load(body, input, from)?;
                        lowering.store(body, output, to, value)
                    })?;
                    self.barrier(block)?;
                    vec![Lowered::Array(output.clone())]
                }
                GpuOperation::WarpMma => {
                    let output = output.unwrap();
                    let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                    self.warp_matmul(block, &arrays, [1, 0], None, output)?;
                    self.barrier(block)?;
                    vec![Lowered::Array(output.clone())]
                }
                GpuOperation::Wgmma { accumulate } => {
                    let output = output.unwrap();
                    let accumulator = accumulate.then(|| inputs[0].array());
                    let matrices = &inputs[usize::from(accumulate)..];
                    let arrays = [matrices[0].array().clone(), matrices[1].array().clone()];
                    self.wgmma(block, plan, &arrays, accumulator, output, [None, None])?;
                    vec![Lowered::Array(output.clone())]
                }
                native @ (GpuOperation::Nvfp4 { tensor_scale } | GpuOperation::Nvfp4Sparse { tensor_scale }) => {
                    let output = output.unwrap();
                    let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                    let metadata = matches!(native, GpuOperation::Nvfp4Sparse { .. }).then(|| &arrays[5]);
                    self.nvfp4(block, &arrays, output, tensor_scale, metadata)?;
                    vec![Lowered::Array(output.clone())]
                }
                #[cfg(feature = "xla")]
                GpuOperation::Exchange(exchange) => {
                    let received = &instruction.inputs()[exchange.publish_count()..];
                    self.peer_exchange(block, plan, region.input_ids(), received, values)?;
                    vec![]
                }
                #[cfg(not(feature = "xla"))]
                GpuOperation::Exchange(_) => unreachable!("the plan admits exchange points only with a protocol"),
            },
            operation => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "operation has no baseline GPU lowering".to_owned(),
                });
            }
        };

        for (id, result) in instruction.outputs().iter().zip(results) {
            values[id.index()] = Some(result);
        }
        Ok(())
    }

    /// Returns a scalar in a register of every thread, which control flow needs so that all threads take the same path.
    ///
    /// If the scalar is in shared memory, then a block barrier follows the load. No thread can then reach a branch,
    /// loop backedge or sequential grid step that reuses the slot before all threads have read it.
    fn read_scalar(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if let Some(value) = input.uniform_scalar() {
            return Ok(value);
        }

        let zero = self.index(block, 0)?;
        let value = self.load(block, input, zero)?;
        if matches!(input.storage, Storage::Shared(_)) {
            self.barrier(block)?;
        }

        Ok(value)
    }

    /// Emits a condition as an `scf.if` that every thread evaluates with the same predicate.
    ///
    /// The first region of the instruction is the branch for a true predicate and the second one is the branch for a
    /// false predicate. The SSA results of a branch are not visible after it, so each branch copies its results into
    /// the shared buffers of the outputs and publishes them there. Every output therefore needs an allocation.
    fn condition<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction: &Instruction<KernelOperation<Extension>>,
        inputs: &[Lowered<'c, 't>],
        output_buffers: Vec<Option<Buffer<'c, 't>>>,
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let predicate = self.read_scalar(block, inputs[0].array())?;

        // Both branches record their events in sequence, so the simulator checks both.
        let mut branches = Vec::new();
        for id in instruction.regions() {
            let mut branch = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let results = self.region(&mut branch, plan, region.with_id(*id)?, &inputs[1..])?;

            // With fresh allocations the destinations are distinct from each other and all branch inputs.
            let together = plan.unjoined_arrays.is_some();

            for (result, destination) in results.iter().zip(&output_buffers) {
                self.copy(&mut branch, result.array(), destination.as_ref().unwrap(), !together)?;
            }

            if together && !results.is_empty() {
                self.barrier(&mut branch)?;
            }

            branch.append_operation(scf::r#yield(&[], self.location)?)?;
            branches.push(branch.try_into()?);
        }

        let otherwise = branches.pop().unwrap();
        let selected = branches.pop().unwrap();

        block.append_operation(scf::r#if(predicate, &[], selected, Some(otherwise), self.location)?)?;

        Ok(output_buffers.into_iter().map(|buffer| Lowered::Array(buffer.unwrap())).collect())
    }

    /// Emits a loop and returns its outputs, which are the buffers of its carries.
    ///
    /// The carries live in fixed shared buffers instead of loop-carried SSA values. The function first copies the
    /// initial values into the output buffers, and each iteration then updates those buffers in place through
    /// [`Self::loop_body`]. Matrix products that keep their sum in tensor memory load it before the loop and store it
    /// after the loop, even if the loop executes zero times.
    ///
    /// A loop in [`Plan::counted_loops`] becomes an `scf.for` over its proven range. The induction variable stays in
    /// a register and the source predicate is not evaluated. A runtime start or an invariant runtime limit can
    /// shorten the range. Any other loop becomes an `scf.while` that evaluates the source predicate and also stops
    /// at the iteration bound of the operation.
    ///
    /// A loop in [`Plan::product_rings`] with a [`ProductRing`] never emits its body for the whole block. Refer to
    /// [`Self::product_ring`].
    ///
    /// A copy pipeline with `s` stages issues the first `s - 1` tiles before the loop. Each iteration issues the tile
    /// `s - 1` iterations ahead and then waits for its own. The following timeline shows a loop with three stages and
    /// five iterations. The ring slot of a tile is its position modulo three.
    ///
    /// ```text
    ///  position        warmup      0      1      2      3      4      drain
    ///
    ///  issue tile      0  1        2      3      4      -      -
    ///  wait for tile               0      1      2      3      4      all
    ///  read tile                   0      1      2      3      4
    ///  write slot      0  1        2      0      1      -      -
    /// ```
    fn while_loop<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_index: usize,
        mut carries: Vec<Lowered<'c, 't>>,
        output_buffers: &[Option<Buffer<'c, 't>>],
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let instruction = &region.instructions()[instruction_index];
        let source_body = region.with_id(instruction.regions()[1])?;

        // Nested loops share the hardware copy queue. Drain the outer groups even when the nested loop
        // will run zero times, so later siblings start from the same queue state on every path.
        if self.pipeline_groups != 0 {
            self.wait_pipeline_groups(block, 0)?;
        }

        let pipeline = plan.pipelines.get(&source_body.id());
        let counted = plan.counted_loop(InstructionId::new(region.id(), instruction_index));
        let induction = counted.as_ref().map(|&(position, _)| position);
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            unreachable!()
        };
        let enclosing = self.mma_stages;
        self.mma_stages = operation
            .pipeline_stages()
            .map_or(plan.default_stages, |stages| stages.get().min(WGMMA_MAXIMUM_STAGES));

        // Move the initial values into the buffers that every iteration updates. Carries without an output buffer
        // (e.g., references) pass through unchanged, and so do all carries of a stream, whose loops only update
        // counters.
        for (position, (carry, destination)) in carries.iter_mut().zip(output_buffers).enumerate() {
            if Some(position) != induction
                && self.stream.is_none()
                && let (Lowered::Array(source), Some(destination)) = (carry, destination)
            {
                self.copy(block, source, destination, true)?;
                *source = destination.clone();
            }
        }

        let resident = self.begin_product_loop(block, &plan.matrix, source_body, &carries)?;
        if let Some(ring) = plan.product_ring(source_body.id()) {
            let (position, range) = counted.unwrap();
            let end = self.literal(block, DataType::I64, range.end as u64)?;
            if self.stream.is_some() {
                self.stream_ring(block, plan, ring, source_body, &carries, position, range)?;
            } else {
                self.product_ring(block, plan, ring, source_body, &carries, position, range)?;
            }

            // The issuers count their own iterations. All threads use the constant end of the range after the loop.
            carries[position] = Lowered::Array(Buffer {
                owner: ValueId::new(region.id(), instruction.outputs()[position]),
                storage: Storage::View(Rc::new(ScalarView::Uniform(end))),
                r#type: ArrayType::scalar(DataType::I64),
            });
        } else if let Some((position, range)) = counted {
            // A runtime limit is an invariant scalar. Clip it once so the producer and consumer use the same range,
            // including when a negative limit or the semantic bound shortens the loop.
            let runtime_start = pipeline.is_some_and(Pipeline::runtime_start);
            let lower = if runtime_start {
                let first = carries[position].array();
                let value = self.read_scalar(block, first)?;
                self.widen_index_scalar(block, value, first.r#type.data_type())?
            } else {
                self.literal(block, DataType::I64, range.start as u64)?
            };
            let mut upper = self.literal(block, DataType::I64, range.end as u64)?;
            let enclosing_carries = carries.clone();
            let limit = plan.loop_limits.get(&source_body.id()).copied();

            // Load the scalars that the body returns unchanged into registers, so the loop never reads their slots.
            if limit.is_some() {
                for (carry, (input, output)) in
                    carries.iter_mut().zip(source_body.input_ids().iter().zip(source_body.output_ids()))
                {
                    if input == output
                        && let Lowered::Array(buffer) = carry
                        && buffer.r#type.rank() == 0
                    {
                        let value = self.read_scalar(block, buffer)?;
                        buffer.storage = Storage::View(Rc::new(ScalarView::Uniform(value)));
                    }
                }
            }

            if let Some(limit) = pipeline.and_then(Pipeline::limit).or(limit) {
                let limit = carries[limit].array();
                let value = self.read_scalar(block, limit)?;
                let value = self.widen_index_scalar(block, value, limit.r#type.data_type())?;
                let end = append(block, arith::maxsi(value, lower, self.location)?)?;
                upper = append(block, arith::minsi(end, upper, self.location)?)?;
            }

            if runtime_start {
                // Starting beyond the limit leaves the counter unchanged. Clip the distance before adding it,
                // so even the largest starting index cannot overflow when applying the iteration bound.
                let bound = operation.iteration_bound().unwrap().min(range.end);
                let budget = self.literal(block, DataType::I64, bound as u64)?;
                let end = append(block, arith::maxsi(upper, lower, self.location)?)?;
                let count = append(block, arith::subi(end, lower, self.location)?)?;
                let count = append(block, arith::minsi(count, budget, self.location)?)?;
                upper = append(block, arith::addi(lower, count, self.location)?)?;
            }

            let step = self.literal(block, DataType::I64, 1)?;
            let mut body =
                self.mlir_context.block(&[(self.mlir_context.signless_integer_type(64).as_ref(), self.location)]);
            let atom = instruction.outputs()[position];
            let r#type = region.atoms()[atom.index()].r#type();
            let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };

            let counter = body.argument(0)?.as_ref();

            let mut issues = Vec::new();
            if let Some(pipeline) = pipeline {
                let index_type = self.mlir_context.index_type();
                let start = append(block, arith::index_cast(lower, index_type, self.location)?)?;
                let end = append(block, arith::index_cast(upper, index_type, self.location)?)?;
                let ahead = pipeline.stages() - 1;
                // A private ring needs only block barriers from its initialization until its storage is free again. A
                // later operation in which one block accesses the storage of the other one has its own join.
                self.local_pipeline =
                    self.pair_rank.is_some() && self.pair_base.is_none() && plan.block_local_pipeline(source_body);
                self.begin_pipeline(block, pipeline)?;
                for distance in 0..ahead {
                    self.issue_pipeline(block, pipeline, &carries, start, end, distance)?;
                }

                // Issue the farthest tile before waiting on the oldest. The wait for a bulk copy follows its ring slot,
                // while ordinary groups use a constant queue depth even at the tail.
                let current = append(&mut body, arith::index_cast(counter, index_type, self.location)?)?;
                let first = self.synchronization.iter().map(CtaSynchronization::record_count).collect::<Vec<_>>();
                self.issue_pipeline(&mut body, pipeline, &carries, current, end, ahead)?;
                issues.extend(
                    first.into_iter().zip(&self.synchronization).map(|(first, plan)| first..plan.record_count()),
                );
                self.wait_pipeline(&mut body, pipeline, start, current)?;
                self.pipeline_inputs(&mut body, pipeline, current)?;
            }

            // The induction value is the same in all threads of the block, so it needs no storage. The exclusive end is
            // also its final value, even when the loop executes zero times.
            let index = |block: &mut DetachedBlock<'c, 't>, value| -> Result<_, Error> {
                let value = if r#type.data_type() == DataType::U32 {
                    append(block, arith::trunci(value, self.mlir_context.signless_integer_type(32), self.location)?)?
                } else {
                    value
                };
                Ok(Lowered::Array(Buffer {
                    owner: ValueId::new(region.id(), atom),
                    storage: Storage::View(Rc::new(ScalarView::Uniform(value))),
                    r#type: r#type.clone(),
                }))
            };
            carries[position] = index(&mut body, counter)?;
            let final_index = index(block, upper)?;

            // The end of the body usually needs no additional barrier. Each materialized result and carry update ends
            // with a block barrier. Deferred views cannot escape the body, and a native product must wait before the
            // backedge. These barriers also ensure that all threads have finished reading a tile and waiting for it
            // before the next iteration can reuse its slot and transaction barrier.
            let updates =
                plan.deferred_store.is_some_and(|id| id.region() == region.id() && id.index() < instruction_index);
            let pending = updates.then(|| self.begin_updates(&mut body, &mut carries, counter, lower)).transpose()?;
            self.loop_body(&mut body, plan, source_body, &carries, induction)?;
            if pipeline.is_some_and(Pipeline::refills_slots) {
                // A body that does not read its tile can lack such a barrier. The waits for the tile must also end
                // before the next refill in this case. A barrier in a nested loop does not count because the loop can
                // run zero times.
                let mut joined = false;
                for operation in body.operations()? {
                    joined |= operation?.name().as_str() == Ok("gpu.barrier");
                }

                if !joined {
                    self.block_barrier(&mut body)?;
                }
            }

            if let Some(pending) = pending {
                self.end_updates(block, lower, upper, pending)?;
            }
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#for(lower, upper, step, &[], false, body.try_into()?, self.location)?)?;

            if let Some(pipeline) = pipeline {
                self.end_pipeline(block, pipeline, &issues)?;
            }

            self.local_pipeline = false;

            // The scalars in registers only serve the body. Later consumers read the original carries.
            carries = enclosing_carries;
            carries[position] = final_index;
        } else {
            let initial = self.index(block, 0)?;
            let bound = self.index(block, operation.iteration_bound().unwrap())?;
            let index_type = self.mlir_context.index_type().as_ref();
            let mut condition = self.mlir_context.block(&[(index_type, self.location)]);
            let counter = condition.argument(0)?.as_ref();
            let within_bound = append(
                &mut condition,
                arith::cmpi(counter, bound, IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
            )?;

            // Reaching the bound skips the source condition and all its reference effects.
            let mut evaluate = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let predicate = self.region(&mut evaluate, plan, region.with_id(instruction.regions()[0])?, &carries)?;
            let predicate = self.read_scalar(&mut evaluate, predicate[0].array())?;
            evaluate.append_operation(scf::r#yield(&[predicate], self.location)?)?;

            let mut finished = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let boolean_type = self.mlir_context.signless_integer_type(1);
            let false_value = append(
                &mut finished,
                arith::constant(self.mlir_context.integer_attribute(boolean_type, 0), self.location)?,
            )?;
            finished.append_operation(scf::r#yield(&[false_value], self.location)?)?;
            let predicate = append(
                &mut condition,
                scf::r#if(
                    within_bound,
                    &[boolean_type.as_ref()],
                    evaluate.try_into()?,
                    Some(finished.try_into()?),
                    self.location,
                )?,
            )?;

            condition.append_operation(scf::condition(predicate, &[counter], self.location)?)?;

            let mut body = self.mlir_context.block(&[(index_type, self.location)]);
            let counter = body.argument(0)?.as_ref();
            self.loop_body(&mut body, plan, source_body, &carries, None)?;
            let one = self.index(&mut body, 1)?;
            let next_counter = append(&mut body, arith::addi(counter, one, self.location)?)?;

            body.append_operation(scf::r#yield(&[next_counter], self.location)?)?;
            block.append_operation(scf::r#while(
                &[initial],
                &[index_type],
                condition.try_into()?,
                body.try_into()?,
                self.location,
            )?)?;
        }

        if let Some((sum, output)) = resident {
            self.tmem_load(block, &sum, (&output, None), &[], None, None)?;
            self.cluster_gather_rows(block, &output.buffer)?;
        }

        self.mma_stages = enclosing;

        Ok(carries)
    }

    /// Emits one iteration of a loop and applies the updates of all carries as if they happened at the same time.
    ///
    /// The updates are emitted one after the other, so one of them could overwrite a carry that a later one still
    /// reads. This happens when the body returns one of its inputs at another position. The plan reserves a snapshot
    /// for such an input. The function first copies all forwarded inputs into their snapshots and only then writes the
    /// carries.
    ///
    /// ```text
    /// body: (a, b) -> (b, a + 1)
    ///
    /// result   = a + 1         emitted by the body, into its own buffer
    /// snapshot = b
    /// a        = snapshot
    /// b        = result
    /// ```
    ///
    /// The induction variable, unchanged carries and a sum that is resident in tensor memory need no copy. An exclusive
    /// accumulator needs none either, because it is the only update that can reuse the entering storage.
    fn loop_body<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
        induction: Option<usize>,
    ) -> Result<(), Error> {
        let results = self.region(block, plan, body, carries)?;
        for (&input, carry) in body.input_ids().iter().zip(carries) {
            if let Some(snapshot) = self.storage.get(&ValueId::new(body.id(), input)).cloned() {
                self.copy(block, carry.array(), &snapshot, true)?;
            }
        }

        let updates = body.input_ids().iter().zip(body.output_ids());
        for (position, (((input, output), carry), result)) in updates.zip(carries).zip(&results).enumerate() {
            if Some(position) != induction
                && input != output
                && !plan.matrix.placement.scaled_sum().is_some_and(|sum| sum.updates(body.id(), position))
            {
                let source = if body.input_ids().contains(output) {
                    self.storage[&ValueId::new(body.id(), *output)].clone()
                } else {
                    result.array().clone()
                };
                self.copy(block, &source, carry.array(), true)?;
            }
        }

        Ok(())
    }

    /// Widens a scalar to 64 bits according to its signedness.
    ///
    /// Callers check the bounds of a dimension, clip a loop limit or normalize a dynamic reference index in this width
    /// before they convert the result to an MLIR `index` value. A 64-bit input is returned unchanged.
    fn widen_index_scalar(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let wide = self.mlir_context.signless_integer_type(64);
        match data_type {
            DataType::I8 | DataType::I32 => append(block, arith::extsi(value, wide, self.location)?),
            DataType::U8 | DataType::U32 => append(block, arith::extui(value, wide, self.location)?),
            _ => Ok(value),
        }
    }

    /// Applies each transform to the preceding view. `bindings` holds the dynamic indices of all transforms in source
    /// order, and each transform consumes the ones that it needs.
    fn apply_transforms(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transforms: &[ArrayReferenceTransform],
        mut bindings: &[Lowered<'c, 't>],
    ) -> Result<Reference<'c, 't>, Error> {
        let mut view = source.clone();
        for transform in transforms {
            let (indices, rest) = bindings.split_at(transform.binding_count());
            view = self.apply_transform(block, &view, transform, indices)?;
            bindings = rest;
        }
        Ok(view)
    }

    /// Derives the view that one transform selects from `source`. The result still refers to the same allocation and
    /// has the same owner.
    ///
    ///   - A slice is a [window](Self::window) at its static starts. The strides do not change because slices of
    ///     references have a stride of one.
    ///   - An index is a window with an extent of one, whose axis is then removed. The removed axis can no longer
    ///     express validity through its extent, so [`Reference::predicate`] records whether the coordinate was valid. A
    ///     dynamic index is clamped to the axis.
    fn apply_transform(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transform: &ArrayReferenceTransform,
        inputs: &[Lowered<'c, 't>],
    ) -> Result<Reference<'c, 't>, Error> {
        match transform {
            ArrayReferenceTransform::Slice { axes } => {
                // A full slice leaves the address and validity unchanged.
                if is_whole_slice(axes, &source.shape) {
                    return Ok(source.clone());
                }
                let starts = axes.iter().map(|axis| self.index(block, axis.start())).collect::<Result<Vec<_>, _>>()?;
                let shape = axes.iter().map(|axis| axis.size()).collect::<Vec<_>>();
                self.window(block, source, &starts, &shape)
            }
            ArrayReferenceTransform::Index { axis, index } => {
                let index = match index {
                    ArrayReferenceTransformIndex::Static(index) => self.index(block, *index)?,
                    ArrayReferenceTransformIndex::Dynamic => {
                        // No barrier needs to follow this load. The barrier of the enclosing access comes before any
                        // code that can reuse the storage of the index.
                        let input = inputs[0].array();
                        let zero = self.index(block, 0)?;
                        let value = self.load(block, input, zero)?;
                        let value = self.widen_index_scalar(block, value, input.r#type.data_type())?;

                        let extent = source.shape[*axis] as u64;
                        let non_negative = if input.r#type.data_type().is_signed() {
                            // Negative indices count from the end of the axis once before clamping, exactly as the
                            // dynamic slices that reference discharge stages for this transform do.
                            let zero = self.literal(block, DataType::I64, 0)?;
                            let extent = self.literal(block, DataType::I64, extent)?;
                            let negative = append(
                                block,
                                arith::cmpi(value, zero, IntegerComparisonPredicate::SignedLessThan, self.location)?,
                            )?;
                            let offset = append(block, arith::select(negative, extent, zero, self.location)?)?;
                            let value = append(block, arith::addi(value, offset, self.location)?)?;
                            append(block, arith::maxsi(value, zero, self.location)?)?
                        } else {
                            value
                        };
                        let maximum = self.literal(block, DataType::I64, extent - 1)?;
                        let clamped = append(block, arith::minui(non_negative, maximum, self.location)?)?;
                        append(block, arith::index_castui(clamped, self.mlir_context.index_type(), self.location)?)?
                    }
                };

                let mut starts = vec![self.index(block, 0)?; source.shape.len()];
                starts[*axis] = index;

                let mut shape = source.shape.clone();
                shape[*axis] = 1;

                let mut result = self.window(block, source, &starts, &shape)?;
                result.shape.remove(*axis);
                result.strides.remove(*axis);

                let selected_valid = result.valid_extents.remove(*axis);
                let zero = self.index(block, 0)?;
                let selected = append(
                    block,
                    arith::cmpi(selected_valid, zero, IntegerComparisonPredicate::NotEqual, self.location)?,
                )?;

                result.predicate = Some(if let Some(predicate) = result.predicate {
                    append(block, arith::andi(predicate, selected, self.location)?)?
                } else {
                    selected
                });

                Ok(result)
            }
        }
    }
}

/// Appends an operation with a single result to `block` and returns the result. Its lifetime is that of the MLIR
/// context instead of the block, so it stays usable after the block moves into its parent operation.
fn append<'c, 't, O: DetachedOp<'c, 'c, 't>>(
    block: &mut DetachedBlock<'c, 't>,
    operation: O,
) -> Result<KernelValue<'c, 't>, Error> {
    Ok(block.append_operation(operation)?.result(0)?.as_ref())
}

/// Returns the static extents of an array, or an [`Error::Unsupported`] if any extent is dynamic.
fn shape(r#type: &ArrayType) -> Result<Vec<usize>, Error> {
    r#type.static_dimensions().ok_or_else(|| Error::Unsupported {
        operation: "array",
        reason: "dynamic shapes must be specialized before GPU compilation".to_owned(),
    })
}

/// Returns the number of elements in a validated shape. An empty array returns zero before any multiplication, because
/// the product of its other extents can overflow.
fn element_count(shape: &[usize]) -> usize {
    if shape.contains(&0) { 0 } else { shape.iter().product() }
}

/// Returns whether `axes` select all of a reference with the logical `shape`.
fn is_whole_slice(axes: &[ArraySliceAxis], shape: &[usize]) -> bool {
    axes.len() == shape.len()
        && axes
            .iter()
            .zip(shape)
            .all(|(axis, extent)| axis.start() == 0 && axis.size() == *extent && axis.stride() == 1)
}

/// Returns whether `transforms` select the entire physical storage of a reference with the logical `shape`. Full
/// identity slices keep every axis unchanged, and static zero indices on unit-extent axes (e.g., those prepended by
/// [`KernelDefinition::batched`](ryft_kernels::KernelDefinition::batched)) drop only degenerate axes without skipping
/// any physical element.
fn is_whole_reference_transforms(transforms: &[ArrayReferenceTransform], shape: &[usize]) -> bool {
    let mut current_shape = shape.to_vec();
    for transform in transforms {
        match transform {
            ArrayReferenceTransform::Slice { axes } if is_whole_slice(axes, &current_shape) => {}
            ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(0) }
                if *axis < current_shape.len() && current_shape[*axis] == 1 =>
            {
                current_shape.remove(*axis);
            }
            _ => return false,
        }
    }
    true
}

/// Partitions physical threads into maximal contiguous runs of equal register limits. A run at the initial allocation
/// still executes the grid loop even though it emits no register request.
fn register_paths(limits: &[u16], width: usize) -> Vec<Range<usize>> {
    let mut start = 0;
    limits
        .chunk_by(|a, b| a == b)
        .map(|run| {
            let end = start + width * run.len();
            let path = start..end;
            start = end;
            path
        })
        .collect()
}

/// Intersect the verified role partition with one register path. A role may span several budgets. Every lane must still
/// execute exactly one claim loop and acknowledge each response.
fn role_paths(layout: &WarpLayout, budget: Range<usize>) -> Vec<Range<usize>> {
    layout
        .assignments()
        .filter_map(|(_, warps)| {
            let threads = budget.start.max(32 * warps.start)..budget.end.min(32 * warps.end);
            (!threads.is_empty()).then_some(threads)
        })
        .collect()
}

/// Keeps register budgets separate until all grid visits finish. The preceding comparisons already exclude threads
/// below the first remaining range, so each branch needs only an upper bound.
fn emit_register_paths<'c, 't>(
    context: &'c Context<'t>,
    block: &mut DetachedBlock<'c, 't>,
    thread: KernelValue<'c, 't>,
    paths: &[Range<usize>],
    emit: &impl Fn(&mut DetachedBlock<'c, 't>, Option<Range<usize>>) -> Result<(), Error>,
) -> Result<(), Error> {
    let (path, rest) = paths.split_first().unwrap();
    if rest.is_empty() {
        return emit(block, Some(path.clone()));
    }
    let location = context.unknown_location();
    let limit = context.integer_attribute(context.index_type(), path.end as i64);
    let limit = append(block, arith::constant(limit, location)?)?;
    let first = IntegerComparisonPredicate::UnsignedLessThan;
    let test = append(block, arith::cmpi(thread, limit, first, location)?)?;
    let mut body = context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
    emit(&mut body, Some(path.clone()))?;
    body.append_operation(scf::r#yield(&[], location)?)?;
    let mut other = context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
    emit_register_paths(context, &mut other, thread, rest, emit)?;
    other.append_operation(scf::r#yield(&[], location)?)?;
    block.append_operation(scf::r#if(test, &[], body.try_into()?, Some(other.try_into()?), location)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::iter::{once, successors};
    use std::num::NonZeroUsize;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, ArgMax, ArrayElement, Compare, CompareOperation, ComparisonDirection, Condition,
        ConditionOperation, Context as CoreContext, ConvertElementType, Dimension, DimensionBounds,
        DimensionFromScalarOperation, DimensionSizeOperation, DimensionToScalarOperation, DimensionType,
        DimensionValue, DimensionVariable, Div, DotOperation, Mul, NestedTracingContext, OneOperation, Placeholder,
        ProgramBuilder, ProgramError, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceSwap, ReferenceWrite,
        ReferenceWriteOperation, Reshape, Shape, Slice, ValueProjection, WhileOperation, bf16, f16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSetting, KernelTracer,
        MappingExpression, MaskedLoadOperation, ParameterWindow, TileLoadOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
    use ryft_mlir::dialects::mosaic::gpu::{mosaic_gpu_serde_pass_manager, mosaic_gpu_serde_version};
    use ryft_mlir::dialects::nvgpu::{DST_ELEMENTS_ATTRIBUTE, NUM_GROUPS_ATTRIBUTE};
    use ryft_mlir::dialects::nvvm::{
        CtaGroupKind, SharedSpace, SharedSpaceAttributeRef, Tcgen05FenceKind, Tcgen05FenceKindAttributeRef,
        Tcgen05WaitKind, Tcgen05WaitKindAttributeRef,
    };
    use ryft_mlir::{
        Attribute, BlockArgumentRef, BlockRef, DialectHandle, IntegerAttributeRef, MemRefTypeRef, OperationRef,
        OperationResultRef, Region, WalkOrder, WalkResult,
    };
    use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_SERDE_VERSION;

    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::authoring::{tmem_matmul, tmem_scaled_matmul, trace_event};
    use crate::kernels::gpu::lowering::module::build;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::quantization::mxfp8_quantize;
    use crate::kernels::gpu::scheduling::roles::{AccumulatorStorage, ProductRoles};
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule, SharedOffset};
    use crate::kernels::gpu::synchronization::SynchronizationError;
    use crate::kernels::gpu::tests::{copy_definition, is_named, named_operations, operations, trace_events};
    use crate::kernels::gpu::{Compiler, ExplicitKernel, Exponential, Mma};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, gpu_target, run_gpu_kernel, run_gpu_kernel_outputs};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Sums the tiles of a pipelined copy, including those in the final drain.
    #[kernel(crate = "ryft_kernels")]
    fn tile_sum<T: ArrayElement>(
        #[input(data_type = T, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[1]])] output: &mut Array,
    ) {
        let mut total = zeros::<f32>([input.shape()[1]]);
        #[pipeline(8)]
        for (_, tile) in input {
            total += tile as f32;
        }
        output.store(total);
    }

    /// Combines two projections with a row bias. The update reuses the first packed tile in the opposite orientation.
    pub(super) fn double_projection_definition(contraction: usize, additional_contraction: usize) -> KernelDefinition {
        #[kernel(crate = "ryft_kernels")]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = F32, rank = 1)] bias: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, left.shape()[1]])] output: &mut Array,
        ) {
            let input = left.load();
            let additional = right.load();
            let projections = first.tiles([1, first.shape()[1]]).pad(0.0);
            let weights = second.tiles([1, second.shape()[1]]).pad(0.0);
            let offset = bias.load();
            let end = limit.load();

            let mut total = zeros::<f32>([128, left.shape()[1]]);
            let mut index = 0u32;
            #[bound(3)]
            while index < end {
                let projection = projections
                    .load([index, 0u32])
                    .reshape([left.shape()[1] / 8, 4, 8, 8])
                    .transpose([1, 2, 0, 3])
                    .reshape([32, left.shape()[1]]);
                let weight = weights
                    .load([index, 0u32])
                    .reshape([right.shape()[1] / 8, 4, 8, 8])
                    .transpose([1, 2, 0, 3])
                    .reshape([32, right.shape()[1]]);
                let values = input.dot::<f32>(projection.transpose([1, 0]));
                let factors = additional.dot::<f32>(weight.transpose([1, 0])) - offset.reshape([128, 1]);
                total += ((values * factors) as bf16).dot::<f32>(projection);
                index += 1u32;
            }

            output.store(total);
        }

        project::definition(
            &ArrayType::new_static(DataType::BF16, [128, contraction]),
            &ArrayType::new_static(DataType::BF16, [128, additional_contraction]),
            &ArrayType::new_static(DataType::BF16, [3, 32 * contraction]),
            &ArrayType::new_static(DataType::BF16, [3, 32 * additional_contraction]),
            &ArrayType::new_static(DataType::F32, [128]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap()
    }

    /// Projects ordinary rows and accumulates a second product from native cells using the encoded projection.
    pub(super) fn scaled_projection_definition<const RESCALE: usize>() -> KernelDefinition<GpuOperation> {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project<const RESCALE: usize>(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, 256])] output: &mut Array,
        ) {
            let matrix = left.load();
            let scales = left_scales.load();
            let rows = right.tiles([32, 32]).pad(0);
            let blocks = right_scales.tiles([32, 1]).pad(1);
            let weights = values.tiles([256, 32]).pad(0);
            let factors = value_scales.tiles([256, 1]).pad(1);

            let mut total = zeros::<f32>([128, 256]);
            for index in 0..3 {
                let tile = rows.load([index, 0]).transpose([1, 0]);
                let projection = tmem_scaled_matmul(matrix, tile, scales, blocks.load([index, 0]));
                let (elements, encoded) = mxfp8_quantize(projection);
                let cells = weights.load([index, 0]).reshape([32, 2, 8, 16]);
                let weight = cells.transpose([0, 2, 1, 3]).reshape([256, 32]).transpose([1, 0]);

                #[specialize]
                if RESCALE == 1 {
                    total = total * projection.max_keep_dims([1])
                        + tmem_scaled_matmul(elements, weight, encoded, factors.load([index, 0]));
                } else {
                    total += tmem_scaled_matmul(elements, weight, encoded, factors.load([index, 0]));
                }
            }

            output.store(total);
        }

        project::definition::<RESCALE>(
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E4M3FN, [96, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [96, 1]),
            &ArrayType::new_static(DataType::F8E4M3FN, [768, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [768, 1]),
        )
        .unwrap()
    }

    /// Returns which queries of a query tile attend to which keys of a key tile.
    #[kernel(crate = "ryft_kernels", inline)]
    fn tree_mask<const QUERIES: usize, const KEYS: usize>(
        query_tile: &Array,
        key_tile: &Array,
        first_keys: &Array,
        query_ends: &Array,
    ) -> Array {
        let query = (iota::<u32>(QUERIES) + query_tile * scalar::<u32>(QUERIES)).broadcast([QUERIES, KEYS], [0]);
        let key = (iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS)).broadcast([QUERIES, KEYS], [1]);
        let first = first_keys.broadcast([QUERIES, KEYS], [0]);

        let visible = select(first <= key, select(key <= query, query, 4294967295u32), 4294967295u32);
        visible < query_ends.broadcast([QUERIES, KEYS], [1])
    }

    /// Returns the tokens of a tile that is stored in cells of eight tokens and eight channels.
    #[kernel(crate = "ryft_kernels", inline)]
    fn token_tile<const TOKENS: usize, const CHANNELS: usize>(cells: &Array) -> Array {
        cells.reshape([CHANNELS / 8, TOKENS / 8, 8, 8]).transpose([1, 2, 0, 3]).reshape([TOKENS, CHANNELS])
    }

    /// Computes the outputs of attention for one query tile and one query head in a single pass over its key tiles.
    /// Atlas calls this kernel `attention_outputs`.
    ///
    /// The bodies of this kernel and of the following four are those of `atlas/src/models/attention`, except that the
    /// number of pipeline stages is a parameter here because not all targets have room for the stages of Atlas.
    #[allow(clippy::too_many_arguments)]
    #[kernel(
        crate = "ryft_kernels",
        extension = GpuOperation,
        inline(tree_mask),
        grid(
            tile = queries.shape()[0] / QUERIES,
            group = queries.shape()[1] / (GROUP_SIZE * CHANNELS),
            member = GROUP_SIZE,
        ),
        requires = queries.shape()[0] % QUERIES == 0 && queries.shape()[0] % KEYS == 0
            && queries.shape()[1] % (GROUP_SIZE * CHANNELS) == 0
            && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * GROUP_SIZE == queries.shape()[1]
            && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
            && query_ends.shape()[0] == 1 && query_ends.shape()[1] == queries.shape()[0]
            && first_keys.shape()[0] == queries.shape()[0]
            && key_tiles.shape()[0] * QUERIES == queries.shape()[0]
            && key_tile_counts.shape()[0] == key_tiles.shape()[0],
    )]
    fn tree_attention<
        const QUERIES: usize,
        const KEYS: usize,
        const CHANNELS: usize,
        const GROUP_SIZE: usize,
        const STAGES: usize,
    >(
        #[input(data_type = BF16, rank = 2, block = [QUERIES, CHANNELS], index = [tile, group * GROUP_SIZE + member])]
        queries: &Array,
        #[input(data_type = BF16, rank = 2)] keys: &Array,
        #[input(data_type = BF16, rank = 2)] values: &Array,
        #[input(data_type = U32, rank = 2)] query_ends: &Array,
        #[input(data_type = U32, rank = 1, block = [QUERIES], index = [tile])] first_keys: &Array,
        #[input(data_type = U32, rank = 2)] key_tiles: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [tile])] key_tile_counts: &Array,
        #[output(
            data_type = BF16,
            shape = [queries.shape()[0], queries.shape()[1]],
            block = [QUERIES, CHANNELS],
            index = [tile, group * GROUP_SIZE + member],
        )]
        outputs: &mut Array,
        #[output(
            data_type = F32,
            shape = [queries.shape()[1] / CHANNELS, queries.shape()[0]],
            block = [1, QUERIES],
            index = [group * GROUP_SIZE + member, tile],
        )]
        maxima: &mut Array,
        #[output(
            data_type = F32,
            shape = [queries.shape()[1] / CHANNELS, queries.shape()[0]],
            block = [1, QUERIES],
            index = [group * GROUP_SIZE + member, tile],
        )]
        normalizers: &mut Array,
    ) {
        let query = queries.load();
        let keys_by_tile = keys.tiles([KEYS, CHANNELS]).pad(0.0);
        let values_by_tile = values.tiles([KEYS, CHANNELS]).pad(0.0);
        let ends_by_tile = query_ends.tiles([1, KEYS]).pad(0);
        let first = first_keys.load();
        let visits = key_tiles.tiles([1, 1]).pad(0);
        let count = key_tile_counts.load().reshape([]);
        let query_tile = tile as u32;

        let mut maximum = full::<f32>([QUERIES, 1], -3.4028235e38);
        let mut reference = full::<f32>([QUERIES, 1], -3.4028235e38);

        let mut lead = full::<f32>([QUERIES, 1], 1.0);

        let mut normalizer = zeros::<f32>([QUERIES, 1]);
        let mut weighted = zeros::<f32>([QUERIES, CHANNELS]);

        let mut visit = 0u32;
        #[bound(key_tiles.shape()[1])]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let key_tile = visits.load([query_tile, visit]).reshape([]);
            let key = keys_by_tile.load([key_tile, group as u32]);
            let value = values_by_tile.load([key_tile, group as u32]);
            let ends = ends_by_tile.load([0u32, key_tile]).reshape([KEYS]);
            let allowed = tree_mask::<QUERIES, KEYS>(query_tile, key_tile, first, ends);

            let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
            let next_maximum = maximum.maximum(scores.max_keep_dims([1]));

            let next_reference = select(next_maximum > reference + 5.5, next_maximum, reference);
            let weights = select(allowed, (scores - next_reference).exp(), 0.0);

            let decay = (reference - next_reference).exp();
            normalizer = normalizer * decay + weights.sum_keep_dims([1]);
            weighted = weighted * decay + (weights as bf16).dot::<f32>(value);

            lead = (next_maximum - next_reference).exp();
            maximum = next_maximum;
            reference = next_reference;
            visit += 1u32;
        }

        outputs.store((weighted / normalizer) as bf16);
        maxima.store(maximum.reshape([1, QUERIES]));
        normalizers.store((normalizer / lead).reshape([1, QUERIES]));
    }

    /// Stores the attention weights of one segment and computes the statistics that normalize them. No program reads
    /// `previous`, which only orders this kernel after others.
    #[allow(clippy::too_many_arguments)]
    #[kernel(
        crate = "ryft_kernels",
        extension = GpuOperation,
        inline(token_tile, tree_mask),
        grid(group = queries.shape()[0], segment = segment_key_tiles.shape()[0], member = GROUP_SIZE),
        requires = queries.shape()[2] == QUERIES * CHANNELS && queries.shape()[1] % GROUP_SIZE == 0
            && keys.shape()[0] == queries.shape()[0] && keys.shape()[2] == KEYS * CHANNELS
            && query_ends.shape()[0] == keys.shape()[1] && query_ends.shape()[1] == KEYS
            && first_keys.shape()[0] == segment_key_tiles.shape()[0] && first_keys.shape()[1] == QUERIES
            && segment_query_tiles.shape()[0] == segment_key_tiles.shape()[0]
            && segment_key_tiles.shape()[1] == SEGMENT_SIZE
            && segment_visit_counts.shape()[0] == segment_key_tiles.shape()[0]
            && weights.shape()[0] == queries.shape()[0] * GROUP_SIZE
            && weights.shape()[1] == segment_key_tiles.shape()[0] * SEGMENT_SIZE && weights.shape()[2] == QUERIES * KEYS
            && running_maxima.shape()[0] == weights.shape()[0] && running_maxima.shape()[1] == weights.shape()[1]
            && running_maxima.shape()[2] == QUERIES,
    )]
    fn attention_weights<
        const QUERIES: usize,
        const KEYS: usize,
        const CHANNELS: usize,
        const GROUP_SIZE: usize,
        const SEGMENT_SIZE: usize,
        const STAGES: usize,
    >(
        #[input(data_type = BF16, rank = 3)] queries: &Array,
        #[input(data_type = BF16, rank = 3)] keys: &Array,
        #[input(data_type = U32, rank = 2)] query_ends: &Array,
        #[input(data_type = U32, rank = 2, block = [1, QUERIES], index = [segment, 0])] first_keys: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [segment])] segment_query_tiles: &Array,
        #[input(data_type = U32, rank = 2, block = [1, SEGMENT_SIZE], index = [segment, 0])] segment_key_tiles: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [segment])] segment_visit_counts: &Array,
        #[input(data_type = BF16, rank = 1)] previous: &Array,
        #[inout(
            data_type = BF16,
            rank = 3,
            block = [1, SEGMENT_SIZE, QUERIES * KEYS],
            index = [group * GROUP_SIZE + member, segment, 0],
        )]
        weights: &mut Array,
        #[inout(
            data_type = F32,
            rank = 3,
            block = [1, SEGMENT_SIZE, QUERIES],
            index = [group * GROUP_SIZE + member, segment, 0],
        )]
        running_maxima: &mut Array,
        #[output(
            data_type = F32,
            shape = [weights.shape()[0], segment_key_tiles.shape()[0] * QUERIES],
            block = [1, QUERIES],
            index = [group * GROUP_SIZE + member, segment],
        )]
        maxima: &mut Array,
        #[output(
            data_type = F32,
            shape = [weights.shape()[0], segment_key_tiles.shape()[0] * QUERIES],
            block = [1, QUERIES],
            index = [group * GROUP_SIZE + member, segment],
        )]
        normalizers: &mut Array,
    ) {
        let keys_by_tile = keys.tiles([1, 1, KEYS * CHANNELS]).pad(0.0);
        let ends_by_tile = query_ends.tiles([1, KEYS]).pad(0);
        let first_keys_by_segment = first_keys.tiles([1, QUERIES]).pad(0);
        let visits = segment_key_tiles.tiles([1, 1]).pad(0);
        let weights_by_visit = weights.tiles([1, 1, QUERIES * KEYS]);
        let running_maxima_by_visit = running_maxima.tiles([1, 1, QUERIES]);

        let count = segment_visit_counts.load().reshape([]);
        let query_tile = segment_query_tiles.load().reshape([]);
        let group_index = group as u32;
        let query_index = (member as u32) * scalar::<u32>(queries.shape()[1] / GROUP_SIZE) + query_tile;
        let queries_by_tile = queries.tiles([1, 1, QUERIES * CHANNELS]).pad(0.0);
        let query = token_tile::<QUERIES, CHANNELS>(queries_by_tile.load([group_index, query_index, 0u32]));

        let mut maximum = full::<f32>([QUERIES, 1], -3.4028235e38);
        let mut normalizer = zeros::<f32>([QUERIES, 1]);

        let mut visit = 0u32;
        #[bound(SEGMENT_SIZE)]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let key_tile = visits.load([0u32, visit]).reshape([]);
            let key = token_tile::<KEYS, CHANNELS>(keys_by_tile.load([group_index, key_tile, 0u32]));
            let first = first_keys_by_segment.load([0u32, 0u32]).reshape([QUERIES]);
            let ends = ends_by_tile.load([key_tile, 0u32]).reshape([KEYS]);
            let allowed = tree_mask::<QUERIES, KEYS>(query_tile, key_tile, first, ends);

            let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
            let next_maximum = maximum.maximum(scores.max_keep_dims([1]));
            let stored = select(allowed, (scores - next_maximum).exp(), 0.0);

            normalizer = normalizer * (maximum - next_maximum).exp() + stored.sum_keep_dims([1]);

            weights_by_visit.store([0u32, visit, 0u32], (stored as bf16).reshape([1, 1, QUERIES * KEYS]));
            running_maxima_by_visit.store([0u32, visit, 0u32], next_maximum.reshape([1, 1, QUERIES]));
            maximum = next_maximum;
            visit += 1u32;
        }

        maxima.store(maximum.reshape([1, QUERIES]));
        normalizers.store(normalizer.reshape([1, QUERIES]));
    }

    /// Replaces the weights of one segment with the cotangents of its scores.
    #[allow(clippy::too_many_arguments)]
    #[kernel(
        crate = "ryft_kernels",
        extension = GpuOperation,
        inline(token_tile),
        grid(group = cotangents.shape()[0], segment = segment_key_tiles.shape()[0], member = GROUP_SIZE),
        requires = cotangents.shape()[2] == QUERIES * CHANNELS && cotangents.shape()[1] % GROUP_SIZE == 0
            && values.shape()[0] == cotangents.shape()[0] && values.shape()[2] == KEYS * CHANNELS
            && projections.shape()[0] == cotangents.shape()[0] * GROUP_SIZE
            && projections.shape()[1] == segment_key_tiles.shape()[0] && projections.shape()[2] == QUERIES
            && segment_query_tiles.shape()[0] == segment_key_tiles.shape()[0]
            && segment_key_tiles.shape()[1] == SEGMENT_SIZE
            && segment_visit_counts.shape()[0] == segment_key_tiles.shape()[0]
            && weights.shape()[0] == projections.shape()[0]
            && weights.shape()[1] == segment_key_tiles.shape()[0] * SEGMENT_SIZE
            && weights.shape()[2] == QUERIES * KEYS,
    )]
    fn score_cotangents<
        const QUERIES: usize,
        const KEYS: usize,
        const CHANNELS: usize,
        const GROUP_SIZE: usize,
        const SEGMENT_SIZE: usize,
        const STAGES: usize,
    >(
        #[input(data_type = BF16, rank = 3)] cotangents: &Array,
        #[input(data_type = BF16, rank = 3)] values: &Array,
        #[input(data_type = F32, rank = 3, block = [1, 1, QUERIES], index = [group * GROUP_SIZE + member, segment, 0])]
        projections: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [segment])] segment_query_tiles: &Array,
        #[input(data_type = U32, rank = 2, block = [1, SEGMENT_SIZE], index = [segment, 0])] segment_key_tiles: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [segment])] segment_visit_counts: &Array,
        #[input(data_type = BF16, rank = 1)] previous: &Array,
        #[inout(
            data_type = BF16,
            rank = 3,
            block = [1, SEGMENT_SIZE, QUERIES * KEYS],
            index = [group * GROUP_SIZE + member, segment, 0],
        )]
        weights: &mut Array,
    ) {
        let values_by_tile = values.tiles([1, 1, KEYS * CHANNELS]).pad(0.0);
        let projections_by_segment = projections.tiles([1, 1, QUERIES]).pad(0.0);
        let visits = segment_key_tiles.tiles([1, 1]).pad(0);
        let stored_weights_by_visit = weights.tiles([1, 1, QUERIES * KEYS]);
        let weights_by_visit = weights.tiles([1, 1, QUERIES * KEYS]).pad(0.0);

        let count = segment_visit_counts.load().reshape([]);
        let query_tile = segment_query_tiles.load().reshape([]);
        let group_index = group as u32;
        let query_index = (member as u32) * scalar::<u32>(cotangents.shape()[1] / GROUP_SIZE) + query_tile;
        let cotangents_by_tile = cotangents.tiles([1, 1, QUERIES * CHANNELS]).pad(0.0);
        let cotangent = token_tile::<QUERIES, CHANNELS>(cotangents_by_tile.load([group_index, query_index, 0u32]));

        let mut visit = 0u32;
        #[bound(SEGMENT_SIZE)]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let key_tile = visits.load([0u32, visit]).reshape([]);
            let value = token_tile::<KEYS, CHANNELS>(values_by_tile.load([group_index, key_tile, 0u32]));
            let weight = weights_by_visit.load([0u32, visit, 0u32]).reshape([QUERIES, KEYS]);
            let projection = projections_by_segment.load([0u32, 0u32, 0u32]).reshape([QUERIES, 1]);

            let products = cotangent.dot::<f32>(value.transpose([1, 0]));
            let stored = (weight as f32) * (products - projection);
            stored_weights_by_visit.store([0u32, visit, 0u32], (stored as bf16).reshape([1, 1, QUERIES * KEYS]));
            visit += 1u32;
        }
    }

    /// Adds keys with scaled weights.
    #[allow(clippy::too_many_arguments)]
    #[kernel(
        crate = "ryft_kernels",
        extension = GpuOperation,
        inline(token_tile),
        grid(group = keys.shape()[0], tile = visit_slots.shape()[0], part = keys.shape()[2], member = GROUP_SIZE),
        requires = weights.shape()[0] == keys.shape()[0] * GROUP_SIZE && weights.shape()[2] == QUERIES * KEYS
            && scales.shape()[0] == weights.shape()[0] && scales.shape()[1] == weights.shape()[1]
            && scales.shape()[2] == QUERIES && keys.shape()[3] == KEYS * PART
            && visit_slots.shape()[1] == VISITS && visit_key_tiles.shape()[0] == visit_slots.shape()[0]
            && visit_key_tiles.shape()[1] == VISITS && visit_counts.shape()[0] == visit_slots.shape()[0],
    )]
    fn weighted_sums<
        const QUERIES: usize,
        const KEYS: usize,
        const PART: usize,
        const GROUP_SIZE: usize,
        const VISITS: usize,
        const STAGES: usize,
    >(
        #[input(data_type = BF16, rank = 3)] weights: &Array,
        #[input(data_type = F32, rank = 3)] scales: &Array,
        #[input(data_type = BF16, rank = 4)] keys: &Array,
        #[input(data_type = U32, rank = 2, block = [1, VISITS], index = [tile, 0])] visit_slots: &Array,
        #[input(data_type = U32, rank = 2, block = [1, VISITS], index = [tile, 0])] visit_key_tiles: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [tile])] visit_counts: &Array,
        #[output(
            data_type = BF16,
            shape = [
                visit_slots.shape()[0] * QUERIES,
                weights.shape()[0] * keys.shape()[2] * PART,
            ],
            block = [QUERIES, PART],
            index = [tile, (group * GROUP_SIZE + member) * keys.shape()[2] + part],
        )]
        outputs: &mut Array,
    ) {
        let weights_by_slot = weights.tiles([1, 1, QUERIES * KEYS]).pad(0.0);
        let scales_by_slot = scales.tiles([1, 1, QUERIES]).pad(0.0);
        let keys_by_tile = keys.tiles([1, 1, 1, KEYS * PART]).pad(0.0);
        let slots = visit_slots.tiles([1, 1]).pad(0);
        let key_tiles = visit_key_tiles.tiles([1, 1]).pad(0);

        let count = visit_counts.load().reshape([]);
        let group_index = group as u32;
        let part_index = part as u32;
        let head = group_index * scalar::<u32>(GROUP_SIZE) + (member as u32);

        let mut sum = zeros::<f32>([QUERIES, PART]);
        let mut visit = 0u32;
        #[bound(VISITS)]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let slot = slots.load([0u32, visit]).reshape([]);
            let key_tile = key_tiles.load([0u32, visit]).reshape([]);
            let weight = weights_by_slot.load([head, slot, 0u32]).reshape([QUERIES, KEYS]);
            let scale = scales_by_slot.load([head, slot, 0u32]).reshape([QUERIES, 1]);
            let key = token_tile::<KEYS, PART>(keys_by_tile.load([group_index, key_tile, part_index, 0u32]));
            sum += (((weight as f32) * scale) as bf16).dot::<f32>(key);
            visit += 1u32;
        }

        outputs.store(sum as bf16);
    }

    /// Adds queries with the scaled weights of two key tiles, whose matrices it transposes.
    #[allow(clippy::too_many_arguments)]
    #[kernel(
        crate = "ryft_kernels",
        extension = GpuOperation,
        inline(token_tile),
        grid(group = weights.shape()[0], tile = visit_slots.shape()[0], part = queries.shape()[2]),
        requires = weights.shape()[2] == 2 * QUERIES * KEYS
            && scales.shape()[0] == weights.shape()[0] && scales.shape()[1] == weights.shape()[1]
            && scales.shape()[2] == 2 * QUERIES
            && queries.shape()[0] == weights.shape()[0] && queries.shape()[3] == QUERIES * PART
            && visit_slots.shape()[1] == VISITS && visit_query_tiles.shape()[0] == visit_slots.shape()[0]
            && visit_query_tiles.shape()[1] == VISITS && visit_counts.shape()[0] == visit_slots.shape()[0],
    )]
    fn transposed_weighted_sums<
        const QUERIES: usize,
        const KEYS: usize,
        const PART: usize,
        const VISITS: usize,
        const STAGES: usize,
    >(
        #[input(data_type = BF16, rank = 3)] weights: &Array,
        #[input(data_type = F32, rank = 3)] scales: &Array,
        #[input(data_type = BF16, rank = 4)] queries: &Array,
        #[input(data_type = U32, rank = 2, block = [1, VISITS], index = [tile, 0])] visit_slots: &Array,
        #[input(data_type = U32, rank = 2, block = [1, VISITS], index = [tile, 0])] visit_query_tiles: &Array,
        #[input(data_type = U32, rank = 1, block = [1], index = [tile])] visit_counts: &Array,
        #[output(
            data_type = BF16,
            shape = [visit_slots.shape()[0] * 2 * KEYS, weights.shape()[0] * queries.shape()[2] * PART],
            block = [2 * KEYS, PART],
            index = [tile, group * queries.shape()[2] + part],
        )]
        outputs: &mut Array,
    ) {
        let weights_by_slot = weights.tiles([1, 1, 2 * QUERIES * KEYS]).pad(0.0);
        let scales_by_slot = scales.tiles([1, 1, 2 * QUERIES]).pad(0.0);
        let queries_by_tile = queries.tiles([1, 1, 1, QUERIES * PART]).pad(0.0);
        let slots = visit_slots.tiles([1, 1]).pad(0);
        let query_tiles = visit_query_tiles.tiles([1, 1]).pad(0);

        let count = visit_counts.load().reshape([]);
        let group_index = group as u32;
        let part_index = part as u32;

        let mut sum = zeros::<f32>([2 * KEYS, PART]);
        let mut visit = 0u32;
        #[bound(VISITS)]
        #[pipeline(stages = STAGES)]
        while visit < count {
            let slot = slots.load([0u32, visit]).reshape([]);
            let query_tile = query_tiles.load([0u32, visit]).reshape([]);

            let weight = weights_by_slot
                .load([group_index, slot, 0u32])
                .reshape([2, QUERIES, KEYS])
                .transpose([0, 2, 1])
                .reshape([2 * KEYS, QUERIES]);

            let scale = scales_by_slot
                .load([group_index, slot, 0u32])
                .reshape([2, 1, QUERIES])
                .broadcast([2, KEYS, QUERIES], [0, 1, 2])
                .reshape([2 * KEYS, QUERIES]);
            let query = token_tile::<QUERIES, PART>(queries_by_tile.load([group_index, query_tile, part_index, 0u32]));
            sum += (((weight as f32) * scale) as bf16).dot::<f32>(query);
            visit += 1u32;
        }

        outputs.store(sum as bf16);
    }

    /// Returns the five kernels that compute attention over a prompt tree and its gradients in Atlas, with its head
    /// sizes and group sizes but few tokens, heads and segments. Atlas uses tiles of 128 queries and 64 keys, three
    /// pipeline stages for the first two kernels (`STAGES`) and four for `weighted_sums` (`SUM_STAGES`).
    pub(super) fn attention_definitions<
        const QUERIES: usize,
        const KEYS: usize,
        const STAGES: usize,
        const SUM_STAGES: usize,
    >() -> [(&'static str, KernelDefinition<GpuOperation>); 5] {
        let bf16 = |shape: &[usize]| ArrayType::new(DataType::BF16, Shape::from(shape.to_vec()));
        let f32 = |shape: &[usize]| ArrayType::new(DataType::F32, Shape::from(shape.to_vec()));
        let u32 = |shape: &[usize]| ArrayType::new(DataType::U32, Shape::from(shape.to_vec()));

        // The first kernel has heads of 256 channels in groups of two. The others have heads of 512 channels, which the
        // last two split into two parts, in one group of eight.
        let (shared, tiles) = (bf16(&[256, 2 * 256]), 256 / QUERIES);
        let (queries, keys) = (bf16(&[1, 8 * 8, QUERIES * 512]), bf16(&[1, 16, KEYS * 512]));
        let (segments, visits, previous) = (u32(&[10]), u32(&[10, 32]), bf16(&[2]));
        let (weights, scales) = (bf16(&[8, 10 * 32, QUERIES * KEYS]), f32(&[8, 10 * 32, QUERIES]));

        let tree_attention = tree_attention::definition::<QUERIES, KEYS, 256, 2, STAGES>(
            &bf16(&[256, 4 * 256]),
            &shared,
            &shared,
            &u32(&[1, 256]),
            &u32(&[256]),
            &u32(&[tiles, 128]),
            &u32(&[tiles]),
        );
        let attention_weights = attention_weights::definition::<QUERIES, KEYS, 512, 8, 32, STAGES>(
            &queries,
            &keys,
            &u32(&[16, KEYS]),
            &u32(&[10, QUERIES]),
            &segments,
            &visits,
            &segments,
            &previous,
            &weights,
            &scales,
        );
        let score_cotangents = score_cotangents::definition::<QUERIES, KEYS, 512, 8, 32, 2>(
            &queries,
            &keys,
            &f32(&[8, 10, QUERIES]),
            &segments,
            &visits,
            &segments,
            &previous,
            &weights,
        );
        let weighted_sums = weighted_sums::definition::<QUERIES, KEYS, 256, 8, 512, SUM_STAGES>(
            &weights,
            &scales,
            &bf16(&[1, 16, 2, KEYS * 256]),
            &u32(&[8, 512]),
            &u32(&[8, 512]),
            &u32(&[8]),
        );
        let transposed_weighted_sums = transposed_weighted_sums::definition::<QUERIES, KEYS, 256, 4096, 2>(
            &bf16(&[1, 4 * 10 * 32, 2 * QUERIES * KEYS]),
            &f32(&[1, 4 * 10 * 32, 2 * QUERIES]),
            &bf16(&[1, 8 * 8, 2, QUERIES * 256]),
            &u32(&[8, 4096]),
            &u32(&[8, 4096]),
            &u32(&[8]),
        );

        [
            ("tree_attention", tree_attention.unwrap()),
            ("attention_weights", attention_weights.unwrap()),
            ("score_cotangents", score_cotangents.unwrap()),
            ("weighted_sums", weighted_sums.unwrap()),
            ("transposed_weighted_sums", transposed_weighted_sums.unwrap()),
        ]
    }

    /// Returns the options of Atlas with the matrix products that `target` supports.
    fn attention_options(target: &Target) -> Options {
        let options = Options::default().with_exponential(Exponential::Approximate);
        match target.compute_capability() {
            (9, _) => options.with_mma(Mma::Wgmma).with_tma(true),
            (10, _) => options.with_mma(Mma::Tmem).with_launch(Launch::new(192).unwrap()),
            _ => options.with_mma(Mma::Warp),
        }
    }

    /// Runs `body` in two parallel programs, each `steps` times. Its first parameter is the input tile of the program
    /// and the second one is the matching tile of another array with the given access.
    pub(super) fn tile_definition(
        steps: usize,
        access: KernelParameterAccess,
        body: impl FnOnce(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![128],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };

        let array = ArrayType::new_static(DataType::F32, [256]);
        let parameters =
            [KernelParameterAccess::ReadOnly, access].map(|access| (array.clone(), access, window.clone()));
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(steps)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters.into(), vec![]).unwrap();
        KernelDefinition::trace(call, |(references, _)| body(&references)).unwrap()
    }

    /// Returns the only loop in a test kernel.
    pub(super) fn loop_id<Extension: KernelExtension>(definition: &KernelDefinition<Extension>) -> InstructionId {
        let entry = definition.body().entry_region_ref();
        let (id, _) = entry
            .instructions_in_closure()
            .find(|(_, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        id
    }

    /// Creates a lowering with one block for isolated operation tests without native transport.
    pub(super) fn lowering<'c, 't>(
        mlir_context: &'c Context<'t>,
        thread: KernelValue<'c, 't>,
        threads: KernelValue<'c, 't>,
    ) -> Lowering<'c, 't> {
        Lowering {
            mlir_context,
            location: mlir_context.unknown_location(),
            thread,
            threads,
            register_path: None,
            warp_layout: None,
            split_registers: false,
            native_grid: None,
            grid_order: None,
            drain_threads: None,
            native_f32_atomic_add: false,
            native_tmem_load_reduce: false,
            early_tmem_release: false,
            isolated_atomic: false,
            exponential: Exponential::Default,
            fused_log_add: false,
            row_reduction: RowReduction::Ordered,
            precise_reciprocal: false,
            storage: HashMap::new(),
            tma_descriptors: HashMap::new(),
            instruction_scratch: HashMap::new(),
            prefetched_product: None,
            packed_product: None,
            copy_depth: 1,
            copy_groups: Vec::new(),
            retire_copy_barriers: true,
            completed_copies: Vec::new(),
            pipeline_barriers: None,
            pipeline_groups: 0,
            copy_destinations: HashSet::new(),
            products: Products::default(),
            launch_tmem: HashMap::new(),
            deferred_store: None,
            mma_stages: 1,
            pair_rank: None,
            warp: None,
            active_threads: 0..u32::MAX,
            cluster_rank: None,
            pair_base: None,
            pair_scratch: None,
            first_channel: None,
            synchronization: vec![CtaSynchronization::new(NonZeroU32::new(32).unwrap(), HashMap::new()).unwrap()],
            current_instruction: Some(InstructionId::new(RegionId::new(0), 0)),
            next_barrier: 0,
            cluster_order: ClusterOrder::Global,
            global_accesses: RefCell::default(),
            unjoined_stores: HashSet::new(),
            copy_reads: RefCell::default(),
            local_pipeline: false,
            last_barrier: None,
            last_allocation: None,
            input_claim: None,
            progress: None,
            stream: None,
            #[cfg(feature = "xla")]
            one_sided_fences: true,
            #[cfg(feature = "xla")]
            peers: None,
        }
    }

    /// Returns an empty record for a block with the given `roles` and no tracked storage.
    pub(super) fn synchronization(roles: ProductRoles) -> CtaSynchronization {
        CtaSynchronization::new(NonZeroU32::new(roles.threads()).unwrap(), HashMap::new())
            .unwrap()
            .with_roles(roles)
    }

    /// One operation of a thread that synchronizes with other threads or starts asynchronous work. A barrier consists
    /// of the rank of its block and its logical index. The instructions of one product count as a single site and so do
    /// consecutive scale copies.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) enum Site {
        /// Stop following this thread after it exits.
        Exit,

        /// Set the arrival count for a new barrier.
        Initialize { barrier: [usize; 2], arrivals: usize },

        /// Wait for a barrier phase using block or cluster scope.
        Wait { barrier: [usize; 2], parity: usize, cluster: bool },

        /// Register the bytes that asynchronous transfers must deliver to a barrier.
        Expect { barrier: [usize; 2], bytes: usize },

        /// Signal a barrier with relaxed or release ordering.
        Arrive { barrier: [usize; 2], relaxed: bool },

        /// Signal the selected blocks when the matrix unit finishes reading its left input.
        ReadLeft { barrier: [usize; 2], mask: usize },

        /// Signal the selected blocks when the preceding matrix operations complete.
        Commit { barrier: [usize; 2], mask: usize },

        /// Invalidate a barrier after its last use.
        Retire { barrier: [usize; 2] },

        /// Copy a global tile into shared memory and signal the completion barrier.
        Copy { barrier: [usize; 2], destination: usize },

        /// Copy bytes between shared memory regions and signal the destination barrier.
        Exchange { barrier: [usize; 2], destination: [usize; 2], source: usize, bytes: usize },

        /// Copy scale factors from shared memory to the indicated tensor memory column.
        CopyScales { source: usize, column: usize },

        /// Issue a matrix product with the specified inputs and accumulator column.
        Product { inputs: [usize; 2], column: usize },

        /// Issue an `mma.sync` product. Each input has the address of its array and the index of the element there for
        /// every load from shared memory, in the order of the registers.
        WarpProduct { inputs: [Vec<[usize; 2]>; 2] },

        /// Synchronize the specified number of threads at a named block barrier.
        Join { index: usize, threads: usize },

        /// Choose one lane to issue work for its warp.
        Elect,

        /// Order tensor memory accesses around a synchronization point.
        Fence(Tcgen05FenceKind),

        /// Make shared memory writes visible across memory proxies.
        Publish(SharedSpace),

        /// Wait for all outstanding stores or just their reads from shared memory.
        WaitStores { reads_only: bool },

        /// Wait for reads from older store groups, leaving at most `remaining` groups outstanding.
        ReleaseStores { remaining: usize },

        /// Add a contiguous range of shared memory to global memory with a bulk reduction.
        Contiguous { slot: usize, bytes: usize },

        /// Record an unrecognized synchronization or asynchronous operation for the verifier.
        Other(String),
    }

    /// Follows one thread through an emitted module. Addresses are relative to the shared allocation of the block and
    /// to the first tensor memory column.
    pub(super) struct Thread<'o, 'c, 't> {
        /// Block rank within the cluster.
        rank: usize,

        /// Thread index within the block.
        index: usize,

        /// Shared byte address of the first barrier.
        barriers: usize,

        /// Physical slot index for each logical barrier.
        slots: &'o [u8],

        /// Values already evaluated for this thread.
        values: Vec<(ValueRef<'o, 'c, 't>, usize)>,

        /// Tensor loads and stores that still require a matching wait.
        pending: Vec<Tcgen05WaitKind>,

        /// Synchronization events in program order.
        pub(super) sites: Vec<Site>,

        /// Source of each [`Site::Copy`], as the slot of the global buffer and the byte offset there. It is [`None`]
        /// for a copy with a descriptor.
        pub(super) sources: Vec<Option<[usize; 2]>>,
    }

    impl<'o, 'c, 't> Thread<'o, 'c, 't> {
        /// Bits below the rank of the block in a mapped address, which counts from one.
        const MAPPED: usize = 40;

        /// Computes an integer or an address from the launch arguments. Returns [`None`] if it depends on loaded data.
        fn evaluate(&self, value: ValueRef<'o, 'c, 't>) -> Option<usize> {
            if let Some(&(_, result)) = self.values.iter().rev().find(|(known, _)| *known == value) {
                return Some(result);
            }

            let operation = value.cast::<OperationResultRef>()?.operation().unwrap();
            let input = |index| self.evaluate(operation.operand_value(index).unwrap());
            Some(match operation.name().as_str().unwrap() {
                "arith.constant" => operation.integer_attribute("value").ok()?.signless_value() as usize,
                "arith.index_cast"
                | "arith.index_castui"
                | "arith.extui"
                | "arith.trunci"
                | "llvm.addrspacecast"
                | "llvm.inline_asm"
                | "llvm.inttoptr"
                | "llvm.ptrtoint"
                | "memref.extract_aligned_pointer_as_index" => input(0)?,
                "memref.view" => input(0).unwrap_or(0) + input(1)?,
                "builtin.unrealized_conversion_cast" => {
                    // The slot of a global buffer takes the place of the block in an address.
                    let slot = operation.integer_attribute("mosaic_gpu.from_kernel_arg_idx").ok()?.signless_value();
                    (slot as usize + 1) << Self::MAPPED
                }
                "nvvm.mapa" => input(0)? + ((input(1)? + 1) << Self::MAPPED),
                "llvm.call_intrinsic"
                    if operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.shfl.sync.idx.i32") =>
                {
                    // Every thread of a warp computes the same value for the only broadcast, which is the index of its
                    // warp.
                    assert_eq!([input(0)? as u32, input(2)? as u32, input(3)? as u32], [u32::MAX, 0, 31]);
                    input(1)?
                }
                "memref.load" => {
                    // Both allocations start at zero. The caller supplies the only other loaded value,
                    // the iteration count.
                    0
                }
                "arith.addi" => input(0)?.wrapping_add(input(1)?),
                "arith.andi" => input(0)? & input(1)?,
                "arith.divui" => input(0)? / input(1)?,
                "arith.maxsi" => (input(0)? as i64).max(input(1)? as i64) as usize,
                "arith.minsi" => (input(0)? as i64).min(input(1)? as i64) as usize,
                "arith.minui" => input(0)?.min(input(1)?),
                "arith.muli" => input(0)?.wrapping_mul(input(1)?),
                "arith.ori" => input(0)? | input(1)?,
                "arith.remui" => input(0)? % input(1)?,
                "arith.select" => input(if input(0)? != 0 { 1 } else { 2 })?,
                "arith.shli" => input(0)? << input(1)?,
                "arith.shrui" => input(0)? >> input(1)?,
                "arith.subi" => input(0)?.wrapping_sub(input(1)?),
                "arith.xori" => input(0)? ^ input(1)?,
                "arith.cmpi" => {
                    let (a, b) = (input(0)?, input(1)?);
                    let predicate = operation.integer_attribute("predicate").unwrap().signless_value();
                    usize::from(match predicate {
                        value if value == IntegerComparisonPredicate::Equal as i64 => a == b,
                        value if value == IntegerComparisonPredicate::NotEqual as i64 => a != b,
                        value if value == IntegerComparisonPredicate::UnsignedLessThan as i64 => a < b,
                        value if value == IntegerComparisonPredicate::UnsignedGreaterThanOrEqual as i64 => a >= b,
                        _ => return None,
                    })
                }
                _ => return None,
            })
        }

        /// Adds the loads from shared memory that contribute to `value` to `loads`, in the order of the operands.
        fn shared_loads(&self, value: ValueRef<'o, 'c, 't>, loads: &mut Vec<[usize; 2]>) {
            let Some(result) = value.cast::<OperationResultRef>() else { return };
            let operation = result.operation().unwrap();
            let operands = (0..operation.operand_count()).map(|index| operation.operand_value(index).unwrap());
            if operation.name().as_str() != Ok("memref.load") {
                operands.for_each(|operand| self.shared_loads(operand, loads));
            } else if is_shared(operation.operand_value(0).unwrap()) {
                loads.push([0, 1].map(|index| self.evaluate(operation.operand_value(index).unwrap()).unwrap()));
            }
        }

        /// Splits an address into the rank of its block and the offset there.
        fn locate(&self, value: ValueRef<'o, 'c, 't>) -> [usize; 2] {
            let address = self.evaluate(value).unwrap();
            let block = (address >> Self::MAPPED).checked_sub(1).unwrap_or(self.rank);
            [block, address & ((1 << Self::MAPPED) - 1)]
        }

        /// Finds the logical index of a completion barrier.
        fn barrier(&self, value: ValueRef<'o, 'c, 't>) -> [usize; 2] {
            let [block, address] = self.locate(value);
            let slot = (address - self.barriers) / 8;
            [block, self.slots.iter().position(|&index| usize::from(index) == slot).unwrap()]
        }

        /// Records the sites of `operation` in execution order. If a predicate depends on data, both branches run, so
        /// that no site can hide there.
        fn run(&mut self, operation: OperationRef<'o, 'c, 't>) {
            if self.sites.last() == Some(&Site::Exit) {
                return;
            }

            let operand = |index| operation.operand_value(index).unwrap();
            let value = |thread: &Self, index| thread.evaluate(operand(index)).unwrap();
            let intrinsic = operation.string_attribute("intrin");
            let kind = operation.name();
            let name = match &intrinsic {
                Ok(name) => name.string().as_str().unwrap(),
                Err(_) => kind.as_str().unwrap(),
            };
            match name {
                "scf.if" => {
                    let taken = self.evaluate(operand(0));
                    for (index, skipped) in [(0, Some(false)), (1, Some(true))] {
                        if taken.map(|taken| taken != 0) != skipped {
                            self.run_region(operation, index);
                        }
                    }
                }
                "scf.for" => {
                    let block = operation.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                    let [start, end, step] = [0, 1, 2].map(|index| value(self, index));
                    for iteration in (start..end).step_by(step) {
                        self.values.push((block.argument(0).unwrap().as_ref(), iteration));
                        self.run_region(operation, 0);
                        self.values.pop();
                    }
                }
                "scf.while" => {
                    self.run_region(operation, 0);
                    self.run_region(operation, 1);
                }
                "nvvm.elect.sync" => {
                    // Split products elect once before their loop, without a mask. Their expected sites do not list
                    // that election.
                    if operation.operand_count() == 1 {
                        assert_eq!(value(self, 0) as u32, u32::MAX);
                        self.sites.push(Site::Elect);
                    }
                    self.values
                        .push((operation.result(0).unwrap().as_ref(), usize::from(self.index.is_multiple_of(32))));
                }
                "nvvm.mbarrier.init" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Initialize { barrier, arrivals: value(self, 1) });
                }
                "nvvm.mbarrier.try_wait.parity" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Wait { barrier, parity: value(self, 1), cluster: false });
                }
                "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Wait { barrier, parity: value(self, 1), cluster: true });
                }
                "nvvm.mbarrier.arrive.expect_tx" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Expect { barrier, bytes: value(self, 1) });
                }
                "llvm.nvvm.mbarrier.arrive.shared"
                | "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster"
                | "llvm.nvvm.mbarrier.arrive.relaxed.scope.cluster.space.cluster" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Arrive { barrier, relaxed: name.contains(".relaxed.") });
                }
                "nvvm.mbarrier.inval" => self.sites.push(Site::Retire { barrier: self.barrier(operand(0)) }),
                "llvm.nvvm.tcgen05.commit.smem.a.read.cg1" | "llvm.nvvm.tcgen05.commit.smem.a.read.mc.cg2" => {
                    let barrier = self.barrier(operand(0));
                    let mask = if name.ends_with(".cg1") { 1 << self.rank } else { value(self, 1) };
                    self.sites.push(Site::ReadLeft { barrier, mask });
                }
                "nvvm.tcgen05.commit" => {
                    let barrier = self.barrier(operand(0));
                    let mask = if operation.operand_count() == 1 { 1 << self.rank } else { value(self, 1) };
                    self.sites.push(Site::Commit { barrier, mask });
                }
                "nvvm.cp.async.bulk.shared.cluster.global" => {
                    let [_, destination] = self.locate(operand(0));
                    self.sites.push(Site::Copy { barrier: self.barrier(operand(2)), destination });
                    self.sources.push(Some(self.locate(operand(1))));
                }
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                    let [_, destination] = self.locate(operand(0));
                    // The barrier follows the coordinates and precedes any multicast mask.
                    let slot =
                        operation.dense_integer_32_array_attribute_segment_range("operandSegmentSizes", 3).unwrap();
                    assert_eq!(slot.len(), 1);
                    let barrier = self.barrier(operand(slot.start));
                    self.sites.push(Site::Copy { barrier, destination });
                    self.sources.push(None);
                }
                "nvvm.cp.async.bulk.shared.cluster.shared.cta" => {
                    self.sites.push(Site::Exchange {
                        barrier: self.barrier(operand(2)),
                        destination: self.locate(operand(0)),
                        source: value(self, 1),
                        bytes: value(self, 3),
                    });
                }
                "nvvm.tcgen05.cp" => {
                    if !matches!(self.sites.last(), Some(Site::CopyScales { .. })) {
                        let source = (value(self, 1) & 0x3fff) << 4;
                        self.sites.push(Site::CopyScales { source, column: value(self, 0) });
                    }
                }
                name if name.starts_with("llvm.nvvm.tcgen05.mma.shared") || name == "llvm.nvvm.tcgen05.mma.tensor" => {
                    let column = value(self, 0);
                    if !matches!(self.sites.last(), Some(Site::Product { column: last, .. }) if *last == column) {
                        let left = value(self, 1);
                        let left = if name == "llvm.nvvm.tcgen05.mma.tensor" { left } else { (left & 0x3fff) << 4 };
                        let right = (value(self, 2) & 0x3fff) << 4;
                        self.sites.push(Site::Product { inputs: [left, right], column });
                    }
                }
                name if name.starts_with("llvm.nvvm.mma.m16n8k16.row.col") => {
                    // The sums follow four registers of the left-hand side input and two of the other one.
                    let inputs = [0..4, 4..6].map(|registers| {
                        let mut loads = Vec::new();
                        registers.for_each(|index| self.shared_loads(operand(index), &mut loads));
                        loads
                    });
                    self.sites.push(Site::WarpProduct { inputs });
                }
                "llvm.nvvm.barrier.cta.sync.count" => {
                    self.sites.push(Site::Join { index: value(self, 0), threads: value(self, 1) });
                }
                "nvvm.tcgen05.fence" => {
                    let kind = operation.attribute("kind").unwrap().unwrap();
                    let kind = kind.cast::<Tcgen05FenceKindAttributeRef>().unwrap().value().unwrap();
                    if kind == Tcgen05FenceKind::Before {
                        assert!(self.pending.is_empty(), "pending tensor accesses before synchronization");
                    }
                    self.sites.push(Site::Fence(kind));
                }
                "nvvm.fence.proxy" => {
                    let space = operation.attribute("space").unwrap().unwrap();
                    let space = space.cast::<SharedSpaceAttributeRef>().unwrap();
                    self.sites.push(Site::Publish(space.value().unwrap()));
                }
                "nvvm.cp.async.bulk.wait_group" => {
                    let remaining = operation.integer_attribute("group").unwrap().signless_value() as usize;
                    if remaining == 0 {
                        self.sites.push(Site::WaitStores { reads_only: operation.has_attribute("read") });
                    } else {
                        assert!(operation.has_attribute("read"));
                        self.sites.push(Site::ReleaseStores { remaining });
                    }
                }
                "llvm.inline_asm"
                    if operation
                        .string_attribute("asm_string")
                        .unwrap()
                        .string()
                        .as_str()
                        .unwrap()
                        .starts_with("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 ") =>
                {
                    let slot = value(self, 1);
                    let bytes = value(self, 2);
                    self.sites.push(Site::Contiguous { slot, bytes });
                }
                "nvvm.exit" => {
                    assert!(self.pending.is_empty());
                    self.sites.push(Site::Exit);
                }
                "nvvm.tcgen05.ld" => self.pending.push(Tcgen05WaitKind::Load),
                "nvvm.tcgen05.st" => self.pending.push(Tcgen05WaitKind::Store),
                "nvvm.tcgen05.wait" => {
                    let kind = operation.attribute("kind").unwrap().unwrap();
                    let kind = kind.cast::<Tcgen05WaitKindAttributeRef>().unwrap().value().unwrap();
                    self.pending.retain(|&access| access != kind);
                }
                name if ["barrier", "cluster", "cp.async", "fence", "tcgen05"].iter().any(|s| name.contains(s)) => {
                    self.sites.push(Site::Other(name.to_owned()));
                }
                _ => {}
            }
        }

        /// Records the sites of one region of `operation`, which can be absent.
        fn run_region(&mut self, operation: OperationRef<'o, 'c, 't>, index: usize) {
            for block in operation.region(index).unwrap().blocks().unwrap() {
                for operation in block.unwrap().operations().unwrap() {
                    self.run(operation.unwrap());
                }
            }
        }
    }

    /// Returns the synchronization and asynchronous work of one thread in a sequence of launch operations.
    ///
    /// `barriers` is the byte offset of the first barrier and `slots` maps each logical barrier to its physical slot.
    /// A loop with a dynamic trip count uses the supplied `limit` in place of its runtime value.
    pub(super) fn thread_sites<'o, 'c, 't>(
        body: BlockRef<'o, 'c, 't>,
        operations: &[OperationRef<'o, 'c, 't>],
        rank: usize,
        index: usize,
        barriers: usize,
        slots: &'o [u8],
        limit: Option<(ValueRef<'o, 'c, 't>, usize)>,
    ) -> Vec<Site> {
        run_thread(body, operations, rank, index, barriers, slots, limit).sites
    }

    /// Follows one thread like [`thread_sites`] and also returns the sources of its copies.
    pub(super) fn run_thread<'o, 'c, 't>(
        body: BlockRef<'o, 'c, 't>,
        operations: &[OperationRef<'o, 'c, 't>],
        rank: usize,
        index: usize,
        barriers: usize,
        slots: &'o [u8],
        limit: Option<(ValueRef<'o, 'c, 't>, usize)>,
    ) -> Thread<'o, 'c, 't> {
        let mut values = vec![(body.argument(0).unwrap().as_ref(), rank), (body.argument(3).unwrap().as_ref(), index)];
        // The block IDs above are ranks within the first cluster. Bind its program coordinate as well so a predicate
        // combining an issuer election and a masked tile can be evaluated.
        if let Ok(cluster) = body.argument(12) {
            values.push((cluster.as_ref(), 0));
        }
        values.extend(limit);
        let (pending, sites, sources) = (Vec::new(), Vec::new(), Vec::new());
        let mut thread = Thread { rank, index, barriers, slots, values, pending, sites, sources };
        for &operation in operations {
            thread.run(operation);
        }

        thread
    }

    /// Evaluates one integer expression with the supplied values for block arguments and loaded data.
    pub(super) fn evaluate<'o, 'c, 't>(
        value: ValueRef<'o, 'c, 't>,
        values: Vec<(ValueRef<'o, 'c, 't>, usize)>,
    ) -> usize {
        let (pending, sites, sources) = (Vec::new(), Vec::new(), Vec::new());
        let thread = Thread { rank: 0, index: 0, barriers: 0, slots: &[], values, pending, sites, sources };
        thread.evaluate(value).unwrap()
    }

    /// Returns the operation that produced the given SSA result.
    pub(super) fn producer<'o, 'c, 't>(value: ValueRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        value.cast::<OperationResultRef>().unwrap().operation().unwrap()
    }

    /// Returns the operations on each path of the outermost branch in `module` whose condition is the vote of a warp
    /// that no column is masked. The first path runs if the vote succeeds. Selections on the other path can branch
    /// again on the same vote.
    #[track_caller]
    pub(super) fn proven_paths<'o, 'c, 't>(module: &'o Module<'c, 't>) -> [Vec<OperationRef<'o, 'c, 't>>; 2] {
        let branch = operations(module)
            .into_iter()
            .find(|operation| {
                is_named(operation, "scf.if")
                    && operation
                        .operand_value(0)
                        .unwrap()
                        .cast::<OperationResultRef>()
                        .is_some_and(|vote| is_named(&vote.operation().unwrap(), "llvm.nvvm.vote.all.sync"))
            })
            .unwrap();
        [0, 1].map(|region| {
            let mut path = Vec::new();
            for block in branch.region(region).unwrap().blocks().unwrap() {
                for operation in block.unwrap().operations().unwrap() {
                    operation.unwrap().walk(WalkOrder::PreOrder, |operation| {
                        path.push(operation);
                        WalkResult::Advance
                    });
                }
            }
            path
        })
    }

    /// Returns the value whose sign bit a signed maximum or minimum flips, or `value` itself if nothing flips it.
    pub(super) fn unflipped<'o, 'c, 't>(mut value: ValueRef<'o, 'c, 't>) -> ValueRef<'o, 'c, 't> {
        while let Some(result) = value.cast::<OperationResultRef>()
            && result.operation().unwrap().name().as_str() == Ok("arith.xori")
        {
            value = producer(value).operand_value(0).unwrap();
        }
        value
    }

    /// Returns the value of an integer or index constant used as an operand.
    pub(super) fn integer_constant(value: ValueRef<'_, '_, '_>) -> i64 {
        producer(value).integer_attribute("value").unwrap().signless_value()
    }

    /// Returns the sum of the constants that the last additions to an address or a descriptor contribute.
    pub(super) fn constant_offset(mut value: ValueRef<'_, '_, '_>) -> i64 {
        let mut offset = 0;
        loop {
            let operation = producer(value);
            match operation.name().as_str().unwrap() {
                "arith.addi" => match producer(operation.operand_value(1).unwrap()).integer_attribute("value") {
                    Ok(constant) => offset += constant.signless_value(),
                    Err(_) => return offset,
                },
                "llvm.inttoptr" | "llvm.ptrtoint" => {}
                _ => return offset,
            }

            value = operation.operand_value(0).unwrap();
        }
    }

    /// Checks that the block rank comparison guards the access and returns the other condition.
    fn assert_pair_leader<'o, 'c, 't>(predicate: OperationRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        assert_eq!(predicate.name().as_str(), Ok("arith.andi"));
        let leader = producer(predicate.operand_value(1).unwrap());
        assert_eq!(leader.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(
            leader.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64,
        );
        let rank = producer(leader.operand_value(0).unwrap());
        assert_eq!(rank.name().as_str(), Ok("arith.remui"));
        assert_eq!(rank.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
        assert_eq!(integer_constant(rank.operand_value(1).unwrap()), 2);
        assert_eq!(integer_constant(leader.operand_value(1).unwrap()), 0);
        producer(predicate.operand_value(0).unwrap())
    }

    /// Checks the LLVM read-modify-write operation or the direct PTX update and returns its guard.
    fn assert_atomic_update<'o, 'c, 't>(
        module: &'o Module<'c, 't>,
        bin_op: Option<i64>,
        isolated: bool,
        bytes: i64,
    ) -> OperationRef<'o, 'c, 't> {
        let atomic = if let Some(bin_op) = bin_op {
            let [] = named_operations(module, "llvm.inline_asm");
            let [atomic] = named_operations(module, "llvm.atomicrmw");
            assert_eq!(atomic.integer_attribute("bin_op").unwrap().signless_value(), bin_op);
            assert_eq!(atomic.integer_attribute("ordering").unwrap().signless_value(), if isolated { 2 } else { 7 });
            assert_eq!(atomic.string_attribute("syncscope").unwrap().string().as_str(), Ok("device"));
            assert_eq!(atomic.integer_attribute("alignment").unwrap().signless_value(), bytes);
            atomic
        } else {
            let [] = named_operations(module, "llvm.atomicrmw");
            let [atomic] = named_operations(module, "llvm.inline_asm");
            assert!(atomic.has_attribute("has_side_effects"));
            assert_eq!(atomic.string_attribute("constraints").unwrap().string().as_str(), Ok("=f,l,f,~{memory}"));
            assert_eq!(
                atomic.string_attribute("asm_string").unwrap().string().as_str(),
                Ok(if isolated {
                    "atom.relaxed.gpu.global.add.noftz.f32 $0, [$1], $2;"
                } else {
                    "fence.sc.gpu;\natom.acquire.gpu.global.add.noftz.f32 $0, [$1], $2;"
                }),
            );
            atomic
        };
        assert_eq!(atomic.operand_value(0).unwrap().r#type().unwrap().to_string(), "!llvm.ptr<1>");

        let guard = atomic.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        guard
    }

    /// Shared buffers use address space 3. Global buffers use the default address space.
    pub(super) fn is_shared(value: KernelValue<'_, '_>) -> bool {
        let memref = value.r#type().unwrap().cast::<MemRefTypeRef>().unwrap();
        memref
            .memory_space()
            .unwrap()
            .and_then(|space| space.cast::<IntegerAttributeRef>())
            .is_some_and(|space| space.signless_value() == 3)
    }

    /// Returns the slot of a global buffer in the native buffer list.
    pub(super) fn global_slot(value: ValueRef<'_, '_, '_>) -> i64 {
        producer(value).integer_attribute("mosaic_gpu.from_kernel_arg_idx").unwrap().signless_value()
    }

    /// Returns the global loads and stores in the order emitted, ignoring copies between shared buffers.
    fn global_accesses(module: &Module<'_, '_>) -> Vec<&'static str> {
        let mut accesses = Vec::new();
        for operation in operations(module) {
            match operation.name().as_str().unwrap() {
                "memref.load" if !is_shared(operation.operand_value(0).unwrap()) => accesses.push("load"),
                "memref.store" if !is_shared(operation.operand_value(1).unwrap()) => accesses.push("store"),
                _ => {}
            }
        }
        accesses
    }

    /// Extracts a small structural snapshot of native control flow, independent of SSA printer numbering.
    fn control_snapshot(module: &Module<'_, '_>) -> Vec<String> {
        let mut names = Vec::new();
        for operation in operations(module) {
            let name = operation.name();
            let name = name.as_str().unwrap();
            if matches!(name, "gpu.launch" | "gpu.barrier" | "gpu.terminator" | "scf.for" | "scf.while" | "scf.if") {
                names.push(name.to_owned());
            }
        }
        names
    }

    /// Returns the number of loops around an operation in the launch body.
    fn enclosing_loops(operation: OperationRef<'_, '_, '_>) -> usize {
        successors(operation.parent_operation().unwrap(), |parent| parent.parent_operation().unwrap())
            .filter(|parent| matches!(parent.name().as_str().unwrap(), "scf.for" | "scf.while"))
            .count()
    }

    /// Renders the launch body without the host buffer loads or block argument list.
    fn launch_body(module: &Module<'_, '_>) -> String {
        let [launch] = named_operations(module, "gpu.launch");
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        block
            .to_string()
            .lines()
            .skip(1)
            .map(|line| line.strip_prefix("  ").unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    /// Restores a serialized module in the supplied fresh context and verifies the restored operations.
    pub(super) fn deserialize<'c, 't>(restored_context: &'c Context<'t>, bytes: &[u8]) -> Module<'c, 't> {
        restored_context.allow_unregistered_dialects();
        for dialect in [
            DialectHandle::arith().unwrap(),
            DialectHandle::cf().unwrap(),
            DialectHandle::math().unwrap(),
            DialectHandle::scf().unwrap(),
            DialectHandle::vector().unwrap(),
            DialectHandle::mosaic_gpu().unwrap(),
            DialectHandle::func().unwrap(),
            DialectHandle::gpu().unwrap(),
            DialectHandle::llvm().unwrap(),
            DialectHandle::memref().unwrap(),
        ] {
            restored_context.load_dialect(dialect).unwrap();
        }

        let restored = restored_context.parse_module_from_bytes(bytes).unwrap();
        assert_eq!(mosaic_gpu_serde_version(&restored), Ok(Some(i64::from(MOSAIC_GPU_SERDE_VERSION))));
        restored_context.load_dialect(DialectHandle::nvgpu().unwrap()).unwrap();
        restored_context.load_dialect(DialectHandle::nvvm().unwrap()).unwrap();

        let manager = mosaic_gpu_serde_pass_manager(restored_context, false, None).unwrap();
        assert!(manager.run(&restored.as_operation().unwrap()).is_success());
        assert!(restored.verify().unwrap());
        restored
    }

    /// Serializes the source in place and verifies it in a fresh context with the runtime's dialect loading order.
    pub(super) fn assert_serializes(module: &Module<'_, '_>) {
        deserialize(&Context::new(), &serialize(module).unwrap());
    }

    /// Verifies and lowers a definition for the default test target before serialization.
    pub(super) fn lower_module<'c, 't>(mlir_context: &'c Context<'t>, definition: &KernelDefinition) -> Module<'c, 't> {
        let verified = definition.verify().unwrap();
        module(mlir_context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap()
            .into_module()
    }

    /// Returns the operation that waits for a barrier which any of the cooperating `blocks` can complete.
    pub(super) fn completion_wait(blocks: usize) -> &'static str {
        if blocks == 1 {
            "nvvm.mbarrier.try_wait.parity"
        } else {
            "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta"
        }
    }

    /// Verifies serialization and returns the original lowering before serialization rewrites it in place.
    pub(super) fn render_module(definition: &KernelDefinition) -> String {
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, definition);
        let rendering = module.to_string();
        assert_serializes(&module);
        rendering
    }

    /// Returns the failing operation and the reason for rejection.
    pub(super) fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let verified = definition.verify().unwrap();
        let result = Plan::new(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default());
        match result.map_err(Error::into_cause) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// Copies a complete parameter into separate scratch allocations to isolate descriptor limits.
    pub(super) fn tma_definition(copies: usize) -> KernelDefinition {
        let shape = [64];
        let r#type = ArrayType::new_static(DataType::F32, shape);
        let parameter = KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            for _ in 0..copies {
                let destination = context.scratch::<f32>(shape, 16)?;
                let token = context.async_copy(&references[0], &destination)?;
                context.wait(&token)?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Builds explicit allocations so compiler ownership and live column limits are tested independently of MMA.
    pub(super) fn tmem_definition(grid: Grid, columns: &[u16]) -> KernelDefinition<GpuOperation> {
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
                            Extension(Tmem(
                                TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 }.into(),
                            )),
                            vec![],
                            &[],
                        )?
                        .remove(0),
                );
            }

            for allocation in allocations {
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[allocation])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Keeps the loop live by comparing its output coordinate with zero.
    pub(super) fn dimension_loop(replace_coordinate: bool) -> KernelDefinition {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::new_static(DataType::Boolean, [2]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = coordinates[0].context().clone();
            let types = vec![coordinates[0].r#type().into_owned(); 2];
            let (_, condition) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| Ok(vec![inputs[0].context().lift(ArrayIrValue::Array(Array::scalar(true)?))?]),
                types.clone(),
            )?;
            let (_, body) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| {
                    if replace_coordinate { Ok(vec![inputs[1].clone(), inputs[0].clone()]) } else { Ok(inputs) }
                },
                types,
            )?;
            let outputs = context.bind(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1)?),
                vec![condition, body],
                &[coordinates[0].clone(), coordinates[0].clone()],
            )?;

            // Writing a comparison of the loop result keeps the loop live.
            let equal = context.compare_dimension(&outputs[0], ComparisonDirection::Equal, 0)?;
            references[0].write(&equal.reshape([1])?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Returns a call that reads complete inputs and writes one matrix of shape `[rows, columns]` at each grid point.
    /// Parallel programs write separate rows and sequential steps write separate columns.
    fn matrix_call(
        inputs: &[ArrayType],
        [rows, columns]: [usize; 2],
        programs: usize,
        steps: usize,
    ) -> KernelCallOperation {
        let grid = Grid::new(vec![GridAxis::parallel(programs), GridAxis::sequential(steps)]).unwrap();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![rows, columns],
            boundary: BoundaryPolicy::InBounds,
            indices: (0..2).map(MappingExpression::GridCoordinate).collect(),
        };
        let output = ArrayType::new_static(DataType::F32, [programs * rows, steps * columns]);
        let parameters = inputs
            .iter()
            .map(|input| (input.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
            .chain([(output, KernelParameterAccess::WriteOnly, window)])
            .collect();
        KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap()
    }

    /// Checks a byte against the requested dimension bounds.
    pub(super) fn scalar_extent_definition(bounds: DimensionBounds) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_constant(ArrayIrValue::Array(Array::scalar(3u8).unwrap()));
        let operation = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
        builder.add_instruction(operation, vec![], vec![input], None).unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
    }

    /// Loads two elements at `start` in the selected view of a four-element input, padding with −1.
    pub(super) fn tile_load_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
        let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
        let operation = TileLoadOperation::new(vec![2], boundary).unwrap().with_transforms(transforms);
        let tile = builder.add_instruction(operation, vec![], vec![inputs[0], start, other], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    #[test]
    fn test_role_paths() {
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Matrix, 6..7)?;
            roles.assign(WarpRole::Rows, 0..5)?;
            roles.assign(WarpRole::Copy, 7..8)?;
            roles.assign(WarpRole::Store, 5..6)
        })
        .unwrap();
        assert_eq!(role_paths(&layout, 0..128), once(0..128).collect::<Vec<_>>());
        assert_eq!(role_paths(&layout, 128..256), [128..160, 160..192, 192..224, 224..256]);
        let threads = register_paths(&[192, 64], 128)
            .into_iter()
            .flat_map(|path| role_paths(&layout, path))
            .flatten()
            .collect::<Vec<_>>();
        assert_eq!(threads, (0..256).collect::<Vec<_>>());
    }

    #[test]
    fn test_register_paths() {
        assert!(register_paths(&[], 128).is_empty());
        assert_eq!(register_paths(&[128, 128], 128), once(0..256).collect::<Vec<_>>());
        assert_eq!(register_paths(&[192, 192, 72, 56], 128), [0..256, 256..384, 384..512]);
        assert_eq!(register_paths(&[24, 128, 232, 128], 128), [0..128, 128..256, 256..384, 384..512]);
        assert_eq!(register_paths(&[24, 24, 128, 24], 32), [0..64, 64..96, 96..128]);
    }

    #[test]
    fn test_module() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        assert_eq!(definition.interpret(vec![Array::scalar(7i32).unwrap()], 1), Ok(vec![Array::scalar(7i32).unwrap()]));
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, buffer_types, parameter_slots: slots, shared_memory_bytes: shared, .. } = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_eq!(buffer_types, vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(slots, vec![1]);
        assert_eq!(shared, 4);
        assert_eq!(
            launch_body(&module),
            indoc! {"
                %26 = memref.get_global @dynamic_smem : memref<0xi8, 3>
                %c0 = arith.constant 0 : index
                %view = memref.view %26[%c0][] : memref<0xi8, 3> to memref<1xi32, 3>
                %c0_4 = arith.constant 0 : index
                %c0_5 = arith.constant 0 : index
                %c32_6 = arith.constant 32 : index
                %c1_7 = arith.constant 1 : index
                scf.for %arg14 = %arg5 to %c1_7 step %c32_6 {
                  %true = arith.constant true
                  %27 = scf.if %true -> (i32) {
                    %28 = memref.load %24[%c0_5] : memref<1xi32>
                    scf.yield %28 : i32
                  } else {
                    %c0_i32 = arith.constant 0 : i32
                    scf.yield %c0_i32 : i32
                  }
                  memref.store %27, %view[%arg14] : memref<1xi32, 3>
                }
                gpu.barrier
                %c32_8 = arith.constant 32 : index
                %c1_9 = arith.constant 1 : index
                scf.for %arg14 = %arg5 to %c1_9 step %c32_8 {
                  %27 = memref.load %view[%arg14] : memref<1xi32, 3>
                  %true = arith.constant true
                  scf.if %true {
                    memref.store %27, %24[%c0_5] : memref<1xi32>
                  }
                }
                gpu.barrier
                gpu.terminator
            "},
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_module_empty_and_sequential_grids() {
        for (extent, expected) in
            [(0, vec!["gpu.launch", "gpu.terminator"]), (2, vec!["gpu.launch", "scf.for", "gpu.terminator"])]
        {
            let grid = Grid::new(vec![GridAxis::sequential(extent)]).unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let LoweredKernel { module, buffer_types, parameter_slots: slots, shared_memory_bytes: shared, .. } =
                module(
                    &mlir_context,
                    &verified,
                    &Target::new(9, 0).unwrap(),
                    &Options::default(),
                    &KernelSchedule::default(),
                )
                .unwrap();
            assert_eq!(buffer_types, Vec::<ArrayType>::new());
            assert_eq!(slots, Vec::<usize>::new());
            assert_eq!(shared, 0);
            assert_eq!(control_snapshot(&module), expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_mixed_grid_coordinates() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3), GridAxis::parallel(4)]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::new_static(DataType::I32, [2, 3, 4]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1, 1, 1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: (0..3).map(MappingExpression::GridCoordinate).collect(),
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[0].write(&references[0].read()?)).unwrap();
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // The last parallel axis varies fastest. The middle coordinate comes from a loop inside each block.
        let operations = operations(&module);
        let coordinates = operations
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.remui"))
            .take(2)
            .collect::<Vec<_>>();
        let [column, row] = coordinates[..] else { panic!("expected two parallel axes") };
        let block = column.operand_value(0).unwrap();
        assert_eq!(block.cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
        assert_eq!(integer_constant(column.operand_value(1).unwrap()), 4);
        let quotient = producer(row.operand_value(0).unwrap());
        assert_eq!(quotient.name().as_str(), Ok("arith.divui"));
        assert_eq!(quotient.operand_value(0).unwrap(), block);
        assert_eq!(integer_constant(quotient.operand_value(1).unwrap()), 4);
        assert_eq!(integer_constant(row.operand_value(1).unwrap()), 2);

        let sequence = operations.iter().find(|operation| operation.name().as_str() == Ok("scf.for")).unwrap();
        assert_eq!([0, 1, 2].map(|index| integer_constant(sequence.operand_value(index).unwrap())), [0, 3, 1]);
        let step = sequence.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().argument(0).unwrap();
        let starts = operations
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.minui"))
            .step_by(2)
            .take(3)
            .map(|operation| {
                let start = producer(operation.operand_value(0).unwrap());
                assert_eq!(start.name().as_str(), Ok("arith.muli"));
                assert_eq!(integer_constant(start.operand_value(1).unwrap()), 1);
                start.operand_value(0).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(starts, [row.result(0).unwrap().as_ref(), step.as_ref(), column.result(0).unwrap().as_ref()]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_launch_dependents() {
        /// The first tile store must precede the signal when the caller selects the second store.
        #[kernel(crate = "ryft_kernels")]
        fn double(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
            let tiles = values.tiles([4]).pad(0.0);
            let first = tiles.load([0u32]);
            let second = tiles.load([1u32]);
            tiles.store([0u32], first + first);
            tiles.store([1u32], second + second);
        }

        let definition = double::definition(&ArrayType::new_static(DataType::F32, [8])).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let mut keys = Vec::new();
        for index in 0..2 {
            let store = work.entry().store(index).unwrap();
            let choice = Schedule::ordinary(&work).with_dependent_launch(&store).unwrap();
            let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(choice));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(
                report.settings()["launch_dependents"],
                KernelSetting::Applied(format!("before {}", store.instruction())),
            );
            keys.push(Compiler.code_generation_key(&target, &options, &report).unwrap());

            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let bytes = serialize(&module).unwrap();
            let restored = deserialize(&context, &bytes);
            assert!(restored.as_operation().unwrap().has_attribute("mosaic_gpu.uses_pdl"));
            let mut stores = 0;
            let mut events = Vec::new();
            for operation in operations(&restored) {
                match operation.name().as_str().unwrap() {
                    "llvm.call_intrinsic" => {
                        let name = operation.string_attribute("intrin").unwrap().string().to_string();
                        events.push((name, stores));
                    }
                    "memref.load" if !is_shared(operation.operand_value(0).unwrap()) => assert!(!events.is_empty()),
                    "memref.store" if !is_shared(operation.operand_value(1).unwrap()) => stores += 1,
                    _ => {}
                }
            }
            assert_eq!(stores, 2);
            assert_eq!(
                events,
                [
                    ("llvm.nvvm.griddepcontrol.wait".to_owned(), 0),
                    ("llvm.nvvm.griddepcontrol.launch.dependents".to_owned(), index),
                ]
            );
        }
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn test_module_persistent_workers() {
        let grid = Grid::new(vec![GridAxis::parallel(7), GridAxis::sequential(2)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(3).unwrap());
        for (blocks, index) in [(1, 0), (2, 12)] {
            let options =
                Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let LoweredKernel { module, launch, .. } = module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [operation] = named_operations(&module, "gpu.launch");
            assert_eq!(launch.blocks_per_cluster(), blocks);
            assert_eq!(integer_constant(operation.operand_value(1).unwrap()), i64::from(3 * blocks));

            // The first worker visits 0, 3 and 6. All workers run both sequential steps on each visit.
            let [programs, steps] = named_operations(&module, "scf.for");
            let first = programs.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap();
            assert_eq!(first.argument_index(), index);
            assert_eq!(integer_constant(programs.operand_value(1).unwrap()), 7);
            assert_eq!(integer_constant(programs.operand_value(2).unwrap()), 3);
            assert_eq!(integer_constant(steps.operand_value(1).unwrap()), 2);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_repeated_products() {
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let context = Context::new();
        for (blocks, operation, inputs, expected) in [
            (
                1,
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))),
                vec![
                    ArrayType::new_static(DataType::BF16, [128, 256]),
                    ArrayType::new_static(DataType::BF16, [256, 256]),
                ],
                vec![256, 128],
            ),
            (
                2,
                KernelOperation::Extension(GpuOperation::BlockScaledMatmul),
                vec![
                    ArrayType::new_static(DataType::F8E4M3FN, [256, 32]),
                    ArrayType::new_static(DataType::F8E4M3FN, [32, 256]),
                    ArrayType::new_static(DataType::F8E8M0FNU, [256, 1]),
                    ArrayType::new_static(DataType::F8E8M0FNU, [256, 1]),
                ],
                vec![256, 32, 32],
            ),
        ] {
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            // An axis with one step needs no loop.
            for steps in [1, 2] {
                let call = matrix_call(&inputs, [128 * blocks as usize, 256], 2, steps);
                let definition = KernelDefinition::trace(call, |(references, _)| {
                    let (output, inputs) = references.split_last().unwrap();
                    let inputs = inputs.iter().map(|input| input.read()).collect::<Result<Vec<_>, _>>()?;
                    let product = output.context().bind(operation.clone(), vec![], &inputs)?;
                    output.write(&product[0])
                })
                .unwrap();
                let kernel = definition.verify().unwrap();
                let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
                let ordinary = Options::default().with_mma(Mma::Tmem);
                let dynamic = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
                let dynamic = ordinary.clone().with_loop_schedule(LoopSchedule::Explicit(dynamic));
                let schedule = KernelSchedule::new();
                let persistent = schedule.with_persistent_workers(NonZeroUsize::MIN);
                for (options, schedule, loops) in
                    [(&ordinary, &schedule, 0), (&ordinary, &persistent, 1), (&dynamic, &schedule, 1)]
                {
                    let LoweredKernel { module, launch: resolved, .. } =
                        module(&context, &kernel, &target, options, schedule).unwrap();
                    assert_eq!(resolved, launch);

                    let mut widths = Vec::new();
                    let mut products = 0;
                    let mut releases = 0;
                    for operation in operations(&module) {
                        match operation.name().as_str().unwrap() {
                            "nvvm.tcgen05.alloc" => {
                                widths.push(integer_constant(operation.operand_value(1).unwrap()));
                                assert_eq!((enclosing_loops(operation), products), (0, 0));
                            }
                            "nvvm.tcgen05.relinquish_alloc_permit" => {
                                // No loop repeats the allocations, so the last one ends the permit.
                                assert_eq!((widths.len(), products), (expected.len(), 0));
                            }
                            "nvvm.tcgen05.commit" => {
                                products += 1;
                                assert_eq!((enclosing_loops(operation), releases), (loops + steps - 1, 0));
                            }
                            "nvvm.tcgen05.dealloc" => {
                                releases += 1;
                                assert_eq!(enclosing_loops(operation), 0);
                            }
                            _ => {}
                        }
                    }

                    // Another allocation in the next program or step would increase the width back to 256.
                    assert_eq!(widths, expected);
                    assert_ne!(products, 0);
                    assert_eq!(releases, expected.len());
                    assert_serializes(&module);
                }
            }
        }
    }

    #[test]
    fn test_module_repeated_scratch_and_tensor_memory() {
        // Each program copies its left-hand side input into scratch storage. Programs that run in the same block share
        // the explicit allocation of 32 columns, but the sequential steps of a single program allocate it again. With
        // 64 rows per block, every thread loads only half of a row, also from a shared allocation. With 128 rows, it
        // loads a quarter of two rows from each half. The block keeps its permit while it can allocate again.
        let context = Context::new();
        for (blocks, block_rows) in [(1, 128), (2, 128), (1, 64), (2, 64)] {
            let rows = block_rows * blocks as usize;
            let inputs = [[rows, 16], [16, 32]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
            let definition = KernelDefinition::trace(matrix_call(&inputs, [rows, 32], 3, 2), |(references, _)| {
                let context = references[0].context();
                let scratch = context.scratch::<bf16>([rows, 16], 16)?;
                let token = context.async_copy(&references[0], &scratch)?;
                context.wait(&token)?;
                let left = ValueProjection::<ArrayType>::into_projected(scratch.read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                references[2].write(tmem_matmul(&left, &right)?.value())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let ordinary =
                Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let dynamic = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
            let dynamic = ordinary.clone().with_loop_schedule(LoopSchedule::Explicit(dynamic));
            let schedule = KernelSchedule::new();
            let persistent = schedule.with_persistent_workers(NonZeroUsize::new(2).unwrap());
            for (options, schedule, loops, shared) in
                [(&ordinary, &schedule, 1, false), (&ordinary, &persistent, 2, true), (&dynamic, &schedule, 2, true)]
            {
                let module = Compiler.module(&context, &kernel, &target, options, schedule).unwrap();
                let mut sequence = Vec::new();
                for operation in operations(&module) {
                    let step = match operation.name().as_str().unwrap() {
                        "nvgpu.device_async_create_group" => "copy",
                        "nvgpu.device_async_wait" => "complete",
                        "nvvm.tcgen05.alloc" => "allocate",
                        "nvvm.tcgen05.commit" => "commit",
                        "nvvm.tcgen05.ld" => {
                            let result = operation.result(0).unwrap().r#type().unwrap().to_string();
                            assert_eq!(result, "vector<16xi32>");
                            "load"
                        }
                        "nvvm.tcgen05.dealloc" => "release",
                        "nvvm.tcgen05.relinquish_alloc_permit" => "relinquish",
                        _ => continue,
                    };

                    if matches!(step, "allocate" | "release" | "relinquish") {
                        // Warp zero executes all three, and a pair executes them together.
                        let kind = if blocks == 2 { CtaGroupKind::Cta2 } else { CtaGroupKind::Cta1 };
                        let group = context.nvvm_cta_group_kind_attribute(kind).unwrap();
                        assert_eq!(operation.attribute("group").unwrap(), Some(group.as_ref()));

                        let guard = operation.parent_operation().unwrap().unwrap().operand_value(0).unwrap();
                        assert_eq!(integer_constant(producer(guard).operand_value(1).unwrap()), 32);
                    }

                    let launch = step == "relinquish" || shared && matches!(step, "allocate" | "release");
                    assert_eq!(enclosing_loops(operation), if launch { 0 } else { loops });
                    sequence.push(step);
                }

                let mut expected = if shared {
                    vec!["allocate", "relinquish", "copy", "complete", "commit"]
                } else {
                    vec!["copy", "complete", "allocate", "commit"]
                };

                expected.extend(vec!["load"; block_rows / 64]);
                expected.push("release");
                expected.extend((!shared).then_some("relinquish"));
                assert_eq!(sequence, expected);
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_module_tensor_memory_permit() {
        // Each program allocates and releases twice in its entry region, or in each of two iterations of a loop.
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        for (programs, blocks, allocation, workers, expected) in [
            // The permit ends after the last of two allocations.
            (4, 1, "sum", 4, "allocate release allocate relinquish release"),
            (4, 2, "sum", 4, "allocate release allocate relinquish release"),
            (4, 4, "sum", 4, "allocate release allocate relinquish release"),
            // The second pair of the last cluster has no program and allocates nothing.
            (3, 4, "sum", 3, "allocate release allocate release relinquish"),
            // Shared allocations stay live together until the block has finished its last program.
            (4, 1, "sum", 2, "allocate allocate relinquish release release"),
            // An allocation that a loop repeats keeps the permit until the end.
            (4, 1, "loop", 4, "allocate release relinquish"),
        ] {
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let rows = 128 * launch.blocks_per_program() as u16;
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![1],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::GridCoordinate(0)],
            };

            let output = (ArrayType::new_static(DataType::F32, [programs]), KernelParameterAccess::WriteOnly, window);

            // A sequential axis with one step repeats nothing.
            let grid = Grid::new(vec![GridAxis::parallel(programs), GridAxis::sequential(1)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, vec![output], vec![]).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows, columns: 32, data_type: DataType::F32 };
                let [allocate, release] = [allocate, TmemOperation::Release].map(|step| Extension(Tmem(step.into())));
                if allocation == "loop" {
                    context.while_loop(
                        2,
                        None,
                        vec![context.scalar::<i64>(0)?],
                        |condition, state| state[0].less_than(&condition.scalar::<i64>(2)?),
                        |body, state| {
                            let allocation = body.bind(allocate, vec![], &[])?;
                            body.bind(release, vec![], &allocation)?;
                            Ok(vec![state[0].add(&body.scalar::<i64>(1)?)?])
                        },
                    )?;
                } else {
                    for _ in 0..2 {
                        let allocation = context.bind(allocate.clone(), vec![], &[])?;
                        context.bind(release.clone(), vec![], &allocation)?;
                    }
                }

                references[0].write(&context.scalar::<f32>(1)?.reshape([1])?)
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let options = Options::default().with_launch(launch);
            let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let sequence = operations(&module)
                .into_iter()
                .filter_map(|operation| match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => Some("allocate"),
                    "nvvm.tcgen05.dealloc" => Some("release"),
                    "nvvm.tcgen05.relinquish_alloc_permit" => {
                        assert_eq!(enclosing_loops(operation), 0);
                        Some("relinquish")
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(sequence.join(" "), expected, "{programs} {blocks} {allocation} {workers}");
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_cluster_grid_coordinates() {
        let grid = Grid::new(vec![GridAxis::parallel(4)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let module = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap()),
            &KernelSchedule::default(),
        )
        .unwrap()
        .into_module();
        let remainders: [_; 2] = named_operations(&module, "arith.remui");
        let divisions = remainders.map(|operation| {
            let numerator = operation.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index();
            let denominator = integer_constant(operation.operand_value(1).unwrap());
            (numerator, denominator)
        });
        assert_eq!(divisions, [(0, 2), (12, 4)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_async_copy_pipeline() {
        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        for tiles in [0, 1, 2, 3, 8] {
            for (definition, width) in [
                (tile_sum::definition::<f32>(&ArrayType::new_static(DataType::F32, [tiles, 4])).unwrap(), 1),
                (tile_sum::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [tiles, 4])).unwrap(), 2),
            ] {
                let kernel = definition.verify().unwrap();
                for depth in [1, 2] {
                    let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(depth).unwrap());
                    let module = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap().into_module();
                    let mut copies = Vec::new();
                    let mut waits = Vec::new();
                    let mut groups = 0;
                    for operation in operations(&module) {
                        match operation.name().as_str().unwrap() {
                            "nvgpu.device_async_copy" => {
                                copies.push(
                                    operation.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value(),
                                );
                            }
                            "nvgpu.device_async_create_group" => groups += 1,
                            "nvgpu.device_async_wait" => {
                                waits.push(operation.integer_attribute(NUM_GROUPS_ATTRIBUTE).unwrap().signless_value());
                            }
                            _ => {}
                        }
                    }
                    assert_eq!(copies, vec![width; tiles]);
                    assert_eq!(groups, tiles);
                    let expected = (0..tiles).map(|tile| i64::from(depth == 2 && tile + 1 < tiles)).collect::<Vec<_>>();
                    assert_eq!(waits, expected);
                    assert_serializes(&module);
                }
            }
        }
    }

    #[test]
    fn test_module_loop_copy_pipeline() {
        /// Multiplies the selected tiles in order, retaining the last product and the final induction value.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[inout(data_type = F32, rank = 2)] result: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let tiles = right.tiles([16, 32]).pad(0.0);
            let end = limit.load();
            let mut index = 0u32;
            #[bound(7)]
            while index < end {
                result.store(tmem_matmul(left.load(), tiles.load([index, 0u32])));
                index += 1u32;
            }
            count.store(index);
        }

        let definition = products::definition(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [7 * 16, 32]),
            &ArrayType::scalar(DataType::U32),
            &ArrayType::new_static(DataType::F32, [128, 32]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap());
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let LoweredKernel { module, shared_memory_bytes: bytes, launch, .. } =
            module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
        let [operation] = named_operations(&module, "gpu.launch");
        assert_eq!(Some(launch), options.launch());
        assert_eq!(integer_constant(operation.operand_value(4).unwrap()), i64::from(launch.threads_per_block()));

        // The warmup and the lookahead each guard the entire copy and commit even when the tile is out of range.
        let mut sequence = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvgpu.device_async_copy" => {
                    let vectors = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(vectors.name().as_str(), Ok("scf.for"));
                    let first = producer(vectors.operand_value(0).unwrap());
                    let active = producer(first.operand_value(0).unwrap());
                    assert_eq!(first.name().as_str(), Ok("arith.select"));
                    assert_eq!(
                        active.integer_attribute("predicate").unwrap().signless_value(),
                        IntegerComparisonPredicate::UnsignedGreaterThanOrEqual as i64,
                    );
                    assert_eq!(integer_constant(active.operand_value(1).unwrap()), 160);
                    assert_eq!(integer_constant(vectors.operand_value(2).unwrap()), 32);

                    let guard = vectors.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.name().as_str(), Ok("scf.if"));
                    assert_eq!(operation.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value(), 8);
                    sequence.push("copy");
                }
                "nvvm.cp.async.commit.group" => {
                    let parent = operation.parent_operation().unwrap().unwrap();
                    assert!(matches!(parent.name().as_str(), Ok("gpu.launch" | "scf.for")));
                    sequence.push("commit");
                }
                "scf.for"
                    if operation.operand_value(0).unwrap().r#type().unwrap()
                        == mlir_context.signless_integer_type(64).as_ref() =>
                {
                    let body = operation.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                    let names = body
                        .operations()
                        .unwrap()
                        .map(|child| child.unwrap().name())
                        .filter(|name| name.as_str() != Ok("arith.constant"))
                        .collect::<Vec<_>>();

                    // Only the register increment follows the store's barrier before the backedge.
                    let tail = names[names.len() - 4..].iter().map(|name| name.as_str().unwrap()).collect::<Vec<_>>();
                    assert_eq!(tail, ["scf.if", "gpu.barrier", "arith.addi", "scf.yield"]);
                    sequence.push("loop");
                }
                "nvvm.cp.async.wait.group" => {
                    let depth = operation.integer_attribute("n").unwrap().signless_value();
                    let parent = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(parent.name().as_str(), Ok(if depth == 0 { "gpu.launch" } else { "scf.for" }));
                    let block = operation.parent_block().unwrap().unwrap();
                    let next = block.operations_after(&operation).unwrap().next().unwrap().unwrap();
                    assert_eq!(next.name().as_str(), Ok("gpu.barrier"));
                    sequence.push(match depth {
                        2 => "publish",
                        0 => "drain",
                        _ => panic!("unexpected wait depth {depth}"),
                    });
                }
                "llvm.call_intrinsic" => {
                    let guard = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.for"));
                    let issuer = producer(guard.operand_value(0).unwrap());
                    assert_eq!(
                        issuer.integer_attribute("predicate").unwrap().signless_value(),
                        IntegerComparisonPredicate::Equal as i64,
                    );
                    assert_eq!(integer_constant(issuer.operand_value(1).unwrap()), 128);
                    assert_eq!(
                        operation.string_attribute("intrin").unwrap().string().as_str(),
                        Ok("llvm.nvvm.tcgen05.mma.shared"),
                    );
                    sequence.push("mma");
                }
                "nvvm.mbarrier.try_wait.parity" => sequence.push("complete"),
                "nvvm.tcgen05.ld" => {
                    let guard = operation.parent_operation().unwrap().unwrap();
                    let readers = producer(guard.operand_value(0).unwrap());
                    assert_eq!(
                        readers.integer_attribute("predicate").unwrap().signless_value(),
                        IntegerComparisonPredicate::UnsignedLessThan as i64,
                    );
                    assert_eq!(integer_constant(readers.operand_value(1).unwrap()), 128);
                    sequence.push("read");
                }
                _ => {}
            }
        }
        assert_eq!(
            sequence,
            [
                "copy", "commit", "copy", "commit", "loop", "copy", "commit", "publish", "mma", "complete", "read",
                "drain"
            ],
        );
        assert_serializes(&module);

        // A fourth stage adds exactly one 16 × 32 tile, independent of the number of iterations.
        let deeper = schedule.with_pipeline_stages(NonZeroUsize::new(4).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &deeper).unwrap();
        assert_eq!(plan.shared_memory.bytes, bytes + 16 * 32 * 2);

        // The empty loop preserves the incoming reference. Each successive tile changes the final product, even across
        // two turns of the three-stage ring. The loop bound also caps the induction value stored at exit.
        let left = Array::matrix(128, 16, vec![bf16::from_f32(1.0); 128 * 16]).unwrap();
        let tiles = (1..=7).flat_map(|tile| [bf16::from_f32(tile as f32); 16 * 32]).collect();
        let right = Array::matrix(7 * 16, 32, tiles).unwrap();
        let initial = Array::matrix(128, 32, vec![-3.0f32; 128 * 32]).unwrap();
        for limit in [0u32, 1, 2, 6, 7, u32::MAX] {
            let inputs = vec![left.clone(), right.clone(), Array::scalar(limit).unwrap(), initial.clone()];
            let count = limit.min(7);
            let value = if count == 0 { -3.0 } else { 16.0 * count as f32 };
            let result = Array::matrix(128, 32, vec![value; 128 * 32]).unwrap();
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![result, Array::scalar(count).unwrap()]));
        }
    }

    #[test]
    fn test_module_loop_copy_pipeline_reuse() {
        /// Adds two tiles per iteration, carrying the sum between successive loops.
        #[kernel(crate = "ryft_kernels")]
        fn sum<const WINDOWS: usize>(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0.0);
            let mut total = zeros::<f32>([4]);
            #[unroll]
            for _window in 0..WINDOWS {
                for index in 0..3 {
                    total += tiles.load([index]) + tiles.load([index + 1]);
                }
            }
            output.store(total);
        }

        let source = ArrayType::new_static(DataType::F32, [16]);
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let definitions = [sum::definition::<1>(&source).unwrap(), sum::definition::<2>(&source).unwrap()];
        let mut sizes = Vec::new();
        for (windows, definition) in (1..).zip(definitions) {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
            assert_eq!(plan.pipelines.len(), windows);
            let rings = plan
                .shared_memory
                .buffers
                .iter()
                .zip(&plan.shared_memory.offsets)
                .filter_map(|((tile, _), offset)| (tile.data_type() == DataType::U8).then_some(offset))
                .collect::<HashSet<_>>();
            assert_eq!(rings.len(), 2);
            let LoweredKernel { module: automatic, shared_memory_bytes: bytes, .. } =
                module(&mlir_context, &kernel, &target, &Options::default(), &schedule).unwrap();
            sizes.push(bytes);

            // Stage only the first loop. With matching defaults both requests emit the same copies and drains.
            let work = LoopWork::new(&kernel).unwrap();
            let body = work.entry().loop_at(0).unwrap().body();
            let copies = Schedule::ordinary(&work)
                .with_copies(|copies| {
                    copies.stage(&body.load(0)?, 3, None)?;
                    copies.stage(&body.load(1)?, 3, None)
                })
                .unwrap();
            let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(copies));
            let LoweredKernel { module: explicit, shared_memory_bytes: size, .. } =
                module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(size, bytes);
            assert_eq!(explicit.to_string(), automatic.to_string());

            // A shorter default changes only the second loop. The first still needs three 16-byte slots per load.
            let shorter = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
            let selected = Plan::new(&kernel, &target, &options, &shorter).unwrap();
            assert_eq!(selected.pipelines[&body.id()].stages(), 3);
            let report = Compiler.report(&kernel, &target, &options, &shorter);
            for load in body.loads() {
                let slot = selected.storage.binary_search_by_key(&load.output().id(), |(id, _)| *id).unwrap();
                let offset = selected.shared_memory.offsets[slot];
                let name = format!("copy_ring[{},{}]", body.id().index(), load.instruction().index());
                assert_eq!(selected.storage[slot].1, ArrayType::new_static(DataType::U8, [48]));
                assert_eq!(
                    report.settings()[&name],
                    KernelSetting::Applied(format!("3 stages at byte {offset} via cp.async"))
                );
            }

            if windows == 1 {
                // The inactive default and the way the same rings were requested do not affect the tuning key.
                let other = Compiler.report(&kernel, &target, &options, &schedule);
                assert_eq!(report.effective_schedule(), other.effective_schedule());
                let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
                assert_eq!(key, Compiler.code_generation_key(&target, &options, &other).unwrap());
                let automatic = Compiler.report(&kernel, &target, &Options::default(), &schedule);
                let automatic_key = Compiler.code_generation_key(&target, &Options::default(), &automatic).unwrap();
                assert_eq!(report.tuning_key(key.clone()).unwrap(), automatic.tuning_key(automatic_key).unwrap());

                // Moving the first ring changes the generated addresses even at the same depth.
                let first = body.load(0).unwrap();
                let moved = Schedule::ordinary(&work)
                    .with_copies(|copies| {
                        copies.stage(&first, 3, Some(SharedOffset::new(4096)))?;
                        copies.stage(&body.load(1)?, 3, None)
                    })
                    .unwrap();
                let pinned = options.with_loop_schedule(LoopSchedule::Explicit(moved));
                let report = Compiler.report(&kernel, &target, &pinned, &schedule);
                let name = format!("copy_ring[{},{}]", body.id().index(), first.instruction().index());
                assert_eq!(
                    report.settings()[&name],
                    KernelSetting::Applied("3 stages at byte 4096 via cp.async".into())
                );
                assert_ne!(key, Compiler.code_generation_key(&target, &pinned, &report).unwrap());
                let bytes = module(&mlir_context, &kernel, &target, &pinned, &schedule).unwrap().shared_memory_bytes();
                assert_eq!(bytes, 4096 + 48);
            } else {
                let sibling = work.entry().loop_at(1).unwrap().body();
                assert_eq!(selected.pipelines[&sibling.id()].stages(), 2);
            }

            let input = Array::vector((0..16).map(|value| value as f32).collect()).unwrap();
            let expected = [36f32, 42.0, 48.0, 54.0].map(|value| value * windows as f32);
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::vector(expected.to_vec()).unwrap()]));

            assert_serializes(&automatic);
        }
        assert_eq!(sizes[0], sizes[1]);
    }

    #[test]
    fn test_module_nested_loop_copy_pipelines() {
        /// The outer tile remains live while both inner loops share another ring.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [256])] output: &mut Array,
        ) {
            let tiles = source.tiles([256]).pad(0.0);
            let count = limit.load();
            let mut total = zeros::<f32>([256]);
            let mut row = 0u32;
            #[bound(5)]
            #[pipeline(stages = 2)]
            while row < count {
                let first = tiles.load([row]);
                #[unroll]
                for _window in 0..2 {
                    let mut column = 0u32;
                    #[bound(5)]
                    while column < count {
                        total += tiles.load([column]);
                        column += 1u32;
                    }
                }
                total += first;
                row += 1u32;
            }
            output.store(total);
        }

        let definition =
            sum::definition(&ArrayType::new_static(DataType::F32, [5 * 256]), &ArrayType::scalar(DataType::U32))
                .unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap());
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let target = Target::new(10, 0).unwrap();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let mut rings = plan
            .pipelines
            .values()
            .map(|pipeline| {
                let owner = pipeline.loads()[0].output();
                let slot = plan.storage.binary_search_by_key(&owner, |(id, _)| *id).unwrap();
                (pipeline.barrier_offset(), pipeline.stages(), plan.shared_memory.offsets[slot])
            })
            .collect::<Vec<_>>();
        rings.sort_unstable();
        let &[(0, 2, outer), (2, 3, inner), (2, 3, next)] = rings.as_slice() else {
            panic!("expected one outer loop and two inner loops")
        };
        assert_eq!(inner, next);
        assert!(outer + 2048 <= inner || inner + 3072 <= outer);
        let barriers = plan.pipeline_barriers.unwrap();
        assert_eq!(plan.shared_memory.buffers[barriers].0, ArrayType::new_static(DataType::U64, [5]));

        let context = Context::new();
        let bulk = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();
        let [_, _, _, _, _, _, _, _] = named_operations(&bulk, "nvvm.mbarrier.init");

        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let parent = body.load(0).unwrap();
        let child = body.loop_at(0).unwrap().body().load(0).unwrap();
        let sibling = body.loop_at(1).unwrap().body().load(0).unwrap();

        // The outer loop requires two stages even when the kernel defaults to three.
        let conflict = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&parent, 3, None));
        let Err(Error::Instruction { location, source }) = conflict else { panic!() };
        assert_eq!(location.instruction(), body.enclosing_loop().unwrap().instruction());
        assert!(matches!(
            *source,
            Error::Invalid { message } if message == "the kernel requires 2 stages for this loop, got 3",
        ));

        // Reuse the children's ring after each drain. Keep the parent's tile alive across both loops.
        let copies = Schedule::ordinary(&work)
            .with_copies(|copies| {
                copies.stage(&parent, 2, Some(SharedOffset::new(outer)))?;
                copies.stage(&child, 3, Some(SharedOffset::new(inner)))?;
                copies.stage(&sibling, 3, Some(SharedOffset::new(inner)))
            })
            .unwrap();
        let pinned = options.clone().with_loop_schedule(LoopSchedule::Explicit(copies));
        let explicit = module(&context, &kernel, &target, &pinned, &schedule).unwrap().into_module();
        assert_eq!(explicit.to_string(), bulk.to_string());

        // A single iteration is shorter than either ring. Every issue must check the clipped runtime limit.
        let input = Array::vector(vec![1f32; 5 * 256]).unwrap();
        let inputs = vec![input, Array::scalar(1u32).unwrap()];
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::vector(vec![3f32; 256]).unwrap()]));
        for copy in named_operations::<8>(&explicit, "nvvm.cp.async.bulk.shared.cluster.global") {
            let elected = copy.parent_operation().unwrap().unwrap();
            assert_eq!(producer(elected.operand_value(0).unwrap()).name().as_str(), Ok("nvvm.elect.sync"));
            let guard = elected.parent_operation().unwrap().unwrap();
            let active = producer(guard.operand_value(0).unwrap());
            let check = producer(active.operand_value(0).unwrap());
            let upper = producer(check.operand_value(1).unwrap());
            assert_eq!(guard.name().as_str(), Ok("scf.if"));
            assert_eq!(
                check.integer_attribute("predicate").unwrap().signless_value(),
                IntegerComparisonPredicate::UnsignedLessThan as i64,
            );
            assert_eq!(producer(upper.operand_value(0).unwrap()).name().as_str(), Ok("arith.minsi"));
        }

        // An inner loop may not reuse the live outer ring even though the two inner lifetimes are disjoint.
        let overlap = Schedule::ordinary(&work)
            .with_copies(|copies| {
                copies.stage(&parent, 2, Some(SharedOffset::new(outer)))?;
                copies.stage(&child, 3, Some(SharedOffset::new(outer)))
            })
            .unwrap();
        let invalid = options.clone().with_loop_schedule(LoopSchedule::Explicit(overlap));
        let parent = plan.storage.binary_search_by_key(&parent.output().id(), |(id, _)| *id).unwrap();
        let child = plan.storage.binary_search_by_key(&child.output().id(), |(id, _)| *id).unwrap();
        let expected = format!(
            "shared memory buffer `{parent}` at bytes `{outer}..{}` overlaps live buffer `{child}` \
             at bytes `{outer}..{}`",
            outer + 2048,
            outer + 3072,
        );
        assert!(matches!(
            Plan::new(&kernel, &target, &invalid, &schedule),
            Err(Error::Invalid { message }) if message == expected,
        ));

        assert_serializes(&bulk);

        // Without room for transaction barriers the inner loop must first drain its parent's copy groups.
        let schedule = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let ordinary = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();
        let [_, _, _, _, _, _, _] = named_operations(&ordinary, "nvvm.cp.async.wait.group");
        assert_serializes(&ordinary);
    }

    #[test]
    fn test_module_async_copy_bf16_tail() {
        // A single row has a naturally aligned origin. Its final element belongs to thread zero alone.
        let mlir_context = Context::new();
        for width in [1, 3, 127] {
            let definition = tile_sum::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [1, width])).unwrap();
            let module = lower_module(&mlir_context, &definition);
            let mut copies = Vec::new();
            let mut stores = 0;
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvgpu.device_async_copy" => {
                        copies.push(operation.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value());
                    }
                    "memref.store"
                        if operation.parent_operation().unwrap().unwrap().name().as_str() == Ok("scf.if") =>
                    {
                        stores += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(copies, vec![2; usize::from(width > 1)]);

            // A conditional store publishes the result, and the other writes the scalar tail.
            assert_eq!(stores, 2);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_async_copy_masked_prefix() {
        /// The first six elements are guaranteed to exist. Only the ordinary load may touch the masked tail.
        #[kernel(crate = "ryft_kernels")]
        fn copy_prefix(
            #[input(data_type = BF16, rank = 1, block = [8], index = [0], boundary = masked)] input: &Array,
            #[output(data_type = BF16, shape = [8])] output: &mut Array,
        ) {
            let prefix = scratch_aligned::<bf16>([6], 16);
            let token = input.slice([0..6]).copy_to(prefix);
            let tail = input.slice([6..8]).load_or(0.0);
            token.wait();
            output.slice([0..6]).store(prefix.load());
            output.slice([6..8]).store(tail);
        }

        let definition = copy_prefix::definition(&ArrayType::new_static(DataType::BF16, [7])).unwrap();
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        let mut copies = Vec::new();
        let mut reads = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvgpu.device_async_copy" => {
                    let pairs = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(pairs.name().as_str(), Ok("scf.for"));
                    let width = operation.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value();
                    copies.push((integer_constant(pairs.operand_value(1).unwrap()), width));
                }
                "memref.load" if !is_shared(operation.operand_value(0).unwrap()) => {
                    let guard = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.name().as_str(), Ok("scf.if"));
                    let mask = producer(guard.operand_value(0).unwrap());
                    assert_eq!(mask.name().as_str(), Ok("arith.andi"));
                    let address = producer(operation.operand_value(1).unwrap());
                    let base = producer(address.operand_value(0).unwrap());
                    let offset = producer(base.operand_value(1).unwrap());
                    reads.push(integer_constant(offset.operand_value(0).unwrap()));
                }
                _ => {}
            }
        }
        assert_eq!(copies, [(3, 2)]);
        assert_eq!(reads, [6]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_async_copy_batched() {
        /// Copies one complete mapped window into program-local scratch before publishing the result.
        #[kernel(crate = "ryft_kernels")]
        fn async_copy(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
            let token = input.copy_to(staging);
            token.wait();
            output.store(staging.load());
        }

        let definition = async_copy::definition(&ArrayType::new_static(DataType::F32, [67])).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let singleton = definition.batched(1, &[Some(0), Some(0)], 10).unwrap();
        let interleaved = definition.batched(2, &[Some(1), Some(0)], 10).unwrap();
        let nested = batched.batched(3, &[Some(1), Some(0)], 10).unwrap();
        let shared = definition.batched(2, &[None, Some(0)], 10).unwrap();

        // The two input columns are interleaved in global memory but each copy passes through flat scratch.
        let columns = (0..67).flat_map(|row| [row as f32, (row + 67) as f32]).collect();
        let input = Array::matrix(67, 2, columns).unwrap();
        let expected = Array::matrix(2, 67, (0..134).map(|index| index as f32).collect()).unwrap();
        assert_eq!(interleaved.interpret(vec![input], 2), Ok(vec![expected]));

        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        for (definition, source_stride) in
            [(&singleton, 67), (&batched, 67), (&interleaved, 2), (&nested, 3 * 67), (&shared, 1)]
        {
            let kernel = definition.verify().unwrap();
            let LoweredKernel { module, shared_memory_bytes: bytes, .. } =
                module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            // Only the first of the two 67-element `F32` buffers needs trailing padding.
            assert_eq!(bytes, 272 + 268);
            let mut groups = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();
                if name == "nvgpu.device_async_copy" {
                    // The outermost source axis retains its physical stride after projection. Every program's
                    // scratch buffer is flat, even when the global source is interleaved across programs.
                    for (operand, stride) in [(1, 1), (3, source_stride)] {
                        let offset = producer(operation.operand_value(operand).unwrap());
                        let contribution = producer(offset.operand_value(1).unwrap());
                        assert_eq!(integer_constant(contribution.operand_value(1).unwrap()), stride);
                    }
                }
                if name.starts_with("nvgpu.") {
                    groups.push(name);
                }
            }
            assert_eq!(
                groups,
                ["nvgpu.device_async_copy", "nvgpu.device_async_create_group", "nvgpu.device_async_wait"],
            );
            assert_serializes(&module);
        }

        let empty = definition.batched(0, &[Some(0), Some(0)], 10).unwrap();
        let kernel = empty.verify().unwrap();
        let module = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap().into_module();
        assert_eq!(control_snapshot(&module), ["gpu.launch", "gpu.terminator"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_loop_async_copies() {
        /// Each iteration uses two body-local scratch allocations, consuming both before the next iteration.
        #[kernel(crate = "ryft_kernels", grid(batch = input.shape()[0]))]
        fn loop_copies<T: ArrayElement>(
            #[input(data_type = T, rank = 4, block = [1, input.shape()[1], 2, 128], index = [batch, 0, 0, 0])]
            input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0], 2, 128], block = [1, 2, 128], index = [batch, 0, 0])]
            output: &mut Array,
        ) {
            let mut total = zeros::<f32>([2, 128]);
            #[pipeline(128, window = 2, stages = 2)]
            for (_, tile) in input.index(0, 0) {
                total += tile as f32;
            }
            output.index(0, 0).store(total);
        }

        /// Traces the source offset through additions and multiplications to the clamped runtime index. A static
        /// selection used for synchronization must never replace that index in the source address.
        fn dynamic_offset(value: ValueRef<'_, '_, '_>) -> bool {
            let Some(result) = value.cast::<OperationResultRef>() else { return false };
            let operation = result.operation().unwrap();
            match operation.name().as_str().unwrap() {
                "arith.addi" | "arith.muli" => {
                    (0..2).any(|index| dynamic_offset(operation.operand_value(index).unwrap()))
                }
                "arith.index_castui" => {
                    producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("arith.minui")
                }
                _ => false,
            }
        }

        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        for (data_type, width) in [(DataType::F32, 4), (DataType::F16, 2), (DataType::BF16, 2)] {
            let mut storage = Vec::new();
            for tiles in [4, 64, 65] {
                let input = ArrayType::new_static(data_type, [3, tiles, 2, 128]);
                let definition = if data_type == DataType::F32 {
                    loop_copies::definition::<f32>(&input).unwrap()
                } else if data_type == DataType::F16 {
                    loop_copies::definition::<f16>(&input).unwrap()
                } else {
                    loop_copies::definition::<bf16>(&input).unwrap()
                };
                let kernel = definition.verify().unwrap();
                let LoweredKernel { module, shared_memory_bytes: shared, .. } =
                    module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
                storage.push(shared);
                let mut loops = 0;
                let mut copies = Vec::new();
                let mut waits = Vec::new();
                for operation in operations(&module) {
                    match operation.name().as_str().unwrap() {
                        "scf.while" => panic!("expected a counted tile loop"),
                        "scf.for"
                            if operation.operand_value(0).unwrap().r#type().unwrap()
                                == mlir_context.signless_integer_type(64).as_ref() =>
                        {
                            loops += 1;
                        }
                        "nvgpu.device_async_copy" => {
                            assert!(dynamic_offset(operation.operand_value(3).unwrap()));
                            copies.push(operation.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value());
                        }
                        "nvgpu.device_async_wait" => {
                            waits.push(operation.integer_attribute(NUM_GROUPS_ATTRIBUTE).unwrap().signless_value());
                        }
                        _ => {}
                    }
                }
                let tail = tiles % 2;
                assert_eq!(loops, 1 + tail);
                assert_eq!(copies, vec![width; 2 + tail]);
                assert_eq!(waits, &[1, 0, 0][..2 + tail]);
                assert_serializes(&module);
            }
            assert_eq!(storage[0], storage[1]);
        }
    }

    #[test]
    fn test_lowering_warp_layout_pack() {
        let context = Context::new();
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Correction, 0..4)?;
            roles.assign(WarpRole::Rows, 4..12)?;
            roles.assign(WarpRole::Copy, 12..13)?;
            roles.assign(WarpRole::Matrix, 13..14)?;
            roles.assign(WarpRole::Store, 14..15)?;
            roles.assign(WarpRole::Reserve, 15..16)
        })
        .unwrap();
        let module = build(
            &context,
            &Target::new(10, 0).unwrap(),
            Launch::new(layout.threads_per_block() as u32).unwrap(),
            "pack",
            &[],
            &SharedMemory::default(),
            &[],
            [1, 1, 1],
            |block, _, _, _| {
                let physical = block.argument(3)?.as_ref();
                let mut lowering = lowering(&context, physical, block.argument(9)?.as_ref());
                let roles = ProductRoles::shared(AccumulatorStorage::TensorMemory, layout.threads_per_block() as u32);
                lowering.synchronization = vec![synchronization(roles.with_layout(&layout))];
                lowering.warp_layout = Some(layout);
                lowering.with_participants(block, Participants::Compute, |lowering, body| {
                    assert_ne!(lowering.thread, physical);
                    let _ = append(body, arith::addi(lowering.thread, lowering.thread, lowering.location)?)?;
                    Ok(())
                })?;
                assert_eq!(lowering.thread, physical);
                assert_eq!(lowering.allocation_warp(), Some(416..448));
                lowering.with_participants(block, Participants::ProductWarp, |_, _| Ok(()))?;
                lowering.with_participants(block, Participants::CopyIssuer, |_, _| Ok(()))
            },
        )
        .unwrap();
        let [row, matrix] = named_operations(&module, "arith.subi");
        assert_eq!(integer_constant(row.operand_value(1).unwrap()), 128);
        assert_eq!(integer_constant(matrix.operand_value(1).unwrap()), 416);
        let comparisons: [_; 3] = named_operations(&module, "arith.cmpi");
        assert_eq!(comparisons.map(|op| integer_constant(op.operand_value(1).unwrap())), [128, 32, 384]);
        let [work] = named_operations(&module, "arith.addi");
        assert_eq!(work.operand_value(0).unwrap(), comparisons[0].operand_value(0).unwrap());
        assert_eq!(work.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.if"));
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_warp_layout() {
        // The three ordinary operations communicate through shared memory. Each role traverses the whole array, and
        // each publication is joined before the next role starts.
        let matrix = ArrayType::new_static(DataType::F32, [2048]);
        let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let square = input.mul(&input)?;
            let sum = square.add(&input)?;
            references[0].write(&sum.mul(&input)?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let rows = work.entry().rows().collect::<Vec<_>>();
        assert_eq!(rows.len(), 3);
        let target = Target::new(10, 0).unwrap();
        let context = Context::new();
        let schedule = KernelSchedule::new();
        let mut keys = Vec::new();
        for (ranges, limits, expected) in [
            ([0..8, 8..12, 12..16], [192, 192, 72, 56], [192, 72, 56]),
            ([4..12, 0..4, 12..16], [72, 192, 192, 56], [72, 192, 56]),
        ] {
            let layout = WarpLayout::new(|roles| {
                for (index, range) in ranges.into_iter().enumerate() {
                    roles.assign(WarpRole::Work(index), range)?;
                }
                // SAFETY: This test only inspects the generated module.
                unsafe { roles.registers(limits) }
            })
            .unwrap();
            let assignment = Schedule::ordinary(&work)
                .with_rows(layout.threads_per_block() as u32, |roles| {
                    for (index, row) in rows.iter().enumerate() {
                        roles.assign(layout.work(index)?, row)?;
                    }
                    Ok(())
                })
                .unwrap();
            let options = Options::default().with_loop_schedule(assignment.clone()).with_warp_layout(layout.clone());
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert!(module.verify().unwrap());
            let [launch] = named_operations(&module, "gpu.launch");
            assert_eq!(integer_constant(launch.operand_value(4).unwrap()), 512);
            let limits_ir: [_; 3] = named_operations(&module, "nvvm.setmaxregister");
            assert_eq!(limits_ir.map(|op| op.integer_attribute("regCount").unwrap().signless_value()), expected);
            assert_serializes(&module);
            assert_eq!(
                report.settings()["unverified_register_limits"],
                KernelSetting::Applied(format!("128 per thread, 65536 per block, then {limits:?}"))
            );
            keys.push(Compiler.code_generation_key(&target, &options, &report).unwrap());
            let mut requests = limits.into_iter().flat_map(|limit| [limit; 4]).collect::<Vec<_>>();
            requests[15] = 32;
            let experimental = WarpLayout::new(|roles| {
                for index in 0..3 {
                    let warps = options.warp_layout().unwrap().warps(WarpRole::Work(index)).unwrap();
                    roles.assign(WarpRole::Work(index), warps)?;
                }
                // SAFETY: Inspect the emitted IR only. The non-uniform warpgroup is never executed.
                unsafe { roles.experimental_warp_registers(128, &requests) }
            })
            .unwrap();
            let requested = options.clone().with_warp_layout(experimental);
            let report = Compiler.report(&kernel, &target, &requested, &schedule);
            assert!(report.settings().contains_key("experimental_warp_register_limits"));
            assert_ne!(keys.last().unwrap(), &Compiler.code_generation_key(&target, &requested, &report).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &requested, &schedule).unwrap();
            let limits_ir: [_; 4] = named_operations(&module, "nvvm.setmaxregister");
            assert_eq!(
                limits_ir.map(|op| op.integer_attribute("regCount").unwrap().signless_value()),
                [expected[0], expected[1], expected[2], 32]
            );
            assert_serializes(&module);
            let pin = |threads| options.clone().with_launch(Launch::new(threads).unwrap());
            assert!(Compiler.admit(&kernel, &target, &pin(512), &schedule).is_ok());
            assert!(Compiler.admit(&kernel, &target, &pin(256), &schedule).is_err());
            let lower = schedule.with_maximum_scratch_bytes(16);
            assert!(Compiler.admit(&kernel, &target, &options, &lower).is_err());
            let other = WarpLayout::new(|roles| roles.assign(WarpRole::Work(3), 0..16)).unwrap();
            assert!(Compiler.admit(&kernel, &target, &options.with_warp_layout(other), &schedule).is_err());
        }
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn test_lowering_row_role() {
        /// Squares the entries of a product after the matrix warps have published their fragments.
        #[kernel(crate = "ryft_kernels")]
        fn squared_product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            let product = left.load().dot::<f32>(right.load());
            output.store(product * product);
        }

        let left = ArrayType::new_static(DataType::BF16, [32, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 16]);
        let definition = squared_product::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let row = work.entry().rows().next().unwrap();
        let roles = Schedule::ordinary(&work).with_rows(128, |roles| roles.assign(2..3, &row)).unwrap();
        let options = Options::default()
            .with_launch(Launch::new(128).unwrap())
            .with_mma(Mma::Warp)
            .with_loop_schedule(LoopSchedule::Explicit(roles));
        let target = Target::new(10, 0).unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // Threads 64 through 95 start at offsets 0 through 31 and store every 32nd element.
        let [square] = named_operations(&module, "arith.mulf");
        let body = square.parent_block().unwrap().unwrap();
        let store = body.operations_after(&square).unwrap().next().unwrap().unwrap();
        assert_eq!(store.name().as_str(), Ok("memref.store"));
        assert_eq!(store.operand_value(0).unwrap(), square.result(0).unwrap().as_ref());
        assert_eq!(store.operand_value(2).unwrap(), body.argument(0).unwrap().as_ref());

        let rows = square.parent_operation().unwrap().unwrap();
        assert_eq!(rows.name().as_str(), Ok("scf.for"));
        assert_eq!(integer_constant(rows.operand_value(1).unwrap()), 32 * 16);
        assert_eq!(integer_constant(rows.operand_value(2).unwrap()), 32);
        let first = producer(rows.operand_value(0).unwrap());
        assert_eq!(first.name().as_str(), Ok("arith.subi"));
        assert_eq!(first.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 3);
        assert_eq!(integer_constant(first.operand_value(1).unwrap()), 64);

        // Subtracting 64 wraps for smaller thread indices, so they fail the unsigned comparison too.
        let guard = rows.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        assert_eq!(rows.parent_block().unwrap().unwrap().parent_region().unwrap(), guard.region(0).unwrap());
        let active = producer(guard.operand_value(0).unwrap());
        assert_eq!(
            active.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(active.operand_value(0).unwrap(), rows.operand_value(0).unwrap());
        assert_eq!(active.operand_value(1).unwrap(), rows.operand_value(2).unwrap());

        // All four warps join after the branch before any thread reads the shared result.
        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
        let block = guard.parent_block().unwrap().unwrap();
        let barrier = block.operations_after(&guard).unwrap().next().unwrap().unwrap();
        assert_eq!(barrier.name().as_str(), Ok("gpu.barrier"));
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_row_role_atomic() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_ptx_version(9, 4);
        let launch = Launch::new(128).unwrap();
        let schedule = KernelSchedule::new();

        // A single update outside a role could use a relaxed instruction. Only thread 64 issues this one.
        let scalar =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![scalar]).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let update = references[0].context().scalar::<f32>(1)?;
            kernel.warps(2..4, || references[0].atomic_add_update(&update))
        })
        .unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let module = Compiler.module(&context, &definition.verify().unwrap(), &target, &options, &schedule).unwrap();
        let guard = assert_atomic_update(&module, None, false, 4);
        let issuer = producer(guard.operand_value(0).unwrap());
        assert_eq!(
            issuer.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64
        );
        assert_eq!(integer_constant(issuer.operand_value(1).unwrap()), 64);
        assert_serializes(&module);

        // An 8 KiB addition would otherwise use a bulk reduction. Both it and a bitwise update must divide
        // the elements among the two assigned warps, then join the entire block before the next access.
        let matrix = ArrayType::new_static(DataType::U32, [64, 32]);
        let input = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::ReadWrite);
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        for (add, code) in [(true, 1), (false, 6)] {
            let (definition, choice) = ExplicitKernel::trace(call.clone(), launch, |kernel, references, _| {
                let value = references[0].read()?;
                let context = value.context();
                let zero = context.scalar::<i64>(0)?;
                kernel.warps(1..3, || {
                    if add {
                        context.tile_atomic_accumulate(&references[1], [64, 32], &[zero.clone(), zero], &value)
                    } else {
                        AtomicOperation::Xor.update(&references[1], &value)
                    }
                })
            })
            .unwrap();
            let options = Options::default().with_loop_schedule(choice);
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let guard = assert_atomic_update(&module, Some(code), false, 4);
            let rows = guard.parent_operation().unwrap().unwrap();
            assert_eq!(rows.name().as_str(), Ok("scf.for"));
            let first = producer(rows.operand_value(0).unwrap());
            assert_eq!(first.name().as_str(), Ok("arith.subi"));
            assert_eq!(integer_constant(first.operand_value(1).unwrap()), 32);
            assert_eq!(integer_constant(rows.operand_value(2).unwrap()), 64);
            let role = rows.parent_operation().unwrap().unwrap();
            let block = role.parent_block().unwrap().unwrap();
            let barrier = block.operations_after(&role).unwrap().next().unwrap().unwrap();
            assert_eq!(barrier.name().as_str(), Ok("gpu.barrier"));
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_row_role_atomic_half() {
        // A pair would require PTX 8.1. In a role the two elements belong to separate threads.
        let vector = ArrayType::new_static(DataType::BF16, [2]);
        let total = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![total]).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, Launch::new(64).unwrap(), |kernel, references, _| {
            let ones = references[0].context().full([2], bf16::ONE)?;
            kernel.warps(1..2, || AtomicOperation::Add.update(&references[0], &ones))
        })
        .unwrap();
        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap().with_ptx_version(8, 0);
        let options = Options::default().with_loop_schedule(choice);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let [atomic] = named_operations(&module, "llvm.inline_asm");
        assert_eq!(
            atomic.string_attribute("asm_string").unwrap().string().as_str(),
            Ok("fence.sc.gpu; atom.acquire.gpu.global.add.noftz.bf16 $0, [$1], $2;"),
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_distributed_groups() {
        // The 32 threads of the block handle neighbors that fill eight bytes, in as many rounds as fit 16 elements. An
        // odd number of elements per thread or a remainder leaves one element per iteration.
        for (data_type, count, width, group) in [
            (DataType::F64, 1024, 1, 16),
            (DataType::F32, 1024, 2, 16),
            (DataType::I8, 1024, 8, 16),
            (DataType::I8, 128, 4, 4),
            (DataType::F32, 192, 2, 2),
            (DataType::F32, 96, 1, 1),
            (DataType::F32, 40, 1, 1),
        ] {
            let context = Context::new();
            let module = lower_module(&context, &copy_definition(ArrayType::new_static(data_type, [count])));
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let thread = body.argument(3).unwrap().as_ref();
            for elements in named_operations::<2>(&module, "scf.for") {
                let block = elements.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                let index = block.argument(0).unwrap().as_ref();
                let mut loads = Vec::new();
                let mut stores = Vec::new();
                elements.walk(WalkOrder::PreOrder, |operation| {
                    match operation.name().as_str().unwrap() {
                        "memref.load" => {
                            // All loads of an iteration come before its first store.
                            assert!(stores.is_empty());
                            loads.push(operation.operand_value(1).unwrap());
                        }
                        "memref.store" => stores.push(operation.operand_value(2).unwrap()),
                        _ => {}
                    }
                    WalkResult::Advance
                });
                assert_eq!([loads.len(), stores.len()], [group; 2]);

                let mut covered = Vec::new();
                for rank in 0..32 {
                    let bound = |position| evaluate(elements.operand_value(position).unwrap(), vec![(thread, rank)]);
                    for first in (bound(0)..bound(1)).step_by(bound(2)) {
                        let element =
                            |value: &ValueRef<'_, '_, '_>| evaluate(*value, vec![(thread, rank), (index, first)]);

                        let stored = stores.iter().map(element).collect::<Vec<_>>();
                        assert_eq!(loads.iter().map(element).collect::<Vec<_>>(), stored);
                        assert!(stored.chunks(width).all(|run| run.iter().copied().eq(run[0]..run[0] + width)));
                        covered.extend(stored);
                    }
                }

                covered.sort_unstable();
                assert!(covered.into_iter().eq(0..count));
            }

            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_distributed_groups_limit() {
        #[kernel(crate = "ryft_kernels")]
        fn quotients(
            #[input(data_type = F64, rank = 1)] a: &Array,
            #[input(data_type = F64, rank = 1)] b: &Array,
            #[input(data_type = F64, rank = 1)] c: &Array,
            #[input(data_type = F64, rank = 1)] d: &Array,
            #[input(data_type = F64, rank = 1)] e: &Array,
            #[input(data_type = F64, rank = 1)] f: &Array,
            #[output(data_type = F64, shape = [2048])] output: &mut Array,
        ) {
            output.store(a.load() / b.load() + c.load() / d.load() + e.load() / f.load());
        }

        #[kernel(crate = "ryft_kernels")]
        fn powers(
            #[input(data_type = F64, rank = 1)] x: &Array,
            #[input(data_type = F64, rank = 1)] y: &Array,
            #[output(data_type = F64, shape = [2048])] output: &mut Array,
        ) {
            let left = x.load();
            let right = y.load();
            output.store(left * left * left * left + right * right * right * right);
        }

        #[kernel(crate = "ryft_kernels")]
        fn sums(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[output(data_type = F32, shape = [2048])] output: &mut Array,
        ) {
            output.store(x.load().sum([1]));
        }

        let call = |input, output| {
            let input = KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap();
            let output = KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap();
            KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap()
        };

        let vector = &ArrayType::new_static(DataType::F64, [2048]);
        let input = ArrayType::new_static(DataType::F64, [2051]);
        let slices = KernelDefinition::trace(call(input, vector.clone()), |(references, _)| {
            let context = references[0].context();
            let input = context.tile_load(&references[0], [2051], &[context.scalar::<i64>(0)?], None::<f64>)?;
            let slice = |start| input.slice_axis(0, start, start + 2048, 1);
            references[1].write(&slice(0)?.div(&slice(1)?)?.add(&slice(2)?.div(&slice(3)?)?)?)
        });

        let matrix = ArrayType::new_static(DataType::F32, [2048, 4]);
        let output = ArrayType::new_static(DataType::I32, [2048]);
        let positions = KernelDefinition::trace(call(matrix.clone(), output), |(references, _)| {
            references[1].write(&references[0].read()?.argmax_with_index_data_type(1, DataType::I32)?)
        });

        let quotients = quotients::definition(vector, vector, vector, vector, vector, vector);
        let powers = powers::definition(vector, vector);
        let sums = sums::definition(&matrix);
        for (definition, groups) in [
            // Each element loads 12 words, so eight of them would exceed the limit.
            (quotients.unwrap(), vec![4]),
            // The repeated use of an input does not load it again.
            (powers.unwrap(), vec![16]),
            // The slices load four different elements of one input, which are eight words.
            (slices.unwrap(), vec![1, 8]),
            // Each sum and each search for a maximum has a loop. The copies of the input and of the result have none.
            (sums.unwrap(), vec![16, 1, 16]),
            (positions.unwrap(), vec![16, 1, 16]),
        ] {
            let context = Context::new();
            let module = lower_module(&context, &definition);
            let operations = operations(&module);
            let loops = operations.split(|operation| operation.name().as_str() == Ok("scf.for"));
            let mut stores = loops
                .map(|body| body.iter().filter(|operation| operation.name().as_str() == Ok("memref.store")).count())
                .collect::<Vec<_>>();
            stores.retain(|&count| count > 0);
            assert_eq!(stores, groups);
            assert_serializes(&module);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a CUDA GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_distributed_groups_gpu() {
        // The rows have 130 elements and the tiles 33, so the address of most rows of a tile is not a multiple of eight
        // bytes. Tiles at the end of both axes are incomplete. Only the device compiler decides which of the
        // neighboring accesses it combines.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 2, column = 4))]
        fn copy<T: ArrayElement>(
            #[input(data_type = T, rank = 2, block = [256, 33], index = [row, column], boundary = masked)]
            input: &Array,
            #[output(data_type = T, shape = [511, 130], block = [256, 33], index = [row, column], boundary = masked)]
            output: &mut Array,
        ) {
            output.store(input.load_or(0.0));
        }

        let session = gpu_session();
        let input = Array::matrix(511, 130, (0..511 * 130).map(|index| (index % 251) as f32).collect()).unwrap();
        for data_type in [DataType::U8, DataType::BF16, DataType::F32] {
            let input = input.convert_element_type(data_type).unwrap();
            let r#type = input.r#type().into_owned();
            let definition = match data_type {
                DataType::U8 => copy::definition::<u8>(&r#type),
                DataType::BF16 => copy::definition::<bf16>(&r#type),
                _ => copy::definition::<f32>(&r#type),
            }
            .unwrap();
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                Target::new(10, 0).unwrap(),
                Options::default().with_launch(Launch::new(32).unwrap()),
                KernelSchedule::new(),
                MosaicGpuCustomCallAdapter,
                8,
            )
            .unwrap();
            let actual = run_gpu_kernel(&session, &definition, binding, std::slice::from_ref(&input));
            assert_eq!(actual, input.logical_bytes());
        }
    }

    #[test]
    fn test_lowering_write_leader() {
        // Only the first block of a pair enters the loop that evaluates and stores the elements.
        let context = Context::new();
        let definition = copy_definition(ArrayType::new_static(DataType::F32, [1024]));
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let module = module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap().into_module();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let block = body.argument(0).unwrap().as_ref();
        let [read, write] = named_operations(&module, "scf.for");
        assert_eq!(read.parent_operation().unwrap(), Some(launch));
        let guard = write.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        assert_eq!([0, 1].map(|rank| evaluate(guard.operand_value(0).unwrap(), vec![(block, rank)])), [1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_write_leader_scratch() {
        // Each block of a pair fills its own scratch buffer. Only the write to global memory belongs to the first block.
        let parameter =
            |access| KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [1024]), access).unwrap();
        let parameters = vec![parameter(KernelParameterAccess::ReadOnly), parameter(KernelParameterAccess::WriteOnly)];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let scratch = references[0].context().scratch::<f32>([1024], 4)?;
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();

        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let module = module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap().into_module();
        let loops: [_; 4] = named_operations(&module, "scf.for");
        let guarded =
            loops.map(|elements| elements.parent_operation().unwrap().unwrap().name().as_str() == Ok("scf.if"));
        assert_eq!(guarded, [false, false, false, true]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_partitioned_copies() {
        #[kernel(crate = "ryft_kernels")]
        fn copied<const ROWS: usize>(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [ROWS, 64])] output: &mut Array,
        ) {
            let a = scratch_aligned::<f32>([ROWS, 64], 16);
            let b = scratch_aligned::<f32>([ROWS, 64], 16);
            let first = left.copy_to(a);
            let second = right.copy_to(b);
            first.wait();
            second.wait();
            output.store(a.load() + b.load());
        }

        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch);
        let schedule = KernelSchedule::new();
        let tile = ArrayType::new_static(DataType::F32, [16, 64]);
        let definition = copied::definition::<16>(&tile, &tile).unwrap();
        let kernel = definition.verify().unwrap();
        let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_eq!(lowered.shared_memory_bytes, 4096);
        let module = lowered.into_module();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let block = body.argument(0).unwrap().as_ref();
        let [_, _, rows] = named_operations(&module, "scf.for");
        named_operations::<1>(&module, "nvgpu.device_async_wait");
        named_operations::<0>(&module, "nvvm.cluster.wait");

        // Both blocks copy four consecutive elements per lane and read the same local offsets.
        for copy in named_operations::<2>(&module, "nvgpu.device_async_copy") {
            let vectors = copy.parent_operation().unwrap().unwrap();
            let body = vectors.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let index = body.argument(0).unwrap().as_ref();
            assert_eq!(copy.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value(), 4);
            assert_eq!(integer_constant(vectors.operand_value(1).unwrap()), 128);
            for rank in 0..2 {
                for lane in [0, 15, 16, 63, 127] {
                    let value = |i| evaluate(copy.operand_value(i).unwrap(), vec![(block, rank), (index, lane)]);
                    assert_eq!(value(1), 4 * lane);
                    assert_eq!(value(3), 512 * rank + 4 * lane);
                }
            }
        }

        let index = rows.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().argument(0).unwrap().as_ref();
        let stores = named_operations::<4>(&module, "memref.store");
        let loads = named_operations::<8>(&module, "memref.load");
        for ((store, pair), offset) in stores.iter().zip(loads.as_chunks::<2>().0).zip([0, 1, 256, 257]) {
            for rank in 0..2 {
                for element in [0, 62, 64, 254] {
                    let value = |value| evaluate(value, vec![(block, rank), (index, element)]);
                    let local = element + offset;
                    assert!(pair.iter().all(|load| value(load.operand_value(1).unwrap()) == local));
                    assert_eq!(value(store.operand_value(2).unwrap()), 512 * rank + local);
                }
            }
        }
        assert_serializes(&module);

        let tile = ArrayType::new_static(DataType::F32, [128, 64]);
        let definition = copied::definition::<128>(&tile, &tile).unwrap();
        let kernel = definition.verify().unwrap();
        for depth in [1, 2] {
            let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(depth).unwrap());
            let compiled = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(compiled.shared_memory_bytes(), 32 * 1024);
            let emitted = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            named_operations::<2>(&emitted, "nvgpu.device_async_create_group");
            let waits =
                operations(&emitted).into_iter().filter(|op| op.name().as_str() == Ok("nvgpu.device_async_wait"));
            assert_eq!(waits.count(), if depth == 1 { 2 } else { 1 });
            assert_serializes(&emitted);
        }
        let dynamic = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        let dynamic = options.clone().with_loop_schedule(LoopSchedule::Explicit(dynamic));
        let plan = Plan::new(&kernel, &target, &dynamic, &schedule).unwrap();
        assert!(plan.grid_claim.is_some());
        assert!(!plan.partitioned_copies);
        let fits = schedule.with_maximum_scratch_bytes(32 * 1024);
        assert!(Plan::new(&kernel, &target, &options, &fits).unwrap().partitioned_copies);
        let short = schedule.with_maximum_scratch_bytes(32 * 1024 - 1);
        assert!(matches!(Plan::new(&kernel, &target, &options, &short), Err(Error::SharedMemory { .. })));
        let other = Target::new(10, 3).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        assert!(!Plan::new(&kernel, &other, &options, &schedule).unwrap().partitioned_copies);
        let options = options.with_tma(true);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(!plan.partitioned_copies);
        assert_eq!(plan.tma_copies.len(), 2);
        assert_eq!(plan.shared_memory.bytes, 65560);
    }

    #[test]
    fn test_lowering_partitioned_copies_with_conversion() {
        let parameters = [
            (DataType::F32, KernelParameterAccess::ReadOnly),
            (DataType::I32, KernelParameterAccess::ReadOnly),
            (DataType::F16, KernelParameterAccess::WriteOnly),
        ]
        .map(|(element, access)| {
            KernelParameter::whole_array(ArrayType::new_static(element, [16, 64]), access).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let left = context.scratch::<f32>([16, 64], 16)?;
            let right = context.scratch::<i32>([16, 64], 16)?;
            context.wait(&context.async_copy(&references[0], &left)?)?;
            context.wait(&context.async_copy(&references[1], &right)?)?;
            let value = left.read()?.add(&right.read()?.convert_element_type(DataType::F32)?)?;
            references[2].write(&value.convert_element_type(DataType::F16)?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch);
        let target = Target::new(10, 0).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let events = operations(&module)
            .into_iter()
            .filter_map(|op| match op.name().as_str().unwrap() {
                "nvgpu.device_async_create_group" => Some("commit"),
                "nvgpu.device_async_wait" => Some("wait"),
                "gpu.barrier" => Some("publish"),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(events, ["commit", "wait", "publish", "commit", "wait", "publish"]);
        named_operations::<0>(&module, "nvvm.cluster.wait");

        // Rank one starts at element 512 in each global buffer, regardless of element width.
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let block = body.argument(0).unwrap().as_ref();
        let [_, _, rows] = named_operations(&module, "scf.for");
        let index = rows.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().argument(0).unwrap().as_ref();
        let value = |v| evaluate(v, vec![(block, 1), (index, 0)]);
        let [first, ..] = named_operations::<4>(&module, "memref.store");
        assert_eq!(value(first.operand_value(2).unwrap()), 512);
        let [left, right, ..] = named_operations::<8>(&module, "memref.load");
        for load in [left, right] {
            assert_eq!(value(load.operand_value(1).unwrap()), 0);
        }
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_partitioned_copies_fallback() {
        #[kernel(crate = "ryft_kernels")]
        fn transformed(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [16, 64])] output: &mut Array,
        ) {
            let tile = scratch_aligned::<f32>([16, 64], 16);
            let token = input.slice([1..17, 0..64]).copy_to(tile);
            token.wait();
            let x = tile.load();
            output.store(x + x);
        }

        #[kernel(crate = "ryft_kernels")]
        fn shared_source(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [16, 64])] output: &mut Array,
        ) {
            let tile = scratch_aligned::<f32>([16, 64], 16);
            let token = input.copy_to(tile);
            token.wait();
            output.store(tile.load() + input.load());
        }

        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch);
        let schedule = KernelSchedule::new();
        for definition in [
            transformed::definition(&ArrayType::new_static(DataType::F32, [17, 64])).unwrap(),
            shared_source::definition(&ArrayType::new_static(DataType::F32, [16, 64])).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert!(plan.partitioned_store.is_some());
            assert!(!plan.partitioned_copies);
            assert_eq!(plan.shared_memory.bytes, 4096);
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            named_operations::<1>(&module, "nvgpu.device_async_wait");
            named_operations::<2>(&module, "nvvm.cluster.wait");
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_write_partition() {
        let tile = ArrayType::new_static(DataType::F32, [8, 64]);
        let parameters =
            [KernelParameterAccess::ReadOnly, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(tile.clone(), access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let left = context.scratch::<f32>([8, 64], 16)?;
            let right = context.scratch::<f32>([8, 64], 16)?;
            for (source, destination) in references.iter().zip([&left, &right]) {
                context.wait(&context.async_copy(source, destination)?)?;
            }
            references[2].write(&left.read()?.mul(&right.read()?)?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch).with_tma(true);
        let target = Target::new(10, 0).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let [block, thread] = [0, 3].map(|index| body.argument(index).unwrap().as_ref());

        // The threads of each block divide half of the 8 * 64 elements among themselves. Each one gets two neighbors.
        let [rows] = named_operations(&module, "scf.for");
        assert_eq!(evaluate(rows.operand_value(0).unwrap(), vec![(thread, 5)]), 10);
        assert_eq!(integer_constant(rows.operand_value(1).unwrap()), 256);
        assert_eq!(integer_constant(rows.operand_value(2).unwrap()), 256);

        // The second block reads and writes the second half. Neither block is masked as in an ordinary paired write.
        let index = rows.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().argument(0).unwrap().as_ref();
        let stores = named_operations::<2>(&module, "memref.store");
        let loads = named_operations::<4>(&module, "memref.load");
        for (position, (store, loads)) in stores.iter().zip(loads.chunks(2)).enumerate() {
            assert_eq!(global_slot(store.operand_value(1).unwrap()), 2);
            let valid = store.parent_operation().unwrap().unwrap().operand_value(0).unwrap();
            assert!(loads.iter().all(|load| is_shared(load.operand_value(0).unwrap())));
            assert_ne!(loads[0].operand_value(0).unwrap(), loads[1].operand_value(0).unwrap());
            for rank in 0..2 {
                for element in [0, 2, 62, 64, 126, 128, 254] {
                    let value = |value| evaluate(value, vec![(block, rank), (index, element)]);
                    let expected = 256 * rank + element + position;
                    assert_eq!(value(store.operand_value(2).unwrap()), expected);
                    assert!(loads.iter().all(|load| value(load.operand_value(1).unwrap()) == expected));
                    assert_eq!(value(valid), 1);
                }
            }
        }
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_write_pair() {
        let array = ArrayType::new_static(DataType::F32, [128]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(array, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let x = references[0].read()?;
            references[1].write(&x.mul(&x)?)
        })
        .unwrap();
        let derivative = definition.verify().unwrap().jvp(&[0]).unwrap();
        let verified = derivative.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let module = module(&context, &verified, &target, &Options::default(), &KernelSchedule::default())
            .unwrap()
            .into_module();

        // The first output receives `x * x` and the second one receives its tangent `x * dx + x * dx`.
        let slot = |value| {
            let read = producer(value);
            let loads = named_operations::<6>(&module, "memref.load");
            let load = loads.into_iter().find(|load| load.parent_operation().unwrap() == Some(read)).unwrap();
            global_slot(load.operand_value(0).unwrap())
        };
        let factors = |value| {
            let product = producer(value);
            assert_eq!(product.name().as_str(), Ok("arith.mulf"));
            [0, 1].map(|input| slot(product.operand_value(input).unwrap()))
        };
        let [primal, tangent] = named_operations(&module, "memref.store");
        assert_eq!([primal, tangent].map(|store| global_slot(store.operand_value(1).unwrap())), [2, 3]);
        assert_eq!(factors(primal.operand_value(0).unwrap()), [0, 0]);
        let sum = producer(tangent.operand_value(0).unwrap());
        assert_eq!(sum.name().as_str(), Ok("arith.addf"));
        assert_eq!([0, 1].map(|input| factors(sum.operand_value(input).unwrap())), [[0, 1], [0, 1]]);

        // Every load precedes both stores and one barrier publishes them together.
        let events = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| matches!(name.as_str(), "memref.load" | "memref.store" | "gpu.barrier"))
            .collect::<Vec<_>>();
        assert_eq!(events, [&["memref.load"; 6][..], &["memref.store"; 2], &["gpu.barrier"]].concat());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_barrier_without_communication() {
        // Arithmetic still needs hardware barriers. The simulator can skip them when no new communication occurred.
        let array = ArrayType::new_static(DataType::F32, [4]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(array, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<f32>([4], 16)?;
            let token = context.async_copy(&references[0], &scratch)?;
            context.wait(&token)?;
            let mut value = scratch.read()?;
            for _ in 0..65 {
                let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
                value = context.bind(add, vec![], &[value.clone(), value])?.remove(0);
            }
            references[1].write(&value)
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(1024).unwrap());
        let module = module(&mlir_context, &verified, &target, &options, &KernelSchedule::default())
            .unwrap()
            .into_module();
        assert_eq!(control_snapshot(&module).iter().filter(|name| *name == "gpu.barrier").count(), 68);
    }

    #[test]
    fn test_lowering_join_threads_requires_all_threads() {
        // The replay records a barrier for the whole block, so only the emission can notice that some threads skip it.
        let context = Context::new();
        for (participants, threads) in
            [(Participants::FirstWarp, 32), (Participants::FirstWarp, 64), (Participants::FirstThread, 32)]
        {
            let mut result = None;
            let module = build(
                &context,
                &Target::new(12, 0).unwrap(),
                Launch::new(threads).unwrap(),
                "join",
                &[],
                &SharedMemory::default(),
                &[],
                [1, 1, 1],
                |block, _, _, _| {
                    let mut lowering = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                    lowering.active_threads = 0..threads;
                    let roles = ProductRoles::shared(AccumulatorStorage::Registers, threads);
                    lowering.synchronization = vec![synchronization(roles)];
                    lowering.with_participants(block, participants, |lowering, body| {
                        result = Some(lowering.join_threads(body));
                        Ok(())
                    })?;
                    assert_eq!(lowering.active_threads, 0..threads);
                    lowering.join_threads(block)
                },
            );
            assert!(module.is_ok());
            let result = result.unwrap();
            if participants == Participants::FirstWarp && threads == 32 {
                assert!(result.is_ok());
            } else {
                assert!(matches!(
                    result,
                    Err(Error::Synchronization(SynchronizationError::Barrier {
                        reason: "requires every thread of the block to reach it",
                        ..
                    })),
                ));
            }
        }
    }

    #[test]
    fn test_lowering_barrier_drains_async_copy() {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let predicate = references[0].read()?;
            let scratch = context.scratch::<f32>([4], 16)?;
            let token = context.async_copy(&references[1], &scratch)?;
            let data = references[1].read()?;
            let output = predicate.condition(
                |inputs| {
                    inputs[0].context().bind(
                        ArrayIrOperation::from(AddOperation::new()),
                        vec![],
                        &[inputs[0].clone(), inputs[0].clone()],
                    )
                },
                Ok,
                vec![data],
            )?;
            context.wait(&token)?;
            references[2].write(&output[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();

        // In one block, the independent read can finish before the wait at the branch. A cluster must first
        // drain all copies before the read's rendezvous between blocks.
        for (blocks, prefix) in
            [(1, ["gpu.barrier", "wait", "gpu.barrier"]), (2, ["wait", "gpu.barrier", "nvvm.cluster.arrive"])]
        {
            let target = Target::new(9, 0).unwrap();
            let options =
                Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let module =
                module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap().into_module();
            let operations = operations(&module);
            let group = operations
                .iter()
                .position(|operation| operation.name().as_str() == Ok("nvgpu.device_async_create_group"))
                .unwrap();
            let mut events = Vec::new();
            for operation in &operations[group + 1..] {
                let name = operation.name();
                match name.as_str().unwrap() {
                    "nvgpu.device_async_wait" => {
                        assert_eq!(operation.integer_attribute(NUM_GROUPS_ATTRIBUTE).unwrap().signless_value(), 0,);
                        events.push("wait".to_owned());
                    }
                    "gpu.barrier" | "nvvm.cluster.arrive" => events.push(name.as_str().unwrap().to_owned()),
                    "scf.if" if producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("memref.load") => {
                        events.push("branch".to_owned());
                        break;
                    }
                    _ => {}
                }
            }
            assert_eq!(&events[..3], &prefix);
            assert_eq!(events.last().unwrap(), "branch");
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_grid_prefetch() {
        /// Adds the first and third tiles of each mapped window.
        #[kernel(crate = "ryft_kernels", grid(point = 2))]
        fn add_tiles(
            #[input(data_type = F32, rank = 1, block = [16], index = [point])] input: &Array,
            #[output(data_type = F32, shape = [8], block = [4], index = [point])] output: &mut Array,
        ) {
            let tiles = input.tiles([4]).pad(0.0);
            output.store(tiles.load([0u32]) + tiles.load([2u32]));
        }

        let definition = add_tiles::definition(&ArrayType::new_static(DataType::F32, [32])).unwrap();
        let input = Array::vector((0..32).map(|i| i as f32).collect()).unwrap();
        let expected = Array::vector(vec![8.0f32, 10.0, 12.0, 14.0, 40.0, 42.0, 44.0, 46.0]).unwrap();
        assert_eq!(definition.interpret(vec![input], 2), Ok(vec![expected]));

        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let load = work.entry().load(1).unwrap();
        let plan = Schedule::ordinary(&work).with_prefetch(&load).unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
        let options = options.with_loop_schedule(LoopSchedule::Explicit(plan));
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let id = load.instruction();
        let setting = format!("l2_prefetch[{},{}]", id.region().index(), id.index());
        assert_eq!(report.settings()[&setting], KernelSetting::Applied("parameter 0, 16 bytes at byte 32".into()));
        assert_ne!(Compiler.code_generation_key(&target, &options, &report).unwrap(), key);

        // Only thread zero issues the hint. The scheduled load still reads global memory after it.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [prefetch] = named_operations(&module, "nvvm.cp.async.bulk.prefetch");
        assert_eq!(prefetch.operand_value(0).unwrap().r#type().unwrap().to_string(), "!llvm.ptr<1>");
        assert_eq!(integer_constant(prefetch.operand_value(1).unwrap()), 16);
        let guard = prefetch.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let issuer = producer(guard.operand_value(0).unwrap());
        assert_eq!(
            issuer.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(issuer.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 3);
        assert_eq!(integer_constant(issuer.operand_value(1).unwrap()), 1);
        assert_eq!(global_accesses(&module), ["load", "load", "store"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_address_index_predicate() {
        let mlir_context = Context::new();
        let source_type = ArrayType::new_static(DataType::F32, [3]);
        let module = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            Launch::new(32).unwrap(),
            "masked_scalar",
            &[(0, source_type.clone())],
            &SharedMemory::default(),
            &[],
            [1, 1, 1],
            |block, globals, _, _| {
                let lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let source = lowering.reference(
                    block,
                    Buffer {
                        owner: ValueId::new(RegionId::new(0), AtomId::new(0)),
                        storage: Storage::Global(globals[0]),
                        r#type: source_type.clone(),
                    },
                )?;
                let zero = lowering.index(block, 0)?;
                let window = lowering.window(block, &source, &[zero], &[8])?;
                let scalar = lowering.apply_transform(
                    block,
                    &window,
                    &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(7) },
                    &[],
                )?;
                assert_eq!(scalar.shape, Vec::<usize>::new());
                assert_eq!(scalar.valid_extents.len(), 0);
                let predicate = scalar.predicate.unwrap();
                let (_, valid) = lowering.address(block, &scalar, zero)?;
                let guard = block.operations()?.last().unwrap()?;
                assert_eq!(guard.name().as_str(), Ok("arith.andi"));
                assert_eq!(guard.operand_value(1)?, predicate);
                assert_eq!(guard.result(0)?.as_ref(), valid);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(module.verify(), Ok(true));
    }

    #[test]
    fn test_lowering_read_matrix() {
        /// Select one matrix with a staged index and copy it to the output.
        #[kernel(crate = "ryft_kernels")]
        fn select_matrix(
            #[input(data_type = BF16, rank = 3)] matrices: &Array,
            #[output(data_type = BF16, shape = [matrices.shape()[1], matrices.shape()[2]])] output: &mut Array,
        ) {
            output.store(matrices.dynamic_index(0, 1i64).load());
        }

        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // A partial group of threads and a ninth value per thread must both keep the strided loop.
        for (rows, loads) in [(2, 1), (4, 2), (8, 4), (15, 1), (16, 8), (18, 1)] {
            let matrices = ArrayType::new_static(DataType::BF16, [2, rows, 16]);
            let definition = select_matrix::definition(&matrices).unwrap();
            let kernel = definition.verify().unwrap();
            let module = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap().into_module();
            let mut memory = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "memref.load" => memory.push("load"),
                    "memref.store" => memory.push("store"),
                    "gpu.barrier" => return WalkResult::Interrupt,
                    _ => {}
                }
                WalkResult::Advance
            });
            assert_eq!(memory, [vec!["load"; loads], vec!["store"; loads]].concat());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_read_matrix_vectors() {
        /// The first tile fits. The last five rows of the second tile require padding.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn copy<T: ArrayElement, const COLUMNS: usize>(
            #[input(data_type = T, rank = 2)] source: &Array,
            #[output(data_type = T, shape = [32, COLUMNS], block = [16, COLUMNS], index = [tile, 0])]
            output: &mut Array,
        ) {
            let tiles = source.tiles([16, COLUMNS]).pad(1.0);
            output.store(tiles.load([tile, 0]));
        }

        let context = Context::new();
        for (data_type, stride, loads) in [
            (DataType::BF16, 128, 4),
            (DataType::BF16, 127, 0),
            (DataType::F16, 128, 4),
            (DataType::F16, 127, 0),
            (DataType::F16, 256, 16),
        ] {
            let input = ArrayType::new_static(data_type, [27, stride]);
            let (definition, width) = if data_type == DataType::BF16 {
                (copy::definition::<bf16, 64>(&input).unwrap(), 64)
            } else if stride == 256 {
                (copy::definition::<f16, 256>(&input).unwrap(), 256)
            } else {
                (copy::definition::<f16, 64>(&input).unwrap(), 64)
            };
            let module = lower_module(&context, &definition);

            // Only an aligned row stride permits vector transfers. Both cases retain the scalar fallback.
            let [launch] = named_operations(&module, "gpu.launch");
            let mut memory = Vec::new();
            let mut vectors = Vec::new();
            launch.walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "llvm.load" | "llvm.store" => {
                        assert_eq!(operation.integer_attribute("alignment").unwrap().signless_value(), 16);
                        vectors.push(operation);
                        memory.push(if operation.name().as_str() == Ok("llvm.load") { "load" } else { "store" });
                    }
                    "memref.load" => memory.push("scalar"),
                    "gpu.barrier" => return WalkResult::Interrupt,
                    _ => {}
                }
                WalkResult::Advance
            });
            let batch = [vec!["load"; loads.min(8)], vec!["store"; loads.min(8)]].concat();
            let mut expected = batch.repeat(if loads > 8 { 2 } else { 1 });
            expected.extend(["scalar"; 16]);
            assert_eq!(memory, expected);

            // Even with an aligned stride, the final element must be in bounds and the first one aligned.
            if let Some((first, rest)) = vectors.split_first() {
                let branch = first.parent_operation().unwrap().unwrap();
                assert_eq!(branch.name().as_str(), Ok("scf.if"));
                for operation in rest {
                    assert_eq!(operation.parent_operation().unwrap(), Some(branch));
                }

                let guard = producer(branch.operand_value(0).unwrap());
                assert_eq!(guard.name().as_str(), Ok("arith.andi"));
                let complete = producer(guard.operand_value(0).unwrap());
                assert_eq!(complete.name().as_str(), Ok("arith.andi"));
                let columns = producer(complete.operand_value(0).unwrap());
                let valid = producer(columns.operand_value(1).unwrap());
                let column = producer(valid.operand_value(0).unwrap());
                assert_eq!(integer_constant(column.operand_value(0).unwrap()), 16 * width - 1);

                let aligned = producer(guard.operand_value(1).unwrap());
                assert_eq!(aligned.name().as_str(), Ok("arith.cmpi"));
                assert_eq!(
                    aligned.integer_attribute("predicate").unwrap().signless_value(),
                    IntegerComparisonPredicate::Equal as i64,
                );
                assert_eq!(integer_constant(aligned.operand_value(1).unwrap()), 0);
                let remainder = producer(aligned.operand_value(0).unwrap());
                assert_eq!(remainder.name().as_str(), Ok("arith.remui"));
                assert_eq!(integer_constant(remainder.operand_value(1).unwrap()), 8);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_read_masked() {
        let r#type = ArrayType::new_static(DataType::I32, [4]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, false])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::vector(vec![-1i32; 4])?))?;
            let value =
                context.bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask, other])?.remove(0);
            references[1].write(&value)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![3i32, 4, 5, 6]).unwrap()], 1),
            Ok(vec![Array::vector(vec![3i32, -1, 5, -1]).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, parameter_slots: slots, .. } = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_eq!(slots, [0, 1]);

        // The guard combines window validity with the matching element of the mask. The false branch must load
        // the explicitly supplied vector, even when every element of that vector has the same value.
        let operations = operations(&module);
        let select = operations
            .iter()
            .find(|operation| operation.name().as_str() == Ok("scf.if") && operation.result_count() == 1)
            .unwrap();
        let guard = producer(select.operand_value(0).unwrap());
        assert_eq!(guard.name().as_str(), Ok("arith.andi"));
        assert_eq!(producer(guard.operand_value(0).unwrap()).name().as_str(), Ok("arith.andi"));
        let mask = producer(guard.operand_value(1).unwrap());
        assert_eq!(mask.name().as_str(), Ok("memref.load"));
        assert_eq!(mask.operand_value(0).unwrap().r#type().unwrap().to_string(), "memref<4xi1, 3>");

        let fallback = operations
            .iter()
            .find(|operation| {
                operation.name().as_str() == Ok("memref.store")
                    && operation.operand_value(0).unwrap().r#type().unwrap()
                        == mlir_context.signless_integer_type(32).as_ref()
            })
            .unwrap();
        assert_eq!(integer_constant(fallback.operand_value(0).unwrap()), -1);
        let branch = select.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let result = branch.operations().unwrap().last().unwrap().unwrap();
        let other = producer(result.operand_value(0).unwrap());
        assert_eq!(other.name().as_str(), Ok("memref.load"));
        assert_eq!(other.operand_value(0).unwrap(), fallback.operand_value(1).unwrap());
        assert_eq!(other.operand_value(1).unwrap(), mask.operand_value(1).unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_add_update() {
        // A rank-0 update broadcasts to every element of the view.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let update = context.lift(ArrayIrValue::Array(Array::scalar(2i32)?))?;
            context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 1),
            Ok(vec![Array::vector(vec![3i32, 4, 5]).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let module = module(&mlir_context, &verified, &target, &options, &KernelSchedule::default())
            .unwrap()
            .into_module();

        // The peer must skip both the destination load and the store.
        let mut accesses = Vec::new();
        for operation in operations(&module) {
            let name = operation.name();
            let name = name.as_str().unwrap();
            let buffer = match name {
                "memref.load" => operation.operand_value(0).unwrap(),
                "memref.store" => operation.operand_value(1).unwrap(),
                _ => continue,
            };
            if buffer.r#type().unwrap().to_string() == "memref<3xi32>" {
                let guard = operation.parent_operation().unwrap().unwrap();
                assert_eq!(guard.name().as_str(), Ok("scf.if"));
                assert_pair_leader(producer(guard.operand_value(0).unwrap()));
                accesses.push(name.to_owned());
            }
        }
        assert_eq!(accesses, ["memref.load", "memref.store"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_add_update_broadcast() {
        let parameter = KernelParameter::whole_array(
            ArrayType::new_static(DataType::I32, [2, 3]),
            KernelParameterAccess::ReadWrite,
        )
        .unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        for (update, expected, extent) in [
            (Array::vector(vec![1i32, 2, 3]).unwrap(), vec![1, 2, 3, 1, 2, 3], 3),
            (Array::matrix(2, 1, vec![1i32, 2]).unwrap(), vec![1, 1, 1, 2, 2, 2], 2),
        ] {
            let definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let value = references[0].context().lift(ArrayIrValue::Array(update))?;
                references[0].context().accumulate(&references[0], &value, BoundaryPolicy::InBounds)
            })
            .unwrap();
            let input = Array::matrix(2, 3, vec![0i32; 6]).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::matrix(2, 3, expected).unwrap()]));

            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);

            let operations = operations(&module);
            let update = operations
                .iter()
                .find(|operation| {
                    operation.name().as_str() == Ok("memref.load") && is_shared(operation.operand_value(0).unwrap())
                })
                .unwrap();
            let mut offset = producer(update.operand_value(1).unwrap());

            // A unit axis contributes zero. A missing leading axis contributes no term at all.
            if extent == 2 {
                assert_eq!(integer_constant(offset.operand_value(1).unwrap()), 0);
                let product = producer(offset.operand_value(0).unwrap());
                assert_eq!(integer_constant(product.operand_value(1).unwrap()), 1);
                offset = producer(product.operand_value(0).unwrap());
            }
            let coordinate = producer(offset.operand_value(1).unwrap());
            assert_eq!(coordinate.name().as_str(), Ok("arith.remui"));
            assert_eq!(integer_constant(coordinate.operand_value(1).unwrap()), extent);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_window_mask() {
        // The second window has one valid element, and a store under the window mask initializes the masked output.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?;
            let mask = context.window_mask(&references[0])?;
            context.masked_store(&references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
        let batched = definition.batched(2, &[Some(0)], 10).unwrap();
        for case in [&definition, &batched] {
            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, case);

            // The distributed store must use the mask that was published after initializing the literal.
            let operations = operations(&module);
            let mut stores =
                operations.iter().filter(|operation| operation.name().as_str() == Ok("memref.store")).rev();
            let store = stores.next().unwrap();
            let mask = stores.next().unwrap();
            let valid = producer(mask.operand_value(0).unwrap());
            assert_eq!(valid.name().as_str(), Ok("arith.andi"));
            let comparison = producer(valid.operand_value(1).unwrap());
            assert_eq!(
                comparison.integer_attribute("predicate").unwrap().signless_value(),
                IntegerComparisonPredicate::UnsignedLessThan as i64,
            );
            let guard = store.parent_operation().unwrap().unwrap();
            assert_eq!(guard.name().as_str(), Ok("scf.if"));
            let predicate = producer(guard.operand_value(0).unwrap());
            assert_eq!(predicate.name().as_str(), Ok("arith.andi"));
            let read = producer(predicate.operand_value(1).unwrap());
            assert_eq!(read.name().as_str(), Ok("memref.load"));
            assert_eq!(read.operand_value(0).unwrap(), mask.operand_value(1).unwrap());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_uniform_scalars() {
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            let context = coordinates[0].context();
            let scalar =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &coordinates)?;
            let one = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
            let sum = context.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[scalar[0].clone(), one])?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "extent",
                    DimensionBounds::new(1, Some(3)).unwrap(),
                ))),
                vec![],
                &sum,
            )?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, parameter_slots: slots, shared_memory_bytes: bytes, .. } = module(
            &mlir_context,
            &kernel,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_eq!(slots, Vec::<usize>::new());
        assert_eq!(bytes, 0);

        // Uniform arithmetic avoids storage and synchronization. The ordered check still executes.
        let instructions = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| {
                matches!(
                    name.as_str(),
                    "arith.index_cast"
                        | "arith.addi"
                        | "gpu.barrier"
                        | "llvm.intr.trap"
                        | "memref.load"
                        | "memref.store",
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(instructions, ["arith.index_cast", "arith.addi", "llvm.intr.trap", "arith.index_cast"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_dimension_size_refined_input() {
        let variable = DimensionVariable::new("extent", DimensionBounds::new(2, Some(8)).unwrap());
        let declared = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)]));
        let size = DimensionSizeOperation::new(&declared, 0).unwrap();
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let extent = context.bind(ArrayIrOperation::DimensionSize(size), vec![], &[references[0].read()?])?;
            let scalar =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &extent)?;
            references[1].write(&scalar[0])
        })
        .unwrap();

        // The selected dimension is static at the instruction even though its declaration permits other sizes.
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);
        let operations = operations(&module);
        let store = operations
            .iter()
            .find(|operation| {
                operation.name().as_str() == Ok("memref.store") && !is_shared(operation.operand_value(1).unwrap())
            })
            .unwrap();
        let cast = producer(store.operand_value(0).unwrap());
        assert_eq!(cast.name().as_str(), Ok("arith.index_cast"));
        assert_eq!(integer_constant(cast.operand_value(0).unwrap()), 3);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_reference_swap() {
        let array = ArrayType::new_static(DataType::F32, [4]);
        for (masked, live) in [(false, false), (true, false), (false, true), (true, true)] {
            let access = if live { KernelParameterAccess::ReadWrite } else { KernelParameterAccess::WriteOnly };
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    KernelParameter::whole_array(array.clone(), access).unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let context = references[0].context();
                let value = references[0].read()?;
                let previous = if masked {
                    // A write-only destination must be initialized at every element.
                    let elements = if live { vec![true, false, true, false] } else { vec![true; 4] };
                    let mask = context.lift(ArrayIrValue::Array(Array::vector(elements)?))?;
                    context.masked_swap(&references[1], &value, &mask, -1f32)?
                } else {
                    references[1].swap(&value)?
                };
                if live {
                    references[1].write(&previous)?;
                }
                Ok(())
            })
            .unwrap();

            // Only a live exchange reads the destination before the first global store.
            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);
            let expected = if live { &["load", "load", "store", "store"][..] } else { &["load", "store"] };
            assert_eq!(global_accesses(&module), expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_reference_atomic_add_update() {
        /// Contributes one block reduction to a shared global scalar per logical grid point.
        #[kernel(crate = "ryft_kernels", grid(block = input.shape()[0].div_ceil(128)))]
        fn parallel_sum(
            #[input(data_type = F32, rank = 1, block = [128], index = [block])] input: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            total.atomic_accumulate(input.load().reduce_sum([0]));
        }

        let programs = 3;
        for (blocks, version, operation) in [(1, 3, Some(11)), (2, 4, None)] {
            let vector_type = ArrayType::new_static(DataType::F32, [programs * 128]);
            let scalar_type = ArrayType::scalar(DataType::F32);
            let definition = parallel_sum::definition(&vector_type, &scalar_type).unwrap();

            // These small integers and every partial sum are exactly representable in `F32` in any order.
            let elements = (0..programs * 128).map(|index| (index % 13) as f32 - 6.0).collect::<Vec<_>>();
            let expected = Array::scalar(10.0f32 + elements.iter().sum::<f32>()).unwrap();
            let inputs = vec![Array::vector(elements).unwrap(), Array::scalar(10.0f32).unwrap()];
            assert_eq!(definition.interpret(inputs, programs), Ok(vec![expected]));

            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(9, 0).unwrap().with_ptx_version(9, version);
            let options =
                Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let LoweredKernel { module, buffer_types, parameter_slots: slots, .. } =
                module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(buffer_types, vec![vector_type, scalar_type.clone(), scalar_type]);
            assert_eq!(slots, vec![0, 2]);

            let guard = assert_atomic_update(&module, operation, true, 4);
            let predicate = producer(guard.operand_value(0).unwrap());
            let thread = if blocks == 2 { assert_pair_leader(predicate) } else { predicate };
            assert_eq!(thread.name().as_str(), Ok("arith.cmpi"));
            assert_eq!(
                thread.integer_attribute("predicate").unwrap().signless_value(),
                IntegerComparisonPredicate::UnsignedLessThan as i64,
            );
            assert_eq!(thread.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 3);
            assert_eq!(integer_constant(thread.operand_value(1).unwrap()), 1);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_trace_event() {
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        for capacity in [0, 2] {
            let definition = trace_events(1 + 2 * capacity, &[u32::MAX]);
            let kernel = definition.verify().unwrap();
            let module =
                Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
            let [timer] = named_operations(&module, "llvm.inline_asm");
            assert!(timer.has_attribute("has_side_effects"));
            assert_eq!(
                timer.string_attribute("asm_string").unwrap().string().as_str(),
                Ok("mov.u64 $0, %globaltimer;")
            );
            assert_eq!(timer.string_attribute("constraints").unwrap().string().as_str(), Ok("=l,~{memory}"));
            let window = timer.parent_operation().unwrap().unwrap();
            let leader = window.parent_operation().unwrap().unwrap();
            let elected = leader.operand_value(0).unwrap();
            let thread = producer(elected).operand_value(0).unwrap();
            assert_eq!(thread.cast::<BlockArgumentRef>().unwrap().argument_index(), 3);
            assert_eq!([0, 1, 31].map(|index| evaluate(elected, vec![(thread, index)])), [1, 0, 0]);

            // Only the two event words are conditional on capacity. The counter always records overflow.
            let mut stores = operations(&module);
            stores.retain(|op| {
                op.name().as_str() == Ok("memref.store")
                    && op.operand_value(0).unwrap().r#type().unwrap() == context.signless_integer_type(64).as_ref()
            });
            let [id, time, publish] = stores.as_slice() else { panic!("expected two event stores and a count") };
            let guard = id.parent_operation().unwrap().unwrap();
            assert_eq!(time.parent_operation().unwrap(), Some(guard));
            assert_eq!(publish.parent_operation().unwrap(), Some(window));
            assert_eq!(integer_constant(id.operand_value(0).unwrap()), i64::from(u32::MAX));
            assert_eq!(time.operand_value(0).unwrap(), timer.result(0).unwrap().as_ref());
            let available = guard.operand_value(0).unwrap();
            let count = producer(available).operand_value(0).unwrap();
            let offset = publish.operand_value(2).unwrap();
            assert_eq!(producer(count).operand_value(1).unwrap(), offset);
            for initial in [0, 1, 2, 3, usize::MAX] {
                let value = |output| evaluate(output, vec![(count, initial), (offset, 11)]);
                assert_eq!(value(available), usize::from(initial < capacity));
                assert_eq!(value(publish.operand_value(0).unwrap()), initial.min(capacity) + 1);
                if initial < capacity {
                    assert_eq!(value(id.operand_value(2).unwrap()), 11 + 2 * initial + 1);
                    assert_eq!(value(time.operand_value(2).unwrap()), 11 + 2 * initial + 2);
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_trace_event_loop() {
        let buffer = ArrayType::new_static(DataType::U64, [7]);
        let parameter = KernelParameter::whole_array(buffer, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            references[0].context().for_loop(0..3, None, references.clone(), |_, state| {
                trace_event(&state[0], 42)?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        let [timer] = named_operations(&module, "llvm.inline_asm");
        assert_eq!(enclosing_loops(timer), 1);
        let [first, second] = named_operations(&module, "gpu.barrier");
        assert_eq!([first, second].map(enclosing_loops), [1, 1]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_atomic() {
        // Two parallel programs contribute disjoint pairs of inputs to the same output pair. Reading the high bit as a
        // sign changes both extrema. The bitwise operations depend only on the stored bits.
        for (operation, data_type, expected, code) in [
            (AtomicOperation::Min, DataType::I32, [-2, -8], 8),
            (AtomicOperation::Max, DataType::I32, [4, 13], 7),
            (AtomicOperation::Min, DataType::U32, [3, 9], 10),
            (AtomicOperation::Max, DataType::U32, [-2, -8], 9),
            (AtomicOperation::Min, DataType::I64, [-2, -8], 8),
            (AtomicOperation::Max, DataType::U64, [-2, -8], 9),
            (AtomicOperation::And, DataType::U32, [0, 8], 3),
            (AtomicOperation::Or, DataType::I32, [-1, -3], 5),
            (AtomicOperation::Xor, DataType::U64, [-7, -4], 6),
        ] {
            let vector = |values: Vec<i32>| match data_type {
                DataType::I32 => Array::vector(values).unwrap(),
                DataType::U32 => Array::vector(values.into_iter().map(|x| x as u32).collect()).unwrap(),
                DataType::I64 => Array::vector(values.into_iter().map(i64::from).collect()).unwrap(),
                DataType::U64 => Array::vector(values.into_iter().map(|x| x as u64).collect()).unwrap(),
                _ => unreachable!(),
            };
            let values = vector(vec![4, -8, 3, 9]);
            let initial = vector(vec![-2, 13]);
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![2],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::GridCoordinate(0)],
            };
            let parameters = vec![
                (values.r#type().into_owned(), KernelParameterAccess::ReadOnly, window),
                (initial.r#type().into_owned(), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
            ];
            let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                operation.update(&references[1], &references[0].read()?)
            })
            .unwrap();
            assert_eq!(definition.interpret(vec![values, initial], 2), Ok(vec![vector(expected.to_vec())]));

            // Each cluster issues just one update per element. A duplicate update would cancel the XOR.
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(9, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
            let LoweredKernel { module, parameter_slots: slots, .. } =
                module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(slots, vec![0, 2]);
            let guard = assert_atomic_update(&module, Some(code), false, (data_type.bit_width() / 8) as i64);
            assert_pair_leader(producer(guard.operand_value(0).unwrap()));
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_atomic_pairs() {
        // The first pair distinguishes the signs of zero. The next four elements include a NaN in each position, two
        // NaNs and opposing infinities. The last pair checks rounding and the smallest subnormal.
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        for (data_type, name, half_ulp, tiny) in [
            (DataType::F16, "f16", 2.0f32.powi(-11), f16::from_bits(1).to_f32()),
            (DataType::BF16, "bf16", 2.0f32.powi(-8), bf16::from_bits(1).to_f32()),
        ] {
            // Each row ends in two extra columns that the update must leave untouched.
            let matrix = |values: Vec<f32>| {
                Array::matrix(2, values.len() / 2, values).unwrap().convert_element_type(data_type).unwrap()
            };
            let initial = matrix(vec![-0.0, 0.0, nan, 4.0, 5.0, 6.0, nan, -inf, 1.0, tiny, 7.0, 8.0]);
            let values = matrix(vec![0.0, -0.0, 2.0, nan, nan, inf, half_ulp, tiny]);
            for (operation, opcode, expected) in [
                (AtomicOperation::Add, "add", [0.0, 0.0, nan, nan, 5.0, 6.0, nan, nan, 1.0, tiny + tiny, 7.0, 8.0]),
                (AtomicOperation::Min, "min", [-0.0, -0.0, 2.0, 4.0, 5.0, 6.0, nan, -inf, half_ulp, tiny, 7.0, 8.0]),
                (AtomicOperation::Max, "max", [0.0, 0.0, 2.0, 4.0, 5.0, 6.0, nan, inf, 1.0, tiny, 7.0, 8.0]),
            ] {
                let window = ParameterWindow::BlockIndices {
                    block_shape: vec![2, 4],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::Constant(0), MappingExpression::Constant(0)],
                };
                let parameters = vec![
                    (values.r#type().into_owned(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                    (initial.r#type().into_owned(), KernelParameterAccess::ReadWrite, window),
                ];

                // A sequential axis disables the isolated update optimization.
                let (axis, scope) = if operation == AtomicOperation::Min {
                    (GridAxis::sequential(1), "fence.sc.gpu; atom.acquire")
                } else {
                    (GridAxis::parallel(1), "atom.relaxed")
                };
                let grid = Grid::new(vec![axis]).unwrap();
                let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
                let definition = KernelDefinition::trace(call, |(references, _)| {
                    operation.update(&references[1], &references[0].read()?)
                })
                .unwrap();
                let output = definition.interpret(vec![values.clone(), initial.clone()], 1).unwrap();
                let actual = output[0].convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap();
                assert_eq!(actual.len(), expected.len());
                for (x, y) in actual.into_iter().zip(expected) {
                    if y.is_nan() {
                        assert!(x.is_nan());
                    } else {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }

                let kernel = definition.verify().unwrap();
                let module =
                    module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap().into_module();
                let [atomic] = named_operations(&module, "llvm.inline_asm");
                let assembly = atomic.string_attribute("asm_string").unwrap().string().as_str().unwrap();
                assert!(assembly.contains(&format!("{scope}.gpu.global.{opcode}.noftz.v2.{name}")));
                let guard = atomic.parent_operation().unwrap().unwrap();
                assert_pair_leader(producer(guard.operand_value(0).unwrap()));
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_instruction_atomic_partial_pairs() {
        // The first window starts on the second half of a pair. The second ends at the end of an odd-sized allocation.
        // Neither may read the other half to compute a replacement for the selected element.
        let context = Context::new();
        let target = Target::new(9, 0).unwrap().with_ptx_version(7, 8);
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        for (operation, data_type, start, values, initial, expected) in [
            (
                AtomicOperation::Add,
                DataType::F16,
                1,
                vec![-3.0f32, 2.0],
                vec![5.0, 6.0, 7.0, 4.0],
                vec![5.0, 3.0, 9.0, 4.0],
            ),
            (AtomicOperation::Min, DataType::BF16, 2, vec![-3.0], vec![5.0, 6.0, 7.0], vec![5.0, 6.0, -3.0]),
        ] {
            let vector = |values| Array::vector(values).unwrap().convert_element_type(data_type).unwrap();
            let window = ParameterWindow::ElementStarts {
                block_shape: vec![values.len()],
                boundary: BoundaryPolicy::InBounds,
                starts: vec![MappingExpression::Constant(start)],
            };
            let initial = vector(initial);
            let values = vector(values);
            let parameters = vec![
                (values.r#type().into_owned(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (initial.r#type().into_owned(), KernelParameterAccess::ReadWrite, window),
            ];
            let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                operation.update(&references[1], &references[0].read()?)
            })
            .unwrap();
            assert_eq!(definition.interpret(vec![values, initial], 1), Ok(vec![vector(expected)]));

            let kernel = definition.verify().unwrap();
            let module = module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap().into_module();
            let [atomic] = named_operations(&module, "llvm.inline_asm");
            let assembly = atomic.string_attribute("asm_string").unwrap().string().as_str().unwrap();
            let parent = atomic.parent_operation().unwrap().unwrap();
            let guard = if operation == AtomicOperation::Add {
                assert!(assembly.contains("atom.relaxed.gpu.global.add.noftz.f16"));
                parent
            } else {
                assert!(assembly.contains("min.bf16"));
                assert!(assembly.contains("atom.relaxed.gpu.global.cas.b16"));
                assert_eq!(parent.name().as_str(), Ok("scf.while"));
                parent.parent_operation().unwrap().unwrap()
            };
            assert_pair_leader(producer(guard.operand_value(0).unwrap()));
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_atomic_scratch() {
        let parameter = |data_type| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, [3]), KernelParameterAccess::ReadWrite)
                .unwrap()
        };
        let parameters = vec![parameter(DataType::U64), parameter(DataType::BF16)];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let bits = context.scratch::<u64>([3], 16)?;
            let values = context.scratch::<bf16>([3], 16)?;
            bits.write(&references[0].read()?)?;
            values.write(&references[1].read()?)?;
            AtomicOperation::Xor.update(&bits, &references[0].read()?)?;

            // Each block must update its own allocation, including when a loop captures the destination.
            context.for_loop(0..2, None, vec![values.clone(), references[1].clone()], |_, state| {
                AtomicOperation::Add.update(&state[0], &state[1].read()?)?;
                Ok(state)
            })?;
            references[0].write(&bits.read()?)?;
            references[1].write(&values.read()?)
        })
        .unwrap();
        let vector = |values| Array::vector(values).unwrap().convert_element_type(DataType::BF16).unwrap();
        let inputs = vec![Array::vector(vec![1u64, 2, 3]).unwrap(), vector(vec![-1.0f32, 2.0, 5.0])];
        let expected = vec![Array::vector(vec![0u64, 0, 0]).unwrap(), vector(vec![-3.0, 6.0, 15.0])];
        assert_eq!(definition.interpret(inputs, 1), Ok(expected));

        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let kernel = definition.verify().unwrap();
        let module = module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap().into_module();
        let [xor] = named_operations(&module, "llvm.atomicrmw");
        let [add] = named_operations(&module, "llvm.inline_asm");
        for atomic in [xor, add] {
            assert_eq!(atomic.operand_value(0).unwrap().r#type().unwrap().to_string(), "!llvm.ptr<3>");
        }
        assert_eq!(
            add.string_attribute("asm_string").unwrap().string().as_str(),
            Ok("fence.sc.gpu; atom.acquire.gpu.shared.add.noftz.bf16 $0, [$1], $2;"),
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_tile_load_view() {
        /// Multiplies four queries by a dynamically selected, masked `BF16` page.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] queries: &Array,
            #[input(data_type = BF16, rank = 3)] pages: &Array,
            #[input(data_type = U32, rank = 0)] page: &Array,
            #[input(data_type = Boolean, rank = 1)] live: &Array,
            #[input(data_type = Boolean, rank = 0)] enabled: &Array,
            #[output(data_type = F32, shape = [4, pages.shape()[1]])] output: &mut Array,
        ) {
            let result = if enabled.load() {
                let source = pages.tiles([1, pages.shape()[1], 128]).pad(0.0);
                let tile = source.load([page.load(), 0u32, 0u32]).reshape([pages.shape()[1], 128]);
                let masked = select(live.load().broadcast([pages.shape()[1], 128], [0]), tile, 0.0);
                queries.load().dot::<f32>(masked.transpose([1, 0]))
            } else {
                zeros::<f32>([4, pages.shape()[1]])
            };
            output.store(result);
        }

        let mlir_context = Context::new();

        // A single `BF16` page of 64 rows would consume the entire budget if materialized.
        let target = Target::new(12, 1).unwrap().with_maximum_shared_memory_bytes(16_384).unwrap();
        for (rows, expected_bytes) in [(16, 1840), (32, 2624), (64, 4192)] {
            let definition = product::definition(
                &ArrayType::new_static(DataType::BF16, [4, 128]),
                &ArrayType::new_static(DataType::BF16, [3, rows, 128]),
                &ArrayType::scalar(DataType::U32),
                &ArrayType::new_static(DataType::Boolean, [rows]),
                &ArrayType::scalar(DataType::Boolean),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let LoweredKernel { module, shared_memory_bytes: bytes, .. } =
                module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(bytes, expected_bytes);

            // One input comes from the CTA's query storage. The other is a guarded page access with the per-row mask
            // applied inside the contraction, before either `BF16` input is widened to `F32`.
            let mut conversions = operations(&module);
            conversions.retain(|operation| operation.name().as_str() == Ok("arith.extf"));
            let [query, page, ..] = conversions[..] else { unreachable!() };
            let query = producer(query.operand_value(0).unwrap());
            let page = producer(page.operand_value(0).unwrap());
            assert_eq!(query.name().as_str(), Ok("memref.load"));
            assert_eq!(page.name().as_str(), Ok("arith.select"));
            let tile = producer(page.operand_value(1).unwrap());
            assert_eq!(tile.name().as_str(), Ok("scf.if"));
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_tile_load_padding() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        for (start, expected) in [(3, vec![9f32, -1.0]), (4, vec![-1.0, -1.0])] {
            let definition = tile_load_definition(BoundaryPolicy::Masked, start, vec![]);
            assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(expected).unwrap()]));
            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);

            // The false branch uses the padding literal directly, even for a wholly invalid window.
            let operations = operations(&module);
            let read = operations.iter().find(|operation| operation.name().as_str() == Ok("memref.load")).unwrap();
            let guard = read.parent_operation().unwrap().unwrap();
            assert_eq!(guard.name().as_str(), Ok("scf.if"));
            let fallback = guard.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let result = fallback.operations().unwrap().last().unwrap().unwrap();
            let encoding = producer(result.operand_value(0).unwrap());
            assert_eq!(encoding.name().as_str(), Ok("arith.bitcast"));
            assert_eq!(integer_constant(encoding.operand_value(0).unwrap()) as u32, (-1f32).to_bits());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_tile_load_snapshot() {
        /// A store between a load and its only use must preserve the original elements.
        #[kernel(crate = "ryft_kernels")]
        fn increment(#[inout(data_type = I32, rank = 1)] values: &mut Array) {
            let source = values.tiles([4]).pad(0);
            let original = source.load([0u32]);
            values.store(zeros::<i32>([4]));
            values.store(original + 1);
        }

        let array = Array::vector(vec![7i32, 1, -4, 0]).unwrap();
        let definition = increment::definition(&array.r#type()).unwrap();
        assert_eq!(definition.interpret(vec![array], 1), Ok(vec![Array::vector(vec![8i32, 2, -3, 1]).unwrap()]));
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let mlir_context = Context::new();
        let module = module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap()
            .into_module();
        assert_eq!(global_accesses(&module), ["load", "store", "store"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_tile_store() {
        /// Writes a row in width-four tiles, clipping the final store to the destination.
        #[kernel(crate = "ryft_kernels")]
        fn update_cache(
            #[input(data_type = I32, rank = 0)] row: &Array,
            #[input(data_type = I32, rank = 1)] values: &Array,
            #[inout(data_type = I32, rank = 2)] cache: &mut Array,
        ) {
            let destination = cache.dynamic_index(0, row.load()).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([0i32], source.load([0i32]));
            destination.store([1i32], source.load([1i32]));
        }

        let definition = update_cache::definition(
            &ArrayType::scalar(DataType::I32),
            &ArrayType::new_static(DataType::I32, [6]),
            &ArrayType::new_static(DataType::I32, [3, 6]),
        )
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0), Some(0)], 2).unwrap();
        for definition in [&definition, &batched] {
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let LoweredKernel { module, parameter_slots: slots, .. } = module(
                &mlir_context,
                &verified,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();

            // The constant tile indices need no assertion token. The cache parameter uses its aliased output buffer.
            assert_eq!(slots, vec![0, 1, 3]);

            // Only global stores count toward the two clipped tiles.
            let mut stores = 0;
            for operation in operations(&module) {
                if operation.name().as_str() == Ok("memref.store") && !is_shared(operation.operand_value(1).unwrap()) {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.if"));
                    stores += 1;
                }
            }
            assert_eq!(stores, 2);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_tile_store_atomic() {
        /// Adds each program's row at runtime-selected positions. The last destination tile has one valid element.
        #[kernel(crate = "ryft_kernels", grid(program = 2))]
        fn scatter<T: ArrayElement>(
            #[input(data_type = T, rank = 2, block = [1, 256], index = [program, 0])] values: &Array,
            #[input(data_type = U32, rank = 1)] indices: &Array,
            #[inout(data_type = T, rank = 1)] total: &mut Array,
        ) {
            let row = values.load().reshape([256]);
            let positions = indices.tiles([1]).pad(0);
            let destination = total.tiles([256]);
            let mut i = 0u32;
            #[bound(3)]
            while i < 3u32 {
                let tile = positions.load([i]).reshape([]);
                destination.atomic_accumulate([tile], row);
                i += 1u32;
            }
        }

        let values = |data_type| ArrayType::new_static(data_type, [2, 256]);
        let indices = ArrayType::new_static(DataType::U32, [3]);
        let total = |data_type| ArrayType::new_static(data_type, [257]);
        let floating = scatter::definition::<f32>(&values(DataType::F32), &indices, &total(DataType::F32)).unwrap();
        let unsigned = scatter::definition::<u32>(&values(DataType::U32), &indices, &total(DataType::U32)).unwrap();

        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let older = target.clone().with_ptx_version(9, 3);
        let newer = target.with_ptx_version(9, 4);
        for (definition, target, operation) in
            [(&floating, &older, Some(11)), (&floating, &newer, None), (&unsigned, &newer, Some(1))]
        {
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let LoweredKernel { module, parameter_slots: slots, .. } =
                module(&mlir_context, &verified, target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(slots, vec![0, 1, 3]);

            // The first block distributes the tile across its threads. The per-element guard also clips the tail.
            let guard = assert_atomic_update(&module, operation, false, 4);
            let valid = assert_pair_leader(producer(guard.operand_value(0).unwrap()));
            assert_eq!(valid.name().as_str(), Ok("arith.andi"));
            let distributed = guard.parent_operation().unwrap().unwrap();
            assert_eq!(distributed.name().as_str(), Ok("scf.for"));
            let first = distributed.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap();
            let stride = distributed.operand_value(2).unwrap().cast::<BlockArgumentRef>().unwrap();
            assert_eq!(first.argument_index(), 3);
            assert_eq!(integer_constant(distributed.operand_value(1).unwrap()), 256);
            assert_eq!(stride.argument_index(), 9);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_read_scalar_before_carry_reuse() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let initial = references[0].read()?;
            let result = references[0].context().for_loop(0..4, None, vec![initial], |index, values| {
                let context = index.context();
                let one = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                let next = context.bind(
                    ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                    vec![],
                    &[values[0].clone(), one],
                )?;

                // The check must observe the old carry even though the dimension itself is unused.
                context.bind(
                    ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                        "extent",
                        DimensionBounds::new(0, Some(4)).unwrap(),
                    ))),
                    vec![],
                    &values,
                )?;
                Ok(next)
            })?;
            references[0].write(&result[0])
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![Array::scalar(0i32).unwrap()], 1), Ok(vec![Array::scalar(4i32).unwrap()]));

        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(1024).unwrap());
        let module = module(&mlir_context, &verified, &target, &options, &KernelSchedule::default())
            .unwrap()
            .into_module();

        // Every thread reads slot zero. If a faster warp stores 4 first, a slower warp can take the trap.
        let mut carry = None;
        let mut events = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "memref.load"
                    if is_shared(operation.operand_value(0).unwrap())
                        && operation.operand_value(1).unwrap().is::<OperationResultRef>() =>
                {
                    carry = Some(operation.operand_value(0).unwrap());
                    events.push("load");
                }
                "gpu.barrier" if carry.is_some() => events.push("barrier"),
                "llvm.intr.trap" => events.push("trap"),
                "memref.store" if carry == Some(operation.operand_value(1).unwrap()) => {
                    events.push("overwrite");
                    carry = None;
                }
                _ => {}
            }
        }
        assert_eq!(events, ["load", "barrier", "trap", "overwrite"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_read_scalar_condition() {
        // Only the first step zeroes the output before accumulation. The comparison with zero controls that branch.
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::Constant(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let branches = [true, false].map(|write| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(operation.parameters()[1].body_type());
            if write {
                let zeros = branch.add_constant(ArrayIrValue::Array(Array::vector(vec![0i32; 2]).unwrap()));
                branch
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zeros], None)
                    .unwrap();
            }
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        });
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let first = context.compare_dimension(&coordinates[0], ComparisonDirection::Equal, 0)?;
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                branches.to_vec(),
                &[first, references[1].clone()],
            )?;
            context.accumulate(&references[1], &references[0].read()?, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()], 2),
            Ok(vec![Array::vector(vec![4i32, 6]).unwrap()]),
        );
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // Every thread must load the predicate after publication and before entering the possibly empty branch.
        let sequence = operations(&module)
            .into_iter()
            .find(|operation| operation.name().as_str() == Ok("scf.for"))
            .unwrap();
        let body = sequence.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let instructions = body
            .operations()
            .unwrap()
            .map(Result::unwrap)
            .filter(|operation| matches!(operation.name().as_str(), Ok("memref.load" | "gpu.barrier" | "scf.if")))
            .collect::<Vec<_>>();
        let branch = instructions.iter().position(|operation| operation.name().as_str() == Ok("scf.if")).unwrap();
        assert_eq!(instructions[branch - 3].name().as_str(), Ok("gpu.barrier"));
        let load = instructions[branch - 2];
        assert_eq!(load.name().as_str(), Ok("memref.load"));
        assert_eq!(instructions[branch - 1].name().as_str(), Ok("gpu.barrier"));
        assert_eq!(instructions[branch].operand_value(0).unwrap(), load.result(0).unwrap().as_ref());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_condition() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let predicate = references[0].read()?;
            let value = references[1].read()?;
            let result = predicate.condition(
                |inputs| {
                    inputs[0].context().bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[inputs[0].clone(), inputs[0].clone()],
                    )
                },
                Ok,
                vec![value],
            )?;
            references[1].write(&result[0])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(true).unwrap(), Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(14i64).unwrap()]),
        );
        assert_eq!(
            definition.interpret(vec![Array::scalar(false).unwrap(), Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(7i64).unwrap()]),
        );
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // Only the true branch doubles the scalar. The other branch forwards the input unchanged.
        let additions = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.addi"))
            .collect::<Vec<_>>();
        let [sum] = additions[..] else { panic!("expected one addition in the selected branch") };
        let computation = sum.parent_operation().unwrap().unwrap();
        assert_eq!(computation.name().as_str(), Ok("scf.for"));
        let branch = computation.parent_operation().unwrap().unwrap();
        assert_eq!(branch.name().as_str(), Ok("scf.if"));
        assert_eq!(branch.region_count(), 2);
        assert_eq!(computation.parent_block().unwrap().unwrap().parent_region().unwrap(), branch.region(0).unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let outputs = references[0].context().while_loop(
                3,
                None,
                vec![references[0].read()?],
                |context, _| context.lift(ArrayIrValue::Array(Array::scalar(true)?)),
                |context, inputs| {
                    let one = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                    Ok(vec![inputs[0].clone() + one])
                },
            )?;
            references[0].write(&outputs[0])
        })
        .unwrap();

        // The condition is always true, so only the iteration bound terminates the loop.
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(10i64).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, shared_memory_bytes: bytes, .. } = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // The sum updates the initial load in place and the predicate stays in a register.
        assert_eq!(bytes, 8);

        // The source predicate must not run again after the third iteration.
        let [condition] = named_operations(&module, "scf.condition");
        let outer = condition.parent_operation().unwrap().unwrap();
        assert_eq!(outer.name().as_str(), Ok("scf.while"));
        assert_eq!(integer_constant(outer.operand_value(0).unwrap()), 0);
        let guard = producer(condition.operand_value(0).unwrap());
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let within_bound = producer(guard.operand_value(0).unwrap());
        assert_eq!(within_bound.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(
            within_bound.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(within_bound.operand_value(0).unwrap(), condition.operand_value(1).unwrap());
        assert_eq!(integer_constant(within_bound.operand_value(1).unwrap()), 3);
        let finished = guard.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let result = finished.terminator().unwrap().unwrap();
        assert_eq!(integer_constant(result.operand_value(0).unwrap()), 0);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop_final_index() {
        // The exit value is the start for empty ranges and the start plus the iteration bound for truncated ranges.
        for (start, end, expected) in [(4i64, 2i64, 4i64), (2, 12, 5)] {
            let output =
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let initial = context.lift(ArrayIrValue::Array(Array::scalar(start)?))?;
                let result = context.while_loop(
                    3,
                    None,
                    vec![initial],
                    |condition, inputs| {
                        let limit = condition.lift(ArrayIrValue::Array(Array::scalar(end)?))?;
                        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                        let predicate =
                            condition.bind(ArrayIrOperation::from(compare), vec![], &[inputs[0].clone(), limit])?;
                        Ok(predicate[0].clone())
                    },
                    |body, inputs| {
                        let one = body.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                        body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[inputs[0].clone(), one])
                    },
                )?;
                references[0].write(&result[0])
            })
            .unwrap();
            assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(expected).unwrap()]));

            let kernel = definition.verify().unwrap();
            let mlir_context = Context::new();
            let LoweredKernel { module, shared_memory_bytes: bytes, .. } = module(
                &mlir_context,
                &kernel,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            let operations = operations(&module);
            let counted = operations.iter().find(|operation| operation.name().as_str() == Ok("scf.for")).unwrap();
            let upper = counted.operand_value(1).unwrap();
            assert_eq!(integer_constant(counted.operand_value(0).unwrap()), start);
            assert_eq!(integer_constant(upper), expected);
            assert_eq!(integer_constant(counted.operand_value(2).unwrap()), 1);
            let stores = operations
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("memref.store"))
                .map(|operation| operation.operand_value(0).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(stores, [upper]);
            assert_eq!(bytes, 0);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_while_loop_runtime_limit() {
        /// Adds `count` tiles, where `count` and the scale of each tile are single elements of the same parameter.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[input(data_type = U32, rank = 1)] sizes: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0.0);
            let elements = sizes.tiles([1]).pad(0);
            let end = elements.load([0]).reshape([]);
            let scale = elements.load([1]).reshape([]) as f32;
            let mut total = zeros::<f32>([4]);
            let mut index = 0u32;
            #[bound(3)]
            while index < end {
                total += tiles.load([index]) * scale;
                index += 1u32;
            }
            output.store(total);
            count.store(index);
        }

        let definition =
            sum::definition(&ArrayType::new_static(DataType::F32, [12]), &ArrayType::new_static(DataType::U32, [2]))
                .unwrap();
        let source = Array::vector((0..12u8).map(f32::from).collect()).unwrap();
        for (limit, expected) in [(0u32, [0.0f32; 4]), (2, [8.0, 12.0, 16.0, 20.0]), (9, [24.0, 30.0, 36.0, 42.0])] {
            let inputs = vec![source.clone(), Array::vector(vec![limit, 2]).unwrap()];
            let outputs = vec![Array::vector(expected.to_vec()).unwrap(), Array::scalar(limit.min(3)).unwrap()];
            assert_eq!(definition.interpret(inputs, 1), Ok(outputs));
        }

        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);
        let operations = operations(&module);
        assert!(operations.iter().all(|operation| operation.name().as_str() != Ok("scf.while")));

        // The smaller of the runtime limit and the loop bound ends the loop.
        let [clip] = named_operations(&module, "arith.minsi");
        assert_eq!(integer_constant(clip.operand_value(1).unwrap()), 3);
        let counted = operations
            .iter()
            .position(|operation| {
                operation.name().as_str() == Ok("scf.for")
                    && operation.operand_value(1).unwrap() == clip.result(0).unwrap().as_ref()
            })
            .unwrap();

        // Every thread loads the limit and the scale itself. Only the initial sum needs a barrier before the loop.
        let barriers = operations[..counted]
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("gpu.barrier"))
            .count();
        assert_eq!(barriers, 1);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop_dimension_carries() {
        let definition = dimension_loop(false);
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);
        let operations = operations(&module);
        let coordinate = operations
            .iter()
            .find(|operation| operation.name().as_str() == Ok("arith.remui"))
            .unwrap()
            .result(0)
            .unwrap();
        let exit = operations.iter().position(|operation| operation.name().as_str() == Ok("scf.while")).unwrap();
        let comparison = operations[exit..]
            .iter()
            .find(|operation| {
                operation.name().as_str() == Ok("arith.cmpi")
                    && operation.operand_value(0).unwrap() == coordinate.as_ref()
            })
            .unwrap();
        assert_eq!(
            comparison.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64,
        );
        assert_eq!(integer_constant(comparison.operand_value(1).unwrap()), 0);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop_reference_carries() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context().clone();
            let types = vec![references[0].r#type().into_owned()];
            let (_, condition) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| {
                    let predicate = ArrayOperation::One(OneOperation::new(ArrayType::scalar(DataType::Boolean)));
                    inputs[0].context().bind(ArrayIrOperation::Array(predicate), vec![], &[])
                },
                types.clone(),
            )?;
            let (_, body) = NestedTracingContext::trace(context.clone(), |inputs: Vec<_>| Ok(inputs), types)?;
            let outputs = context.bind(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(3)?),
                vec![condition, body],
                &references,
            )?;

            // Reading through the returned reference keeps this otherwise pure loop live.
            references[0].write(&outputs[0].read()?)?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, shared_memory_bytes: bytes, .. } = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // Only the predicate and final read need storage. Both barriers must precede the decision to enter
        // the body or leave the loop, even when every carry passes through unchanged.
        assert_eq!(bytes, 16 + 4);
        let [condition] = named_operations(&module, "scf.condition");
        let predicate = producer(condition.operand_value(0).unwrap());
        let evaluate = predicate.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let operations = evaluate
            .operations()
            .unwrap()
            .map(|operation| operation.unwrap().name().to_string())
            .filter(|name| matches!(name.as_str(), "gpu.barrier" | "memref.load" | "scf.yield"))
            .collect::<Vec<_>>();
        assert_eq!(operations, ["gpu.barrier", "memref.load", "gpu.barrier", "scf.yield"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_loop_body_accumulator() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let initial = references[0].read()?;
            let output = references[0].context().for_loop(0..3, None, vec![initial], |index, inputs| {
                let body = index.context();
                let one = body.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[inputs[0].clone(), one])
            })?;
            references[0].write(&output[0])
        })
        .unwrap();
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // The sum's only consumer is the next iteration, so its store can overwrite the incoming carry.
        let mut updates = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("memref.store") {
                let source = producer(operation.operand_value(0).unwrap());
                if source.name().as_str() == Ok("arith.addi") {
                    let left = producer(source.operand_value(0).unwrap());
                    assert_eq!(left.name().as_str(), Ok("memref.load"));
                    updates.push((left.operand_value(0).unwrap(), operation.operand_value(1).unwrap()));
                }
            }
        }
        let [(source, destination)] = updates[..] else { panic!("expected one sum in the loop body") };
        assert_eq!(source, destination);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_loop_body_swapped_carries() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let first = references[0].read()?;
            let second = context.lift(ArrayIrValue::Array(Array::scalar(11i64)?))?;
            let enabled = context.lift(ArrayIrValue::Array(Array::scalar(true)?))?;
            let outputs = context.while_loop(
                3,
                None,
                vec![first, second, enabled],
                |_, inputs| Ok(inputs[2].clone()),
                |_, mut inputs| {
                    // Return the first carry through an inner loop to exercise both indirect and direct forwarding.
                    let inner =
                        inputs[0].context().for_loop(0..1, None, vec![inputs[0].clone()], |_, inputs| Ok(inputs))?;
                    inputs[0] = inner[0].clone();
                    inputs.swap(0, 1);
                    Ok(inputs)
                },
            )?;
            references[0].write(&outputs[0])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(11i64).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, shared_memory_bytes: bytes, .. } = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // Reuse the initial load and keep the predicate in a register. The second carry needs a writable slot for its
        // initial literal, and both swapped values still need snapshots.
        assert_eq!(bytes, 3 * 16 + 8);
        let mut copies = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("scf.while") {
                operation.walk(WalkOrder::PreOrder, |nested| {
                    if nested.name().as_str() == Ok("memref.store") {
                        let source = producer(nested.operand_value(0).unwrap());
                        assert_eq!(source.name().as_str(), Ok("memref.load"));
                        copies.push((source.operand_value(0).unwrap(), nested.operand_value(1).unwrap()));
                    }
                    WalkResult::Advance
                });
            }
            WalkResult::Advance
        });
        let [(first, left), (second, right), ..] = copies[..] else { panic!("missing swap snapshots") };
        assert_ne!(first, second);
        assert_ne!(left, right);
        assert!(![first, second].contains(&left) && ![first, second].contains(&right));
        assert_eq!(copies, [(first, left), (second, right), (right, first), (left, second)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_loop_body_repeated_results() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter; 5]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let inputs = references.iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let outputs = references[0].context().while_loop(
                1,
                None,
                inputs,
                |context, _| context.lift(ArrayIrValue::Array(Array::scalar(true)?)),
                |context, inputs| {
                    let old = inputs[0].clone();
                    let new = context.lift(ArrayIrValue::Array(Array::scalar(11i64)?))?;
                    Ok(vec![new.clone(), old.clone(), old, new.clone(), new])
                },
            )?;
            for (reference, output) in references.iter().zip(outputs) {
                reference.write(&output)?;
            }
            Ok(())
        })
        .unwrap();
        let inputs = [7i64, 8, 9, 10, 11].map(|value| Array::scalar(value).unwrap()).to_vec();
        let expected = [11i64, 7, 7, 11, 11].map(|value| Array::scalar(value).unwrap()).to_vec();
        assert_eq!(definition.interpret(inputs, 1), Ok(expected));
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let LoweredKernel { module, shared_memory_bytes: bytes, .. } = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // Each carry reuses its initial read. Two results share one snapshot of the overwritten input.
        assert_eq!(bytes, 5 * 16 + 8);

        let operations = operations(&module);
        let loop_operation = operations.iter().find(|operation| operation.name().as_str() == Ok("scf.while")).unwrap();
        let mut writes = Vec::new();
        let body = loop_operation.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
        for child in body.operations().unwrap() {
            child.unwrap().walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("memref.store") {
                    let value = operation.operand_value(0).unwrap();
                    let source = producer(value);
                    let from = if source.name().as_str() == Ok("memref.load") {
                        Some(source.operand_value(0).unwrap())
                    } else {
                        assert_eq!(integer_constant(value), 11);
                        None
                    };
                    writes.push((from, operation.operand_value(1).unwrap()));
                }
                WalkResult::Advance
            });
        }
        let [(Some(first), snapshot), (None, overwritten), (Some(left), _), (Some(right), _), (None, _), (None, _)] =
            writes[..]
        else {
            panic!("expected one snapshot followed by five carry updates")
        };
        assert_eq!(first, overwritten);
        assert_ne!(first, snapshot);
        assert_eq!([left, right], [snapshot, snapshot]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_apply_transform_dynamic_indices() {
        for (data_type, extension, signed) in [
            (DataType::I8, Some("arith.extsi"), true),
            (DataType::I32, Some("arith.extsi"), true),
            (DataType::I64, None, true),
            (DataType::U8, Some("arith.extui"), false),
            (DataType::U32, Some("arith.extui"), false),
            (DataType::U64, None, false),
        ] {
            let mlir_context = Context::new();
            let source_type = ArrayType::new_static(DataType::F32, [3]);
            let index_type = ArrayType::scalar(data_type);
            let module = build(
                &mlir_context,
                &Target::new(9, 0).unwrap(),
                Launch::new(32).unwrap(),
                "clamped_index",
                &[(0, source_type.clone()), (1, index_type.clone())],
                &SharedMemory::default(),
                &[],
                [1, 1, 1],
                |block, globals, _, _| {
                    let lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                    let source = lowering.reference(
                        block,
                        Buffer {
                            owner: ValueId::new(RegionId::new(0), AtomId::new(0)),
                            storage: Storage::Global(globals[0]),
                            r#type: source_type.clone(),
                        },
                    )?;
                    let index = Lowered::Array(Buffer {
                        owner: ValueId::new(RegionId::new(0), AtomId::new(1)),
                        storage: Storage::Global(globals[1]),
                        r#type: index_type.clone(),
                    });
                    let view = lowering.apply_transform(
                        block,
                        &source,
                        &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                        &[index],
                    )?;
                    assert_eq!(view.shape, Vec::<usize>::new());
                    assert_eq!(producer(view.predicate.unwrap()).name().as_str(), Ok("arith.cmpi"));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(module.verify(), Ok(true));
            if data_type == DataType::I32 {
                // A signed negative index counts from the end. Clamp before narrowing to the target index width.
                assert_eq!(
                    launch_body(&module),
                    indoc! {"
                        %c3 = arith.constant 3 : index
                        %c0 = arith.constant 0 : index
                        %c0_4 = arith.constant 0 : index
                        %26 = memref.load %24[%c0_4] : memref<1xi32>
                        %27 = arith.extsi %26 : i32 to i64
                        %c0_i64 = arith.constant 0 : i64
                        %c3_i64 = arith.constant 3 : i64
                        %28 = arith.cmpi slt, %27, %c0_i64 : i64
                        %29 = arith.select %28, %c3_i64, %c0_i64 : i64
                        %30 = arith.addi %27, %29 : i64
                        %31 = arith.maxsi %30, %c0_i64 : i64
                        %c2_i64 = arith.constant 2 : i64
                        %32 = arith.minui %31, %c2_i64 : i64
                        %33 = arith.index_castui %32 : i64 to index
                        %c0_5 = arith.constant 0 : index
                        %c1_6 = arith.constant 1 : index
                        %34 = arith.muli %33, %c1_6 : index
                        %35 = arith.addi %c0, %34 : index
                        %36 = arith.minui %33, %c3 : index
                        %37 = arith.subi %c3, %36 : index
                        %c1_7 = arith.constant 1 : index
                        %38 = arith.minui %37, %c1_7 : index
                        %c0_8 = arith.constant 0 : index
                        %39 = arith.cmpi ne, %38, %c0_8 : index
                        gpu.terminator
                    "},
                );
            }

            let mut widening = Vec::new();
            let mut comparisons = Vec::new();
            for operation in operations(&module) {
                let name = operation.name();
                match name.as_str().unwrap() {
                    "arith.extsi" | "arith.extui" => widening.push(name.as_str().unwrap().to_owned()),
                    "arith.cmpi" => {
                        comparisons.push(operation.integer_attribute("predicate").unwrap().signless_value())
                    }
                    "arith.minui"
                        if operation.result(0).unwrap().r#type().unwrap()
                            == mlir_context.signless_integer_type(64).as_ref() =>
                    {
                        assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 2);
                    }
                    _ => {}
                }
            }
            assert_eq!(widening, extension.into_iter().collect::<Vec<_>>());
            let valid = IntegerComparisonPredicate::NotEqual as i64;
            let negative = IntegerComparisonPredicate::SignedLessThan as i64;
            assert_eq!(comparisons, if signed { vec![negative, valid] } else { vec![valid] });
        }
    }

    #[test]
    fn test_is_whole_reference_transforms() {
        let whole = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] };
        let partial = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] };
        let index = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
        assert!(is_whole_reference_transforms(std::slice::from_ref(&whole), &[4]));
        assert!(is_whole_reference_transforms(&[index.clone(), whole], &[1, 4]));
        assert!(!is_whole_reference_transforms(&[partial], &[4]));
        assert!(!is_whole_reference_transforms(std::slice::from_ref(&index), &[2, 4]));
        assert!(!is_whole_reference_transforms(&[index], &[]));
        assert!(!is_whole_reference_transforms(
            &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }],
            &[2, 4],
        ));
        assert!(!is_whole_reference_transforms(
            &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }],
            &[1, 4],
        ));
    }

    #[test]
    fn test_module_attention() {
        let wgmma = |threads| format!("{threads} computation threads, copy warp at thread {threads}");
        let tcgen05 = |arrivals| {
            format!(
                "rows and accumulator readout by threads 0..128, products by thread 128, bulk tile copies by \
                 thread 160, arrivals for initial, inputs, projections, rows, releases and scales in slot order [[{arrivals}]]",
            )
        };
        let mma = |warps| {
            format!(
                "products, array operations and stores by warps 0..{warps}, tile copies by one thread of warp {warps}",
            )
        };

        // Each row has the pipeline stages of the five kernels and the peak shared memory and thread roles of each one.
        // Tiles of 128 queries do not fit on 9.0, and neither do three stages of the first two kernels. Tiles with 32
        // keys only leave room for two stages of these kernels on 12.0 and 12.1. With 32 queries, the values of
        // `score_cotangents` arrive in halves, because two whole stages would need 102,760 bytes.
        let stages = [3, 3, 2, 4, 2];
        let fragments = [
            (
                attention_definitions::<32, 32, 2, 4>(),
                [2, 2, 2, 4, 2],
                [(84_176, 4), (98_920, 2), (86_512, 4), (74_408, 4), (41_576, 4)].map(|(bytes, n)| (bytes, mma(n))),
            ),
            (
                attention_definitions::<32, 16, 3, 4>(),
                stages,
                [(68_832, 4), (82_632, 2), (67_944, 4), (37_544, 4), (37_480, 4)].map(|(bytes, n)| (bytes, mma(n))),
            ),
            (
                attention_definitions::<16, 32, 2, 4>(),
                [2, 2, 2, 4, 2],
                [(75_920, 4), (82_408, 1), (84_200, 4), (70_056, 4), (20_840, 4)].map(|(bytes, n)| (bytes, mma(n))),
            ),
            (
                attention_definitions::<16, 16, 3, 4>(),
                stages,
                [(60_576, 4), (66_056, 1), (50_408, 2), (35_240, 4), (18_792, 4)].map(|(bytes, n)| (bytes, mma(n))),
            ),
        ];
        let warpgroups = [(
            attention_definitions::<64, 64, 2, 4>(),
            [2, 2, 2, 4, 2],
            [(174_336, 128), (197_696, 128), (213_568, 128), (173_184, 128), (115_776, 256)]
                .map(|(bytes, threads)| (bytes, wgmma(threads))),
        )];
        let tensor_memory = [(
            attention_definitions::<128, 64, 3, 4>(),
            stages,
            [
                (199_012, "4, 1, 1, 1, 1, 1, 4, 4, 1, 1, 1"),
                (199_056, "4, 1, 1, 1, 1, 1, 4, 4, 1, 1, 1"),
                (164_976, "4, 1, 1, 1, 1, 4, 4, 1, 1"),
                (198_832, "4, 1, 1, 1, 1, 1, 1, 4, 4, 1, 1, 1, 1"),
                (198_768, "4, 1, 1, 1, 1, 4, 4, 1, 1"),
            ]
            .map(|(bytes, arrivals)| (bytes, tcgen05(arrivals))),
        )];

        for (capability, limit, instruction, accumulator, cases) in [
            ((9, 0), 232_448, "wgmma", "WGMMA in registers", &warpgroups[..]),
            ((10, 0), 232_448, "tcgen05", "tcgen05 in tensor memory", &tensor_memory),
            ((12, 0), 101_376, "mma.sync", "mma.sync in registers", &fragments),
            ((12, 1), 101_376, "mma.sync", "mma.sync in registers", &fragments),
        ] {
            // Declare more shared memory than any device has, so that only the limit of the hardware applies.
            let target = Target::new(capability.0, capability.1).unwrap();
            let target = target.with_maximum_shared_memory_bytes(1024 * 1024).unwrap();
            assert_eq!(target.shared_memory_capacity(), limit);

            let options = attention_options(&target);
            let schedule = KernelSchedule::new();
            for (definitions, stages, expected) in cases {
                for (((name, definition), stages), (bytes, roles)) in definitions.iter().zip(stages).zip(expected) {
                    let kernel = definition.verify().unwrap();
                    let report = Compiler.report(&kernel, &target, &options, &schedule);
                    let settings = report.settings();
                    let mlir_context = Context::new();
                    let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule);
                    assert!(*bytes <= limit);
                    assert_serializes(&module.unwrap());

                    let applied = |name: &str| match settings.get(name) {
                        Some(KernelSetting::Applied(value)) => Some(value.clone()),
                        _ => None,
                    };
                    assert_eq!(applied("product_pipeline").as_deref(), Some(instruction), "{name}");
                    assert_eq!(applied("shared_bytes"), Some(bytes.to_string()), "{name}");
                    assert_eq!(applied("thread_roles").as_ref(), Some(roles), "{name}");
                    let halves = applied("product_order").is_some_and(|order| order.contains("halves"));
                    assert_eq!(settings.contains_key("schedule_fallback"), halves, "{name}");

                    // `tree_attention` has a projection and an update. The others have one product each.
                    let values = |prefix: &str| {
                        let settings = settings.keys().filter(|name| name.starts_with(prefix));
                        settings.map(|name| applied(name).unwrap()).collect::<Vec<_>>()
                    };
                    let products = if *name == "tree_attention" { 2 } else { 1 };
                    assert_eq!(values("accumulator["), vec![accumulator; products], "{name}");
                    assert_eq!(values("pipeline_stages["), [stages.to_string()], "{name}");
                }
            }
        }
    }

    // TODO(eaplatanios): Run this test on devices with compute capabilities 9.0 and 12.0. It has only passed on 10.0
    //  and 12.1 so far. On 10.0 the host interpreter needs an optimized test profile to finish within minutes.
    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 9.0, 10.0, 12.0 or 12.1 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_module_attention_gpu() {
        let session = gpu_session();
        let target = gpu_target(&session).with_maximum_shared_memory_bytes(1024 * 1024).unwrap();

        // The device only accepts kernels whose limit it has, so declare exactly that one.
        let capacity = target.shared_memory_capacity();
        let target = target.with_maximum_shared_memory_bytes(capacity).unwrap();
        let options = attention_options(&target);

        // Most keys belong to branches of 48 tokens after a common prefix. Queries only attend to the last 100 keys.
        let end = |key: usize, tokens: usize| if key < 48 { tokens } else { (key / 48 + 1) * 48 }.min(tokens) as u32;
        let first = |query: usize| query.saturating_sub(100) as u32;

        let cases = match target.compute_capability() {
            (9, _) => vec![(64, 64, attention_definitions::<64, 64, 2, 4>())],
            (10, _) => vec![(128, 64, attention_definitions::<128, 64, 3, 4>())],
            _ => vec![
                (32, 32, attention_definitions::<32, 32, 2, 4>()),
                (32, 16, attention_definitions::<32, 16, 3, 4>()),
                (16, 32, attention_definitions::<16, 32, 2, 4>()),
                (16, 16, attention_definitions::<16, 16, 3, 4>()),
            ],
        };
        for (queries, keys, definitions) in cases {
            // These are the integer inputs of each kernel. The segments and the sums have different numbers of visits,
            // including none.
            let visible = |tile: usize| ((tile + 1) * queries).div_ceil(keys);
            let table = |rows: usize, columns: usize, element: &dyn Fn(usize, usize) -> usize| {
                let elements = (0..rows * columns).map(|index| element(index / columns, index % columns) as u32);
                elements.collect::<Vec<_>>()
            };
            let segment_tables = [
                table(10, 1, &|segment, _| segment % 8),
                table(10, 32, &|segment, visit| visit % visible(segment % 8)),
                vec![0, 1, 2, 3, 5, 1, 4, 2, 6, 3],
            ];
            let counts = vec![0, 1, 2, 3, 5, 1, 9, 4];
            let tables = [
                vec![
                    (0..256).map(|key| end(key, 256)).collect(),
                    (0..256).map(first).collect(),
                    table(256 / queries, 128, &|tile, visit| visit % visible(tile)),
                    table(256 / queries, 1, &|tile, _| visible(tile)),
                ],
                [
                    (0..16 * keys).map(|key| end(key, 16 * keys)).collect(),
                    (0..10 * queries).map(|index| first(index % (8 * queries))).collect(),
                ]
                .into_iter()
                .chain(segment_tables.clone())
                .collect(),
                segment_tables.to_vec(),
                vec![
                    table(8, 512, &|tile, visit| (tile * 37 + visit * 7) % 320),
                    table(8, 512, &|tile, visit| (tile + visit * 3) % 16),
                    counts.clone(),
                ],
                vec![
                    table(8, 4096, &|tile, visit| (tile * 37 + visit * 7) % 1280),
                    table(8, 4096, &|tile, visit| (tile + visit * 3) % 64),
                    counts,
                ],
            ];

            for ((name, definition), tables) in definitions.iter().zip(tables) {
                // The other inputs are pseudorandom numbers between -1 and 1, so most queries have a few large weights.
                let mut state = 1u32;
                let mut tables = tables.into_iter();
                let inputs = definition.operation().input_types().into_iter().map(|r#type| {
                    let ArrayIrType::Array(r#type) = r#type else { panic!("expected an array") };
                    if r#type.data_type() == DataType::U32 {
                        return Array::from_elements(r#type, &tables.next().unwrap()).unwrap();
                    }

                    let shape = r#type.static_dimensions().unwrap();
                    let elements = (0..shape.iter().product()).map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state >> 16) as f32 / 32768.0 - 1.0
                    });
                    let array = Array::vector(elements.collect::<Vec<_>>()).unwrap();
                    array.reshape(shape).unwrap().convert_element_type(r#type.data_type()).unwrap()
                });
                let inputs = inputs.collect::<Vec<_>>();
                assert!(tables.next().is_none());

                let kernel = definition.verify().unwrap();
                let report = Compiler.report(&kernel, &target, &options, &KernelSchedule::new());
                report.require_applied("product_pipeline").unwrap();

                let expected = definition.interpret(inputs.clone(), 1024).unwrap();
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target.clone(),
                    options.clone(),
                    KernelSchedule::new(),
                    MosaicGpuCustomCallAdapter,
                    1024,
                );
                let outputs = run_gpu_kernel_outputs(&session, definition, binding.unwrap(), &inputs);
                assert_eq!(outputs.len(), expected.len());
                for (output, expected) in outputs.iter().zip(expected) {
                    let r#type = expected.r#type().into_owned();
                    let data_type = r#type.data_type();
                    let output = Array::from_logical_bytes(r#type, output).unwrap();
                    let [output, expected] = [output, expected]
                        .map(|array| array.convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap());

                    // A rounded `BF16` weight can move to its neighbor, and so can the results that depend on it.
                    let (relative, absolute) = match data_type {
                        DataType::BF16 => (1.0 / 128.0, 1e-3),
                        _ => (1e-4, 0.0),
                    };
                    let largest = expected.iter().fold(0.0f32, |largest, element| largest.max(element.abs()));
                    for (index, (output, expected)) in output.iter().zip(&expected).enumerate() {
                        assert!(
                            (output - expected).abs() <= relative * expected.abs() + absolute * largest,
                            "element {index} of `{name}` for {queries} by {keys}: {output} differs from {expected}",
                        );
                    }
                }
            }
        }
    }
}
