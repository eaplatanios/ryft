//! Separate programs for the copies, the products and the stores of a block or of a cluster of two blocks.
//!
//! With 192 threads per block, the compiler can emit the program three
//! times, once for each role in the following table. Each role runs through all grid indices of the block on its own
//! and executes only its part of every instruction.
//!
//!   | Role         | Threads                       | Work                                                        |
//!   | ------------ | ----------------------------- | ----------------------------------------------------------- |
//!   | Copy Warp    | 160 to 191 of each block      | Issues the copies of every product                          |
//!   | Product Warp | 128 to 159 of the first block | Issues and commits every product                            |
//!   | Store Warps  | 0 to 127 of each block        | Store finished products, run array work and request indices |
//!
//! The result is a _product stream_. The products alternate between two accumulators, which the compiler places next to
//! each other in tensor memory, so the store warps can load one of them while the tensor cores fill the other one.
//!
//! ```text
//! Copy Warp       copy n+1        copy n+2        copy n+3
//! Product Warp    product n       product n+1     product n+2
//! Store Warps     store n-1       store n         store n+1
//!                 ─────────────   ─────────────   ─────────────
//! Accumulators    n: 0, n-1: 1    n+1: 1, n: 0    n+2: 0, n+1: 1
//! ```
//!
//! With a pair of 128-thread blocks, a single fixed product can instead share the issuing warps with the store. Warp
//! three of each block copies the inputs and warp zero of the first issues the products. Both join the store of each
//! program. Before joining, each copy warp fills one ring for the next visit. It waits only on the products of this
//! visit. Store reads finish before the next product starts.
//!
//! The copy warp and the product warp have the same work as in a [product ring](ProductRing). All their threads run
//! the loops and the waits, and an [election](Lowering::elected) picks the same thread for every copy, product and
//! signal.
//!
//! Both warps evaluate the grid mapping, the scalar arithmetic and the loops of the program themselves. Every thread
//! can do this without help from another one, because planning only admits programs that keep all these values
//! in registers. [`ProductStream`] lists the requirements. With a dynamic grid, each role computes the values that do
//! not depend on the grid index only once, before its first program.
//!
//! The copies [interleave](MatrixCopy::interleave) the column groups of a tile after every eight rows, so they read the
//! row-major parameters in longer runs. The strides in the matrix descriptors name the same layout. The rings of other
//! launches copy all rows of one group before the next group.
//!
//! # Signals
//!
//! No block or cluster barrier runs between the first and the last program. The roles meet at the completion barriers
//! of [`Signal`] instead. Each signal has a few slots that successive uses take in turn. A role counts its own
//! iterations, products and visits, where a _visit_ is one execution of the program for one grid index. These counters
//! select the slot and the phase of every signal, so all roles agree on them without any communication.
//!
//!   | Signal     | Slots  | Counter   | Arrivals in Each Phase                    | Waiting Role                  |
//!   | ---------- | ------ | --------- | ----------------------------------------- | ----------------------------- |
//!   | `Input`    | Stages | Iteration | Copy warp and the bytes of all blocks     | Product warp                  |
//!   | `Released` | Stages | Iteration | Product of the iteration                  | Copy warp, one rotation later |
//!   | `Finished` | Two    | Product   | Last iteration of the product             | Store warps                   |
//!   | `Stored`   | Two    | Product   | Store warps of each block                 | Product warp, two products on |
//!   | `Claimed`  | Two    | Visit     | Store warps and the bytes of the response | All roles                     |
//!   | `Consumed` | Two    | Visit     | Every role of each block                  | Store warps, two visits later |
//!
//! One thread arrives for all threads that have a role in a block. In a cluster, `Input`, `Stored` and `Consumed` join
//! both blocks and only use the barrier of the first one. Both blocks have their own barriers for the other signals.
//! `Claimed` and `Consumed` exist only for a dynamic grid.
//!
//! The store warps request the next grid index at the start of a visit. The response arrives while they wait for the
//! first product, and each role reads it when it gets there. The copy warp would seem to be the natural choice, since
//! it needs the index first. But a request follows the acquiring half of a fence (see below), and the cost of that half
//! in a thread with copies in flight has not been measured.
//!
//! # Memory Ordering
//!
//! `Input`, `Released`, `Finished` and `Claimed` complete together with the copies, products and requests whose
//! accesses they announce. `Stored` and `Consumed` instead follow accesses of threads, which need a fence.
//!
//!   - Before `Stored`, each thread of the store warps emits a tensor memory fence after its loads.
//!   - Before `Consumed`, each thread that has read a response releases its read. The thread that requests the next
//!     response acquires all these reads after its wait. The [example of `try_cancel`][try-cancel] shows both halves.
//!     Every role releases its reads before a barrier of its threads, i.e., a block barrier of the store warps or
//!     `bar.warp.sync` of an issuing warp. That barrier orders the reads before the arrival of the one thread that
//!     signals. An election alone would not, since it orders no accesses to memory. The arrival also has to order
//!     the reads of the threads that do not arrive themselves, so it needs release order.
//!
//! No signal has to order accesses to global memory, because [`ProductStream`] only admits kernels whose programs
//! exchange no data through it. Within a program, each block stores its own rows. Arrivals that join two blocks
//! therefore have the order [`ClusterOrder::Shared`]. In a single block, `mbarrier.arrive` has release order itself.
//! The barriers before the first and after the last program have the [order of the launch](Lowering::cluster_order),
//! which can also cover global memory.
//!
//! # Checks
//!
//! The functions that emit the waits, arrivals and accesses record each of them in [`StreamSynchronization`]. It then
//! expands the records into the programs of all blocks for several sequences of visits and checks that every pair
//! of conflicting accesses is ordered, that no signal arrives in the wrong phase, that the copies transfer the expected
//! number of bytes and that every role finishes. The emitted code and the replay use the same functions for the slots
//! and the arrivals.
//!
//! The checks also require an election before each effect of an issuing warp, a barrier between the reads of a response
//! and their announcement, and the fence between these reads and the request that replaces the response. They cover no
//! other fence, no scope of a wait, not the shared memory in which a store stages its array and not the columns of an
//! accumulator in tensor memory. A correct result on a device does not show that a fence or a scope is right, because
//! runs on a B200 also succeeded with weaker ones. Both follow from the memory model in the PTX ISA.
//!
//! [try-cancel]: https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, Atom, AtomId, DataType,
    InstructionId, Operation as CoreOperation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{
    GridExecution, KernelCompilerReport, KernelExtension, KernelOperation, KernelSetting, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, gpu, llvm, nvvm, scf};
use ryft_mlir::{Block, DetachedBlock, Operation, Type, Value};

use crate::kernels::gpu::lowering::allocations::{tmem_instruction, tmem_operation};
use crate::kernels::gpu::lowering::arrays::is_pointwise;
use crate::kernels::gpu::lowering::products::{ProductRing, is_dimension_arithmetic, ring_bytes, ring_destination};
use crate::kernels::gpu::lowering::tmem::Tmem;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Participants, Plan, StoreWindow, append};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::scheduling::roles::ProductRoles;
use crate::kernels::gpu::synchronization::{
    ClusterOrder, SynchronizationError, SynchronizationEvent, check_transaction,
};
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, Launch, SPECIALIZED_THREADS};

#[cfg(doc)]
use crate::kernels::gpu::lowering::pipeline::MatrixCopy;

/// Number of accumulators that the products of a stream use in turn.
pub(super) const ACCUMULATORS: usize = 2;

/// Number of responses to requests for a grid index that can be in use at the same time.
const RESPONSES: usize = 2;

/// Size in bytes of one response to a request for a grid index.
const RESPONSE_BYTES: usize = 16;

/// Threads of a block that execute the same part of every program. Refer to the [module documentation](self).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum StreamRole {
    /// Warp that issues the copies of its own block.
    CopyWarp,

    /// Warp that issues the products of all blocks. Only the first block has this role.
    ProductWarp,

    /// Four warps that request grid indices, load the products and execute all array operations and stores.
    StoreWarps,
}

impl StreamRole {
    /// All roles in emission order.
    const ALL: [Self; 3] = [Self::CopyWarp, Self::ProductWarp, Self::StoreWarps];

    /// Returns the threads that have this role.
    fn participants(self) -> Participants {
        match self {
            Self::CopyWarp => Participants::CopyWarp,
            Self::ProductWarp => Participants::ProductWarp,
            Self::StoreWarps => Participants::Compute,
        }
    }
}

/// Quantity that each role counts to find the slot and the phase of a signal.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Counter {
    /// Iterations of all product loops.
    Iteration,

    /// Products, i.e., executions of a product loop.
    Product,

    /// Grid indices that the cluster has run.
    Visit,
}

/// Completion barriers that connect the roles of a stream. Refer to the [module documentation](self#signals).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Signal {
    /// Both inputs of an iteration are in shared memory.
    Input,

    /// The product of an iteration has read its inputs.
    Released,

    /// An accumulator holds a complete product.
    Finished,

    /// All blocks have loaded a product, so its accumulator is free again.
    Stored,

    /// The response to a request for a grid index has arrived.
    Claimed,

    /// All roles have read a response, so its storage is free again.
    Consumed,
}

impl Signal {
    /// All signals in the order of their barriers in shared memory.
    const ALL: [Self; 6] = [Self::Input, Self::Released, Self::Finished, Self::Stored, Self::Claimed, Self::Consumed];

    /// Returns the quantity that selects the slot and the phase.
    fn counter(self) -> Counter {
        match self {
            Self::Input | Self::Released => Counter::Iteration,
            Self::Finished | Self::Stored => Counter::Product,
            Self::Claimed | Self::Consumed => Counter::Visit,
        }
    }

    /// Returns the number of barriers that successive uses take in turn if the input ring has `stages` slots.
    fn slots(self, stages: usize) -> usize {
        match self.counter() {
            Counter::Iteration => stages,
            Counter::Product => ACCUMULATORS,
            Counter::Visit => RESPONSES,
        }
    }

    /// Returns the position of the first barrier of this signal among all barriers of the stream.
    fn offset(self, stages: usize) -> usize {
        Self::ALL.into_iter().take_while(|&signal| signal != self).map(|signal| signal.slots(stages)).sum()
    }

    /// Returns the number of threads or committed products that arrive in each phase if the cluster has the given
    /// number of `blocks`. Asynchronous transfers complete a phase with their bytes instead and do not count.
    fn arrivals(self, blocks: usize) -> usize {
        match self {
            Self::Input | Self::Released | Self::Finished | Self::Claimed => 1,
            Self::Stored => blocks,

            // Only the first block has a product warp.
            Self::Consumed => 2 * blocks + 1,
        }
    }

    /// Returns whether all blocks arrive at the barrier of the first block, which is then also the only one to wait.
    fn joins_blocks(self) -> bool {
        matches!(self, Self::Input | Self::Stored | Self::Consumed)
    }
}

/// Half of the fence between the ordinary reads of a response and the asynchronous write of a later one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ResponseFence {
    /// Runs in every thread that has read a response, before the thread joins others or arrives.
    Release,

    /// Runs in the thread that requests the next response, after its wait for all reads.
    Acquire,
}

/// One step of a role that communicates with another one. A step refers to the slot and the phase that the current
/// value of its counter selects.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum StreamAction {
    /// Wait for the signal.
    Await(Signal),

    /// Wait for the preceding use of the same slot of the signal. The first use of each slot does nothing.
    Reclaim(Signal),

    /// Arrive at the signal, either with the calling thread or with the completion of all products issued so far.
    Arrive(Signal),

    /// Expect a response and, in the first block, request the next grid index for all blocks.
    Claim,

    /// Read a response.
    Read,

    /// Run one half of the fence between the reads of a response and the request that replaces it.
    Fence(ResponseFence),

    /// Expect the inputs of an iteration and copy the part of the calling block.
    Copy {
        /// Number of bytes that the barrier of the first block expects.
        expected: usize,

        /// Number of bytes that the copies of all blocks transfer.
        transferred: usize,
    },

    /// Issue the product of an iteration.
    Multiply,

    /// Load rows of a product.
    Load,

    /// Join all threads that have the role in the calling block, which also orders their accesses to memory.
    Join,

    /// Elect the thread of an issuing warp that runs the steps up to the next one of the whole warp. All threads
    /// of the warp must reach the election, but it does not order their accesses to memory.
    Elect,
}

/// Part of a role's program that a step belongs to.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum StreamSection {
    /// Start of a visit.
    VisitBegin,

    /// Before the iterations of a product.
    ProductBegin,

    /// Each iteration of a product.
    Iteration,

    /// After the iterations of a product.
    ProductEnd,

    /// End of a visit.
    VisitEnd,

    /// After the last visit, as if the program went on for the given number of further uses of a signal.
    Drain(usize),
}

/// Decision to run a kernel as a product stream.
///
/// A program qualifies if it meets the following requirements.
///
///   - One explicit `F32` accumulator with up to 256 columns holds all products. The entry region allocates it. All
///     products and loads access all of its columns.
///   - Each product runs in a [`ProductRing`] that also covers its first iteration. All rings have the same stages and
///     copy tiles of the same shapes from the same parameters. The first iteration always replaces the contents of the
///     accumulator, which still holds the product before the preceding one, and the others always add to them. A
///     product before the loop or a comparison of the loop counter with zero can start the sum.
///   - Programs exchange no data through global memory, because the [signals](self#memory-ordering) do not protect it.
///     All reads of global memory use read-only parameters, the kernel has no atomic updates, and no sequential axis of
///     the grid has more than one step. Kernel verification then rejects programs that write the same element.
///   - Exactly one load to global memory follows each ring in the same region.
///   - Each other loop has a proven counter range, forwards everything except its counter and copies no tiles ahead.
///   - The grid indices, the starts of the tiles and the limits of the loops depend only on scalars in registers.
///   - The remaining instructions compute arrays element by element.
pub(super) struct ProductStream {
    /// Static worker stride when both issuers also participate in the store.
    shared_workers: Option<usize>,

    /// Dedicated issuers traverse a bounded worker stride without requesting grid indices.
    fixed_workers: bool,

    /// Number of slots in the input ring.
    stages: usize,

    /// Instructions that every role executes. The store warps execute all others alone.
    shared: HashSet<InstructionId>,

    /// Shared instructions of the entry region whose results are the same for all grid indices, such as reads of a
    /// small table. With a dynamic grid, each role executes them once before its first visit.
    invariants: HashSet<InstructionId>,

    /// Whether the cluster requests its grid indices while it runs.
    dynamic: bool,

    /// Number of columns in each accumulator that the products write.
    columns: usize,
}

impl ProductStream {
    /// Returns whether `launch` runs explicit tensor memory products as a stream.
    pub(super) fn applies(launch: Launch) -> bool {
        launch.threads_per_block() == SPECIALIZED_THREADS
            && launch.blocks_per_cluster() <= 2
            && launch.blocks_per_program() == launch.blocks_per_cluster()
    }

    /// Sharing the issuing warps needs a fixed prefix, enough iterations for at least one reuse per slot,
    /// and space in the 32-bit iteration counter for all visits of one worker and its last drain.
    pub(super) fn can_share_ring(count: usize, stages: usize, visits: usize) -> bool {
        count >= 2 * stages && count <= (u32::MAX as usize - stages) / visits
    }

    /// Checks the requirements of a stream.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel to analyze.
    ///   - `plan`: Plan with the storage of all values, the rings and the shared transports of their inputs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] with the first instruction that does not meet the requirements.
    pub(super) fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &Plan,
    ) -> Result<Self, Error> {
        let arena = kernel.definition().body();
        let entry = arena.entry_region_ref();
        let error = |id: InstructionId, reason: &str| {
            let instruction = arena.instruction(id).unwrap();
            let threads = plan.launch.threads_per_block();
            let reason = format!("blocks with {threads} threads cannot separate their products and stores ({reason})");
            Error::Unsupported { operation: instruction.operation().name(), reason }
                .at_instruction(id, instruction.provenance())
        };

        let choices = &plan.choices;
        let axes = kernel.definition().operation().grid().axes();
        let sequential = axes
            .iter()
            .zip(&plan.grid_extents)
            .any(|(axis, &extent)| axis.execution() == GridExecution::Sequential && extent > 1);
        let first = InstructionId::new(entry.id(), 0);
        if sequential {
            return Err(error(first, "the grid has a sequential axis"));
        }

        if !choices.rows().is_empty()
            || !choices.prefetches().is_empty()
            || choices.launch_store().is_some()
            || choices.copy_warp()
            || choices.barrier_tests()
            || choices.register_limits().is_some()
        {
            return Err(error(first, "the schedule assigns warps, prefetches, launches or registers"));
        }

        // A range or an accumulator of another type also keeps its loop from becoming a ring. Name the actual cause.
        for (id, instruction) in entry.instructions_in_closure() {
            let Some(access) = tmem_instruction(instruction) else { continue };
            if access.is_sliced() {
                return Err(error(id, "the operation accesses a range of tensor memory columns"));
            }

            if let TmemOperation::Allocate { data_type, .. } = access.operation()
                && data_type != DataType::F32
            {
                return Err(error(id, "the accumulator does not hold `F32` elements"));
            }
        }

        // The reason against a ring says more than the first tile that the ring would have copied.
        if plan.product_rings.is_empty() {
            return Err(error(first, "no loop copies the inputs of its products ahead"));
        }

        for (&id, ring) in &plan.product_rings {
            match ring {
                Err(reason) => return Err(error(id, reason)),
                Ok(ring) if !ring.initializes() => {
                    return Err(error(
                        id,
                        "the loop must start its sum, either with a product before it that uses \
                         `Accumulation::Constant(false)` and the tiles of the preceding iteration or by comparing its \
                         counter with zero",
                    ));
                }
                Ok(_) => {}
            }
        }

        // Block barriers publish the tiles that an ordinary loop copies ahead, and the issuing warps cannot join them.
        if let Some(id) = plan.pipelines.values().map(|pipeline| pipeline.loads()[0].instruction()).min() {
            return Err(error(
                id,
                "a loop around the products also copies tiles ahead, so request stages only on the product loops",
            ));
        }

        let mut stream = Self {
            stages: 0,
            shared_workers: None,
            fixed_workers: false,
            shared: HashSet::new(),
            invariants: HashSet::new(),
            dynamic: choices.dynamic_grid(),
            columns: 0,
        };
        let mut transport = None;
        stream
            .visit(entry, plan, &mut transport)
            .map_err(|(region, index, reason)| error(InstructionId::new(region, index), reason))?;
        if stream.dynamic {
            stream.plan_invariants(kernel, plan);
        }

        Ok(stream)
    }

    /// Makes both issuing warps participate in each store, with `workers` as the stride between grid visits.
    pub(super) fn with_shared_workers(mut self, workers: usize) -> Self {
        self.shared_workers = Some(workers);
        self
    }

    /// Returns the static worker stride when both issuing warps participate in each store.
    pub(super) fn shared_workers(&self) -> Option<usize> {
        self.shared_workers
    }

    /// Omits the claim protocol for dedicated issuing warps with a fixed worker stride.
    pub(super) fn use_fixed_workers(&mut self) {
        debug_assert!(!self.dynamic && self.shared_workers.is_none());
        self.fixed_workers = true;
    }

    /// Finds the loads and the arithmetic in the entry region that do not depend on the grid index.
    ///
    /// Loads of single elements read parameters that nothing writes, so their time does not matter. Each of them would
    /// otherwise delay the copies of every visit by a round trip to global memory.
    fn plan_invariants<Extension: GpuExtension>(&mut self, kernel: &VerifiedKernel<'_, Extension>, plan: &Plan) {
        let entry = kernel.definition().body().entry_region_ref();
        let mut invariant = entry.atoms().iter().map(|atom| matches!(atom, Atom::Constant(_))).collect::<Vec<_>>();
        for (input, parameter) in entry.input_ids().iter().zip(kernel.definition().operation().parameters()) {
            invariant[input.index()] = parameter.mapping().tiling_axes().is_some_and(|axes| {
                axes.iter().all(|axis| axis.is_none_or(|grid_axis| plan.grid_extents[grid_axis] == 1))
            });
        }

        for (index, instruction) in entry.instructions().iter().enumerate() {
            let id = InstructionId::new(entry.id(), index);
            let moves = match instruction.operation() {
                KernelOperation::TileLoad(_) | KernelOperation::Portable(ArrayIrOperation::Array(_)) => true,
                operation => is_dimension_arithmetic(operation),
            };
            if moves && self.shared.contains(&id) && instruction.inputs().iter().all(|input| invariant[input.index()]) {
                for output in instruction.outputs() {
                    invariant[output.index()] = true;
                }
                self.invariants.insert(id);
            }
        }
    }

    /// Checks one region and the bodies of its loops, except for those of product rings.
    ///
    /// On failure, returns the position of the instruction with the reason.
    ///
    /// # Parameters
    ///
    ///   - `region`: Entry region or body of a loop.
    ///   - `plan`: Plan described in [`Self::new`].
    ///   - `transport`: Owner of the copies that all rings share. The first ring sets it.
    fn visit<Extension: GpuExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        plan: &Plan,
        transport: &mut Option<InstructionId>,
    ) -> Result<(), (RegionId, usize, &'static str)> {
        // Every role has the inputs of the region, because the caller checks them, and the constants in registers.
        let mut known = region
            .atoms()
            .iter()
            .map(|atom| match atom {
                Atom::Constant(ArrayIrValue::Array(array)) => array.r#type().rank() == 0,
                Atom::Constant(_) => true,
                Atom::Variable(_) => false,
            })
            .collect::<Vec<_>>();
        for input in region.input_ids() {
            known[input.index()] = true;
        }

        // Position of the last ring whose product has not been loaded yet.
        let mut finished = None;
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            if plan.leads_product_ring(id) {
                continue;
            }

            let fail = |reason| Err((region.id(), index, reason));
            let direct = |atom| plan.matrix.direct.contains_key(&ValueId::new(region.id(), atom));
            let shared = match instruction.operation() {
                operation if is_dimension_arithmetic(operation) => true,
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    let scalar = matches!(
                        region.atoms()[instruction.outputs()[0].index()].r#type().as_ref(),
                        ArrayIrType::Array(array) if array.rank() == 0,
                    );
                    if !is_pointwise(operation)
                        && !matches!(
                            operation,
                            ArrayOperation::Constant(_)
                                | ArrayOperation::ConvertElementType(_)
                                | ArrayOperation::Reshape(_)
                                | ArrayOperation::Broadcast(_)
                                | ArrayOperation::Iota(_)
                        )
                    {
                        return fail("an array operation combines several elements");
                    }

                    let value = ValueId::new(region.id(), instruction.outputs()[0]);
                    scalar && plan.storage.binary_search_by_key(&value, |(id, _)| *id).is_err()
                }
                KernelOperation::TileLoad(_) => {
                    if !plan.scalar_loads.contains(&ValueId::new(region.id(), instruction.outputs()[0])) {
                        return fail("a tile load does not select a single element of a read-only parameter");
                    }
                    true
                }
                KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                    if finished.is_some() {
                        return fail("another loop runs before the preceding product is loaded");
                    }

                    let body = region.with_id(instruction.regions()[1]).unwrap();
                    match plan.product_rings.get(&id) {
                        Some(Ok(ring)) => {
                            self.admit_ring(plan, *ring, transport).or_else(fail)?;
                            finished = Some(index);
                        }
                        Some(Err(_)) => unreachable!("`Self::new` rejects the kernel if any of its rings fails"),
                        None => {
                            let Some((counter, _)) = plan.counted_loop(id) else {
                                return fail("the range of the loop is not proven");
                            };
                            let mut carries = body.input_ids().iter().zip(body.output_ids()).enumerate();
                            if carries.any(|(position, (input, output))| position != counter && input != output) {
                                return fail("the loop updates a value besides its counter");
                            }
                            self.visit(body, plan, transport)?;
                        }
                    }
                    true
                }
                KernelOperation::Extension(_) => match tmem_operation(instruction) {
                    Some(TmemOperation::Allocate { columns, .. }) => {
                        if plan.matrix.launch_allocations.len() != 1 {
                            return fail("the kernel must make a single tensor memory allocation outside of its loops");
                        }

                        // A single block admits products with up to 512 columns, which fill its whole tensor memory.
                        if columns > 256 {
                            return fail("two accumulators of this width do not fit in tensor memory");
                        }

                        self.columns = usize::from(columns);
                        true
                    }
                    Some(TmemOperation::Release) => {
                        if finished.is_some() {
                            return fail("the product is released before it is loaded");
                        }
                        true
                    }
                    Some(TmemOperation::Load) => {
                        if finished.take().is_none() {
                            return fail("the load does not follow a product loop");
                        }
                        let output = instruction.outputs()[0];
                        if !direct(output) {
                            return fail("the product is not written directly to global memory");
                        }
                        match plan.matrix.store_windows.get(&ValueId::new(region.id(), output)) {
                            Some(StoreWindow::Slice(_)) => {
                                return fail("the store covers only a part of its window");
                            }
                            Some(StoreWindow::Widened(_)) => {
                                return fail("the product is stored in two windows");
                            }
                            Some(StoreWindow::Masked(_)) | None => {}
                        }
                        false
                    }
                    Some(TmemOperation::LoadReduce { .. }) => {
                        return fail("only `TmemOperation::Load` can read the product");
                    }
                    _ => return fail("the operation runs outside of a product loop"),
                },
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) | KernelOperation::MaskedStore(_) => {
                    if !direct(instruction.inputs()[1]) {
                        return fail("the stored value is not a product");
                    }
                    false
                }
                _ => return fail("only the store warps could run the operation"),
            };

            if shared {
                if !instruction.inputs().iter().all(|input| known[input.index()]) {
                    return fail("the issuing threads cannot compute an input");
                }
                for output in instruction.outputs() {
                    known[output.index()] = true;
                }
                self.shared.insert(id);
            }
        }

        match finished {
            Some(index) => Err((region.id(), index, "the product is not loaded in the same region")),
            None => Ok(()),
        }
    }

    /// Checks that `ring` can share its input slots and barriers with the other rings.
    fn admit_ring(
        &mut self,
        plan: &Plan,
        ring: ProductRing,
        transport: &mut Option<InstructionId>,
    ) -> Result<(), &'static str> {
        let owner = plan.matrix.transports.get(&ring.product()).copied().unwrap_or(ring.product());
        if *transport.get_or_insert(owner) != owner {
            return Err("the loops copy different tiles");
        }

        if self.stages != 0 && self.stages != ring.stages() {
            return Err("the loops have different numbers of stages");
        }

        self.stages = ring.stages();

        Ok(())
    }

    /// Describes the threads that have each role in a block with the given `roles`. The issuing warps of a stream with
    /// shared workers also store the results.
    pub(super) fn participants(&self, roles: &ProductRoles) -> String {
        let copy = roles.copies().start / 32;
        let matrix = roles.issuers().start / 32;
        let computation = roles.computation();
        let joined = if self.shared_workers.is_some() { ", including both issuing warps" } else { "" };
        format!(
            "copies by one thread of warp {copy}, products by one thread of warp {matrix} in the first block, loads, \
             array operations and stores by threads {computation:?}{joined}"
        )
    }

    /// Returns the number of bytes before the barriers in the shared buffer of the stream, which hold the responses.
    fn response_bytes(&self) -> usize {
        if self.dynamic { RESPONSES * RESPONSE_BYTES } else { 0 }
    }

    /// Returns the shared buffer that holds the responses and the barriers. It must start at a multiple of 16 bytes.
    pub(super) fn storage(&self) -> ArrayType {
        let signals = Signal::ALL.map(|signal| signal.slots(self.stages)).iter().sum::<usize>();
        ArrayType::new_static(DataType::U64, [self.response_bytes() / 8 + signals])
    }

    /// Adds the stream to the compiler report. `offset` is the byte offset of [`Self::storage`].
    pub(super) fn report(&self, offset: usize, mut report: KernelCompilerReport) -> KernelCompilerReport {
        if self.dynamic {
            let responses = format!("{RESPONSES} responses at byte {offset}");
            report = report.with_setting("dynamic_grid", KernelSetting::Applied(responses));
        }

        let mut stream = format!(
            "{} accumulators, {} stages, completion barriers at byte {}",
            ACCUMULATORS,
            self.stages,
            offset + self.response_bytes(),
        );

        if self.shared_workers.is_some() {
            stream.push_str(", issuing warps join each store");
        } else if self.fixed_workers {
            stream.push_str(", fixed workers without claim signals");
        }

        report.with_setting("product_stream", KernelSetting::Applied(stream))
    }
}

/// Emission state of the role whose program is being emitted.
pub(super) struct Stream<'c, 't> {
    /// Role that runs the emitted code.
    role: StreamRole,

    /// 32-bit shared address of the responses.
    responses: KernelValue<'c, 't>,

    /// 32-bit shared address of the barriers.
    signals: KernelValue<'c, 't>,

    /// Pointer to the number of iterations that the calling thread has started. LLVM turns this variable and the next
    /// one into registers.
    iterations: KernelValue<'c, 't>,

    /// Pointer to the number of products that the calling thread has passed.
    products: KernelValue<'c, 't>,

    /// Values in the entry region that the role has computed before its first visit.
    invariants: HashMap<AtomId, Lowered<'c, 't>>,

    /// Whether the code before the first visit is being emitted, which only computes [`Self::invariants`].
    prepares: bool,

    /// For a shared copy warp, whether this is the first visit and whether it is issuing the next prefix.
    slice: Option<(KernelValue<'c, 't>, KernelValue<'c, 't>)>,

    /// Steps of all roles emitted so far.
    synchronization: StreamSynchronization,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Runs all programs of the block as a [product stream](self).
    ///
    /// The emitted code first initializes and publishes the barriers of the signals and then allocates both
    /// accumulators. Each role runs its own copy of all programs and waits for every signal that is still on its way
    /// to it. All roles of the launch join before the accumulators are released.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block at the start of the launch, before any branch.
    ///   - `plan`: Plan with a stream.
    ///   - `entry`: Entry region of the kernel.
    ///   - `storage`: Shared buffer with the type of [`ProductStream::storage`].
    ///   - `initial`: Launch index of the cluster.
    ///   - `run`: Emits the programs of one launch index.
    ///
    /// # Errors
    ///
    /// Returns an error if the simulated protocol of the stream is invalid.
    pub(super) fn product_stream<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        storage: KernelValue<'c, 't>,
        initial: KernelValue<'c, 't>,
        run: impl Fn(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let location = self.location;
        let stream = plan.stream.as_ref().unwrap();
        let blocks = plan.launch.blocks_per_cluster() as usize;

        // The loops of a program carry no values between roles, so the counters are variables of each thread. LLVM only
        // promotes variables that the first block of the kernel declares.
        let word = self.mlir_context.signless_integer_type(32);
        let zero = self.integer(block, 32, 0)?;
        let one = self.integer(block, 32, 1)?;
        let mut counters = Vec::with_capacity(2);

        // A warp executing two roles must keep separate iteration and product counters for each.
        let pairs = if stream.shared_workers.is_some() { 2 } else { 1 };
        for _ in 0..2 * pairs {
            let pointer = self.mlir_context.llvm_pointer_type(0)?;
            let counter = append(block, llvm::alloca(one, word, pointer, Some(4), false, location)?)?;
            block.append_operation(llvm::store(zero, counter, None, false, location)?)?;
            counters.push(counter);
        }

        let address = self.shared_address(block, storage)?;
        let responses = append(block, arith::trunci(address, word, location)?)?;
        let signals = self.add_offset(block, responses, stream.response_bytes())?;

        // Claimed and Consumed are the final signals. A fixed worker never reads either, even in the drain.
        // Keep every active barrier at the same offset and retain the original storage reservation.
        let barriers = Signal::ALL
            .into_iter()
            .filter(|signal| !stream.fixed_workers || signal.counter() != Counter::Visit)
            .flat_map(|signal| vec![signal.arrivals(blocks); signal.slots(stream.stages)])
            .enumerate();
        self.with_participants(block, Participants::FirstThread, |this, block| {
            this.set_product_barriers(block, signals, barriers, true)
        })?;

        self.record_pair_event(SynchronizationEvent::InitializeSignals)?;
        self.fence_async_shared(block)?;

        // Two blocks have to run before they allocate together, so this barrier serves the signals and the allocation.
        self.barrier(block)?;
        self.record_pair_event(SynchronizationEvent::SignalPeer)?;
        self.allocate_launch_tmem(block, plan, entry)?;

        let mut state = Some(Stream {
            role: StreamRole::CopyWarp,
            responses,
            signals,
            iterations: counters[0],
            products: counters[1],
            invariants: HashMap::new(),
            prepares: false,
            slice: None,
            synchronization: StreamSynchronization::new(blocks, stream.stages),
        });

        if let Some(workers) = stream.shared_workers {
            let mut stream = state.take().unwrap();
            let stride = self.index(block, workers)?;
            let end = self.index(block, plan.parallel_count)?;
            let visit = |this: &mut Self, block: &mut DetachedBlock<'c, 't>, current| {
                for role in StreamRole::ALL {
                    this.stream = Some(stream);
                    this.with_participants(block, role.participants(), |this, block| {
                        let state = this.stream.as_mut().unwrap();

                        state.role = role;
                        state.synchronization.begin_role(role);

                        let base = if role == StreamRole::StoreWarps { 2 } else { 0 };

                        state.iterations = counters[base];
                        state.products = counters[base + 1];

                        if role != StreamRole::CopyWarp || workers == plan.parallel_count {
                            return run(this, block, current);
                        }

                        // Issue the current suffix, then at most one rotation of the next tile. The final visit never
                        // evaluates an out-of-grid window.
                        let next = append(block, arith::addi(current, stride, location)?)?;
                        let more = IntegerComparisonPredicate::UnsignedLessThan;
                        let has_next = append(block, arith::cmpi(next, end, more, location)?)?;
                        let equal = IntegerComparisonPredicate::Equal;
                        let first = append(block, arith::cmpi(current, initial, equal, location)?)?;
                        let two = this.integer(block, 32, 2)?;
                        let count = append(block, arith::select(has_next, two, one, location)?)?;
                        this.product_iterations(block, count, &[], |this, block, part, _| {
                            let prefix = append(block, arith::cmpi(part, one, equal, location)?)?;
                            let index = append(block, arith::select(prefix, next, current, location)?)?;
                            this.stream.as_mut().unwrap().slice = Some((first, prefix));
                            run(this, block, index)?;
                            this.stream.as_mut().unwrap().slice = None;
                            Ok(Vec::new())
                        })?;

                        Ok(())
                    })?;

                    stream = this.stream.take().unwrap();
                }

                this.stream = Some(stream);
                Ok(())
            };

            if workers == plan.parallel_count {
                visit(self, block, initial)?;
            } else {
                self.strided(block, initial, plan.parallel_count, stride, visit)?;
            }

            for role in [StreamRole::CopyWarp, StreamRole::ProductWarp] {
                self.with_participants(block, role.participants(), |this, block| {
                    let state = this.stream.as_mut().unwrap();
                    state.role = role;
                    state.synchronization.begin_role(role);
                    state.iterations = counters[0];
                    state.products = counters[1];
                    this.drain_stream(block, None)
                })?;
            }

            let sync = self.stream.take().unwrap().synchronization;
            sync.simulate()?;
            sync.check_crossing(InstructionId::new(entry.id(), 0), sync.stages)?;
            return self.release_launch_tmem(block, plan);
        }

        for role in StreamRole::ALL {
            self.with_participants(block, role.participants(), |this, block| {
                let mut stream = state.take().unwrap();
                stream.role = role;
                stream.synchronization.begin_role(role);
                stream.invariants.clear();
                stream.prepares = plan.stream.as_ref().is_some_and(|stream| !stream.invariants.is_empty());
                this.stream = Some(stream);

                // The windows of invariant loads are the same for all grid indices, including the first one.
                if this.stream().prepares {
                    run(this, block, initial)?;
                    this.stream.as_mut().unwrap().prepares = false;
                }

                let visits = if plan.stream.as_ref().unwrap().dynamic {
                    Some(this.stream_visits(block, plan.launch, initial, &run)?)
                } else {
                    run(this, block, initial)?;
                    None
                };

                this.drain_stream(block, visits)?;
                state = this.stream.take();

                Ok(())
            })?;
        }

        state.unwrap().synchronization.simulate()?;

        // The release joins all roles first. Each role has waited for all of its signals. Nothing reuses
        // the storage of the barriers before the launch ends, so they stay valid.
        self.release_launch_tmem(block, plan)
    }

    /// Emits the loop of the current role over the grid indices of its block and returns the number of visits.
    ///
    /// The store warps request the next index at the start of a visit. At its end, each thread of the role waits for
    /// the response, reads it and signals that the response can be overwritten.
    fn stream_visits(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        launch: Launch,
        initial: KernelValue<'c, 't>,
        run: impl Fn(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let role = self.stream().role;
        let index = self.mlir_context.index_type().as_ref();
        let word = self.mlir_context.signless_integer_type(32).as_ref();
        let arguments = [(index, location), (word, location)];
        let mut program = self.mlir_context.block(&arguments);
        let current = program.argument(0)?.as_ref();
        let visit = program.argument(1)?.as_ref();
        let responses = self.stream().responses;
        let response = self.product_slot(&mut program, responses, visit, RESPONSES, RESPONSE_BYTES)?;

        if role == StreamRole::StoreWarps {
            // Both responses must be unused in all blocks before the first block requests new ones.
            self.reclaim_signal(&mut program, StreamSection::VisitBegin, Signal::Consumed, visit)?;
            self.with_participants(&mut program, Participants::FirstThread, |this, block| {
                this.fence_responses(block, StreamSection::VisitBegin, ResponseFence::Acquire)?;
                let (claimed, _) = this.stream_signal(block, Signal::Claimed, visit)?;
                let response = this.shared_pointer_at(block, response)?;
                this.record_stream(StreamSection::VisitBegin, StreamAction::Claim);
                this.claim_grid(block, response, claimed)
            })?;
        }

        run(self, &mut program, current)?;

        self.await_signal(&mut program, StreamSection::VisitEnd, Signal::Claimed, visit)?;
        self.record_stream(StreamSection::VisitEnd, StreamAction::Read);
        let (success, next) = self.query_grid(&mut program, launch, response)?;
        self.fence_responses(&mut program, StreamSection::VisitEnd, ResponseFence::Release)?;
        if role == StreamRole::StoreWarps {
            self.join_threads(&mut program)?;
            self.with_participants(&mut program, Participants::FirstThread, |this, block| {
                this.arrive_signal(block, StreamSection::VisitEnd, Signal::Consumed, visit)
            })?;
        } else {
            // The elected thread also announces the reads of the other threads, and an election would not order them.
            let threads = self.integer(&mut program, 32, u32::MAX.into())?;
            program.append_operation(nvvm::bar_warp_sync(&[threads], &[], &[], false, location)?)?;
            self.stream.as_mut().unwrap().synchronization.record_join();
            self.elected_issuer(&mut program, StreamSection::VisitEnd, |this, block| {
                this.arrive_signal(block, StreamSection::VisitEnd, Signal::Consumed, visit)
            })?;
        }

        let visits = self.add_offset(&mut program, visit, 1)?;
        program.append_operation(scf::condition(success, &[next, visits], location)?)?;
        let mut body = self.mlir_context.block(&arguments);
        let values = [body.argument(0)?.as_ref(), body.argument(1)?.as_ref()];
        body.append_operation(scf::r#yield(&values, location)?)?;
        let zero = self.integer(block, 32, 0)?;
        let result = block.append_operation(scf::r#while(
            &[initial, zero],
            &[index, word],
            program.try_into()?,
            body.try_into()?,
            location,
        )?)?;

        Ok(result.result(1)?.as_ref())
    }

    /// Waits for every signal that the current role would still wait for if more programs followed. After that, no
    /// arrival and no asynchronous access can reach the shared storage of the role. `visits` is the number of visits
    /// with a dynamic grid.
    fn drain_stream(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        visits: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        let stream = self.stream();
        let (stages, iterations, products) = (stream.synchronization.stages, stream.iterations, stream.products);
        let signals = match (stream.role, visits) {
            (StreamRole::CopyWarp, _) => &[Signal::Released][..],
            (StreamRole::ProductWarp, _) => &[Signal::Stored][..],
            (StreamRole::StoreWarps, Some(_)) => &[Signal::Consumed][..],
            (StreamRole::StoreWarps, None) => &[][..],
        };

        for &signal in signals {
            let count = match signal.counter() {
                Counter::Iteration => self.load_counter(block, iterations)?,
                Counter::Product => self.load_counter(block, products)?,
                Counter::Visit => visits.unwrap(),
            };
            for slot in 0..signal.slots(stages) {
                let step = self.add_offset(block, count, slot)?;
                self.reclaim_signal(block, StreamSection::Drain(slot), signal, step)?;
            }
        }

        Ok(())
    }

    /// Emits the part of the current role in a loop of products. The parameters are those of [`Self::product_ring`].
    ///
    /// The product starts in the accumulator that its number selects. Afterwards, the store warps have waited for it
    /// and can load it with [`Self::stream_accumulator`]. The issuing threads go on without waiting for its result.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stream_ring<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        ring: ProductRing,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
        counter: usize,
        range: Range<usize>,
    ) -> Result<(), Error> {
        let location = self.location;
        let range = ring.iterations(range);
        let product = ring.product();
        let parent = self.current_instruction.replace(product);
        let transport = plan.matrix.transports.get(&product).copied().unwrap_or(product);
        let transfers = plan.matrix.transfers[&transport];

        let stream = self.stream.as_mut().unwrap();
        stream.synchronization.begin_product(product, range.len());
        let (role, iterations, products) = (stream.role, stream.iterations, stream.products);
        let stages = stream.synchronization.stages;
        let first = self.load_counter(block, iterations)?;
        let index = self.load_counter(block, products)?;
        let mut count = self.integer(block, 32, range.len() as u64)?;
        let mut offset = None;
        if let Some((first_visit, prefix)) = self.stream().slice {
            let zero = self.integer(block, 32, 0)?;
            let slots = self.integer(block, 32, stages as u64)?;
            let at_start = append(block, arith::ori(first_visit, prefix, location)?)?;
            let skipped = append(block, arith::select(at_start, zero, slots, location)?)?;
            let remaining = append(block, arith::subi(count, skipped, location)?)?;
            count = append(block, arith::select(prefix, slots, remaining, location)?)?;
            offset = Some(skipped);
        }

        match role {
            StreamRole::CopyWarp => {
                let [left, right] = self.ring_addresses(block, transport)?[..] else { unreachable!() };
                let slots = [left, right];
                let [expected, transferred] = ring_bytes(ring, body, transfers, self.synchronization.len());
                let mut values = self.region_values(block, plan, body, carries)?;
                let start = self.literal(block, DataType::I64, range.start as u64)?;
                self.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let step = append(block, arith::addi(first, iteration, location)?)?;
                    this.reclaim_signal(block, StreamSection::Iteration, Signal::Released, step)?;

                    let local = match offset {
                        Some(start) => append(block, arith::addi(iteration, start, location)?)?,
                        None => iteration,
                    };

                    let sources = this.ring_windows(block, plan, ring, body, &mut values, (counter, start), local)?;
                    this.elected_issuer(block, StreamSection::Iteration, |this, block| {
                        this.record_stream(StreamSection::Iteration, StreamAction::Copy { expected, transferred });
                        let (barrier, _) = this.stream_signal(block, Signal::Input, step)?;
                        this.expect_ring_inputs(block, barrier, expected)?;
                        for axis in 0..2 {
                            this.copy_ring_input(block, &sources, transfers, axis, slots, stages, step, barrier)?;
                        }

                        Ok(())
                    })?;

                    Ok(Vec::new())
                })?;
            }
            StreamRole::ProductWarp => {
                let [left, right] = self.ring_addresses(block, transport)?[..] else { unreachable!() };
                let slots = [left, right];
                let destination = self.stream_half(block, plan, ring_destination(ring, body, carries), index)?;
                self.reclaim_signal(block, StreamSection::ProductBegin, Signal::Stored, index)?;
                self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;

                self.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let step = append(block, arith::addi(first, iteration, location)?)?;
                    this.await_signal(block, StreamSection::Iteration, Signal::Input, step)?;
                    this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;

                    this.elected_issuer(block, StreamSection::Iteration, |this, block| {
                        this.record_stream(StreamSection::Iteration, StreamAction::Multiply);
                        let first = Some(iteration);
                        this.accumulate_ring_product(block, transfers, slots, stages, step, &destination, first)
                    })?;

                    // As in a product ring, the commits have their own election, which picks the same thread.
                    this.elected_issuer(block, StreamSection::Iteration, |this, block| {
                        this.arrive_signal(block, StreamSection::Iteration, Signal::Released, step)
                    })?;

                    Ok(Vec::new())
                })?;

                self.elected_issuer(block, StreamSection::ProductEnd, |this, block| {
                    this.arrive_signal(block, StreamSection::ProductEnd, Signal::Finished, index)
                })?;
            }
            StreamRole::StoreWarps => {
                self.await_signal(block, StreamSection::ProductBegin, Signal::Finished, index)?;
                self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
            }
        }

        let next = append(block, arith::addi(first, count, location)?)?;
        block.append_operation(llvm::store(next, iterations, None, false, location)?)?;
        if offset.is_none() {
            let next = self.add_offset(block, index, 1)?;
            block.append_operation(llvm::store(next, products, None, false, location)?)?;
        }

        self.current_instruction = parent;
        Ok(())
    }

    /// Returns the view of `allocation` that holds the product of the last loop, or a copy of `allocation` without a
    /// stream.
    pub(super) fn stream_accumulator(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        allocation: &Tmem<'c, 't>,
    ) -> Result<Tmem<'c, 't>, Error> {
        if self.stream.is_none() {
            return Ok(allocation.clone());
        }

        let index = self.last_product(block)?;
        self.stream_half(block, plan, allocation, index)
    }

    /// Returns the view of `allocation` that holds the product with the number `index`.
    fn stream_half(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        allocation: &Tmem<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<Tmem<'c, 't>, Error> {
        let zero = self.integer(block, 32, 0)?;
        let phase = self.product_slot(block, zero, index, ACCUMULATORS, 1)?;
        self.tmem_half(block, allocation, phase, plan.stream.as_ref().unwrap().columns)
    }

    /// Records that the store warps load rows of the last product. Does nothing without a stream.
    pub(super) fn record_stream_load(&mut self) {
        if self.stream.is_some() {
            self.record_stream(StreamSection::ProductEnd, StreamAction::Load);
        }
    }

    /// Lets a later product overwrite the accumulator of the last one. Does nothing without a stream.
    ///
    /// The caller must have completed all loads of the accumulator, emitted a tensor memory fence after them and joined
    /// the store warps.
    pub(super) fn release_stream_accumulator(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if self.stream.is_none() {
            return Ok(());
        }

        let index = self.last_product(block)?;
        self.with_participants(block, Participants::FirstThread, |this, block| {
            this.arrive_signal(block, StreamSection::ProductEnd, Signal::Stored, index)
        })
    }

    /// Emits a barrier for all threads that execute the current code, which are the store warps in a stream and the
    /// whole block otherwise. The barrier has no effect on the recorded events of the block.
    ///
    /// # Errors
    ///
    /// Returns an error in the program of an issuing thread, which would wait forever. [`ProductStream`] admits only
    /// kernels whose issuing threads need no barrier. Without a stream, returns an error if only some threads of the
    /// block run the current code.
    pub(super) fn join_threads(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let Some(stream) = &mut self.stream else {
            if let Some(threads) = self.drain_threads {
                return self.warp_barrier(block, 0, threads);
            }

            let instruction = self.event_instruction();
            self.synchronization[0].validate_block_barrier(instruction, &self.active_threads)?;
            if self.register_path.is_some() {
                // All paths join at distinct instructions. An aligned barrier requires one shared site.
                return self.warp_barrier(block, 0, self.synchronization[0].participants().get() as usize);
            }

            block.append_operation(gpu::barrier(None, self.location)?)?;
            return Ok(());
        };

        if stream.role != StreamRole::StoreWarps {
            return Err(Error::Unsupported {
                operation: "mosaic_gpu.tmem",
                reason: "a thread that issues copies or products cannot join its block".to_owned(),
            });
        }

        stream.synchronization.record_join();
        self.warp_barrier(block, 1, 128)
    }

    /// Binds the outputs of an instruction that a stream has executed before its first visit. Returns whether the
    /// current code must not contain the instruction at `id`, for that reason or because other threads execute it.
    ///
    /// # Parameters
    ///
    ///   - `plan`: Plan of the kernel.
    ///   - `region`: Region that contains the instruction.
    ///   - `id`: Position of the instruction.
    ///   - `values`: Values of the region, indexed by atom.
    pub(super) fn skips_instruction<Extension: KernelExtension>(
        &self,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        id: InstructionId,
        values: &mut [Option<Lowered<'c, 't>>],
    ) -> bool {
        let (Some(stream), Some(state)) = (&plan.stream, &self.stream) else { return false };
        if state.prepares {
            return !stream.invariants.contains(&id);
        }

        let mut computed = false;
        for &output in region.instructions()[id.index()].outputs() {
            if stream.invariants.contains(&id)
                && let Some(value) = state.invariants.get(&output)
            {
                values[output.index()] = Some(value.clone());
                computed = true;
            }
        }

        computed || state.role != StreamRole::StoreWarps && !stream.shared.contains(&id)
    }

    /// Keeps the values that the code before the first visit has computed for the entry region. Returns false in all
    /// other code.
    pub(super) fn keeps_invariants<Extension: KernelExtension>(
        &mut self,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> bool {
        let (Some(stream), Some(state)) = (&plan.stream, &mut self.stream) else { return false };
        if !state.prepares {
            return false;
        }

        for id in &stream.invariants {
            for &output in region.instructions()[id.index()].outputs() {
                state.invariants.insert(output, values[output.index()].clone().unwrap());
            }
        }
        true
    }

    /// Returns whether the current code of a stream computes only scalars, as the issuing threads always do.
    pub(super) fn omits_arrays(&self) -> bool {
        self.stream.as_ref().is_some_and(|stream| stream.role != StreamRole::StoreWarps || stream.prepares)
    }

    /// Returns whether the current code runs in the program of an issuing thread of a stream.
    pub(super) fn issues_stream(&self) -> bool {
        self.stream.as_ref().is_some_and(|stream| stream.role != StreamRole::StoreWarps)
    }

    /// Returns the state of the current role.
    fn stream(&self) -> &Stream<'c, 't> {
        self.stream.as_ref().unwrap()
    }

    /// Records a step that the caller emits for the current role. The functions that emit waits and arrivals record
    /// these steps themselves.
    fn record_stream(&mut self, section: StreamSection, action: StreamAction) {
        self.stream.as_mut().unwrap().synchronization.record(section, action);
    }

    /// Emits the code of `function` for one [elected](Self::elected) thread of the current issuing warp and records
    /// the election in `section`.
    fn elected_issuer(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        section: StreamSection,
        function: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.record_stream(section, StreamAction::Elect);
        self.elected(block, function)
    }

    /// Returns the value of one of the counters in [`Stream`].
    fn load_counter(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        counter: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(block, llvm::load(counter, self.mlir_context.signless_integer_type(32), None, false, self.location)?)
    }

    /// Returns the number of the product that the calling thread passed last, counted from zero.
    fn last_product(&self, block: &mut DetachedBlock<'c, 't>) -> Result<KernelValue<'c, 't>, Error> {
        let products = self.load_counter(block, self.stream().products)?;
        let one = self.integer(block, 32, 1)?;
        append(block, arith::subi(products, one, self.location)?)
    }

    /// Returns a pointer to the barrier of `signal` for the use `index` in the calling block and the parity of its
    /// phase.
    fn stream_signal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        signal: Signal,
        index: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let stream = self.stream();
        let stages = stream.synchronization.stages;
        let base = self.add_offset(block, stream.signals, 8 * signal.offset(stages))?;
        let address = self.product_slot(block, base, index, signal.slots(stages), 8)?;
        let barrier = self.shared_pointer_at(block, address)?;
        let phase = self.product_phase(block, index, signal.slots(stages))?;
        Ok((barrier, phase))
    }

    /// Waits for the use `index` of `signal`.
    fn await_signal(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        section: StreamSection,
        signal: Signal,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_stream(section, StreamAction::Await(signal));
        self.wait_signal(block, signal, index)
    }

    /// Waits for the preceding use of the slot that the use `index` of `signal` takes over, if there is one. Only the
    /// first block waits for a signal that joins the blocks.
    fn reclaim_signal(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        section: StreamSection,
        signal: Signal,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_stream(section, StreamAction::Reclaim(signal));
        let slots = signal.slots(self.stream().synchronization.stages);
        let slots = self.integer(block, 32, slots as u64)?;
        let predicate = IntegerComparisonPredicate::UnsignedGreaterThanOrEqual;
        let mut reused = append(block, arith::cmpi(index, slots, predicate, self.location)?)?;
        if signal.joins_blocks()
            && let Some(rank) = self.pair_rank
        {
            let zero = self.index(block, 0)?;
            let leader = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
            reused = append(block, arith::andi(reused, leader, self.location)?)?;
        }

        self.when(block, reused, |block| {
            let previous = append(block, arith::subi(index, slots, self.location)?)?;
            self.wait_signal(block, signal, previous)
        })
    }

    /// Emits the wait of [`Self::await_signal`] and [`Self::reclaim_signal`], which record it. In a cluster, the other
    /// block or an asynchronous operation that it issued can complete each signal, so the wait has cluster scope. With
    /// block scope, the caller could pass the wait before it sees what the other block wrote. The replay and runs
    /// on a device do not show this error. A single block does not need the wider scope, but it was not slower there.
    fn wait_signal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        signal: Signal,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let (barrier, phase) = self.stream_signal(block, signal, index)?;
        self.wait_cluster_barrier(block, barrier, phase)
    }

    /// Arrives once at the use `index` of `signal`. The product warp commits its products to the barriers of all
    /// blocks, and any other signal joins the blocks at the barrier of the first one. A single thread must run the
    /// emitted code. For the commits, it must be the thread that has issued the products.
    ///
    /// No arrival has to order accesses to global memory. The caller must have emitted the fences for tensor memory and
    /// responses that the [module documentation](self#memory-ordering) describes.
    fn arrive_signal(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        section: StreamSection,
        signal: Signal,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_stream(section, StreamAction::Arrive(signal));
        let (barrier, _) = self.stream_signal(block, signal, index)?;
        if !signal.joins_blocks() {
            return self.commit_products(block, barrier);
        }

        if self.pair_rank.is_some() {
            let barrier = self.leader_barrier(block, barrier)?;
            self.arrive_cluster_barrier(block, barrier, ClusterOrder::Shared)
        } else {
            self.integer_intrinsic(block, "llvm.nvvm.mbarrier.arrive.shared", &[barrier], 64)?;
            Ok(())
        }
    }

    /// Emits one half of the fence between the reads of a response and the asynchronous write of the next one to the
    /// same storage. Without it, a role could read the next response in place of its own and then skip or repeat a
    /// program without an error.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operation.
    ///   - `section`: Part of the program that contains the fence.
    ///   - `half`: Half to emit.
    fn fence_responses(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        section: StreamSection,
        half: ResponseFence,
    ) -> Result<(), Error> {
        self.record_stream(section, StreamAction::Fence(half));

        // The pinned runtime cannot restore the `order` of `nvvm.fence.proxy.sync_restrict` from bytecode.
        let intrinsic = match half {
            ResponseFence::Release => {
                "llvm.nvvm.fence.proxy.async_generic.release.sync_restrict.space.cta.scope.cluster"
            }
            ResponseFence::Acquire => {
                "llvm.nvvm.fence.proxy.async_generic.acquire.sync_restrict.space.cluster.scope.cluster"
            }
        };
        self.void_intrinsic(block, intrinsic, &[])
    }
}

/// One recorded step of a role.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct StreamSite {
    /// Role that runs the step.
    role: StreamRole,

    /// Part of the program that contains the step.
    section: StreamSection,

    /// Number of product loops that the role had started before the step. It is zero outside of a product.
    ring: usize,

    /// Emitted step.
    action: StreamAction,
}

/// Records the steps of all roles of a stream and checks the protocol between them.
///
/// Emission visits every loop once, so the record holds each step once per place in the code.
/// [`StreamSynchronization::simulate`] repeats the steps as the loops would.
struct StreamSynchronization {
    /// Number of blocks in the cluster.
    blocks: usize,

    /// Number of slots in the input ring.
    stages: usize,

    /// Product and number of iterations of each product loop, in emission order.
    rings: Vec<(InstructionId, usize)>,

    /// Role that is being recorded.
    role: StreamRole,

    /// Number of product loops recorded for the current role.
    ring: usize,

    /// Section of an access by the store warps that no signal has announced yet. Only the joins in between matter.
    unannounced: Option<StreamSection>,

    /// Steps of all roles in program order.
    sites: Vec<StreamSite>,
}

impl StreamSynchronization {
    /// Starts an empty record for a cluster of `blocks` and an input ring with `stages` slots.
    fn new(blocks: usize, stages: usize) -> Self {
        Self {
            blocks,
            stages,
            rings: Vec::new(),
            role: StreamRole::CopyWarp,
            ring: 0,
            unannounced: None,
            sites: Vec::new(),
        }
    }

    /// Starts the program of the next role.
    fn begin_role(&mut self, role: StreamRole) {
        self.role = role;
        self.ring = 0;
        self.unannounced = None;
    }

    /// Starts the next product loop of the current role. All roles visit the same loops in the same order.
    fn begin_product(&mut self, product: InstructionId, iterations: usize) {
        if self.ring == self.rings.len() {
            self.rings.push((product, iterations));
        }
        debug_assert_eq!(self.rings[self.ring], (product, iterations));
        self.ring += 1;
    }

    /// Records one step of the current role.
    fn record(&mut self, section: StreamSection, action: StreamAction) {
        match action {
            StreamAction::Load | StreamAction::Read => self.unannounced = Some(section),
            StreamAction::Arrive(_) => self.unannounced = None,
            StreamAction::Await(_)
            | StreamAction::Reclaim(_)
            | StreamAction::Claim
            | StreamAction::Fence(_)
            | StreamAction::Copy { .. }
            | StreamAction::Multiply
            | StreamAction::Join
            | StreamAction::Elect => {}
        }

        let product =
            matches!(section, StreamSection::ProductBegin | StreamSection::Iteration | StreamSection::ProductEnd);
        let ring = if product { self.ring } else { 0 };
        self.sites.push(StreamSite { role: self.role, section, ring, action });
    }

    /// Records a barrier of all threads of the current role if it lies between an access and the signal that announces
    /// its completion.
    fn record_join(&mut self) {
        if let Some(section) = self.unannounced {
            self.record(section, StreamAction::Join);
        }
    }

    /// A warp that also stores cannot wait for an input released by the next product. Keep the ordinary replay for
    /// races. Add stronger, joint boundaries around every store to check for cycles introduced by assigning more than
    /// one role to a physical warp.
    fn check_crossing(&self, entry: InstructionId, ahead: usize) -> Result<(), SynchronizationError> {
        let [(instruction, count)] = self.rings[..] else {
            return Err(SynchronizationError::Barrier {
                instruction: entry,
                reason: "crossing a store requires one product",
            });
        };

        if count < self.stages {
            return Err(SynchronizationError::Barrier {
                instruction,
                reason: "the input prefix exceeds the fixed product length",
            });
        }

        let mut sections = HashMap::<_, Vec<_>>::new();
        for site in &self.sites {
            sections.entry((site.role, site.section)).or_default().push(site.action);
        }

        let period = 2 * self.stages;
        let count = count.min(period + count % period);
        let stages = self.stages;
        for visits in [1, 2, 3, period, period + 1] {
            let mut replay = StreamReplay::new(self.blocks, stages, &HashMap::new(), &[], &[]);
            let boundary = |replay: &mut StreamReplay| {
                let preceding = replay.threads.values().copied().collect();
                let event = replay.event(preceding);
                for thread in replay.threads.values_mut() {
                    *thread = event;
                }

                for block in 0..self.blocks {
                    for thread in 0..2 {
                        replay.threads.insert((block, StreamRole::StoreWarps, thread), event);
                    }
                }
            };

            let run = |replay: &mut StreamReplay, role, section, iteration, visit| {
                for block in 0..if role == StreamRole::ProductWarp { 1 } else { self.blocks } {
                    for &action in sections.get(&(role, section)).into_iter().flatten() {
                        replay.step(block, role, action, [iteration, visit, visit]);
                    }
                }
            };

            let mut copied = 0;
            for visit in 0..visits {
                let end = (visit + 1) * count;
                let prefix = if visit + 1 < visits { ahead } else { 0 };
                for iteration in copied..end + prefix {
                    run(&mut replay, StreamRole::CopyWarp, StreamSection::Iteration, iteration, visit);
                }

                copied = end + prefix;

                let issue = StreamRole::ProductWarp;

                run(&mut replay, issue, StreamSection::ProductBegin, end - count, visit);

                for iteration in end - count..end {
                    run(&mut replay, issue, StreamSection::Iteration, iteration, visit);
                }

                run(&mut replay, issue, StreamSection::ProductEnd, end, visit);
                boundary(&mut replay);
                run(&mut replay, StreamRole::StoreWarps, StreamSection::ProductBegin, end - count, visit);
                run(&mut replay, StreamRole::StoreWarps, StreamSection::ProductEnd, end, visit);
                boundary(&mut replay);
            }

            for slot in 0..stages.max(ACCUMULATORS) {
                for role in [StreamRole::CopyWarp, StreamRole::ProductWarp] {
                    run(&mut replay, role, StreamSection::Drain(slot), copied + slot, visits + slot);
                }
            }

            replay.check().map_err(|reason| SynchronizationError::Barrier { instruction, reason })?;
        }

        Ok(())
    }

    /// Replays the steps for launches with different numbers of visits and products and checks each of them.
    ///
    /// The launches run any two product loops in every order that three successive products can have. A loop only
    /// interacts with the next [`ACCUMULATORS`] products, so these orders cover all others.
    ///
    /// # Errors
    ///
    /// Returns an error at the first product with the violated rule.
    fn simulate(&self) -> Result<(), SynchronizationError> {
        /// Products in each visit of the replayed launches.
        const LAUNCHES: [&[usize]; 7] =
            [&[1], &[2], &[10], &[1; 10], &[1, 2, 3, 1, 3], &[3, 1, 2, 0, 4], &[0, 1, 0, 0, 2]];

        /// Choices between two loops for successive products, with all sequences of three choices.
        const ORDER: [usize; 10] = [0, 0, 0, 1, 0, 1, 1, 1, 0, 0];

        let Some(&(instruction, _)) = self.rings.first() else { return Ok(()) };
        let mut sections = HashMap::<_, Vec<_>>::new();
        for site in &self.sites {
            if let StreamAction::Copy { expected, transferred } = site.action {
                check_transaction(instruction, expected, transferred)?;
            }
            sections.entry((site.role, site.section, site.ring)).or_default().push(site.action);
        }

        // A signal alone does not order an ordinary read before an asynchronous write. Each thread has to release its
        // read right after it, and the request has to directly follow the acquire.
        for (&(role, _, _), steps) in &sections {
            let mut elected = role == StreamRole::StoreWarps;
            let mut joined = true;
            for (index, &step) in steps.iter().enumerate() {
                let released = steps.get(index + 1) == Some(&StreamAction::Fence(ResponseFence::Release));
                let acquired = steps[..index].last() == Some(&StreamAction::Fence(ResponseFence::Acquire));
                if step == StreamAction::Read && !released || step == StreamAction::Claim && !acquired {
                    let reason = "requires a fence between the reads and the next write of a response";
                    return Err(SynchronizationError::Barrier { instruction, reason });
                }

                // One thread of an issuing warp has all effects. It announces the reads of a response by the whole
                // warp, so a barrier has to order them before that. The replay cannot show either error, because it
                // lets an election order the threads and runs each effect once.
                match step {
                    StreamAction::Elect => elected = true,
                    StreamAction::Copy { .. } | StreamAction::Multiply | StreamAction::Arrive(_) if !elected => {
                        let reason = "requires an elected thread for each effect of an issuing warp";
                        return Err(SynchronizationError::Barrier { instruction, reason });
                    }
                    StreamAction::Arrive(Signal::Consumed) if !joined => {
                        let reason = "requires a barrier between the reads of a response and their announcement";
                        return Err(SynchronizationError::Barrier { instruction, reason });
                    }
                    StreamAction::Copy { .. } | StreamAction::Multiply | StreamAction::Arrive(_) => {}
                    StreamAction::Await(_)
                    | StreamAction::Reclaim(_)
                    | StreamAction::Claim
                    | StreamAction::Read
                    | StreamAction::Fence(_)
                    | StreamAction::Load
                    | StreamAction::Join => {
                        elected = role == StreamRole::StoreWarps;
                        joined = step == StreamAction::Join || joined && step != StreamAction::Read;
                    }
                }
            }
        }

        // Shorten long loops to a length that ends in the same slot with the same phase. Loops that then have the same
        // steps are interchangeable.
        let period = 2 * self.stages;
        let mut rings = Vec::new();
        for (index, &(_, count)) in self.rings.iter().enumerate() {
            let steps = StreamRole::ALL.map(|role| {
                [StreamSection::ProductBegin, StreamSection::Iteration, StreamSection::ProductEnd]
                    .map(|section| sections.get(&(role, section, index + 1)))
            });
            let count = count.min(period + count % period);
            if !rings.iter().any(|(_, other)| *other == (count, steps)) {
                rings.push((index + 1, (count, steps)));
            }
        }

        let rings = rings.into_iter().map(|(ring, (count, _))| (ring, count)).collect::<Vec<_>>();
        for (first, second) in rings.iter().flat_map(|&first| rings.iter().map(move |&second| (first, second))) {
            let products = ORDER.map(|choice| [first, second][choice]);
            for launch in LAUNCHES {
                StreamReplay::new(self.blocks, self.stages, &sections, &products, launch)
                    .check()
                    .map_err(|reason| SynchronizationError::Barrier { instruction, reason })?;
            }
        }

        Ok(())
    }
}

/// Shared storage whose accesses the replay orders. The first field is the rank of the block that holds it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum StreamStorage {
    /// Slot of the input ring.
    Input(usize, usize),

    /// Accumulator in tensor memory.
    Accumulator(usize, usize),

    /// Response to a request for a grid index.
    Response(usize, usize),
}

/// One phase of a completion barrier in a [`StreamReplay`].
struct StreamPhase {
    /// Event at which the phase ends.
    completion: usize,

    /// Events that arrive or complete a transfer in this phase.
    arrivals: Vec<usize>,

    /// Events that wait for the phase.
    waits: Vec<usize>,
}

/// Events of one launch of all blocks and the order between them.
///
/// Events are numbered in the order of their creation. An event happens after all its predecessors. A copy, a product
/// or a request consists of the event that issues it and a later one at which it accesses memory and arrives.
struct StreamReplay {
    /// Number of blocks in the cluster.
    blocks: usize,

    /// Number of slots in the input ring.
    stages: usize,

    /// Predecessors of each event.
    predecessors: Vec<Vec<usize>>,

    /// Accesses to each storage location with the event and whether it writes.
    accesses: BTreeMap<StreamStorage, Vec<(usize, bool)>>,

    /// Phases of each barrier, keyed by the signal, the rank of the block that holds the barrier and the use.
    phases: BTreeMap<(Signal, usize, usize), StreamPhase>,

    /// Last event of each thread. Every role has two threads in each block. The first one is the thread that signals
    /// and issues, and the second one stands for all others. This is enough because the others run the same steps
    /// as each other and only affect the first one where they join it. It assumes that all elections pick the same
    /// thread and that all threads of a role take the same branches.
    threads: HashMap<(usize, StreamRole, usize), usize>,

    /// Last product that the tensor cores have executed.
    executed: Option<usize>,
}

impl StreamReplay {
    /// Expands the recorded steps into the events of one launch.
    ///
    /// # Parameters
    ///
    ///   - `blocks`: Number of blocks in the cluster.
    ///   - `stages`: Number of slots in the input ring.
    ///   - `sections`: Steps of each role, section and product loop.
    ///   - `products`: Number of the loop that computes each product, with its iterations.
    ///   - `launch`: Number of products in each visit.
    fn new(
        blocks: usize,
        stages: usize,
        sections: &HashMap<(StreamRole, StreamSection, usize), Vec<StreamAction>>,
        products: &[(usize, usize)],
        launch: &[usize],
    ) -> Self {
        let mut replay = Self {
            blocks,
            stages,
            predecessors: Vec::new(),
            accesses: BTreeMap::new(),
            phases: BTreeMap::new(),
            threads: HashMap::new(),
            executed: None,
        };

        for role in StreamRole::ALL {
            for block in 0..if role == StreamRole::ProductWarp { 1 } else { blocks } {
                let steps = |section, ring| sections.get(&(role, section, ring)).map_or(&[][..], Vec::as_slice);
                let mut iteration = 0;
                let mut product = 0;
                for (visit, &count) in launch.iter().enumerate() {
                    let mut run = |section, ring, [iteration, product]: [usize; 2]| {
                        for &action in steps(section, ring) {
                            replay.step(block, role, action, [iteration, product, visit]);
                        }
                    };

                    run(StreamSection::VisitBegin, 0, [iteration, product]);
                    for _ in 0..count {
                        let (ring, iterations) = products[product];
                        run(StreamSection::ProductBegin, ring, [iteration, product]);
                        for _ in 0..iterations {
                            run(StreamSection::Iteration, ring, [iteration, product]);
                            iteration += 1;
                        }
                        run(StreamSection::ProductEnd, ring, [iteration, product]);
                        product += 1;
                    }
                    run(StreamSection::VisitEnd, 0, [iteration, product]);
                }

                for step in 0..stages.max(ACCUMULATORS).max(RESPONSES) {
                    for &action in steps(StreamSection::Drain(step), 0) {
                        replay.step(block, role, action, [iteration + step, product + step, launch.len() + step]);
                    }
                }
            }
        }

        replay
    }

    /// Adds an event after `predecessors` and returns its number.
    fn event(&mut self, predecessors: Vec<usize>) -> usize {
        self.predecessors.push(predecessors);
        self.predecessors.len() - 1
    }

    /// Returns the phase of `signal` for the use `index` in the barrier of the block with rank `home`.
    fn phase(&mut self, signal: Signal, home: usize, index: usize) -> &mut StreamPhase {
        if !self.phases.contains_key(&(signal, home, index)) {
            let completion = self.event(Vec::new());
            let phase = StreamPhase { completion, arrivals: Vec::new(), waits: Vec::new() };
            self.phases.insert((signal, home, index), phase);
        }
        self.phases.get_mut(&(signal, home, index)).unwrap()
    }

    /// Lets `event` contribute to a phase, which then ends no earlier.
    fn arrive(&mut self, signal: Signal, home: usize, index: usize, event: usize) {
        let phase = self.phase(signal, home, index);
        phase.arrivals.push(event);
        let completion = phase.completion;
        self.predecessors[completion].push(event);
    }

    /// Records an access of `event`.
    fn access(&mut self, storage: StreamStorage, event: usize, write: bool) {
        self.accesses.entry(storage).or_default().push((event, write));
    }

    /// Adds the events of one step.
    ///
    /// # Parameters
    ///
    ///   - `block`: Rank of the block that runs the step.
    ///   - `role`: Role that runs the step.
    ///   - `action`: Step to run.
    ///   - `counters`: Current iteration, product and visit of the role.
    fn step(&mut self, block: usize, role: StreamRole, action: StreamAction, counters: [usize; 3]) {
        let [iteration, product, visit] = counters;
        let count = |signal: Signal| match signal.counter() {
            Counter::Iteration => iteration,
            Counter::Product => product,
            Counter::Visit => visit,
        };

        // Only the first block waits for a signal that joins the blocks, and nobody waits before the first reuse.
        let mut wait = None;
        match action {
            StreamAction::Await(signal) if block == 0 || !signal.joins_blocks() => {
                wait = Some((signal, count(signal)));
            }
            StreamAction::Reclaim(signal) if block == 0 || !signal.joins_blocks() => {
                match count(signal).checked_sub(signal.slots(self.stages)) {
                    Some(index) => wait = Some((signal, index)),
                    None => return,
                }
            }
            StreamAction::Await(_) | StreamAction::Reclaim(_) => return,
            StreamAction::Arrive(_)
            | StreamAction::Claim
            | StreamAction::Read
            | StreamAction::Fence(_)
            | StreamAction::Copy { .. }
            | StreamAction::Multiply
            | StreamAction::Load
            | StreamAction::Join
            | StreamAction::Elect => {}
        }

        let slot = iteration % self.stages;
        let accumulator = product % ACCUMULATORS;
        let response = visit % RESPONSES;
        if matches!(action, StreamAction::Join | StreamAction::Elect) {
            let last = (0..2).filter_map(|thread| self.threads.get(&(block, role, thread)).copied()).collect();
            let event = self.event(last);
            for thread in 0..2 {
                self.threads.insert((block, role, thread), event);
            }
            return;
        }

        for thread in 0..2 {
            if thread > 0
                && matches!(
                    action,
                    StreamAction::Arrive(_) | StreamAction::Claim | StreamAction::Copy { .. } | StreamAction::Multiply
                )
            {
                continue;
            }

            let event = self.event(self.threads.get(&(block, role, thread)).copied().into_iter().collect());
            self.threads.insert((block, role, thread), event);
            if let Some((signal, index)) = wait {
                let phase = self.phase(signal, block, index);
                phase.waits.push(event);
                let completion = phase.completion;
                self.predecessors[event].push(completion);
            }

            match action {
                StreamAction::Arrive(signal @ (Signal::Released | Signal::Finished)) => {
                    let finished = self.event([event].into_iter().chain(self.executed).collect());
                    for home in 0..self.blocks {
                        self.arrive(signal, home, count(signal), finished);
                    }
                }
                StreamAction::Arrive(signal) => {
                    self.arrive(signal, if signal.joins_blocks() { 0 } else { block }, count(signal), event);
                }
                StreamAction::Claim => {
                    self.arrive(Signal::Claimed, block, visit, event);
                    if block == 0 {
                        for home in 0..self.blocks {
                            let written = self.event(vec![event]);
                            self.access(StreamStorage::Response(home, response), written, true);
                            self.arrive(Signal::Claimed, home, visit, written);
                        }
                    }
                }
                StreamAction::Read => self.access(StreamStorage::Response(block, response), event, false),
                StreamAction::Copy { .. } => {
                    if block == 0 {
                        self.arrive(Signal::Input, 0, iteration, event);
                    }
                    let written = self.event(vec![event]);
                    self.access(StreamStorage::Input(block, slot), written, true);
                    self.arrive(Signal::Input, 0, iteration, written);
                }
                StreamAction::Multiply => {
                    let executed = self.event([event].into_iter().chain(self.executed).collect());
                    self.executed = Some(executed);
                    for home in 0..self.blocks {
                        self.access(StreamStorage::Input(home, slot), executed, false);
                        self.access(StreamStorage::Accumulator(home, accumulator), executed, true);
                    }
                }
                StreamAction::Load => {
                    self.access(StreamStorage::Accumulator(block, accumulator), event, false);
                }
                StreamAction::Await(_)
                | StreamAction::Reclaim(_)
                | StreamAction::Fence(_)
                | StreamAction::Join
                | StreamAction::Elect => {}
            }
        }
    }

    /// Checks the order of all events.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule.
    fn check(mut self) -> Result<(), &'static str> {
        for (&(signal, _, _), phase) in &self.phases {
            // The bytes of a transfer complete a phase together with the counted arrivals.
            let transfers = match signal {
                Signal::Input => self.blocks,
                Signal::Claimed => 1,
                Signal::Released | Signal::Finished | Signal::Stored | Signal::Consumed => 0,
            };

            if phase.arrivals.len() != signal.arrivals(self.blocks) + transfers {
                return Err("requires a fixed number of arrivals in each phase of a product stream");
            }
        }

        let last = self.threads.values().copied().collect();
        let end = self.event(last);

        // Visit the events in order and collect everything that happens before each one.
        let count = self.predecessors.len();
        let words = count.div_ceil(64);
        let mut successors = vec![Vec::new(); count];
        let mut remaining = vec![0; count];
        for (event, predecessors) in self.predecessors.iter().enumerate() {
            remaining[event] = predecessors.len();
            for &predecessor in predecessors {
                successors[predecessor].push(event);
            }
        }
        let mut before = vec![vec![0u64; words]; count];
        let mut ready = (0..count).filter(|&event| remaining[event] == 0).collect::<Vec<_>>();
        let mut visited = 0;
        while let Some(event) = ready.pop() {
            visited += 1;
            let mut events = before[event].clone();
            events[event / 64] |= 1 << (event % 64);
            for &successor in &successors[event] {
                for (word, other) in before[successor].iter_mut().zip(&events) {
                    *word |= other;
                }
                remaining[successor] -= 1;
                if remaining[successor] == 0 {
                    ready.push(successor);
                }
            }
        }
        if visited != count {
            return Err("requires every role of a product stream to finish");
        }

        let ordered = |first: usize, second: usize| before[second][first / 64] >> (first % 64) & 1 == 1;
        for (&(signal, home, index), phase) in &self.phases {
            // Successive phases have opposite parity. A thread that comes a phase too early or too late would
            // therefore take the wrong phase for its own.
            let slots = signal.slots(self.stages);
            if let Some(previous) = index.checked_sub(slots).and_then(|index| self.phases.get(&(signal, home, index)))
                && phase.arrivals.iter().chain(&phase.waits).any(|&event| !ordered(previous.completion, event))
            {
                return Err("requires each phase of a product stream to start after the preceding one");
            }
            if let Some(next) = self.phases.get(&(signal, home, index + slots))
                && phase.waits.iter().any(|&event| !ordered(event, next.completion))
            {
                return Err("requires each phase of a product stream to outlast its waits");
            }
            if !ordered(phase.completion, end) {
                return Err("requires a wait for every signal of a product stream");
            }
        }

        for accesses in self.accesses.values() {
            for (position, &(first, writes)) in accesses.iter().enumerate() {
                if !ordered(first, end) {
                    return Err("requires a wait for every access of a product stream");
                }
                if accesses[..position]
                    .iter()
                    .any(|&(second, other)| (writes || other) && !ordered(first, second) && !ordered(second, first))
                {
                    return Err("requires an order between conflicting accesses of a product stream");
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::iter::successors;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Broadcast, Compare, Context as CoreContext, ConvertElementType, DimensionToScalar, NamedAxes, Neg,
        ProgramError, Reduce, ReductionKind, ReferenceRead, ReferenceWrite, Reshape, StagingContext, Tracer, bf16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition,
        KernelParameterAccess, KernelReferenceTarget, KernelSchedule, KernelTracer, MappingExpression, ParameterWindow,
    };
    use ryft_mlir::dialects::nvvm::{Tcgen05FenceKind, Tcgen05FenceKindAttributeRef};
    use ryft_mlir::{Attribute, Context, Region};

    use crate::kernels::gpu::lowering::module::TmaWindow;
    use crate::kernels::gpu::lowering::pipeline::MatrixCopy;
    use crate::kernels::gpu::lowering::products::tests::{
        accumulating_loop, explicit_products, issue_product, runtime_product,
    };
    use crate::kernels::gpu::lowering::tests::{assert_serializes, evaluate, integer_constant, producer};
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::{is_named, named_operations, operations};
    use crate::kernels::gpu::tmem::TmemSlice;
    use crate::kernels::gpu::{Accumulation, Compiler, GpuOperation, LoopSchedule, Options, Target};

    use super::*;

    /// Returns a target of compute capability 10 with the given minor version and the shared memory of a B200.
    fn stream_target(minor: u32) -> Target {
        Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Returns options that select a product stream in a cluster of `blocks`.
    fn stream_options(blocks: usize) -> Options {
        let launch = Launch::new(192).unwrap().with_blocks_per_cluster(blocks as u32).unwrap();
        Options::default().with_launch(launch).with_tma(true)
    }

    /// Records the steps of a stream with one ring for each element of `iterations`.
    fn synchronization([blocks, stages]: [usize; 2], iterations: &[usize], dynamic: bool) -> StreamSynchronization {
        use StreamAction::{Arrive, Await, Claim, Copy, Elect, Fence, Load, Multiply, Read, Reclaim};

        let mut synchronization = StreamSynchronization::new(blocks, stages);
        for role in StreamRole::ALL {
            synchronization.begin_role(role);
            if dynamic && role == StreamRole::StoreWarps {
                for action in [Reclaim(Signal::Consumed), Fence(ResponseFence::Acquire), Claim] {
                    synchronization.record(StreamSection::VisitBegin, action);
                }
            }

            for (index, &count) in iterations.iter().enumerate() {
                synchronization.begin_product(InstructionId::new(RegionId::new(0), index), count);
                match role {
                    StreamRole::CopyWarp => {
                        let copy = Copy { expected: 64, transferred: 64 };
                        for action in [Reclaim(Signal::Released), Elect, copy] {
                            synchronization.record(StreamSection::Iteration, action);
                        }
                    }
                    StreamRole::ProductWarp => {
                        synchronization.record(StreamSection::ProductBegin, Reclaim(Signal::Stored));
                        for action in [Await(Signal::Input), Elect, Multiply, Elect, Arrive(Signal::Released)] {
                            synchronization.record(StreamSection::Iteration, action);
                        }

                        synchronization.record(StreamSection::ProductEnd, Elect);
                        synchronization.record(StreamSection::ProductEnd, Arrive(Signal::Finished));
                    }
                    StreamRole::StoreWarps => {
                        synchronization.record(StreamSection::ProductBegin, Await(Signal::Finished));
                        synchronization.record(StreamSection::ProductEnd, Load);
                        synchronization.record_join();
                        synchronization.record(StreamSection::ProductEnd, Arrive(Signal::Stored));
                    }
                }
            }

            if dynamic {
                synchronization.record(StreamSection::VisitEnd, Await(Signal::Claimed));
                synchronization.record(StreamSection::VisitEnd, Read);
                synchronization.record(StreamSection::VisitEnd, Fence(ResponseFence::Release));
                synchronization.record_join();
                if role != StreamRole::StoreWarps {
                    synchronization.record(StreamSection::VisitEnd, Elect);
                }

                synchronization.record(StreamSection::VisitEnd, Arrive(Signal::Consumed));
            }
            match role {
                StreamRole::CopyWarp => {
                    for slot in 0..stages {
                        synchronization.record(StreamSection::Drain(slot), Reclaim(Signal::Released));
                    }
                }
                StreamRole::ProductWarp => {
                    for slot in 0..ACCUMULATORS {
                        synchronization.record(StreamSection::Drain(slot), Reclaim(Signal::Stored));
                    }
                }
                StreamRole::StoreWarps if dynamic => {
                    for slot in 0..RESPONSES {
                        synchronization.record(StreamSection::Drain(slot), Reclaim(Signal::Consumed));
                    }
                }
                StreamRole::StoreWarps => {}
            }
        }
        synchronization
    }

    /// Computes the same sum as [`accumulating_loop`] and then runs `extend`, before the kernel loads the sum.
    fn accumulating_loop_then(
        tile: [usize; 3],
        iterations: usize,
        extend: impl FnOnce(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        explicit_products(tile, iterations, |state| {
            state[0].context().for_loop(1..iterations + 1, None, state.to_vec(), |index, state| {
                issue_product(&index, &state, tile, true, &[TmemOperation::Commit, TmemOperation::Wait])?;
                Ok(state)
            })?;
            extend(state)
        })
    }

    /// Array, block shape, indices of the selected block and access of a kernel parameter.
    type Parameter = (ArrayType, Vec<usize>, Vec<MappingExpression>, KernelParameterAccess);

    /// Describes a matrix of two by two output tiles with 256 rows and `columns` columns each.
    fn output(data_type: DataType, columns: usize, access: KernelParameterAccess) -> Parameter {
        let indices = [0, 1].map(MappingExpression::GridCoordinate).to_vec();
        (ArrayType::new_static(data_type, [512, 2 * columns]), vec![256, columns], indices, access)
    }

    /// Runs `body` with an accumulator of 256 columns, the windows of both matrices and those of `parameters`.
    fn stream_definition(
        axes: [GridAxis; 2],
        parameters: Vec<Parameter>,
        body: impl FnOnce(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        let [row, column] = [0, 1].map(MappingExpression::GridCoordinate);
        let zero = MappingExpression::Constant(0);
        let input = |shape, block_shape: [usize; 2], indices: [MappingExpression; 2]| {
            let array = ArrayType::new_static(DataType::BF16, shape);
            (array, block_shape.to_vec(), indices.to_vec(), KernelParameterAccess::ReadOnly)
        };
        let inputs =
            [input([512, 384], [256, 384], [row, zero.clone()]), input([384, 512], [384, 256], [zero, column])];
        let parameters = inputs.into_iter().chain(parameters).map(|(array, block_shape, indices, access)| {
            (array, access, ParameterWindow::BlockIndices { block_shape, boundary: BoundaryPolicy::InBounds, indices })
        });
        let grid = Grid::new(axes.to_vec()).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters.collect(), vec![]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context().clone();
            let allocation = TmemOperation::Allocate { rows: 256, columns: 256, data_type: DataType::F32 };
            let mut state = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
            state.extend(references);
            body(&state)?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
            Ok(())
        })
        .unwrap()
    }

    /// Computes the sum over `iterations` tiles in the accumulator.
    fn sum<C>(state: &[Tracer<C>], depth: usize, iterations: usize) -> Result<(), ProgramError>
    where
        C: NamedAxes
            + StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        state[0].context().for_loop(0..iterations, None, state[..3].to_vec(), |index, state| {
            let completion = [TmemOperation::Commit, TmemOperation::Wait];
            issue_product(&index, &state, [256, 256, depth], Accumulation::Runtime, &completion)?;
            Ok(state)
        })?;
        Ok(())
    }

    /// Loads the sum.
    fn load(state: &[KernelTracer<GpuOperation>]) -> Result<KernelTracer<GpuOperation>, ProgramError> {
        Ok(state[0].context().bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?.remove(0))
    }

    #[test]
    fn test_product_stream_new() {
        let tile = [256, 256, 64];
        let plan = |definition: &KernelDefinition<GpuOperation>, target: &Target, stages| {
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            Plan::new(&definition.verify().unwrap(), target, &stream_options(2), &schedule).map_err(Error::into_cause)
        };

        let accumulating = accumulating_loop(tile, 5, |_, _| Ok(()));
        let accepted = plan(&accumulating, &stream_target(0), 3).unwrap();
        let stream = accepted.stream.as_ref().unwrap();
        assert_eq!(stream.stages, 3);
        assert!(!stream.dynamic);
        assert_eq!(stream.invariants, HashSet::new());
        assert_eq!(stream.storage(), ArrayType::new_static(DataType::U64, [14]));
        assert_eq!(
            accepted.matrix.transfers.values().map(|copies| copies.map(MatrixCopy::window)).collect::<Vec<_>>(),
            [[TmaWindow::Interleaved([128, 64]), TmaWindow::Interleaved([64, 128])]],
        );

        // Without a hint, the compiler selects the number of stages.
        let automatic =
            Plan::new(&accumulating.verify().unwrap(), &stream_target(0), &stream_options(2), &KernelSchedule::new());
        assert_eq!(automatic.unwrap().stream.unwrap().stages, 3);

        // Each program breaks one requirement.
        let commit = [TmemOperation::Commit, TmemOperation::Wait];
        let single = explicit_products(tile, 1, |_| Ok(()));
        let unrolled = explicit_products(tile, 1, |state| {
            issue_product(&state[0].context().scalar::<i64>(1)?, state, tile, true, &commit)
        });
        let continued = explicit_products(tile, 6, |state| {
            let context = state[0].context();
            context.for_loop(1..6, None, state.to_vec(), |index, state| {
                issue_product(&index, &state, tile, true, &commit)?;
                Ok(state)
            })?;
            issue_product(&context.scalar::<i64>(6)?, state, tile, true, &commit)
        });

        // Another product could still use columns outside of a range.
        let slices = [TmemSlice::new(0, 128).unwrap(), TmemSlice::new(0, 128).unwrap().with_index(128, 2).unwrap()];
        let ranged = slices.map(|slice| {
            explicit_products(tile, 1, |state| {
                let context = state[0].context();
                let index = context.scalar::<i64>(1)?;
                let zero = context.scalar::<i64>(0)?;
                let left = context.tile_load(&state[1], [256, 64], &[zero.clone(), index.clone()], None::<bf16>)?;
                let right = context.tile_load(&state[2], [64, 128], &[index, zero.clone()], None::<bf16>)?;
                let product = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false };
                let product = Tmem(product.with_slice(2, slice)?);
                let mut inputs = vec![left, right, state[0].clone()];
                if slice.index().is_some() {
                    inputs.push(context.scalar::<u32>(0)?);
                }
                let token = context.bind(Extension(product), vec![], &inputs)?;
                for operation in commit {
                    context.bind(Extension(Tmem(operation.into())), vec![], &token)?;
                }
                Ok(())
            })
        });
        let loaded = slices.map(|slice| {
            accumulating_loop_then(tile, 5, |state| {
                let context = state[0].context();
                let load = Extension(Tmem(TmemOperation::Load.with_slice(0, slice)?));
                let mut inputs = vec![state[0].clone()];
                if slice.index().is_some() {
                    inputs.push(context.scalar::<u32>(0)?);
                }
                context.bind(load, vec![], &inputs)?;
                Ok(())
            })
        });

        // The first iteration must replace the contents of its accumulator in every program.
        let conditional = explicit_products(tile, 5, |state| {
            state[0].context().for_loop(1..6, None, state.to_vec(), |index, state| {
                issue_product(&index, &state, tile, Accumulation::Runtime, &commit)?;
                Ok(state)
            })?;
            Ok(())
        });
        let replaced = explicit_products(tile, 5, |state| {
            let context = state[0].context();
            issue_product(&context.scalar::<i64>(1)?, state, tile, Accumulation::Runtime, &commit)?;
            context.for_loop(2..6, None, state.to_vec(), |index, state| {
                issue_product(&index, &state, tile, true, &commit)?;
                Ok(state)
            })?;
            Ok(())
        });
        let reduced = accumulating_loop_then(tile, 5, |state| {
            let reduce = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false };
            state[0].context().bind(Extension(Tmem(reduce.into())), vec![], &state[..1])?;
            Ok(())
        });
        let separate = |allocate: TmemOperation| {
            accumulating_loop_then(tile, 5, |state| {
                let context = state[0].context();
                let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &allocation)?;
                Ok(())
            })
        };
        let [second, integers] = [DataType::F32, DataType::I32]
            .map(|data_type| separate(TmemOperation::Allocate { rows: 256, columns: 32, data_type }));
        let input = separate(TmemOperation::AllocateInput { rows: 256, columns: 64, data_type: DataType::BF16 });
        let nested = KernelDefinition::<GpuOperation>::trace(accumulating.operation().clone(), |(references, _)| {
            references[0].context().for_loop(0..2, None, references.to_vec(), |index, references| {
                let context = index.context();
                let allocation = TmemOperation::Allocate { rows: 256, columns: 256, data_type: DataType::F32 };
                let mut state = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
                state.extend(references[..2].iter().cloned());
                context.for_loop(0..5, None, state.clone(), |index, state| {
                    issue_product(&index, &state, tile, Accumulation::Runtime, &commit)?;
                    Ok(state)
                })?;
                let sum = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?.remove(0);
                references[2].write(&sum.convert_element_type(DataType::BF16)?)?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
                Ok(references)
            })?;
            Ok(())
        })
        .unwrap();
        for (definition, stages, expected) in [
            (&ranged[0], 3, "the operation accesses a range of tensor memory columns"),
            (&ranged[1], 3, "the operation accesses a range of tensor memory columns"),
            (&loaded[0], 3, "the operation accesses a range of tensor memory columns"),
            (&loaded[1], 3, "the operation accesses a range of tensor memory columns"),
            (&conditional, 3, "the product decides at run time whether to accumulate"),
            (&integers, 3, "the accumulator does not hold `F32` elements"),
            (&second, 3, "the kernel must make a single tensor memory allocation outside of its loops"),
            (&nested, 3, "the kernel must make a single tensor memory allocation outside of its loops"),
            (&input, 3, "the kernel must make a single tensor memory allocation outside of its loops"),
            (&reduced, 3, "only `TmemOperation::Load` can read the product"),
            (
                &replaced,
                3,
                "the loop must start its sum, either with a product before it that uses \
                 `Accumulation::Constant(false)` and the tiles of the preceding iteration or by comparing its counter \
                 with zero",
            ),
            (&accumulating, 1, "no loop copies the inputs of its products ahead"),
            (&single, 3, "no loop copies the inputs of its products ahead"),
            (&unrolled, 3, "no loop copies the inputs of its products ahead"),
            (
                &accumulating_loop([128, 256, 64], 5, |_, _| Ok(())),
                3,
                "the product needs 128 rows per block and inputs from tile loads that matrix copies can replace",
            ),
            (&continued, 3, "a tile load does not select a single element of a read-only parameter"),
        ] {
            let Err(Error::Unsupported { reason, .. }) = plan(definition, &stream_target(0), stages) else {
                panic!("{expected}")
            };
            assert_eq!(
                reason,
                format!("blocks with 192 threads cannot separate their products and stores ({expected})")
            );
        }

        // The comparison of the counter with zero starts the sum without a product before the loop.
        let predicated = plan(&runtime_product(tile, 5, [2, 2], false), &stream_target(0), 3).unwrap();
        assert_eq!(predicated.stream.unwrap().stages, 3);

        // Two stages do not fit in the default shared memory. The error names the bytes that they need.
        let small = Target::new(10, 0).unwrap();
        for schedule in
            [KernelSchedule::new(), KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap())]
        {
            assert!(matches!(
                Plan::new(&accumulating.verify().unwrap(), &small, &stream_options(2), &schedule)
                    .map_err(Error::into_cause),
                Err(Error::SharedMemory { required: 65680, maximum: 49152 }),
            ));
        }

        for minor in [3, 7] {
            let target = stream_target(minor);
            let target = if minor == 7 { target.with_ptx_version(9, 4) } else { target };
            assert!(plan(&accumulating, &target, 3).unwrap().stream.is_some());
        }
    }

    #[test]
    fn test_product_stream_new_single_block() {
        // A single block does not need a stream to run with 192 threads, so it keeps its ordinary program and
        // the report gives the reason. It only tries a stream if a loop copies the inputs of its products ahead.
        let commit = [TmemOperation::Commit, TmemOperation::Wait];
        let tile = [128, 256, 64];
        let reduced = accumulating_loop_then(tile, 5, |state| {
            let reduce = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false };
            state[0].context().bind(Extension(Tmem(reduce.into())), vec![], &state[..1])?;
            Ok(())
        });

        // The ring copies the tiles of the product before its loop, so a default number of stages does not make
        // the outer loop copy them ahead as well. It does copy any other tile, such as a row of the right matrix.
        let small = [128, 128, 64];
        let call = runtime_product(small, 6, [2, 2], false).operation().clone();
        let grouped = |other| {
            KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context().clone();
                let allocation = TmemOperation::Allocate { rows: 128, columns: 128, data_type: DataType::F32 };
                let mut state = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
                state.extend(references);
                context.for_loop(0..6, None, state.clone(), |index, state| {
                    issue_product(&index, &state, small, Accumulation::Runtime, &commit)?;
                    Ok(state)
                })?;

                state[3].write(&load(&state)?.convert_element_type(DataType::BF16)?)?;
                context.for_loop(0..2, None, state.clone(), |index, state| {
                    let context = index.context();
                    issue_product(&context.scalar::<i64>(0)?, &state, small, false, &commit)?;
                    context.for_loop(1..6, None, state.clone(), |index, state| {
                        issue_product(&index, &state, small, true, &commit)?;
                        Ok(state)
                    })?;

                    let start = index.convert_element_type(DataType::F32)?;
                    let mask = context.iota::<f32>([128, 1], 0)?.greater_than_or_equal(&start)?;
                    let mask = mask.broadcast_to([128, 128])?;
                    let sum = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?.remove(0);
                    context.masked_store(&state[3], &sum.convert_element_type(DataType::BF16)?, &mask)?;
                    if other {
                        let starts = [index.clone(), context.scalar::<i64>(0)?];
                        let row = context.tile_load(&state[2], [1, 128], &starts, None::<bf16>)?;
                        context.tile_store(&state[3], [1, 128], &starts, &row)?;
                    }

                    Ok(state)
                })?;

                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
                Ok(())
            })
            .unwrap()
        };

        let wide = accumulating_loop([128, 512, 64], 5, |_, _| Ok(()));
        for (definition, streams, reason) in [
            (&accumulating_loop(tile, 5, |_, _| Ok(())), true, None),
            (&reduced, false, Some("only `TmemOperation::Load` can read the product")),
            (&grouped(false), true, None),
            (
                &grouped(true),
                false,
                Some("a loop around the products also copies tiles ahead, so request stages only on the product loops"),
            ),
            (&wide, false, Some("two accumulators of this width do not fit in tensor memory")),
            (&explicit_products(tile, 1, |_| Ok(())), false, None),
        ] {
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
            let plan = Plan::new(&kernel, &stream_target(0), &stream_options(1), &schedule).unwrap();
            assert_eq!(plan.stream.is_some(), streams);
            assert_eq!(plan.launch, stream_options(1).launch().unwrap());
            assert_eq!(plan.rejected_schedule.is_some(), reason.is_some());
            if streams {
                let mut copies = plan.matrix.transfers.values().flatten().map(|copy| copy.window());
                assert!(copies.all(|window| matches!(window, TmaWindow::Interleaved(_))));
            }

            if let Some(reason) = reason {
                assert!(plan.matrix.launch_allocations.is_empty());
                let rejected = plan.rejected_schedule.unwrap();
                assert!(rejected.starts_with("product stream: ") && rejected.contains(reason), "{rejected}");
            }
        }

        // Two stages of these tiles do not fit in shared memory, but the block can still run without a stream.
        let deep = accumulating_loop([128, 256, 256], 5, |_, _| Ok(()));
        let kernel = deep.verify().unwrap();
        let plan = Plan::new(&kernel, &stream_target(0), &stream_options(1), &KernelSchedule::new()).unwrap();
        assert!(plan.stream.is_none());
        assert_eq!(plan.launch, stream_options(1).launch().unwrap());
        assert_eq!(plan.shared_memory.bytes, 196_648);
        assert_eq!(
            plan.rejected_schedule.as_deref(),
            Some("product stream: Mosaic GPU requires 393360 shared memory bytes, exceeding the limit 232448"),
        );

        // If the block cannot run without a stream either, the error gives the memory that it needs then.
        let tile = accumulating_loop([128, 128, 64], 5, |_, _| Ok(()));
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(23_136).unwrap();
        let error = Plan::new(&tile.verify().unwrap(), &target, &stream_options(1), &KernelSchedule::new()).err();
        assert_eq!(
            error.unwrap().to_string(),
            "Mosaic GPU requires 32808 shared memory bytes, exceeding the limit 23136",
        );
    }

    #[test]
    fn test_product_stream_applies() {
        // Only launches in which all blocks of a cluster run the same program with 192 threads each select a stream.
        let pair = stream_options(2).launch().unwrap();
        assert!(ProductStream::applies(pair));
        assert!(ProductStream::applies(stream_options(1).launch().unwrap()));
        for launch in [
            pair.with_blocks_per_program(1).unwrap(),
            Launch::new(128).unwrap(),
            Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap(),
            Launch::new(192).unwrap().with_blocks_per_cluster(4).unwrap(),
        ] {
            assert!(!ProductStream::applies(launch));
        }
    }

    #[test]
    fn test_product_stream_new_invariants() {
        // Both tables have one element for each program. Only the window of the second one depends on the grid index.
        let table = |blocks, index| {
            (ArrayType::new_static(DataType::U32, [blocks]), vec![1], vec![index], KernelParameterAccess::ReadOnly)
        };
        let parameters = vec![
            output(DataType::BF16, 256, KernelParameterAccess::WriteOnly),
            table(1, MappingExpression::Constant(0)),
            table(2, MappingExpression::GridCoordinate(0)),
        ];
        let definition = stream_definition([GridAxis::parallel(2), GridAxis::parallel(2)], parameters, |state| {
            let context = state[0].context();
            let [first, second] = [4, 5].map(|parameter| {
                context.tile_load(&state[parameter], [1], &[context.scalar::<i64>(0)?], None::<u32>)?.reshape([])
            });
            let first = first?;
            let start = first.add(&first)?.add(&second?)?;
            let mask = context.iota::<u32>([256, 1], 0)?.greater_than_or_equal(&start)?.broadcast_to([256, 256])?;
            sum(state, 64, 6)?;
            state[3].write(&load(state)?.convert_element_type(DataType::BF16)?)?;
            sum(state, 64, 6)?;
            context.masked_store(&state[3], &load(state)?.convert_element_type(DataType::BF16)?, &mask)
        });
        let kernel = definition.verify().unwrap();
        let dynamic = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        let options = stream_options(2).with_loop_schedule(LoopSchedule::Explicit(dynamic));
        let plan = Plan::new(&kernel, &stream_target(0), &options, &KernelSchedule::new()).unwrap();
        let stream = plan.stream.unwrap();
        assert!(stream.dynamic);

        // The conversions apply to the constant positions within both tables.
        let entry = definition.body().entry_region_ref();
        let mut invariants = stream.invariants.iter().map(|id| id.index()).collect::<Vec<_>>();
        invariants.sort_unstable();
        let instructions = invariants.iter().map(|&index| &entry.instructions()[index]).collect::<Vec<_>>();
        assert_eq!(
            instructions.iter().map(|instruction| instruction.operation().name()).collect::<Vec<_>>(),
            ["dimension_from_scalar", "tile_load", "reshape", "dimension_from_scalar", "add"],
        );
        assert_eq!(instructions[1].inputs()[0], entry.input_ids()[3]);

        // The kernel stores to its output twice, so its cluster barriers order global memory. Its signals do not have
        // to.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &stream_target(0), &options, &KernelSchedule::new()).unwrap();
        let operations = operations(&module);
        assert!(operations.iter().any(|operation| is_named(operation, "nvvm.cluster.arrive")));
        let signal = "llvm.nvvm.mbarrier.arrive.relaxed.scope.cluster.space.cluster";
        assert!(operations.iter().any(|operation| is_named(operation, signal)));
    }

    #[test]
    fn test_plan_automatic_stream() {
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        let uniform = |programs| runtime_product([256, 256, 64], 5, programs, false);
        let plan = |definition: &KernelDefinition<GpuOperation>,
                    target: &Target,
                    options: &Options,
                    schedule: &KernelSchedule| {
            Plan::new(&definition.verify().unwrap(), target, options, schedule).unwrap()
        };
        let dynamic = |definition: &KernelDefinition<GpuOperation>| {
            let choice = Schedule::ordinary(&LoopWork::new(&definition.verify().unwrap()).unwrap());
            options.clone().with_loop_schedule(LoopSchedule::Explicit(choice.with_dynamic_grid().unwrap()))
        };

        // The stream takes precedence over a deferred store if the caller leaves the launch open.
        for blocks in [1, 2] {
            let definition = runtime_product([128 * blocks, 128 * blocks, 64], 5, [16, 16], false);
            for options in [&options, &dynamic(&definition)] {
                let automatic = plan(&definition, &stream_target(0), options, &schedule);
                assert_eq!(automatic.launch, stream_options(blocks).launch().unwrap());
                assert!(automatic.stream.unwrap().dynamic);
            }
        }

        // A pin of one block cannot select the stream of two blocks.
        let pinned = Plan::new(&uniform([16, 16]).verify().unwrap(), &stream_target(0), &stream_options(1), &schedule);
        assert!(matches!(pinned.map_err(Error::into_cause), Err(Error::Unsupported { .. })));

        // These requests or targets never lead to a stream.
        let deferred = options.clone().with_launch(Launch::new(256).unwrap().with_blocks_per_cluster(2).unwrap());
        let ordinary = options.clone().with_loop_schedule(LoopSchedule::Ordinary);
        let workers = schedule.with_persistent_workers(NonZeroUsize::new(16).unwrap());
        for (programs, target, options, schedule) in [
            ([16, 15], stream_target(0), &options, schedule),
            ([16, 15], stream_target(0), &dynamic(&uniform([16, 15])), schedule),
            ([16, 16], stream_target(3), &options, schedule),
            ([16, 16], stream_target(0), &deferred, workers),
            ([16, 16], stream_target(0), &ordinary, schedule),
            ([16, 16], stream_target(0), &options, workers),
        ] {
            let plan = plan(&uniform(programs), &target, options, &schedule);
            assert!(plan.stream.is_none());
            assert_eq!(plan.rejected_schedule, None);
        }

        // A stream needs a few bytes more than a deferred store. Without them, it would give up its asynchronous stores
        // or a stage, so the compiler defers the store instead.
        for (iterations, stages, reason) in
            [(5, 3, "no asynchronous stores"), (8, 4, "only 3 stages fit in shared memory")]
        {
            let definition = runtime_product([256, 256, 64], iterations, [16, 16], false);
            let baseline = plan(&definition, &stream_target(3), &options, &schedule);
            let limited = schedule.with_maximum_scratch_bytes(baseline.shared_memory.bytes);
            let fallback = plan(&definition, &stream_target(0), &options, &limited);
            assert!(fallback.stream.is_none());
            assert!(fallback.deferred_store.is_some());
            assert_eq!(fallback.launch, deferred.launch().unwrap());
            assert_eq!(fallback.pipeline_stages(), stages);
            assert_eq!(fallback.rejected_schedule, Some(format!("product stream: {reason}")));
        }

        // Every update of the second store adds only two products, so its ring has fewer stages than the first one. A
        // deferred store admits both rings, but all rings of a stream must have the same number of stages.
        let commit = [TmemOperation::Commit, TmemOperation::Wait];
        for blocks in [1, 2] {
            let tile = [128 * blocks, 256, 64];
            let call = runtime_product(tile, 6, [16, 16], false).operation().clone();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, coordinates)| {
                let context = references[0].context().clone();
                let allocation =
                    TmemOperation::Allocate { rows: tile[0] as u16, columns: 256, data_type: DataType::F32 };
                let mut state = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
                state.extend(references);
                context.for_loop(0..6, None, state.clone(), |index, state| {
                    issue_product(&index, &state, tile, Accumulation::Runtime, &commit)?;
                    Ok(state)
                })?;

                state[3].write(&load(&state)?.convert_element_type(DataType::BF16)?)?;

                let limit = coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?;
                let mut updates = vec![context.scalar::<u32>(0)?, limit];
                updates.extend(state.iter().cloned());
                context.while_loop(
                    16,
                    None,
                    updates,
                    |_, state| state[0].less_than(&state[1]),
                    |context, mut state| {
                        let rows = context.iota::<u32>([tile[0], 1], 0)?;
                        let mask = rows.greater_than_or_equal(&state[0])?.broadcast_to([tile[0], 256])?;
                        context.for_loop(0..2, None, state[2..5].to_vec(), |index, state| {
                            issue_product(&index, &state, tile, Accumulation::Runtime, &commit)?;
                            Ok(state)
                        })?;

                        let product =
                            context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[2..3])?.remove(0);
                        context.masked_store(&state[5], &product.convert_element_type(DataType::BF16)?, &mask)?;
                        state[0] = state[0].add(&context.scalar::<u32>(1)?)?;
                        Ok(state)
                    },
                )?;

                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
                Ok(())
            })
            .unwrap();
            let fallback = plan(&definition, &stream_target(0), &options, &schedule);
            assert!(fallback.stream.is_none());
            assert!(fallback.deferred_store.is_some());
            assert_eq!(fallback.launch.blocks_per_cluster() as usize, blocks);
            let reason = fallback.rejected_schedule.unwrap();
            assert!(reason.starts_with("product stream: "), "{reason}");
            assert!(reason.contains("(the loops have different numbers of stages)"), "{reason}");
        }
    }

    #[test]
    fn test_product_stream_new_other_work() {
        /// Calls [`stream_definition`] with a single `BF16` [`output`].
        fn definition(
            axes: [GridAxis; 2],
            columns: usize,
            access: KernelParameterAccess,
            body: impl FnOnce(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>,
        ) -> KernelDefinition<GpuOperation> {
            stream_definition(axes, vec![output(DataType::BF16, columns, access)], body)
        }

        /// Uses the scalar, since the kernel would otherwise drop the operations that compute it.
        fn keep(value: &KernelTracer<GpuOperation>) -> Result<(), ProgramError> {
            value.context().scratch::<u32>([1], 16)?.write(&value.reshape([1])?)
        }

        let parallel = [GridAxis::parallel(2), GridAxis::parallel(2)];
        let half = |start| [Some(0..256), Some(start..start + 256)];
        let negated = |state: &[KernelTracer<GpuOperation>]| {
            sum(state, 64, 6)?;
            state[3].slice_ranges(&half(0))?.write(&load(state)?.neg()?.convert_element_type(DataType::BF16)?)
        };
        let scratch = |state: &[KernelTracer<GpuOperation>]| state[0].context().scratch::<f32>([256, 256], 16);
        let definitions = [
            (
                definition(
                    [GridAxis::sequential(2), GridAxis::parallel(2)],
                    512,
                    KernelParameterAccess::ReadWrite,
                    |state| {
                        sum(state, 64, 6)?;
                        scratch(state)?.write(&load(state)?)
                    },
                ),
                "the grid has a sequential axis",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::WriteOnly, |state| {
                    sum(state, 64, 6)?;
                    state[3].slice_ranges(&half(0))?.write(&load(state)?.convert_element_type(DataType::BF16)?)?;
                    state[3].write(&state[0].context().full([256, 512], bf16::ZERO)?)
                }),
                "the store covers only a part of its window",
            ),
            (
                stream_definition(
                    parallel.clone(),
                    [DataType::BF16, DataType::F32]
                        .map(|data_type| output(data_type, 256, KernelParameterAccess::WriteOnly))
                        .to_vec(),
                    |state| {
                        sum(state, 64, 6)?;
                        let rounded = load(state)?.convert_element_type(DataType::BF16)?;
                        state[3].write(&rounded)?;
                        state[4].write(&rounded.convert_element_type(DataType::F32)?)
                    },
                ),
                "the product is stored in two windows",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    sum(state, 64, 6)?;
                    sum(state, 64, 6)
                }),
                "another loop runs before the preceding product is loaded",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| sum(state, 64, 6)),
                "the product is released before it is loaded",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let loops = state[0].context().for_loop(0..2, None, state[..3].to_vec(), |_, state| {
                        sum(&state, 64, 6)?;
                        Ok(state)
                    })?;
                    load(&loops).map(|_| ())
                }),
                "the product is not loaded in the same region",
            ),
            (
                definition(parallel.clone(), 256, KernelParameterAccess::WriteOnly, |state| {
                    sum(state, 64, 6)?;
                    state[3].write(&load(state)?.convert_element_type(DataType::BF16)?)?;
                    load(state).map(|_| ())
                }),
                "the load does not follow a product loop",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    sum(state, 64, 6)?;
                    scratch(state)?.write(&load(state)?)
                }),
                "only the store warps could run the operation",
            ),
            // The signals of a stream order no global memory, so nothing can read or update what a program writes.
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let context = state[0].context();
                    let zero = context.scalar::<i64>(0)?;
                    let value = context.tile_load(&state[3], [1, 1], &[zero.clone(), zero], None::<bf16>)?;
                    keep(&value.reshape([])?.convert_element_type(DataType::U32)?)?;
                    sum(state, 64, 6)
                }),
                "a tile load does not select a single element of a read-only parameter",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let previous = state[3].slice_ranges(&half(0))?.read()?;
                    state[0].context().scratch::<bf16>([256, 256], 16)?.write(&previous)?;
                    sum(state, 64, 6)
                }),
                "only the store warps could run the operation",
            ),
            (
                stream_definition(
                    parallel.clone(),
                    vec![output(DataType::F32, 256, KernelParameterAccess::ReadWrite)],
                    |state| {
                        let context = state[0].context();
                        let zero = context.scalar::<i64>(0)?;
                        let ones = context.full([256, 256], 1.0f32)?;
                        context.tile_atomic_accumulate(&state[3], [256, 256], &[zero.clone(), zero], &ones)?;
                        sum(state, 64, 6)
                    },
                ),
                "only the store warps could run the operation",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, negated),
                "the product is not written directly to global memory",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let zeros = state[0].context().full([256, 512], bf16::ZERO)?;
                    state[3].write(&zeros)?;
                    sum(state, 64, 6)
                }),
                "the stored value is not a product",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let context = state[0].context();
                    let [left, right] = [[256, 64], [64, 256]].map(|shape| context.full(shape, bf16::ZERO));
                    let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
                    let token =
                        context.bind(Extension(Tmem(product.into())), vec![], &[left?, right?, state[0].clone()])?;
                    for operation in [TmemOperation::Commit, TmemOperation::Wait] {
                        context.bind(Extension(Tmem(operation.into())), vec![], &token)?;
                    }
                    sum(state, 64, 6)
                }),
                "the operation runs outside of a product loop",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    keep(&state[0].context().iota::<u32>([4], 0)?.reduce_sum(&[0], None)?)?;
                    sum(state, 64, 6)
                }),
                "an array operation combines several elements",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let context = state[0].context();
                    let value = context.for_loop(0..2, None, vec![context.scalar::<u32>(0)?], |_, state| {
                        Ok(vec![state[0].add(&state[0])?])
                    })?;
                    keep(&value[0])?;
                    sum(state, 64, 6)
                }),
                "the loop updates a value besides its counter",
            ),
            (
                definition(parallel.clone(), 512, KernelParameterAccess::ReadWrite, |state| {
                    let context = state[0].context();
                    let value = context.while_loop(
                        2,
                        None,
                        vec![context.scalar::<u32>(0)?],
                        |context, state| state[0].equal(&context.scalar::<u32>(0)?),
                        |context, state| Ok(vec![state[0].add(&context.scalar::<u32>(1)?)?]),
                    )?;
                    keep(&value[0])?;
                    sum(state, 64, 6)
                }),
                "the range of the loop is not proven",
            ),
        ];

        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let reason = |definition: &KernelDefinition<GpuOperation>, options: &Options| {
            let plan = Plan::new(&definition.verify().unwrap(), &stream_target(0), options, &schedule);
            let Err(Error::Unsupported { reason, .. }) = plan.map_err(Error::into_cause) else { panic!("accepted") };
            reason
                .strip_prefix("blocks with 192 threads cannot separate their products and stores (")
                .and_then(|reason| reason.strip_suffix(")"))
                .unwrap_or(&reason)
                .to_owned()
        };

        let reasons = definitions.iter().map(|(definition, _)| reason(definition, &stream_options(2)));
        assert_eq!(reasons.collect::<Vec<_>>(), definitions.iter().map(|(_, expected)| *expected).collect::<Vec<_>>());

        // The rings of a stream share their slots, so all of them need the same tiles and the same number of stages.
        for (depth, iterations, expected) in
            [(128, 3, "the loops copy different tiles"), (64, 2, "the loops have different numbers of stages")]
        {
            let definition = definition(parallel.clone(), 256, KernelParameterAccess::WriteOnly, |state| {
                for (depth, iterations) in [(64, 6), (depth, iterations)] {
                    sum(state, depth, iterations)?;
                    state[3].write(&load(state)?.convert_element_type(DataType::BF16)?)?;
                }
                Ok(())
            });

            assert_eq!(reason(&definition, &stream_options(2)), expected);
        }

        // An explicit schedule can only select a dynamic grid.
        let accumulating = accumulating_loop([256, 256, 64], 5, |_, _| Ok(()));
        let tests = Schedule::ordinary(&LoopWork::new(&accumulating.verify().unwrap()).unwrap());
        let tests = stream_options(2).with_loop_schedule(tests.with_barrier_tests().unwrap());
        assert_eq!(reason(&accumulating, &tests), "the schedule assigns warps, prefetches, launches or registers");
    }

    #[test]
    fn test_lowering_product_stream() {
        // The issuing warps copy each of the two inputs and commit each product and each complete sum at one place.
        // The store warps load the 256 columns in slabs of 64. All other barriers of the block belong to these slabs.
        // With a dynamic grid, all three roles share the response to one request for a grid index.
        let names = [
            "gpu.barrier",
            "nvvm.cluster.arrive",
            "nvvm.cluster.arrive.relaxed",
            "nvvm.clusterlaunchcontrol.try.cancel",
            "nvvm.mbarrier.init",
            "nvvm.cp.async.bulk.tensor.shared.cluster.global",
            "nvvm.tcgen05.alloc",
            "nvvm.tcgen05.commit",
            "nvvm.tcgen05.ld",
            "llvm.nvvm.shfl.sync.idx.i32",
        ];
        for (blocks, requests) in [(1, 0), (1, 1), (2, 0), (2, 1)] {
            let definition = accumulating_loop([128 * blocks, 256, 64], 5, |_, _| Ok(()));
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
            let dynamic = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
            let choice = if requests == 1 { LoopSchedule::Explicit(dynamic) } else { LoopSchedule::Auto };
            let options = stream_options(blocks).with_loop_schedule(choice);
            let report = Compiler.report(&kernel, &stream_target(0), &options, &schedule);
            let applied = |value: String| KernelSetting::Applied(value);
            let bytes = 3 * (128 * 64 + 64 * 256 / blocks) * size_of::<bf16>() + 2 * 128 * 64 * size_of::<bf16>() + 48;
            let responses = (requests == 1).then(|| applied(format!("2 responses at byte {bytes}")));
            assert_eq!(report.settings().get("dynamic_grid"), responses.as_ref());
            let barriers = bytes + 32 * requests;
            assert_eq!(
                report.settings()["product_stream"],
                applied(format!("2 accumulators, 3 stages, completion barriers at byte {barriers}")),
            );

            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &stream_target(0), &options, &schedule).unwrap();
            let operations = operations(&module);
            let texts = operations.iter().map(|operation| {
                let attribute = match operation.name().as_str().unwrap() {
                    "llvm.call_intrinsic" => "intrin",
                    "llvm.inline_asm" => "asm_string",
                    name => return name.to_owned(),
                };
                operation.string_attribute(attribute).unwrap().string().as_str().unwrap().to_owned()
            });
            let texts = texts.collect::<Vec<_>>();
            let counts = names.map(|name| texts.iter().filter(|text| *text == name).count());
            assert_eq!(counts, [3, 0, if blocks == 1 { 0 } else { 3 }, requests, 14, 2, 1, 2, 4, 1]);

            // Both accumulators share one allocation, so the block gives up its permit before any role starts.
            let mut allocation = operations.iter().filter_map(|operation| {
                let name = operation.name().as_str().unwrap().strip_prefix("nvvm.tcgen05.")?.to_owned();
                matches!(name.as_str(), "alloc" | "relinquish_alloc_permit" | "commit").then_some(name)
            });

            assert_eq!([(); 3].map(|()| allocation.next().unwrap()), ["alloc", "relinquish_alloc_permit", "commit"]);

            // One worker that runs all programs of a static grid needs no further barrier, because the signals also
            // order the accesses of different programs.
            if requests == 0 {
                let single = schedule.with_persistent_workers(NonZeroUsize::MIN);
                let module = Compiler.module(&context, &kernel, &stream_target(0), &options, &single).unwrap();
                let _: [_; 3] = named_operations(&module, "gpu.barrier");
            }

            // List the steps that order memory, role by role. `before` and `after` are the fences for tensor memory,
            // `release` and `acquire` the halves of the fence around a request, and `fence` is the one
            // of `ClusterOrder::Shared`. `join` is a barrier of the store warps and `warp` one of an issuing warp.
            // The outermost branch selects the role. Each `>` stands for a further one, which only some of its threads,
            // blocks or iterations take. An unexpected intrinsic appears with its full name. Outside of the roles,
            // the first thread publishes the barriers that it has initialized to asynchronous operations. Two blocks
            // join before and after the allocation and before the release.
            let parents = |index: usize| {
                successors(operations[index].parent_operation().unwrap(), |parent| parent.parent_operation().unwrap())
                    .filter(|parent| parent.name().as_str() == Ok("scf.if"))
                    .collect::<Vec<_>>()
            };

            let arrival = if blocks == 1 {
                "llvm.nvvm.mbarrier.arrive.shared"
            } else {
                "llvm.nvvm.mbarrier.arrive.relaxed.scope.cluster.space.cluster"
            };

            let steps = operations.iter().zip(&texts).enumerate().filter_map(|(index, (operation, text))| {
                let step = match text.as_str() {
                    "nvvm.clusterlaunchcontrol.try.cancel" => "request",
                    "nvvm.cp.async.bulk.tensor.shared.cluster.global" => "copy",
                    "nvvm.elect.sync" => {
                        assert_eq!(integer_constant(operation.operand_value(0).unwrap()) as u32, u32::MAX);
                        "elect"
                    }
                    "nvvm.bar.warp.sync" => {
                        assert_eq!(integer_constant(operation.operand_value(0).unwrap()) as u32, u32::MAX);
                        "warp"
                    }
                    "nvvm.tcgen05.ld" => "load",
                    "nvvm.tcgen05.commit" => "commit",
                    "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta" => "wait",
                    "nvvm.tcgen05.fence" => {
                        let kind = operation.attribute("kind").unwrap().unwrap();
                        match kind.cast::<Tcgen05FenceKindAttributeRef>().unwrap().value().unwrap() {
                            Tcgen05FenceKind::Before => "before",
                            Tcgen05FenceKind::After => "after",
                        }
                    }
                    "llvm.nvvm.barrier.cta.sync.count" => "join",
                    "nvvm.fence.proxy" => "publish",
                    "llvm.nvvm.fence.release.sync_restrict.space.cta.scope.cluster" => "fence",
                    text if text == arrival => "arrive",
                    "llvm.nvvm.fence.proxy.async_generic.release.sync_restrict.space.cta.scope.cluster" => "release",
                    "llvm.nvvm.fence.proxy.async_generic.acquire.sync_restrict.space.cluster.scope.cluster" => {
                        "acquire"
                    }
                    text if text.contains("ld.shared.b128") => "read",
                    text if ["llvm.nvvm.fence.", "llvm.nvvm.mbarrier.", "nvvm.mbarrier.try_wait"]
                        .iter()
                        .any(|prefix| text.starts_with(prefix)) =>
                    {
                        text
                    }
                    _ => return None,
                };

                Some(format!("{}{step}", "> ".repeat(parents(index).len().saturating_sub(1))))
            });

            // With a dynamic grid, every thread of a role releases the response that it has read. Only one thread per
            // block then arrives. The order of an arrival at the first of two blocks comes from a separate fence. Only
            // that block requests indices for both.
            let arrive = if blocks == 1 { &["> arrive"][..] } else { &["> fence", "> arrive"] };
            let meet = if blocks == 1 { &[][..] } else { &["fence"] };
            let claim = if blocks == 1 { "> request" } else { "> > request" };
            let (request, issuer, store, reuse) = if requests == 1 {
                (
                    &["> wait", "> acquire", claim][..],
                    [&["wait", "read", "release", "warp", "elect"], arrive].concat(),
                    [&["wait", "read", "release", "join"], arrive].concat(),
                    &["> wait", "> wait"][..],
                )
            } else {
                Default::default()
            };

            // The product warp waits for stores only before it reuses an accumulator and at the end. A wait after its
            // commits would keep the next product from overlapping the stores of this one. From the third slab on, the
            // store warps also join before they overwrite a slot.
            let expected = [
                &["publish"][..],
                meet,
                meet,
                &["> wait", "elect", "> copy", "> copy"],
                &issuer,
                &["> wait"; 3],
                &["> wait", "after", "wait", "after", "elect", "elect", "> commit", "elect", "> commit"],
                &issuer,
                &["> wait"; 2],
                request,
                &["wait", "after"],
                &["load", "publish", "join", "load", "publish", "join"],
                &["load", "join", "publish", "join", "load", "join", "publish", "join"],
                &["before", "join"],
                arrive,
                &store,
                reuse,
                meet,
            ]
            .concat();
            assert_eq!(steps.collect::<Vec<_>>(), expected);

            // The barriers count the arrivals of the blocks in the launch.
            let inits = operations.iter().filter(|operation| operation.name().as_str() == Ok("nvvm.mbarrier.init"));
            assert_eq!(
                inits.map(|init| integer_constant(init.operand_value(1).unwrap()) as usize).collect::<Vec<_>>(),
                [&[1; 8][..], &[blocks; 2], &[1; 2], &[2 * blocks + 1; 2]].concat(),
            );

            // Evaluate the operands in the first thread of the first block after five iterations and four products,
            // in visit three and iteration two of a loop. Any other loaded value is the address of the allocation
            // in tensor memory, which starts at zero.
            let counters = operations.iter().filter(|operation| {
                let parent = operation.parent_operation().unwrap();
                operation.name().as_str() == Ok("llvm.alloca")
                    && parent.is_some_and(|parent| parent.name().as_str() == Ok("gpu.launch"))
            });
            let counters = counters.map(|counter| counter.result(0).unwrap().as_ref()).collect::<Vec<_>>();
            let mut values = Vec::new();
            for operation in &operations {
                match operation.name().as_str().unwrap() {
                    "llvm.load" => {
                        let pointer = operation.operand_value(0).unwrap();
                        let counter = counters.iter().position(|&counter| counter == pointer);
                        let value = counter.map_or(0, |counter| [5, 4][counter]);
                        values.push((operation.result(0).unwrap().as_ref(), value));
                    }
                    name @ ("gpu.launch" | "scf.for" | "scf.while") => {
                        let value = match name {
                            "gpu.launch" => 0,
                            "scf.for" => 2,
                            _ => 3,
                        };

                        for region in operation.regions() {
                            let block = region.unwrap().blocks().unwrap().next().unwrap().unwrap();
                            values.extend(block.arguments().map(|argument| (argument.unwrap().as_ref(), value)));
                        }

                        values.extend(operation.results().map(|result| (result.unwrap().as_ref(), value)));
                    }
                    _ => {}
                }
            }

            // Each wait uses the slot and the phase of the right use of a signal.
            let waits = operations.iter().zip(&texts).filter(|(_, text)| text.contains("try.wait.parity"));
            let waits =
                waits.map(|(wait, _)| [0, 1].map(|index| evaluate(wait.operand_value(index).unwrap(), values.clone())));
            let await_signal = |(signal, index): (Signal, usize)| {
                let slots = signal.slots(3);
                [barriers + 8 * (signal.offset(3) + index % slots), index / slots % 2]
            };

            let claimed = &[(Signal::Claimed, 3); 1][..requests];
            let consumed = [(Signal::Consumed, 1), (Signal::Consumed, 2)];
            let expected = [
                &[(Signal::Released, 4)],
                claimed,
                &[(Signal::Released, 2), (Signal::Released, 3), (Signal::Released, 4)],
                &[(Signal::Stored, 2), (Signal::Input, 7)],
                claimed,
                &[(Signal::Stored, 2), (Signal::Stored, 3)],
                &consumed[..requests],
                &[(Signal::Finished, 4)],
                claimed,
                &consumed[..2 * requests],
            ]
            .concat();
            assert_eq!(waits.collect::<Vec<_>>(), expected.into_iter().map(await_signal).collect::<Vec<_>>());

            // Every role adds the six iterations and the product to its counters, which start at zero.
            let stores = operations.iter().filter(|operation| {
                operation.name().as_str() == Ok("llvm.store") && counters.contains(&operation.operand_value(1).unwrap())
            });
            let stores =
                stores.map(|store| evaluate(store.operand_value(0).unwrap(), values.clone())).collect::<Vec<_>>();
            assert_eq!(stores, [0, 0, 11, 5, 11, 5, 11, 5]);

            // The store warps load the fourth product from the second accumulator.
            let loads = operations.iter().filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.ld"));
            let loads = loads.map(|load| evaluate(load.operand_value(0).unwrap(), values.clone())).collect::<Vec<_>>();
            assert_eq!(loads, [256, 320, 384, 448]);

            // Whole warps issue the copies in each block and the products in the first one.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let [rank, thread] = [0, 3].map(|index| body.argument(index).unwrap().as_ref());
            let threads = |condition, block| {
                (0..192)
                    .filter(|&index| evaluate(condition, vec![(rank, block), (thread, index)]) == 1)
                    .collect::<Vec<_>>()
            };

            let roles = [names[5], names[7], names[8]].map(|name| {
                let index = texts.iter().position(|text| text == name).unwrap();
                parents(index).pop().unwrap().operand_value(0).unwrap()
            });

            for block in 0..blocks {
                let products = if block == 0 { (128..160).collect() } else { vec![] };
                assert_eq!(
                    roles.map(|role| threads(role, block)),
                    [(160..192).collect(), products, (0..128).collect::<Vec<_>>()],
                );

                // One thread per role arrives. It is the first one of the store warps and an elected one elsewhere.
                for (index, _) in texts.iter().enumerate().filter(|(_, text)| *text == arrival) {
                    let condition = parents(index)[0].operand_value(0).unwrap();
                    if producer(condition).name().as_str() != Ok("nvvm.elect.sync") {
                        assert_eq!(threads(condition, block), [0]);
                    }
                }
            }

            // The roles of the two blocks only meet at signals while they run programs.
            for operation in
                operations.iter().filter(|operation| operation.name().as_str().unwrap().contains("cluster.arrive"))
            {
                let mut parent = operation.parent_operation().unwrap();
                while let Some(operation) = parent {
                    assert!(!matches!(operation.name().as_str(), Ok("scf.while" | "scf.for" | "scf.if")));
                    parent = operation.parent_operation().unwrap();
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_stream_synchronization_simulate() {
        for (blocks, stages) in [1, 2].into_iter().flat_map(|blocks| (1..=6).map(move |stages| (blocks, stages))) {
            for iterations in [&[1][..], &[4], &[16], &[7, 3], &[16, 16, 1]] {
                for dynamic in [false, true] {
                    let synchronization = synchronization([blocks, stages], iterations, dynamic);
                    assert_eq!(synchronization.simulate(), Ok(()), "{blocks} {stages} {iterations:?} {dynamic}");
                }
            }
        }
        assert_eq!(StreamSynchronization::new(1, 2).simulate(), Ok(()));
    }

    #[test]
    fn test_product_stream_can_share_ring() {
        assert!(!ProductStream::can_share_ring(11, 6, 1));
        assert!(ProductStream::can_share_ring(12, 6, 1));
        let limit = (u32::MAX as usize - 6) / 7;
        assert!(ProductStream::can_share_ring(limit, 6, 7));
        assert!(!ProductStream::can_share_ring(limit + 1, 6, 7));
    }

    #[test]
    fn test_stream_synchronization_check_crossing() {
        let entry = InstructionId::new(RegionId::new(0), 0);
        assert!(synchronization([2, 6], &[], false).check_crossing(entry, 6).is_err());
        let replay = synchronization([2, 6], &[64], false);
        assert_eq!(replay.check_crossing(entry, 6), Ok(()));

        // Copy seven needs the first release of the next product. Its issuer is waiting to join the same store
        // that the copy warp cannot yet reach.
        assert!(matches!(
            replay.check_crossing(entry, 7),
            Err(SynchronizationError::Barrier { reason: "requires every role of a product stream to finish", .. })
        ));
        assert!(synchronization([2, 6], &[5], false).check_crossing(entry, 6).is_err());
        assert!(synchronization([2, 6], &[16, 16], false).check_crossing(entry, 6).is_err());
    }

    #[test]
    fn test_stream_synchronization_simulate_missing_step() {
        // Accesses alone need no announcement, so only the other steps matter.
        let complete = synchronization([2, 3], &[4], true);
        let mut reasons = Vec::new();
        for (index, site) in complete.sites.iter().enumerate() {
            if matches!(site.action, StreamAction::Multiply | StreamAction::Load | StreamAction::Read) {
                continue;
            }

            let mut changed = synchronization([2, 3], &[4], true);
            changed.sites.remove(index);
            let reason = match changed.simulate() {
                Err(SynchronizationError::Barrier { reason, .. }) => reason.strip_prefix("requires ").unwrap(),
                result => {
                    assert_eq!(result, Ok(()));
                    "nothing"
                }
            };

            reasons.push(format!("{:?} {:?}: {reason}", site.role, site.action));
        }
        let arrivals = "a fixed number of arrivals in each phase of a product stream";
        let waits = "each phase of a product stream to outlast its waits";
        let signals = "a wait for every signal of a product stream";
        let accesses = "an order between conflicting accesses of a product stream";
        let fences = "a fence between the reads and the next write of a response";
        let elections = "an elected thread for each effect of an issuing warp";
        let joins = "a barrier between the reads of a response and their announcement";

        // A product and the commit that follows it could share one election, so the second one is not required.
        assert_eq!(
            reasons,
            [
                format!("CopyWarp Reclaim(Released): {waits}"),
                format!("CopyWarp Elect: {elections}"),
                format!("CopyWarp Copy {{ expected: 64, transferred: 64 }}: {arrivals}"),
                format!("CopyWarp Await(Claimed): {accesses}"),
                format!("CopyWarp Fence(Release): {fences}"),
                format!("CopyWarp Join: {joins}"),
                format!("CopyWarp Elect: {elections}"),
                format!("CopyWarp Arrive(Consumed): {arrivals}"),
                format!("CopyWarp Reclaim(Released): {signals}"),
                format!("CopyWarp Reclaim(Released): {signals}"),
                format!("CopyWarp Reclaim(Released): {signals}"),
                format!("ProductWarp Reclaim(Stored): {waits}"),
                format!("ProductWarp Await(Input): {signals}"),
                format!("ProductWarp Elect: {elections}"),
                "ProductWarp Elect: nothing".to_owned(),
                format!("ProductWarp Arrive(Released): {arrivals}"),
                format!("ProductWarp Elect: {elections}"),
                format!("ProductWarp Arrive(Finished): {arrivals}"),
                format!("ProductWarp Await(Claimed): {accesses}"),
                format!("ProductWarp Fence(Release): {fences}"),
                format!("ProductWarp Join: {joins}"),
                format!("ProductWarp Elect: {elections}"),
                format!("ProductWarp Arrive(Consumed): {arrivals}"),
                format!("ProductWarp Reclaim(Stored): {signals}"),
                format!("ProductWarp Reclaim(Stored): {signals}"),
                format!("StoreWarps Reclaim(Consumed): {signals}"),
                format!("StoreWarps Fence(Acquire): {fences}"),
                format!("StoreWarps Claim: {arrivals}"),
                format!("StoreWarps Await(Finished): {signals}"),
                format!("StoreWarps Join: {waits}"),
                format!("StoreWarps Arrive(Stored): {arrivals}"),
                format!("StoreWarps Await(Claimed): {accesses}"),
                format!("StoreWarps Fence(Release): {fences}"),
                format!("StoreWarps Join: {joins}"),
                format!("StoreWarps Arrive(Consumed): {arrivals}"),
                format!("StoreWarps Reclaim(Consumed): {signals}"),
                format!("StoreWarps Reclaim(Consumed): {signals}"),
            ],
        );
    }

    #[test]
    fn test_stream_synchronization_simulate_swapped_steps() {
        // The second election of the product warp may move, because its commit could also share the first one.
        let mut swaps = 0;
        let mut accepted = Vec::new();
        for index in 1..synchronization([2, 3], &[4], true).sites.len() {
            let mut changed = synchronization([2, 3], &[4], true);
            let [left, right] =
                [index - 1, index].map(|index| (changed.sites[index].role, changed.sites[index].section));
            if left == right {
                changed.sites.swap(index - 1, index);
                if changed.simulate().is_ok() {
                    accepted.push([index, index - 1].map(|index| changed.sites[index].action));
                }

                swaps += 1;
            }
        }

        let released = StreamAction::Arrive(Signal::Released);
        assert_eq!(accepted, [[StreamAction::Multiply, StreamAction::Elect], [StreamAction::Elect, released]]);
        assert_eq!(swaps, 25);
    }

    #[test]
    fn test_stream_synchronization_simulate_transaction() {
        for (expected, transferred) in [(64, 48), (24, 24), (1 << 20, 1 << 20)] {
            let mut synchronization = synchronization([2, 3], &[4], false);
            let copy = synchronization.sites.iter_mut().find(|site| matches!(site.action, StreamAction::Copy { .. }));
            copy.unwrap().action = StreamAction::Copy { expected, transferred };
            assert_eq!(
                synchronization.simulate(),
                Err(SynchronizationError::Copy {
                    instruction: InstructionId::new(RegionId::new(0), 0),
                    reason: "requires matching aligned transaction bytes",
                }),
            );
        }
    }
}
