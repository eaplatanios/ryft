//! Transaction barriers, which the hardware calls `mbarrier` and [`TransactionBarrier`] describes.

use std::panic::Location;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::{
    AddressBase, Effect, InputKind, InstructionFamily, Operand, Operation, Symbol, Variation,
};
use crate::kernels::ptx::transactions::{
    BarrierBlocks, BarrierReference, BarrierSelection, MAXIMUM_TRANSACTION_COUNT, TransactionEffect,
};
use crate::kernels::ptx::types::{AddressSpace, ClusterShared, RegisterClass, Shared};
use crate::kernels::ptx::values::{AnyValue, Carried, IntoValue, Pointer, Value};

/// Longest time in nanoseconds for which the hardware may suspend a waiting thread before the test of a barrier fails.
const SUSPEND_NANOSECONDS: u32 = 10_000_000;

/// Operation on a transaction barrier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TransactionBarrierOperation {
    /// Start of the first generation with the number of arrivals that each generation needs.
    Initialize(u32),

    /// Publication of initialized barriers to the asynchronous hardware and to the other blocks of the cluster.
    InitializationFence,

    /// Arrival of the executing thread, which can add bytes that the generation has to wait for.
    Arrive {
        /// Barrier that receives the arrival.
        barrier: BarrierReference,

        /// Number of bytes, or [`None`] if the arrival adds none.
        bytes: Option<u32>,

        /// Whether the author accepts that nothing orders earlier accesses to tensor memory before the arrival.
        unfenced: bool,
    },

    /// Test whether the generation whose parity the last input names has completed.
    TryWait(BarrierReference),

    /// Slot and parity of the next generation in a ring with the given number of slots. A ring with one slot has only a
    /// parity.
    Advance(u32),
}

impl InstructionFamily for TransactionBarrierOperation {
    fn inputs(&self) -> Vec<InputKind> {
        let value = InputKind::Value(RegisterClass::Bits32);
        match self {
            Self::Initialize(_) => vec![InputKind::Memory(AddressSpace::Shared)],
            Self::Arrive { barrier, .. } => barrier.inputs(),
            Self::TryWait(barrier) => barrier.inputs().into_iter().chain([value]).collect(),
            Self::InitializationFence => vec![],
            Self::Advance(1) => vec![value],
            Self::Advance(_) => vec![value; 2],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Initialize(_) | Self::InitializationFence | Self::Arrive { .. } => vec![],
            Self::TryWait(_) => vec![RegisterClass::Predicate],
            Self::Advance(1) => vec![RegisterClass::Bits32],
            Self::Advance(_) => vec![RegisterClass::Bits32, RegisterClass::Bits32, RegisterClass::Predicate],
        }
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            Self::Arrive { bytes: Some(bytes), .. } if !(1..=MAXIMUM_TRANSACTION_COUNT).contains(bytes) => {
                Err(format!("an arrival can expect between 1 and {MAXIMUM_TRANSACTION_COUNT} bytes, got {bytes}"))
            }
            _ => Ok(()),
        }
    }

    fn effects(&self) -> Vec<Effect> {
        let effect = match self {
            Self::Initialize(_) | Self::InitializationFence => {
                // The builder checks when a program initializes its barriers.
                return vec![Effect::Fence];
            }
            Self::Arrive { barrier, bytes, .. } => {
                TransactionEffect::Arrive { barrier: *barrier, bytes: bytes.unwrap_or_default() }
            }
            Self::TryWait(barrier) => TransactionEffect::TryWait(*barrier),
            Self::Advance(_) => return vec![],
        };

        vec![Effect::Transaction(effect), Effect::Fence]
    }

    fn variation(&self, inputs: &[Variation]) -> Variation {
        let variation = inputs.iter().copied().max().unwrap_or(Variation::Block);
        match self {
            Self::TryWait(_) => {
                // Whether a generation has completed depends on when a warp asks.
                variation.max(Variation::Warp)
            }
            _ => variation,
        }
    }

    fn is_multiline(&self) -> bool {
        matches!(self, Self::Advance(slots) if *slots > 1)
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::Initialize(_) => "mbarrier.init.shared.b64".to_string(),
            Self::InitializationFence => "fence.mbarrier_init.release.cluster".to_string(),
            Self::Arrive { barrier, bytes, .. } => {
                let expectation = if bytes.is_some() { ".expect_tx" } else { "" };
                format!("mbarrier.arrive{}.{}.b64", expectation, barrier.space().name())
            }
            Self::TryWait(_) => "mbarrier.try_wait.parity.shared.b64".to_string(),
            Self::Advance(_) => "xor.b32".to_string(),
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        match self {
            Self::Initialize(count) => format!("{} {}, {}", mnemonic, inputs[0], count),
            Self::InitializationFence => mnemonic,
            Self::Arrive { bytes, .. } => format!("{} _, {}, {}", mnemonic, inputs[0], bytes.unwrap_or(1)),
            Self::TryWait(_) => {
                format!(
                    "{} {}, {}, {}, {}",
                    mnemonic,
                    outputs[0],
                    inputs[0],
                    inputs[inputs.len() - 1],
                    SUSPEND_NANOSECONDS,
                )
            }
            Self::Advance(1) => format!("{} {}, {}, 1", mnemonic, outputs[0], inputs[0]),
            Self::Advance(slots) => {
                // The parity changes when the slot returns to the start of the ring.
                let [slot, phase, wraps] = outputs else { unreachable!("a ring defines three registers") };
                [
                    format!("add.u32 {}, {}, 1", slot, inputs[0]),
                    format!("setp.eq.u32 {wraps}, {slot}, {slots}"),
                    format!("selp.b32 {slot}, 0, {slot}, {wraps}"),
                    format!("{} {}, {}, 1", mnemonic, phase, inputs[1]),
                    format!("selp.b32 {}, {}, {}, {}", phase, phase, inputs[1], wraps),
                ]
                .join(";\n")
            }
        }
    }
}

/// Position of one role in the endless sequence of generations of a ring with `SLOTS` transaction barriers.
///
/// Generation `i` uses slot `i % SLOTS`. A cursor holds that slot and the parity of `i / SLOTS`, which the hardware
/// calls the phase. For a ring with three slots:
///
/// ```text
/// generation   0  1  2  3  4  5  6
/// slot         0  1  2  0  1  2  0
/// phase        0  0  0  1  1  1  0
/// ```
///
/// Waiting returns the cursor of the next generation. Loops carry cursors in their state.
///
/// Several barriers can share a cursor if a role waits for them in the same order (e.g., one barrier for each half of
/// a tile). Each role needs its own cursor for each direction in which it waits.
#[derive(Copy, Clone, Debug)]
pub struct Cursor<'k, const SLOTS: usize = 1> {
    /// Slot of the generation.
    slot: Value<'k, u32>,

    /// Parity of the number of completed turns around the ring.
    phase: Value<'k, u32>,
}

impl<'k, const SLOTS: usize> Cursor<'k, SLOTS> {
    /// Creates a cursor at the first generation. A wait blocks until that generation completes, which suits consumers.
    pub fn new(kernel: KernelBuilder<'k>) -> Self {
        Self { slot: kernel.value(0), phase: kernel.value(0) }
    }

    /// Creates a cursor one turn before the first generation. The first wait for each slot returns at once because
    /// nobody has used the slot yet. This suits producers that wait for released slots.
    pub fn released(kernel: KernelBuilder<'k>) -> Self {
        Self { slot: kernel.value(0), phase: kernel.value(1) }
    }

    /// Returns the slot of the generation, which is less than `SLOTS`.
    pub fn slot(self) -> Value<'k, u32> {
        self.slot
    }

    /// Returns the cursor of the next generation. [`TransactionBarriers::wait`] already does so.
    #[must_use]
    #[track_caller]
    pub fn next(self) -> Self {
        let kernel = self.slot.kernel();
        let operation = Operation::TransactionBarrier(TransactionBarrierOperation::Advance(SLOTS as u32));
        let value = |register| Value::from_operand(kernel, Operand::Register(register));
        if SLOTS == 1 {
            return Self {
                slot: self.slot,
                phase: value(kernel.record_register(operation, vec![self.phase.operand()])),
            };
        }
        let outputs = kernel.record(operation, vec![self.slot.operand(), self.phase.operand()]);
        Self { slot: value(outputs[0]), phase: value(outputs[1]) }
    }
}

impl<'k, const SLOTS: usize> Carried<'k> for Cursor<'k, SLOTS> {
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        // The only slot of a single barrier is known while tracing.
        let slot = if SLOTS == 1 { self.slot } else { self.slot.map_values(map) };
        Self { slot, phase: self.phase.map_values(map) }
    }
}

/// Barrier in the shared memory of a block that counts arrivals of threads and bytes of asynchronous copies. Create it
/// with [`KernelBuilder::transaction_barrier`].
///
/// The barrier counts _generations_. A generation completes once the declared number of arrivals and all expected
/// bytes have come in, and then the next one begins at once. Threads can arrive without waiting and wait without
/// arriving, so one warp can load tile `i + 1` while others still compute with tile `i`.
///
/// A waiting thread names only the parity of a generation. The barrier must therefore never be two generations ahead
/// of a thread that still has to wait. Two barriers that take turns guarantee it. The producer arrives at the first
/// one once a tile is ready, and the consumers arrive at the second one once they have finished with it.
///
/// ```text
///   producer                      `full`       `empty`                       consumer
///      │                                          │                              │
///      ├──── wait for the free slot ◀─────────────┤                              │
///      ├──── fill the slot                        │                              │
///      ├──── arrive ────────────────▶│            │                              │
///      │                             ├────────────┼───────────── wait ──────────▶┤
///      │                             │            │                              ├──── read the slot
///      │                             │            │◀──────────── arrive ─────────┤
/// ```
///
/// [`Self::with_release`] declares such a pair, and the verifier then checks that every loop keeps the order.
/// A [`Cursor`] follows the generations on behalf of one role.
///
/// # Checks
///
/// The verifier follows every warp of every block in a cluster through one iteration of each loop.
///
/// | Rule                                                      | How It Is Checked                                  |
/// | --------------------------------------------------------- | -------------------------------------------------- |
/// | All barriers are initialized once, before the first use.  | while recording                                    |
/// | No declaration follows the initialization.                | while recording                                    |
/// | The arrivals of all warps add up to the declared number.  | counts threads, not repetitions by the same warp   |
/// | Somebody arrives at each barrier for which a warp waits.  | exactly                                            |
/// | Some role waits for each barrier at which threads arrive. | not whether all roles that depend on it do so      |
/// | Expected bytes equal transferred bytes.                   | in total, with one iteration of each loop          |
/// | A loop with waits advances its [`Cursor`].                | by registers                                       |
/// | No cursor waits twice.                                    | by registers                                       |
/// | First waits do not block each other.                      | unconditional waits with a constructed [`Cursor`]  |
/// | First waits do not return early.                          | likewise, and only for barriers with a release     |
/// | Producers wait for a release before a refill.             | numbers per loop                                   |
/// | Consumers release each generation.                        | numbers per loop                                   |
/// | A barrier that is used repeatedly has a release.          | unless [`Self::assume_ordered`] promises the order |
/// | Ranks and masks name blocks of the cluster.               | if they follow from constants and the block rank   |
///
/// The author ensures the rest.
///
///   - The roles and blocks that use a barrier execute the same number of generations and wait in an order that lets
///     each of them continue. Conditions that only the device knows, exits of loops and the early end of a role must
///     not break this.
///   - The first wait of a role starts with the constructor of [`Cursor`] that matches the state of the barrier, also
///     if only some paths have it.
///   - Every role waits for the barrier that announces what it uses. An arrival and its copies use the slot for which
///     the role has waited.
///   - A role releases every generation, not only under a condition, and only behind its last use of the slot.
///     The producer waits for the release before it fills the slot, not behind the arrival. A role that waits for a
///     release without producing must not fall behind, because it would miss a generation.
///   - A block does not end before it has received all arrivals and copies from the other blocks of its cluster.
///
/// The verifier rejects two kinds of valid programs.
///
///   - An arrival expects the bytes of all copies in a loop. Record the copies with a host loop instead.
///   - A role skips the first generation on purpose and starts at the second one with [`Cursor::released`].
///     Promise the order with [`Self::assume_ordered`]. A role that starts with the state from before a loop needs no
///     promise if the producer waits for the release of that state before it first arrives.
#[derive(Copy, Clone, Debug)]
pub struct TransactionBarrier<'k> {
    /// Builder that records the operations.
    kernel: KernelBuilder<'k>,

    /// Position of the declaration in the order of creation.
    index: u32,

    /// Address in the shared memory of the executing block.
    pointer: Pointer<'k, Shared, u64>,

    /// Slot in the ring that contains the barrier.
    slot: Value<'k, u32>,

    /// Address and rank of another block of the cluster, if the handle names the barrier of that block.
    remote: Option<(Pointer<'k, ClusterShared, u64>, Value<'k, u32>)>,
}

impl<'k> TransactionBarrier<'k> {
    /// Declares that threads that waited for a generation of this barrier arrive at `release` once they have finished
    /// with its data, and that producers wait for `release` before they arrive here again. A barrier can have several
    /// releases, such as one for each half of a result, and several barriers can share a release.
    ///
    /// The verifier checks that every loop with waits for this barrier also arrives at a release, and that a role that
    /// fills the slots waits for the releases. That role can start with [`Cursor::released`], or skip the wait before
    /// its first generation.
    #[track_caller]
    pub fn with_release(self, release: Self) -> Self {
        self.kernel
            .update_transaction_barriers(|barriers| barriers.declare_release(self.index, release.index));
        self
    }

    /// Promises that no generation completes before the threads that wait for the previous one have observed it.
    ///
    /// Use this function for a barrier whose order follows from a longer chain of barriers, which
    /// [`Self::with_release`] cannot describe. The verifier still checks its initialization, arrivals, cursors and
    /// bytes. If the promise is wrong, a wait can miss a generation and block forever or continue too early.
    pub fn assume_ordered(self) -> Self {
        self.kernel.update_transaction_barriers(|barriers| {
            barriers.assume_ordered(self.index);
            Ok(())
        });

        self
    }

    /// Returns the same barrier in the block with the given rank in the cluster. Threads can arrive there and copies
    /// can signal it, but only its own block can wait for it.
    ///
    /// The other block must not end before it has received everything, because its shared memory ends with it and the
    /// kernel then fails. The verifier does not check this. Let that block wait for the last arrival.
    #[track_caller]
    pub fn in_cluster_block(self, rank: impl IntoValue<'k, u32>) -> Self {
        let rank = rank.into_value(self.kernel);
        Self { remote: Some((self.pointer.in_cluster_block(rank), rank)), ..self }
    }

    /// Arrives with every executing thread. Use [`KernelBuilder::when`] with [`KernelBuilder::elect`] to arrive once
    /// for the warp. Threads of the same block that wait for the generation see earlier writes of the arriving thread.
    ///
    /// An arrival in another block can overtake earlier ordinary writes. If the waiting threads read such data, call
    /// [`KernelBuilder::fence`] with [`MemoryOrder::Release`](crate::kernels::ptx::MemoryOrder::Release) and
    /// [`MemoryScope::Cluster`](crate::kernels::ptx::MemoryScope::Cluster) before the arrival. If the data is in
    /// global memory, the waiting threads also need a fence with
    /// [`MemoryOrder::Acquire`](crate::kernels::ptx::MemoryOrder::Acquire) and the same scope behind their wait,
    /// because the cache of their block can still hold old values.
    #[track_caller]
    pub fn arrive(self) {
        let (barrier, inputs) = self.reference(0);
        self.record(TransactionBarrierOperation::Arrive { barrier, bytes: None, unfenced: false }, inputs);
    }

    /// Arrives like [`Self::arrive`], but without the fence that PTX asks for between finished loads and stores of
    /// tensor memory and an arrival. A role behind the barrier then has no guarantee that it sees them finished.
    ///
    /// Start with [`Self::arrive`] and [`KernelBuilder::tensor_fence`]. Use this function only if a measurement shows
    /// that the fence costs too much, or if no access depends on the arrival. Write the reason and the evidence next
    /// to the call, because tests cannot show that the order holds.
    ///
    /// The verifier still asks for the wait for loads and stores whose columns a role behind the barrier uses. It does
    /// not ask for the [`KernelBuilder::warp_barrier`] in front of the arrival of an elected thread, although that
    /// thread needs it to know that the others have finished. Later arrivals need their fence as usual.
    #[track_caller]
    pub fn arrive_unfenced(self) {
        let (barrier, inputs) = self.reference(0);
        self.record(TransactionBarrierOperation::Arrive { barrier, bytes: None, unfenced: true }, inputs);
    }

    /// Arrives and makes the generation wait for `bytes` bytes of asynchronous copies. The copies can start before or
    /// after this call.
    #[track_caller]
    pub fn arrive_expecting(self, bytes: u32) {
        let (barrier, inputs) = self.reference(0);
        self.record(TransactionBarrierOperation::Arrive { barrier, bytes: Some(bytes), unfenced: false }, inputs);
    }

    /// Waits until the generation of `cursor` has completed and returns the cursor of the next generation. Either the
    /// whole warp or a single thread waits.
    #[must_use = "the next wait needs the returned cursor"]
    #[track_caller]
    pub fn wait(self, cursor: Cursor<'k>) -> Cursor<'k> {
        self.wait_for_phase(cursor.phase);
        cursor.next()
    }

    /// Describes this barrier to the verifier and returns the operands that an instruction needs for it. They start at
    /// `position` among the inputs of the instruction, and the first one is the memory operand to print.
    #[track_caller]
    pub(super) fn reference(self, position: usize) -> (BarrierReference, Vec<Operand>) {
        self.kernel.update_transaction_barriers(|barriers| barriers.validate_use());
        let (blocks, memory, rank) = match self.remote {
            Some((pointer, rank)) => (BarrierBlocks::Rank, pointer.memory("mbarrier", 8, 8), Some(rank.operand())),
            None => (BarrierBlocks::Own, self.pointer.memory("mbarrier", 8, 8), None),
        };

        let inputs = [memory, self.slot.operand()].into_iter().chain(rank).collect();
        (BarrierReference::new(self.index, position, blocks), inputs)
    }

    /// Like [`Self::reference`], but describes the barriers at the same address in all blocks whose bits are set in
    /// `mask`, which is a 16-bit value and becomes the last operand.
    #[track_caller]
    pub(super) fn multicast_reference(self, position: usize, mask: Operand) -> (BarrierReference, Vec<Operand>) {
        self.require_own_block("multicast");
        let (_, mut inputs) = self.reference(position);
        inputs.push(mask);
        (BarrierReference::new(self.index, position, BarrierBlocks::Mask), inputs)
    }

    /// Like [`Self::reference`], but describes the barriers at the same address in all blocks of the cluster.
    #[track_caller]
    pub(super) fn cluster_reference(self, position: usize) -> (BarrierReference, Vec<Operand>) {
        self.require_own_block("multicast");
        let (_, inputs) = self.reference(position);
        (BarrierReference::new(self.index, position, BarrierBlocks::All), inputs)
    }

    /// Returns whether this handle names the barrier of another block.
    pub(crate) fn is_remote(self) -> bool {
        self.remote.is_some()
    }

    /// Checks that the handle names the barrier of the executing block, as `instruction` needs it.
    #[track_caller]
    pub(super) fn require_own_block(self, instruction: &str) {
        if self.is_remote() {
            let message = "this instruction needs the transaction barrier of the executing block, so use the handle \
                           without `in_cluster_block`";
            self.kernel.fail(instruction, message.to_string());
        }
    }

    /// Waits for the generation with the given parity.
    #[track_caller]
    fn wait_for_phase(self, phase: Value<'k, u32>) {
        self.require_own_block("mbarrier.try_wait");
        let (reference, mut inputs) = self.reference(0);
        inputs.push(phase.operand());
        let operation = Operation::TransactionBarrier(TransactionBarrierOperation::TryWait(reference));
        self.kernel.repeat_until(operation, inputs);
    }

    /// Records an operation without results.
    #[track_caller]
    fn record(self, operation: TransactionBarrierOperation, inputs: Vec<Operand>) {
        self.kernel.record(Operation::TransactionBarrier(operation), inputs);
    }
}

/// `SLOTS` transaction barriers with the same number of arrivals. Create them with
/// [`KernelBuilder::transaction_barriers`].
///
/// Use them in one of two ways. As a ring, successive generations take the barriers in turn, and a [`Cursor`] selects
/// the current one with [`Self::slot`] and [`Self::wait`]. As separate barriers, each one has its own generations, and
/// [`Self::at`] selects one by an index that is fixed for the warp (e.g., the stage of a computation).
#[derive(Copy, Clone, Debug)]
pub struct TransactionBarriers<'k, const SLOTS: usize> {
    /// Barrier of slot 0.
    first: TransactionBarrier<'k>,
}

impl<'k, const SLOTS: usize> TransactionBarriers<'k, SLOTS> {
    /// Declares the barriers at which consumers release the generations of the barriers with the same index.
    /// See [`TransactionBarrier::with_release`].
    #[track_caller]
    pub fn with_release(self, release: Self) -> Self {
        Self { first: self.first.with_release(release.first) }
    }

    /// Promises that no barrier is overtaken. See [`TransactionBarrier::assume_ordered`].
    pub fn assume_ordered(self) -> Self {
        Self { first: self.first.assume_ordered() }
    }

    /// Returns the barrier for the generation of `cursor` in the ring.
    #[track_caller]
    pub fn slot(self, cursor: Cursor<'k, SLOTS>) -> TransactionBarrier<'k> {
        self.select(cursor.slot, BarrierSelection::Rotating)
    }

    /// Returns the separate barrier at `index`, which must be a constant or follow from
    /// [`SpecialRegister::WarpIndex`]. Each barrier needs its own [`Cursor`] with one slot.
    #[track_caller]
    pub fn at(self, index: impl IntoValue<'k, u32>) -> TransactionBarrier<'k> {
        self.select(index.into_value(self.first.kernel), BarrierSelection::Separate)
    }

    /// Waits until the generation of `cursor` has completed and returns the cursor of the next generation. Either the
    /// whole warp or a single thread waits.
    #[must_use = "the next wait needs the returned cursor"]
    #[track_caller]
    pub fn wait(self, cursor: Cursor<'k, SLOTS>) -> Cursor<'k, SLOTS> {
        self.slot(cursor).wait_for_phase(cursor.phase);
        cursor.next()
    }

    /// Returns the barrier at `slot`.
    #[track_caller]
    fn select(self, slot: Value<'k, u32>, selection: BarrierSelection) -> TransactionBarrier<'k> {
        self.first
            .kernel
            .update_transaction_barriers(|barriers| barriers.select(self.first.index, selection));
        TransactionBarrier { pointer: self.first.pointer.offset(slot), slot, ..self.first }
    }
}

impl<'k> KernelBuilder<'k> {
    /// Reserves a transaction barrier whose generations complete after `arrivals` arrivals.
    ///
    /// Derive the number from the layout (e.g., one for each warp of a role, or 32 if all threads arrive).
    /// The verifier compares it with the threads that actually arrive, including those of other blocks. Initialize the
    /// barrier with [`Self::initialize_transaction_barriers`] before its first use.
    #[track_caller]
    pub fn transaction_barrier(self, arrivals: u32) -> TransactionBarrier<'k> {
        self.transaction_barriers::<1>(arrivals).first
    }

    /// Reserves `SLOTS` transaction barriers whose generations complete after `arrivals` arrivals.
    #[track_caller]
    pub fn transaction_barriers<const SLOTS: usize>(self, arrivals: u32) -> TransactionBarriers<'k, SLOTS> {
        const { assert!(SLOTS > 0, "an array needs at least one barrier") };
        if !(1..=MAXIMUM_TRANSACTION_COUNT).contains(&arrivals) {
            let message =
                format!("a generation needs between 1 and {MAXIMUM_TRANSACTION_COUNT} arrivals, got {arrivals}");
            self.fail("transaction_barrier", message);
        }

        let pointer = self.shared::<u64>(SLOTS as u32, 8);
        let location = Location::caller();
        let index = self.update_transaction_barriers(|barriers| barriers.declare(SLOTS as u32, arrivals, location));
        TransactionBarriers {
            first: TransactionBarrier { kernel: self, index, pointer, slot: self.value(0), remote: None },
        }
    }

    /// Initializes all transaction barriers and waits until all warps can use them.
    ///
    /// Call this function once, after the last declaration, outside of branches and before the warps divide into roles.
    /// One thread writes the barriers, and in a cluster of several blocks the function also waits for the other blocks.
    #[track_caller]
    pub fn initialize_transaction_barriers(self) {
        if self.is_nested() {
            let message = "all warps initialize the transaction barriers together, so call \
                           `initialize_transaction_barriers` outside of branches and roles";
            self.fail("transaction_barrier", message.to_string());
        }

        let barriers = self.update_transaction_barriers(|barriers| barriers.initialize());
        self.when(self.special(SpecialRegister::ThreadIndex).equal(0), || {
            for (arrivals, offset) in barriers {
                let base = AddressBase::Symbol(Symbol::SharedMemory);
                let pointer = Pointer::<Shared, u64>::from_allocation(self, base, offset, 8, 8);
                let operation = Operation::TransactionBarrier(TransactionBarrierOperation::Initialize(arrivals));
                self.record(operation, vec![pointer.memory("mbarrier.init", 8, 8)]);
            }
        });

        // Asynchronous hardware and other blocks must not see a barrier before its initialization.
        self.record(Operation::TransactionBarrier(TransactionBarrierOperation::InitializationFence), vec![]);
        if self.blocks_per_cluster() > 1 {
            self.arrive_at_cluster_barrier();
            self.wait_for_cluster_barrier();
        } else {
            self.block_barrier().join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::CudaKernelArgument;
    use crate::kernels::ptx::instructions::registers::Axis;
    use crate::kernels::ptx::instructions::{MemoryOrder, MemoryScope};
    use crate::kernels::ptx::tests::{Device, delay, instructions, program_instructions, trace_error};
    use crate::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};

    use super::*;

    /// Odd number that spreads consecutive numbers over all 32-bit values.
    const SCRAMBLE: u32 = 0x9e37_79b1;

    /// Number of rounds in [`message_program`].
    const MESSAGES: u32 = 5_000;

    /// Roles of [`ring_program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Warp that fills the slots.
        Fill,

        /// Warps that read the slots.
        Read,
    }

    /// Returns a program in which one warp writes 32 increasing numbers per round into a ring. Each thread of two
    /// other warps combines the numbers at its position in the order of the rounds. Every warp takes a different time
    /// for each round.
    fn ring_program<const SLOTS: usize>() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("ring");
        let output = signature.pointer::<u32>("output", 4);
        let rounds = signature.scalar::<u32>("rounds");
        let layout = WarpLayout::new().with_role(0..1, Role::Fill).with_role(1..3, Role::Read);
        Program::trace(&signature, &layout, |k| {
            let (output, rounds) = (k.parameter(output), k.parameter(rounds));
            let buffer = k.shared::<u32>(SLOTS as u32 * 32, 16);
            let empty = k.transaction_barriers::<SLOTS>(64);
            let full = k.transaction_barriers::<SLOTS>(32).with_release(empty);
            k.initialize_transaction_barriers();

            k.on(Role::Fill, || {
                let thread = k.special(SpecialRegister::WarpThreadIndex);
                k.repeat((k.value(0u32), Cursor::released(k)), |iteration, (round, free)| {
                    iteration.exit_when(round.equal(rounds), (round, free));
                    let next = empty.wait(free);
                    delay(k, (round * SCRAMBLE) >> 21);
                    buffer.offset(free.slot() * 32 + thread).store(round * 32 + thread);
                    full.slot(free).arrive();
                    (round + 1, next)
                });
            });

            k.on(Role::Read, || {
                let thread = k.special(SpecialRegister::ThreadIndex) - 32;
                let state = (k.value(0u32), k.value(0u32), Cursor::new(k));
                let (_, sum, _) = k.repeat(state, |iteration, (round, sum, ready)| {
                    iteration.exit_when(round.equal(rounds), (round, sum, ready));
                    let next = full.wait(ready);
                    delay(k, ((round + (thread & 32)) * SCRAMBLE) >> 21);
                    let value = buffer.offset(ready.slot() * 32 + (thread & 31)).load();
                    empty.slot(ready).arrive();
                    (round + 1, sum * 3 + value, next)
                });
                output.offset(thread).store(sum);
            });

            Ok(())
        })
    }

    /// Memory through which [`message_program`] passes numbers between the blocks of a pair.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum MessageMemory {
        /// Shared memory of the block that writes.
        Writer,

        /// Shared memory of the block that reads.
        Reader,

        /// Global memory.
        Global,
    }

    /// Returns a program in which the first block of a pair writes numbers and the second one reads them after an
    /// arrival. Each thread counts the old numbers that it reads. The blocks execute the fences that the documentation
    /// of [`TransactionBarrier::arrive`] asks for.
    fn message_program(memory: MessageMemory) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("messages");
        let [data, errors] = ["data", "errors"].map(|name| signature.pointer::<u32>(name, 4));
        Program::trace(&signature, &WarpLayout::uniform(1).with_blocks_per_cluster(2), |k| {
            let buffer = k.shared::<u32>(1024, 16);
            let read = k.transaction_barrier(32);
            let written = k.transaction_barrier(32).with_release(read);
            k.initialize_transaction_barriers();

            let thread = k.special(SpecialRegister::WarpThreadIndex);
            let rank = k.special(SpecialRegister::ClusterBlockRank);
            let cluster = k.special(SpecialRegister::ClusterIndex(Axis::X));
            let data = k.parameter(data).offset(cluster * 1024);
            let positions = from_fn::<_, 32, _>(|index| thread + index as u32 * 32);

            k.when(rank.equal(0), || {
                k.repeat((k.value(1u32), Cursor::new(k)), |iteration, (round, cursor)| {
                    for position in positions {
                        match memory {
                            MessageMemory::Writer => buffer.offset(position).store(round),
                            MessageMemory::Reader => buffer.in_cluster_block(1).offset(position).store(round),
                            MessageMemory::Global => data.offset(position).store(round),
                        }
                    }
                    if memory != MessageMemory::Writer {
                        k.fence(MemoryOrder::Release, MemoryScope::Cluster);
                    }
                    written.in_cluster_block(1).arrive();

                    let state = (round + 1, read.wait(cursor));
                    iteration.exit_when(round.equal(MESSAGES), state);
                    state
                });
            });

            k.when(rank.equal(1), || {
                let load = |position| match memory {
                    MessageMemory::Writer => buffer.in_cluster_block(0).offset(position).load(),
                    MessageMemory::Reader => buffer.offset(position).load(),
                    MessageMemory::Global => data.offset(position).load(),
                };
                let state = (k.value(1u32), Cursor::new(k), k.value(0u32), k.value(0u32));
                let (_, _, count, _) = k.repeat(state, |iteration, (round, cursor, count, old)| {
                    // These loads bring the numbers of the previous round into the cache.
                    let old = positions.into_iter().fold(old, |old, position| old ^ load(position));
                    let cursor = written.wait(cursor);
                    if memory == MessageMemory::Global {
                        k.fence(MemoryOrder::Acquire, MemoryScope::Cluster);
                    }
                    let count = positions
                        .into_iter()
                        .fold(count, |count, position| count + load(position).not_equal(round).select(1u32, 0));
                    read.in_cluster_block(0).arrive();

                    let state = (round + 1, cursor, count, old);
                    iteration.exit_when(round.equal(MESSAGES), state);
                    state
                });
                k.parameter(errors).offset(cluster * 32 + thread).store(count);
            });

            // The memory of a block must outlive the accesses of the other one.
            k.arrive_at_cluster_barrier();
            k.wait_for_cluster_barrier();
            Ok(())
        })
    }

    /// Returns a program in which each pair of warps exchanges values twice through its own transaction barrier.
    fn stage_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("stages");
        let output = signature.pointer::<u32>("output", 4);
        Program::trace(&signature, &WarpLayout::uniform(4), |k| {
            let buffer = k.shared::<u32>(256, 16);
            let barriers = k.transaction_barriers::<2>(64).assume_ordered();
            k.initialize_transaction_barriers();

            let thread = k.special(SpecialRegister::ThreadIndex);
            let barrier = barriers.at(k.special(SpecialRegister::WarpIndex) >> 1);
            buffer.offset(thread).store(thread + 1);
            barrier.arrive();
            let cursor = barrier.wait(Cursor::new(k));

            let value = buffer.offset(thread ^ 32).load();
            buffer.offset(thread + 128).store(value * 2);
            barrier.arrive();
            let _ = barrier.wait(cursor);
            k.parameter(output).offset(thread).store(buffer.offset((thread ^ 32) + 128).load());
            Ok(())
        })
    }

    /// Returns a program in which the blocks of a pair write to the shared memory of each other.
    fn remote_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("remote");
        let output = signature.pointer::<u32>("output", 4);
        Program::trace(&signature, &WarpLayout::uniform(1).with_blocks_per_cluster(2), |k| {
            let buffer = k.shared::<u32>(32, 16);
            let barrier = k.transaction_barrier(32);
            k.initialize_transaction_barriers();

            let thread = k.special(SpecialRegister::WarpThreadIndex);
            let block = k.special(SpecialRegister::BlockIndex(Axis::X));
            let other = k.special(SpecialRegister::ClusterBlockRank) ^ 1;
            buffer.in_cluster_block(other).offset(thread).store(block * 32 + thread);
            k.fence(MemoryOrder::Release, MemoryScope::Cluster);
            barrier.in_cluster_block(other).arrive();
            let _ = barrier.wait(Cursor::new(k));
            k.parameter(output).offset(block * 32 + thread).store(buffer.offset(thread).load());

            // The memory of a block must outlive the accesses of the other one.
            k.arrive_at_cluster_barrier();
            k.wait_for_cluster_barrier();
            Ok(())
        })
    }

    /// Returns a program in which a single thread of one warp counts how often two other warps have arrived together.
    fn thread_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("thread");
        let output = signature.pointer::<u32>("output", 4);
        let layout = WarpLayout::new().with_role(0..1, Role::Fill).with_role(1..3, Role::Read);
        Program::trace(&signature, &layout, |k| {
            let empty = k.transaction_barrier(1);
            let full = k.transaction_barrier(64).with_release(empty);
            k.initialize_transaction_barriers();

            k.on(Role::Fill, || {
                k.when(k.elect(), || {
                    let state = (k.value(0u32), Cursor::new(k));
                    let (count, _) = k.repeat(state, |iteration, (count, ready)| {
                        let next = (count + 1, full.wait(ready));
                        empty.arrive();
                        iteration.exit_when(next.0.equal(5), next);
                        next
                    });
                    k.parameter(output).store(count);
                });
            });

            k.on(Role::Read, || {
                k.repeat((k.value(0u32), Cursor::released(k)), |iteration, (round, free)| {
                    let next = (round + 1, empty.wait(free));
                    full.arrive();
                    iteration.exit_when(next.0.equal(5), next);
                    next
                });
            });

            Ok(())
        })
    }

    #[test]
    fn test_transaction_barrier_operation_validate() {
        let barrier = BarrierReference::new(0, 0, BarrierBlocks::Own);
        let arrive = |bytes| TransactionBarrierOperation::Arrive { barrier, bytes: Some(bytes), unfenced: false };
        for count in [1, MAXIMUM_TRANSACTION_COUNT] {
            assert_eq!(arrive(count).validate(), Ok(()));
        }

        assert_eq!(
            arrive(1 << 20).validate(),
            Err("an arrival can expect between 1 and 1048575 bytes, got 1048576".to_string()),
        );
    }

    #[test]
    fn test_cursor_next() {
        let instructions = instructions(|k, _, sink| {
            // A single barrier only has a parity, because its slot is a constant.
            let cursor = Cursor::<1>::new(k).next().next();
            assert_eq!(cursor.slot().operand(), k.value(0u32).operand());
            sink.keep(cursor.phase);

            let cursor = Cursor::<3>::released(k).next();
            sink.keep((cursor.slot(), cursor.phase));
        });
        assert_eq!(
            instructions,
            indoc! {"
            xor.b32 %r1, 0, 1;
            xor.b32 %r2, %r1, 1;
            add.u32 %r3, 0, 1;
            setp.eq.u32 %p1, %r3, 3;
            selp.b32 %r3, 0, %r3, %p1;
            xor.b32 %r4, 1, 1;
            selp.b32 %r4, %r4, 1, %p1;
        "}
        );
    }

    #[test]
    fn test_transaction_barrier_with_release() {
        let error = trace_error(|k, _, _| {
            let barrier = k.transaction_barrier(1);
            barrier.with_release(barrier);
        });
        let message = "a transaction barrier cannot be its own release";
        assert_eq!(error, ("transaction_barrier".to_string(), message.to_string()));
    }

    #[test]
    fn test_transaction_barrier_arrive_unfenced() {
        // Only the verifier distinguishes the two arrivals.
        let arrive = |arrive: fn(TransactionBarrier<'_>)| {
            instructions(|k, _, _| {
                let barrier = k.transaction_barrier(128);
                k.initialize_transaction_barriers();
                arrive(barrier);
                let _ = barrier.wait(Cursor::new(k));
            })
        };
        assert_eq!(arrive(|barrier| barrier.arrive_unfenced()), arrive(|barrier| barrier.arrive()));
    }

    #[test]
    fn test_transaction_barrier_in_cluster_block() {
        assert_eq!(
            program_instructions(remote_program()),
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @%p1 mbarrier.init.shared.b64 [ryft_shared+128], 32;
            fence.mbarrier_init.release.cluster;
            barrier.cluster.arrive.release;
            barrier.cluster.wait.acquire;
            mov.u32 %r2, %laneid;
            mov.u32 %r3, %ctaid.x;
            mov.u32 %r4, %cluster_ctarank;
            xor.b32 %r5, %r4, 1;
            mov.b32 %r6, ryft_shared;
            mapa.shared::cluster.u32 %r7, %r6, %r5;
            mul.lo.u32 %r8, %r2, 4;
            add.u32 %r9, %r7, %r8;
            mul.lo.u32 %r10, %r3, 32;
            add.u32 %r11, %r10, %r2;
            st.shared::cluster.b32 [%r9], %r11;
            fence.release.cluster;
            add.u32 %r12, %r6, 128;
            mapa.shared::cluster.u32 %r13, %r12, %r5;
            mbarrier.arrive.shared::cluster.b64 _, [%r13], 1;
            $L1:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p2, [ryft_shared+128], 0, 10000000;
            @!%p2 bra.uni $L1;
            $L2:
            ld.param.b64 %rd1, [remote_output];
            mul.wide.u32 %rd2, %r11, 4;
            add.u64 %rd3, %rd1, %rd2;
            add.u32 %r14, %r6, %r8;
            ld.shared.b32 %r15, [%r14];
            st.global.b32 [%rd3], %r15;
            barrier.cluster.arrive.release;
            barrier.cluster.wait.acquire;
        "}
        );

        // Another block can only receive arrivals and copies.
        let error = trace_error(|k, _, _| {
            let _ = k.transaction_barrier(1).in_cluster_block(0).wait(Cursor::new(k));
        });
        let message = "this instruction needs the transaction barrier of the executing block, so use the handle \
                       without `in_cluster_block`";
        assert_eq!(error, ("mbarrier.try_wait".to_string(), message.to_string()));
    }

    #[test]
    fn test_transaction_barrier_wait() {
        // A single thread runs the first loop, and whole warps run the second one.
        assert_eq!(
            program_instructions(thread_program()),
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @!%p1 bra $L2;
            mbarrier.init.shared.b64 [ryft_shared], 1;
            mbarrier.init.shared.b64 [ryft_shared+8], 64;
            $L2:
            fence.mbarrier_init.release.cluster;
            bar.sync 0, 96;
            mov.u32 %r2, %tid.x;
            shr.u32 %r2, %r2, 5;
            setp.ge.u32 %p2, %r2, 1;
            @%p2 bra.uni $L5;
            elect.sync _|%p3, -1;
            @!%p3 bra $L7;
            mov.b32 %r3, 0;
            mov.b32 %r4, 0;
            $L8:
            .pragma \"nounroll\";
            add.u32 %r5, %r3, 1;
            $L10:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p4, [ryft_shared+8], %r4, 10000000;
            @!%p4 bra.uni $L10;
            $L11:
            xor.b32 %r6, %r4, 1;
            mbarrier.arrive.shared.b64 _, [ryft_shared], 1;
            setp.eq.u32 %p5, %r5, 5;
            mov.b32 %r7, %r5;
            mov.b32 %r8, %r6;
            mov.b32 %r3, %r5;
            mov.b32 %r4, %r6;
            @!%p5 bra.uni $L8;
            $L9:
            ld.param.b64 %rd1, [thread_output];
            st.global.b32 [%rd1], %r7;
            $L7:
            bra.uni $L3;
            $L5:
            mov.b32 %r9, 0;
            mov.b32 %r10, 1;
            $L13:
            .pragma \"nounroll\";
            add.u32 %r11, %r9, 1;
            $L15:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p6, [ryft_shared], %r10, 10000000;
            @!%p6 bra.uni $L15;
            $L16:
            xor.b32 %r12, %r10, 1;
            mbarrier.arrive.shared.b64 _, [ryft_shared+8], 1;
            setp.eq.u32 %p7, %r11, 5;
            mov.b32 %r13, %r11;
            mov.b32 %r14, %r12;
            mov.b32 %r9, %r11;
            mov.b32 %r10, %r12;
            @!%p7 bra.uni $L13;
            $L14:
            $L3:
        "}
        );
    }

    #[test]
    fn test_transaction_barriers_at() {
        assert_eq!(
            program_instructions(stage_program()),
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @!%p1 bra $L2;
            mbarrier.init.shared.b64 [ryft_shared+1024], 64;
            mbarrier.init.shared.b64 [ryft_shared+1032], 64;
            $L2:
            fence.mbarrier_init.release.cluster;
            bar.sync 0, 128;
            mov.u32 %r2, %tid.x;
            shr.u32 %r2, %r2, 5;
            shr.u32 %r3, %r2, 1;
            mul.lo.u32 %r4, %r3, 8;
            mov.b32 %r5, ryft_shared;
            add.u32 %r6, %r5, %r4;
            mul.lo.u32 %r7, %r1, 4;
            add.u32 %r8, %r5, %r7;
            add.u32 %r9, %r1, 1;
            st.shared.b32 [%r8], %r9;
            mbarrier.arrive.shared.b64 _, [%r6+1024], 1;
            $L3:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p2, [%r6+1024], 0, 10000000;
            @!%p2 bra.uni $L3;
            $L4:
            xor.b32 %r10, 0, 1;
            xor.b32 %r11, %r1, 32;
            mul.lo.u32 %r12, %r11, 4;
            add.u32 %r13, %r5, %r12;
            ld.shared.b32 %r14, [%r13];
            add.u32 %r15, %r1, 128;
            mul.lo.u32 %r16, %r15, 4;
            add.u32 %r17, %r5, %r16;
            mul.lo.u32 %r18, %r14, 2;
            st.shared.b32 [%r17], %r18;
            mbarrier.arrive.shared.b64 _, [%r6+1024], 1;
            $L5:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p3, [%r6+1024], %r10, 10000000;
            @!%p3 bra.uni $L5;
            $L6:
            ld.param.b64 %rd1, [stages_output];
            mul.wide.u32 %rd2, %r1, 4;
            add.u64 %rd3, %rd1, %rd2;
            add.u32 %r19, %r11, 128;
            mul.lo.u32 %r20, %r19, 4;
            add.u32 %r21, %r5, %r20;
            ld.shared.b32 %r22, [%r21];
            st.global.b32 [%rd3], %r22;
        "}
        );

        let error = trace_error(|k, _, _| {
            let barriers = k.transaction_barriers::<2>(1);
            k.initialize_transaction_barriers();
            barriers.at(0).arrive();
            barriers.slot(Cursor::new(k)).arrive();
        });
        let message = "the same transaction barriers are used both in turn and separately";
        assert_eq!(error, ("transaction_barrier".to_string(), message.to_string()));
    }

    #[test]
    fn test_transaction_barriers_wait() {
        assert_eq!(
            program_instructions(ring_program::<2>()),
            indoc! {"
                ld.param.b64 %rd1, [ring_output];
                ld.param.b32 %r1, [ring_rounds];
                mov.u32 %r2, %tid.x;
                setp.eq.u32 %p1, %r2, 0;
                @!%p1 bra $L2;
                mbarrier.init.shared.b64 [ryft_shared+256], 64;
                mbarrier.init.shared.b64 [ryft_shared+264], 64;
                mbarrier.init.shared.b64 [ryft_shared+272], 32;
                mbarrier.init.shared.b64 [ryft_shared+280], 32;
                $L2:
                fence.mbarrier_init.release.cluster;
                bar.sync 0, 96;
                mov.u32 %r3, %tid.x;
                shr.u32 %r3, %r3, 5;
                setp.ge.u32 %p2, %r3, 1;
                @%p2 bra.uni $L5;
                mov.u32 %r4, %laneid;
                mov.b32 %r5, 0;
                mov.b32 %r6, 0;
                mov.b32 %r7, 1;
                $L6:
                .pragma \"nounroll\";
                setp.eq.u32 %p3, %r5, %r1;
                mov.b32 %r8, %r5;
                mov.b32 %r9, %r6;
                mov.b32 %r10, %r7;
                @%p3 bra.uni $L7;
                mul.lo.u32 %r11, %r6, 8;
                mov.b32 %r12, ryft_shared;
                add.u32 %r13, %r12, %r11;
                $L8:
                .pragma \"nounroll\";
                mbarrier.try_wait.parity.shared.b64 %p4, [%r13+256], %r7, 10000000;
                @!%p4 bra.uni $L8;
                $L9:
                add.u32 %r14, %r6, 1;
                setp.eq.u32 %p5, %r14, 2;
                selp.b32 %r14, 0, %r14, %p5;
                xor.b32 %r15, %r7, 1;
                selp.b32 %r15, %r15, %r7, %p5;
                mul.lo.u32 %r16, %r5, 2654435761;
                shr.u32 %r17, %r16, 21;
                mov.u32 %r18, %clock;
                $L10:
                .pragma \"nounroll\";
                mov.u32 %r19, %clock;
                sub.u32 %r20, %r19, %r18;
                setp.ge.u32 %p6, %r20, %r17;
                @!%p6 bra $L10;
                $L11:
                mul.lo.u32 %r21, %r6, 32;
                add.u32 %r22, %r21, %r4;
                mul.lo.u32 %r23, %r22, 4;
                add.u32 %r24, %r12, %r23;
                mul.lo.u32 %r25, %r5, 32;
                add.u32 %r26, %r25, %r4;
                st.shared.b32 [%r24], %r26;
                mbarrier.arrive.shared.b64 _, [%r13+272], 1;
                add.u32 %r27, %r5, 1;
                mov.b32 %r5, %r27;
                mov.b32 %r6, %r14;
                mov.b32 %r7, %r15;
                bra.uni $L6;
                $L7:
                bra.uni $L3;
                $L5:
                sub.u32 %r28, %r2, 32;
                mov.b32 %r29, 0;
                mov.b32 %r30, 0;
                mov.b32 %r31, 0;
                mov.b32 %r32, 0;
                $L13:
                .pragma \"nounroll\";
                setp.eq.u32 %p7, %r29, %r1;
                mov.b32 %r33, %r29;
                mov.b32 %r34, %r30;
                mov.b32 %r35, %r31;
                mov.b32 %r36, %r32;
                @%p7 bra.uni $L14;
                mul.lo.u32 %r37, %r31, 8;
                mov.b32 %r38, ryft_shared;
                add.u32 %r39, %r38, %r37;
                $L15:
                .pragma \"nounroll\";
                mbarrier.try_wait.parity.shared.b64 %p8, [%r39+272], %r32, 10000000;
                @!%p8 bra.uni $L15;
                $L16:
                add.u32 %r40, %r31, 1;
                setp.eq.u32 %p9, %r40, 2;
                selp.b32 %r40, 0, %r40, %p9;
                xor.b32 %r41, %r32, 1;
                selp.b32 %r41, %r41, %r32, %p9;
                and.b32 %r42, %r28, 32;
                add.u32 %r43, %r29, %r42;
                mul.lo.u32 %r44, %r43, 2654435761;
                shr.u32 %r45, %r44, 21;
                mov.u32 %r46, %clock;
                $L17:
                .pragma \"nounroll\";
                mov.u32 %r47, %clock;
                sub.u32 %r48, %r47, %r46;
                setp.ge.u32 %p10, %r48, %r45;
                @!%p10 bra $L17;
                $L18:
                mul.lo.u32 %r49, %r31, 32;
                and.b32 %r50, %r28, 31;
                add.u32 %r51, %r49, %r50;
                mul.lo.u32 %r52, %r51, 4;
                add.u32 %r53, %r38, %r52;
                ld.shared.b32 %r54, [%r53];
                mbarrier.arrive.shared.b64 _, [%r39+256], 1;
                add.u32 %r55, %r29, 1;
                mul.lo.u32 %r56, %r30, 3;
                add.u32 %r57, %r56, %r54;
                mov.b32 %r29, %r55;
                mov.b32 %r30, %r57;
                mov.b32 %r31, %r40;
                mov.b32 %r32, %r41;
                bra.uni $L13;
                $L14:
                mul.wide.u32 %rd2, %r28, 4;
                add.u64 %rd3, %rd1, %rd2;
                st.global.b32 [%rd3], %r34;
                $L3:
            "}
        );
    }

    #[test]
    fn test_kernel_builder_transaction_barriers() {
        for arrivals in [0, 1 << 20] {
            let error = trace_error(|k, _, _| {
                k.transaction_barriers::<2>(arrivals);
            });
            let message = format!("a generation needs between 1 and 1048575 arrivals, got {arrivals}");
            assert_eq!(error, ("transaction_barrier".to_string(), message));
        }
    }

    #[test]
    fn test_kernel_builder_initialize_transaction_barriers() {
        let error = |body: for<'k> fn(KernelBuilder<'k>)| {
            let (instruction, message) = trace_error(|k, _, _| body(k));
            assert_eq!(instruction, "transaction_barrier");
            message
        };
        assert_eq!(
            error(|k| k.transaction_barrier(128).arrive()),
            "the transaction barrier is used before `initialize_transaction_barriers`",
        );
        assert_eq!(
            error(|k| {
                k.initialize_transaction_barriers();
                k.transaction_barrier(128);
            }),
            "the transaction barrier is declared behind `initialize_transaction_barriers`",
        );
        assert_eq!(
            error(|k| {
                k.initialize_transaction_barriers();
                k.initialize_transaction_barriers();
            }),
            "the transaction barriers are initialized more than once",
        );
        assert_eq!(
            error(|k| k.on((), || k.initialize_transaction_barriers())),
            "all warps initialize the transaction barriers together, so call `initialize_transaction_barriers` outside \
             of branches and roles",
        );
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_transaction_barrier_arrive_gpu() {
        let device = Device::new();
        let clusters = 32;

        // The memory of the writer needs no fence, because it has a single copy that no cache of the reader holds.
        // The PTX memory model does not promise this, but kernels can rely on it where a fence costs too much.
        for memory in [MessageMemory::Writer, MessageMemory::Reader, MessageMemory::Global] {
            let data = device.upload(&vec![0u32; clusters * 1024]);
            let errors = device.upload(&vec![u32::MAX; clusters * 32]);
            let program = message_program(memory).unwrap();
            device.launch(program, [2 * clusters as u32, 1, 1], vec![data.into(), errors.into()]);
            assert_eq!(device.download::<u32>(errors, clusters * 32), vec![0; clusters * 32], "{memory:?}");
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_transaction_barrier_in_cluster_block_gpu() {
        let device = Device::new();
        let output = device.upload(&[0u32; 128]);
        device.launch(remote_program().unwrap(), [4, 1, 1], vec![output.into()]);
        let expected = (0..128).map(|index| index ^ 32).collect::<Vec<u32>>();
        assert_eq!(device.download::<u32>(output, 128), expected);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_transaction_barrier_wait_gpu() {
        let device = Device::new();
        let output = device.upload(&[0u32]);
        device.launch(thread_program().unwrap(), [1; 3], vec![output.into()]);
        assert_eq!(device.download::<u32>(output, 1), [5]);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_transaction_barriers_at_gpu() {
        let device = Device::new();
        let output = device.upload(&[0u32; 128]);
        device.launch(stage_program().unwrap(), [1; 3], vec![output.into()]);
        let expected = (0..128).map(|index| (index + 1) * 2).collect::<Vec<u32>>();
        assert_eq!(device.download::<u32>(output, 128), expected);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_transaction_barriers_wait_gpu() {
        let device = Device::new();
        for program in [ring_program::<1>, ring_program::<2>, ring_program::<3>, ring_program::<7>] {
            for rounds in [0, 1, 2, 3, 20_001] {
                let output = device.upload(&[u32::MAX; 64]);
                device.launch(program().unwrap(), [1; 3], vec![output.into(), CudaKernelArgument::from(rounds)]);
                let combine = |thread: u32| {
                    (0..rounds).fold(0u32, |sum, round| sum.wrapping_mul(3).wrapping_add(round * 32 + thread % 32))
                };
                assert_eq!(device.download::<u32>(output, 64), (0..64).map(combine).collect::<Vec<_>>());
            }
        }
    }
}
