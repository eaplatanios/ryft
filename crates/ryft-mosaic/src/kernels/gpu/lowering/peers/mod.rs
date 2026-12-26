//! Cross-device execution of a verified [peer protocol](PeerProtocol).
//!
//! All ranks run the same module. Every step is emitted once per rank and selected through the rank of the device. The
//! runs of a rank split its other steps into phases, which surround the single copy of the local body and replace its
//! [exchange points](GpuOperation::Exchange).
//!
//! ```text
//!   steps    …  Run  signal  wait  load-reduce  Run  signal
//!            │       └──────────┬────────────┘       └──┬──┘
//!   module   phase 0 ─► body ─► phase 1 ─► body ─► … ─► last phase ─► retirement
//! ```
//!
//! One block of each rank follows the protocol. All of its threads join before thread zero publishes a signal with
//! system scope. A wait acquires the preceding writes on thread zero before releasing the rest of the block. Splitting
//! a semaphore into one word per sender avoids cross-device atomic updates.
//!
//! ```text
//!                      rank 0                                 rank 1
//!              ┌────────────────────┐                 ┌────────────────────┐
//!   semaphore  │ sender 0  sender 1 │                 │ sender 0  sender 1 │
//!              ├────────────────────┤                 ├────────────────────┤
//!   retirement │    –      sender 1 │                 │ sender 0     –     │
//!              └────────────────────┘                 └────────────────────┘
//! ```
//!
//! Each word grows monotonically. A wait for `n` after consuming `m` arrivals succeeds when the sum reaches `m + n`.
//! Sampling the words at different times can delay success but cannot invent an arrival. The verifier checks all sender
//! orders, bounds each sum by `u32::MAX` and proves progress with one local program per rank. The final row prevents a
//! rank from returning while another rank could still read or write its buffers. A wait traps after about four million
//! polls, so the work between two signals of one rank must not exceed that time on another.
//!
//! A grid of several blocks adds one local word. Each block increments it after the body and exits, and block zero
//! waits for the full count before it runs the last phase. No block ever waits for one that has yet to start, except
//! for block zero, which only occupies its own resources. The grid can therefore be larger than the number of resident
//! blocks. An initial phase or an exchange point would make the other blocks wait for block zero, so neither is allowed
//! here.

use std::collections::BTreeMap;
use std::sync::Arc;

use ryft_core::{ArrayType, DataType, EffectClass};
use ryft_kernels::{
    KernelExtension, KernelSchedule, PeerBinding, PeerProtocol, PeerSignal, PeerStep, PeerTransfer, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, gpu, llvm, memref, scf};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation, Type, Value};

use crate::kernels::gpu::lowering::module::global_buffer;
use crate::kernels::gpu::lowering::{EntrySchedule, KernelValue, Lowering, Participants, Plan, append};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::scheduling::LoopSchedule;
use crate::kernels::gpu::{Error, Options, Target, source_hash};

mod transfers;

/// The pinned XLA collective metadata starts with four 64-bit words, including the rank in the first word.
/// One row of addresses per physical buffer follows, with the rank varying fastest.
const HEADER_WORDS: usize = 4;

/// Immutable protocol installed by the peer adapter. The source digest binds the parameter indices and output
/// windows to the definition for which the protocol was verified.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PeerPlan {
    /// SHA-256 digest of the verified kernel definition and its loop pipeline settings. Compiling any other kernel with
    /// this plan is an error.
    source: [u8; 32],

    /// Parameters of the body that refer to a buffer on the other device of a pair. Only [`PeerBinding::Input`] and
    /// [`PeerBinding::Output`] can occur.
    bindings: Arc<[PeerBinding]>,

    /// Steps of every participating device, indexed by rank.
    programs: Arc<[Program]>,

    /// Compact index of the semaphore that keeps each rank from returning before all others are done. It follows the
    /// semaphores of the protocol, so it also equals their number.
    retirement: usize,

    /// Number of blocks that run the body on each rank.
    blocks: usize,
}

/// Steps of one rank around the single copy of the local body in the generated module.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Program {
    /// Steps before the body, at each of its [exchange points](GpuOperation::Exchange) and after it. Every rank has the
    /// same number of phases, but a phase can be empty.
    phases: Vec<Vec<Step>>,
}

/// One action of a rank between two runs of its kernel body, in the order of the verified protocol.
#[derive(Debug, PartialEq, Eq, Hash)]
enum Step {
    /// Joins the block and then publishes its preceding writes by storing the word of each release from thread zero.
    Signal(Vec<Release>),

    /// Polls a semaphore of this rank on thread zero and then releases the rest of the block. The launch traps if the
    /// poll budget runs out.
    Wait {
        /// Compact index of the semaphore, whose words from all senders are summed.
        semaphore: usize,

        /// Smallest sum that ends the wait. It counts all arrivals since the start of the launch, including those that
        /// earlier waits consumed.
        threshold: u32,
    },

    /// Copies or adds elements between buffers that can belong to different ranks, using all threads of the block.
    Transfer(Box<PeerTransfer>),
}

/// One release of a semaphore by the rank that executes it, stored as the cumulative value of that sender's word.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Release {
    /// Rank that owns the semaphore and receives the signal. The sender is the rank whose [`Program`] has this release.
    rank: usize,

    /// Compact index of the semaphore, which is shared by all ranks and can differ from the index in the protocol.
    semaphore: usize,

    /// Total number of arrivals that the sender has contributed to this semaphore so far. The sender stores this value
    /// instead of adding to the word, which therefore never decreases.
    value: u32,
}

impl PeerPlan {
    /// Converts the verified counter operations to cumulative releases and thresholds. Compact indices keep
    /// storage proportional to the number of distinct semaphores even for sparse user-supplied indices.
    pub(crate) fn new<const N: usize>(protocol: &PeerProtocol<'_, N, GpuOperation>) -> Result<Self, Error> {
        if !protocol.is_verified() {
            return Err(Error::Invalid { message: "native peer kernels require a verified protocol".into() });
        }

        let kernel = protocol.kernel();
        if kernel
            .peers()
            .iter()
            .any(|binding| !matches!(binding, PeerBinding::Input { .. } | PeerBinding::Output { .. }))
        {
            return Err(Error::Unsupported {
                operation: "peer binding",
                reason: "native peer parameters must be direct input or output references".into(),
            });
        }

        let mut semaphores = BTreeMap::new();

        let mut slot = |index| {
            let next = semaphores.len();
            *semaphores.entry(index).or_insert(next)
        };

        let mut transfers = protocol.transfers().iter().map(|t| (t.position(), t)).collect::<BTreeMap<_, _>>();
        let mut programs = Vec::with_capacity(N);
        for (rank, steps) in protocol.steps().iter().enumerate() {
            let mut sent = BTreeMap::new();
            let mut consumed = BTreeMap::new();
            let mut phases = Vec::new();
            let mut actions = Vec::new();
            for (index, &step) in steps.iter().enumerate() {
                match step {
                    PeerStep::Run => phases.push(std::mem::take(&mut actions)),
                    PeerStep::Signal(signals) => {
                        let releases = PeerSignal::destinations(signals, N).map(|((rank, semaphore), count)| {
                            let value = sent.entry((rank, semaphore)).or_insert(0u32);
                            *value += count;
                            Release { rank, semaphore: slot(semaphore), value: *value }
                        });
                        actions.push(Step::Signal(releases.collect()));
                    }
                    PeerStep::Wait { semaphore, count } | PeerStep::Observe { semaphore, count } => {
                        let value = consumed.entry(semaphore).or_insert(0u32);
                        let threshold = *value + count;
                        if matches!(step, PeerStep::Wait { .. }) {
                            *value = threshold;
                        }
                        actions.push(Step::Wait { semaphore: slot(semaphore), threshold });
                    }
                    PeerStep::Load { .. }
                    | PeerStep::Store { .. }
                    | PeerStep::MulticastStore { .. }
                    | PeerStep::LoadReduce { .. } => {
                        let transfer = transfers.remove(&(rank, index)).ok_or_else(|| Error::Invalid {
                            message: format!("missing peer transfer at rank {rank} step {index}"),
                        })?;
                        actions.push(Step::Transfer(Box::new(transfer.clone())));
                    }
                }
            }

            phases.push(actions);
            programs.push(Program { phases });
        }

        let retirement = semaphores.len();
        for (rank, program) in programs.iter_mut().enumerate() {
            let releases =
                (0..N)
                    .filter(|&target| target != rank)
                    .map(|rank| Release { rank, semaphore: retirement, value: 1 });
            let last = program.phases.last_mut().unwrap();
            last.push(Step::Signal(releases.collect()));
            last.push(Step::Wait { semaphore: retirement, threshold: (N - 1) as u32 });
        }

        Ok(Self {
            source: source_hash(&kernel.definition().verify()?)?,
            bindings: kernel.peers().into(),
            programs: programs.into(),
            retirement,
            blocks: kernel.definition().operation().grid().parallel_count().unwrap_or(0),
        })
    }

    /// Number of participating devices in manual mesh order.
    pub(crate) fn ranks(&self) -> usize {
        self.programs.len()
    }

    /// Number of zero-initialized words required on each rank, including retirement. Several blocks also need one word
    /// to count how many of them completed the body.
    pub(crate) fn counter_words(&self) -> usize {
        (self.retirement + 1) * self.ranks() + usize::from(self.blocks > 1)
    }
}

impl PeerPlan {
    /// Admits a grid of independent blocks per device. A tensor descriptor prepared on the host would still name the
    /// local buffer, so the peer path requires ordinary, directly addressed transfers.
    pub(super) fn validate<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        plan: &Plan,
    ) -> Result<(), Error> {
        if self.source != source_hash(kernel)? {
            return Err(Error::Invalid { message: "peer protocol belongs to a different kernel".into() });
        }
        if self.blocks == 0
            || target.blocks_per_cluster() != 1
            || plan.channel_groups.is_some()
            || plan.persistent_workers(schedule).is_some()
        {
            return Err(Error::Unsupported {
                operation: "peer protocol",
                reason: "native peer coordination requires a non-empty grid of independent blocks".into(),
            });
        }

        // Only block zero follows the protocol. The other blocks would have to wait for its initial steps, but it might
        // not be able to start before they leave the device.
        if self.blocks > 1 && self.programs.iter().any(|program| !program.phases[0].is_empty()) {
            return Err(Error::Unsupported {
                operation: "peer protocol",
                reason: "a rank with several blocks must run its kernel before any other step".into(),
            });
        }

        // Warp roles and staging choices divide the work within one block. The other explicit choices change the launch
        // itself, which the protocol cannot observe.
        let ordinary = match options.loop_schedule() {
            LoopSchedule::Ordinary | LoopSchedule::Auto => true,
            LoopSchedule::Explicit(schedule) => matches!(schedule.family(), LoopSchedule::Ordinary),
            _ => false,
        };
        if !ordinary
            || !matches!(plan.entry, EntrySchedule::Ordinary)
            || plan.choices.launch_store.is_some()
            || plan.grid_claim.is_some()
            || plan.choices.register_limits.is_some()
            || !plan.tma_copies.is_empty()
            || !plan.bulk_stores.is_empty()
            || kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion)
        {
            return Err(Error::Unsupported {
                operation: "peer protocol",
                reason: "native peer bodies require an ordinary launch without register limits, tensor maps, \
                         bulk stores, or assertions"
                    .into(),
            });
        }

        let mut work = 0;
        for program in self.programs.iter() {
            for step in program.phases.iter().flatten() {
                work += match step {
                    Step::Signal(releases) => releases.len(),
                    Step::Wait { .. } => self.ranks(),
                    Step::Transfer(_) => 1,
                };
            }
        }

        if work > options.maximum_instructions() || plan.buffer_types.len() > i32::MAX as usize - 2 {
            return Err(Error::Invalid { message: "peer protocol exceeds the native compilation limits".into() });
        }

        Ok(())
    }

    /// A private input supplies zeroed counters. Its alias follows the ordinary outputs. The handler appends
    /// the device and host metadata pointers to this list. Only the device table enters the kernel.
    pub(super) fn buffer_layout(&self, mut layout: Vec<(usize, ArrayType)>, inputs: usize) -> Vec<(usize, ArrayType)> {
        for (slot, _) in &mut layout[inputs..] {
            *slot += 1;
        }
        let buffers = layout.len() + 2;
        let words = HEADER_WORDS + buffers * self.ranks();
        layout.push((buffers, ArrayType::new_static(DataType::U64, [words])));
        layout
    }

    /// Runs the local program once with the peer references substituted for the corresponding local arguments.
    /// The steps of each [exchange point](GpuOperation::Exchange) replace that operation in the body.
    pub(super) fn emit<'c, 't>(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        globals: &[KernelValue<'c, 't>],
        inputs: usize,
        run: impl FnOnce(&mut Lowering<'c, 't>, &mut DetachedBlock<'c, 't>, &[KernelValue<'c, 't>]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let context = lowering.mlir_context;
        let (&metadata, globals) = globals.split_last().unwrap();
        let memory = PeerMemory { metadata, ranks: self.ranks(), counters: inputs };
        let first = lowering.index(block, 0)?;
        let rank = memory.word(lowering, block, first)?;
        let rank = append(block, arith::trunci(rank, context.signless_integer_type(32), location)?)?;

        // Direct peer parameters always name the other device in a pair. Source indices are logical
        // parameter positions. Only the physical output slots shift for the private counter input.
        let mut globals = globals.to_vec();
        let mut redirect = |lowering: &Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>, parameter, slot, owner| {
            let address = memory.address_on(lowering, block, slot, owner)?;
            let pointer = append(block, llvm::inttoptr(address, context.llvm_pointer_type(0)?, location)?)?;
            let buffer = plan.buffer_indices[parameter];
            globals[buffer] = global_buffer(context, block, pointer, &plan.buffer_types[buffer], None, location)?;
            Ok::<(), Error>(())
        };
        if !self.bindings.is_empty() {
            let one = lowering.integer(block, 32, 1)?;
            let other = append(block, arith::xori(rank, one, location)?)?;
            let other = append(block, arith::index_castui(other, context.index_type(), location)?)?;
            for binding in self.bindings.iter() {
                let (parameter, slot) = match *binding {
                    PeerBinding::Input { parameter, source } => (parameter, plan.buffer_indices[source]),
                    PeerBinding::Output { parameter } => (parameter, plan.buffer_indices[parameter] + 1),
                    _ => unreachable!("peer bindings checked at plan construction"),
                };
                redirect(lowering, block, parameter, slot, other)?;
            }
        }

        // The group accesses the outputs of this rank while the body is paused. Use the addresses of the transfers in
        // the body as well, so that no compiler pass can assume that only the body accesses an argument.
        if self.programs[0].phases.len() > 2 {
            let owner = append(block, arith::index_castui(rank, context.index_type(), location)?)?;
            for (parameter, &buffer) in plan.buffer_indices.iter().enumerate() {
                if buffer >= inputs && !self.bindings.contains(&PeerBinding::Output { parameter }) {
                    redirect(lowering, block, parameter, buffer + 1, owner)?;
                }
            }
        }

        lowering.peers = Some(PeerSteps { programs: self.programs.clone(), memory, rank, phase: 0 });
        lowering.peer_steps(block)?;
        run(lowering, block, &globals)?;
        debug_assert_eq!(lowering.peers.as_ref().unwrap().phase + 1, self.programs[0].phases.len());
        if self.blocks == 1 {
            return lowering.peer_steps(block);
        }

        // Each block counts its completion and leaves, so the grid advances even if its blocks cannot all be resident
        // at once. Block zero stays until the count is complete and then acts for the whole grid.
        let owner = append(block, arith::index_castui(rank, context.index_type(), location)?)?;
        let base = memory.address_on(lowering, block, inputs, owner)?;
        let offset = lowering.integer(block, 64, ((self.counter_words() - 1) * size_of::<u32>()) as u64)?;
        let address = append(block, arith::addi(base, offset, location)?)?;
        let count = append(block, llvm::inttoptr(address, context.llvm_pointer_type(1)?, location)?)?;
        memory.complete(lowering, block, count)?;
        let first = lowering.index(block, 0)?;
        let id = block.argument(0)?.as_ref();
        let leader = append(block, arith::cmpi(id, first, IntegerComparisonPredicate::Equal, location)?)?;
        lowering.when_active(block, leader, |lowering, body| {
            lowering.with_participants(body, Participants::FirstThread, |lowering, first| {
                memory.wait(lowering, first, &[count], self.blocks as u32)
            })?;
            body.append_operation(gpu::barrier(None, location)?)?;
            lowering.peer_steps(body)
        })
    }
}

/// Position in the protocol while the body is emitted.
pub(super) struct PeerSteps<'c, 't> {
    /// Steps of every rank.
    programs: Arc<[Program]>,

    /// Addresses of the counters and of every parameter on every rank.
    memory: PeerMemory<'c, 't>,

    /// Rank of the device that runs the module.
    rank: KernelValue<'c, 't>,

    /// Index of the next phase in every [`Program`].
    phase: usize,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the next phase of every rank. The whole block takes the branch of its rank, so the phases of two ranks can
    /// have different barrier counts.
    pub(super) fn peer_steps(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let mut peers = self.peers.take().unwrap();
        for (id, program) in peers.programs.iter().enumerate() {
            let steps = &program.phases[peers.phase];
            if !steps.is_empty() {
                let value = self.integer(block, 32, id as u64)?;
                let active =
                    append(block, arith::cmpi(peers.rank, value, IntegerComparisonPredicate::Equal, self.location)?)?;
                self.when_active(block, active, |lowering, body| peers.memory.steps(lowering, body, id, steps))?;
            }
        }

        peers.phase += 1;
        self.peers = Some(peers);
        Ok(())
    }
}

/// Device address table for a single launch. The counters always use the final input slot.
#[derive(Copy, Clone)]
struct PeerMemory<'c, 't> {
    /// Buffer of 64-bit words with a header of [`HEADER_WORDS`] words, followed by one row of device addresses per
    /// physical buffer. The first word is the rank of this device.
    metadata: KernelValue<'c, 't>,

    /// Number of participating devices, which is the length of each address row and the number of words per semaphore.
    ranks: usize,

    /// Row of the counter buffer in the address table. It equals the number of ordinary inputs, so the rows of the
    /// outputs start right after it.
    counters: usize,
}

impl<'c, 't> PeerMemory<'c, 't> {
    /// Reads one 64-bit word from the immutable device metadata.
    fn word(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let word = lowering.mlir_context.signless_integer_type(64);
        append(block, memref::load(self.metadata, &[index], word, false, None, lowering.location)?)
    }

    /// Returns the device address of a physical parameter on a particular rank.
    fn address(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        slot: usize,
        rank: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let index = lowering.index(block, HEADER_WORDS + slot * self.ranks + rank)?;
        self.word(lowering, block, index)
    }

    /// Returns the device address of a physical parameter on the rank with the index `owner`, which is only known at
    /// run time.
    fn address_on(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        slot: usize,
        owner: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let base = lowering.index(block, HEADER_WORDS + self.ranks * slot)?;
        let index = append(block, arith::addi(base, owner, lowering.location)?)?;
        self.word(lowering, block, index)
    }

    /// Returns the address of the word that only `sender` writes in one of `rank`'s semaphores.
    fn counter(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        rank: usize,
        semaphore: usize,
        sender: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let base = self.address(lowering, block, self.counters, rank)?;
        let bytes = (semaphore * self.ranks + sender) * size_of::<u32>();
        let offset = lowering.integer(block, 64, bytes as u64)?;
        let address = append(block, arith::addi(base, offset, lowering.location)?)?;
        append(block, llvm::inttoptr(address, lowering.mlir_context.llvm_pointer_type(1)?, lowering.location)?)
    }

    /// Each release follows a full block join, and each wait precedes one. The default LLVM atomic scope is
    /// the entire system. Reducing the scope to a device would lose visibility across ranks.
    fn steps(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        rank: usize,
        steps: &[Step],
    ) -> Result<(), Error> {
        let location = lowering.location;
        let context = lowering.mlir_context;
        for step in steps {
            match step {
                Step::Signal(releases) => {
                    block.append_operation(gpu::barrier(None, location)?)?;
                    lowering.with_participants(block, Participants::FirstThread, |lowering, first| {
                        const RELEASE: i64 = 5;
                        for release in releases {
                            let address = self.counter(lowering, first, release.rank, release.semaphore, rank)?;
                            let value = lowering.integer(first, 32, release.value as u64)?;
                            let mut store = llvm::store(value, address, Some(4), false, location)?;
                            store.set_attribute(
                                "ordering",
                                context.integer_attribute(context.signless_integer_type(64), RELEASE),
                            );
                            first.append_operation(store)?;
                        }
                        Ok(())
                    })?;
                }
                Step::Wait { semaphore, threshold } => {
                    lowering.with_participants(block, Participants::FirstThread, |lowering, first| {
                        let counters = (0..self.ranks)
                            .map(|sender| self.counter(lowering, first, rank, *semaphore, sender))
                            .collect::<Result<Vec<_>, _>>()?;
                        self.wait(lowering, first, &counters, *threshold)
                    })?;
                    block.append_operation(gpu::barrier(None, location)?)?;
                }
                Step::Transfer(transfer) => self.transfer(lowering, block, transfer, self.counters + 1)?,
            }
        }

        Ok(())
    }

    /// Counts this block as complete after a full block join. The fence covers the entire system because the body may
    /// have written to another device, and those writes must precede the signals of block zero.
    fn complete(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        count: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        // LLVM dialect encodings for `AtomicBinOp` and `AtomicOrdering`.
        const ADD: i64 = 1;
        const MONOTONIC: i64 = 2;
        const RELEASE: i64 = 5;

        let location = lowering.location;
        let context = lowering.mlir_context;
        let attribute = |value| context.integer_attribute(context.signless_integer_type(64), value).as_ref();
        block.append_operation(gpu::barrier(None, location)?)?;
        lowering.with_participants(block, Participants::FirstThread, |lowering, first| {
            let one = lowering.integer(first, 32, 1)?;
            let (operation, ordering, alignment) = (attribute(ADD), attribute(MONOTONIC), Some(attribute(4)));
            first.append_operation(llvm::fence(attribute(RELEASE), None, location)?)?;
            first.append_operation(llvm::atomic_rmw(
                count,
                one,
                one.r#type()?,
                operation,
                ordering,
                None,
                alignment,
                false,
                location,
            )?)?;
            Ok(())
        })
    }

    /// Polls until the sum of the local `counters` reaches `threshold`. A runtime failure on another device cannot
    /// strand this block indefinitely. Exhausting the poll budget traps the launch before any dependent access can
    /// execute.
    fn wait(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        counters: &[KernelValue<'c, 't>],
        threshold: u32,
    ) -> Result<(), Error> {
        const ACQUIRE: i64 = 4;
        const MAXIMUM_POLLS: u64 = 1 << 22;

        let context = lowering.mlir_context;
        let location = lowering.location;
        let word = context.signless_integer_type(32);
        let minimum = lowering.integer(block, 32, threshold as u64)?;
        let zero = lowering.integer(block, 32, 0)?;
        let one = lowering.integer(block, 32, 1)?;
        let limit = lowering.integer(block, 32, MAXIMUM_POLLS)?;
        let mut poll = context.block(&[(word, location)]);
        let remaining = poll.argument(0)?.as_ref();
        let mut total = zero;
        for &address in counters {
            let mut load = llvm::load(address, word, Some(4), false, location)?;
            load.set_attribute("ordering", context.integer_attribute(context.signless_integer_type(64), ACQUIRE));
            let value = append(&mut poll, load)?;
            total = append(&mut poll, arith::addi(total, value, location)?)?;
        }

        let pending =
            append(&mut poll, arith::cmpi(total, minimum, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
        let next = append(&mut poll, arith::subi(remaining, one, location)?)?;
        let available = append(&mut poll, arith::cmpi(next, zero, IntegerComparisonPredicate::NotEqual, location)?)?;
        let retry = append(&mut poll, arith::andi(pending, available, location)?)?;
        let result = append(&mut poll, arith::select(pending, next, one, location)?)?;
        poll.append_operation(scf::condition(retry, &[result], location)?)?;
        let mut back = context.block(&[(word, location)]);
        let remaining = back.argument(0)?.as_ref();
        back.append_operation(scf::r#yield(&[remaining], location)?)?;
        let result =
            append(block, scf::r#while(&[limit], &[word.as_ref()], poll.try_into()?, back.try_into()?, location)?)?;
        let failed = append(block, arith::cmpi(result, zero, IntegerComparisonPredicate::Equal, location)?)?;
        lowering.when(block, failed, |body| lowering.void_intrinsic(body, "llvm.trap", &[]))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array, Broadcast, Compare, Context as CoreContext, ConvertElementType, Device, DeviceMesh, LogicalMesh,
        MeshAxis, MeshAxisType, Mul, Not, ReferenceRead, ReferenceWrite, Reshape, bf16,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition, KernelOperation,
        KernelParameter, KernelParameterAccess, KernelReferenceTarget, KernelSchedule, KernelSetting, PeerKernel,
        PeerReduction, PeerWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::Context;

    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, ExplicitKernel};

    use super::*;

    /// Both ranks publish their remote output and wait for the other's before returning.
    const EXCHANGE: [PeerStep<'static>; 3] = [
        PeerStep::Run,
        PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
        PeerStep::Wait { semaphore: 0, count: 2 },
    ];

    /// Copies the local input into the output on the other device.
    pub(super) fn pair(data_type: DataType, elements: usize) -> PeerKernel<GpuOperation> {
        let array = ArrayType::new_static(data_type, [elements]);
        let input = KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let definition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 1 }]).unwrap()
    }

    /// Adds the inputs of both devices with one block per row.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 4))]
    fn add_rows(
        #[input(data_type = U32, rank = 2, block = [1, 8], index = [row, 0])] local: &Array,
        #[input(peer = local, block = [1, 8], index = [row, 0])] remote: &Array,
        #[output(data_type = U32, shape = [4, 8], block = [1, 8], index = [row, 0])] sum: &mut Array,
    ) {
        sum.store(local.load() + remote.load());
    }

    /// Doubles the input, receives the sum over all devices and doubles that sum. Returns the options of its protocol.
    fn total<const N: usize>(target: &Target) -> (PeerKernel<GpuOperation>, Options) {
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output.clone(), output]).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, target, |kernel, references, _| {
            let [local, partial, total, result] = references.as_slice() else { unreachable!() };
            let value = local.read()?;
            partial.write(&value.add(&value)?)?;
            kernel.exchange(&[partial], &[total])?;
            let value = total.read()?;
            result.write(&value.add(&value)?)
        })
        .unwrap();
        let kernel = PeerKernel::new_with_ranks(definition, vec![], N).unwrap();
        let steps = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
            PeerStep::Wait { semaphore: 0, count: N as u32 },
            PeerStep::LoadReduce {
                source: PeerWindow::new(1, 0),
                destination: PeerWindow::new(2, 0),
                elements: 4,
                reduction: PeerReduction::Sum,
            },
            PeerStep::Run,
        ];
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(N), [&steps; N]).unwrap()).unwrap();
        (kernel, Options::default().with_loop_schedule(choice).with_peers(plan))
    }

    pub(super) fn mesh(ranks: usize) -> DeviceMesh {
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", ranks, MeshAxisType::Manual).unwrap()]).unwrap();
        DeviceMesh::new(logical, (0..ranks).map(|rank| Device::new(rank, 0)).collect()).unwrap()
    }

    #[test]
    fn test_peer_plan_new() {
        // Sparse semaphore indices become consecutive rows. Releases and thresholds accumulate across steps, except
        // that an observation leaves the arrivals for the next wait.
        let kernel = pair(DataType::F32, 4);
        let mesh = mesh(2);
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 7, count: 2 }]);
        let ready = PeerStep::Wait { semaphore: 7, count: 4 };
        let notify = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 3, count: 1 }]);
        let first = [PeerStep::Run, publish, ready, notify, notify];
        let observe = PeerStep::Observe { semaphore: 3, count: 1 };
        let wait = PeerStep::Wait { semaphore: 3, count: 1 };
        let second = [PeerStep::Run, publish, ready, wait, observe, wait];
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh, [&first, &second]).unwrap()).unwrap();

        let release = |rank, semaphore, value| Release { rank, semaphore, value };
        let wait = |semaphore, threshold| Step::Wait { semaphore, threshold };
        let publish = || Step::Signal(vec![release(0, 0, 2), release(1, 0, 2)]);
        let first = vec![
            publish(),
            wait(0, 4),
            Step::Signal(vec![release(1, 1, 1)]),
            Step::Signal(vec![release(1, 1, 2)]),
            Step::Signal(vec![release(1, 2, 1)]),
            wait(2, 1),
        ];
        let second = vec![
            publish(),
            wait(0, 4),
            wait(1, 1),
            wait(1, 2),
            wait(1, 2),
            Step::Signal(vec![release(0, 2, 1)]),
            wait(2, 1),
        ];
        assert_eq!(*plan.programs, [first, second].map(|after| Program { phases: vec![vec![], after] }));
        assert_eq!((plan.ranks(), plan.counter_words()), (2, 6));
    }

    #[test]
    fn test_peer_plan_new_exchange_points() {
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output.clone(), output]).unwrap();
        let (definition, _) =
            ExplicitKernel::trace(operation, &Target::new(10, 0).unwrap(), |kernel, references, _| {
                references[1].write(&references[0].read()?)?;
                kernel.exchange(&[&references[1]], &[&references[2]])?;
                kernel.exchange(&[&references[2]], &[&references[3]])
            })
            .unwrap();
        let kernel = PeerKernel::new(definition, vec![]).unwrap();

        // Rank zero fills the first received output on both ranks. Each rank then sums that output on its own.
        let [first, second, third] = [1, 2, 3].map(|parameter| PeerWindow::new(parameter, 0));
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 2, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 2, count: 2 };
        let sum =
            PeerStep::LoadReduce { source: second, destination: third, elements: 4, reduction: PeerReduction::Sum };
        let leader = [
            PeerStep::Run,
            PeerStep::Wait { semaphore: 0, count: 1 },
            PeerStep::MulticastStore { source: first, destination: second, elements: 4 },
            PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]),
            PeerStep::Run,
            publish,
            ready,
            sum,
            PeerStep::Run,
        ];
        let follower = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Single { rank: 0, semaphore: 0, count: 1 }]),
            PeerStep::Wait { semaphore: 1, count: 1 },
            PeerStep::Run,
            publish,
            ready,
            sum,
            PeerStep::Run,
        ];
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(2), [&leader, &follower]).unwrap()).unwrap();
        let phases = plan.programs.iter().map(|program| {
            let names = program.phases.iter().map(|steps| {
                let names = steps.iter().map(|step| match step {
                    Step::Signal(_) => "signal",
                    Step::Wait { .. } => "wait",
                    Step::Transfer(_) => "transfer",
                });
                names.collect::<Vec<_>>()
            });
            names.collect::<Vec<_>>()
        });
        let last = [vec!["signal", "wait", "transfer"], vec!["signal", "wait"]];
        let expected = [vec!["wait", "transfer", "signal"], vec!["signal", "wait"]];
        let expected = expected.map(|steps| [vec![vec![], steps], last.to_vec()].concat());
        assert_eq!(phases.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn test_peer_plan_new_invalid() {
        let kernel = pair(DataType::F32, 4);
        let mesh = mesh(2);

        // SAFETY: These steps pass verification in the other tests and are never submitted for execution.
        let unverified = unsafe { kernel.unverified_protocol(&mesh, [&EXCHANGE, &EXCHANGE]) }.unwrap();
        assert!(matches!(
            PeerPlan::new(&unverified),
            Err(Error::Invalid { message }) if message == "native peer kernels require a verified protocol",
        ));

        // A multicast output combines the shards of all ranks, unlike a direct reference to the other device.
        let peers = vec![PeerBinding::MulticastOutput { parameter: 1 }];
        let multicast = PeerKernel::new(pair(DataType::I32, 4).definition().clone(), peers).unwrap();
        assert!(matches!(
            PeerPlan::new(&multicast.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()),
            Err(Error::Unsupported { operation: "peer binding", reason })
                if reason == "native peer parameters must be direct input or output references",
        ));
    }

    #[test]
    fn test_peer_plan_validate() {
        let kernel = pair(DataType::F32, 4);
        let mesh = mesh(2);
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let options = Options::default().with_peers(plan);
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default();
        let reject = |kernel: &PeerKernel<GpuOperation>, target: &Target, options: &Options| {
            let verified = kernel.definition().verify().unwrap();
            Compiler.module(&Context::new(), &verified, target, options, &schedule).unwrap_err().into_cause()
        };

        assert!(matches!(
            reject(&pair(DataType::F32, 8), &target, &options),
            Error::Invalid { message } if message == "peer protocol belongs to a different kernel",
        ));
        assert!(matches!(
            reject(&kernel, &target.clone().with_blocks_per_cluster(2).unwrap(), &options),
            Error::Unsupported { operation: "peer protocol", reason }
                if reason == "native peer coordination requires a non-empty grid of independent blocks",
        ));

        // The body alone fits in five instructions. The signals and waits of both ranks exceed the same limit.
        let limited = Options::default().with_maximum_instructions(5);
        let verified = kernel.definition().verify().unwrap();
        Compiler.module(&Context::new(), &verified, &target, &limited, &schedule).unwrap();
        assert!(matches!(
            reject(&kernel, &target, &options.clone().with_maximum_instructions(5)),
            Error::Invalid { message } if message == "peer protocol exceeds the native compilation limits",
        ));

        let report = Compiler.report(&verified, &target, &options, &schedule);
        let setting = KernelSetting::Applied("2 ranks, 4 counter words per rank".into());
        assert_eq!(report.settings()["peer_protocol"], setting);
    }

    #[test]
    fn test_peer_plan_validate_blocks() {
        // The four blocks cannot start before block zero finishes the initial steps of its rank.
        let kernel = add_rows::definition(&ArrayType::new_static(DataType::U32, [4, 8])).unwrap();
        let steps = [EXCHANGE[1], EXCHANGE[2], PeerStep::Run];
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(2), [&steps, &steps]).unwrap()).unwrap();
        let options = Options::default().with_peers(plan);
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let context = Context::new();
        let result = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default());
        assert!(matches!(
            result.unwrap_err().into_cause(),
            Error::Unsupported { operation: "peer protocol", reason }
                if reason == "a rank with several blocks must run its kernel before any other step",
        ));

        // Two persistent workers would each run two programs, but every program counts one completed block.
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(2), [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let options = Options::default().with_peers(plan);
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(2).unwrap());
        assert!(matches!(
            Compiler.module(&context, &verified, &target, &options, &schedule).unwrap_err().into_cause(),
            Error::Unsupported { operation: "peer protocol", reason }
                if reason == "native peer coordination requires a non-empty grid of independent blocks",
        ));
    }

    #[test]
    fn test_peer_plan_validate_explicit_schedule() {
        // Each warp computes half of the elements. The protocol surrounds the block as it does for an ordinary body.
        let operation = pair(DataType::F32, 64).definition().operation().clone();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, &target, |kernel, references, _| {
            let input = references[0].read()?;
            references[1].write(&kernel.warps(0..2, || input.mul(&input))?)
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 1 }]).unwrap();
        let mesh = mesh(2);
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let options = Options::default().with_peers(plan);
        let verified = kernel.definition().verify().unwrap();
        let schedule = KernelSchedule::default();
        let explicit = options.clone().with_loop_schedule(choice);
        let context = Context::new();
        let module = Compiler.module(&context, &verified, &target, &explicit, &schedule).unwrap();
        let _: [_; 4] = named_operations(&module, "scf.while");
        assert_serializes(&module);

        // The remaining explicit choices of the ordinary family change the launch.
        let work = LoopWork::new(&verified).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(256).unwrap();

        let dynamic = Schedule::ordinary(&work).with_dynamic_grid().unwrap();

        // SAFETY: This schedule is only checked and never launched.
        let limits = unsafe { Schedule::ordinary(&work).with_register_limits([192, 64]) }.unwrap();
        for choice in [dynamic, limits] {
            let options = options.clone().with_loop_schedule(choice);
            assert!(matches!(
                Compiler.module(&context, &verified, &target, &options, &schedule).unwrap_err().into_cause(),
                Error::Unsupported { operation: "peer protocol", reason }
                    if reason == "native peer bodies require an ordinary launch without register limits, tensor maps, \
                                  bulk stores or assertions",
            ));
        }
    }

    #[test]
    fn test_peer_plan_buffer_layout() {
        // The runtime sees the input, counters, output and counters again. Four words precede their addresses.
        let kernel = pair(DataType::F32, 4);
        let mesh = mesh(2);
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let array = ArrayType::new_static(DataType::F32, [4]);
        let metadata = ArrayType::new_static(DataType::U64, [12]);
        assert_eq!(
            plan.buffer_layout(vec![(0, array.clone()), (1, array.clone())], 1),
            [(0, array.clone()), (2, array), (4, metadata)],
        );
    }

    #[test]
    fn test_peer_plan_emit() {
        let kernel = pair(DataType::F32, 4);
        let mesh = mesh(2);
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_peers(plan);
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

        // Ordinary accesses have ordering zero. Loads of the kernel arguments are not part of the protocol.
        let atomics = |name: &str| {
            let mut accesses = operations(&module);
            accesses.retain(|operation| {
                operation.name().as_str() == Ok(name)
                    && operation.integer_attribute("ordering").is_ok_and(|ordering| ordering.signless_value() != 0)
            });
            accesses
        };

        // Each rank releases two words after its body and one before it returns. Every release has system scope and
        // follows a join of the whole block, so it publishes the writes of all threads.
        let stores = atomics("llvm.store");
        let values = stores.iter().map(|store| integer_constant(store.operand_value(0).unwrap())).collect::<Vec<_>>();
        assert_eq!(values, [1; 6]);
        for store in &stores {
            assert_eq!(store.integer_attribute("ordering").unwrap().signless_value(), 5);
            assert!(!store.has_attribute("syncscope"));
            let leader = store.parent_operation().unwrap().unwrap();
            let statements = leader.parent_block().unwrap().unwrap().operations().unwrap();
            let statements = statements.map(Result::unwrap).collect::<Vec<_>>();
            let position = statements.iter().position(|statement| *statement == leader).unwrap();
            assert!(statements[..position].iter().any(|statement| statement.name().as_str() == Ok("gpu.barrier")));
        }

        // Both waits of each rank acquire one word per sender and trap once their polls run out.
        let loads = atomics("llvm.load");
        assert_eq!(loads.len(), 8);
        for load in &loads {
            assert_eq!(load.integer_attribute("ordering").unwrap().signless_value(), 4);
            assert!(!load.has_attribute("syncscope"));
        }
        let _: [_; 4] = named_operations(&module, "scf.while");

        // The output address belongs to the other device in the pair.
        let [other] = named_operations(&module, "arith.xori");
        assert_eq!(integer_constant(other.operand_value(1).unwrap()), 1);
        assert_eq!(producer(other.operand_value(0).unwrap()).name().as_str(), Ok("arith.trunci"));
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_emit_blocks() {
        let kernel = add_rows::definition(&ArrayType::new_static(DataType::U32, [4, 8])).unwrap();
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(2), [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        assert_eq!(plan.counter_words(), 5);

        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_peers(plan);
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

        // Each block publishes its writes with system scope and then adds one to the word after the four semaphores.
        let [fence] = named_operations(&module, "llvm.fence");
        let [update] = named_operations(&module, "llvm.atomicrmw");
        assert_eq!(fence.integer_attribute("ordering").unwrap().signless_value(), 5);
        assert_eq!(update.integer_attribute("bin_op").unwrap().signless_value(), 1);
        assert_eq!(integer_constant(update.operand_value(1).unwrap()), 1);
        assert_eq!(fence.parent_block().unwrap(), update.parent_block().unwrap());
        for operation in [fence, update] {
            assert!(!operation.has_attribute("syncscope"));
        }
        let address = producer(producer(update.operand_value(0).unwrap()).operand_value(0).unwrap());
        assert_eq!(integer_constant(address.operand_value(1).unwrap()), 16);

        // Only block zero waits for all four blocks. The signals of its rank come afterwards in the same branch.
        let [grid, _, _, _, _] = named_operations(&module, "scf.while");
        let thread = grid.parent_operation().unwrap().unwrap();
        let leader = thread.parent_operation().unwrap().unwrap();
        let block = producer(leader.operand_value(0).unwrap());
        assert_eq!(block.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(integer_constant(block.operand_value(1).unwrap()), 0);
        let statements = thread.parent_block().unwrap().unwrap().operations().unwrap();
        let statements = statements.map(|statement| statement.unwrap().name().as_str().unwrap().to_owned());
        let expected = ["scf.if", "gpu.barrier", "scf.if", "scf.if", "scf.yield"];
        assert_eq!(statements.filter(|name| !name.starts_with("arith.")).collect::<Vec<_>>(), expected);
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_emit_wgmma() {
        const ROWS: usize = 64;
        const COLUMNS: usize = 16;
        const DEPTH: usize = 64;
        const STEPS: usize = 3;
        const CONTRACTED: usize = STEPS * DEPTH;

        // This ports `collective_matmul_mgpu.py` of Pallas to two devices and compiles it for SM90 without a device.
        // The left matrix is split by rows, each rank has its own right matrix, and the last input is the rank.
        let whole = |data_type, shape: [usize; 2], access| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, shape), access).unwrap()
        };
        let parameters = vec![
            whole(DataType::BF16, [ROWS, CONTRACTED], KernelParameterAccess::ReadOnly),
            whole(DataType::BF16, [CONTRACTED, COLUMNS], KernelParameterAccess::ReadOnly),
            whole(DataType::I32, [1, 1], KernelParameterAccess::ReadOnly),
            whole(DataType::BF16, [ROWS, CONTRACTED], KernelParameterAccess::WriteOnly),
            whole(DataType::BF16, [ROWS, CONTRACTED], KernelParameterAccess::WriteOnly),
            whole(DataType::BF16, [2 * ROWS, COLUMNS], KernelParameterAccess::WriteOnly),
        ];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let target = Target::new(9, 0).unwrap().with_threads_per_block(128).unwrap();
        let target = target.with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, &target, |kernel, references, _| {
            let [left, right, rank, sent, received, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let first = rank.read()?.reshape([])?.equal(&context.scalar::<i32>(0)?)?.broadcast_to([ROWS, COLUMNS])?;
            let second = first.not()?;

            // A WGMMA product returns its sum, so the kernel has no separate wait that a store could precede. Each
            // rank therefore stores a left tile on the other device before the product that reads the tile.
            for (left, next, masks) in [(left, Some(sent), [&first, &second]), (received, None, [&second, &first])] {
                let mut sum = None;
                for step in 0..STEPS {
                    let range = step * DEPTH..(step + 1) * DEPTH;
                    let tile = left.slice_ranges(&[None, Some(range.clone())])?.read()?;
                    let right_tile = right.slice_ranges(&[Some(range.clone()), None])?.read()?;
                    if let Some(next) = next {
                        next.slice_ranges(&[None, Some(range)])?.write(&tile)?;
                    }

                    let product = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: step > 0 });
                    let inputs = sum.into_iter().chain([tile, right_tile]).collect::<Vec<_>>();
                    sum = Some(context.bind(product, vec![], &inputs)?.remove(0));
                }

                // Each product fills the row block of the rank that owns its shard.
                let result = sum.unwrap().convert_element_type(DataType::BF16)?;
                for (rows, mask) in [0..ROWS, ROWS..2 * ROWS].into_iter().zip(masks) {
                    context.masked_store(&output.slice_ranges(&[Some(rows), None])?, &result, mask)?;
                }

                if let Some(next) = next {
                    kernel.exchange(&[next], &[received])?;
                }
            }
            Ok(())
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 3 }]).unwrap();

        let signals = [1, 0].map(|rank| [PeerSignal::Single { rank, semaphore: 0, count: 1 }]);
        let (source, destination) = (PeerWindow::new(3, 0), PeerWindow::new(4, 0));
        let steps = [0, 1].map(|rank| {
            [
                PeerStep::Run,
                PeerStep::Signal(&signals[rank]),
                PeerStep::Wait { semaphore: 0, count: 1 },
                PeerStep::Load { rank, source, destination, elements: ROWS * CONTRACTED },
                PeerStep::Run,
            ]
        });
        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, [&steps[0], &steps[1]]).unwrap();

        // Every rank holds the product of all rows with its own right matrix. All elements are between -1 and 1, so the
        // sums are exact in `BF16`.
        let elements = |count: usize, seed: usize| -> Vec<f32> {
            (0..count)
                .map(|index| ((((index ^ seed) as u32).wrapping_mul(0x9e37_79b1) >> 16) % 3) as f32 - 1.0)
                .collect()
        };
        let matrix = |columns: usize, elements: &[f32]| {
            let elements = elements.iter().map(|&element| bf16::from_f32(element)).collect::<Vec<_>>();
            Array::matrix(elements.len() / columns, columns, elements).unwrap()
        };
        let left = [1, 2].map(|seed| elements(ROWS * CONTRACTED, seed));
        let right = [3, 4].map(|seed| elements(CONTRACTED * COLUMNS, seed));
        let inputs = [0, 1].map(|rank| {
            let index = Array::matrix(1, 1, vec![rank as i32]).unwrap();
            [matrix(CONTRACTED, &left[rank]), matrix(COLUMNS, &right[rank]), index]
        });
        let outputs = protocol.interpret([&inputs[0], &inputs[1]], 1).unwrap();
        for (outputs, right) in outputs.iter().zip(&right) {
            let product = left.iter().flat_map(|left| left.chunks(CONTRACTED)).flat_map(|row| {
                (0..COLUMNS).map(move |column| {
                    row.iter().zip(right[column..].iter().step_by(COLUMNS)).map(|(left, right)| left * right).sum()
                })
            });
            assert_eq!(outputs[2], matrix(COLUMNS, &product.collect::<Vec<f32>>()));
        }

        let options = Options::default().with_loop_schedule(choice).with_peers(PeerPlan::new(&protocol).unwrap());
        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

        // Each step issues and commits four instructions of depth 16. At the exchange point between the two products,
        // each rank waits for the shard of the other one. Both ranks wait again before the kernel returns.
        let _: [_; 24] = named_operations(&module, "nvvm.wgmma.commit.group.sync.aligned");
        let names = operations(&module).into_iter().map(|operation| operation.name().as_str().unwrap().to_owned());
        let names = names.filter(|name| matches!(name.as_str(), "nvvm.wgmma.mma_async" | "scf.while"));
        let names = names.collect::<Vec<_>>();
        let groups = names.chunk_by(|left, right| left == right).map(|group| (group[0].as_str(), group.len()));
        let expected = [("nvvm.wgmma.mma_async", 12), ("scf.while", 2), ("nvvm.wgmma.mma_async", 12), ("scf.while", 2)];
        assert_eq!(groups.collect::<Vec<_>>(), expected);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_peer_steps() {
        fn check<const N: usize>() {
            let target = Target::new(10, 0).unwrap();
            let (kernel, options) = total::<N>(&target);
            let context = Context::new();
            let verified = kernel.definition().verify().unwrap();
            let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
            let operations = operations(&module);

            // Without a reference to the other device of a pair, the body finds its own outputs through its rank.
            let _: [_; 0] = named_operations(&module, "arith.xori");

            // Releases and transfers use pointers to global memory, while the body accesses its arrays through memrefs.
            // It stores a shared snapshot, a shared result and the output on both sides of the point. The block joins
            // before each release and before it uses acquired values. The last phase only retires each rank.
            let mut phases = Vec::new();
            for operation in &operations {
                let ordering = operation.integer_attribute("ordering").map_or(0, |ordering| ordering.signless_value());
                let phase = match operation.name().as_str().unwrap() {
                    "llvm.store" if ordering == 5 => "release",
                    "llvm.load" if ordering == 4 => "acquire",
                    "llvm.load" if operation.has_attribute(llvm::VOLATILE_ATTRIBUTE) => "read partial",
                    "llvm.store" if operation.has_attribute(llvm::VOLATILE_ATTRIBUTE) => "write total",
                    "memref.store" => "body",
                    "gpu.barrier" => "join",
                    _ => continue,
                };
                if phases.last() != Some(&phase) {
                    phases.push(phase);
                }
            }
            let exchange = ["release", "acquire", "join", "read partial", "write total", "join"];
            let retire = ["release", "acquire", "join"];
            let body = ["body", "join"].repeat(3);
            let expected = [body.clone(), exchange.repeat(N), body, retire.repeat(N)].concat();
            assert_eq!(phases, expected);

            assert_serializes(&module);
        }

        check::<2>();
        check::<8>();
    }
}
