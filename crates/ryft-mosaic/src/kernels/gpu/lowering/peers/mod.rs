//! Cross-device execution of a verified [peer protocol](PeerProtocol).
//!
//! All ranks run the same module, which contains the steps of every rank and selects them through the rank of the
//! device. The runs of a rank split its other steps into phases, which surround the single copy of the local body and
//! replace its [exchange points](GpuOperation::Exchange). For each launch, XLA supplies a table with the addresses of
//! all buffers on all ranks.
//!
//! ```text
//!   Steps    …  Run  signal  wait  load-reduce  Run  signal
//!            │       └──────────┬────────────┘       └──┬──┘
//!   Module   phase 0 ─► body ─► phase 1 ─► body ─► … ─► last phase ─► [final rendezvous]
//! ```
//!
//! One block of each rank follows the protocol. All of its threads join before thread zero publishes a signal.
//! One release fence at system scope covers the stores to all receivers. A wait polls with relaxed loads, and one
//! acquire fence on thread zero then makes the preceding writes visible before the rest of the block continues.
//! Splitting a semaphore into one word per sender avoids cross-device atomic updates. A symmetric collective with one
//! all-rank signal can instead add one arrival to every replica of the first counter word. The release reduction
//! replaces the release fence and ordinary stores. An alias fence orders the multicast update before the same thread
//! starts polling its local replica.
//!
//! ```text
//!                      Rank 0                                 Rank 1
//!              ┌────────────────────┐                 ┌────────────────────┐
//!   Semaphore  │ sender 0  sender 1 │                 │ sender 0  sender 1 │
//!              ├────────────────────┤                 ├────────────────────┤
//!   Rendezvous │    –      sender 1 │                 │ sender 0     –     │
//!              └────────────────────┘                 └────────────────────┘
//! ```
//!
//! Each word grows monotonically. A wait for `n` after consuming `m` arrivals succeeds when the sum reaches `m + n`.
//! Sampling the words at different times can delay success but cannot invent an arrival. The verifier checks all
//! sender orders, bounds each sum by `u32::MAX` and proves progress with one local program per rank. The final
//! rendezvous uses the last row. It prevents a rank from returning while another rank could still read or write its
//! buffers, and exists only if the protocol [requires it](PeerProtocol::requires_final_rendezvous). A wait traps after
//! about eight seconds, so the signals that it needs must arrive within that time.
//!
//! A multicast address is a virtual alias of the ordinary address of each copy. Two accesses through different aliases
//! need an alias fence on the path that orders them. If any transfer uses a multicast address, thread zero fences
//! before every signal, which covers all accesses of other ranks and those of this rank after the next wait. The whole
//! block fences only when a rank might use both addresses of the same bytes without a signal and a wait in between.
//! If thread zero has already fenced for a signal, a barrier of the block replaces that fence. The body counts as a
//! use of every output. An update in place through a multicast address needs one more fence between the reads and the
//! writes of each thread. Transfers that several blocks share only use ordinary addresses.
//!
//! Several blocks can take part in two ways. Each block counts its arrival in one local word, and the last one
//! acquires all earlier writes and performs the remaining steps of its rank. All other blocks exit. No block waits for
//! another one, so a launch can have more blocks than the device can hold at once.
//!
//! ```text
//!   Grid of Blocks      Every Block   body ─► arrive
//!                       Last Block              └─► phase 1 ─► [final rendezvous]
//!
//!   Leading Transfers   Every Block   its share ─► arrive
//!                       Last Block                   └─► rest of phase 0 ─► body ─► phase 1 ─► …
//! ```
//!
//! - **Grid of Blocks:** Every block runs a program of the kernel. The protocol must start with the run and cannot
//!   have exchange points, because a block cannot wait for one that might still be unscheduled.
//! - **Leading Transfers:** A kernel with one block gets additional blocks for the transfers before its first run,
//!   signal or wait. They read inputs that are ready at the launch and write separate ranges, so they need no order.
//!   [`Plan::transfer_blocks`] chooses the number of blocks.

use std::collections::BTreeMap;
use std::sync::Arc;

use ryft_core::{ArrayAddressing, ArrayType, AtomId, DataType, EffectClass};
use ryft_kernels::{
    KernelCallOperation, KernelExtension, KernelSchedule, PeerBinding, PeerBuffer, PeerProtocol, PeerSignal, PeerStep,
    PeerTransfer, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, gpu, llvm, memref, scf};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::module::global_buffer;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Participants, Plan, Storage, append};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::{Error, Options, Target, source_hash};

mod transfers;

/// Number of 64-bit words before the addresses in the pinned XLA collective metadata. The first one is the rank of the
/// device. One row of addresses per physical buffer follows, with the rank varying fastest. If any output is symmetric,
/// a last row holds the multicast address of every buffer.
const HEADER_WORDS: usize = 4;

/// Maximum total size of the inputs that [`PeerPlan::with_symmetric_inputs`] maps. On four and eight B200s, copying this
/// much took clearly less time than exchanging addresses. At 64 MiB, the copy no longer saved time on four.
const MAXIMUM_SYMMETRIC_INPUT_BYTES: usize = 32 << 20;

/// LLVM dialect encoding of the relaxed `AtomicOrdering`, which LLVM calls monotonic.
const RELAXED: i64 = 2;

/// LLVM dialect encoding of the `AtomicOrdering` that acquires.
const ACQUIRE: i64 = 4;

/// LLVM dialect encoding of the `AtomicOrdering` that releases.
const RELEASE: i64 = 5;

/// LLVM dialect encoding of the `AtomicOrdering` that acquires and releases.
const ACQUIRE_RELEASE: i64 = 6;

/// Immutable protocol installed by the peer adapter. The source digest binds the parameter indices and output
/// windows to the definition for which the protocol was verified.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PeerPlan {
    /// SHA-256 digest of the verified kernel definition and its loop pipeline settings. Compiling any other kernel with
    /// this plan is an error.
    source: [u8; 32],

    /// Direct inputs read the preceding rank and direct outputs write the following rank in mesh order.
    /// Receiving a direct output at an exchange switches the remaining reads to this rank's buffer.
    bindings: Arc<[PeerBinding]>,

    /// A symmetric mapping of the counters and the listed ordinary results. An empty list
    /// requests only symmetric counters. With no mapping the counters use ordinary peer addresses.
    symmetric_outputs: Option<Arc<[usize]>>,

    /// Input slots with a symmetric mapping, which requires one of the counters as well. See
    /// [`Self::with_symmetric_inputs`].
    symmetric_inputs: Arc<[usize]>,

    /// Steps of every participating device, indexed by rank.
    programs: Arc<[Program]>,

    /// Number of semaphores. If the protocol [requires a final rendezvous](PeerProtocol::requires_final_rendezvous),
    /// the last one keeps each rank from returning before all others are done.
    semaphores: usize,

    /// Number of blocks that run the body on each rank, or zero if the grid is empty or dynamic.
    blocks: usize,
}

/// Steps of one rank around the single copy of the local body in the generated module.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Program {
    /// Steps before the body, at each of its [exchange points](GpuOperation::Exchange) and after it. Every rank has the
    /// same number of phases, but a phase can be empty.
    phases: Vec<Vec<Step>>,

    /// Number of steps at the start of the first phase that several blocks can share, from [`Self::count_leading`].
    leading: usize,
}

impl Program {
    /// Recognizes equal shards of one gather or reduce-scatter. Rank zero can stand for all ranks only when
    /// substituting the rank in both the windows and the completion protocol gives exactly the other programs.
    fn collective(programs: &[Self]) -> Option<&PeerTransfer> {
        let ranks = programs.len();
        if !(2..=8).contains(&ranks) {
            return None;
        }

        let template = programs[0].leading().next()?;
        let gather = template.reduction().is_none();
        let bytes = template.source().bytes().len();
        let owners = u8::MAX >> (8 - ranks);
        if bytes == 0
            || !bytes.is_multiple_of(16)
            || bytes.checked_mul(ranks).is_none()
            || !matches!(template.source().buffer(), PeerBuffer::Input(_))
            || !matches!(template.destination().buffer(), PeerBuffer::Output(_))
            || template.source().parameter() == template.destination().parameter()
        {
            return None;
        }

        for (rank, program) in programs.iter().enumerate() {
            let [before, exchange, after] = &program.phases[..] else { return None };
            let (transfer, releases, threshold) = match (&before[..], &exchange[..], &after[..]) {
                ([Step::Transfer(t), Step::Signal(s)], [Step::Wait { semaphore: 0, threshold }], []) if gather => {
                    (t, s, *threshold)
                }
                ([Step::Transfer(t)], [], [Step::Signal(s), Step::Wait { semaphore: 0, threshold }]) if !gather => {
                    (t, s, *threshold)
                }
                _ => return None,
            };

            let targets = (0..ranks).filter(|&target| gather || target != rank);
            let releases_sent = releases.iter().map(|r| (r.rank, r.semaphore, r.value));
            if program.leading != 1
                || transfer.position() != (rank, 0)
                || transfer.reduction() != template.reduction()
                || threshold as usize != releases.len()
                || !releases_sent.eq(targets.map(|rank| (rank, 0, 1)))
            {
                return None;
            }

            let source = transfer.source();
            let destination = transfer.destination();
            for (access, first) in [(source, template.source()), (destination, template.destination())] {
                if access.parameter() != first.parameter()
                    || access.buffer() != first.buffer()
                    || access.data_type() != first.data_type()
                {
                    return None;
                }
            }

            let (local, remote) = if gather { (source, destination) } else { (destination, source) };
            if local.owners() != (1 << rank)
                || local.bytes() != (0..bytes)
                || remote.owners() != owners
                || remote.bytes() != (rank * bytes..(rank + 1) * bytes)
            {
                return None;
            }
        }

        Some(template)
    }

    /// Counts the transfers before the first run, signal or wait whose accesses need no order among each other.
    /// The blocks that share them do not synchronize until all of their copies are done, so the count ends at the
    /// first transfer that reads or writes a part of the destination of an earlier one. No transfer that counts writes
    /// what an earlier one reads. Before the first run, a verified protocol only lets a transfer read local inputs,
    /// which never change, and received outputs that an earlier transfer has stored, which end the count.
    fn count_leading(steps: &[Step]) -> usize {
        let mut transfers = Vec::<&PeerTransfer>::new();
        for step in steps {
            let Step::Transfer(transfer) = step else { break };
            let accesses = [transfer.source(), transfer.destination()];
            if transfers.iter().any(|other| accesses.iter().any(|access| access.overlaps(other.destination()))) {
                break;
            }

            transfers.push(transfer);
        }

        transfers.len()
    }

    /// Returns the transfers that several blocks can share.
    fn leading(&self) -> impl Iterator<Item = &PeerTransfer> {
        self.phases[0][..self.leading].iter().map(|step| match step {
            Step::Transfer(transfer) => &**transfer,
            _ => unreachable!("only transfers lead a program"),
        })
    }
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
            let leading = Program::count_leading(&phases[0]);
            programs.push(Program { phases, leading });
        }

        // XLA can reuse the buffers of a rank as soon as its kernel returns.
        let mut count = semaphores.len();
        if protocol.requires_final_rendezvous() {
            for (rank, program) in programs.iter_mut().enumerate() {
                let targets = (0..N).filter(|&target| target != rank);
                let releases = targets.map(|rank| Release { rank, semaphore: count, value: 1 }).collect();
                let last = program.phases.last_mut().unwrap();
                last.push(Step::Signal(releases));
                last.push(Step::Wait { semaphore: count, threshold: (N - 1) as u32 });
            }

            count += 1;
        }

        Ok(Self {
            source: source_hash(&kernel.definition().verify()?)?,
            bindings: kernel.peers().into(),
            symmetric_outputs: None,
            symmetric_inputs: Arc::default(),
            programs: programs.into(),
            semaphores: count,
            blocks: kernel.definition().operation().grid().parallel_count().unwrap_or(0),
        })
    }

    /// Requests a symmetric mapping of the counters and any eligible ordinary results.
    /// A direct equal-shard reduction can multicast its final arrival even without a symmetric result.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the target lacks multimem instructions or no transfer
    /// or final rendezvous can use them.
    pub(crate) fn with_multimem(mut self, target: &Target) -> Result<Self, Error> {
        target.require_ptx("peer protocol", "multimem", (8, 1))?;
        let outputs = self.multimem_outputs(false);
        let collective = self.blocks == 1
            && self.bindings.is_empty()
            && Program::collective(&self.programs).is_some_and(|transfer| transfer.reduction().is_some());
        if outputs.is_empty() && !collective {
            return Err(Error::Unsupported {
                operation: "peer protocol",
                reason: "no transfer can use a symmetric memory mapping".into(),
            });
        }

        self.symmetric_outputs = Some(outputs.into());
        Ok(self)
    }

    /// Adds a symmetric mapping of the inputs that other ranks read to a plan with symmetric counters and more than two
    /// ranks, unless a rank still needs the ordinary address of another buffer on a peer or the inputs exceed
    /// [`MAXIMUM_SYMMETRIC_INPUT_BYTES`].
    ///
    /// XLA exchanges ordinary peer addresses between the ranks in every call but reuses symmetric ones. For an input of
    /// the whole program, it first inserts a copy to collective memory. Without any ordinary peer address, a call skips
    /// the exchange, which takes longer than the copy of a small input. Between two B200s, the copy did not save time.
    pub(crate) fn with_symmetric_inputs(mut self, operation: &KernelCallOperation) -> Self {
        let slots = operation.parameter_slots().collect::<Vec<_>>();
        let parameters = (0..slots.len()).collect::<Vec<_>>();
        let peers = self.peer_buffers(&parameters, slots.len());
        let types = operation.parameter_input_types().collect::<Vec<_>>();
        let mut inputs = Vec::new();
        let mut bytes = 0;
        for (slots, _) in slots.into_iter().zip(peers).filter(|&(_, peer)| peer) {
            match slots {
                (_, Some(output)) if self.symmetric_outputs().contains(&output) => {}
                (Some(input), None) => {
                    let width = ArrayAddressing::element_byte_width_for_data_type(types[input].data_type());
                    bytes += types[input].element_count().unwrap().unwrap() * width;
                    inputs.push(input);
                }
                _ => return self,
            }
        }

        if self.programs.len() > 2 && bytes <= MAXIMUM_SYMMETRIC_INPUT_BYTES {
            self.symmetric_inputs = inputs.into();
        }

        self
    }

    /// Requests a symmetric mapping of the counters and of every ordinary result that another rank can access, which
    /// lets the ranks belong to several processes. XLA maps all other buffers only within one process.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the target lacks multimem instructions or a rank accesses an input of
    /// another one.
    pub(crate) fn with_symmetric_buffers(
        mut self,
        operation: &KernelCallOperation,
        target: &Target,
    ) -> Result<Self, Error> {
        target.require_ptx("peer protocol", "multimem", (8, 1))?;
        let slots = operation.parameter_slots().collect::<Vec<_>>();
        let parameters = (0..slots.len()).collect::<Vec<_>>();
        let peers = self.peer_buffers(&parameters, slots.len());
        let outputs = slots.into_iter().zip(peers).filter(|&(_, peer)| peer).map(|((_, output), _)| output);
        let outputs = outputs.collect::<Option<Vec<_>>>().ok_or_else(|| Error::Unsupported {
            operation: "peer protocol",
            reason: "a device can only access the outputs of devices in other processes, not their inputs".into(),
        })?;

        self.symmetric_outputs = Some(outputs.into());
        Ok(self)
    }

    /// Marks the ordinary buffers that another rank can access. All ranks share a single address table layout,
    /// so even a transfer on just one rank determines the mapping on every rank. A direct input names the buffer
    /// of its source, not the placeholder argument that the body replaces.
    pub(crate) fn peer_buffers(&self, slots: &[usize], buffers: usize) -> Vec<bool> {
        let mut peers = vec![false; buffers];
        for binding in self.bindings.iter() {
            let parameter = match *binding {
                PeerBinding::Input { source, .. } => source,
                PeerBinding::Output { parameter } => parameter,
                _ => unreachable!("peer bindings checked at plan construction"),
            };
            peers[slots[parameter]] = true;
        }

        for (rank, program) in self.programs.iter().enumerate() {
            for step in program.phases.iter().flatten() {
                let Step::Transfer(transfer) = step else { continue };
                for access in [transfer.source(), transfer.destination()] {
                    if access.owners() & !(1 << rank) != 0 {
                        peers[slots[access.parameter()]] = true;
                    }
                }
            }
        }

        peers
    }

    /// Whether the adapter needs a symmetric mapping of the private counter buffer.
    pub(crate) fn symmetric_counters(&self) -> bool {
        self.symmetric_outputs.is_some()
    }

    /// Result slots that need symmetric allocation, before the adapter appends the private counters.
    pub(crate) fn symmetric_outputs(&self) -> &[usize] {
        self.symmetric_outputs.as_deref().unwrap_or_default()
    }

    /// Input slots that need symmetric allocation.
    pub(crate) fn symmetric_inputs(&self) -> &[usize] {
        &self.symmetric_inputs
    }

    /// Number of participating devices in manual mesh order.
    pub(crate) fn ranks(&self) -> usize {
        self.programs.len()
    }

    /// Number of zero-initialized words required on each rank, including those of the final rendezvous. Several blocks
    /// also need one word to count how many of them completed the body or the leading transfers. The array always has
    /// at least one word.
    pub(crate) fn counter_words(&self) -> usize {
        let shared = self.programs.iter().any(|program| program.leading > 0);
        (self.semaphores * self.ranks() + usize::from(self.blocks > 1 || shared)).max(1)
    }

    /// Binds a planning copy of the protocol to the verified product order. The permutation preserves the call,
    /// reference accesses and exchange points, so the same windows and synchronization steps still apply.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the protocol does not belong to the submitted kernel.
    pub(crate) fn reorder(&mut self, source: [u8; 32], ordered: [u8; 32]) -> Result<(), Error> {
        self.validate_source(source)?;
        self.source = ordered;
        Ok(())
    }

    /// Admits a grid of independent blocks per device. A tensor descriptor prepared on the host would still name the
    /// local buffer, so the peer path requires ordinary, directly addressed transfers.
    pub(super) fn validate<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
        schedule: &KernelSchedule,
        plan: &Plan,
    ) -> Result<(), Error> {
        self.validate_source(source_hash(kernel)?)?;
        if self.blocks == 0
            || plan.launch().blocks_per_cluster() != 1
            || plan.channel_groups.is_some()
            || plan.persistent_workers(schedule).is_some()
        {
            return Err(Error::Unsupported {
                operation: "peer protocol",
                reason: "native peer coordination requires a non-empty grid of independent blocks".into(),
            });
        }

        // The last block is known only after every block has run its body.
        if self.blocks > 1 && self.programs.iter().any(|program| !program.phases[0].is_empty()) {
            return Err(Error::Unsupported {
                operation: "peer protocol",
                reason: "a rank with several blocks must run its kernel before any other step".into(),
            });
        }

        // Warp roles and staging choices divide the work within one block. The other explicit choices change the launch
        // itself, which the protocol cannot observe.
        if plan.pairs_products()
            || plan.choices.launch_store().is_some()
            || plan.grid_claim.is_some()
            || plan.choices.register_limits().is_some()
            || plan.tensor_maps(kernel).next().is_some()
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

    /// Adds the device address table to the kernel arguments in `layout`. XLA passes the zeroed counters after the
    /// inputs and again after the outputs, so the slot of every output grows by one and the table follows the second
    /// copy. Only symmetric mappings need the counter argument to compute its offset within the allocation.
    /// XLA also appends a host table, which the kernel ignores.
    pub(super) fn buffer_layout(&self, mut layout: Vec<(usize, ArrayType)>, inputs: usize) -> Vec<(usize, ArrayType)> {
        for (slot, _) in &mut layout[inputs..] {
            *slot += 1;
        }

        let buffers = layout.len() + 2;
        let multicast = usize::from(self.symmetric_counters());
        let words = HEADER_WORDS + buffers * (self.ranks() + multicast);
        if multicast != 0 {
            layout.push((inputs, ArrayType::new_static(DataType::U32, [self.counter_words()])));
        }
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
        (block_id, blocks): (KernelValue<'c, 't>, usize),
        run: impl FnOnce(
            &mut Lowering<'c, 't>,
            &mut DetachedBlock<'c, 't>,
            &[KernelValue<'c, 't>],
            KernelValue<'c, 't>,
        ) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let context = lowering.mlir_context;
        let (&metadata, arguments) = globals.split_last().unwrap();
        let globals = &arguments[..plan.buffer_types.len()];
        let peers = self.peer_buffers(&plan.buffer_indices, globals.len());
        let mut local = vec![None; globals.len() + 2];
        for (buffer, &argument) in globals.iter().enumerate() {
            if !peers[buffer] {
                local[buffer + usize::from(buffer >= inputs)] = Some(argument);
            }
        }

        let mut memory = PeerMemory {
            local,
            metadata,
            ranks: self.ranks(),
            counters: inputs,
            parameters: plan.buffer_indices.clone(),
            buffers: globals.len() + 2,
            offsets: Vec::new(),
            multicast: false,
        };

        let first = lowering.index(block, 0)?;
        let rank = memory.word(lowering, block, first)?;
        let rank = append(block, arith::trunci(rank, context.signless_integer_type(32), location)?)?;

        // The binding marks these outputs before the number of blocks is known. The runtime then expects their offsets
        // even when shared transfers use ordinary addresses. A multicast signal still needs an alias fence.
        let shared = self.blocks == 1 && blocks > 1;
        if self.symmetric_counters() {
            memory.map_buffers(lowering, block, rank, arguments, &self.symmetric_inputs, self.symmetric_outputs())?;
        }

        memory.multicast = !self.symmetric_outputs().is_empty() && !self.multimem_outputs(shared).is_empty();

        // A direct input of rank r reads from r − 1, and a direct output writes to r + 1. Both name the
        // same neighbor in a pair. Only the physical output slots shift for the private counter input.
        let mut globals = globals.to_vec();
        let mut redirect = |lowering: &Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>, parameter, slot, owner| {
            let buffer = plan.buffer_indices[parameter];
            globals[buffer] = memory.buffer(lowering, block, slot, owner, &plan.buffer_types[buffer])?;
            Ok::<(), Error>(())
        };

        if !self.bindings.is_empty() {
            let ranks = lowering.index(block, self.ranks())?;
            let local = append(block, arith::index_castui(rank, context.index_type(), location)?)?;
            for binding in self.bindings.iter() {
                let (parameter, slot, distance) = match *binding {
                    PeerBinding::Input { parameter, source } => {
                        (parameter, plan.buffer_indices[source], self.ranks() - 1)
                    }
                    PeerBinding::Output { parameter } => (parameter, plan.buffer_indices[parameter] + 1, 1),
                    _ => unreachable!("peer bindings checked at plan construction"),
                };

                let distance = lowering.index(block, distance)?;
                let shifted = append(block, arith::addi(local, distance, location)?)?;
                let owner = append(block, arith::remui(shifted, ranks, location)?)?;
                redirect(lowering, block, parameter, slot, owner)?;
            }
        }

        // While the body is paused another rank can access a shared output. Use the same address in the body
        // and the transfers to preserve aliasing. Local outputs already use the argument in both places.
        if self.programs[0].phases.len() > 2 {
            let owner = append(block, arith::index_castui(rank, context.index_type(), location)?)?;
            for (parameter, &buffer) in plan.buffer_indices.iter().enumerate() {
                if buffer >= inputs && peers[buffer] && !self.bindings.contains(&PeerBinding::Output { parameter }) {
                    redirect(lowering, block, parameter, buffer + 1, owner)?;
                }
            }
        }

        // A local window of rank zero denotes the device's own argument in every instantiation. A table
        // lookup of owner zero there would instead read or write the wrong rank.
        let collective = Program::collective(&self.programs).filter(|transfer| {
            let (source, destination) = (transfer.source(), transfer.destination());
            let (local, remote) =
                if transfer.reduction().is_none() { (source, destination) } else { (destination, source) };
            self.blocks == 1
                && self.bindings.is_empty()
                && memory.local[memory.slot(local)].is_some()
                && memory.local[memory.slot(remote)].is_none()
        });

        if shared {
            if let Some(transfer) = collective {
                // A single leading transfer starts at block zero.
                memory.transfer(lowering, block, transfer, Some((block_id, blocks)), Some(rank))?;
            } else {
                memory.leading_transfers(lowering, block, rank, &self.programs, (block_id, blocks))?;
            }
        }

        let collective = if collective.is_some() {
            let owner = append(block, arith::index_castui(rank, context.index_type(), location)?)?;
            let local = memory.address_on(lowering, block, memory.counters, owner)?;
            let sender = PeerMemory::rank_offset(lowering, block, rank, size_of::<u32>())?;
            Some(Rank::Collective { id: rank, local, sender })
        } else {
            None
        };

        lowering.peers = Some(PeerSteps {
            bindings: self.bindings.clone(),
            programs: self.programs.clone(),
            memory,
            rank,
            phase: 0,
            shared,
            collective,
        });

        // The body does not depend on which block runs it. A grid with a single point always runs at index zero.
        if shared {
            let last = self.last_block(lowering, block, blocks)?;
            let first = lowering.index(block, 0)?;
            return lowering.when_active(block, last, |lowering, body| {
                lowering.peer_steps(body)?;
                run(lowering, body, &globals, first)?;
                lowering.peer_steps(body)
            });
        }

        lowering.peer_steps(block)?;
        run(lowering, block, &globals, block_id)?;
        debug_assert_eq!(lowering.peers.as_ref().unwrap().phase + 1, self.programs[0].phases.len());
        if self.blocks == 1 {
            return lowering.peer_steps(block);
        }

        // The last block to finish takes over all remaining steps for its rank.
        let last = self.last_block(lowering, block, self.blocks)?;
        lowering.when_active(block, last, |lowering, body| lowering.peer_steps(body))
    }

    /// Counts the arrival of the calling block in the last counter word of this rank and returns whether it is the last
    /// of `blocks` arrivals. A launch counts either its completed bodies or its shared transfers. XLA zeroes the word
    /// before every call, also after one that failed.
    fn last_block<'c, 't>(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        blocks: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = lowering.location;
        let context = lowering.mlir_context;
        let PeerSteps { memory, rank, .. } = lowering.peers.as_ref().unwrap();
        let owner = append(block, arith::index_castui(*rank, context.index_type(), location)?)?;
        let base = memory.address_on(lowering, block, memory.counters, owner)?;
        let offset = lowering.integer(block, 64, ((self.counter_words() - 1) * size_of::<u32>()) as u64)?;
        let address = append(block, arith::addi(base, offset, location)?)?;
        let count = append(block, llvm::inttoptr(address, context.llvm_pointer_type(1)?, location)?)?;
        PeerMemory::complete(lowering, block, count, blocks)
    }

    /// Checks the identity of the definition before using its verified peer bindings.
    fn validate_source(&self, source: [u8; 32]) -> Result<(), Error> {
        if self.source != source {
            return Err(Error::Invalid { message: "peer protocol belongs to a different kernel".into() });
        }

        Ok(())
    }
}

impl Plan {
    /// Chooses how many blocks share the leading transfers of a kernel with a single block and explains the choice for
    /// the compilation report. Returns [`None`] if no rank has such transfers or the kernel itself has several blocks.
    ///
    /// All ranks launch the same number of blocks, which the rank with the most work determines. The count never
    /// exceeds the processors of the target. Every block of the launch reserves the registers and the shared memory of
    /// the body. On a whole device, each processor can hold one of them. On a part of a device (MIG), some blocks run
    /// later, which costs time but is safe because no block waits for another.
    ///
    /// The last block to arrive runs the body. This requires that neither the body nor its cleanup depends on the index
    /// of the block. A body with a single grid point only gets this index from the compiler, which replaces it with
    /// zero. Native code can read the index itself, and the cleanup of tensor memory runs in every block of a launch,
    /// so such bodies keep a single block.
    pub(crate) fn transfer_blocks(
        &self,
        peers: &PeerPlan,
        target: &Target,
        schedule: &KernelSchedule,
    ) -> Option<(usize, String)> {
        // Below both sizes, the arrival of the blocks and the launch of a larger grid cost more than they save on four
        // B200. A block waits for each round of its loads from other devices, but not for its stores.
        const MINIMUM_STORED_BYTES: usize = 256 * 1024;
        const MINIMUM_LOADED_BYTES: usize = 32 * 1024;

        if peers.blocks != 1 || peers.programs.iter().all(|program| program.leading == 0) {
            return None;
        }

        let threads = self.launch().threads_per_block() as usize;
        let workers = target
            .processors()
            .map(|count| schedule.persistent_workers().map_or(count, |workers| count.min(workers.get())));
        let [mut stored, mut loaded, mut groups] = [0; 3];
        for (rank, program) in peers.programs.iter().enumerate() {
            let mut work = [0; 3];
            for transfer in program.leading() {
                let sources = (transfer.source().owners() & !(1 << rank)).count_ones() as usize;
                work[0] += transfer.destination().bytes().len();
                work[1] += sources * transfer.source().bytes().len();
                work[2] += transfers::groups(transfer, false, threads, workers.unwrap_or(1)).1;
            }

            stored = stored.max(work[0]);
            loaded = loaded.max(work[1]);
            groups = groups.max(work[2]);
        }

        let limit = if self.uses_tmem {
            Err("the body uses tensor memory")
        } else if self.choices.native_code() {
            Err("the body can contain native code")
        } else if stored < MINIMUM_STORED_BYTES && loaded < MINIMUM_LOADED_BYTES {
            Err("the transfers are too short to share")
        } else {
            workers.ok_or("the target has an unknown number of processors")
        };

        let (blocks, reason) = match limit {
            Ok(limit) => {
                let blocks = limit.min(groups);
                let multicast = !peers.symmetric_outputs().is_empty()
                    && peers
                        .programs
                        .iter()
                        .flat_map(Program::leading)
                        .any(|transfer| transfers::multimem_access(transfer, peers.ranks()).is_some());

                let ordinary = blocks > 1 && multicast;
                (blocks, if ordinary { ", through ordinary instead of multicast addresses" } else { "" }.to_owned())
            }
            Err(reason) => (1, format!(", because {reason}")),
        };

        let unit = if blocks == 1 { "block" } else { "blocks" };
        Some((blocks, format!("{blocks} {unit} to store {stored} and load {loaded} bytes before the body{reason}")))
    }
}

/// Position in the protocol while the body is emitted.
pub(super) struct PeerSteps<'c, 't> {
    /// Direct bindings whose outputs still name the following rank until their exchange.
    bindings: Arc<[PeerBinding]>,

    /// Steps of every rank.
    programs: Arc<[Program]>,

    /// Addresses of the counters and of every parameter on every rank.
    memory: PeerMemory<'c, 't>,

    /// Rank of the device that runs the module.
    rank: KernelValue<'c, 't>,

    /// Index of the next phase in every [`Program`].
    phase: usize,

    /// Whether all blocks have already executed the leading transfers of every [`Program`].
    shared: bool,

    /// Dynamic rank when all devices can execute the same program.
    collective: Option<Rank<'c, 't>>,
}

/// A fixed rank inside a branch or the rank of the device in a shared collective program.
#[derive(Clone, Copy)]
enum Rank<'c, 't> {
    /// The rank selected by the enclosing branch, known at lowering time.
    Fixed(usize),

    /// The runtime rank and semaphore addressing information for a shared collective program.
    Collective {
        /// Zero-based rank in the device mesh.
        id: KernelValue<'c, 't>,

        /// Counter buffer on this device, used for waits.
        local: KernelValue<'c, 't>,

        /// Byte offset of the word this rank writes in each receiver's semaphore.
        sender: KernelValue<'c, 't>,
    },
}

impl<'c, 't> Lowering<'c, 't> {
    /// Joins the block and runs the next phase of the protocol in the middle of the body. A received peer output then
    /// names the tile that the preceding rank wrote here. Verification requires a whole entry parameter, so changing
    /// its backing buffer preserves the bounds and strides of every subsequent read.
    pub(super) fn peer_exchange(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        parameters: &[AtomId],
        received: &[AtomId],
        values: &mut [Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        self.barrier(block)?;
        self.peer_steps(block)?;

        let peers = self.peers.as_ref().unwrap();
        for &binding in peers.bindings.iter() {
            let PeerBinding::Output { parameter } = binding else { continue };
            let input = parameters[parameter];
            if !received.contains(&input) {
                continue;
            }

            let Some(Lowered::Reference(reference)) = &mut values[input.index()] else { unreachable!() };
            let owner = append(block, arith::index_castui(peers.rank, self.mlir_context.index_type(), self.location)?)?;
            let slot = plan.buffer_indices[parameter] + 1;
            let local = peers.memory.buffer(self, block, slot, owner, &reference.buffer.r#type)?;
            reference.buffer.storage = Storage::Global(local);
        }

        Ok(())
    }

    /// Emits the next phase of every rank. The whole block takes the branch of its rank, so the phases of two ranks can
    /// have different barrier counts.
    fn peer_steps(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let mut peers = self.peers.take().unwrap();
        if let Some(rank) = peers.collective {
            let program = &peers.programs[0];
            if !program.phases[peers.phase].is_empty() {
                peers.memory.steps(self, block, rank, program, peers.phase, peers.shared)?;
            }
        } else {
            for (id, program) in peers.programs.iter().enumerate() {
                if !program.phases[peers.phase].is_empty() {
                    let value = self.integer(block, 32, id as u64)?;
                    let active = append(
                        block,
                        arith::cmpi(peers.rank, value, IntegerComparisonPredicate::Equal, self.location)?,
                    )?;
                    self.when_active(block, active, |lowering, block| {
                        peers.memory.steps(lowering, block, Rank::Fixed(id), program, peers.phase, peers.shared)
                    })?;
                }
            }
        }

        peers.phase += 1;
        self.peers = Some(peers);
        Ok(())
    }
}

/// Device address table for a single launch. The counters always use the final input slot.
struct PeerMemory<'c, 't> {
    /// Buffer of 64-bit words with a header of [`HEADER_WORDS`] words, followed by one row of device addresses per
    /// physical buffer. The first word is the rank of this device.
    metadata: KernelValue<'c, 't>,

    /// Number of participating devices, which is the length of each address row and the number of words per semaphore.
    ranks: usize,

    /// Row of the counter buffer in the address table. It equals the number of ordinary inputs, so the rows of the
    /// outputs start right after it.
    counters: usize,

    /// Physical buffer of each kernel parameter before the counters are inserted.
    parameters: Vec<usize>,

    /// Physical buffer count including both occurrences of the aliased counter array.
    buffers: usize,

    /// Original arguments for local buffers, indexed by physical slot. Their address table entries are null,
    /// including the entry for this rank.
    local: Vec<Option<KernelValue<'c, 't>>>,

    /// Byte offsets of symmetric buffers from the base of their allocations, keyed by physical slot. The address table
    /// contains only the bases, for ordinary addresses as well as for multicast addresses.
    offsets: Vec<(usize, KernelValue<'c, 't>)>,

    /// Whether a transfer of any rank uses a multicast address.
    multicast: bool,
}

impl<'c, 't> PeerMemory<'c, 't> {
    /// Wraps a physical buffer from the address table. Even a local buffer accessed by a peer cannot inherit
    /// the original kernel argument's alias assumptions.
    fn buffer(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        slot: usize,
        owner: KernelValue<'c, 't>,
        r#type: &ArrayType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let context = lowering.mlir_context;
        let address = self.address_on(lowering, block, slot, owner)?;
        let pointer = append(block, llvm::inttoptr(address, context.llvm_pointer_type(0)?, lowering.location)?)?;
        global_buffer(context, block, pointer, r#type, None, lowering.location)
    }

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
        if let Some(argument) = self.local[slot] {
            let pointer = append(block, memref::extract_aligned_pointer_as_index(argument, lowering.location)?)?;
            let word = lowering.mlir_context.signless_integer_type(64);
            return append(block, arith::index_castui(pointer, word, lowering.location)?);
        }

        let index = lowering.index(block, HEADER_WORDS + slot * self.ranks + rank)?;
        let base = self.word(lowering, block, index)?;
        self.parameter_address(lowering, block, slot, base)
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
        let base = self.word(lowering, block, index)?;
        self.parameter_address(lowering, block, slot, base)
    }

    /// Computes the byte offset of one equal-sized shard or one sender word.
    fn rank_offset(
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        rank: KernelValue<'c, 't>,
        bytes: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let word = lowering.mlir_context.signless_integer_type(64);
        let rank = append(block, arith::extui(rank, word, lowering.location)?)?;
        let stride = lowering.integer(block, 64, bytes as u64)?;
        append(block, arith::muli(rank, stride, lowering.location)?)
    }

    /// Returns the address of a sender's word in one semaphore of the counter buffer at `base`. The symmetric
    /// one-shot gather combines all senders in word zero with a multicast reduction.
    fn counter(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        semaphore: usize,
        sender: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let bytes = (semaphore * self.ranks + sender) * size_of::<u32>();
        let offset = lowering.integer(block, 64, bytes as u64)?;
        let address = append(block, arith::addi(base, offset, lowering.location)?)?;
        append(block, llvm::inttoptr(address, lowering.mlir_context.llvm_pointer_type(1)?, lowering.location)?)
    }

    /// Divides the leading transfers of every rank among all blocks of the launch.
    ///
    /// No block waits for another one here or while it [counts its arrival](PeerPlan::last_block). Each block can
    /// therefore finish even if the device cannot hold all of them at once, and one block always arrives last.
    /// It alone executes the steps that wait for other ranks. A rank without leading transfers only counts arrivals.
    ///
    /// The transfers of a rank do not touch each other's destinations, so they need no order. They use ordinary
    /// addresses, like the body. The start of a kernel orders all earlier accesses to its buffers, even through
    /// another address of the same memory (PTX ISA, sections 8.9.4 and 8.9.5). Fences between these copies and later
    /// multicasts can wait until the last arrival, because an alias fence applies to everything that precedes it in
    /// causality order, including the copies of other blocks.
    fn leading_transfers(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        rank: KernelValue<'c, 't>,
        programs: &[Program],
        (block_id, blocks): (KernelValue<'c, 't>, usize),
    ) -> Result<(), Error> {
        let location = lowering.location;
        let threads = lowering.synchronization[0].participants().get() as usize;
        for (id, program) in programs.iter().enumerate().filter(|(_, program)| program.leading > 0) {
            let value = lowering.integer(block, 32, id as u64)?;
            let active = append(block, arith::cmpi(rank, value, IntegerComparisonPredicate::Equal, location)?)?;
            lowering.when_active(block, active, |lowering, block| {
                // Continue the cyclic assignment across transfers, so that short ones do not all go to the first block.
                let mut assigned = 0;
                for transfer in program.leading() {
                    let shift = lowering.index(block, (blocks - assigned % blocks) % blocks)?;
                    let size = lowering.index(block, blocks)?;
                    let index = append(block, arith::addi(block_id, shift, location)?)?;
                    let index = append(block, arith::remui(index, size, location)?)?;
                    self.transfer(lowering, block, transfer, Some((index, blocks)), None)?;
                    assigned += transfers::groups(transfer, false, threads, blocks).1;
                }

                Ok(())
            })?;
        }

        Ok(())
    }

    /// Emits the steps of `rank` in one phase of its program. If `shared` is set, all blocks have already executed the
    /// leading transfers.
    ///
    /// Each release follows a full block join, and each wait precedes one. The default LLVM scope of atomics and fences
    /// is the entire system. Reducing the scope to a device would lose visibility across ranks.
    fn steps(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        rank: Rank<'c, 't>,
        program: &Program,
        phase: usize,
        shared: bool,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let leading = if phase == 0 && shared { program.leading } else { 0 };

        // Accesses that no alias fence has ordered with later ones. A body before this phase can access every output
        // through its ordinary address, and so do shared transfers.
        let mut ordinary = phase > 0 || leading > 0;
        let mut unordered = Vec::<&PeerTransfer>::new();

        // Thread zero has fenced all accesses so far, but the other threads have not joined it since. A barrier then
        // orders these accesses for all threads, without another fence.
        let mut fenced = false;

        // The address table does not change during a launch. Reading the addresses of the counters before the first
        // step keeps these loads out of the time between the last transfer and its signal. The verified collective
        // has one signal and one wait on semaphore zero. The counter offset exists only when the adapter supplied
        // symmetric counter mappings. Shared transfers use unicast data addresses but retain the counter mapping.
        let broadcast =
            matches!(rank, Rank::Collective { .. }) && self.offsets.iter().any(|&(slot, _)| slot == self.counters);
        let recipients = if broadcast { 0 } else { self.ranks };
        let counters = (0..recipients)
            .map(|rank| self.address(lowering, block, self.counters, rank))
            .collect::<Result<Vec<_>, _>>()?;

        for step in &program.phases[phase][leading..] {
            match step {
                Step::Signal(releases) => {
                    block.append_operation(gpu::barrier(None, location)?)?;
                    lowering.with_participants(block, Participants::FirstThread, |lowering, first| {
                        // A peer can observe a direct write through a different mapping of a symmetric buffer. It can
                        // also overwrite what this rank has just read through another mapping.
                        if self.multicast {
                            lowering.fence_alias(first)?;
                        }

                        if broadcast {
                            // Thread zero publishes the entire block with one system release. Only this collective uses
                            // word zero, and XLA supplies zeroed counters on each invocation.
                            let slot = self.counters;
                            let index = lowering.index(first, HEADER_WORDS + self.buffers * self.ranks + slot)?;
                            let allocation = self.word(lowering, first, index)?;
                            let address = self.parameter_address(lowering, first, slot, allocation)?;
                            let pointer = self.counter(lowering, first, address, 0, 0)?;
                            let one = lowering.integer(first, 32, 1)?;
                            lowering.inline_assembly(
                                first,
                                "multimem.red.release.sys.global.add.u32 [$1], $0;",
                                "=r,l,0,~{memory}",
                                &[pointer, one],
                                one.r#type()?,
                            )?;

                            // The wait polls this counter through the local unicast alias.
                            return lowering.fence_alias(first);
                        }

                        // One fence makes each of the following relaxed stores publish the preceding writes.
                        lowering.fence_system(first, RELEASE)?;
                        for (index, release) in releases.iter().enumerate() {
                            let (base, sender) = match rank {
                                Rank::Fixed(id) => (counters[release.rank], id),
                                Rank::Collective { id, sender, .. } => {
                                    // The final rendezvous skips this rank. Its i-th target is i before the skipped
                                    // rank and i + 1 from there on, preserving release order.
                                    let base = if releases.len() == self.ranks {
                                        counters[index]
                                    } else {
                                        let i = lowering.integer(first, 32, index as u64)?;
                                        let lt = IntegerComparisonPredicate::UnsignedLessThan;
                                        let before = append(first, arith::cmpi(i, id, lt, location)?)?;
                                        let select =
                                            arith::select(before, counters[index], counters[index + 1], location)?;
                                        append(first, select)?
                                    };
                                    (append(first, arith::addi(base, sender, location)?)?, 0)
                                }
                            };

                            let address = self.counter(lowering, first, base, release.semaphore, sender)?;
                            let value = lowering.integer(first, 32, release.value as u64)?;
                            let mut store = llvm::store(value, address, Some(4), false, location)?;

                            store.set_attribute("ordering", lowering.atomic_attribute(RELAXED));
                            first.append_operation(store)?;
                        }

                        Ok(())
                    })?;

                    fenced = true;
                }
                Step::Wait { semaphore, threshold } => {
                    lowering.with_participants(block, Participants::FirstThread, |lowering, first| {
                        let local = match rank {
                            Rank::Fixed(id) => counters[id],
                            Rank::Collective { local, .. } => local,
                        };
                        let count = if broadcast { 1 } else { self.ranks };
                        let words = (0..count)
                            .map(|sender| self.counter(lowering, first, local, *semaphore, sender))
                            .collect::<Result<Vec<_>, _>>()?;

                        // The scatter's final rendezvous normally skips the sender. Multicast includes the local
                        // replica, so both collectives require all N arrivals.
                        let required = if broadcast { self.ranks as u32 } else { *threshold };
                        self.wait(lowering, first, &words, required)
                    })?;

                    block.append_operation(gpu::barrier(None, location)?)?;

                    if fenced {
                        unordered.clear();
                        ordinary = false;
                    }
                }
                Step::Transfer(transfer) => {
                    if ordinary && self.multicasts(transfer)
                        || unordered.iter().any(|other| self.aliases(other, transfer))
                    {
                        if fenced {
                            block.append_operation(gpu::barrier(None, location)?)?;
                        } else {
                            lowering.fence_alias(block)?;
                        }

                        unordered.clear();
                        ordinary = false;
                    }

                    let shard = match rank {
                        Rank::Fixed(_) => None,
                        Rank::Collective { id, .. } => Some(id),
                    };

                    self.transfer(lowering, block, transfer, None, shard)?;
                    block.append_operation(gpu::barrier(None, location)?)?;
                    unordered.push(transfer);
                    fenced = false;
                }
            }
        }

        // The body can continue with ordinary accesses to what a multicast has read or written. The end of the kernel
        // orders all accesses without a fence (PTX ISA, section 8.9.4).
        if phase + 1 < program.phases.len() && unordered.iter().any(|transfer| self.multicasts(transfer)) {
            if fenced {
                block.append_operation(gpu::barrier(None, location)?)?;
            } else {
                lowering.fence_alias(block)?;
            }
        }

        Ok(())
    }

    /// Returns a uniform predicate identifying the last block to arrive on this rank.
    ///
    /// Each block joins before its first thread increments the counter. System scope also covers writes
    /// to other ranks. Acquire and release on the same word form a chain from every earlier arrival to
    /// the last one. The barrier reduction broadcasts that thread's result and publishes its acquire.
    fn complete(
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        count: KernelValue<'c, 't>,
        blocks: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        // LLVM dialect encoding for `AtomicBinOp`.
        const ADD: i64 = 1;

        let location = lowering.location;
        let context = lowering.mlir_context;
        let zero = lowering.index(block, 0)?;
        let leader = append(block, arith::cmpi(lowering.thread, zero, IntegerComparisonPredicate::Equal, location)?)?;
        block.append_operation(gpu::barrier(None, location)?)?;

        let mut first = context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let one = lowering.integer(&mut first, 32, 1)?;
        let previous = append(
            &mut first,
            llvm::atomic_rmw(
                count,
                one,
                one.r#type()?,
                lowering.atomic_attribute(ADD).as_ref(),
                lowering.atomic_attribute(ACQUIRE_RELEASE).as_ref(),
                None,
                Some(lowering.atomic_attribute(4).as_ref()),
                false,
                location,
            )?,
        )?;
        let expected = lowering.integer(&mut first, 32, (blocks - 1) as u64)?;
        let last = append(&mut first, arith::cmpi(previous, expected, IntegerComparisonPredicate::Equal, location)?)?;
        first.append_operation(scf::r#yield(&[last], location)?)?;

        let mut others = context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let inactive = lowering.integer(&mut others, 1, 0)?;
        others.append_operation(scf::r#yield(&[inactive], location)?)?;
        let last = append(
            block,
            scf::r#if(leader, &[last.r#type()?], first.try_into()?, Some(others.try_into()?), location)?,
        )?;

        let barrier = lowering.integer(block, 32, 0)?;
        lowering.integer_intrinsic(block, "llvm.nvvm.barrier.cta.red.or.aligned.all", &[barrier, last], 1)
    }

    /// Polls until the sum of the local `words` reaches `threshold`. A runtime failure on another device cannot strand
    /// this block indefinitely. Exhausting the poll budget traps the launch before any dependent access can execute.
    fn wait(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        words: &[KernelValue<'c, 't>],
        threshold: u32,
    ) -> Result<(), Error> {
        // A B200 takes about 240 ns per poll for any number of ranks, because the relaxed loads of a poll overlap.
        // The limit is therefore about eight seconds.
        const MAXIMUM_POLLS: u64 = 1 << 25;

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
        for &address in words {
            let mut load = llvm::load(address, word, Some(4), false, location)?;
            load.set_attribute("ordering", lowering.atomic_attribute(RELAXED));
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

        // The fence after the relaxed loads acquires the writes of every sender whose signal they observed.
        lowering.fence_system(block, ACQUIRE)?;
        let failed = append(block, arith::cmpi(result, zero, IntegerComparisonPredicate::Equal, location)?)?;
        lowering.when(block, failed, |body| lowering.void_intrinsic(body, "llvm.trap", &[]))
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::num::NonZeroUsize;
    use std::path::PathBuf;
    use std::process::{Command, ExitStatus};
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array, ArrayIrType, ArrayIrValue, Broadcast, Compare, CompilationTracer, CompiledFunction,
        Context as CoreContext, ConvertElementType, Device, DeviceMesh, DimensionValue, LogicalMesh, MeshAxis,
        MeshAxisType, Mul, Not, ParameterProjection, ProgramError, ProjectedValue, ReferenceRead, ReferenceWrite,
        Reshape, ShardMapOptions, Sharding, ShardingDimension, StagedFunction, Sub, TypeError, ValueProjection, bf16,
        shard_map,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallContext, KernelCompiler, KernelCompilerReport,
        KernelContextExtension, KernelDefinition, KernelError, KernelOperation, KernelParameter, KernelParameterAccess,
        KernelReferenceTarget, KernelSetting, MappingExpression, ParameterWindow, PeerKernel, PeerReduction,
        PeerWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, OperationRef, OperationResultRef, Region, ValueRef};
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, load_plugin};
    use ryft_xla::{
        Array as XlaArray, ArrayTracer, CompilationOptions, DistributedRuntime, FromPjrt, KernelCompilerBinding,
        KernelStagingContext, PeerKernelBinding, Session, Value as XlaValue,
    };

    use crate::kernels::gpu::authoring::{tmem_matmul, trace_event};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, double_projection_definition, evaluate, integer_constant, producer,
    };
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::tests::{gpu_session, named_operations, operations};
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{Compiler, ExplicitKernel, Launch, Mma, Target};
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Both ranks publish their remote output and wait for the other's before returning.
    const EXCHANGE: [PeerStep<'static>; 3] = [
        PeerStep::Run,
        PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
        PeerStep::Wait { semaphore: 0, count: 2 },
    ];

    /// Each rank publishes the shard it sent and acquires the incoming shard before the second product.
    fn handoff() -> [[PeerStep<'static>; 4]; 2] {
        const READY: [[PeerSignal; 1]; 2] = [
            [PeerSignal::Single { rank: 1, semaphore: 0, count: 1 }],
            [PeerSignal::Single { rank: 0, semaphore: 0, count: 1 }],
        ];
        READY.each_ref().map(|signal| {
            [PeerStep::Run, PeerStep::Signal(signal), PeerStep::Wait { semaphore: 0, count: 1 }, PeerStep::Run]
        })
    }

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

    /// Combines both inputs of the other device so that each has its own decimal digits in the result.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 4))]
    fn weigh_rows(
        #[input(data_type = U32, rank = 2, block = [1, 8], index = [row, 0])] first: &Array,
        #[input(data_type = U32, rank = 2, block = [1, 8], index = [row, 0])] second: &Array,
        #[input(peer = first, block = [1, 8], index = [row, 0])] remote_first: &Array,
        #[input(peer = second, block = [1, 8], index = [row, 0])] remote_second: &Array,
        #[output(data_type = U32, shape = [4, 8], block = [1, 8], index = [row, 0])] sum: &mut Array,
    ) {
        let local = first.load() + second.load() * 10;
        sum.store(local * 100 + remote_first.load() + remote_second.load() * 10);
    }

    /// Doubles the input, receives the sum over all devices and doubles that sum. Returns the options of its protocol.
    fn total<const N: usize>() -> (PeerKernel<GpuOperation>, Options) {
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output.clone(), output]).unwrap();
        let launch = Launch::new(32).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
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

    /// Each rank multiplies its local matrix by its peer's and sends the accumulated result to the peer.
    fn exchange() -> PeerKernel<GpuOperation> {
        let matrix = ArrayType::new_static(DataType::BF16, [16, 16]);
        let accumulator = ArrayType::new_static(DataType::F32, [16, 16]);
        let parameters = vec![
            KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(accumulator.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(accumulator, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[2].read()?, references[0].read()?, references[1].read()?];
            let operation = KernelOperation::Extension(GpuOperation::WarpMma);
            let product = references[0].context().bind(operation, vec![], &inputs)?;
            references[3].write(&product[0])
        })
        .unwrap();
        let peers = vec![PeerBinding::Input { parameter: 1, source: 0 }, PeerBinding::Output { parameter: 3 }];
        PeerKernel::new(definition, peers).unwrap()
    }

    /// Multiplies a local tile by the first 64 rows of its peer's tile and writes the result to that peer.
    /// Without the redirects the two loads and the store each qualify for a tensor map.
    fn matrix_exchange() -> PeerKernel<GpuOperation> {
        let matrix = ArrayType::new_static(DataType::BF16, [128, 64]);
        let input = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let call = KernelCallOperation::new(Grid::empty(), vec![input.clone(), input, output]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let zero = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
            let origin = [zero.clone(), zero];
            let left = context.tile_load::<bf16>(&references[0], [128, 64], &origin, None)?;
            let right = context.tile_load::<bf16>(&references[1], [64, 64], &origin, None)?;
            let left = ValueProjection::<ArrayType>::into_projected(left)?;
            let right = ValueProjection::<ArrayType>::into_projected(right)?;
            let product = tmem_matmul(&left, &right)?;
            references[2].write(&product.value().convert_element_type(DataType::BF16)?)
        })
        .unwrap();
        let peers = vec![PeerBinding::Input { parameter: 1, source: 0 }, PeerBinding::Output { parameter: 2 }];
        PeerKernel::new(definition, peers).unwrap()
    }

    /// Returns the mesh axis over both devices, the sharding by rows and the global types of the matrix and
    /// accumulator.
    fn peer_types() -> (LogicalMesh, Sharding, [ArrayType; 2]) {
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let rows =
            Sharding::new(logical.clone(), vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated])
                .unwrap();
        let types = [DataType::BF16, DataType::F32]
            .map(|data_type| ArrayType::new_static(data_type, [32, 16]).with_sharding(rows.clone()).unwrap());
        (logical, rows, types)
    }

    /// Returns the local matrix and accumulator of each rank, where `offset` shifts the values of the accumulators.
    fn peer_inputs(offset: usize) -> [[Array; 2]; 2] {
        [0, 1].map(|rank| {
            let values = (0..256).map(|i| bf16::from_f32(((7 * i + rank) % 13) as f32 - 6.0)).collect();
            let matrix = Array::matrix(16, 16, values).unwrap();
            let accumulator = Array::matrix(16, 16, vec![(rank + offset) as f32; 256]).unwrap();
            [matrix, accumulator]
        })
    }

    /// Returns the mesh over the participating devices, together with the sharding of a vector split between them.
    fn vector_mesh(session: &Session, ranks: usize) -> (DeviceMesh, Sharding) {
        let devices = session.client().addressable_devices().unwrap();
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", ranks, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::new(logical.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let devices = devices.iter().take(ranks).map(|device| Device::from_pjrt(device).unwrap()).collect();
        (DeviceMesh::new(logical, devices).unwrap(), sharding)
    }

    /// Compares the native outputs on each rank with the interpreter. Every argument and result share the same
    /// sharding. Running multiple inputs on the same executable also checks the lifetime of the counters.
    fn check_native_peer<const INPUTS: usize, const N: usize>(
        session: &Session,
        protocol: &PeerProtocol<'_, N, GpuOperation>,
        options: Options,
        types: [ArrayType; INPUTS],
        cases: &[[[Array; INPUTS]; N]],
    ) {
        // The collective product needs more than the default limit of 48 KiB. A B200 reports 227 KiB as the most shared
        // memory that a block can request (i.e., its `shared_memory_per_block_optin` attribute).
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = options.with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let native =
            MosaicGpuCustomCallAdapter::bind_peers(protocol, target.clone(), options.clone(), schedule).unwrap();
        check_binding(session, protocol, native, &types, cases);

        if !PeerPlan::new(protocol).unwrap().multimem_outputs(false).is_empty() {
            let native = MosaicGpuCustomCallAdapter::bind_multimem_peers(protocol, target, options, schedule).unwrap();
            check_binding(session, protocol, native, &types, cases);
        }
    }

    /// Compiles `body` for each device of `mesh`. All global arguments and results have the sharding of the first type.
    fn compile_body(
        session: &Session,
        mesh: &DeviceMesh,
        binding: KernelCompilerBinding,
        types: &[ArrayType],
        output_count: usize,
        body: impl Fn(Vec<ArrayTracer>) -> Result<Vec<ArrayTracer>, ProgramError>,
    ) -> CompiledFunction<Session, Vec<ArrayIrType>, Vec<ArrayIrType>> {
        let sharding = types[0].sharding().unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding);
        let staged = StagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                let outputs = shard_map(
                    &body,
                    inputs,
                    mesh.logical_mesh().clone(),
                    vec![sharding.clone(); types.len()],
                    vec![sharding.clone(); output_count],
                    ShardMapOptions::new(),
                )?;
                Ok(outputs.into_iter().map(ProjectedValue::into_value).collect())
            },
            vec![],
            types.iter().cloned().map(Into::into).collect(),
            options,
        )
        .unwrap();

        staged.lower(session).unwrap().compile(session).unwrap()
    }

    /// Stages one call of the native kernel.
    fn stage_native(
        native: &PeerKernelBinding<GpuOperation>,
        inputs: Vec<ArrayTracer>,
    ) -> Result<Vec<ArrayTracer>, ProgramError> {
        let inputs = inputs.into_iter().map(ProjectedValue::into_value).collect::<Vec<_>>();
        native.stage(inputs[0].context(), &inputs)?.project_parameters::<ArrayType>()
    }

    /// Compiles once and checks every result shard of this process against the interpreter for each set of inputs.
    fn check_binding<const INPUTS: usize, const N: usize>(
        session: &Session,
        protocol: &PeerProtocol<'_, N, GpuOperation>,
        native: PeerKernelBinding<GpuOperation>,
        types: &[ArrayType; INPUTS],
        cases: &[[[Array; INPUTS]; N]],
    ) {
        let mesh = protocol.mesh();
        let process = session.client().process_index().unwrap();
        let operation = protocol.kernel().definition().operation();
        let output_count = operation.parameter_output_types().count();
        let programs = operation.grid().static_extents().unwrap().into_iter().product();
        let body = |inputs| stage_native(&native, inputs);
        let compiled = compile_body(session, mesh, native.binding().clone(), types, output_count, body);
        for inputs in cases {
            let expected = protocol.interpret(inputs.each_ref().map(|rank| rank.as_slice()), programs).unwrap();
            let arguments = types
                .iter()
                .enumerate()
                .map(|(index, input_type)| {
                    let bytes = inputs.each_ref().map(|rank| rank[index].storage_bytes()).concat();
                    XlaValue::Array(
                        XlaArray::from_host_buffer(session, input_type.clone(), mesh.clone(), None, bytes).unwrap(),
                    )
                })
                .collect();
            let outputs = compiled.executable().execute(session, arguments).unwrap();
            assert_eq!(outputs.len(), output_count);
            for (index, output) in outputs.iter().enumerate() {
                let XlaValue::Array(output) = output else { panic!("expected an array") };
                let ranks = mesh.devices().iter().zip(&expected);
                for (device, results) in ranks.filter(|(device, _)| device.process_index() == process) {
                    // The colored difference of `assert_eq` can need terabytes for a long array.
                    let bytes = output.device_shard(device.id()).unwrap().copy_to_host_bytes().unwrap();
                    assert!(bytes == results[index].storage_bytes(), "output {index} differs on {device:?}");
                }
            }
        }
    }

    /// Adds the squared local rows to the previous rank's rows and writes the result to the next rank.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 4096))]
    fn add_rows_on_peer(
        #[input(data_type = U32, rank = 2, block = [1, 8], index = [row, 0])] local: &Array,
        #[input(peer = local, block = [1, 8], index = [row, 0])] remote: &Array,
        #[output(peer, ranks = 3, data_type = U32, shape = [4096, 8], block = [1, 8], index = [row, 0])]
        sum: &mut Array,
    ) {
        let value = local.load();
        sum.store(value * value + remote.load());
    }

    /// Returns a kernel with one block on two devices that leaves outputs of `received` elements to transfers from its
    /// second input of `source` elements. The body doubles its first input, whose window depends on the index in the
    /// grid. With `tensor_memory`, it also reserves an accumulator.
    fn transfer_kernel(source: usize, received: &[usize], tensor_memory: bool) -> (PeerKernel<GpuOperation>, Options) {
        let tile = ParameterWindow::BlockIndices {
            block_shape: vec![4],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };

        let whole = ParameterWindow::WholeArray;
        let mut parameters = vec![
            (4, KernelParameterAccess::ReadOnly, tile.clone()),
            (source, KernelParameterAccess::ReadOnly, whole.clone()),
        ];

        parameters.extend(received.iter().map(|&elements| (elements, KernelParameterAccess::WriteOnly, whole.clone())));
        parameters.push((4, KernelParameterAccess::WriteOnly, tile));
        let parameters = parameters
            .into_iter()
            .map(|(elements, access, window)| (ArrayType::new_static(DataType::U32, [elements]), access, window))
            .collect();

        let grid = Grid::new(vec![GridAxis::parallel(1)]).unwrap();
        let operation = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [first, _, received @ .., output] = references.as_slice() else { unreachable!() };
            kernel.exchange(&[], &received.iter().collect::<Vec<_>>())?;
            if tensor_memory {
                let tmem = |operation: TmemOperation, inputs: &[_]| {
                    let operation = KernelOperation::Extension(GpuOperation::Tmem(operation.into()));
                    references[0].context().bind(operation, vec![], inputs)
                };

                let accumulator =
                    tmem(TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 }, &[])?;
                tmem(TmemOperation::Release, &accumulator)?;
            }

            let value = first.read()?;
            output.write(&value.add(&value)?)
        })
        .unwrap();

        (PeerKernel::new(definition, vec![]).unwrap(), Options::default().with_loop_schedule(choice))
    }

    /// Returns the steps of two ranks that multicast their second inputs of `elements` elements. Rank zero does so
    /// before its first run in two transfers, and rank one after it.
    fn gather_steps(elements: usize) -> [Vec<PeerStep<'static>>; 2] {
        let copy = |rank: usize, start, end| PeerStep::MulticastStore {
            source: PeerWindow::new(1, start),
            destination: PeerWindow::new(2, rank * elements + start),
            elements: end - start,
        };

        let signal = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let wait = PeerStep::Wait { semaphore: 0, count: 2 };
        [
            vec![copy(0, 0, 4096), copy(0, 4096, elements), signal, PeerStep::Run, wait, PeerStep::Run],
            vec![PeerStep::Run, copy(1, 0, elements), signal, wait, PeerStep::Run],
        ]
    }

    /// Returns a [transfer kernel](transfer_kernel) and the steps of two ranks that fill its two received outputs. Rank
    /// one stores its input in the first output of rank zero and then loads it from there into its own second output.
    fn received_source(elements: usize) -> (PeerKernel<GpuOperation>, Options, [Vec<PeerStep<'static>>; 2]) {
        let (kernel, options) = transfer_kernel(elements, &[elements; 2], false);
        let window = |parameter| PeerWindow::new(parameter, 0);
        let store =
            |rank, parameter| PeerStep::Store { rank, source: window(1), destination: window(parameter), elements };
        let steps = [
            vec![PeerStep::Run, PeerStep::Wait { semaphore: 0, count: 1 }, PeerStep::Run],
            vec![
                store(0, 2),
                PeerStep::Load { rank: 0, source: window(2), destination: window(3), elements },
                store(1, 2),
                store(0, 3),
                PeerStep::Signal(&[PeerSignal::Single { rank: 0, semaphore: 0, count: 1 }]),
                PeerStep::Run,
                PeerStep::Run,
            ],
        ];

        (kernel, options, steps)
    }

    #[test]
    fn test_program_count_leading() {
        let (kernel, _) = transfer_kernel(16, &[16], false);
        let store = |rank, source, destination, elements| PeerStep::Store {
            rank,
            source: PeerWindow::new(1, source),
            destination: PeerWindow::new(2, destination),
            elements,
        };

        let copy = |source, destination, elements| store(1, source, destination, elements);
        let signal = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 0, count: 1 }]);
        for (steps, expected) in [
            // Transfers can read the same elements.
            ([copy(0, 0, 8), copy(0, 8, 8), signal, signal], 2),
            // A signal ends the transfers that several blocks share.
            ([copy(0, 0, 8), signal, copy(0, 8, 8), signal], 1),
            // The second transfer replaces a part of what the first one writes.
            ([copy(0, 0, 16), copy(8, 4, 8), signal, signal], 1),
        ] {
            let sender = [steps.as_slice(), &[store(0, 0, 0, 16), PeerStep::Run, PeerStep::Run]].concat();
            let receiver = [PeerStep::Run, PeerStep::Wait { semaphore: 0, count: 2 }, PeerStep::Run];
            let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(2), [&sender, &receiver]).unwrap()).unwrap();
            assert_eq!(plan.programs[0].leading, expected);
            assert_eq!(plan.programs[1].leading, 0);
        }

        // The second transfer reads what the first one stores on the other rank.
        let (kernel, _, steps) = received_source(1 << 14);
        let steps = steps.each_ref().map(|steps| steps.as_slice());
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(2), steps).unwrap()).unwrap();
        assert_eq!([0, 1].map(|rank| plan.programs[rank].leading), [0, 1]);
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
        let steps = [PeerStep::Run, publish, ready, notify, notify];
        let observe = PeerStep::Observe { semaphore: 3, count: 1 };
        let wait = PeerStep::Wait { semaphore: 3, count: 1 };
        let complete = [PeerStep::Run, publish, ready, wait, observe, wait];
        let partial = [PeerStep::Run, publish, ready, wait];
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh, [&steps, &complete]).unwrap()).unwrap();

        let release = |rank, semaphore, value| Release { rank, semaphore, value };
        let wait = |semaphore, threshold| Step::Wait { semaphore, threshold };
        let publish = || Step::Signal(vec![release(0, 0, 2), release(1, 0, 2)]);
        let first =
            vec![publish(), wait(0, 4), Step::Signal(vec![release(1, 1, 1)]), Step::Signal(vec![release(1, 1, 2)])];
        let second = vec![publish(), wait(0, 4), wait(1, 1), wait(1, 2), wait(1, 2)];
        assert_eq!(*plan.programs, [first, second].map(|after| Program { phases: vec![vec![], after], leading: 0 }));
        assert_eq!((plan.ranks(), plan.counter_words()), (2, 4));

        // If rank one does not wait for the last signal, that signal could still change its counters after it returns.
        // Both ranks then meet before they return.
        let protocol = kernel.verify_protocol(&mesh, [&steps, &partial]).unwrap();
        let plan = PeerPlan::new(&protocol).unwrap();
        for (program, other) in plan.programs.iter().zip([1, 0]) {
            let rendezvous = [Step::Signal(vec![release(other, 2, 1)]), wait(2, 1)];
            assert_eq!(program.phases[1][program.phases[1].len() - 2..], rendezvous);
        }

        assert_eq!(plan.counter_words(), 6);
    }

    #[test]
    fn test_peer_plan_new_exchange_points() {
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output.clone(), output]).unwrap();
        let (definition, _) = ExplicitKernel::trace(operation, Launch::new(32).unwrap(), |kernel, references, _| {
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
        // Only the middle output crosses ranks. The leader reads the first output locally, and each rank
        // writes its own last output.
        assert_eq!(plan.peer_buffers(&[0, 1, 2, 3], 4), [false, false, true, false]);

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
    fn test_peer_plan_with_multimem() {
        let kernel = pair(DataType::U32, 4);
        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();
        let plan = PeerPlan::new(&protocol).unwrap();
        let target = Target::new(9, 0).unwrap();
        assert!(matches!(
            plan.clone().with_multimem(&target.clone().with_ptx_version(8, 0)),
            Err(Error::Unsupported { operation: "peer protocol", reason })
                if reason == "multimem requires PTX 8.1 or later",
        ));

        // A direct remote write has one owner even when the signal goes to every rank.
        assert!(matches!(
            plan.with_multimem(&target),
            Err(Error::Unsupported { operation: "peer protocol", reason })
                if reason == "no transfer can use a symmetric memory mapping",
        ));

        // A reduction of ordinary inputs uses peer addresses even when the caller requests multicast memory.
        let reduce = |parameter| {
            let (source, destination) = (PeerWindow::new(parameter, 0), PeerWindow::new(1, 0));
            PeerStep::LoadReduce { source, destination, elements: 4, reduction: PeerReduction::Sum }
        };
        for (parameter, outputs) in [(0, vec![]), (1, vec![0])] {
            let sender = [EXCHANGE.as_slice(), &[reduce(parameter)]].concat();
            let protocol = kernel.verify_protocol(&mesh, [&sender, &EXCHANGE]).unwrap();
            let plan = PeerPlan::new(&protocol).unwrap();
            assert_eq!(plan.multimem_outputs(false), outputs);
            assert_eq!(plan.peer_buffers(&[0, 1], 2), [parameter == 0, true]);
        }

        // PTX has no multicast store for a single narrow element, so only aligned groups of 16 bytes qualify.
        let kernel = pair(DataType::BF16, 32);
        let receiver = [EXCHANGE.as_slice(), &[PeerStep::Wait { semaphore: 1, count: 1 }]].concat();
        for (elements, outputs) in [(16, vec![0]), (15, vec![])] {
            let copy = PeerStep::MulticastStore {
                source: PeerWindow::new(1, 0),
                destination: PeerWindow::new(1, 16),
                elements,
            };
            let done = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]);
            let sender = [EXCHANGE.as_slice(), &[copy, done]].concat();
            let protocol = kernel.verify_protocol(&mesh, [&sender, &receiver]).unwrap();
            assert_eq!(PeerPlan::new(&protocol).unwrap().multimem_outputs(false), outputs);
        }
    }

    #[test]
    fn test_peer_plan_with_symmetric_inputs() {
        /// Checks the symmetric inputs of a plan in which each rank adds its part of all inputs and sends a few elements
        /// to all ranks. With `store`, it also sends some through an ordinary address.
        fn check<const N: usize>(elements: usize, store: bool, expected: &[usize]) {
            let received = [elements, 4 * N, 4];
            let (kernel, _) = transfer_kernel(N * elements, &received[..if store { 3 } else { 2 }], false);
            let kernel = PeerKernel::new_with_ranks(kernel.definition().clone(), vec![], N).unwrap();
            let window = PeerWindow::new;
            let steps: [_; N] = std::array::from_fn(|rank| {
                let (source, destination, reduction) = (window(1, rank * elements), window(2, 0), PeerReduction::Sum);
                let mut steps = vec![
                    PeerStep::LoadReduce { source, destination, elements, reduction },
                    PeerStep::MulticastStore { source: window(1, 0), destination: window(3, 4 * rank), elements: 4 },
                ];
                if store {
                    let (source, destination) = (window(1, 0), window(4, 0));
                    steps.push(PeerStep::Store { rank: (rank + 1) % N, source, destination, elements: 4 });
                }

                steps.extend([
                    PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                    PeerStep::Run,
                    PeerStep::Wait { semaphore: 0, count: N as u32 },
                    PeerStep::Run,
                ]);
                steps
            });

            let mesh = mesh(N);
            let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
            let plan = PeerPlan::new(&protocol).unwrap().with_multimem(&Target::new(10, 0).unwrap()).unwrap();
            let plan = plan.with_symmetric_inputs(kernel.definition().operation());
            assert_eq!((plan.symmetric_inputs(), plan.symmetric_outputs()), (expected, &[1][..]));
        }

        // The input of the first case has exactly the maximum size, and that of the second one is larger.
        let elements = MAXIMUM_SYMMETRIC_INPUT_BYTES / 16;
        check::<4>(elements, false, &[1]);
        check::<4>(elements + 4, false, &[]);
        check::<4>(16, true, &[]);
        check::<3>(16, false, &[1]);
        check::<2>(16, false, &[]);
    }

    #[test]
    fn test_peer_plan_reorder() {
        let projection = double_projection_definition(16, 16);
        let body = projection.body().map_operations(|operation| Ok(operation.clone().with_extension())).unwrap();
        let definition = KernelDefinition::new(projection.operation().clone(), body).unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 6 }]).unwrap();
        let mesh = mesh(2);
        let peers = PeerPlan::new(&kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let verified = kernel.definition().verify().unwrap();
        let work = LoopWork::new(&verified).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();

        // Both projections precede the update. Reversing them leaves every remote access in place.
        let order = Schedule::ordinary(&work)
            .with_groups(&step, |groups| {
                groups.issue(&[&body.product(1)?, &body.product(0)?])?;
                groups.issue(&[&body.product(2)?])
            })
            .unwrap();
        let options = Options::default().with_mma(Mma::Warp).with_loop_schedule(order).with_peers(peers.clone());
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let schedule = KernelSchedule::new();
        let report = Compiler.report(&verified, &target, &options, &schedule);
        report.require_applied(&format!("loop_order[{}]", body.id().index())).unwrap();
        let compiled = Compiler.compile(&verified, &target, &options, &schedule).unwrap();
        assert!(compiled.matches(&verified).unwrap());
        assert_eq!(compiled.peers(), Some(&peers));

        // A valid order cannot authorize a protocol from another kernel.
        let other = pair(DataType::F32, 4);
        let stale = PeerPlan::new(&other.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap()).unwrap();
        let options = options.with_peers(stale);
        assert!(matches!(
            Compiler.module(&Context::new(), &verified, &target, &options, &schedule).unwrap_err().into_cause(),
            Error::Invalid { message } if message == "peer protocol belongs to a different kernel",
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
        let reject = |kernel: &PeerKernel<GpuOperation>, options: &Options| {
            let verified = kernel.definition().verify().unwrap();
            Compiler.module(&Context::new(), &verified, &target, options, &schedule).unwrap_err().into_cause()
        };

        assert!(matches!(
            reject(&pair(DataType::F32, 8), &options),
            Error::Invalid { message } if message == "peer protocol belongs to a different kernel",
        ));
        let cluster = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
        assert!(matches!(
            reject(&kernel, &options.clone().with_launch(cluster)),
            Error::Unsupported { operation: "peer protocol", reason }
                if reason == "native peer coordination requires a non-empty grid of independent blocks",
        ));

        // The body alone fits in five instructions. The signals and waits of both ranks exceed the same limit.
        let limited = Options::default().with_maximum_instructions(5);
        let verified = kernel.definition().verify().unwrap();
        Compiler.module(&Context::new(), &verified, &target, &limited, &schedule).unwrap();
        assert!(matches!(
            reject(&kernel, &options.clone().with_maximum_instructions(5)),
            Error::Invalid { message } if message == "peer protocol exceeds the native compilation limits",
        ));

        let report = Compiler.report(&verified, &target, &options, &schedule);
        let setting = KernelSetting::Applied("2 ranks, 2 counter words per rank".into());
        assert_eq!(report.settings()["peer_protocol"], setting);
    }

    #[test]
    fn test_peer_plan_validate_bulk_store() {
        let kernel = pair(DataType::F32, 8192);
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let context = Context::new();

        // A contiguous 32 KiB output qualifies for a bulk store only when it belongs to the local device.
        let local = Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();
        let _: [_; 1] = named_operations(&local, "nvvm.cp.async.bulk.global.shared.cta");

        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();
        let options = options.with_peers(PeerPlan::new(&protocol).unwrap());
        let module = Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();
        let _: [_; 0] = named_operations(&module, "nvvm.cp.async.bulk.global.shared.cta");
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_validate_matrix_transfers() {
        let kernel = matrix_exchange();
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_tma(true);
        let schedule = KernelSchedule::default();
        let context = Context::new();

        // The host initializes a descriptor for each matrix when all three addresses are local.
        let local = Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();
        let _: [_; 3] = named_operations(&local, "func.call");

        // A peer launch resolves the other rank's input and output only after entering the device body.
        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();
        let options = options.with_peers(PeerPlan::new(&protocol).unwrap());
        Compiler.admit(&verified, &target, &options, &schedule).unwrap();
        let module = Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();
        let _: [_; 0] = named_operations(&module, "func.call");
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_validate_blocks() {
        // A multi-block launch has no grid-wide rendezvous before the body starts.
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
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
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
        let _: [_; 2] = named_operations(&module, "scf.while");
        assert_serializes(&module);

        // The remaining explicit choices of the ordinary family change the launch.
        let work = LoopWork::new(&verified).unwrap();
        let options = options.with_launch(Launch::new(256).unwrap());

        let dynamic = Schedule::ordinary(&work).with_dynamic_grid().unwrap();

        // SAFETY: This schedule is only checked and never launched.
        let limits = unsafe { Schedule::ordinary(&work).with_register_limits([192, 64]) }.unwrap();
        for choice in [dynamic, limits] {
            let options = options.clone().with_loop_schedule(choice);
            assert!(matches!(
                Compiler.module(&context, &verified, &target, &options, &schedule).unwrap_err().into_cause(),
                Error::Unsupported { operation: "peer protocol", reason }
                    if reason == "native peer bodies require an ordinary launch without register limits, tensor maps, \
                                  bulk stores, or assertions",
            ));
        }
    }

    #[test]
    fn test_peer_plan_validate_trace_event() {
        let array = ArrayType::new_static(DataType::F32, [4]);
        let events = ArrayType::new_static(DataType::U64, [3]);
        let parameters = vec![
            KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(array, KernelParameterAccess::WriteOnly).unwrap(),
            KernelParameter::whole_array(events, KernelParameterAccess::ReadWrite).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            trace_event(&references[2], 1)
        })
        .unwrap();

        // An event updates its buffer in place, which already rules out a peer kernel with the same body.
        assert_eq!(
            PeerKernel::new(definition.clone(), vec![PeerBinding::Output { parameter: 1 }]).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer kernels cannot update inputs")),
        );

        let verified = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let context = Context::new();
        Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();

        // Only the plan of another kernel can therefore reach the compiler. The event is rejected before the source.
        let kernel = pair(DataType::F32, 4);
        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();
        let options = options.with_peers(PeerPlan::new(&protocol).unwrap());
        assert!(matches!(
            Compiler.module(&context, &verified, &target, &options, &schedule).unwrap_err().into_cause(),
            Error::Unsupported { operation: "mosaic_gpu.trace", reason }
                if reason == "trace events require an ordinary single-block schedule without peer transfers or \
                              pipelined loops",
        ));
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
        let options = Options::default().with_peers(plan);
        let module = |target: Target| {
            Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap()
        };

        // A signal only releases and a wait only acquires. Toolchains before PTX 8.6 need a fence that does both.
        let orderings = |module: &_| {
            named_operations::<4>(module, "llvm.fence")
                .map(|fence| fence.integer_attribute("ordering").unwrap().signless_value())
        };

        assert_eq!(orderings(&module(Target::new(9, 0).unwrap())), [6; 4]);
        assert_eq!(orderings(&module(Target::new(9, 0).unwrap().with_ptx_version(8, 6))), [5, 4, 5, 4]);
        let module = module(Target::new(10, 0).unwrap());
        assert_eq!(orderings(&module), [5, 4, 5, 4]);

        // Ordinary accesses have ordering zero. Loads of the kernel arguments are not part of the protocol.
        let atomics = |name: &str, ordering: i64| {
            let mut accesses = operations(&module);
            accesses.retain(|operation| {
                operation.name().as_str() == Ok(name)
                    && operation.integer_attribute("ordering").is_ok_and(|value| value.signless_value() == ordering)
            });

            assert!(accesses.iter().all(|access| !access.has_attribute("syncscope")));
            accesses
        };

        // Each rank signals two words after its body, using relaxed stores.
        let stores = atomics("llvm.store", 2);
        let values = stores.iter().map(|store| integer_constant(store.operand_value(0).unwrap())).collect::<Vec<_>>();
        assert_eq!(values, [1; 4]);

        // One fence precedes all stores of a signal. It has system scope and follows a join of the whole block, so the
        // signal publishes the writes of all threads.
        let mut signals = Vec::new();
        for release in &atomics("llvm.fence", 5) {
            let statements = release.parent_block().unwrap().unwrap().operations().unwrap();
            let statements = statements.map(Result::unwrap).collect::<Vec<_>>();
            let position = statements.iter().position(|statement| statement == release).unwrap();
            assert!(statements[..position].iter().all(|statement| !stores.contains(statement)));
            signals.push(statements[position..].iter().filter(|statement| stores.contains(statement)).count());

            let leader = release.parent_operation().unwrap().unwrap();
            let statements = leader.parent_block().unwrap().unwrap().operations().unwrap();
            let statements = statements.map(Result::unwrap).collect::<Vec<_>>();
            let position = statements.iter().position(|statement| *statement == leader).unwrap();
            assert!(statements[..position].iter().any(|statement| statement.name().as_str() == Ok("gpu.barrier")));
        }
        assert_eq!(signals, [2, 2]);

        // The wait of each rank polls one word per sender and acquires once after the loop. It traps once its polls run
        // out.
        assert_eq!(atomics("llvm.load", 2).len(), 4);
        let polls: [_; 2] = named_operations(&module, "scf.while");
        for (poll, acquire) in polls.iter().zip(&atomics("llvm.fence", 4)) {
            let statements = poll.parent_block().unwrap().unwrap().operations().unwrap().map(Result::unwrap);
            assert_eq!(statements.skip_while(|statement| statement != poll).nth(1).as_ref(), Some(acquire));
        }

        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_emit_blocks() {
        let kernel = add_rows_on_peer::definition(&ArrayType::new_static(DataType::U32, [4096, 8])).unwrap();
        let steps = [PeerStep::Run, EXCHANGE[1], PeerStep::Wait { semaphore: 0, count: 3 }];
        let plan = PeerPlan::new(&kernel.verify_protocol(&mesh(3), [&steps; 3]).unwrap()).unwrap();
        assert_eq!(plan.counter_words(), 7);

        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_peers(plan);
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

        // Rank r reads from (r + 2) % 3 and writes to (r + 1) % 3.
        let owners = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.remui"))
            .filter(|operation| integer_constant(operation.operand_value(1).unwrap()) == 3)
            .collect::<Vec<_>>();
        assert_eq!(owners.len(), 2);
        for (owner, distance) in owners.into_iter().zip([2, 1]) {
            let shifted = producer(owner.operand_value(0).unwrap());
            assert_eq!(integer_constant(shifted.operand_value(1).unwrap()), distance);
            assert_eq!(producer(shifted.operand_value(0).unwrap()).name().as_str(), Ok("arith.index_castui"));
        }

        // Each block publishes its writes with system scope and acquires all previous arrivals.
        let [update] = named_operations(&module, "llvm.atomicrmw");
        assert_eq!(update.integer_attribute("ordering").unwrap().signless_value(), 6);
        assert_eq!(update.integer_attribute("bin_op").unwrap().signless_value(), 1);
        assert_eq!(integer_constant(update.operand_value(1).unwrap()), 1);
        assert!(!update.has_attribute("syncscope"));
        let address = producer(producer(update.operand_value(0).unwrap()).operand_value(0).unwrap());
        assert_eq!(integer_constant(address.operand_value(1).unwrap()), 24);

        // Only the semaphore waits remain. The last arrival releases the final phase of the rank.
        let _: [_; 6] = named_operations(&module, "scf.while");
        let vote = operations(&module)
            .into_iter()
            .find(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.barrier.cta.red.or.aligned.all")
            })
            .unwrap();
        assert_eq!(integer_constant(vote.operand_value(0).unwrap()), 0);
        assert_eq!(producer(vote.operand_value(1).unwrap()), update.parent_operation().unwrap().unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_emit_leading_transfers() {
        let (kernel, options) = transfer_kernel(1 << 16, &[1 << 17], false);
        let steps = gather_steps(1 << 16);
        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = options.with_peers(PeerPlan::new(&protocol).unwrap());
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
        let operations = operations(&module);

        // The index of a block only selects its share of the two leading transfers. The body runs in whichever block
        // arrives last, so it uses index zero instead.
        let [launch] = named_operations(&module, "gpu.launch");
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().argument(0).unwrap().as_ref();
        let uses = operations
            .iter()
            .filter(|operation| operation.operand_values().any(|value| value.unwrap() == block));
        let uses = uses.collect::<Vec<_>>();
        assert_eq!(uses.len(), 2);
        for r#use in uses {
            let shifted = r#use.result(0).unwrap().as_ref();
            let share = operations.iter().find(|operation| operation.operand_value(0).ok() == Some(shifted)).unwrap();
            assert_eq!(share.name().as_str(), Ok("arith.remui"));
            assert_eq!(integer_constant(share.operand_value(1).unwrap()), 16);

            // Each of the 128 threads copies eight words of 16 bytes and then skips the groups of the other blocks.
            let mut result = share.result(0).unwrap().as_ref();
            let copies = loop {
                let user = operations.iter().find(|operation| operation.operand_value(0).ok() == Some(result)).unwrap();
                if user.name().as_str() == Ok("scf.for") {
                    break user;
                }
                result = user.result(0).unwrap().as_ref();
            };

            assert_eq!(integer_constant(copies.operand_value(2).unwrap()), 16 * 8 * 128);
        }

        // No block signals, waits or fences before it counts its arrival. The sixteenth arrival continues.
        let position =
            |name: &str| operations.iter().position(|operation| operation.name().as_str() == Ok(name)).unwrap();
        let arrival = position("llvm.atomicrmw");
        assert!(arrival < position("llvm.fence") && arrival < position("scf.while"));

        // The two shared transfers store on both ranks. The last block then only emits the transfer of rank one.
        let stores = |operations: &[OperationRef<'_, '_, '_>]| {
            let store = |operation: &&OperationRef<'_, '_, '_>| {
                operation.name().as_str() == Ok("llvm.store") && operation.has_attribute(llvm::VOLATILE_ATTRIBUTE)
            };

            operations.iter().filter(store).count()
        };

        assert_eq!((stores(&operations[..arrival]), stores(&operations[arrival..])), (2 * 8 * 2, 8 * 2));

        let previous = operations[arrival].result(0).unwrap().as_ref();
        let last = operations.iter().find(|operation| operation.operand_value(0).ok() == Some(previous)).unwrap();
        assert_eq!(integer_constant(last.operand_value(1).unwrap()), 15);
        let [_] = named_operations(&module, "llvm.atomicrmw");
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_plan_emit_collective() {
        fn check<const N: usize>(size: usize, gather: bool, symmetric: bool) {
            let elements = size * size;
            let data_type = if gather { DataType::F32 } else { DataType::U32 };
            let array = |shards, access| {
                let array = ArrayType::new_static(data_type, [size * shards, size]);
                KernelParameter::whole_array(array, access).unwrap()
            };
            let input = array(if gather { 1 } else { N }, KernelParameterAccess::ReadOnly);
            let output = array(if gather { N } else { 1 }, KernelParameterAccess::WriteOnly);
            let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
            let launch = Launch::new(128).unwrap();
            let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
                kernel.exchange(&[], &[&references[1]])
            })
            .unwrap();
            let kernel = PeerKernel::new_with_ranks(definition, vec![], N).unwrap();
            let devices = mesh(N);
            let plan = |skew: usize| {
                let steps: [_; N] = std::array::from_fn(|rank| {
                    let start = ((rank + skew) % N) * elements;
                    if gather {
                        vec![
                            PeerStep::MulticastStore {
                                source: PeerWindow::new(0, 0),
                                destination: PeerWindow::new(1, start),
                                elements,
                            },
                            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                            PeerStep::Run,
                            PeerStep::Wait { semaphore: 0, count: N as u32 },
                            PeerStep::Run,
                        ]
                    } else {
                        vec![
                            PeerStep::LoadReduce {
                                source: PeerWindow::new(0, start),
                                destination: PeerWindow::new(1, 0),
                                elements,
                                reduction: PeerReduction::Sum,
                            },
                            PeerStep::Run,
                            PeerStep::Run,
                        ]
                    }
                });
                let protocol = kernel.verify_protocol(&devices, steps.each_ref().map(Vec::as_slice)).unwrap();
                PeerPlan::new(&protocol).unwrap()
            };

            let context = Context::new();
            let target = Target::new(10, 0).unwrap().with_ptx_version(9, 2);
            let options = Options::default().with_launch(launch).with_loop_schedule(choice);
            let verified = kernel.definition().verify().unwrap();
            let compile = |plan: PeerPlan| {
                let plan = if symmetric { plan.with_multimem(&target).unwrap() } else { plan };
                let options = options.clone().with_peers(plan);
                Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap()
            };

            // A cyclic permutation of the shards is valid but cannot use the rank as a shard number.
            let rotated = plan(1);
            assert!(Program::collective(&rotated.programs).is_none());
            if !gather && symmetric {
                assert!(matches!(rotated.with_multimem(&target), Err(Error::Unsupported { .. })));
            } else {
                let _: [_; N] = named_operations(&compile(rotated), "scf.while");
            }

            let mut invalid = plan(0);
            assert!(Program::collective(&invalid.programs).is_some());
            let phases = &mut Arc::get_mut(&mut invalid.programs).unwrap()[N - 1].phases;
            let Step::Signal(releases) = &mut phases[if gather { 0 } else { 2 }][usize::from(gather)] else {
                unreachable!()
            };
            releases[0].value += 1;
            assert!(Program::collective(&invalid.programs).is_none());

            let module = compile(plan(0));
            assert_eq!(module.as_operation().unwrap().has_attribute("mosaic_gpu.multimem_used"), symmetric);
            let operations = operations(&module);
            let count = |name: &str| operations.iter().filter(|op| op.name().as_str() == Ok(name)).count();
            let _: [_; 1] = named_operations(&module, "scf.while");
            let orderings = operations
                .iter()
                .filter(|op| op.name().as_str() == Ok("llvm.fence"))
                .map(|op| op.integer_attribute("ordering").unwrap().signless_value())
                .collect::<Vec<_>>();
            let updates = operations
                .iter()
                .filter(|op| {
                    op.name().as_str() == Ok("llvm.inline_asm")
                        && op.string_attribute("asm_string").unwrap().string().as_str()
                            == Ok("multimem.red.release.sys.global.add.u32 [$1], $0;")
                })
                .collect::<Vec<_>>();
            assert_eq!(updates.len(), usize::from(symmetric));
            if symmetric {
                assert_eq!(orderings, [ACQUIRE]);
                let options = options.clone().with_peers(plan(0));
                let ordinary =
                    Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
                let _: [_; 0] = named_operations(&ordinary, "llvm.inline_asm");
                let _: [_; 2] = named_operations(&ordinary, "llvm.fence");
            } else {
                assert_eq!(orderings, [RELEASE, ACQUIRE]);
            }
            assert_eq!(count("llvm.atomicrmw"), usize::from(size > 128));
            assert_eq!(count("nvvm.fence.proxy"), usize::from(size == 128) + usize::from(symmetric));
            assert_eq!(count("llvm.inline_asm"), if size == 128 { 9 } else { usize::from(symmetric) });

            let atomics = |name: &str| {
                operations
                    .iter()
                    .filter(|op| {
                        op.name().as_str() == Ok(name)
                            && op.integer_attribute("ordering").is_ok_and(|v| v.signless_value() == RELAXED)
                    })
                    .copied()
                    .collect::<Vec<_>>()
            };
            let pending = operations
                .iter()
                .find(|op| {
                    op.name().as_str() == Ok("arith.cmpi")
                        && op
                            .parent_operation()
                            .unwrap()
                            .is_some_and(|parent| parent.name().as_str() == Ok("scf.while"))
                        && op.integer_attribute("predicate").unwrap().signless_value()
                            == IntegerComparisonPredicate::UnsignedLessThan as i64
                })
                .unwrap();
            let required = if symmetric { N } else { N - 1 };
            assert_eq!(integer_constant(pending.operand_value(1).unwrap()), required as i64);
            let stores = atomics("llvm.store");
            let polls = atomics("llvm.load");
            assert_eq!(stores.len(), if symmetric { 0 } else { N - 1 });
            assert_eq!(polls.len(), if symmetric { 1 } else { N });
            if symmetric {
                // The multicast signal and local poll use distinct aliases of the counter. The issuing thread
                // must order the two accesses before acquiring the transfers published by the other ranks.
                let position = |op| operations.iter().position(|candidate| candidate == op).unwrap();
                let release = position(updates[0]);
                let alias = operations.iter().rposition(|op| op.name().as_str() == Ok("nvvm.fence.proxy")).unwrap();
                let poll = position(&polls[0]);
                let acquire = operations.iter().position(|op| op.name().as_str() == Ok("llvm.fence")).unwrap();
                assert!(release < alias && alias < poll && poll < acquire);
            }

            // Evaluate generated addresses for every sender. Give the counters a nonzero allocation offset
            // whenever the caller uses a symmetric mapping.
            let base = |word: usize| (word + 1) << 24;
            let counter = |rank: usize| base(HEADER_WORDS + N + rank) + if symmetric { 4096 } else { 0 };
            for rank in 0..N {
                let mut values = Vec::new();
                for op in &operations {
                    if op.name().as_str() == Ok("memref.load") {
                        let index = evaluate(op.operand_value(1).unwrap(), values.clone());
                        let word = if index == 0 { rank } else { base(index) };
                        values.push((op.result(0).unwrap().as_ref(), word));
                    } else if op.name().as_str() == Ok("arith.subi")
                        && op.result(0).unwrap().r#type().unwrap() == context.signless_integer_type(64)
                    {
                        values.push((op.result(0).unwrap().as_ref(), 4096));
                    }
                }

                if symmetric {
                    let pointer = updates[0].operand_value(0).unwrap();
                    let increment = updates[0].operand_value(1).unwrap();
                    let slot = HEADER_WORDS + 4 * N + 1;
                    assert_eq!(evaluate(pointer, values.clone()), base(slot) + 4096);
                    assert_eq!(evaluate(increment, values.clone()), 1);
                }
                let targets = (0..N).filter(|&target| gather || target != rank);
                for (store, target) in stores.iter().zip(targets) {
                    let address = evaluate(store.operand_value(1).unwrap(), values.clone());
                    assert_eq!(address, counter(target) + 4 * rank);
                }
                for (sender, poll) in polls.iter().enumerate() {
                    let address = evaluate(poll.operand_value(0).unwrap(), values.clone());
                    assert_eq!(address, counter(rank) + 4 * sender);
                }

                let stride = 4 * elements;
                let offsets = operations
                    .iter()
                    .filter(|op| {
                        op.name().as_str() == Ok("arith.muli")
                            && op.result(0).unwrap().r#type().unwrap() == context.signless_integer_type(64)
                            && producer(op.operand_value(1).unwrap())
                                .integer_attribute("value")
                                .is_ok_and(|v| v.signless_value() == stride as i64)
                    })
                    .map(|op| evaluate(op.result(0).unwrap().as_ref(), values.clone()))
                    .collect::<Vec<_>>();
                assert_eq!(offsets, [rank * stride]);
            }

            assert_serializes(&module);
        }

        check::<2>(128, true, true);
        check::<4>(128, true, true);
        check::<8>(128, true, true);
        check::<8>(256, true, true);
        check::<8>(384, false, false);
        check::<2>(384, false, true);
        check::<3>(384, false, true);
        check::<8>(384, false, true);
    }

    #[test]
    fn test_peer_plan_emit_leading_multicasts() {
        let elements = 1 << 16;
        let (kernel, options) = transfer_kernel(2 * elements, &[4 * elements; 2], false);
        let steps = [0, 1, 2, 3].map(|rank| {
            let copy = |index| PeerStep::MulticastStore {
                source: PeerWindow::new(1, index * elements),
                destination: PeerWindow::new(2 + index, rank * elements),
                elements,
            };

            [
                copy(0),
                copy(1),
                PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                PeerStep::Run,
                PeerStep::Wait { semaphore: 0, count: 4 },
                PeerStep::Run,
            ]
        });

        let devices = mesh(4);
        let kernel = PeerKernel::new_with_ranks(kernel.definition().clone(), vec![], 4).unwrap();
        let protocol = kernel.verify_protocol(&devices, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
        let target = Target::new(10, 0).unwrap();
        let ordinary = PeerPlan::new(&protocol).unwrap();
        let symmetric = ordinary.clone().with_multimem(&target).unwrap();
        assert_eq!(symmetric.symmetric_outputs(), [0, 1]);

        // Counts the uses of the offsets of symmetric buffers, the alias fences and the multicast stores.
        let context = Context::new();
        let compile = |kernel: &PeerKernel<GpuOperation>, options: &Options, plan: &PeerPlan, workers| {
            let verified = kernel.definition().verify().unwrap();
            let options = options.clone().with_peers(plan.clone());
            let schedule = KernelSchedule::default().with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let module = Compiler.module(&context, &verified, &target, &options, &schedule).unwrap();
            let operations = operations(&module);
            let offsets = operations
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("arith.subi"))
                .filter(|operation| operation.result(0).unwrap().r#type().unwrap() == context.signless_integer_type(64))
                .map(|operation| operation.result(0).unwrap().as_ref())
                .collect::<Vec<_>>();

            // The last offset belongs to the counters. Count only uses of the ordinary inputs and outputs.
            let buffers = plan.symmetric_inputs().len() + plan.symmetric_outputs().len();
            assert_eq!(offsets.len(), buffers + usize::from(plan.symmetric_counters()));
            let offsets = &offsets[..buffers];
            let uses = operations
                .iter()
                .filter(|operation| operation.operand_values().any(|value| offsets.contains(&value.unwrap())))
                .count();
            let [fences, stores] = ["nvvm.fence.proxy", "llvm.inline_asm"]
                .map(|name| operations.iter().filter(|operation| operation.name().as_str() == Ok(name)).count());
            let report = Compiler.report(&verified, &target, &options, &schedule);
            ([uses, fences, stores], report.settings()["peer_transfer_blocks"].clone())
        };

        // The address table contains the base of the allocation of every symmetric output. Each address of an output
        // must therefore include its offset, even if the blocks share all multicasts. Every output has one address for
        // the body and four for the ordinary stores of each rank. Four reads per thread cover sixteen stores.
        // Shared multicasts need no alias fence.
        let blocks = "64 blocks to store 524288 and load 0 bytes before the body";
        let reason = "through ordinary instead of multicast addresses";
        assert_eq!(compile(&kernel, &options, &ordinary, 148), ([0, 0, 0], KernelSetting::Applied(blocks.into())));
        assert_eq!(
            compile(&kernel, &options, &symmetric, 148),
            ([34, 0, 0], KernelSetting::Applied(format!("{blocks}, {reason}")))
        );
        assert_eq!(compile(&kernel, &options, &symmetric, 1).0, [10, 4, 64]);

        // With sixteen workers every block already has a full group of eight reads per transfer.
        let first = &protocol.transfers()[0];
        assert_eq!(transfers::groups(first, false, 128, 16), (8, 16));
        assert_eq!(transfers::groups(first, false, 128, 32), (4, 32));

        // The blocks share a reduction of inputs, which never uses multicast addresses. The later multicast still does,
        // so each rank needs an alias fence before the multicast and another one before the signal.
        let elements = 1 << 14;
        let (kernel, options) = transfer_kernel(2 * elements, &[elements, 8], false);
        let steps = [0, 1].map(|rank| {
            let window = |parameter, offset| PeerWindow::new(parameter, offset);
            let (source, destination) = (window(1, rank * elements), window(2, 0));
            let reduction = PeerReduction::Sum;
            [
                PeerStep::LoadReduce { source, destination, elements, reduction },
                PeerStep::Run,
                PeerStep::MulticastStore { source: window(1, 0), destination: window(3, 4 * rank), elements: 4 },
                PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                PeerStep::Wait { semaphore: 0, count: 2 },
                PeerStep::Run,
            ]
        });

        let mesh = mesh(2);
        let protocol = kernel.verify_protocol(&mesh, [&steps[0], &steps[1]]).unwrap();
        let mixed = PeerPlan::new(&protocol).unwrap().with_multimem(&target).unwrap();
        assert_eq!(mixed.symmetric_outputs(), [1]);

        let blocks = "16 blocks to store 65536 and load 65536 bytes before the body";
        let expected = ([3, 4, 2], KernelSetting::Applied(blocks.into()));
        assert_eq!(compile(&kernel, &options, &mixed, 148), expected);

        // The address of a symmetric input also includes its offset, for the two sources of each reduction and for the
        // source of each multicast. It needs no more fences or multicasts.
        let mixed = PeerPlan { symmetric_inputs: [1].into(), ..mixed };
        let expected = ([9, 4, 2], KernelSetting::Applied(blocks.into()));
        assert_eq!(compile(&kernel, &options, &mixed, 148), expected);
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
            whole(DataType::BF16, [2 * ROWS, COLUMNS], KernelParameterAccess::WriteOnly),
        ];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [left, right, rank, shard, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let first = rank.read()?.reshape([])?.equal(&context.scalar::<i32>(0)?)?.broadcast_to([ROWS, COLUMNS])?;
            let second = first.not()?;

            // A WGMMA product returns its sum, so the kernel has no separate wait that a store could precede. Each
            // rank therefore stores a left tile on the other device before the product that reads the tile.
            for (left, next, masks) in [(left, Some(shard), [&first, &second]), (shard, None, [&second, &first])] {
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
                    kernel.exchange(&[next], &[next])?;
                }
            }
            Ok(())
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 3 }]).unwrap();

        let steps = handoff();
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
        for (rank, (outputs, right)) in outputs.iter().zip(&right).enumerate() {
            let product = left.iter().flat_map(|left| left.chunks(CONTRACTED)).flat_map(|row| {
                (0..COLUMNS).map(move |column| {
                    row.iter().zip(right[column..].iter().step_by(COLUMNS)).map(|(left, right)| left * right).sum()
                })
            });
            assert_eq!(outputs[0], inputs[1 - rank][0]);
            assert_eq!(outputs[1], matrix(COLUMNS, &product.collect::<Vec<f32>>()));
        }

        let options = Options::default().with_loop_schedule(choice).with_peers(PeerPlan::new(&protocol).unwrap());
        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

        // Each step issues and commits four instructions of depth 16. At the exchange point between the two products,
        // each rank waits for the shard of the other one.
        let _: [_; 24] = named_operations(&module, "nvvm.wgmma.commit.group.sync.aligned");
        let names = operations(&module).into_iter().map(|operation| operation.name().as_str().unwrap().to_owned());
        let names = names.filter(|name| matches!(name.as_str(), "nvvm.wgmma.mma_async" | "scf.while"));
        let names = names.collect::<Vec<_>>();
        let groups = names.chunk_by(|left, right| left == right).map(|group| (group[0].as_str(), group.len()));
        let expected = [("nvvm.wgmma.mma_async", 12), ("scf.while", 2), ("nvvm.wgmma.mma_async", 12)];
        assert_eq!(groups.collect::<Vec<_>>(), expected);
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_transfer_blocks() {
        let mesh = mesh(2);
        let target = Target::new(10, 0).unwrap();
        let context = Context::new();
        let ordinary = |elements| transfer_kernel(elements, &[2 * elements], false);
        let blocks =
            |steps: [Vec<_>; 2], (kernel, options): (PeerKernel<GpuOperation>, Options), target: &Target, schedule| {
                let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
                let plan = PeerPlan::new(&protocol).unwrap();

                // One word per rank precedes the count of the arrivals.
                assert_eq!(plan.counter_words(), 3);
                let options = options.with_peers(plan);
                let verified = kernel.definition().verify().unwrap();
                let report = Compiler.report(&verified, target, &options, &schedule);
                let module = Compiler.module(&context, &verified, target, &options, &schedule).unwrap();
                let [launch] = named_operations(&module, "gpu.launch");
                let count = integer_constant(launch.operand_value(1).unwrap());
                (count, report)
            };
        let setting = |report: &KernelCompilerReport| match &report.settings()["peer_transfer_blocks"] {
            KernelSetting::Applied(value) => value.clone(),
            other => panic!("unexpected setting {other:?}"),
        };

        // A block copies 16 KiB at a time. Only rank zero has leading transfers, but both ranks launch the same blocks.
        let schedule = KernelSchedule::default();
        let (count, report) = blocks(gather_steps(1 << 16), ordinary(1 << 16), &target, schedule);
        assert_eq!(
            (count, setting(&report).as_str()),
            (16, "16 blocks to store 262144 and load 0 bytes before the body")
        );

        let (count, report) = blocks(gather_steps(1 << 20), ordinary(1 << 20), &target, schedule);
        assert_eq!(
            (count, setting(&report).as_str()),
            (148, "148 blocks to store 4194304 and load 0 bytes before the body")
        );

        // A block waits for its loads, so a reduction is worth sharing at a smaller size. Its own input does not count.
        let elements = 1 << 14;
        let reduction = [0, 1].map(|rank| {
            let source = PeerWindow::new(1, rank * elements);
            let destination = PeerWindow::new(2, 0);
            let reduction = PeerReduction::Sum;
            vec![PeerStep::LoadReduce { source, destination, elements, reduction }, PeerStep::Run, PeerStep::Run]
        });

        let (count, report) = blocks(reduction, transfer_kernel(2 * elements, &[elements], false), &target, schedule);
        assert_eq!(
            (count, setting(&report).as_str()),
            (16, "16 blocks to store 65536 and load 65536 bytes before the body")
        );

        // The worker limit of the schedule also applies here.
        for limit in [1, 5, 200] {
            let schedule = schedule.with_persistent_workers(NonZeroUsize::new(limit).unwrap());
            let (count, report) = blocks(gather_steps(1 << 20), ordinary(1 << 20), &target, schedule);
            assert_eq!(count, limit.min(148) as i64);
            assert_eq!(report.effective_schedule().persistent_workers().map(NonZeroUsize::get), Some(limit.min(148)));
        }

        // Other cases keep a single block.
        let (count, report) = blocks(gather_steps(1 << 13), ordinary(1 << 13), &target, schedule);
        let expected = "1 block to store 32768 and load 0 bytes before the body, because the transfers are too short \
                        to share";
        assert_eq!((count, setting(&report).as_str()), (1, expected));
        let (count, report) = blocks(gather_steps(1 << 20), ordinary(1 << 20), &Target::new(12, 0).unwrap(), schedule);
        let expected = "1 block to store 4194304 and load 0 bytes before the body, because the target has an unknown \
                        number of processors";
        assert_eq!((count, setting(&report).as_str()), (1, expected));

        let (kernel, options) = ordinary(1 << 20);
        let LoopSchedule::Explicit(native) = options.loop_schedule().clone() else {
            panic!("expected an explicit schedule");
        };

        let native = native.with_unverified_native_code().unwrap();
        let (count, report) =
            blocks(gather_steps(1 << 20), (kernel, options.with_loop_schedule(native)), &target, schedule);
        let expected =
            "1 block to store 4194304 and load 0 bytes before the body, because the body can contain native code";
        assert_eq!((count, setting(&report).as_str()), (1, expected));
        let (count, report) =
            blocks(gather_steps(1 << 20), transfer_kernel(1 << 20, &[1 << 21], true), &target, schedule);
        let expected = "1 block to store 4194304 and load 0 bytes before the body, because the body uses tensor memory";
        assert_eq!((count, setting(&report).as_str()), (1, expected));
    }

    #[test]
    fn test_lowering_peer_exchange() {
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation = KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output]).unwrap();
        let launch = Launch::new(32).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [local, tile, copy] = references.as_slice() else { unreachable!() };
            tile.write(&local.read()?)?;
            kernel.exchange(&[tile], &[tile])?;
            copy.write(&tile.read()?)
        })
        .unwrap();
        let kernel = PeerKernel::new_with_ranks(definition, vec![PeerBinding::Output { parameter: 1 }], 3).unwrap();
        let ready = [1, 2, 0].map(|rank| [PeerSignal::Single { rank, semaphore: 0, count: 1 }]);
        let steps = ready.each_ref().map(|signal| {
            [PeerStep::Run, PeerStep::Signal(signal), PeerStep::Wait { semaphore: 0, count: 1 }, PeerStep::Run]
        });
        let mesh = mesh(3);
        let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
        let options = Options::default().with_loop_schedule(choice).with_peers(PeerPlan::new(&protocol).unwrap());

        let context = Context::new();
        let verified = kernel.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
        let operations = operations(&module);

        // The first word of the address table is the rank. Find the table entries that supply the address of a buffer
        // on ranks zero to two. Buffers in shared memory and the input of this rank do not use the table.
        let word = operations.iter().find(|operation| operation.name().as_str() == Ok("memref.load")).unwrap();
        let word = word.result(0).unwrap().as_ref();
        let entries = |mut value: ValueRef<'_, '_, '_>| {
            loop {
                let operation = value.cast::<OperationResultRef>()?.operation().unwrap();
                let input = |index| operation.operand_value(index).unwrap();
                value = match operation.name().as_str().unwrap() {
                    "memref.load" => return Some([0, 1, 2].map(|rank| evaluate(input(1), vec![(word, rank)]))),
                    "builtin.unrealized_conversion_cast" | "llvm.inttoptr" => input(0),
                    "llvm.insertvalue" if producer(input(1)).name().as_str() == Ok("llvm.mlir.constant") => input(0),
                    "llvm.insertvalue" => input(1),
                    _ => return None,
                };
            }
        };

        let mut accesses = Vec::new();
        for operation in &operations {
            let access = match operation.name().as_str().unwrap() {
                "memref.load" => entries(operation.operand_value(0).unwrap()).map(|entries| ("load", entries)),
                "memref.store" => entries(operation.operand_value(1).unwrap()).map(|entries| ("store", entries)),
                "scf.while" => Some(("wait", [0; 3])),
                _ => None,
            };
            accesses.extend(access);
        }
        accesses.dedup();

        // Four header words precede one row of three addresses per buffer. The local copy needs no table lookup.
        // Each rank writes the tile of the next rank. After the exchange it reads the tile that it received.
        let expected = [("store", [11, 12, 10]), ("wait", [0; 3]), ("load", [10, 11, 12])];
        assert_eq!(accesses, expected);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_peer_steps() {
        fn check<const N: usize>() {
            let target = Target::new(10, 0).unwrap();
            let (kernel, options) = total::<N>();
            let context = Context::new();
            let verified = kernel.definition().verify().unwrap();
            let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
            let operations = operations(&module);

            // Releases and transfers use pointers to global memory, while the body accesses its arrays through
            // memrefs. It stores a shared snapshot, a shared result and the output on both sides of the point.
            // The block joins before each release and before it uses acquired values. The last phase only contains the
            // final rendezvous. Only the address table has 64-bit elements. The entry, each phase and each transfer
            // start with their reads of it, so none of them delays a signal or a poll.
            let word = context.signless_integer_type(64);
            let mut phases = Vec::new();
            for operation in &operations {
                let ordering = operation.integer_attribute("ordering").map_or(0, |ordering| ordering.signless_value());
                let phase = match operation.name().as_str().unwrap() {
                    "llvm.fence" if ordering == 5 => "release",
                    "llvm.fence" if ordering == 4 => "acquire",
                    "llvm.store" if ordering == 2 => "signal",
                    "llvm.load" if ordering == 2 => "poll",
                    "llvm.load" if operation.has_attribute(llvm::VOLATILE_ATTRIBUTE) => "read partial",
                    "llvm.store" if operation.has_attribute(llvm::VOLATILE_ATTRIBUTE) => "write total",
                    "memref.load" if operation.result(0).unwrap().r#type().unwrap() == word => "address",
                    "memref.store" => "body",
                    "gpu.barrier" => "join",
                    _ => continue,
                };
                if phases.last() != Some(&phase) {
                    phases.push(phase);
                }
            }
            let wait = ["address", "join", "release", "signal", "poll", "acquire", "join"];
            let exchange = [wait.as_slice(), &["address", "read partial", "write total", "join"]].concat();
            let body = ["body", "join"].repeat(3);
            let expected = [vec!["address"], body.clone(), exchange.repeat(N), body, wait.repeat(N)].concat();
            assert_eq!(phases, expected);

            assert_serializes(&module);
        }

        check::<2>();
        check::<8>();
    }

    #[test]
    fn test_peer_memory_steps_alias_fences() {
        /// Returns the native transfers and the alias fences of whole blocks in program order. Thread zero also has an
        /// alias fence before each signal, directly before the ordinary fence. Only the ordinary fence of a wait shares
        /// its block with a loop. A `join` is a barrier that directly follows a signal.
        fn accesses(kernel: &PeerKernel<GpuOperation>, options: Options, steps: [&[PeerStep]; 2]) -> Vec<&'static str> {
            let target = Target::new(10, 0).unwrap();
            let mesh = mesh(2);
            let protocol = kernel.verify_protocol(&mesh, steps).unwrap();
            let options = options.with_peers(PeerPlan::new(&protocol).unwrap().with_multimem(&target).unwrap());
            let context = Context::new();
            let verified = kernel.definition().verify().unwrap();
            let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

            let mut accesses = Vec::new();
            let mut signaled = false;
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.fence.proxy" => accesses.push("fence"),
                    "scf.if" => signaled = false,
                    "gpu.barrier" if std::mem::take(&mut signaled) => accesses.push("join"),
                    "llvm.fence" => {
                        let mut statements = operation.parent_block().unwrap().unwrap().operations().unwrap();
                        if statements.all(|statement| statement.unwrap().name().as_str() != Ok("scf.while")) {
                            assert_eq!(accesses.pop(), Some("fence"));
                            signaled = true;
                        }
                    }
                    "llvm.inline_asm" => {
                        accesses.push("multicast");
                        signaled = false;
                    }
                    "llvm.store" if operation.has_attribute(llvm::VOLATILE_ATTRIBUTE) => accesses.push("store"),
                    _ => {}
                }
            }

            assert_serializes(&module);

            accesses
        }

        // Rank zero copies its first window into the second window of both ranks. Only the multicast uses an alias.
        let kernel = pair(DataType::U32, 64);
        let window = |index: usize| PeerWindow::new(1, 16 * index);
        let copy = PeerStep::MulticastStore { source: window(0), destination: window(1), elements: 16 };
        let reuse = PeerStep::Load { rank: 0, source: window(1), destination: window(2), elements: 16 };
        let other = PeerStep::Load { rank: 0, source: window(0), destination: window(3), elements: 16 };
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let notify = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]);
        let reply = PeerStep::Signal(&[PeerSignal::Single { rank: 0, semaphore: 1, count: 1 }]);
        let wait = PeerStep::Wait { semaphore: 1, count: 1 };
        let run = PeerStep::Run;
        let receiver = [run, publish, ready, wait];
        let pairs: [(&[_], &[_], &[_]); 7] = [
            // The signal and the wait order the copy with the kernel body, but only a fence orders it with the reuse.
            (&[run, publish, ready, copy, reuse, notify], &receiver, &["multicast", "fence", "store"]),
            (&[run, publish, ready, copy, other, notify], &receiver, &["multicast", "store"]),
            // A transfer of other elements in between makes no difference.
            (&[run, publish, ready, copy, other, reuse, notify], &receiver, &["multicast", "store", "fence", "store"]),
            // The other threads must join the fence of thread zero, unless a wait after the signal does so.
            (&[run, publish, ready, copy, notify, reuse], &receiver, &["multicast", "join", "store"]),
            (
                &[run, publish, ready, copy, notify, wait, reuse],
                &[run, publish, ready, wait, reply],
                &["multicast", "store"],
            ),
            // The fence of a signal before the copy does not cover the copy, even if a wait follows.
            (
                &[run, publish, ready, notify, copy, wait, reuse, notify],
                &[run, publish, ready, wait, reply, wait],
                &["multicast", "fence", "store"],
            ),
            // A rank that has not sent a signal must order the copy with its own kernel body.
            (&[run, wait, copy, notify], &[run, reply, wait], &["fence", "multicast"]),
        ];
        for (first, second, expected) in pairs {
            assert_eq!(accesses(&kernel, Options::default(), [first, second]), expected);
        }

        // The body reads what it receives at an exchange point through an ordinary address. No body follows the final
        // phase, so it needs no such fence.
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output.clone(), output]).unwrap();
        let (definition, choice) =
            ExplicitKernel::trace(operation, Launch::new(32).unwrap(), |kernel, references, _| {
                references[1].write(&references[0].read()?)?;
                kernel.exchange(&[&references[1]], &[&references[2]])?;
                references[3].write(&references[2].read()?)
            })
            .unwrap();
        let kernel = PeerKernel::new(definition, vec![]).unwrap();
        let [source, destination] = [1, 2].map(|parameter| PeerWindow::new(parameter, 0));
        let copy = PeerStep::MulticastStore { source, destination, elements: 4 };
        let sum = PeerStep::LoadReduce { source, destination, elements: 4, reduction: PeerReduction::Sum };
        let options = Options::default().with_loop_schedule(choice);
        let steps: [&[_]; 2] = [&[run, wait, copy, notify, run], &[run, reply, wait, run]];
        assert_eq!(accesses(&kernel, options.clone(), steps), ["fence", "multicast", "join"]);
        let steps = [run, publish, ready, sum, run];
        assert_eq!(accesses(&kernel, options, [&steps; 2]), ["multicast", "store", "fence"].repeat(2));

        // Several blocks share the first copy through ordinary addresses. The last block then multicasts to the same
        // elements. One join orders the multicast with the body, and the exchange point after the signal of rank one
        // has the other.
        let elements = 1 << 16;
        let (kernel, options) = transfer_kernel(elements, &[elements], false);
        let (source, destination) = (PeerWindow::new(1, 0), PeerWindow::new(2, 0));
        let copy = PeerStep::MulticastStore { source, destination, elements };
        let steps: [&[_]; 2] = [&[copy, copy, publish, run, ready, run], &[publish, run, ready, run]];
        let expected = [&["store"; 16][..], &["fence"], &["multicast"; 8], &["join"; 2]].concat();
        assert_eq!(accesses(&kernel, options, steps), expected);
    }

    #[test]
    #[ignore = "requires two B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_stage_peer_kernel_warp_mma_gpu() {
        let session = gpu_session();
        let devices = session.client().addressable_devices().unwrap();
        let [first, second] = devices.as_slice() else { panic!("expected exactly two devices") };
        let (logical, rows, types) = peer_types();
        let kernel = exchange();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap(),
            Options::default().with_launch(Launch::new(128).unwrap()),
            KernelSchedule::default(),
            MosaicGpuCustomCallAdapter,
            1,
        )
        .unwrap();

        // The second invocation uses the first one's incoming output as its accumulator. Noncommuting matrices and
        // distinct accumulators distinguish missing, duplicated and reversed exchanges.
        let inputs = peer_inputs(0);

        // After both bodies publish their results, rank 0 reads two rows from rank 1 and sends them back in different
        // positions. The multicast overlaps its own source. Rank 1 must see both writes before summing.
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let row_0 = PeerWindow::new(3, 0);
        let row_1 = PeerWindow::new(3, 16);
        let row_2 = PeerWindow::new(3, 32);
        let sender = [
            PeerStep::Run,
            publish,
            ready,
            PeerStep::Load { rank: 1, source: row_0, destination: row_1, elements: 32 },
            PeerStep::Store { rank: 1, source: row_1, destination: PeerWindow::new(3, 64), elements: 32 },
            PeerStep::MulticastStore { source: row_1, destination: row_2, elements: 32 },
            PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]),
        ];
        let receiver = [
            PeerStep::Run,
            publish,
            ready,
            PeerStep::Wait { semaphore: 1, count: 1 },
            PeerStep::LoadReduce { source: row_0, destination: row_1, elements: 64, reduction: PeerReduction::Sum },
        ];

        for order in [[first, second], [second, first]] {
            let devices = order.map(|device| Device::from_pjrt(device).unwrap());
            let mesh = DeviceMesh::new(logical.clone(), devices.into()).unwrap();
            let protocol = kernel.verify_protocol(&mesh, [&sender, &receiver]).unwrap();
            let intermediate = protocol.interpret([&inputs[0], &inputs[1]], 1).unwrap();
            let next = [0, 1].map(|rank| [inputs[rank][0].clone(), intermediate[rank][0].clone()]);
            let expected = kernel.interpret([&next[0], &next[1]], 1).unwrap();
            let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding.clone());
            let staged = StagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
                |_, _, inputs: Vec<CompilationTracer<Session>>| {
                    let inputs = inputs.project_parameters::<ArrayType>()?;
                    let results = shard_map(
                        |(matrix, accumulator): (ArrayTracer, ArrayTracer)| {
                            let matrix = matrix.into_value();
                            let context = matrix.context();
                            let inputs = [matrix.clone(), accumulator.into_value()];
                            let first = context.stage_peer_protocol(&protocol, &inputs)?.remove(0);
                            let inputs = [matrix.clone(), first.clone()];
                            let second = context.stage_peer_kernel(&kernel, "device", &inputs)?.remove(0);
                            vec![first, second].project_parameters::<ArrayType>()
                        },
                        (inputs[0].clone(), inputs[1].clone()),
                        logical.clone(),
                        (rows.clone(), rows.clone()),
                        vec![rows.clone(), rows.clone()],
                        ShardMapOptions::new(),
                    )?;
                    Ok(results.into_iter().map(|result| result.into_value()).collect())
                },
                vec![],
                types.clone().map(Into::into).into(),
                options,
            )
            .unwrap();
            let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
            let arguments = [0, 1].map(|index| {
                let bytes = [inputs[0][index].storage_bytes(), inputs[1][index].storage_bytes()].concat();
                XlaValue::Array(
                    XlaArray::from_host_buffer(&session, types[index].clone(), mesh.clone(), None, bytes).unwrap(),
                )
            });
            let outputs = compiled.executable().execute(&session, arguments.into()).unwrap();
            assert_eq!(outputs.len(), 2);
            for (output, results) in outputs.iter().zip([&intermediate, &expected]) {
                let XlaValue::Array(output) = output else { panic!("expected an array") };
                for (device, result) in mesh.devices().iter().zip(results) {
                    let shard = output.device_shard(device.id()).unwrap();
                    assert_eq!(shard.copy_to_host_bytes().unwrap(), result[0].storage_bytes());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_warp_mma_gpu() {
        let session = gpu_session();
        let devices = session.client().addressable_devices().unwrap();
        let (logical, _, types) = peer_types();
        let mesh = DeviceMesh::new(logical, devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect())
            .unwrap();
        let kernel = exchange();

        // Both ranks publish remote outputs before rank zero reads a row and sends it back to a different position.
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let sender = [
            PeerStep::Run,
            publish,
            ready,
            PeerStep::Load {
                rank: 1,
                source: PeerWindow::new(3, 0),
                destination: PeerWindow::new(3, 16),
                elements: 16,
            },
            PeerStep::Store {
                rank: 1,
                source: PeerWindow::new(3, 16),
                destination: PeerWindow::new(3, 32),
                elements: 16,
            },
            PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]),
        ];
        let receiver = [PeerStep::Run, publish, ready, PeerStep::Wait { semaphore: 1, count: 1 }];
        let protocol = kernel.verify_protocol(&mesh, [&sender, &receiver]).unwrap();
        check_native_peer(&session, &protocol, Options::default(), types, &[0, 31, 7].map(peer_inputs));
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_matrix_transfers_gpu() {
        let session = gpu_session();
        let (mesh, _) = vector_mesh(&session, 2);
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated],
        )
        .unwrap();
        let matrix = ArrayType::new_static(DataType::BF16, [256, 64]).with_sharding(sharding).unwrap();
        let kernel = matrix_exchange();
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();

        // The two matrices have a single one at (0, 1) and (1, 0). Local reads would give zero on both ranks.
        // Local stores would put the two distinct diagonal entries on the wrong ranks.
        let inputs = [1, 64].map(|index| {
            let mut values = vec![bf16::from_f32(0.0); 128 * 64];
            values[index] = bf16::from_f32(1.0);
            [Array::matrix(128, 64, values).unwrap()]
        });
        check_native_peer(&session, &protocol, Options::default().with_tma(true), [matrix], &[inputs]);
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_ordered_sum_gpu() {
        let session = gpu_session();
        let devices = session.client().addressable_devices().unwrap();
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::new(logical.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let mesh = DeviceMesh::new(logical, devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect())
            .unwrap();

        // Rank one must observe the complete multicast before it can return.
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let sender = |second, elements| {
            let (first, second) = (PeerWindow::new(1, 0), PeerWindow::new(1, second));
            [
                PeerStep::Run,
                publish,
                ready,
                PeerStep::LoadReduce { source: first, destination: second, elements, reduction: PeerReduction::Sum },
                PeerStep::MulticastStore { source: second, destination: first, elements },
                PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]),
            ]
        };

        let receiver = [PeerStep::Run, publish, ready, PeerStep::Wait { semaphore: 1, count: 1 }];

        // Exercise signed overflow, ties at the last finite FP8 value and cancellation. Exact host bytes distinguish a
        // saturated result from the required infinity or NaN.
        for (data_type, maximum, increment) in [
            (DataType::F32, 16_777_216.0f32, 1.0),
            (DataType::BF16, 256.0, 1.0),
            (DataType::F16, 2048.0, 1.0),
            (DataType::F8E4M3FN, 448.0, 16.0),
            (DataType::F8E5M2, 57344.0, 4096.0),
        ] {
            let input_type = ArrayType::new_static(data_type, [1024]);
            let input = KernelParameter::whole_array(input_type, KernelParameterAccess::ReadOnly).unwrap();
            let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
            let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
            let definition =
                KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?))
                    .unwrap();
            let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 1 }]).unwrap();
            let inputs = [
                [maximum, maximum, -maximum, 1.0, -1.0, 0.25, -3.0],
                [increment, 2.0 * increment, -2.0 * increment, -1.0, 1.0, 0.125, 4.0],
            ]
            .map(|values| {
                let values = Array::vector(values.into_iter().cycle().take(1024).collect()).unwrap();
                [values.convert_element_type(data_type).unwrap()]
            });

            let input_type = ArrayType::new_static(data_type, [2048]).with_sharding(sharding.clone()).unwrap();

            // The first windows overlap by all but one element, in opposite directions, and their final strip contains
            // a single element. The others are disjoint: whole groups of 16 bytes, an odd count and a misaligned start.
            for (second, elements) in [(1, 257), (512, 512), (512, 511), (513, 511)] {
                let protocol = kernel.verify_protocol(&mesh, [&sender(second, elements), &receiver]).unwrap();
                let types = [input_type.clone()];
                check_native_peer(&session, &protocol, Options::default(), types, std::slice::from_ref(&inputs));
            }
        }
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_multicast_gpu() {
        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 2);

        // Rank zero replaces the second half of both outputs with the first half of its own and then reads its copy
        // back. With symmetric memory, whole groups of 16 bytes take the vector form of the store. The odd window takes
        // the scalar form for wide elements and ordinary stores for narrow ones.
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let source = PeerWindow::new(1, 0);
        let destination = PeerWindow::new(1, 512);
        let receiver = [PeerStep::Run, publish, ready, PeerStep::Wait { semaphore: 1, count: 1 }];
        for data_type in [DataType::F32, DataType::F64, DataType::U32, DataType::BF16, DataType::F8E4M3FN] {
            let kernel = pair(data_type, 1024);
            let inputs = [0, 1024].map(|start| {
                let values = Array::vector((start..start + 1024).map(|value| (value % 97) as f32).collect()).unwrap();
                [values.convert_element_type(data_type).unwrap()]
            });
            let input_type = ArrayType::new_static(data_type, [2048]).with_sharding(sharding.clone()).unwrap();
            for elements in [512, 511] {
                let sender = [
                    PeerStep::Run,
                    publish,
                    ready,
                    PeerStep::MulticastStore { source, destination, elements },
                    PeerStep::Load { rank: 0, source: destination, destination: source, elements },
                    PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]),
                ];
                let protocol = kernel.verify_protocol(&mesh, [&sender, &receiver]).unwrap();
                let types = [input_type.clone()];
                check_native_peer(&session, &protocol, Options::default(), types, std::slice::from_ref(&inputs));
            }
        }
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_exchange_sum_gpu() {
        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 2);

        // Both ranks publish squares twice. Each rank scales the first sum by its own input before it squares the
        // result for the second sum. The publication slots cannot be reused until both ranks have read them.
        let array = ArrayType::new_static(DataType::U32, [1000]);
        let input = KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output.clone(), output]).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [local, partial, total, result] = references.as_slice() else { unreachable!() };
            let value = local.read()?;
            let state = vec![partial.clone(), total.clone(), value.clone(), value];
            let state = local.context().for_loop(0..2, None, state, |_, mut state| {
                state[0].write(&state[3].mul(&state[3])?)?;
                kernel.exchange(&[&state[0]], &[&state[1]])?;
                state[3] = state[1].read()?.mul(&state[2])?;
                Ok(state)
            })?;
            result.write(&state[3])
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![]).unwrap();
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let sum = PeerStep::LoadReduce {
            source: PeerWindow::new(1, 0),
            destination: PeerWindow::new(2, 0),
            elements: 1000,
            reduction: PeerReduction::Sum,
        };
        let done = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 1, count: 1 }]);
        let release = PeerStep::Wait { semaphore: 1, count: 2 };
        let steps =
            [PeerStep::Run, publish, ready, sum, done, release, PeerStep::Run, publish, ready, sum, PeerStep::Run];
        let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();

        // Counters or partial results that survive a launch would show up in the next one.
        let cases = [1u32, 500, 7].map(|offset| {
            [3u32, 11].map(|stride| [Array::vector((0..1000).map(|i| offset + stride * i).collect()).unwrap()])
        });
        let input_type = ArrayType::new_static(DataType::U32, [2000]).with_sharding(sharding).unwrap();
        check_native_peer(&session, &protocol, Options::default().with_loop_schedule(choice), [input_type], &cases);
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_exchange_pipeline_gpu() {
        const ELEMENTS: usize = 256;
        const PAIRS: usize = 2;

        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 2);
        let array = ArrayType::new_static(DataType::U32, [ELEMENTS]);
        let input = KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let parameters = vec![input, output.clone(), output.clone(), output.clone(), output];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [local, a, b, received, result] = references.as_slice() else { unreachable!() };
            let value = local.read()?;

            // Prime slot A on the other rank. Each iteration publishes B before acquiring A, then publishes
            // the next A before acquiring B. The two recurrences use different coefficients to expose stale data.
            a.write(&value)?;
            kernel.exchange(&[a], &[])?;
            let state = vec![a.clone(), b.clone(), received.clone(), value.clone(), value.add(&value)?];
            let state = local.context().for_loop(0..PAIRS, None, state, |_, mut state| {
                for send in [1, 0] {
                    state[send].write(&state[4])?;
                    kernel.exchange(&[&state[send]], &[&state[2]])?;

                    // Compute on the preceding message before waiting to reuse its outgoing slot.
                    let value = state[2].read()?;
                    let twice = value.add(&value)?;
                    let scaled = if send == 1 { twice.add(&value)? } else { twice };
                    state[4] = scaled.add(&state[3])?;
                    kernel.exchange(&[&state[2]], &[])?;
                }
                Ok(state)
            })?;

            // Drain the last A, which no iteration has consumed.
            kernel.exchange(&[], &[received])?;
            result.write(&state[4].add(&received.read()?)?)
        })
        .unwrap();
        let bindings = [1, 2].map(|parameter| PeerBinding::Output { parameter });
        let kernel = PeerKernel::new(definition, bindings.into()).unwrap();

        // Each slot lives on the receiver. Semaphore zero publishes the remote store. Semaphore one releases
        // the slot once the receiver has copied it into its local input for the next computation.
        let ready = [1, 0].map(|rank| [PeerSignal::Single { rank, semaphore: 0, count: 1 }]);
        let released = [1, 0].map(|rank| [PeerSignal::Single { rank, semaphore: 1, count: 1 }]);
        let steps = [0, 1].map(|rank| {
            let publish = PeerStep::Signal(&ready[rank]);
            let acquire = PeerStep::Wait { semaphore: 0, count: 1 };
            let release = PeerStep::Signal(&released[rank]);
            let reuse = PeerStep::Wait { semaphore: 1, count: 1 };
            let receive = |parameter| PeerStep::Load {
                rank,
                source: PeerWindow::new(parameter, 0),
                destination: PeerWindow::new(3, 0),
                elements: ELEMENTS,
            };

            let mut steps = vec![PeerStep::Run, publish];
            for pair in 0..PAIRS {
                for previous in [1, 2] {
                    steps.extend([PeerStep::Run, publish, acquire, receive(previous)]);
                    if pair + 1 == PAIRS && previous == 2 {
                        // Nobody reuses B. A release here would also publish the last A and hide a missing drain.
                        steps.push(PeerStep::Run);
                    } else {
                        steps.extend([release, PeerStep::Run, reuse]);
                    }
                }
            }
            steps.extend([PeerStep::Run, acquire, receive(1), PeerStep::Run]);
            steps
        });
        let protocol = kernel.verify_protocol(&mesh, [&steps[0], &steps[1]]).unwrap();

        let cases = [1u32, 41, 9].map(|offset| {
            [offset, offset + 73]
                .map(|start| [Array::vector((0..ELEMENTS).map(|i| start + 2 * i as u32).collect()).unwrap()])
        });
        let input_type = ArrayType::new_static(DataType::U32, [2 * ELEMENTS]).with_sharding(sharding).unwrap();
        check_native_peer(&session, &protocol, Options::default().with_loop_schedule(choice), [input_type], &cases);
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_exchange_gather_gpu() {
        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 2);

        // The second input is the number of times that a rank updates its shard before it publishes the shard.
        let whole = |data_type, extent, access| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, [extent]), access).unwrap()
        };
        let parameters = vec![
            whole(DataType::U32, 64, KernelParameterAccess::ReadOnly),
            whole(DataType::I32, 1, KernelParameterAccess::ReadOnly),
            whole(DataType::U32, 64, KernelParameterAccess::WriteOnly),
            whole(DataType::U32, 128, KernelParameterAccess::WriteOnly),
            whole(DataType::U32, 128, KernelParameterAccess::WriteOnly),
        ];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [local, steps, shard, gathered, result] = references.as_slice() else { unreachable!() };
            let context = local.context();
            let outputs = context.while_loop(
                10_000,
                None,
                vec![local.read()?, steps.read()?.reshape([])?],
                |context, values| values[1].greater_than(&context.scalar::<i32>(0)?),
                |context, values| {
                    let square = values[0].mul(&values[0])?;
                    Ok(vec![square.add(&values[0])?, values[1].sub(&context.scalar::<i32>(1)?)?])
                },
            )?;
            shard.write(&outputs[0])?;
            kernel.exchange(&[shard], &[gathered])?;
            let gathered = gathered.read()?;
            result.write(&gathered.add(&gathered)?)
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![]).unwrap();

        // Rank zero stores its shard on both ranks and reads the other one. Rank one only copies its own shard.
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let shard = PeerWindow::new(2, 0);
        let (lower, upper) = (PeerWindow::new(3, 0), PeerWindow::new(3, 64));
        let first = [
            PeerStep::Run,
            publish,
            ready,
            PeerStep::MulticastStore { source: shard, destination: lower, elements: 64 },
            PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]),
            PeerStep::Load { rank: 1, source: shard, destination: upper, elements: 64 },
            PeerStep::Run,
        ];
        let second = [
            PeerStep::Run,
            publish,
            ready,
            PeerStep::Load { rank: 1, source: shard, destination: upper, elements: 64 },
            PeerStep::Wait { semaphore: 1, count: 1 },
            PeerStep::Run,
        ];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second]).unwrap();

        // Either rank can be the slow one. The other rank has to poll until the slow rank publishes its shard.
        let cases = [[1, 10_000], [10_000, 1], [0, 0]].map(|steps| {
            [0u32, 1].map(|rank| {
                let values = (0..64).map(|i| 64 * rank + i).collect();
                [Array::vector(values).unwrap(), Array::vector(vec![steps[rank as usize]]).unwrap()]
            })
        });
        let types = [(DataType::U32, 128), (DataType::I32, 2)].map(|(data_type, extent)| {
            ArrayType::new_static(data_type, [extent]).with_sharding(sharding.clone()).unwrap()
        });
        check_native_peer(&session, &protocol, Options::default().with_loop_schedule(choice), types, &cases);
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_collective_matmul_gpu() {
        const ROWS: usize = 128;
        const COLUMNS: usize = 32;
        const DEPTH: usize = 32;
        const STEPS: usize = 3;
        const CONTRACTED: usize = STEPS * DEPTH;

        let session = gpu_session();

        // This ports `collective_matmul_mgpu.py` of Pallas at JAX revision `532b404d` to two devices. The left matrix
        // is split by rows, and each rank has its own right matrix. The last two inputs are the index of the rank and
        // the number of times that the rank squares this index before it starts.
        let whole = |data_type, shape: [usize; 2], access| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, shape), access).unwrap()
        };
        let parameters = vec![
            whole(DataType::BF16, [ROWS, CONTRACTED], KernelParameterAccess::ReadOnly),
            whole(DataType::BF16, [CONTRACTED, COLUMNS], KernelParameterAccess::ReadOnly),
            whole(DataType::I32, [1, 1], KernelParameterAccess::ReadOnly),
            whole(DataType::I32, [1, 1], KernelParameterAccess::ReadOnly),
            whole(DataType::BF16, [ROWS, CONTRACTED], KernelParameterAccess::WriteOnly),
            whole(DataType::BF16, [2 * ROWS, COLUMNS], KernelParameterAccess::WriteOnly),
        ];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            let [left, right, rank, delay, shard, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let tmem = |operation: TmemOperation, inputs: &[_]| {
                context.bind(KernelOperation::Extension(GpuOperation::Tmem(operation.into())), vec![], inputs)
            };

            // Zero and one are their own squares, so the delay does not change the index.
            let state = context.while_loop(
                10_000,
                None,
                vec![rank.read()?.reshape([])?, delay.read()?.reshape([])?],
                |context, values| values[1].greater_than(&context.scalar::<i32>(0)?),
                |context, values| Ok(vec![values[0].mul(&values[0])?, values[1].sub(&context.scalar::<i32>(1)?)?]),
            )?;
            let first = state[0].equal(&context.scalar::<i32>(0)?)?.broadcast_to([ROWS, COLUMNS])?;
            let second = first.not()?;

            let allocation =
                TmemOperation::Allocate { rows: ROWS as u16, columns: COLUMNS as u16, data_type: DataType::F32 };
            let accumulator = tmem(allocation, &[])?.remove(0);

            // Every step stages one tile of each matrix. The first product also stores its left tiles on the other
            // device while the tensor cores read them. The second product reads the shard that arrived in the meantime.
            for (left, next, masks) in [(left, Some(shard), [&first, &second]), (shard, None, [&second, &first])] {
                for step in 0..STEPS {
                    let range = step * DEPTH..(step + 1) * DEPTH;
                    let tile = left.slice_ranges(&[None, Some(range.clone())])?.read()?;
                    let right_tile = right.slice_ranges(&[Some(range.clone()), None])?.read()?;
                    let product = TmemOperation::Mma { accumulate: (step > 0).into(), left_in_tmem: false };
                    let token = tmem(product, &[tile.clone(), right_tile, accumulator.clone()])?;
                    tmem(TmemOperation::Commit, &token)?;
                    if let Some(next) = next {
                        next.slice_ranges(&[None, Some(range)])?.write(&tile)?;
                    }
                    tmem(TmemOperation::Wait, &token)?;
                }

                // Each product fills the row block of the rank that owns its shard.
                let result = tmem(TmemOperation::Load, std::slice::from_ref(&accumulator))?.remove(0);
                let result = result.convert_element_type(DataType::BF16)?;
                for (rows, mask) in [0..ROWS, ROWS..2 * ROWS].into_iter().zip(masks) {
                    context.masked_store(&output.slice_ranges(&[Some(rows), None])?, &result, mask)?;
                }

                if let Some(next) = next {
                    kernel.exchange(&[next], &[next])?;
                }
            }

            tmem(TmemOperation::Release, &[accumulator])?;
            Ok(())
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 4 }]).unwrap();

        // The first product writes the peer's shard buffer. After acquiring the other rank's stores,
        // the second product reads the local buffer directly. No transfer step separates the two runs.
        let steps = handoff();
        let (mesh, _) = vector_mesh(&session, 2);
        let protocol = kernel.verify_protocol(&mesh, [&steps[0], &steps[1]]).unwrap();

        // All elements are between -1 and 1, so the sums are exact in `BF16`.
        let elements = |count: usize, seed: usize| -> Vec<f32> {
            (0..count)
                .map(|index| ((((index ^ seed) as u32).wrapping_mul(0x9e37_79b1) >> 16) % 3) as f32 - 1.0)
                .collect()
        };
        let matrix = |columns: usize, elements: &[f32]| {
            let elements = elements.iter().map(|&element| bf16::from_f32(element)).collect::<Vec<_>>();
            Array::matrix(elements.len() / columns, columns, elements).unwrap()
        };

        // Either rank can be the slow one.
        let cases = [[1, 10_000], [10_000, 1]].map(|delays: [i32; 2]| {
            let left = delays.map(|delay| elements(ROWS * CONTRACTED, delay as usize));
            let right = delays.map(|delay| elements(CONTRACTED * COLUMNS, delay as usize + 1));
            let inputs = [0, 1].map(|rank| {
                [
                    matrix(CONTRACTED, &left[rank]),
                    matrix(COLUMNS, &right[rank]),
                    Array::matrix(1, 1, vec![rank as i32]).unwrap(),
                    Array::matrix(1, 1, vec![delays[rank]]).unwrap(),
                ]
            });

            // Every rank holds the product of all rows with its own right matrix.
            let outputs = protocol.interpret([&inputs[0], &inputs[1]], 1).unwrap();
            for (rank, (outputs, right)) in outputs.iter().zip(&right).enumerate() {
                let product = left.iter().flat_map(|left| left.chunks(CONTRACTED)).flat_map(|row| {
                    (0..COLUMNS).map(move |column| {
                        row.iter().zip(right[column..].iter().step_by(COLUMNS)).map(|(left, right)| left * right).sum()
                    })
                });
                assert_eq!(outputs[0], inputs[1 - rank][0]);
                assert_eq!(outputs[1], matrix(COLUMNS, &product.collect::<Vec<f32>>()));
            }
            inputs
        });

        let rows = vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated];
        let sharding = Sharding::new(mesh.logical_mesh().clone(), rows).unwrap();
        let types = [
            (DataType::BF16, [2 * ROWS, CONTRACTED]),
            (DataType::BF16, [2 * CONTRACTED, COLUMNS]),
            (DataType::I32, [2, 1]),
            (DataType::I32, [2, 1]),
        ]
        .map(|(data_type, shape)| ArrayType::new_static(data_type, shape).with_sharding(sharding.clone()).unwrap());
        check_native_peer(&session, &protocol, Options::default().with_loop_schedule(choice), types, &cases);
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_shared_buffers_gpu() {
        let session = gpu_session();
        let (mesh, _) = vector_mesh(&session, 2);
        let rows = vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated];
        let sharding = Sharding::new(mesh.logical_mesh().clone(), rows).unwrap();
        let local = ArrayType::new_static(DataType::U32, [4, 8]);
        let kernel = weigh_rows::definition(&local, &local).unwrap();
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();
        let native = MosaicGpuCustomCallAdapter::bind_peers(
            &protocol,
            Target::new(10, 0).unwrap(),
            Options::default().with_launch(Launch::new(128).unwrap()),
            KernelSchedule::default(),
        )
        .unwrap();

        let global = ArrayType::new_static(DataType::U32, [8, 8]).with_sharding(sharding).unwrap();

        // Compiles one call of the native kernel and a sum for each argument that the kernel does not use.
        let compile = |inputs: usize| {
            let types = vec![global.clone(); inputs];
            compile_body(&session, &mesh, native.binding().clone(), &types, inputs - 1, |mut inputs| {
                let others = inputs.split_off(2);
                let mut outputs = stage_native(&native, inputs)?;
                for other in others {
                    outputs.push(other.add(&other)?);
                }

                Ok(outputs)
            })
        };

        // Element `d` of `values` fills the rows on device `d`.
        let array = |values: [u32; 2]| {
            let bytes = values.iter().flat_map(|value| [*value; 32]).flat_map(u32::to_ne_bytes).collect::<Vec<_>>();
            XlaArray::from_host_buffer(&session, global.clone(), mesh.clone(), None, bytes).unwrap()
        };

        // Shares the buffer of the given source on each device.
        let mixed = |sources: [&XlaArray; 2]| {
            let buffer = |device: usize| Arc::clone(sources[device].device_shard(device).unwrap().buffer().unwrap());
            let buffers = vec![buffer(0), buffer(1)];
            XlaArray::from_shared_addressable_buffers(&session, global.clone(), mesh.clone(), None, buffers).unwrap()
        };

        let check = |output: &XlaValue, expected: [u32; 2]| {
            let XlaValue::Array(output) = output else { panic!("expected an array") };
            for (device, value) in expected.into_iter().enumerate() {
                let bytes = output.device_shard(device).unwrap().copy_to_host_bytes().unwrap();
                assert_eq!(bytes, [value; 32].map(u32::to_ne_bytes).concat());
            }
        };

        // Each device can receive the buffer of the first input also as its second input. The address of a shared
        // buffer does not tell which input of the peer to read.
        let [first, second] = [array([1, 2]), array([3, 4])];
        let compiled = compile(2);
        for (shared, expected) in [
            ([false, false], [3142, 4231]),
            ([true, true], [1122, 2211]),
            ([true, false], [1142, 4211]),
            ([false, true], [3122, 2231]),
        ] {
            let source = |device: usize| if shared[device] { &first } else { &second };
            let inputs = [first.clone(), mixed([source(0), source(1)])].map(XlaValue::Array);
            let outputs = compiled.executable().execute(&session, inputs.to_vec()).unwrap();
            check(&outputs[0], expected);
        }

        // XLA sorts the addresses of all buffers of a call with an unstable algorithm, which can reorder equal ones
        // among more than 16 buffers. Every call passes the first array twice, among arrays that share no buffer. Each
        // device assigns its buffers to these arrays in another order, so that the order of the addresses differs.
        const ARRAYS: usize = 17;
        let compiled = compile(ARRAYS + 1);
        let sources = (0..ARRAYS as u32).map(|index| array([10 + index, 30 + index])).collect::<Vec<_>>();
        let mut order = (0..ARRAYS).collect::<Vec<_>>();
        order.insert(ARRAYS / 2, 0);
        for factor in 2..ARRAYS {
            for shift in 0..ARRAYS {
                let source = |index: usize| [index + shift, factor * index + shift].map(|index| index % ARRAYS);
                let inputs =
                    order.iter().map(|&index| XlaValue::Array(mixed(source(index).map(|index| &sources[index]))));
                let outputs = compiled.executable().execute(&session, inputs.collect()).unwrap();

                // Returns what each device holds of an array.
                let values = |index: usize| {
                    let [left, right] = source(index).map(|index| index as u32);
                    [10 + left, 30 + right]
                };

                let [first, second] = [values(0), values(1)];
                let [left, right] = [0, 1].map(|device| first[device] + 10 * second[device]);
                check(&outputs[0], [100 * left + right, 100 * right + left]);
                for (output, &index) in outputs[1..].iter().zip(&order[2..]) {
                    check(output, values(index).map(|value| 2 * value));
                }
            }
        }
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_leading_transfers_gpu() {
        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 2);

        // The gather divides the transfers of rank zero among many blocks, whereas rank one has no leading transfers.
        // The length of the reduction is not a multiple of the threads, so each thread copies one element at a time.
        // Three calls of one executable check that each of them starts to count its arrivals at zero.
        let elements = 1 << 18;
        let reduced = 100_003;
        let reduce = |rank: usize| PeerStep::LoadReduce {
            source: PeerWindow::new(1, rank * reduced),
            destination: PeerWindow::new(2, 0),
            elements: reduced,
            reduction: PeerReduction::Sum,
        };

        let types = |source| {
            [4, source].map(|elements| {
                ArrayType::new_static(DataType::U32, [2 * elements]).with_sharding(sharding.clone()).unwrap()
            })
        };

        let cases = |source| {
            [0u32, 7, 9].map(|salt| {
                [0u32, 1].map(|rank| {
                    [(4, 3), (source, 5)].map(|(elements, factor)| {
                        let values = (0..elements as u32).map(|index| factor * index + 100_003 * rank + salt);
                        Array::vector(values.collect()).unwrap()
                    })
                })
            })
        };

        let sum = [0, 1].map(|rank| vec![reduce(rank), PeerStep::Run, PeerStep::Run]);
        for (source, received, steps) in [(elements, 2 * elements, gather_steps(elements)), (2 * reduced, reduced, sum)]
        {
            let (kernel, options) = transfer_kernel(source, &[received], false);
            let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
            check_native_peer(&session, &protocol, options, types(source), &cases(source));
        }

        // Rank one loads what it has just stored on rank zero, so only its first transfer can be divided.
        let elements = 1 << 20;
        let (kernel, options, steps) = received_source(elements);
        let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
        check_native_peer(&session, &protocol, options, types(elements), &cases(elements));
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_several_processes_gpu() {
        const TEST: &str = "kernels::gpu::lowering::peers::tests::test_bind_peers_several_processes_gpu";
        const PROCESS: &str = "RYFT_MOSAIC_TEST_PROCESS";
        const COORDINATOR: &str = "RYFT_MOSAIC_TEST_COORDINATOR";

        // This process only starts the two processes that run the rest of the test, with one GPU each.
        let Ok(process) = std::env::var(PROCESS) else {
            let coordinator = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
            let processes = [0, 1].map(|process| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", TEST, "--ignored", "--nocapture"])
                    .env(PROCESS, process.to_string())
                    .env(COORDINATOR, &coordinator)
                    .spawn()
                    .unwrap()
            });

            // Wait for both processes before checking them, so that neither outlives the test.
            let statuses = processes.map(|mut process| process.wait().unwrap());
            assert!(statuses.iter().all(ExitStatus::success), "{statuses:?}");
            return;
        };

        let process = process.parse::<usize>().unwrap();
        let path = PathBuf::from(std::env::var_os("PJRT_PLUGIN_CUDA_13_LIB").unwrap());
        let plugin = load_plugin(&path).unwrap();
        let coordinator = std::env::var(COORDINATOR).unwrap();
        let runtime = DistributedRuntime::initialize(&plugin, &coordinator, 2, process).unwrap();
        let options = GpuClientOptions {
            allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
            visible_devices: Some(vec![process]),
            ..Default::default()
        };

        let session = Session::builder()
            .plugin(plugin)
            .client_options(ClientOptions::GPU(options))
            .distributed_runtime(runtime.clone())
            .value_comparison(false)
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        assert_eq!(mesh.devices().iter().map(Device::process_index).collect::<Vec<_>>(), [0, 1]);
        let sharding =
            Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let vector = |elements: usize| {
            ArrayType::new_static(DataType::U32, [2 * elements]).with_sharding(sharding.clone()).unwrap()
        };
        let input = |elements: u32, start: u32| Array::vector((start..start + elements).collect()).unwrap();

        // The body writes to the other device without a multicast.
        let kernel = pair(DataType::U32, 1024);
        let protocol = kernel.verify_protocol(&mesh, [&EXCHANGE, &EXCHANGE]).unwrap();
        let cases = [0, 7].map(|start| [[input(1024, start)], [input(1024, start + 5000)]]);
        check_native_peer(&session, &protocol, Options::default(), [vector(1024)], &cases);

        // Several blocks or one multicast per device gather the second input before the body runs.
        let elements = 1 << 17;
        let (kernel, options) = transfer_kernel(elements, &[2 * elements], false);
        let [first, second] = gather_steps(elements);
        let protocol = kernel.verify_protocol(&mesh, [&first, &second]).unwrap();
        let count = elements as u32;
        let cases = [0, 7]
            .map(|start| [0, 1].map(|rank| [input(4, start + 100 * rank), input(count, start + (rank + 1) * count)]));
        check_native_peer(&session, &protocol, options, [vector(4), vector(elements)], &cases);

        drop(session);
        runtime.shutdown().unwrap();
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_leading_transfers_buffer_offsets_gpu() {
        // Each rank gathers two arrays that only the following addition reads. XLA places both in one allocation, so at
        // least one of them does not start at the address that the table holds for a symmetric buffer. Both also hold a
        // reduction of the inputs behind the gathered elements.
        fn check<const N: usize>(session: &Session) {
            let elements = 1 << 17;
            let (mesh, sharding) = vector_mesh(session, N);
            let reduced = 1 << 14;
            let (kernel, options) = transfer_kernel(2 * elements, &[N * elements + reduced; 2], false);
            let kernel = PeerKernel::new_with_ranks(kernel.definition().clone(), vec![], N).unwrap();
            let steps: [_; N] = std::array::from_fn(|rank| {
                let copy = |index| PeerStep::MulticastStore {
                    source: PeerWindow::new(1, index * elements),
                    destination: PeerWindow::new(2 + index, rank * elements),
                    elements,
                };

                let reduce = |index| PeerStep::LoadReduce {
                    source: PeerWindow::new(1, (rank + index) * reduced),
                    destination: PeerWindow::new(2 + index, N * elements),
                    elements: reduced,
                    reduction: PeerReduction::Sum,
                };

                [
                    copy(0),
                    copy(1),
                    reduce(0),
                    reduce(1),
                    PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                    PeerStep::Run,
                    PeerStep::Wait { semaphore: 0, count: N as u32 },
                    PeerStep::Run,
                ]
            });

            let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
            let types = [4, 2 * elements].map(|elements| {
                ArrayType::new_static(DataType::U32, [N * elements]).with_sharding(sharding.clone()).unwrap()
            });
            let inputs: [_; N] = std::array::from_fn(|rank| {
                [(4, 3), (2 * elements, 5)].map(|(elements, factor)| {
                    let values = (0..elements as u32).map(|index| factor * index + 100_003 * rank as u32);
                    Array::vector(values.collect()).unwrap()
                })
            });
            let results = protocol.interpret(inputs.each_ref().map(|inputs| inputs.as_slice()), 1).unwrap();

            // A single worker keeps the multicast addresses, and the default schedule shares the transfers.
            let target = Target::new(10, 0).unwrap();
            let options = options.with_launch(Launch::new(128).unwrap());
            for schedule in [
                KernelSchedule::default(),
                KernelSchedule::default().with_persistent_workers(NonZeroUsize::new(1).unwrap()),
            ] {
                let native = MosaicGpuCustomCallAdapter::bind_multimem_peers(
                    &protocol,
                    target.clone(),
                    options.clone(),
                    schedule,
                )
                .unwrap();
                let compiled = compile_body(session, &mesh, native.binding().clone(), &types, 2, |inputs| {
                    let gathered = stage_native(&native, inputs)?;
                    Ok(vec![gathered[0].add(&gathered[0])?, gathered[1].add(&gathered[1])?])
                });

                let arguments = types.iter().enumerate().map(|(index, r#type)| {
                    let bytes = inputs.each_ref().map(|inputs| inputs[index].storage_bytes()).concat();
                    let array = XlaArray::from_host_buffer(session, r#type.clone(), mesh.clone(), None, bytes);
                    XlaValue::Array(array.unwrap())
                });

                let outputs = compiled.executable().execute(session, arguments.collect()).unwrap();
                for (index, output) in outputs.iter().enumerate() {
                    let XlaValue::Array(output) = output else { panic!("expected an array") };
                    for (device, results) in mesh.devices().iter().zip(&results) {
                        // The colored difference of `assert_eq` can need terabytes for a long array.
                        let expected = results[index].add(&results[index]).unwrap();
                        let bytes = output.device_shard(device.id()).unwrap().copy_to_host_bytes().unwrap();
                        assert!(bytes == expected.storage_bytes(), "array {index} differs on {device:?} of {N}");
                    }
                }
            }
        }

        // The larger groups also run if the process sees enough devices.
        let session = gpu_session();
        let devices = session.client().addressable_devices().unwrap().len();
        check::<2>(&session);
        if devices >= 3 {
            check::<3>(&session);
        }

        if devices >= 8 {
            check::<8>(&session);
        }
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_input_sources_gpu() {
        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 2);

        // Both ranks add the other input to the received output after they have exchanged all inputs. The input of the
        // transfers is the second one, so its row in the address table differs from its position among the outputs.
        for (elements, received, reduction) in [(4096, 8192, None), (4096, 2048, Some(PeerReduction::Sum))] {
            let whole = |elements, access| {
                KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [elements]), access).unwrap()
            };

            let parameters = vec![
                whole(received, KernelParameterAccess::ReadOnly),
                whole(elements, KernelParameterAccess::ReadOnly),
                whole(received, KernelParameterAccess::WriteOnly),
                whole(received, KernelParameterAccess::WriteOnly),
            ];

            let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let launch = Launch::new(128).unwrap();
            let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
                kernel.exchange(&[], &[&references[2]])?;
                references[3].write(&references[2].read()?.add(&references[0].read()?)?)
            })
            .unwrap();

            let kernel = PeerKernel::new(definition, vec![]).unwrap();
            let steps = [0, 1].map(|rank| {
                let transfer = match reduction {
                    None => PeerStep::MulticastStore {
                        source: PeerWindow::new(1, 0),
                        destination: PeerWindow::new(2, rank * elements),
                        elements,
                    },
                    Some(reduction) => PeerStep::LoadReduce {
                        source: PeerWindow::new(1, rank * received),
                        destination: PeerWindow::new(2, 0),
                        elements: received,
                        reduction,
                    },
                };

                [
                    transfer,
                    PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                    PeerStep::Run,
                    PeerStep::Wait { semaphore: 0, count: 2 },
                    PeerStep::Run,
                ]
            });

            let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
            let types = [received, elements].map(|elements| {
                ArrayType::new_static(DataType::U32, [2 * elements]).with_sharding(sharding.clone()).unwrap()
            });

            let cases = [0u32, 7].map(|salt| {
                [0u32, 1].map(|rank| {
                    [(received, 3), (elements, 5)].map(|(elements, factor)| {
                        let values = (0..elements as u32).map(|index| factor * index + 100_003 * rank + salt);
                        Array::vector(values.collect()).unwrap()
                    })
                })
            });

            // The body holds three whole buffers in shared memory.
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options = Options::default().with_loop_schedule(choice);
            let schedule = KernelSchedule::default();
            let native =
                MosaicGpuCustomCallAdapter::bind_peers(&protocol, target.clone(), options.clone(), schedule).unwrap();
            check_binding(&session, &protocol, native, &types, &cases);

            // Only the output of the multicast can use `multimem`, not the reduction of inputs.
            let native = MosaicGpuCustomCallAdapter::bind_multimem_peers(&protocol, target, options, schedule);
            assert_eq!(native.is_ok(), reduction.is_none());
            if let Ok(native) = native {
                check_binding(&session, &protocol, native, &types, &cases);
            }
        }
    }

    #[test]
    #[ignore = "requires four peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_multimem_peers_input_reduction_gpu() {
        let session = gpu_session();
        let (mesh, sharding) = vector_mesh(&session, 4);
        let elements = 1 << 14;
        let parameters =
            [(4 * elements, KernelParameterAccess::ReadOnly), (elements, KernelParameterAccess::WriteOnly)].map(
                |(elements, access)| {
                    KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [elements]), access).unwrap()
                },
            );
        let operation = KernelCallOperation::new(Grid::empty(), parameters.to_vec()).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) =
            ExplicitKernel::trace(operation, launch, |kernel, references, _| kernel.exchange(&[], &[&references[1]]))
                .unwrap();
        let kernel = PeerKernel::new_with_ranks(definition, vec![], 4).unwrap();
        let steps = [0, 1, 2, 3].map(|rank| {
            let (source, destination) = (PeerWindow::new(0, rank * elements), PeerWindow::new(1, 0));
            let reduction = PeerReduction::Sum;
            [PeerStep::LoadReduce { source, destination, elements, reduction }, PeerStep::Run, PeerStep::Run]
        });
        let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
        let native = MosaicGpuCustomCallAdapter::bind_multimem_peers(
            &protocol,
            Target::new(10, 0).unwrap(),
            Options::default().with_launch(launch).with_loop_schedule(choice),
            KernelSchedule::default(),
        )
        .unwrap();

        // XLA copies an input of the program to collective memory. It computes the doubled input there directly.
        let types = [ArrayType::new_static(DataType::U32, [16 * elements]).with_sharding(sharding).unwrap()];
        for factor in [1, 2] {
            let compiled = compile_body(&session, &mesh, native.binding().clone(), &types, 1, |mut inputs| {
                if factor == 2 {
                    inputs[0] = inputs[0].add(&inputs[0])?;
                }

                stage_native(&native, inputs)
            });

            for salt in 0..3 {
                let values = (0..16 * elements as u32).map(|index| 3 * index + salt).collect::<Vec<_>>();
                let bytes = values.iter().copied().flat_map(u32::to_ne_bytes).collect::<Vec<_>>();
                let array = XlaArray::from_host_buffer(&session, types[0].clone(), mesh.clone(), None, bytes).unwrap();
                let outputs = compiled.executable().execute(&session, vec![XlaValue::Array(array)]).unwrap();
                let [XlaValue::Array(output)] = outputs.as_slice() else { panic!("expected one array") };
                for rank in 0..4 {
                    let sums = (rank * elements..)
                        .take(elements)
                        .map(|index| factor * (0..4).map(|shard| values[index + 4 * shard * elements]).sum::<u32>());
                    let bytes = output.device_shard(rank).unwrap().copy_to_host_bytes().unwrap();
                    assert!(bytes == sums.flat_map(u32::to_ne_bytes).collect::<Vec<_>>(), "device {rank} differs");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires two peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_gather_product_gpu() {
        /// Multiplies the gathered rows by the local right matrix with one block per rank.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(rank = 2))]
        fn product(
            #[input(data_type = BF16, rank = 2, block = [128, 64], index = [rank, 0])] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [256, 32], block = [128, 32], index = [rank, 0])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()));
        }

        let session = gpu_session();
        let (mesh, _) = vector_mesh(&session, 2);

        // Each rank stores its rows on both devices before the body starts, without a local copy.
        let whole = |rows, access| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::BF16, [rows, 64]), access).unwrap()
        };

        let parameters =
            vec![whole(128, KernelParameterAccess::ReadOnly), whole(256, KernelParameterAccess::WriteOnly)];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) =
            ExplicitKernel::trace(operation, launch, |kernel, references, _| kernel.exchange(&[], &[&references[1]]))
                .unwrap();

        let gather = PeerKernel::new(definition, vec![]).unwrap();
        let steps = [0, 1].map(|rank| {
            let source = PeerWindow::new(0, 0);
            let destination = PeerWindow::new(1, rank * 128 * 64);
            [
                PeerStep::MulticastStore { source, destination, elements: 128 * 64 },
                PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
                PeerStep::Run,
                PeerStep::Wait { semaphore: 0, count: 2 },
                PeerStep::Run,
            ]
        });

        let protocol = gather.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
        let product = product::definition(
            &ArrayType::new_static(DataType::BF16, [256, 64]),
            &ArrayType::new_static(DataType::BF16, [64, 32]),
        )
        .unwrap();

        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated],
        )
        .unwrap();

        let types = [[256, 64], [128, 32]]
            .map(|shape| ArrayType::new_static(DataType::BF16, shape).with_sharding(sharding.clone()).unwrap());
        let left = |row: usize, column: usize| ((row * 7 + column * 3) % 11) as f32 - 5.0;
        let right = |row: usize, column: usize| ((row * 5 + column) % 7) as f32 - 3.0;
        let bytes = |rows: usize, columns: usize, value: &dyn Fn(usize, usize) -> f32| {
            (0..rows)
                .flat_map(|row| (0..columns).map(move |column| (row, column)))
                .flat_map(|(row, column)| bf16::from_f32(value(row, column)).to_ne_bytes())
                .collect::<Vec<_>>()
        };

        let inputs = [bytes(256, 64, &left), bytes(128, 32, &right)];

        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let schedule = KernelSchedule::default();
        let options = Options::default().with_loop_schedule(choice).with_launch(launch);
        let ordinary = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            target.clone(),
            Options::default().with_mma(Mma::Tmem),
            schedule,
            MosaicGpuCustomCallAdapter,
            2,
        )
        .unwrap();

        for native in [
            MosaicGpuCustomCallAdapter::bind_peers(&protocol, target.clone(), options.clone(), schedule).unwrap(),
            MosaicGpuCustomCallAdapter::bind_multimem_peers(&protocol, target, options, schedule).unwrap(),
        ] {
            // The peer compiler only accepts its own call, so the product needs its own compiler.
            let binding = native.binding().clone().with_kernel(&product, ordinary.clone()).unwrap();
            let compiled = compile_body(&session, &mesh, binding, &types, 1, |inputs| {
                let [left, right] = <[_; 2]>::try_from(inputs).unwrap();
                let gathered = stage_native(&native, vec![left])?.remove(0);
                let context = right.value().context().clone();
                context.call_projected_kernel(&product, &[gathered, right])
            });

            let arguments = types.iter().zip(&inputs).map(|(r#type, bytes)| {
                let array = XlaArray::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, bytes.clone());
                XlaValue::Array(array.unwrap())
            });

            let outputs = compiled.executable().execute(&session, arguments.collect()).unwrap();
            let XlaValue::Array(output) = &outputs[0] else { panic!("expected an array") };
            for device in 0..2 {
                let expected = (0..256)
                    .flat_map(|row| (0..32).map(move |column| (row, column)))
                    .map(|(row, column)| (0..64).map(|k| left(row, k) * right(64 * device + k, column)).sum::<f32>())
                    .flat_map(f32::to_ne_bytes)
                    .collect::<Vec<_>>();

                assert_eq!(output.device_shard(device).unwrap().copy_to_host_bytes().unwrap(), expected);
            }
        }
    }

    #[test]
    #[ignore = "requires three peer-connected B200 GPUs and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_bind_peers_blocks_gpu() {
        let session = gpu_session();
        let (mesh, _) = vector_mesh(&session, 3);
        let rows = vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated];
        let sharding = Sharding::new(mesh.logical_mesh().clone(), rows).unwrap();

        // The grid exceeds the number of blocks that can be resident at once. Only the last arrival may
        // signal the other rank to return the output, even if the first block has already retired.
        let kernel = add_rows_on_peer::definition(&ArrayType::new_static(DataType::U32, [4096, 8])).unwrap();
        let steps = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
            PeerStep::Wait { semaphore: 0, count: 3 },
        ];
        let protocol = kernel.verify_protocol(&mesh, [&steps; 3]).unwrap();
        let cases = [1u32, 9].map(|offset| {
            [3u32, 5, 7].map(|stride| {
                let values = (0..4096 * 8).map(|i| offset + stride * i).collect();
                [Array::matrix(4096, 8, values).unwrap()]
            })
        });
        let input_type = ArrayType::new_static(DataType::U32, [3 * 4096, 8]).with_sharding(sharding).unwrap();
        check_native_peer(&session, &protocol, Options::default(), [input_type], &cases);
    }
}
