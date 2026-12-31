//! Synchronization of the blocks of a cluster and dynamic distribution of clusters.

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::registers::Axis;
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrier;
use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Operand, Operation, Variation};
use crate::kernels::ptx::targets::Capability;
use crate::kernels::ptx::transactions::{BarrierBlocks, BarrierReference, TransactionEffect};
use crate::kernels::ptx::types::{AddressSpace, RegisterClass, Shared};
use crate::kernels::ptx::values::{Pointer, Predicate, Value};

/// Size and alignment of the answer to a claim in bytes.
const CLAIM_BYTES: u32 = 16;

/// Synchronization of a cluster or operation of the cluster launch control.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ClusterOperation {
    /// Arrival of the executing thread at the barrier of the cluster.
    Arrive,

    /// Wait until all threads of the cluster have arrived.
    Wait,

    /// Asynchronous request for the position of a cluster that has not started.
    Request(BarrierReference),

    /// Load of the answer to a request.
    LoadClaim,

    /// Whether the request succeeded.
    HasSucceeded,

    /// Position of the first block of the claimed cluster along an axis.
    FirstBlock(Axis),
}

impl InstructionFamily for ClusterOperation {
    fn inputs(&self) -> Vec<InputKind> {
        match self {
            Self::Arrive | Self::Wait => vec![],
            Self::Request(barrier) => {
                [InputKind::Memory(AddressSpace::Shared)].into_iter().chain(barrier.inputs()).collect()
            }
            Self::LoadClaim => vec![InputKind::Memory(AddressSpace::Shared)],
            Self::HasSucceeded | Self::FirstBlock(_) => vec![InputKind::Register(RegisterClass::Bits128)],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Arrive | Self::Wait | Self::Request(_) => vec![],
            Self::LoadClaim => vec![RegisterClass::Bits128],
            Self::HasSucceeded => vec![RegisterClass::Predicate],
            Self::FirstBlock(_) => vec![RegisterClass::Bits32],
        }
    }

    fn effects(&self) -> Vec<Effect> {
        match self {
            Self::Arrive | Self::Wait => vec![Effect::Fence],
            Self::Request(barrier) => vec![
                Effect::Transaction(TransactionEffect::WriteShared { input: 0, bytes: CLAIM_BYTES }),
                Effect::Transaction(TransactionEffect::Complete { barrier: *barrier, bytes: CLAIM_BYTES }),
            ],
            Self::LoadClaim => vec![Effect::Read(AddressSpace::Shared)],
            Self::HasSucceeded | Self::FirstBlock(_) => vec![],
        }
    }

    fn variation(&self, inputs: &[Variation]) -> Variation {
        match self {
            // Every warp reads the same answer, because the transaction barrier separates it from the next request.
            Self::LoadClaim => Variation::Block,
            _ => inputs.iter().copied().max().unwrap_or(Variation::Block),
        }
    }

    fn capability(&self) -> Option<Capability> {
        match self {
            Self::Request(barrier) if barrier.blocks() == BarrierBlocks::All => Some(Capability::ClusterClaims),
            _ => None,
        }
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::Arrive => "barrier.cluster.arrive.release".to_string(),
            Self::Wait => "barrier.cluster.wait.acquire".to_string(),
            Self::Request(barrier) => {
                let multicast = match barrier.blocks() {
                    BarrierBlocks::All => ".multicast::cluster::all",
                    BarrierBlocks::Own | BarrierBlocks::Rank | BarrierBlocks::Mask => "",
                };
                format!(
                    "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes{multicast}.b128",
                )
            }
            Self::LoadClaim => "ld.shared.b128".to_string(),
            Self::HasSucceeded => "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128".to_string(),
            Self::FirstBlock(axis) => {
                format!("clusterlaunchcontrol.query_cancel.get_first_ctaid::{}.b32.b128", axis.name())
            }
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        match self {
            Self::Arrive | Self::Wait => mnemonic,
            Self::Request(_) => format!("{mnemonic} {}, {}", inputs[0], inputs[1]),
            Self::LoadClaim | Self::HasSucceeded | Self::FirstBlock(_) => {
                format!("{mnemonic} {}, {}", outputs[0], inputs[0])
            }
        }
    }
}

/// Answer to a request for a further cluster position.
///
/// The grid of a launch normally determines which clusters a GPU runs, and each one starts and ends on its own. With
/// _cluster launch control_, a running cluster can instead take over the position of a cluster that has not started.
/// The hardware then never launches that cluster. A kernel that takes over further positions in a loop keeps its setup
/// and its loads in flight, and fast blocks take more work than slow ones.
///
/// [`KernelBuilder::request_cluster`] asks for a position asynchronously, and [`KernelBuilder::read_cluster_claim`]
/// reads the answer once its transaction barrier has completed. A claim that did not succeed means that every position
/// has started, so the loop can end. The tests on a GPU cover clusters of one and two blocks.
#[derive(Copy, Clone, Debug)]
pub struct ClusterClaim<'k> {
    /// Builder that records the queries.
    kernel: KernelBuilder<'k>,

    /// Register with the encoded answer.
    answer: Operand,
}

impl<'k> ClusterClaim<'k> {
    /// Returns whether the executing cluster now owns the claimed position. Otherwise all positions have started.
    #[track_caller]
    pub fn has_succeeded(self) -> Predicate<'k> {
        self.kernel.record_predicate(Operation::Cluster(ClusterOperation::HasSucceeded), vec![self.answer])
    }

    /// Returns the position of the first block of the claimed cluster in the grid. The value is undefined unless
    /// [`Self::has_succeeded`] holds.
    #[track_caller]
    pub fn first_block(self, axis: Axis) -> Value<'k, u32> {
        self.kernel.record_value(Operation::Cluster(ClusterOperation::FirstBlock(axis)), vec![self.answer])
    }
}

impl<'k> KernelBuilder<'k> {
    /// Arrives at the barrier of the cluster without waiting. All threads of all blocks must arrive before
    /// [`Self::wait_for_cluster_barrier`] returns. Earlier writes are visible to the cluster after that wait.
    #[track_caller]
    pub(crate) fn arrive_at_cluster_barrier(self) {
        self.record(Operation::Cluster(ClusterOperation::Arrive), vec![]);
    }

    /// Waits until all threads of the cluster have called [`Self::arrive_at_cluster_barrier`].
    #[track_caller]
    pub(crate) fn wait_for_cluster_barrier(self) {
        self.record(Operation::Cluster(ClusterOperation::Wait), vec![]);
    }

    /// Requests the position of a cluster that has not started. One thread of the cluster issues the request.
    ///
    /// The answer takes two elements of `answer`, which must be aligned to 16 bytes, and reports 16 bytes to `barrier`.
    /// In a cluster of several blocks, every block receives the answer in its own memory and the bytes at its own
    /// barrier, so each block arrives there with [`TransactionBarrier::arrive_expecting`].
    ///
    /// Two rules are not checked. Once a claim has not succeeded, the cluster must not issue another request, so end
    /// the loop. No block of the cluster may exit before the last request. In a cluster of several blocks, let all
    /// threads of each block arrive at a transaction barrier in every other block behind their loops, with
    /// [`TransactionBarrier::in_cluster_block`], and then wait for the one in their own block.
    #[track_caller]
    pub fn request_cluster(self, answer: Pointer<'k, Shared, u64>, barrier: TransactionBarrier<'k>) {
        barrier.require_own_block("clusterlaunchcontrol.try_cancel");
        let (reference, barrier_inputs) =
            if self.blocks_per_cluster() > 1 { barrier.cluster_reference(1) } else { barrier.reference(1) };
        let operation = ClusterOperation::Request(reference);
        let mut inputs = vec![answer.memory(&operation.mnemonic(), CLAIM_BYTES, CLAIM_BYTES)];
        inputs.extend(barrier_inputs);
        self.record(Operation::Cluster(operation), inputs);
    }

    /// Reads the answer to a request after waiting for its transaction barrier.
    #[track_caller]
    pub fn read_cluster_claim(self, answer: Pointer<'k, Shared, u64>) -> ClusterClaim<'k> {
        let operation = ClusterOperation::LoadClaim;
        let inputs = vec![answer.memory(&operation.mnemonic(), CLAIM_BYTES, CLAIM_BYTES)];
        let answer = Operand::Register(self.record_register(Operation::Cluster(operation), inputs));
        ClusterClaim { kernel: self, answer }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::instructions::registers::SpecialRegister;
    use crate::kernels::ptx::instructions::transaction_barriers::Cursor;
    use crate::kernels::ptx::tests::{Device, delay, error, program_instructions};
    use crate::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};

    use super::*;

    /// Roles of [`claim_program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Warp that requests positions.
        Request,

        /// Warp that processes them.
        Process,
    }

    /// Returns a program that counts how often each position is processed and which blocks the hardware launched. A
    /// bulk copy adds to four numbers for each position, because it moves at least 16 bytes.
    fn claim_program(blocks_per_cluster: u32) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("claims");
        let visits = signature.pointer::<u32>("visits", 16);
        let launches = signature.pointer::<u32>("launches", 16);
        let layout = WarpLayout::new().with_role(0..1, Role::Request).with_role(1..2, Role::Process);
        Program::trace(&signature, &layout.with_blocks_per_cluster(blocks_per_cluster), |k| {
            let answer = k.shared::<u64>(2, 16);
            let ones = k.shared::<u32>(4, 16);
            let empty = k.transaction_barrier(64 * blocks_per_cluster);
            let full = k.transaction_barrier(1).with_release(empty);
            let finished = (blocks_per_cluster == 2).then(|| k.transaction_barrier(64));
            k.initialize_transaction_barriers();

            let rank = k.special(SpecialRegister::ClusterBlockRank);
            let block = k.special(SpecialRegister::BlockIndex(Axis::X));

            // Reads the answer, which the next request overwrites once the threads of all blocks have arrived.
            let read = || {
                let claim = k.read_cluster_claim(answer);
                let (succeeded, block) = (claim.has_succeeded(), claim.first_block(Axis::X) + rank);
                k.proxy_fence();
                if blocks_per_cluster > 1 {
                    empty.in_cluster_block(0).arrive()
                } else {
                    empty.arrive()
                }
                (succeeded, block)
            };

            k.on(Role::Request, || {
                let leader = k.elect();
                k.repeat((Cursor::released(k), Cursor::new(k)), |iteration, (free, ready)| {
                    k.when(rank.equal(0), || {
                        let _ = empty.wait(free);
                    });
                    k.when(leader, || {
                        full.arrive_expecting(16);
                        k.when(rank.equal(0), || k.request_cluster(answer, full));
                    });

                    let state = (free.next(), full.wait(ready));
                    let (succeeded, _) = read();
                    iteration.exit_when(!succeeded, state);
                    state
                });
            });

            k.on(Role::Process, || {
                let leader = k.elect();
                let increment = |counts| {
                    ones.add_bulk(counts, 4);
                    k.commit_bulk_group();
                    k.wait_for_bulk_writes(0);
                };
                k.when(leader, || {
                    ones.store_vector([k.value(1); 4]);
                    k.proxy_fence();
                    increment(k.parameter(launches).offset(block * 4));
                });
                k.repeat((block, Cursor::new(k)), |iteration, (block, ready)| {
                    k.when(leader, || increment(k.parameter(visits).offset(block * 4)));
                    delay(k, 40_000);
                    let next = full.wait(ready);
                    let (succeeded, block) = read();
                    iteration.exit_when(!succeeded, (block, next));
                    (block, next)
                });
            });

            // Neither block ends before the other one has read the last answer.
            if let Some(finished) = finished {
                finished.in_cluster_block(rank ^ 1).arrive();
                let _ = finished.wait(Cursor::new(k));
            }
            Ok(())
        })
    }

    #[test]
    fn test_kernel_builder_request_cluster() {
        assert_eq!(
            program_instructions(claim_program(1)),
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @!%p1 bra $L2;
            mbarrier.init.shared.b64 [ryft_shared+32], 64;
            mbarrier.init.shared.b64 [ryft_shared+40], 1;
            $L2:
            fence.mbarrier_init.release.cluster;
            bar.sync 0, 64;
            mov.u32 %r2, %cluster_ctarank;
            mov.u32 %r3, %ctaid.x;
            mov.u32 %r4, %tid.x;
            shr.u32 %r4, %r4, 5;
            setp.ge.u32 %p2, %r4, 1;
            @%p2 bra.uni $L5;
            elect.sync _|%p3, -1;
            mov.b32 %r5, 1;
            mov.b32 %r6, 0;
            $L6:
            .pragma \"nounroll\";
            setp.eq.u32 %p4, %r2, 0;
            @!%p4 bra.uni $L9;
            $L10:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p5, [ryft_shared+32], %r5, 10000000;
            @!%p5 bra.uni $L10;
            $L11:
            $L9:
            @!%p3 bra $L13;
            mbarrier.arrive.expect_tx.shared.b64 _, [ryft_shared+40], 16;
            @%p4 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [ryft_shared], [ryft_shared+40];
            $L13:
            xor.b32 %r7, %r5, 1;
            $L14:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p6, [ryft_shared+40], %r6, 10000000;
            @!%p6 bra.uni $L14;
            $L15:
            xor.b32 %r8, %r6, 1;
            ld.shared.b128 %rq1, [ryft_shared];
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p7, %rq1;
            fence.proxy.async.shared::cta;
            mbarrier.arrive.shared.b64 _, [ryft_shared+32], 1;
            mov.b32 %r9, %r7;
            mov.b32 %r10, %r8;
            mov.b32 %r5, %r7;
            mov.b32 %r6, %r8;
            @%p7 bra.uni $L6;
            $L7:
            bra.uni $L3;
            $L5:
            elect.sync _|%p8, -1;
            @!%p8 bra $L18;
            st.shared.v4.b32 [ryft_shared+16], {1, 1, 1, 1};
            fence.proxy.async.shared::cta;
            ld.param.b64 %rd1, [claims_launches];
            mul.lo.u32 %r11, %r3, 4;
            mul.wide.u32 %rd2, %r11, 4;
            add.u64 %rd3, %rd1, %rd2;
            cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%rd3], [ryft_shared+16], 16;
            cp.async.bulk.commit_group;
            cp.async.bulk.wait_group 0;
            $L18:
            mov.b32 %r12, %r3;
            mov.b32 %r13, 0;
            $L19:
            .pragma \"nounroll\";
            @!%p8 bra $L22;
            ld.param.b64 %rd4, [claims_visits];
            mul.lo.u32 %r14, %r12, 4;
            mul.wide.u32 %rd5, %r14, 4;
            add.u64 %rd6, %rd4, %rd5;
            cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%rd6], [ryft_shared+16], 16;
            cp.async.bulk.commit_group;
            cp.async.bulk.wait_group 0;
            $L22:
            mov.u32 %r15, %clock;
            $L23:
            .pragma \"nounroll\";
            mov.u32 %r16, %clock;
            sub.u32 %r17, %r16, %r15;
            setp.ge.u32 %p9, %r17, 40000;
            @!%p9 bra $L23;
            $L24:
            $L25:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p10, [ryft_shared+40], %r13, 10000000;
            @!%p10 bra.uni $L25;
            $L26:
            xor.b32 %r18, %r13, 1;
            ld.shared.b128 %rq2, [ryft_shared];
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p11, %rq2;
            clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r19, %rq2;
            add.u32 %r20, %r19, %r2;
            fence.proxy.async.shared::cta;
            mbarrier.arrive.shared.b64 _, [ryft_shared+32], 1;
            mov.b32 %r21, %r20;
            mov.b32 %r22, %r18;
            mov.b32 %r12, %r20;
            mov.b32 %r13, %r18;
            @%p11 bra.uni $L19;
            $L20:
            $L3:
        "}
        );

        // The answer reaches all blocks of a cluster, and they release it together.
        let instructions = program_instructions(claim_program(2));
        let cluster = instructions.lines().filter(|line| line.contains("cluster")).collect::<Vec<_>>();
        assert_eq!(
            cluster.join("\n") + "\n",
            indoc! {"
            fence.mbarrier_init.release.cluster;
            barrier.cluster.arrive.release;
            barrier.cluster.wait.acquire;
            mov.u32 %r2, %cluster_ctarank;
            @%p4 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [ryft_shared], [ryft_shared+40];
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p7, %rq1;
            mapa.shared::cluster.u32 %r11, %r10, 0;
            mbarrier.arrive.shared::cluster.b64 _, [%r11], 1;
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p11, %rq2;
            clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r22, %rq2;
            mapa.shared::cluster.u32 %r26, %r25, 0;
            mbarrier.arrive.shared::cluster.b64 _, [%r26], 1;
            mapa.shared::cluster.u32 %r32, %r31, %r29;
            mbarrier.arrive.shared::cluster.b64 _, [%r32], 1;
        "}
        );

        // The hardware can only report to the barrier of the block that asks.
        let layout = WarpLayout::uniform(1).with_blocks_per_cluster(2);
        let program = Program::trace(&KernelSignature::new("request"), &layout, |k| {
            let (answer, answered) = (k.shared::<u64>(2, 16), k.transaction_barrier(1));
            k.initialize_transaction_barriers();
            k.request_cluster(answer, answered.in_cluster_block(0));
            Ok(())
        });
        assert_eq!(
            error(program).2,
            "this instruction needs the transaction barrier of the executing block, so use the handle without \
             `in_cluster_block`",
        );
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_kernel_builder_request_cluster_gpu() {
        let device = Device::new();
        for blocks_per_cluster in [1, 2] {
            let blocks = 8192;
            let [visits, launches] = [(); 2].map(|_| device.upload(&vec![0u32; 4 * blocks]));
            let program = claim_program(blocks_per_cluster).unwrap();
            device.launch(program, [blocks as u32, 1, 1], vec![visits.into(), launches.into()]);
            assert_eq!(device.download::<u32>(visits, 4 * blocks), vec![1; 4 * blocks]);

            // Running clusters took over the positions of the others.
            let launches = device.download::<u32>(launches, 4 * blocks).iter().sum::<u32>();
            assert!(launches > 0 && launches < 4 * blocks as u32);
        }
    }
}
