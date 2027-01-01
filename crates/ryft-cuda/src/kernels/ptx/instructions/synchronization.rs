//! Named barriers and fences.
//!
//! A [`NamedBarrier`] derives its number of threads from the roles that share it, so a layout change updates every
//! join. The verifier checks that each of these roles arrives and that nobody else does. [`PairedBarriers`] do the
//! same for groups that contain one warp of each role.

use std::cmp::Ordering;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::{
    Effect, InputKind, InstructionFamily, MemoryOrder, MemoryScope, Operand, Operation, Variation,
};
use crate::kernels::ptx::types::RegisterClass;
use crate::kernels::ptx::values::{IntoValue, Value};

/// Synchronization of several warps or of the memory accesses of one thread.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SynchronizationOperation {
    /// Wait until all participants arrived at the barrier.
    JoinBarrier(BarrierTarget),

    /// Arrival at a barrier without waiting for it to open.
    ArriveAtBarrier {
        /// Barrier that receives the arrival.
        target: BarrierTarget,

        /// Whether the author accepts that nothing orders earlier accesses to tensor memory before the arrival.
        unfenced: bool,
    },

    /// Ordering of the memory accesses before and after the fence.
    Fence(MemoryOrder, MemoryScope),
}

/// Barrier that an instruction names, either directly or through a register.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BarrierTarget {
    /// Index of the first hardware barrier that the instruction can name.
    index: u32,

    /// Number of consecutive barriers from which a register selects one, or one to name the barrier directly.
    count: u32,

    /// Number of threads that arrive before the barrier opens.
    threads: u32,
}

impl InstructionFamily for SynchronizationOperation {
    fn inputs(&self) -> Vec<InputKind> {
        match self {
            Self::JoinBarrier(target) | Self::ArriveAtBarrier { target, .. } if target.count > 1 => {
                vec![InputKind::Uniform(RegisterClass::Bits32, "the selected barrier")]
            }
            _ => vec![],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        vec![]
    }

    fn effects(&self) -> Vec<Effect> {
        match self {
            Self::JoinBarrier(target) | Self::ArriveAtBarrier { target, .. } => {
                let barriers = target.index..target.index + target.count;
                barriers.map(Effect::JoinBarrier).chain([Effect::Fence]).collect()
            }
            Self::Fence(_, _) => vec![Effect::Fence],
        }
    }

    fn variation(&self, _inputs: &[Variation]) -> Variation {
        Variation::Block
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::JoinBarrier(_) => "bar.sync".to_string(),
            Self::ArriveAtBarrier { .. } => "bar.arrive".to_string(),
            Self::Fence(order, scope) => format!("fence.{}.{}", order.name(), scope.name()),
        }
    }

    fn print(&self, inputs: &[String], _outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        match self {
            Self::JoinBarrier(target) | Self::ArriveAtBarrier { target, .. } => match inputs {
                [index] => format!("{} {}, {}", mnemonic, index, target.threads),
                _ => format!("{} {}, {}", mnemonic, target.index, target.threads),
            },
            Self::Fence(_, _) => mnemonic,
        }
    }
}

/// Barrier shared by all warps of a set of roles, or by one warp of each. Create it with
/// [`KernelBuilder::named_barrier`] or [`PairedBarriers::round`].
#[derive(Copy, Clone, Debug)]
pub struct NamedBarrier<'k> {
    /// Builder that records the joins.
    kernel: KernelBuilder<'k>,

    /// Barriers that the handle can name.
    target: BarrierTarget,

    /// Register with the hardware index if the handle can name several barriers.
    index: Option<Value<'k, u32>>,
}

impl<'k> NamedBarrier<'k> {
    /// Creates a handle of the barrier with the given hardware index.
    pub(crate) fn new(kernel: KernelBuilder<'k>, index: u32, threads: u32) -> Self {
        Self { kernel, target: BarrierTarget { index, count: 1, threads }, index: None }
    }

    /// Returns the barrier at position `index` of `barriers`, such as the barrier of a stage that a loop computes.
    /// All threads of a warp must agree on the index. The barriers must have been created one after another for the
    /// same roles. Nothing checks an index that the device computes, and one of at least `N` names a barrier of
    /// others.
    #[track_caller]
    pub fn select<const N: usize>(barriers: [Self; N], index: impl IntoValue<'k, u32>) -> Self {
        const { assert!(N > 0, "a selection needs at least one barrier") };
        let Self { kernel, target, .. } = barriers[0];
        let index = index.into_value(kernel);
        if let Operand::Constant { bits, .. } = index.operand() {
            let barrier = barriers.get(bits as usize).copied();
            if barrier.is_none() {
                kernel.fail("select", format!("there is no barrier {bits} among {N} barriers"));
            }
            return barrier.unwrap_or(barriers[0]);
        }

        let expected = |position: usize| BarrierTarget { index: target.index + position as u32, ..target };
        let is_unexpected =
            |(position, barrier): (usize, &Self)| barrier.index.is_some() || barrier.target != expected(position);
        if barriers.iter().enumerate().any(is_unexpected) {
            let message = "the barriers were not created one after another for the same roles".to_string();
            kernel.fail("select", message);
        }

        let target = BarrierTarget { count: N as u32, ..target };
        let index = if target.index == 0 { index } else { index + target.index };
        Self { kernel, target, index: Some(index) }
    }

    /// Returns the number of threads that arrive before the barrier opens.
    pub fn threads(self) -> u32 {
        self.target.threads
    }

    /// Waits until every participating warp has arrived. Writes to shared memory before the barrier are visible to the
    /// participants after it.
    #[track_caller]
    pub fn join(self) {
        self.record(SynchronizationOperation::JoinBarrier(self.target));
    }

    /// Arrives at the barrier without waiting, which suits a producer that does not depend on its consumers. The warp
    /// must not arrive a second time before the barrier has opened.
    #[track_caller]
    pub fn arrive(self) {
        self.record(SynchronizationOperation::ArriveAtBarrier { target: self.target, unfenced: false });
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
        self.record(SynchronizationOperation::ArriveAtBarrier { target: self.target, unfenced: true });
    }

    /// Records an operation on this barrier.
    #[track_caller]
    fn record(self, operation: SynchronizationOperation) {
        let inputs = self.index.map(Value::operand).into_iter().collect();
        self.kernel.record(Operation::Synchronization(operation), inputs);
    }
}

/// Consecutive barriers that each join one warp of every participating role. Create them with
/// [`KernelBuilder::paired_barriers`], which shows the assignment of warps to barriers.
#[derive(Copy, Clone, Debug)]
pub struct PairedBarriers<'k> {
    /// Builder that records the joins.
    kernel: KernelBuilder<'k>,

    /// Hardware index of the first barrier.
    index: u32,

    /// Number of barriers.
    count: u32,

    /// Number of threads that arrive before each barrier opens.
    threads: u32,
}

impl<'k> PairedBarriers<'k> {
    /// Creates a handle of `count` barriers whose hardware indices start at `index`.
    pub(crate) fn new(kernel: KernelBuilder<'k>, index: u32, count: u32, threads: u32) -> Self {
        Self { kernel, index, count, threads }
    }

    /// Returns the barrier of the executing warp in a round. A role with `n` warps has one round for every `n`
    /// barriers, and its warp at position `p` uses barrier `p + round * n`. Call this function in the program of a
    /// participating role.
    #[track_caller]
    pub fn round(self, round: u32) -> NamedBarrier<'k> {
        let Self { kernel, index, count, threads } = self;
        let first = NamedBarrier::new(kernel, index, threads);
        let Some((role, warps)) = kernel.role() else {
            kernel.fail("round", "only the program of a role has a barrier for each of its warps".to_string());
            return first;
        };

        if !kernel.participates(role, index) {
            kernel.fail("round", "the role does not participate in the barriers".to_string());
            return first;
        }

        let rounds = count / warps.len() as u32;
        if round >= rounds {
            kernel.fail("round", format!("there is no round {round} among {rounds} rounds"));
            return first;
        }

        let index = index + round * warps.len() as u32;
        let target = BarrierTarget { index, count: warps.len() as u32, threads };
        if target.count == 1 {
            return NamedBarrier { kernel, target, index: None };
        }

        // One offset turns the index of the warp in the block into the hardware index of its barrier.
        let warp = kernel.special(SpecialRegister::WarpIndex);
        let register = match index.cmp(&warps.start) {
            Ordering::Less => warp - (warps.start - index),
            Ordering::Equal => warp,
            Ordering::Greater => warp + (index - warps.start),
        };

        NamedBarrier { kernel, target, index: Some(register) }
    }
}

impl<'k> KernelBuilder<'k> {
    /// Orders the memory accesses of the executing thread before and after this point, as seen by the threads in
    /// `scope`.
    #[track_caller]
    pub fn fence(self, order: MemoryOrder, scope: MemoryScope) {
        self.record(Operation::Synchronization(SynchronizationOperation::Fence(order, scope)), vec![]);
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::instructions::registers::Axis;
    use crate::kernels::ptx::tests::{error, instructions, trace_error};
    use crate::kernels::ptx::{Error, KernelSignature, Program, Target, WarpLayout};

    use super::*;

    #[test]
    fn test_named_barrier_join() {
        let ptx = instructions(|k, _, _| {
            let barrier = k.named_barrier([()]);
            assert_eq!(barrier.threads(), 128);
            barrier.join();
            barrier.arrive();
        });
        assert_eq!(
            ptx,
            indoc! {"
                bar.sync 0, 128;
                bar.arrive 0, 128;
            "},
        );

        // Only the verifier distinguishes the two arrivals.
        let arrive = instructions(|k, _, _| k.named_barrier([()]).arrive());
        assert_eq!(instructions(|k, _, _| k.named_barrier([()]).arrive_unfenced()), arrive);
    }

    #[test]
    fn test_named_barrier_select() {
        let ptx = instructions(|k, _, _| {
            let barriers = [k.named_barrier([()]), k.named_barrier([()])];
            NamedBarrier::select(barriers, 1).join();
            NamedBarrier::select(barriers, k.special(SpecialRegister::BlockIndex(Axis::X)) & 1).join();
        });
        assert_eq!(
            ptx,
            indoc! {"
                bar.sync 1, 128;
                mov.u32 %r1, %ctaid.x;
                and.b32 %r2, %r1, 1;
                bar.sync %r2, 128;
            "},
        );

        assert_eq!(
            trace_error(|k, _, _| {
                let barrier = k.named_barrier([()]);
                NamedBarrier::select([barrier; 2], k.special(SpecialRegister::WarpIndex)).join();
            }),
            ("select".to_string(), "the barriers were not created one after another for the same roles".to_string(),),
        );
        assert_eq!(
            trace_error(|k, _, _| NamedBarrier::select([k.named_barrier([()])], 1).join()).1,
            "there is no barrier 1 among 1 barriers",
        );
        assert_eq!(
            trace_error(|k, _, _| {
                let barriers = [k.named_barrier([()]), k.named_barrier([()])];
                NamedBarrier::select(barriers, k.special(SpecialRegister::ThreadIndex) & 1).join();
            }),
            ("bar.sync".to_string(), "the selected barrier can differ between the threads of a warp".to_string()),
        );
        assert_eq!(
            trace_error(|k, _, _| {
                let barriers = [k.named_barrier([()]), k.named_barrier([()])];
                NamedBarrier::select(barriers, k.special(SpecialRegister::WarpIndex) & 1).join();
            }),
            (
                "bar.sync".to_string(),
                "the warps of a role can select different barriers, but each barrier needs all of them".to_string(),
            ),
        );
    }

    /// Traces a program in which eight warps of a producer signal four warps of a consumer in two rounds.
    fn trace_pairs(
        produce: impl for<'k> FnOnce(KernelBuilder<'k>, PairedBarriers<'k>),
        consume: impl for<'k> FnOnce(KernelBuilder<'k>, PairedBarriers<'k>),
    ) -> Result<Program, Error> {
        let layout = WarpLayout::new().with_role(0..8, "Producer").with_role(8..12, "Consumer");
        Program::trace(&KernelSignature::new("test"), &layout, |k| {
            k.named_barrier(["Producer"]);
            let barriers = k.paired_barriers(["Producer", "Consumer"]);
            k.on("Producer", || produce(k, barriers));
            k.on("Consumer", || consume(k, barriers));
            Ok(())
        })
    }

    #[test]
    fn test_paired_barriers_round() {
        let program = trace_pairs(
            |_, barriers| {
                assert_eq!(barriers.round(0).threads(), 64);
                barriers.round(0).arrive();
            },
            |_, barriers| (0..2).for_each(|round| barriers.round(round).join()),
        );
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        let lines = ptx.text().lines().map(str::trim_start);
        let lines = lines.filter(|line| line.contains("%r") && !line.starts_with(".reg")).collect::<Vec<_>>();
        assert_eq!(
            lines,
            [
                "mov.u32 %r1, %tid.x;",
                "shr.u32 %r1, %r1, 5;",
                "setp.ge.u32 %p1, %r1, 8;",
                "add.u32 %r2, %r1, 1;",
                "bar.arrive %r2, 64;",
                "sub.u32 %r3, %r1, 7;",
                "bar.sync %r3, 64;",
                "sub.u32 %r4, %r1, 3;",
                "bar.sync %r4, 64;",
            ],
        );

        // Every barrier needs an arrival of both roles.
        assert_eq!(
            error(trace_pairs(|_, barriers| barriers.round(0).arrive(), |_, barriers| barriers.round(0).join())),
            (
                "paired_barriers".to_string(),
                Some("\"Consumer\"".to_string()),
                "role `\"Consumer\"` participates in barrier 5 but never arrives in its program".to_string(),
            ),
        );
        assert_eq!(
            error(trace_pairs(|_, barriers| barriers.round(1).arrive(), |_, _| {})).2,
            "there is no round 1 among 1 rounds",
        );
        assert_eq!(
            trace_error(|k, _, _| k.paired_barriers([()]).round(0).join()),
            ("round".to_string(), "only the program of a role has a barrier for each of its warps".to_string()),
        );
    }

    #[test]
    fn test_kernel_builder_fence() {
        let ptx = instructions(|k, _, _| {
            k.fence(MemoryOrder::AcquireRelease, MemoryScope::Device);
            k.fence(MemoryOrder::Release, MemoryScope::Cluster);
        });
        assert_eq!(
            ptx,
            indoc! {"
                fence.acq_rel.gpu;
                fence.release.cluster;
            "},
        );
    }
}
