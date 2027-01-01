//! Special registers that identify a thread and its launch.

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Operation, Variation};
use crate::kernels::ptx::types::RegisterClass;
use crate::kernels::ptx::values::Value;

/// Axis of the launch grid or of a cluster.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// Fastest varying axis.
    X,

    /// Middle axis.
    Y,

    /// Slowest varying axis.
    Z,
}

impl Axis {
    /// Returns the PTX component name.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// Read-only 32-bit value that the hardware sets for each thread.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SpecialRegister {
    /// Index of the thread in its block (i.e., `%tid.x`).
    ThreadIndex,

    /// Index of the warp in its block.
    ///
    /// The index comes from the thread index. The hardware register `%warpid` can change when a preempted warp resumes.
    WarpIndex,

    /// Index of the thread in its warp (i.e., `%laneid`).
    WarpThreadIndex,

    /// Position of the block in the grid (i.e., `%ctaid`).
    BlockIndex(Axis),

    /// Extent of the grid in blocks (i.e., `%nctaid`).
    BlockCount(Axis),

    /// Position of the cluster in the grid of clusters (i.e., `%clusterid`).
    ClusterIndex(Axis),

    /// Extent of the grid in clusters (i.e., `%nclusterid`).
    ClusterCount(Axis),

    /// Rank of the block in its cluster (i.e., `%cluster_ctarank`).
    ClusterBlockRank,

    /// Number of blocks in the cluster (i.e., `%cluster_nctarank`).
    ClusterBlockCount,

    /// Low half of the cycle counter (i.e., `%clock`). Each read returns the current value.
    Clock,
}

impl InstructionFamily for SpecialRegister {
    fn inputs(&self) -> Vec<InputKind> {
        vec![]
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        vec![RegisterClass::Bits32]
    }

    fn effects(&self) -> Vec<Effect> {
        if *self == Self::Clock { vec![Effect::Volatile] } else { vec![] }
    }

    fn variation(&self, _inputs: &[Variation]) -> Variation {
        match self {
            Self::ThreadIndex | Self::WarpThreadIndex | Self::Clock => Variation::Thread,
            Self::WarpIndex => Variation::Warp,
            Self::BlockIndex(_)
            | Self::BlockCount(_)
            | Self::ClusterIndex(_)
            | Self::ClusterCount(_)
            | Self::ClusterBlockRank
            | Self::ClusterBlockCount => Variation::Block,
        }
    }

    fn is_multiline(&self) -> bool {
        *self == Self::WarpIndex
    }

    fn mnemonic(&self) -> String {
        "mov.u32".to_string()
    }

    fn print(&self, _inputs: &[String], outputs: &[String]) -> String {
        let source = match self {
            Self::ThreadIndex => "%tid.x".to_string(),
            Self::WarpIndex => {
                let output = &outputs[0];
                return format!("mov.u32 {output}, %tid.x;\nshr.u32 {output}, {output}, 5");
            }
            Self::WarpThreadIndex => "%laneid".to_string(),
            Self::BlockIndex(axis) => format!("%ctaid.{}", axis.name()),
            Self::BlockCount(axis) => format!("%nctaid.{}", axis.name()),
            Self::ClusterIndex(axis) => format!("%clusterid.{}", axis.name()),
            Self::ClusterCount(axis) => format!("%nclusterid.{}", axis.name()),
            Self::ClusterBlockRank => "%cluster_ctarank".to_string(),
            Self::ClusterBlockCount => "%cluster_nctarank".to_string(),
            Self::Clock => "%clock".to_string(),
        };

        format!("mov.u32 {}, {}", outputs[0], source)
    }
}

impl<'k> KernelBuilder<'k> {
    /// Reads a special register.
    #[track_caller]
    pub fn special(self, register: SpecialRegister) -> Value<'k, u32> {
        self.record_value(Operation::Register(register), vec![])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::instructions;

    use super::*;

    #[test]
    fn test_kernel_builder_special() {
        let ptx = instructions(|k, _, sink| {
            let registers = [
                SpecialRegister::ThreadIndex,
                SpecialRegister::WarpIndex,
                SpecialRegister::WarpThreadIndex,
                SpecialRegister::BlockIndex(Axis::X),
                SpecialRegister::BlockCount(Axis::Y),
                SpecialRegister::ClusterIndex(Axis::Z),
                SpecialRegister::ClusterCount(Axis::X),
                SpecialRegister::ClusterBlockRank,
                SpecialRegister::ClusterBlockCount,
            ];
            sink.keep(registers.map(|register| k.special(register)));

            // Only the clock changes between two reads.
            sink.keep((k.special(SpecialRegister::Clock), k.special(SpecialRegister::Clock)));
            sink.keep(k.special(SpecialRegister::ThreadIndex));
        });
        assert_eq!(
            ptx,
            indoc! {"
                mov.u32 %r1, %tid.x;
                mov.u32 %r2, %tid.x;
                shr.u32 %r2, %r2, 5;
                mov.u32 %r3, %laneid;
                mov.u32 %r4, %ctaid.x;
                mov.u32 %r5, %nctaid.y;
                mov.u32 %r6, %clusterid.z;
                mov.u32 %r7, %nclusterid.x;
                mov.u32 %r8, %cluster_ctarank;
                mov.u32 %r9, %cluster_nctarank;
                mov.u32 %r10, %clock;
                mov.u32 %r11, %clock;
            "},
        );
    }
}
