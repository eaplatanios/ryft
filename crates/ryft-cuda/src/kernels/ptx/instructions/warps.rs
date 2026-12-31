//! Communication between the threads of a warp.
//!
//! All 32 threads of the warp must execute these instructions together. The verifier rejects them under a condition
//! that can differ between the threads.

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Operation, Variation};
use crate::kernels::ptx::targets::Capability;
use crate::kernels::ptx::types::{Element, ElementType, RegisterClass};
use crate::kernels::ptx::values::{IntoValue, Predicate, Value};

/// Thread of the warp whose value each thread receives in [`Value::shuffle`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ShuffleMode {
    /// The thread with the given index.
    Index,

    /// The thread whose index is smaller by the given distance. Threads without such a peer keep their own value.
    Up,

    /// The thread whose index is larger by the given distance. Threads without such a peer keep their own value.
    Down,

    /// The thread whose index differs in the bits of the given mask, which pairs up threads for butterfly reductions.
    Exchange,
}

/// Function that combines the values of a warp in [`Value::reduce`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WarpReduction {
    /// Sum of 32-bit integers.
    Add,

    /// Smallest 32-bit integer or `f32` value.
    Minimum,

    /// Largest 32-bit integer or `f32` value.
    Maximum,

    /// Bitwise conjunction of 32-bit integers.
    And,

    /// Bitwise disjunction of 32-bit integers.
    Or,

    /// Bitwise exclusive disjunction of 32-bit integers.
    Xor,
}

/// Collective operation of one warp.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WarpOperation {
    /// Exchange of 32-bit values.
    Shuffle(ShuffleMode),

    /// Whether a predicate holds in any thread.
    Any,

    /// Whether a predicate holds in all threads.
    All,

    /// Predicate that holds in exactly one thread.
    Elect,

    /// Combination of one value per thread.
    Reduce(WarpReduction, ElementType),

    /// Join of the threads that also orders their memory accesses.
    Barrier,
}

impl InstructionFamily for WarpOperation {
    fn inputs(&self) -> Vec<InputKind> {
        match self {
            Self::Shuffle(_) => vec![InputKind::Value(RegisterClass::Bits32); 2],
            Self::Any | Self::All => vec![InputKind::Register(RegisterClass::Predicate)],
            Self::Reduce(_, _) => vec![InputKind::Value(RegisterClass::Bits32)],
            Self::Elect | Self::Barrier => vec![],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Shuffle(_) | Self::Reduce(_, _) => vec![RegisterClass::Bits32],
            Self::Any | Self::All | Self::Elect => vec![RegisterClass::Predicate],
            Self::Barrier => vec![],
        }
    }

    fn validate(&self) -> Result<(), String> {
        let Self::Reduce(reduction, r#type) = self else {
            return Ok(());
        };

        let supported = match r#type {
            ElementType::U32 | ElementType::I32 => true,
            ElementType::F32 => matches!(reduction, WarpReduction::Minimum | WarpReduction::Maximum),
            _ => false,
        };

        if supported {
            Ok(())
        } else {
            Err(format!("no warp reduction with this function supports `{type}` values, so combine shuffles instead"))
        }
    }

    fn effects(&self) -> Vec<Effect> {
        match self {
            Self::Barrier => vec![Effect::JoinWarp, Effect::Fence],
            _ => vec![Effect::JoinWarp],
        }
    }

    fn variation(&self, inputs: &[Variation]) -> Variation {
        match self {
            Self::Shuffle(ShuffleMode::Index) if inputs[1] <= Variation::Warp => {
                // All threads receive the value of the same peer.
                Variation::Warp
            }
            Self::Shuffle(_) | Self::Elect => Variation::Thread,
            Self::Any | Self::All | Self::Reduce(_, _) | Self::Barrier => Variation::Warp,
        }
    }

    fn capability(&self) -> Option<Capability> {
        match self {
            Self::Reduce(_, ElementType::F32) => Some(Capability::FloatWarpReduction),
            _ => None,
        }
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::Shuffle(ShuffleMode::Index) => "shfl.sync.idx.b32".to_string(),
            Self::Shuffle(ShuffleMode::Up) => "shfl.sync.up.b32".to_string(),
            Self::Shuffle(ShuffleMode::Down) => "shfl.sync.down.b32".to_string(),
            Self::Shuffle(ShuffleMode::Exchange) => "shfl.sync.bfly.b32".to_string(),
            Self::Any => "vote.sync.any.pred".to_string(),
            Self::All => "vote.sync.all.pred".to_string(),
            Self::Elect => "elect.sync".to_string(),
            Self::Reduce(reduction, r#type) => match reduction {
                WarpReduction::Add => format!("redux.sync.add.{type}"),
                WarpReduction::Minimum => format!("redux.sync.min.{type}"),
                WarpReduction::Maximum => format!("redux.sync.max.{type}"),
                WarpReduction::And => "redux.sync.and.b32".to_string(),
                WarpReduction::Or => "redux.sync.or.b32".to_string(),
                WarpReduction::Xor => "redux.sync.xor.b32".to_string(),
            },
            Self::Barrier => "bar.warp.sync".to_string(),
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        match self {
            Self::Shuffle(mode) => {
                // The clamp keeps upward shuffles within the warp at thread 0 and all others at thread 31.
                let clamp = if *mode == ShuffleMode::Up { 0 } else { 31 };
                format!("{} {}, {}, {}, {}, -1", mnemonic, outputs[0], inputs[0], inputs[1], clamp)
            }
            Self::Any | Self::All | Self::Reduce(_, _) => {
                format!("{} {}, {}, -1", mnemonic, outputs[0], inputs[0])
            }
            Self::Elect => format!("{} _|{}, -1", mnemonic, outputs[0]),
            Self::Barrier => format!("{mnemonic} -1"),
        }
    }
}

impl<'k, T: Element> Value<'k, T> {
    /// Returns the value that another thread of the warp holds. `selector` is the index, distance or mask that `mode`
    /// describes. Values of 64 bits take two instructions.
    #[track_caller]
    pub fn shuffle(self, mode: ShuffleMode, selector: impl IntoValue<'k, u32>) -> Self {
        let kernel = self.kernel();
        let selector = selector.into_value(kernel);
        match T::TYPE.size_bytes() {
            4 => self.reinterpret::<u32>().shuffle_word(mode, selector).reinterpret(),
            8 => {
                let [low, high] = self.reinterpret::<u64>().split();
                let [low, high] = [low.shuffle_word(mode, selector), high.shuffle_word(mode, selector)];
                low.concatenate(high).reinterpret()
            }
            _ => {
                kernel.fail("shfl.sync", format!("`{}` values must be converted to 32 bits first", T::TYPE));
                self
            }
        }
    }

    /// Returns the combination of this value over all threads of the warp.
    #[track_caller]
    pub fn reduce(self, reduction: WarpReduction) -> Self {
        self.kernel()
            .record_value(Operation::Warp(WarpOperation::Reduce(reduction, T::TYPE)), vec![self.operand()])
    }
}

impl<'k> Value<'k, u32> {
    /// Records the instruction of [`Self::shuffle`].
    #[track_caller]
    fn shuffle_word(self, mode: ShuffleMode, selector: Self) -> Self {
        let operation = Operation::Warp(WarpOperation::Shuffle(mode));
        self.kernel().record_value(operation, vec![self.operand(), selector.operand()])
    }
}

impl<'k> Predicate<'k> {
    /// Returns whether the predicate holds in any thread of the warp.
    #[track_caller]
    pub fn any(self) -> Self {
        self.kernel().record_predicate(Operation::Warp(WarpOperation::Any), vec![self.operand()])
    }

    /// Returns whether the predicate holds in all threads of the warp.
    #[track_caller]
    pub fn all(self) -> Self {
        self.kernel().record_predicate(Operation::Warp(WarpOperation::All), vec![self.operand()])
    }
}

impl<'k> KernelBuilder<'k> {
    /// Returns a predicate that holds in exactly one thread of the warp.
    #[track_caller]
    pub fn elect(self) -> Predicate<'k> {
        self.record_predicate(Operation::Warp(WarpOperation::Elect), vec![])
    }

    /// Joins the threads of the warp and makes their earlier writes visible to each other.
    ///
    /// This barrier can also improve the schedule of a kernel. Between two branches, `ptxas` chooses the order of the
    /// instructions. It can save registers by mixing loads with the instructions that use their values, but then a
    /// thread waits for memory after a few loads. Memory accesses do not move across this barrier, so `ptxas` can keep
    /// more loads together if the barrier follows them. Other instructions still move across it. The kernel can need
    /// more registers, and not every kernel changes, so measure the effect.
    #[track_caller]
    pub fn warp_barrier(self) {
        self.record(Operation::Warp(WarpOperation::Barrier), vec![]);
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{instructions, trace_error};
    use crate::kernels::ptx::types::BF16;

    use super::*;

    #[test]
    fn test_value_shuffle() {
        let ptx = instructions(|_, data, sink| {
            let value = data.cast::<f32>().load();
            sink.keep((value.shuffle(ShuffleMode::Index, 0), value.shuffle(ShuffleMode::Up, 1)));
            sink.keep((value.shuffle(ShuffleMode::Down, 1), value.shuffle(ShuffleMode::Exchange, 16)));

            // Wide values travel in two halves.
            sink.keep(data.cast::<u64>().load().shuffle(ShuffleMode::Exchange, 1));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                shfl.sync.idx.b32 %r2, %r1, 0, 31, -1;
                shfl.sync.up.b32 %r3, %r1, 1, 0, -1;
                shfl.sync.down.b32 %r4, %r1, 1, 31, -1;
                shfl.sync.bfly.b32 %r5, %r1, 16, 31, -1;
                ld.global.b64 %rd3, [%rd2];
                mov.b64 {%r6, %r7}, %rd3;
                shfl.sync.bfly.b32 %r8, %r6, 1, 31, -1;
                shfl.sync.bfly.b32 %r9, %r7, 1, 31, -1;
                mov.b64 %rd4, {%r8, %r9};
            "},
        );

        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.cast::<BF16>().load().shuffle(ShuffleMode::Index, 0))),
            ("shfl.sync".to_string(), "`bf16` values must be converted to 32 bits first".to_string()),
        );
    }

    #[test]
    fn test_value_reduce() {
        let ptx = instructions(|_, data, sink| {
            let value = data.load();
            sink.keep((value.reduce(WarpReduction::Add), value.reduce(WarpReduction::Xor)));
            sink.keep((value.reduce(WarpReduction::And), value.reduce(WarpReduction::Or)));
            sink.keep(value.reinterpret::<i32>().reduce(WarpReduction::Minimum));
            sink.keep(value.reinterpret::<f32>().reduce(WarpReduction::Maximum));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                redux.sync.add.u32 %r2, %r1, -1;
                redux.sync.xor.b32 %r3, %r1, -1;
                redux.sync.and.b32 %r4, %r1, -1;
                redux.sync.or.b32 %r5, %r1, -1;
                redux.sync.min.s32 %r6, %r1, -1;
                redux.sync.max.f32 %r7, %r1, -1;
            "},
        );

        let message = "no warp reduction with this function supports `f32` values, so combine shuffles instead";
        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.cast::<f32>().load().reduce(WarpReduction::Add))),
            ("redux.sync.add.f32".to_string(), message.to_string()),
        );
    }

    #[test]
    fn test_predicate_any() {
        let ptx = instructions(|_, data, sink| {
            let predicate = data.load().less_than(1);
            sink.keep((predicate.any(), predicate.all()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                setp.lt.u32 %p1, %r1, 1;
                vote.sync.any.pred %p2, %p1, -1;
                vote.sync.all.pred %p3, %p1, -1;
            "},
        );
    }

    #[test]
    fn test_kernel_builder_elect() {
        let ptx = instructions(|k, _, sink| {
            sink.keep(k.elect());
            k.warp_barrier();
        });
        assert_eq!(
            ptx,
            indoc! {"
                elect.sync _|%p1, -1;
                bar.warp.sync -1;
            "},
        );
    }

    #[test]
    fn test_warp_operation_variation() {
        let shuffle = |mode, selector| WarpOperation::Shuffle(mode).variation(&[Variation::Thread, selector]);
        assert_eq!(shuffle(ShuffleMode::Index, Variation::Block), Variation::Warp);
        assert_eq!(shuffle(ShuffleMode::Index, Variation::Thread), Variation::Thread);
        assert_eq!(shuffle(ShuffleMode::Exchange, Variation::Block), Variation::Thread);
        assert_eq!(WarpOperation::Any.variation(&[Variation::Thread]), Variation::Warp);
        assert_eq!(WarpOperation::Elect.variation(&[]), Variation::Thread);
    }
}
