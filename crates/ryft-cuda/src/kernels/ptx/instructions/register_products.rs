//! Matrix instructions on the registers of a warp.
//!
//! [`RegisterMatrix`](crate::kernels::ptx::RegisterMatrix) records them and describes which elements each thread holds.
//! Each instruction completes before the next one of the same thread, so none needs a fence or a barrier.

use std::iter::repeat_n;

use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Variation};
use crate::kernels::ptx::types::{AddressSpace, ElementType, RegisterClass};

/// Matrix instruction that all threads of a warp execute together.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RegisterProductOperation {
    /// Load of 16 by 16 elements of 16 bits. Each thread passes the address of one chunk of 16 bytes. The other inputs
    /// are the start of the matrix and the first row. The threads must agree on both, which do not appear in the PTX.
    Load {
        /// Whether shared memory holds the transpose of what the registers receive.
        transposed: bool,
    },

    /// Store of 16 by 16 elements of 16 bits, with the first three inputs of [`Self::Load`].
    Store {
        /// Whether shared memory receives the transpose of what the registers hold.
        transposed: bool,
    },

    /// Product `D = A * B + D` with 16 rows, 8 columns, 16 contracted elements of the given type and `f32` results.
    /// The inputs are four registers of `A`, two of `B` and four of `D`.
    MultiplyAdd(ElementType),
}

impl InstructionFamily for RegisterProductOperation {
    fn inputs(&self) -> Vec<InputKind> {
        let word = InputKind::Register(RegisterClass::Bits32);
        let mut inputs = vec![
            InputKind::Memory(AddressSpace::Shared),
            InputKind::Uniform(RegisterClass::Bits32, "the start of the matrix"),
            InputKind::Uniform(RegisterClass::Bits32, "the first row"),
        ];
        match self {
            Self::Load { .. } => inputs,
            Self::Store { .. } => {
                inputs.extend(repeat_n(word, 4));
                inputs
            }
            Self::MultiplyAdd(_) => vec![word; 10],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Load { .. } | Self::MultiplyAdd(_) => vec![RegisterClass::Bits32; 4],
            Self::Store { .. } => vec![],
        }
    }

    fn effects(&self) -> Vec<Effect> {
        match self {
            Self::Load { .. } => vec![Effect::JoinWarp, Effect::Read(AddressSpace::Shared)],
            Self::Store { .. } => vec![Effect::JoinWarp, Effect::Write(AddressSpace::Shared)],
            Self::MultiplyAdd(_) => vec![Effect::JoinWarp],
        }
    }

    fn variation(&self, _inputs: &[Variation]) -> Variation {
        Variation::Thread
    }

    fn mnemonic(&self) -> String {
        let transpose = |transposed: &bool| if *transposed { ".trans" } else { "" };
        match self {
            Self::Load { transposed } => {
                format!("ldmatrix.sync.aligned.m8n8.x4{}.shared.b16", transpose(transposed))
            }
            Self::Store { transposed } => {
                format!("stmatrix.sync.aligned.m8n8.x4{}.shared.b16", transpose(transposed))
            }
            Self::MultiplyAdd(r#type) => format!("mma.sync.aligned.m16n8k16.row.col.f32.{type}.{type}.f32"),
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        let group = |registers: &[String]| format!("{{{}}}", registers.join(", "));
        match self {
            Self::Load { .. } => format!("{} {}, {}", mnemonic, group(outputs), inputs[0]),
            Self::Store { .. } => format!("{} {}, {}", mnemonic, inputs[0], group(&inputs[3..])),
            Self::MultiplyAdd(_) => {
                let (left, right, addend) = (group(&inputs[..4]), group(&inputs[4..6]), group(&inputs[6..]));
                format!("{} {}, {}, {}, {}", mnemonic, group(outputs), left, right, addend)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use pretty_assertions::assert_eq;

    use super::*;

    /// Load of a matrix that shared memory holds in the order of the registers.
    const LOAD: RegisterProductOperation = RegisterProductOperation::Load { transposed: false };

    /// Store of a matrix in the order of the registers.
    const STORE: RegisterProductOperation = RegisterProductOperation::Store { transposed: false };

    /// Product of `bf16` matrices.
    const MULTIPLY_ADD: RegisterProductOperation = RegisterProductOperation::MultiplyAdd(ElementType::BF16);

    #[test]
    fn test_register_product_operation_inputs() {
        let word = InputKind::Register(RegisterClass::Bits32);

        // The threads of a warp pass different addresses, but they must agree on the matrix and on its first row.
        let location = [
            InputKind::Memory(AddressSpace::Shared),
            InputKind::Uniform(RegisterClass::Bits32, "the start of the matrix"),
            InputKind::Uniform(RegisterClass::Bits32, "the first row"),
        ];
        assert_eq!(LOAD.inputs(), location);
        assert_eq!(STORE.inputs(), [&location[..], &[word; 4]].concat());
        assert_eq!(MULTIPLY_ADD.inputs(), [word; 10]);
    }

    #[test]
    fn test_register_product_operation_outputs() {
        assert_eq!(LOAD.outputs(), [RegisterClass::Bits32; 4]);
        assert_eq!(STORE.outputs(), []);
        assert_eq!(MULTIPLY_ADD.outputs(), [RegisterClass::Bits32; 4]);
    }

    #[test]
    fn test_register_product_operation_effects() {
        assert_eq!(LOAD.effects(), [Effect::JoinWarp, Effect::Read(AddressSpace::Shared)]);
        assert_eq!(STORE.effects(), [Effect::JoinWarp, Effect::Write(AddressSpace::Shared)]);
        assert_eq!(MULTIPLY_ADD.effects(), [Effect::JoinWarp]);
    }

    #[test]
    fn test_register_product_operation_variation() {
        // Each thread receives other elements, even if all threads pass the same inputs.
        assert_eq!(LOAD.variation(&[Variation::Block; 3]), Variation::Thread);
        assert_eq!(MULTIPLY_ADD.variation(&[Variation::Block; 10]), Variation::Thread);
    }

    #[test]
    fn test_register_product_operation_mnemonic() {
        assert_eq!(LOAD.mnemonic(), "ldmatrix.sync.aligned.m8n8.x4.shared.b16");
        assert_eq!(
            RegisterProductOperation::Load { transposed: true }.mnemonic(),
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
        );
        assert_eq!(STORE.mnemonic(), "stmatrix.sync.aligned.m8n8.x4.shared.b16");
        assert_eq!(
            RegisterProductOperation::Store { transposed: true }.mnemonic(),
            "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
        );
        assert_eq!(MULTIPLY_ADD.mnemonic(), "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32");
        assert_eq!(
            RegisterProductOperation::MultiplyAdd(ElementType::F16).mnemonic(),
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        );
    }

    #[test]
    fn test_register_product_operation_print() {
        let registers = |range: Range<usize>| range.map(|index| format!("%r{index}")).collect::<Vec<_>>();
        let location = ["[%r1+16]", "%r2", "%r3"].map(String::from);

        // The start of the matrix and the first row do not appear in the PTX.
        assert_eq!(
            LOAD.print(&location, &registers(4..8)),
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%r1+16]",
        );
        assert_eq!(
            STORE.print(&[&location[..], &registers(4..8)].concat(), &[]),
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r1+16], {%r4, %r5, %r6, %r7}",
        );
        assert_eq!(
            MULTIPLY_ADD.print(&registers(0..10), &registers(10..14)),
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r10, %r11, %r12, %r13}, {%r0, %r1, %r2, %r3}, \
             {%r4, %r5}, {%r6, %r7, %r8, %r9}",
        );
    }
}
