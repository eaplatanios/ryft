//! Logic, shifts and bit fields.

use std::ops::{BitAnd, BitOr, BitXor, Not, Shl, Shr};

use crate::kernels::ptx::instructions::{InputKind, InstructionFamily, Operand, Operation};
use crate::kernels::ptx::types::{ElementType, Integer, RegisterClass};
use crate::kernels::ptx::values::{IntoValue, Value};

/// Bitwise operation on a register class or, where the sign matters, on an element type.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BitOperation {
    /// Bitwise conjunction.
    And(RegisterClass),

    /// Bitwise disjunction.
    Or(RegisterClass),

    /// Bitwise exclusive disjunction.
    Xor(RegisterClass),

    /// Bitwise complement.
    Not(RegisterClass),

    /// Shift toward the high bits by a `u32` amount. Device amounts of at least the width produce zero.
    ShiftLeft(RegisterClass),

    /// Shift toward the low bits by a `u32` amount, which repeats the sign bit of signed types.
    ShiftRight(ElementType),

    /// Bit field at a `u32` position with a `u32` length, extended to the full width.
    ExtractBits(ElementType),
}

impl InstructionFamily for BitOperation {
    fn inputs(&self) -> Vec<InputKind> {
        let position = InputKind::Value(RegisterClass::Bits32);
        match self {
            // PTX has no complemented predicate operands here, so predicates arrive in registers.
            Self::And(RegisterClass::Predicate)
            | Self::Or(RegisterClass::Predicate)
            | Self::Xor(RegisterClass::Predicate) => {
                vec![InputKind::Register(RegisterClass::Predicate); 2]
            }
            Self::Not(RegisterClass::Predicate) => vec![InputKind::Register(RegisterClass::Predicate)],
            Self::And(class) | Self::Or(class) | Self::Xor(class) => vec![InputKind::Value(*class); 2],
            Self::Not(class) => vec![InputKind::Value(*class)],
            Self::ShiftLeft(class) => vec![InputKind::Value(*class), position],
            Self::ShiftRight(r#type) => vec![InputKind::Value(r#type.register_class()), position],
            Self::ExtractBits(r#type) => vec![InputKind::Value(r#type.register_class()), position, position],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        vec![match self {
            Self::And(class) | Self::Or(class) | Self::Xor(class) | Self::Not(class) | Self::ShiftLeft(class) => *class,
            Self::ShiftRight(r#type) | Self::ExtractBits(r#type) => r#type.register_class(),
        }]
    }

    fn validate(&self) -> Result<(), String> {
        let class = match self {
            Self::ExtractBits(r#type) => r#type.register_class(),
            _ => return Ok(()),
        };

        if matches!(class, RegisterClass::Bits32 | RegisterClass::Bits64) {
            Ok(())
        } else {
            Err("only 32-bit and 64-bit integers support this operation".to_string())
        }
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::And(class) => format!("and.{}", class.name()),
            Self::Or(class) => format!("or.{}", class.name()),
            Self::Xor(class) => format!("xor.{}", class.name()),
            Self::Not(class) => format!("not.{}", class.name()),
            Self::ShiftLeft(class) => format!("shl.{}", class.name()),
            Self::ShiftRight(r#type) => format!("shr.{type}"),
            Self::ExtractBits(r#type) => format!("bfe.{type}"),
        }
    }
}

impl<'k, T: Integer> Value<'k, T> {
    /// Returns the `count` bits that start at bit `start`, extended with zeros or, for signed types, with the highest
    /// bit of the field. The hardware reads only the low 8 bits of `start` and `count`.
    #[track_caller]
    pub fn extract_bits(self, start: impl IntoValue<'k, u32>, count: impl IntoValue<'k, u32>) -> Self {
        let kernel = self.kernel();
        let operation = BitOperation::ExtractBits(T::TYPE);
        let field = [start.into_value(kernel).operand(), count.into_value(kernel).operand()];
        for operand in field {
            if let Operand::Constant { bits, .. } = operand
                && bits > u64::from(u8::MAX)
            {
                kernel.fail(&operation.mnemonic(), format!("a bit field cannot start at or contain {bits} bits"));
            }
        }

        let [start, count] = field;
        kernel.record_value(Operation::Bit(operation), vec![self.operand(), start, count])
    }
}

/// Implements a binary bitwise operator of two values with the same element type.
macro_rules! impl_operator {
    ($trait:ident, $function:ident, $operation:ident) => {
        impl<'k, T: Integer, R: IntoValue<'k, T>> $trait<R> for Value<'k, T> {
            type Output = Self;

            #[track_caller]
            fn $function(self, other: R) -> Self {
                let operation = BitOperation::$operation(T::TYPE.register_class());
                let inputs = vec![self.operand(), other.into_value(self.kernel()).operand()];
                self.kernel().record_value(Operation::Bit(operation), inputs)
            }
        }
    };
}

impl_operator!(BitAnd, bitand, And);
impl_operator!(BitOr, bitor, Or);
impl_operator!(BitXor, bitxor, Xor);

/// Implements a shift by a `u32` amount. A constant amount must be smaller than the width, because `ptxas` ignores some
/// larger ones instead of returning zero.
macro_rules! impl_shift {
    ($trait:ident, $function:ident, |$type:ident| $operation:expr) => {
        impl<'k, T: Integer, R: IntoValue<'k, u32>> $trait<R> for Value<'k, T> {
            type Output = Self;

            #[track_caller]
            fn $function(self, amount: R) -> Self {
                let ($type, kernel) = (T::TYPE, self.kernel());
                let (operation, amount) = ($operation, amount.into_value(kernel).operand());
                let width = 8 * $type.size_bytes();
                if let Operand::Constant { bits, .. } = amount
                    && bits >= u64::from(width)
                {
                    let message = format!("the amount {bits} is not smaller than the {width} bits of the value");
                    kernel.fail(&operation.mnemonic(), message);
                }
                kernel.record_value(Operation::Bit(operation), vec![self.operand(), amount])
            }
        }
    };
}

impl_shift!(Shl, shl, |r#type| BitOperation::ShiftLeft(r#type.register_class()));
impl_shift!(Shr, shr, |r#type| BitOperation::ShiftRight(r#type));

impl<T: Integer> Not for Value<'_, T> {
    type Output = Self;

    #[track_caller]
    fn not(self) -> Self {
        let operation = BitOperation::Not(T::TYPE.register_class());
        self.kernel().record_value(Operation::Bit(operation), vec![self.operand()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{instructions, trace_error};

    #[test]
    fn test_bit_operation_print() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.load_vector();
            let c = a.reinterpret::<i32>();
            let d = data.offset(2).cast::<u64>().load();
            sink.keep((a & 0xff, a | b, a ^ b, !a, d & 1));
            sink.keep((a << 3, a >> b, c >> 31, d << a));
            sink.keep((a.extract_bits(8, 4), c.extract_bits(0, b)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                ld.global.b64 %rd3, [%rd2+8];
                and.b32 %r3, %r1, 255;
                or.b32 %r4, %r1, %r2;
                xor.b32 %r5, %r1, %r2;
                not.b32 %r6, %r1;
                and.b64 %rd4, %rd3, 1;
                shl.b32 %r7, %r1, 3;
                shr.u32 %r8, %r1, %r2;
                shr.s32 %r9, %r1, 31;
                shl.b64 %rd5, %rd3, %r1;
                bfe.u32 %r10, %r1, 8, 4;
                bfe.s32 %r11, %r1, 0, %r2;
            "},
        );
    }

    #[test]
    fn test_bit_operation_print_predicates() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.load_vector();
            let (first, second) = (a.less_than(1), b.less_than(2));
            sink.keep((first & second, first | !second, first ^ second, !(first & second)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                setp.lt.u32 %p1, %r1, 1;
                setp.lt.u32 %p2, %r2, 2;
                and.pred %p3, %p1, %p2;
                not.pred %p4, %p2;
                or.pred %p5, %p1, %p4;
                xor.pred %p6, %p1, %p2;
            "},
        );
    }

    #[test]
    fn test_bit_operation_validate() {
        assert_eq!(
            trace_error(|_, data, sink| {
                sink.keep(data.cast::<u16>().load().extract_bits(0, 8));
            }),
            ("bfe.u16".to_string(), "only 32-bit and 64-bit integers support this operation".to_string()),
        );
    }

    #[test]
    fn test_value_shift() {
        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.cast::<u64>().load() << 64)),
            ("shl.b64".to_string(), "the amount 64 is not smaller than the 64 bits of the value".to_string()),
        );
        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.cast::<u16>().load() >> 16)),
            ("shr.u16".to_string(), "the amount 16 is not smaller than the 16 bits of the value".to_string()),
        );
    }

    #[test]
    fn test_value_extract_bits() {
        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.load().extract_bits(256, 8))),
            ("bfe.u32".to_string(), "a bit field cannot start at or contain 256 bits".to_string()),
        );
    }
}
