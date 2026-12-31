//! Moves, packing and conversions between element types.

use crate::kernels::ptx::instructions::{InputKind, InstructionFamily, Operand, Operation};
use crate::kernels::ptx::types::{Element, ElementType, Float, HalfPrecision, Pair, Pairable, RegisterClass, Rounding};
use crate::kernels::ptx::values::{IntoValue, Value};

/// Move or conversion.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ConversionOperation {
    /// Copy of an immediate or a register.
    Move(RegisterClass),

    /// Concatenation of two registers of the first class into the second, with the first input in the low bits.
    Pack(RegisterClass, RegisterClass),

    /// Low and high halves of a register of the first class.
    Unpack(RegisterClass, RegisterClass),

    /// Conversion between element types. Conversions that can be inexact name a rounding. If both types are the same
    /// floating-point type, then the result is rounded to an integral value.
    Convert {
        /// Element type of the input.
        from: ElementType,

        /// Element type of the result.
        to: ElementType,

        /// Rounding of an inexact result.
        rounding: Option<Rounding>,
    },

    /// Rounding of two `F32` values into a packed pair. The first input becomes the high half.
    ConvertPair(ElementType, Rounding),
}

impl ConversionOperation {
    /// Returns whether converting between two types can lose information in a way that needs a rounding.
    fn is_inexact(from: ElementType, to: ElementType) -> bool {
        match (from.is_integer(), to.is_integer()) {
            (true, true) => false,
            (true, false) | (false, true) => true,
            (false, false) => from.size_bytes() >= to.size_bytes(),
        }
    }
}

impl InstructionFamily for ConversionOperation {
    fn inputs(&self) -> Vec<InputKind> {
        match self {
            Self::Move(class) => vec![InputKind::Value(*class)],
            Self::Pack(from, _) => vec![InputKind::Value(*from); 2],
            Self::Unpack(from, _) => vec![InputKind::Register(*from)],
            Self::Convert { from, .. } => vec![InputKind::Register(from.register_class())],
            Self::ConvertPair(_, _) => vec![InputKind::Register(RegisterClass::Bits32); 2],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Move(class) | Self::Pack(_, class) => vec![*class],
            Self::Unpack(_, class) => vec![*class; 2],
            Self::Convert { to, .. } | Self::ConvertPair(to, _) => vec![to.register_class()],
        }
    }

    fn validate(&self) -> Result<(), String> {
        if let Self::ConvertPair(_, Rounding::Down | Rounding::Up) = self {
            return Err("a packed conversion only rounds to the nearest even value or toward zero".to_string());
        }

        if let Self::Convert { from, to, rounding } = self {
            if from.is_pair() || to.is_pair() {
                return Err("packed pairs need `unpack` or `round_pair`".to_string());
            }

            match (Self::is_inexact(*from, *to), rounding) {
                (true, None) => return Err(format!("converting `{from}` to `{to}` needs `round` with a rounding")),
                (false, Some(_)) => return Err(format!("converting `{from}` to `{to}` is exact, so use `convert`")),
                _ => {}
            }
        }

        Ok(())
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::Move(class) | Self::Pack(_, class) | Self::Unpack(class, _) => format!("mov.{}", class.name()),
            Self::Convert { from, to, rounding } => match rounding {
                Some(rounding) if to.is_integer() || from == to => format!("cvt.{}i.{to}.{from}", rounding.name()),
                Some(rounding) => format!("cvt.{}.{to}.{from}", rounding.name()),
                None => {
                    // The sign of the destination does not change the bits of an integer, but `ptxas` extends the sign
                    // of an unsigned source if a shift of a signed result follows.
                    let to = match (from, to) {
                        (ElementType::U16 | ElementType::U64, ElementType::I32) => &ElementType::U32,
                        (ElementType::U16 | ElementType::U32, ElementType::I64) => &ElementType::U64,
                        _ => to,
                    };
                    format!("cvt.{to}.{from}")
                }
            },
            Self::ConvertPair(to, rounding) => format!("cvt.{}.{to}.f32", rounding.name()),
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        match self {
            Self::Pack(_, _) => format!("{} {}, {{{}}}", self.mnemonic(), outputs[0], inputs.join(", ")),
            Self::Unpack(_, _) => format!("{} {{{}}}, {}", self.mnemonic(), outputs.join(", "), inputs[0]),
            _ => format!("{} {}, {}", self.mnemonic(), outputs[0], inputs.join(", ")),
        }
    }
}

impl<'k, T: Element> Value<'k, T> {
    /// Converts to a type that represents every value of `T`, or between integer types.
    ///
    /// Narrower integers keep the low bits, and wider ones extend according to the sign of `T`. Use [`Self::round`] for
    /// conversions that can be inexact.
    #[track_caller]
    pub fn convert<U: Element>(self) -> Value<'k, U> {
        self.convert_with(None)
    }

    /// Converts between integer and floating-point types or to a floating-point type with less precision, rounding as
    /// specified. If `U` is `T`, then the result is the nearest integral value in that direction.
    ///
    /// Conversions to integers saturate. NaN becomes zero if the source has at most 32 bits and the result fewer than
    /// 64. Otherwise only the highest bit of the result is set.
    #[track_caller]
    pub fn round<U: Element>(self, rounding: Rounding) -> Value<'k, U> {
        self.convert_with(Some(rounding))
    }

    /// Records a conversion. A conversion to the same type without a rounding returns the value itself.
    #[track_caller]
    fn convert_with<U: Element>(self, rounding: Option<Rounding>) -> Value<'k, U> {
        let (from, to) = (T::TYPE, U::TYPE);

        // Integers of the same size differ only in how instructions interpret them.
        if rounding.is_none()
            && (from == to || (from.is_integer() && to.is_integer() && from.size_bytes() == to.size_bytes()))
        {
            return self.reinterpret();
        }

        let operation = ConversionOperation::Convert { from, to, rounding };
        self.kernel().record_value(Operation::Conversion(operation), vec![self.operand()])
    }
}

impl<'k, T: Pairable> Value<'k, T>
where
    Pair<T>: Element,
{
    /// Packs this value and `second` into one register, with this value in the low half.
    #[track_caller]
    pub fn pair(self, second: impl IntoValue<'k, T>) -> Value<'k, Pair<T>> {
        let inputs = vec![self.operand(), second.into_value(self.kernel()).operand()];
        let operation =
            ConversionOperation::Pack(T::TYPE.register_class(), <Pair<T> as Element>::TYPE.register_class());
        self.kernel().record_value(Operation::Conversion(operation), inputs)
    }
}

impl<'k, T: Pairable> Value<'k, Pair<T>>
where
    Pair<T>: Element,
{
    /// Returns the two elements in the order in which they lie in memory.
    #[track_caller]
    pub fn unpack(self) -> [Value<'k, T>; 2] {
        let operation =
            ConversionOperation::Unpack(<Pair<T> as Element>::TYPE.register_class(), T::TYPE.register_class());
        let registers = self.kernel().record(Operation::Conversion(operation), vec![self.operand()]);
        [registers[0], registers[1]].map(|register| Value::from_operand(self.kernel(), Operand::Register(register)))
    }
}

impl<'k> Value<'k, u32> {
    /// Returns the 64-bit integer whose low half is this value and whose high half is `high`.
    #[track_caller]
    pub fn concatenate(self, high: impl IntoValue<'k, u32>) -> Value<'k, u64> {
        let inputs = vec![self.operand(), high.into_value(self.kernel()).operand()];
        let operation = ConversionOperation::Pack(RegisterClass::Bits32, RegisterClass::Bits64);
        self.kernel().record_value(Operation::Conversion(operation), inputs)
    }
}

impl<'k> Value<'k, u64> {
    /// Returns the low and high halves.
    #[track_caller]
    pub fn split(self) -> [Value<'k, u32>; 2] {
        let operation = ConversionOperation::Unpack(RegisterClass::Bits64, RegisterClass::Bits32);
        let registers = self.kernel().record(Operation::Conversion(operation), vec![self.operand()]);
        [registers[0], registers[1]].map(|register| Value::from_operand(self.kernel(), Operand::Register(register)))
    }
}

impl<'k> Value<'k, f32> {
    /// Rounds this value and `second` to half precision with one instruction and packs them, with this value in the low
    /// half. The instruction supports [`Rounding::NearestEven`] and [`Rounding::Zero`].
    #[track_caller]
    pub fn round_pair<U: HalfPrecision + Pairable>(
        self,
        second: impl IntoValue<'k, f32>,
        rounding: Rounding,
    ) -> Value<'k, Pair<U>>
    where
        Pair<U>: Float,
    {
        // PTX puts its first operand into the high half.
        let inputs = vec![second.into_value(self.kernel()).operand(), self.operand()];
        let operation = ConversionOperation::ConvertPair(<Pair<U> as Element>::TYPE, rounding);
        self.kernel().record_value(Operation::Conversion(operation), inputs)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{instructions, trace_error};
    use crate::kernels::ptx::types::{BF16, F16};

    use super::*;

    #[test]
    fn test_value_convert() {
        let ptx = instructions(|_, data, sink| {
            let value = data.load();
            let narrow = value.convert::<u16>();
            let float = data.cast::<f32>().load();
            let half = data.cast::<BF16>().load();
            sink.keep((
                narrow,
                narrow.convert::<u32>(),
                value.convert::<u64>(),
                value.reinterpret::<i32>().convert::<i64>(),
            ));
            sink.keep((narrow.convert::<i32>(), narrow.convert::<i64>(), value.convert::<i64>()));
            sink.keep((half.convert::<f32>(), float.convert::<f64>()));

            // Integers of the same size and equal types need no instruction.
            sink.keep((value.convert::<i32>(), float.convert::<f32>()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                cvt.u16.u32 %rs1, %r1;
                ld.global.b32 %r2, [%rd2];
                ld.global.b16 %rs2, [%rd2];
                cvt.u32.u16 %r3, %rs1;
                cvt.u64.u32 %rd3, %r1;
                cvt.s64.s32 %rd4, %r1;
                cvt.u32.u16 %r4, %rs1;
                cvt.u64.u16 %rd5, %rs1;
                cvt.u64.u32 %rd6, %r1;
                cvt.f32.bf16 %r5, %rs2;
                cvt.f64.f32 %rd7, %r2;
            "},
        );

        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.load().convert::<f32>())),
            ("cvt.f32.u32".to_string(), "converting `u32` to `f32` needs `round` with a rounding".to_string()),
        );
    }

    #[test]
    fn test_value_round() {
        let ptx = instructions(|_, data, sink| {
            let value = data.load();
            let float = data.cast::<f32>().load();
            sink.keep((value.round::<f32>(Rounding::NearestEven), float.round::<i32>(Rounding::Zero)));
            sink.keep((float.round::<BF16>(Rounding::NearestEven), float.round::<F16>(Rounding::Zero)));
            sink.keep(float.round::<f32>(Rounding::Down));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                ld.global.b32 %r2, [%rd2];
                cvt.rn.f32.u32 %r3, %r1;
                cvt.rzi.s32.f32 %r4, %r2;
                cvt.rn.bf16.f32 %rs1, %r2;
                cvt.rz.f16.f32 %rs2, %r2;
                cvt.rmi.f32.f32 %r5, %r2;
            "},
        );

        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.load().round::<u64>(Rounding::Zero))),
            ("cvt.rzi.u64.u32".to_string(), "converting `u32` to `u64` is exact, so use `convert`".to_string()),
        );
    }

    #[test]
    fn test_value_pair() {
        let ptx = instructions(|_, data, sink| {
            let [first, second] = data.cast::<f32>().load_vector();
            let [low, high] = data.offset(2).cast::<BF16>().load_vector();
            sink.keep((first.pair(second), first.pair(1.0), low.pair(high)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                ld.global.v2.b16 {%rs1, %rs2}, [%rd2+8];
                mov.b64 %rd3, {%r1, %r2};
                mov.b64 %rd4, {%r1, 0f3f800000};
                mov.b32 %r3, {%rs1, %rs2};
            "},
        );
    }

    #[test]
    fn test_value_unpack() {
        let ptx = instructions(|_, data, sink| {
            let [first, second] = data.cast::<Pair<f32>>().load().unpack();
            let [low, high] = data.offset(2).cast::<Pair<BF16>>().load().unpack();
            sink.keep((second, first, high, low));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b64 %rd3, [%rd2];
                mov.b64 {%r1, %r2}, %rd3;
                ld.global.b32 %r3, [%rd2+8];
                mov.b32 {%rs1, %rs2}, %r3;
            "},
        );
    }

    #[test]
    fn test_value_concatenate() {
        let ptx = instructions(|_, data, sink| {
            let [low, high] = data.load_vector();
            let wide = low.concatenate(high);
            sink.keep((wide, (wide + 1).split()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                mov.b64 %rd3, {%r1, %r2};
                add.u64 %rd4, %rd3, 1;
                mov.b64 {%r3, %r4}, %rd4;
            "},
        );
    }

    #[test]
    fn test_value_round_pair() {
        let ptx = instructions(|_, data, sink| {
            let [first, second] = data.cast::<f32>().load_vector();
            sink.keep(first.round_pair::<BF16>(second, Rounding::NearestEven));
            sink.keep(first.round_pair::<F16>(second, Rounding::Zero));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                cvt.rn.bf16x2.f32 %r3, %r2, %r1;
                cvt.rz.f16x2.f32 %r4, %r2, %r1;
            "},
        );
    }

    #[test]
    fn test_conversion_operation_validate() {
        let operation = ConversionOperation::Convert {
            from: ElementType::F32Pair,
            to: ElementType::F32,
            rounding: Some(Rounding::NearestEven),
        };
        assert_eq!(operation.validate(), Err("packed pairs need `unpack` or `round_pair`".to_string()));
        assert_eq!(
            ConversionOperation::ConvertPair(ElementType::BF16Pair, Rounding::Up).validate(),
            Err("a packed conversion only rounds to the nearest even value or toward zero".to_string()),
        );
    }
}
