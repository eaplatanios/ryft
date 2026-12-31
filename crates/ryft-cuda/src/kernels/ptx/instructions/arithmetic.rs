//! Integer and floating-point arithmetic, including fused, mixed precision and packed operations.

use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

use crate::kernels::ptx::emission::PtxVersion;
use crate::kernels::ptx::instructions::bits::BitOperation;
use crate::kernels::ptx::instructions::conversions::ConversionOperation;
use crate::kernels::ptx::instructions::{InputKind, InstructionFamily, Operand, Operation};
use crate::kernels::ptx::types::{
    ElementType, Float, HalfPrecision, Integer, Numeric, Ordered, RegisterClass, Rounding, Subnormals,
};
use crate::kernels::ptx::values::{IntoValue, Value};

/// Arithmetic operation with the element type of its operands. Integer results wrap around.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ArithmeticOperation {
    /// Sum, with an explicit rounding or permission to contract.
    Add(ElementType, Option<Rounding>),

    /// Difference, with an explicit rounding or permission to contract.
    Subtract(ElementType, Option<Rounding>),

    /// Low half of an integer product or a floating-point product.
    Multiply(ElementType, Option<Rounding>),

    /// Product of 32-bit integers with a 64-bit result.
    MultiplyWide(ElementType),

    /// Integer product plus a third value, or the fused floating-point operation with a single rounding.
    MultiplyAdd(ElementType, Rounding),

    /// Fused operation that multiplies half precision values of the type and adds an `F32` value.
    MultiplyAddMixed(ElementType, Rounding),

    /// Quotient. Integer quotients truncate toward zero.
    Divide(ElementType),

    /// Integer remainder with the sign of the dividend.
    Remainder(ElementType),

    /// Value with the opposite sign.
    Negate(ElementType),

    /// Absolute value.
    Absolute(ElementType),

    /// Smaller value. A number wins over NaN.
    Minimum(ElementType),

    /// Larger value. A number wins over NaN.
    Maximum(ElementType),

    /// Largest of three `F32` values. A number wins over NaN.
    MaximumOfThree,

    /// Approximate reciprocal of an `F32` value.
    Reciprocal(Subnormals),

    /// Approximate square root of an `F32` value.
    SquareRoot(Subnormals),

    /// Approximate power of two with an `F32` exponent.
    Exponential(Subnormals),

    /// Approximate base-2 logarithm of an `F32` value.
    Logarithm(Subnormals),

    /// Magnitude of the second value with the sign of the first.
    CopySign(ElementType),
}

impl InstructionFamily for ArithmeticOperation {
    fn inputs(&self) -> Vec<InputKind> {
        let (r#type, count) = match self {
            Self::MultiplyAddMixed(r#type, _) => {
                let factor = InputKind::Register(r#type.register_class());
                return vec![factor, factor, InputKind::Value(RegisterClass::Bits32)];
            }
            Self::Add(r#type, _)
            | Self::Subtract(r#type, _)
            | Self::Multiply(r#type, _)
            | Self::MultiplyWide(r#type)
            | Self::Divide(r#type)
            | Self::Remainder(r#type)
            | Self::Minimum(r#type)
            | Self::Maximum(r#type)
            | Self::CopySign(r#type) => (*r#type, 2),
            Self::MultiplyAdd(r#type, _) => (*r#type, 3),
            Self::Negate(r#type) | Self::Absolute(r#type) => (*r#type, 1),
            Self::MaximumOfThree => (ElementType::F32, 3),
            Self::Reciprocal(_) | Self::SquareRoot(_) | Self::Exponential(_) | Self::Logarithm(_) => {
                (ElementType::F32, 1)
            }
        };

        // PTX has no immediates for packed and half precision floating-point operands.
        let class = r#type.register_class();
        let immediate = !r#type.is_half_precision() && !r#type.is_pair();
        vec![if immediate { InputKind::Value(class) } else { InputKind::Register(class) }; count]
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        vec![match self {
            Self::MultiplyWide(_) => RegisterClass::Bits64,
            Self::Add(r#type, _)
            | Self::Subtract(r#type, _)
            | Self::Multiply(r#type, _)
            | Self::MultiplyAdd(r#type, _)
            | Self::Divide(r#type)
            | Self::Remainder(r#type)
            | Self::Negate(r#type)
            | Self::Absolute(r#type)
            | Self::Minimum(r#type)
            | Self::Maximum(r#type)
            | Self::CopySign(r#type) => r#type.register_class(),
            Self::MultiplyAddMixed(_, _)
            | Self::MaximumOfThree
            | Self::Reciprocal(_)
            | Self::SquareRoot(_)
            | Self::Exponential(_)
            | Self::Logarithm(_) => RegisterClass::Bits32,
        }]
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            Self::Divide(ElementType::F16 | ElementType::BF16) => {
                Err("half precision values have no division instruction, so convert to `f32` first".to_string())
            }
            Self::Divide(r#type) if r#type.is_pair() => Err(format!("`{type}` values have no division instruction")),
            Self::Negate(ElementType::F32Pair) | Self::Absolute(ElementType::F32Pair) => {
                Err("`f32x2` values have no sign instructions".to_string())
            }
            Self::Add(r#type, Some(rounding))
            | Self::Subtract(r#type, Some(rounding))
            | Self::Multiply(r#type, Some(rounding))
                if r#type.is_half_precision() && *rounding != Rounding::NearestEven =>
            {
                Err(format!("`{type}` values only round to the nearest even value"))
            }
            _ => Ok(()),
        }
    }

    fn version(&self) -> PtxVersion {
        match self {
            Self::MaximumOfThree => PtxVersion::new(8, 8),
            _ => PtxVersion::MINIMUM,
        }
    }

    fn mnemonic(&self) -> String {
        let rounded = |name: &str, r#type: &ElementType, rounding: &Option<Rounding>| match rounding {
            Some(rounding) => format!("{name}.{}.{type}", rounding.name()),
            None => format!("{name}.{type}"),
        };

        match self {
            Self::Add(r#type, rounding) => rounded("add", r#type, rounding),
            Self::Subtract(r#type, rounding) => rounded("sub", r#type, rounding),
            Self::Multiply(r#type, _) if r#type.is_integer() => format!("mul.lo.{type}"),
            Self::Multiply(r#type, rounding) => rounded("mul", r#type, rounding),
            Self::MultiplyWide(r#type) => format!("mul.wide.{type}"),
            Self::MultiplyAdd(r#type, _) if r#type.is_integer() => format!("mad.lo.{type}"),
            Self::MultiplyAdd(r#type, rounding) => format!("fma.{}.{type}", rounding.name()),
            Self::MultiplyAddMixed(r#type, rounding) => format!("fma.{}.f32.{type}", rounding.name()),
            Self::Divide(r#type) if r#type.is_integer() => format!("div.{type}"),
            Self::Divide(r#type) => format!("div.rn.{type}"),
            Self::Remainder(r#type) => format!("rem.{type}"),

            // PTX defines negation for signed types only.
            Self::Negate(ElementType::U16) => "neg.s16".to_string(),
            Self::Negate(ElementType::U32) => "neg.s32".to_string(),
            Self::Negate(ElementType::U64) => "neg.s64".to_string(),
            Self::Negate(r#type) => format!("neg.{type}"),
            Self::Absolute(r#type) => format!("abs.{type}"),
            Self::Minimum(r#type) => format!("min.{type}"),
            Self::Maximum(r#type) => format!("max.{type}"),
            Self::MaximumOfThree => "max.f32".to_string(),
            Self::Reciprocal(subnormals) => format!("rcp.approx{}.f32", subnormals.modifier()),
            Self::SquareRoot(subnormals) => format!("sqrt.approx{}.f32", subnormals.modifier()),
            Self::Exponential(subnormals) => format!("ex2.approx{}.f32", subnormals.modifier()),
            Self::Logarithm(subnormals) => format!("lg2.approx{}.f32", subnormals.modifier()),
            Self::CopySign(r#type) => format!("copysign.{type}"),
        }
    }
}

impl<'k, T: Numeric> Value<'k, T> {
    /// Returns `self + other` with the given rounding, which the assembler cannot contract into a fused operation.
    /// Integer element types ignore the rounding, and half precision types only support [`Rounding::NearestEven`].
    #[track_caller]
    pub fn add_rounded(self, other: impl IntoValue<'k, T>, rounding: Rounding) -> Self {
        let rounding = (!T::TYPE.is_integer()).then_some(rounding);
        self.arithmetic(ArithmeticOperation::Add(T::TYPE, rounding), [other.into_value(self.kernel())])
    }

    /// Returns `self - other` with the given rounding, which the assembler cannot contract into a fused operation.
    /// Integer element types ignore the rounding, and half precision types only support [`Rounding::NearestEven`].
    #[track_caller]
    pub fn sub_rounded(self, other: impl IntoValue<'k, T>, rounding: Rounding) -> Self {
        let rounding = (!T::TYPE.is_integer()).then_some(rounding);
        self.arithmetic(ArithmeticOperation::Subtract(T::TYPE, rounding), [other.into_value(self.kernel())])
    }

    /// Returns `self * other` with the given rounding, which the assembler cannot contract into a fused operation.
    /// Integer element types ignore the rounding, and half precision types only support [`Rounding::NearestEven`].
    #[track_caller]
    pub fn mul_rounded(self, other: impl IntoValue<'k, T>, rounding: Rounding) -> Self {
        let rounding = (!T::TYPE.is_integer()).then_some(rounding);
        self.arithmetic(ArithmeticOperation::Multiply(T::TYPE, rounding), [other.into_value(self.kernel())])
    }

    /// Returns `self * factor + addend`. Floating-point types round once, to nearest even.
    #[track_caller]
    pub fn mul_add(self, factor: impl IntoValue<'k, T>, addend: impl IntoValue<'k, T>) -> Self {
        self.arithmetic(
            ArithmeticOperation::MultiplyAdd(T::TYPE, Rounding::NearestEven),
            [factor.into_value(self.kernel()), addend.into_value(self.kernel())],
        )
    }

    /// Records an operation whose first operand is this value and whose result has the same type.
    #[track_caller]
    fn arithmetic<const N: usize>(self, operation: ArithmeticOperation, others: [Self; N]) -> Self {
        let mut inputs = vec![self.operand()];
        inputs.extend(others.map(Value::operand));
        self.kernel().record_value(Operation::Arithmetic(operation), inputs)
    }

    /// Records an operation that only changes the sign. PTX has no form of `neg` and `abs` for packed `F32` values, so
    /// it applies to each half. `ptxas` folds both halves into the instructions that use the result (e.g., a fused
    /// packed operation), but it would keep a mask of the two sign bits as two logic instructions.
    #[track_caller]
    fn change_sign(self, operation: fn(ElementType) -> ArithmeticOperation) -> Self {
        if T::TYPE != ElementType::F32Pair {
            return self.arithmetic(operation(T::TYPE), []);
        }

        let unpack = ConversionOperation::Unpack(RegisterClass::Bits64, RegisterClass::Bits32);
        let mut halves = Vec::with_capacity(2);
        for half in self.kernel().record(Operation::Conversion(unpack), vec![self.operand()]) {
            let operation = Operation::Arithmetic(operation(ElementType::F32));
            halves.push(Operand::Register(self.kernel().record_register(operation, vec![Operand::Register(half)])));
        }

        let pack = ConversionOperation::Pack(RegisterClass::Bits32, RegisterClass::Bits64);
        self.kernel().record_value(Operation::Conversion(pack), halves)
    }
}

impl<'k, T: Ordered> Value<'k, T> {
    /// Returns the smaller of two values. If exactly one of them is NaN, the result is the other one.
    ///
    /// `ptxas` 13.2.51 ignores the sign of a negated `i32` value if another minimum follows, as in
    /// `a.minimum(-b).minimum(c)`. Version 13.4.92 is correct.
    #[track_caller]
    pub fn minimum(self, other: impl IntoValue<'k, T>) -> Self {
        self.arithmetic(ArithmeticOperation::Minimum(T::TYPE), [other.into_value(self.kernel())])
    }

    /// Returns the larger of two values. If exactly one of them is NaN, the result is the other one.
    ///
    /// Successive maxima of negated `i32` values have the same problem as in [`Self::minimum`].
    #[track_caller]
    pub fn maximum(self, other: impl IntoValue<'k, T>) -> Self {
        self.arithmetic(ArithmeticOperation::Maximum(T::TYPE), [other.into_value(self.kernel())])
    }
}

impl<'k> Value<'k, i32> {
    /// Returns the absolute value. The absolute value of [`i32::MIN`] has no representation. The result has the bits of
    /// [`i32::MIN`], but do not reinterpret them as an unsigned number, because `ptxas` can still convert them as a
    /// signed one.
    #[track_caller]
    pub fn abs(self) -> Self {
        self.arithmetic(ArithmeticOperation::Absolute(ElementType::I32), [])
    }
}

impl<'k, T: Float> Value<'k, T> {
    /// Returns the absolute value. The absolute value of NaN is NaN with unspecified bits.
    #[track_caller]
    pub fn abs(self) -> Self {
        self.change_sign(ArithmeticOperation::Absolute)
    }
}

impl<'k, T: HalfPrecision> Value<'k, T> {
    /// Returns `self * factor + addend` in `f32`. The product is exact and the sum rounds once, to nearest even, so
    /// this single instruction replaces two conversions and a fused operation.
    #[track_caller]
    pub fn mul_add_wide(self, factor: impl IntoValue<'k, T>, addend: impl IntoValue<'k, f32>) -> Value<'k, f32> {
        let inputs = vec![
            self.operand(),
            factor.into_value(self.kernel()).operand(),
            addend.into_value(self.kernel()).operand(),
        ];
        let operation = ArithmeticOperation::MultiplyAddMixed(T::TYPE, Rounding::NearestEven);
        self.kernel().record_value(Operation::Arithmetic(operation), inputs)
    }
}

impl<'k> Value<'k, f32> {
    /// Returns the largest of three values with one instruction. NaN inputs lose against numbers.
    #[track_caller]
    pub fn maximum_of_three(self, second: impl IntoValue<'k, f32>, third: impl IntoValue<'k, f32>) -> Self {
        let others = [second.into_value(self.kernel()), third.into_value(self.kernel())];
        self.arithmetic(ArithmeticOperation::MaximumOfThree, others)
    }

    /// Returns the hardware approximation of `1 / self`, which is within one unit in the last place.
    #[track_caller]
    pub fn reciprocal(self, subnormals: Subnormals) -> Self {
        self.arithmetic(ArithmeticOperation::Reciprocal(subnormals), [])
    }

    /// Returns the hardware approximation of the square root.
    #[track_caller]
    pub fn sqrt(self, subnormals: Subnormals) -> Self {
        self.arithmetic(ArithmeticOperation::SquareRoot(subnormals), [])
    }

    /// Returns the hardware approximation of two to the power of this value.
    #[track_caller]
    pub fn exp2(self, subnormals: Subnormals) -> Self {
        self.arithmetic(ArithmeticOperation::Exponential(subnormals), [])
    }

    /// Returns the hardware approximation of the base-2 logarithm.
    #[track_caller]
    pub fn log2(self, subnormals: Subnormals) -> Self {
        self.arithmetic(ArithmeticOperation::Logarithm(subnormals), [])
    }

    /// Returns a value with the magnitude of this one and the sign of `sign`.
    #[track_caller]
    pub fn copysign(self, sign: impl IntoValue<'k, f32>) -> Self {
        sign.into_value(self.kernel()).arithmetic(ArithmeticOperation::CopySign(ElementType::F32), [self])
    }
}

/// Implements a binary operator for values with a value or a host number on the right-hand side.
macro_rules! impl_operator {
    // The expression receives the element type and returns the operation.
    ($trait:ident, $function:ident, $bound:ident, |$type:ident| $operation:expr) => {
        impl<'k, T: $bound, R: IntoValue<'k, T>> $trait<R> for Value<'k, T> {
            type Output = Self;

            #[track_caller]
            fn $function(self, other: R) -> Self {
                let $type = T::TYPE;
                self.arithmetic($operation, [other.into_value(self.kernel())])
            }
        }
    };
}

impl_operator!(Add, add, Numeric, |r#type| ArithmeticOperation::Add(r#type, None));
impl_operator!(Sub, sub, Numeric, |r#type| ArithmeticOperation::Subtract(r#type, None));
impl_operator!(Mul, mul, Numeric, |r#type| ArithmeticOperation::Multiply(r#type, None));

impl<'k, T: Ordered, R: IntoValue<'k, T>> Div<R> for Value<'k, T> {
    type Output = Self;

    #[track_caller]
    fn div(self, other: R) -> Self {
        let other = other.into_value(self.kernel());
        let Some(exponent) = unsigned_exponent(other.operand()) else {
            return self.arithmetic(ArithmeticOperation::Divide(T::TYPE), [other]);
        };

        let amount = Operand::Constant { r#type: ElementType::U32, bits: u64::from(exponent) };
        let operation = Operation::Bit(BitOperation::ShiftRight(T::TYPE));
        self.kernel().record_value(operation, vec![self.operand(), amount])
    }
}

impl<'k, T: Integer, R: IntoValue<'k, T>> Rem<R> for Value<'k, T> {
    type Output = Self;

    #[track_caller]
    fn rem(self, other: R) -> Self {
        let other = other.into_value(self.kernel());
        let Some(exponent) = unsigned_exponent(other.operand()) else {
            return self.arithmetic(ArithmeticOperation::Remainder(T::TYPE), [other]);
        };

        let mask = Operand::Constant { r#type: T::TYPE, bits: (1 << exponent) - 1 };
        let operation = Operation::Bit(BitOperation::And(T::TYPE.register_class()));
        self.kernel().record_value(operation, vec![self.operand(), mask])
    }
}

/// Returns the base-2 logarithm of an unsigned immediate that is a power of two. Signed quotients round toward zero, so
/// a shift alone does not compute them.
fn unsigned_exponent(operand: Operand) -> Option<u32> {
    match operand {
        Operand::Constant { r#type: ElementType::U16 | ElementType::U32 | ElementType::U64, bits } => {
            bits.is_power_of_two().then(|| bits.trailing_zeros())
        }
        _ => None,
    }
}

/// Implements the commutative and subtraction operators with a host number on the left-hand side.
macro_rules! impl_host_operators {
    // One element type that is also a primitive Rust number.
    ($type:ty) => {
        impl<'k> Add<Value<'k, $type>> for $type {
            type Output = Value<'k, $type>;

            #[track_caller]
            fn add(self, other: Value<'k, $type>) -> Value<'k, $type> {
                other + self
            }
        }

        impl<'k> Sub<Value<'k, $type>> for $type {
            type Output = Value<'k, $type>;

            #[track_caller]
            fn sub(self, other: Value<'k, $type>) -> Value<'k, $type> {
                other.kernel().value(self) - other
            }
        }

        impl<'k> Mul<Value<'k, $type>> for $type {
            type Output = Value<'k, $type>;

            #[track_caller]
            fn mul(self, other: Value<'k, $type>) -> Value<'k, $type> {
                other * self
            }
        }
    };
}

impl_host_operators!(u32);
impl_host_operators!(u64);
impl_host_operators!(i32);
impl_host_operators!(i64);
impl_host_operators!(f32);
impl_host_operators!(f64);

impl<'k, T: Numeric> Neg for Value<'k, T> {
    type Output = Self;

    /// Returns the value with the opposite sign, also for zeros. The negation of NaN is NaN with unspecified bits.
    #[track_caller]
    fn neg(self) -> Self {
        self.change_sign(ArithmeticOperation::Negate)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{Device, instructions, trace, trace_error};
    use crate::kernels::ptx::types::{BF16, F16, Pair};
    use crate::kernels::ptx::{Error, KernelSignature, Program, SpecialRegister, Target, WarpLayout};

    use super::*;

    #[test]
    fn test_arithmetic_operation_print_integers() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.load_vector();
            let c: Value<'_, i32> = b.reinterpret();
            let d = data.offset(2).cast::<u64>().load();
            sink.keep((a + b, a - 1, 2 - a, a * b));
            sink.keep(a.mul_add(b, 3));
            sink.keep((a / b, c % 3, c.minimum(-1), a.maximum(b)));
            sink.keep((-a, -c, c.abs(), -d, d.mul_add(5, d)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                ld.global.b64 %rd3, [%rd2+8];
                add.u32 %r3, %r1, %r2;
                sub.u32 %r4, %r1, 1;
                sub.u32 %r5, 2, %r1;
                mul.lo.u32 %r6, %r1, %r2;
                mad.lo.u32 %r7, %r1, %r2, 3;
                div.u32 %r8, %r1, %r2;
                rem.s32 %r9, %r2, 3;
                min.s32 %r10, %r2, -1;
                max.u32 %r11, %r1, %r2;
                neg.s32 %r12, %r1;
                neg.s32 %r13, %r2;
                abs.s32 %r14, %r2;
                neg.s64 %rd4, %rd3;
                mad.lo.u64 %rd5, %rd3, 5, %rd3;
            "},
        );
    }

    #[test]
    fn test_value_div_and_rem_by_power_of_two() {
        let ptx = instructions(|_, data, sink| {
            let value = data.load();
            let wide = data.offset(2).cast::<u64>().load();
            sink.keep((value / 8, value % 8, value >> 3, value / 1, value % (1 << 31)));
            sink.keep((wide / (1 << 40), wide % (1 << 40), value.convert::<u16>() % 4));

            // Other divisors and signed types need the general instructions.
            sink.keep((value / 6, value % 0, value.reinterpret::<i32>() / 8, value.reinterpret::<i32>() % 8));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                ld.global.b64 %rd3, [%rd2+8];
                shr.u32 %r2, %r1, 3;
                and.b32 %r3, %r1, 7;
                shr.u32 %r4, %r1, 0;
                and.b32 %r5, %r1, 2147483647;
                shr.u64 %rd4, %rd3, 40;
                and.b64 %rd5, %rd3, 1099511627775;
                cvt.u16.u32 %rs1, %r1;
                and.b16 %rs2, %rs1, 3;
                div.u32 %r6, %r1, 6;
                rem.u32 %r7, %r1, 0;
                div.s32 %r8, %r1, 8;
                rem.s32 %r9, %r1, 8;
            "},
        );
    }

    #[test]
    fn test_arithmetic_operation_print_floats() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.cast::<f32>().load_vector();
            let c = data.offset(2).cast::<f64>().load();
            sink.keep((a + b, a - 1.0, 2.0 - a, a * b, a / b));
            sink.keep((a.add_rounded(b, Rounding::NearestEven), a.sub_rounded(b, Rounding::Zero)));
            sink.keep((a.mul_rounded(b, Rounding::Up), a.mul_add(b, -1.0)));
            sink.keep((-a, a.abs(), a.copysign(b), a.minimum(0.0), a.maximum(b)));
            sink.keep((c.mul_add(c, 1.0), c / 3.0, -c));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                ld.global.b64 %rd3, [%rd2+8];
                add.f32 %r3, %r1, %r2;
                sub.f32 %r4, %r1, 0f3f800000;
                sub.f32 %r5, 0f40000000, %r1;
                mul.f32 %r6, %r1, %r2;
                div.rn.f32 %r7, %r1, %r2;
                add.rn.f32 %r8, %r1, %r2;
                sub.rz.f32 %r9, %r1, %r2;
                mul.rp.f32 %r10, %r1, %r2;
                fma.rn.f32 %r11, %r1, %r2, 0fbf800000;
                neg.f32 %r12, %r1;
                abs.f32 %r13, %r1;
                copysign.f32 %r14, %r2, %r1;
                min.f32 %r15, %r1, 0f00000000;
                max.f32 %r16, %r1, %r2;
                fma.rn.f64 %rd4, %rd3, %rd3, 0d3ff0000000000000;
                div.rn.f64 %rd5, %rd3, 0d4008000000000000;
                neg.f64 %rd6, %rd3;
            "},
        );
    }

    #[test]
    fn test_arithmetic_operation_print_half_precision() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.cast::<BF16>().load_vector();
            let c = data.offset(1).cast::<F16>().load();
            sink.keep((a + b, a.mul_add(b, BF16::from_bits(0x3f80)), a.mul_add_wide(b, 1.0), a.maximum(b)));
            sink.keep((c * c, c.mul_add_wide(c, 0.0), -c, c.abs()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b16 {%rs1, %rs2}, [%rd2];
                ld.global.b16 %rs3, [%rd2+4];
                add.bf16 %rs4, %rs1, %rs2;
                mov.b16 %rs5, 0x3f80;
                fma.rn.bf16 %rs6, %rs1, %rs2, %rs5;
                fma.rn.f32.bf16 %r1, %rs1, %rs2, 0f3f800000;
                max.bf16 %rs7, %rs1, %rs2;
                mul.f16 %rs8, %rs3, %rs3;
                fma.rn.f32.f16 %r2, %rs3, %rs3, 0f00000000;
                neg.f16 %rs9, %rs3;
                abs.f16 %rs10, %rs3;
            "},
        );
    }

    #[test]
    fn test_arithmetic_operation_print_pairs() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.cast::<Pair<f32>>().load_vector();
            let c = data.offset(4).cast::<Pair<BF16>>().load();
            sink.keep((a + b, a * b, a.mul_add(b, Pair::new(1.0, 2.0)), -a, a.abs()));
            sink.keep((a.add_rounded(b, Rounding::Down), a.sub_rounded(b, Rounding::NearestEven)));
            sink.keep((c.mul_add(c, c), -c));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b64 {%rd3, %rd4}, [%rd2];
                ld.global.b32 %r1, [%rd2+16];
                add.f32x2 %rd5, %rd3, %rd4;
                mul.f32x2 %rd6, %rd3, %rd4;
                mov.b64 %rd7, 0x400000003f800000;
                fma.rn.f32x2 %rd8, %rd3, %rd4, %rd7;
                mov.b64 {%r2, %r3}, %rd3;
                neg.f32 %r4, %r2;
                neg.f32 %r5, %r3;
                mov.b64 %rd9, {%r4, %r5};
                abs.f32 %r6, %r2;
                abs.f32 %r7, %r3;
                mov.b64 %rd10, {%r6, %r7};
                add.rm.f32x2 %rd11, %rd3, %rd4;
                sub.rn.f32x2 %rd12, %rd3, %rd4;
                fma.rn.bf16x2 %r8, %r1, %r1, %r1;
                neg.bf16x2 %r9, %r1;
            "},
        );
    }

    #[test]
    fn test_arithmetic_operation_print_approximations() {
        let ptx = instructions(|_, data, sink| {
            let value = data.cast::<f32>().load();
            sink.keep((value.reciprocal(Subnormals::Flush), value.reciprocal(Subnormals::Preserve)));
            sink.keep(value.sqrt(Subnormals::Preserve));
            sink.keep((value.exp2(Subnormals::Flush), value.log2(Subnormals::Flush)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                rcp.approx.ftz.f32 %r2, %r1;
                rcp.approx.f32 %r3, %r1;
                sqrt.approx.f32 %r4, %r1;
                ex2.approx.ftz.f32 %r5, %r1;
                lg2.approx.ftz.f32 %r6, %r1;
            "},
        );
    }

    #[test]
    fn test_arithmetic_operation_validate() {
        /// Traces the quotient of an element and itself.
        fn divide<T: Ordered>() -> (String, String) {
            trace_error(|_, data, sink| {
                let value = data.cast::<T>().load();
                sink.keep(value / value);
            })
        }

        let message = "half precision values have no division instruction, so convert to `f32` first".to_string();
        assert_eq!(divide::<BF16>(), ("div.rn.bf16".to_string(), message.clone()));
        assert_eq!(divide::<F16>(), ("div.rn.f16".to_string(), message));
        assert_eq!(
            ArithmeticOperation::Divide(ElementType::F32Pair).validate(),
            Err("`f32x2` values have no division instruction".to_string()),
        );
        for operation in [ArithmeticOperation::Negate, ArithmeticOperation::Absolute] {
            let message = "`f32x2` values have no sign instructions".to_string();
            assert_eq!(operation(ElementType::F32Pair).validate(), Err(message));
            assert_eq!(operation(ElementType::BF16Pair).validate(), Ok(()));
        }

        // PTX only has the default rounding for half precision, also in pairs.
        for r#type in [ElementType::F16, ElementType::BF16, ElementType::F16Pair, ElementType::BF16Pair] {
            for rounding in [Rounding::Zero, Rounding::Down, Rounding::Up].map(Some) {
                let message = Err(format!("`{type}` values only round to the nearest even value"));
                assert_eq!(ArithmeticOperation::Add(r#type, rounding).validate(), message);
                assert_eq!(ArithmeticOperation::Subtract(r#type, rounding).validate(), message);
                assert_eq!(ArithmeticOperation::Multiply(r#type, rounding).validate(), message);
            }
            assert_eq!(ArithmeticOperation::Add(r#type, Some(Rounding::NearestEven)).validate(), Ok(()));
        }
        assert_eq!(ArithmeticOperation::Add(ElementType::F32, Some(Rounding::Up)).validate(), Ok(()));
    }

    #[test]
    fn test_value_maximum_of_three() {
        let ptx = instructions(|_, data, sink| {
            let [first, second] = data.cast::<f32>().load_vector();
            sink.keep(first.maximum_of_three(second, 0.0));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                max.f32 %r3, %r1, %r2, 0f00000000;
            "},
        );

        // The instruction is newer than the target.
        let program = trace(|_, data, sink| {
            let value = data.cast::<f32>().load();
            sink.keep(value.maximum_of_three(1.0, 2.0));
        });
        let program = program.unwrap().verify(Target::Sm100a).unwrap();
        assert_eq!(program.ptx_version(), PtxVersion::new(8, 8));
        assert!(matches!(
            program.emit(Some(PtxVersion::new(8, 7))),
            Err(Error::UnsupportedVersion { message })
                if message.starts_with("PTX 8.7 is too old because `max.f32` at `")
                    && message.ends_with("` needs PTX 8.8"),
        ));
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_value_sign_gpu() {
        let device = Device::new();
        let inputs =
            [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1), -f32::MIN_POSITIVE / 2.0, 1.5, -3.0];
        let mut signature = KernelSignature::new("sign");
        let input = signature.pointer::<Pair<f32>>("input", 8);
        let output = signature.pointer::<Pair<f32>>("output", 8);
        let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let index = k.special(SpecialRegister::WarpThreadIndex) & 3;
            let value = k.parameter(input).offset(index).load();
            let one = Pair::new(1.0, 1.0);

            // The assembler folds the signs into the fused operations but not into the stores.
            let results = [-value, value.abs(), value.mul_add(one, -value), value.abs().mul_add(one, -value)];
            for (position, result) in results.into_iter().enumerate() {
                k.parameter(output).offset(index).offset(4 * position).store(result);
            }
            Ok(())
        });

        let destination = device.upload(&[0u32; 32]);
        device.launch(program.unwrap(), [1, 1, 1], vec![device.upload(&inputs).into(), destination.into()]);
        let results = device.download::<u32>(destination, 32);
        for (index, input) in inputs.into_iter().enumerate() {
            let results = [0, 1, 2, 3].map(|position| f32::from_bits(results[index + 8 * position]));
            assert_eq!(results.map(f32::to_bits)[..2], [-input, input.abs()].map(f32::to_bits), "{input}");
            for (result, expected) in results[2..].iter().zip([input - input, input.abs() - input]) {
                assert!(result.to_bits() == expected.to_bits() || result.is_nan() && expected.is_nan(), "{input}");
            }
        }
    }
}
