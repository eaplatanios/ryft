//! Handles of device values that authors compose with ordinary Rust operators.

use std::cell::Cell;
use std::fmt::{Debug, Formatter};
use std::marker::PhantomData;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Not, Rem, Sub};

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::arithmetic::ArithmeticOperation;
use crate::kernels::ptx::instructions::bits::BitOperation;
use crate::kernels::ptx::instructions::conversions::ConversionOperation;
use crate::kernels::ptx::instructions::memory::MemoryOperation;
use crate::kernels::ptx::instructions::{AddressBase, Operand, Operation, Register};
use crate::kernels::ptx::types::{Element, ElementType, Integer, RegisterClass, Space};

/// Scalar or packed pair that each thread holds in a register or that is known while tracing.
///
/// A value is a small handle that remembers its [`KernelBuilder`], so an expression such as `(x * 2.0).maximum(y)`
/// records its instructions without naming the builder. The lifetime `'k` is unique to one trace, so mixing handles of
/// two kernels does not compile.
///
/// The operators `+`, `-` and `*` on floating-point values round to nearest, and the assembler may contract a product
/// and a sum into one fused operation. Use [`Self::add_rounded`], [`Self::sub_rounded`], [`Self::mul_rounded`] and
/// [`Self::mul_add`] when each rounding step matters. The quotient and the remainder of an unsigned value and a host
/// power of two become a shift and a mask, because `ptxas` would emit its general division sequence for them.
pub struct Value<'k, T> {
    /// Builder that records the instructions of this value.
    kernel: KernelBuilder<'k>,

    /// Register or immediate that holds the value.
    operand: Operand,

    /// Element type of the value.
    marker: PhantomData<T>,
}

impl<'k, T: Element> Value<'k, T> {
    /// Wraps a register or an immediate that holds an element of type `T`.
    pub(super) fn from_operand(kernel: KernelBuilder<'k>, operand: Operand) -> Self {
        Self { kernel, operand, marker: PhantomData }
    }

    /// Returns the builder that records the instructions of this value.
    pub(super) fn kernel(self) -> KernelBuilder<'k> {
        self.kernel
    }

    /// Returns the register or immediate that holds this value.
    pub(super) fn operand(self) -> Operand {
        self.operand
    }

    /// Returns the same bits as another element type of the same size, which takes no instruction.
    #[track_caller]
    pub fn reinterpret<U: Element>(self) -> Value<'k, U> {
        if T::TYPE.size_bytes() != U::TYPE.size_bytes() {
            let message = format!("cannot reinterpret `{}` as `{}` because their sizes differ", T::TYPE, U::TYPE);
            self.kernel.fail("reinterpret", message);
            return Value::from_operand(self.kernel, Operand::Constant { r#type: U::TYPE, bits: 0 });
        }

        let operand = match self.operand {
            Operand::Constant { bits, .. } => Operand::Constant { r#type: U::TYPE, bits },
            operand => operand,
        };

        Value::from_operand(self.kernel, operand)
    }
}

impl<T> Copy for Value<'_, T> {}

impl<T> Clone for Value<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Debug for Value<'_, T> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_tuple("Value").field(&self.operand).finish()
    }
}

/// Boolean that each thread holds in a predicate register. Predicates guard control flow and select values.
///
/// The operators `&`, `|`, `^` and `!` combine predicates. A complement takes no instruction where PTX accepts a
/// negated guard.
#[derive(Copy, Clone)]
pub struct Predicate<'k> {
    /// Builder that records the instructions of this predicate.
    kernel: KernelBuilder<'k>,

    /// Predicate register, its complement or a Boolean immediate.
    operand: Operand,
}

impl<'k> Predicate<'k> {
    /// Wraps a predicate operand.
    pub(super) fn from_operand(kernel: KernelBuilder<'k>, operand: Operand) -> Self {
        Self { kernel, operand }
    }

    /// Returns the builder that records the instructions of this predicate.
    pub(super) fn kernel(self) -> KernelBuilder<'k> {
        self.kernel
    }

    /// Returns the predicate register, its complement or a Boolean immediate.
    pub(super) fn operand(self) -> Operand {
        self.operand
    }

    /// Records a logical operation on two predicates.
    #[track_caller]
    fn logical(self, operation: BitOperation, other: Self) -> Self {
        let inputs = vec![self.operand, other.operand];
        self.kernel.record_predicate(Operation::Bit(operation), inputs)
    }
}

impl Debug for Predicate<'_> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_tuple("Predicate").field(&self.operand).finish()
    }
}

impl Not for Predicate<'_> {
    type Output = Self;

    fn not(self) -> Self {
        let operand = match self.operand {
            Operand::Predicate { register, negated } => Operand::Predicate { register, negated: !negated },
            Operand::Boolean(value) => Operand::Boolean(!value),
            operand => operand,
        };

        Self { operand, ..self }
    }
}

impl BitAnd for Predicate<'_> {
    type Output = Self;

    #[track_caller]
    fn bitand(self, other: Self) -> Self {
        self.logical(BitOperation::And(RegisterClass::Predicate), other)
    }
}

impl BitOr for Predicate<'_> {
    type Output = Self;

    #[track_caller]
    fn bitor(self, other: Self) -> Self {
        self.logical(BitOperation::Or(RegisterClass::Predicate), other)
    }
}

impl BitXor for Predicate<'_> {
    type Output = Self;

    #[track_caller]
    fn bitxor(self, other: Self) -> Self {
        self.logical(BitOperation::Xor(RegisterClass::Predicate), other)
    }
}

/// Integer on the host or on the device.
///
/// Functions that compute coordinates are generic over this trait. Kernels call them with device values, and tests and
/// launches call the same functions with numbers.
pub trait Coordinate:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Add<u32, Output = Self>
    + Sub<u32, Output = Self>
    + Mul<u32, Output = Self>
    + Div<u32, Output = Self>
    + Rem<u32, Output = Self>
    + BitXor<u32, Output = Self>
{
    /// Returns the smaller number.
    #[track_caller]
    fn minimum(self, other: u32) -> Self;

    /// Returns the larger number.
    #[track_caller]
    fn maximum(self, other: u32) -> Self;

    /// Returns `accepted` if this number is less than `bound`, and `rejected` otherwise.
    #[track_caller]
    fn select_below(self, bound: Self, accepted: Self, rejected: u32) -> Self;
}

impl Coordinate for u32 {
    fn minimum(self, other: u32) -> Self {
        self.min(other)
    }

    fn maximum(self, other: u32) -> Self {
        self.max(other)
    }

    fn select_below(self, bound: Self, accepted: Self, rejected: u32) -> Self {
        if self < bound { accepted } else { rejected }
    }
}

impl Coordinate for Value<'_, u32> {
    #[track_caller]
    fn minimum(self, other: u32) -> Self {
        Self::minimum(self, other)
    }

    #[track_caller]
    fn maximum(self, other: u32) -> Self {
        Self::maximum(self, other)
    }

    #[track_caller]
    fn select_below(self, bound: Self, accepted: Self, rejected: u32) -> Self {
        self.less_than(bound).select(accepted, rejected)
    }
}

/// Host number or device value that converts to a [`Value`] of element type `T`. Host numbers become immediates.
pub trait IntoValue<'k, T: Element> {
    /// Returns the operand as a value of `kernel`.
    fn into_value(self, kernel: KernelBuilder<'k>) -> Value<'k, T>;
}

impl<'k, T: Element> IntoValue<'k, T> for T {
    fn into_value(self, kernel: KernelBuilder<'k>) -> Value<'k, T> {
        kernel.value(self)
    }
}

impl<'k, T: Element> IntoValue<'k, T> for Value<'k, T> {
    fn into_value(self, _kernel: KernelBuilder<'k>) -> Value<'k, T> {
        self
    }
}

/// Typed address in the memory that `S` names, plus a byte offset that is known while tracing.
///
/// Host offsets accumulate in the pointer and become part of the memory operand, so walking a structure with constant
/// offsets costs no arithmetic. The pointer also tracks the alignment that its origin guarantees, and wide accesses
/// check it. Pointers to shared and private allocations remember their bounds and reject constant offsets outside them.
pub struct Pointer<'k, S, T> {
    /// Builder that records the instructions of this pointer.
    kernel: KernelBuilder<'k>,

    /// Register or symbol that holds the base address.
    base: AddressBase,

    /// Distance from the base in bytes.
    offset: i64,

    /// Largest known power of two that divides the address.
    alignment: u32,

    /// Offsets from the base at which the allocation starts and ends, if the base is a symbol.
    bounds: Option<(i64, i64)>,

    /// Address space and element type.
    marker: PhantomData<(S, T)>,
}

impl<'k, S: Space, T: Element> Pointer<'k, S, T> {
    /// Creates a pointer to an address in a register that is a multiple of `alignment` bytes.
    pub(super) fn from_register(kernel: KernelBuilder<'k>, register: Register, alignment: u32) -> Self {
        let base = AddressBase::Register(register);
        Self { kernel, base, offset: 0, alignment, bounds: None, marker: PhantomData }
    }

    /// Creates a pointer to `bytes` bytes at `offset` from a symbol. The address is a multiple of `alignment` bytes.
    pub(super) fn from_allocation(
        kernel: KernelBuilder<'k>,
        base: AddressBase,
        offset: u32,
        bytes: u32,
        alignment: u32,
    ) -> Self {
        let offset = i64::from(offset);
        let bounds = Some((offset, offset + i64::from(bytes)));
        Self { kernel, base, offset, alignment, bounds, marker: PhantomData }
    }

    /// Returns the builder that records the instructions of this pointer.
    pub(super) fn kernel(self) -> KernelBuilder<'k> {
        self.kernel
    }

    /// Returns the largest power of two that is known to divide the address.
    pub fn alignment(self) -> u32 {
        self.alignment
    }

    /// Returns the memory operand of an access to `bytes` bytes, which must be aligned to `alignment` bytes.
    /// The checks name `instruction` in their diagnostics.
    #[track_caller]
    pub(super) fn memory(self, instruction: &str, bytes: u32, alignment: u32) -> Operand {
        if self.alignment < alignment {
            let message = format!(
                "the access needs an address that is a multiple of {} bytes, but only {} is known",
                alignment, self.alignment,
            );

            self.kernel.fail(instruction, message);
        }

        if let Some((start, end)) = self.bounds
            && (self.offset < start || self.offset + i64::from(bytes) > end)
        {
            let message = format!(
                "the access to bytes {}..{} is outside the allocation of {} bytes",
                self.offset - start,
                self.offset - start + i64::from(bytes),
                end - start,
            );

            self.kernel.fail(instruction, message);
        }

        Operand::Address { base: self.base, offset: self.offset }
    }

    /// Returns a pointer that is `index` elements further. A host integer changes only the constant offset. A device
    /// integer adds the scaled index to the address.
    ///
    /// The result keeps the alignment that follows from the computation of the index. For example, `thread * 4` moves
    /// a pointer to `f32` elements by a multiple of 16 bytes. The analysis covers sums, products, shifts by constants,
    /// minimum and maximum. Use [`Self::assume_aligned`] for other multiples.
    #[track_caller]
    pub fn offset(self, index: impl IntoOffset<'k>) -> Self {
        index.offset_pointer(self)
    }

    /// Returns the same address with another element type. Accesses check the alignment that the new type needs.
    pub fn cast<U: Element>(self) -> Pointer<'k, S, U> {
        let Self { kernel, base, offset, alignment, bounds, .. } = self;
        Pointer { kernel, base, offset, alignment, bounds, marker: PhantomData }
    }

    /// Returns the same address with the caller's promise that it is a multiple of `alignment` bytes.
    ///
    /// Use this function for an index that is a multiple of a vector width for a reason that [`Self::offset`] does not
    /// see, for example because it comes from a loop or from memory. The hardware faults or truncates the address if
    /// the promise does not hold.
    #[track_caller]
    pub fn assume_aligned(self, alignment: u32) -> Self {
        if !alignment.is_power_of_two() {
            self.kernel.fail("assume_aligned", format!("the alignment {alignment} is not a power of two"));
            return self;
        }

        Self { alignment: self.alignment.max(alignment), ..self }
    }

    /// Returns the complete address in a register, including the constant offset.
    #[track_caller]
    pub(super) fn address(self) -> Register {
        let r#type = S::SPACE.address_type();
        let base = match self.base {
            AddressBase::Register(register) => register,
            AddressBase::Symbol(symbol) => {
                let operation = Operation::Memory(MemoryOperation::AddressOf(S::SPACE));
                self.kernel.record_register(operation, vec![Operand::Symbol(symbol)])
            }
        };

        if self.offset == 0 {
            return base;
        }

        let bits = if r#type.size_bytes() == 4 { u64::from(self.offset as u32) } else { self.offset as u64 };
        let offset = Operand::Constant { r#type, bits };
        let operation = Operation::Arithmetic(ArithmeticOperation::Add(r#type, None));
        self.kernel.record_register(operation, vec![Operand::Register(base), offset])
    }

    /// Returns a pointer that is a constant number of elements further.
    #[track_caller]
    fn offset_elements(self, count: i128) -> Self {
        // The limit leaves room for the size of an access.
        let bytes = count * i128::from(T::TYPE.size_bytes());
        let offset = i64::try_from(i128::from(self.offset) + bytes).ok();
        let Some(offset) = offset.filter(|offset| offset.unsigned_abs() < 1 << 62) else {
            self.kernel.fail("offset", format!("an offset of {count} elements exceeds the range of an address"));
            return self;
        };

        // The largest power of two that divides both the address and the distance.
        let alignment = match bytes.trailing_zeros() {
            zeros if zeros >= 31 => self.alignment,
            zeros => self.alignment.min(1 << zeros),
        };

        Self { offset, alignment, ..self }
    }

    /// Returns a pointer at the distance in bytes that a register of the address type holds. The constant offset stays
    /// in the memory operand.
    #[track_caller]
    fn offset_register(self, distance: Register) -> Self {
        let r#type = S::SPACE.address_type();
        let base = Self { offset: 0, ..self }.address();
        let operation = Operation::Arithmetic(ArithmeticOperation::Add(r#type, None));
        let register =
            self.kernel.record_register(operation, vec![Operand::Register(base), Operand::Register(distance)]);
        let alignment = self.alignment.min(1 << self.kernel.trailing_zeros(distance));
        Self { base: AddressBase::Register(register), alignment, bounds: None, ..self }
    }
}

impl<S, T> Copy for Pointer<'_, S, T> {}

impl<S, T> Clone for Pointer<'_, S, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, T> Debug for Pointer<'_, S, T> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Pointer").field("base", &self.base).field("offset", &self.offset).finish()
    }
}

/// Host or device integer that counts elements in [`Pointer::offset`].
pub trait IntoOffset<'k> {
    /// Returns `pointer` moved by this number of elements.
    fn offset_pointer<S: Space, T: Element>(self, pointer: Pointer<'k, S, T>) -> Pointer<'k, S, T>;
}

/// Implements [`IntoOffset`] for a host integer.
macro_rules! impl_host_offset {
    ($type:ty) => {
        impl<'k> IntoOffset<'k> for $type {
            #[track_caller]
            fn offset_pointer<S: Space, T: Element>(self, pointer: Pointer<'k, S, T>) -> Pointer<'k, S, T> {
                pointer.offset_elements(self as i128)
            }
        }
    };
}

impl_host_offset!(i32);
impl_host_offset!(u32);
impl_host_offset!(i64);
impl_host_offset!(usize);

impl<'k, I: Integer> IntoOffset<'k> for Value<'k, I> {
    #[track_caller]
    fn offset_pointer<S: Space, T: Element>(self, pointer: Pointer<'k, S, T>) -> Pointer<'k, S, T> {
        let address = S::SPACE.address_type();

        // An index that is known while tracing belongs into the memory operand.
        if let Operand::Constant { r#type, bits } = self.operand {
            let index = match r#type {
                ElementType::I32 => i64::from(bits as u32 as i32),
                _ => bits as i64,
            };

            return pointer.offset_elements(i128::from(index));
        }

        // A widening product lets the assembler fold the scale and the sum into one instruction.
        let (operation, r#type, index) = match (I::TYPE, address) {
            (ElementType::U32 | ElementType::I32, ElementType::U64) => {
                (ArithmeticOperation::MultiplyWide(I::TYPE), I::TYPE, self.operand)
            }
            (ElementType::U32 | ElementType::I32, _) | (ElementType::U64 | ElementType::I64, ElementType::U64) => {
                (ArithmeticOperation::Multiply(I::TYPE, None), I::TYPE, self.operand)
            }
            _ => {
                let operation = ConversionOperation::Convert { from: I::TYPE, to: address, rounding: None };
                let index = self.kernel.record_register(Operation::Conversion(operation), vec![self.operand]);
                (ArithmeticOperation::Multiply(address, None), address, Operand::Register(index))
            }
        };

        let size = Operand::Constant { r#type, bits: u64::from(T::TYPE.size_bytes()) };
        pointer.offset_register(self.kernel.record_register(Operation::Arithmetic(operation), vec![index, size]))
    }
}

/// Type-erased device value that [`Carried`] implementations pass through without inspecting it.
#[derive(Copy, Clone, Debug)]
pub struct AnyValue<'k> {
    /// Register or immediate that holds the value.
    operand: Operand,

    /// Class of a register that can hold the value.
    class: RegisterClass,

    /// Trace that owns the value.
    brand: PhantomData<Cell<&'k ()>>,
}

impl AnyValue<'_> {
    /// Wraps an operand that belongs into a register of `class`.
    pub(super) fn new(operand: Operand, class: RegisterClass) -> Self {
        Self { operand, class, brand: PhantomData }
    }

    /// Returns the register or immediate that holds the value.
    pub(super) fn operand(self) -> Operand {
        self.operand
    }

    /// Returns the class of a register that can hold the value.
    pub(super) fn class(self) -> RegisterClass {
        self.class
    }
}

/// State that a device loop carries between iterations or that the two sides of a device branch produce.
///
/// Values, predicates, pointers, tuples and arrays implement this trait. Implement it for a structure by mapping each
/// field in a fixed order and copying fields that are known while tracing. Nothing checks the copied fields, so they
/// must be equal in all states of the same loop or branch.
///
/// ```
/// # use ryft_cuda::kernels::ptx::{AnyValue, Carried, Value};
///
/// /// Running maximum and sum of a row.
/// struct RowStatistics<'k> {
///     maximum: Value<'k, f32>,
///     sum: Value<'k, f32>,
/// }
///
/// impl<'k> Carried<'k> for RowStatistics<'k> {
///     fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
///         Self { maximum: self.maximum.map_values(map), sum: self.sum.map_values(map) }
///     }
/// }
/// ```
///
/// A state belongs to one trace. This example does not compile because `value` belongs to the outer trace:
///
/// ```compile_fail
/// # use ryft_cuda::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};
/// # fn main() -> Result<(), Error> {
/// # let (signature, layout) = (KernelSignature::new("test"), WarpLayout::uniform(1));
/// Program::trace(&signature, &layout, |outer| {
///     let value = outer.value(1u32);
///     Program::trace(&signature, &layout, |inner| {
///         inner.when_else(inner.elect(), || value, || value);
///         Ok(())
///     })?;
///     Ok(())
/// })?;
/// # Ok(())
/// # }
/// ```
pub trait Carried<'k>: Sized {
    /// Replaces each device value with the result of `map`, visiting them in the same order in every call.
    #[track_caller]
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self;
}

impl<'k, T: Element> Carried<'k> for Value<'k, T> {
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        Self { operand: replace(self.kernel, self.operand, T::TYPE.register_class(), map), ..self }
    }
}

impl<'k> Carried<'k> for Predicate<'k> {
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        let operand = match replace(self.kernel, self.operand, RegisterClass::Predicate, map) {
            Operand::Register(register) => Operand::Predicate { register, negated: false },
            operand => operand,
        };

        Self { operand, ..self }
    }
}

// A carried pointer is one register. It always claims exactly the alignment of its element type because later
// iterations can move it by any number of elements, and the two sides of a branch can know different alignments.
impl<'k, S: Space, T: Element> Carried<'k> for Pointer<'k, S, T> {
    #[track_caller]
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        let alignment = T::TYPE.size_bytes();
        if self.alignment < alignment {
            let message = format!(
                "a pointer in the state of a loop or branch needs an address that is a multiple of {} bytes, but \
                 only {} is known",
                alignment, self.alignment,
            );

            self.kernel.fail("pointer", message);
        }

        let address = self.address();
        let operand = replace(self.kernel, Operand::Register(address), address.class(), map);
        let register = operand.register().unwrap_or(address);
        Self::from_register(self.kernel, register, alignment)
    }
}

impl<'k, S: Carried<'k>, const N: usize> Carried<'k> for [S; N] {
    #[track_caller]
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        // A closure would hide the line of the author from the checks of a pointer.
        let mut states = Vec::with_capacity(N);
        for state in self {
            states.push(state.map_values(map));
        }

        states.try_into().unwrap_or_else(|_| unreachable!("the array has {N} states"))
    }
}

/// Implements [`Carried`] for tuples up to the number of given names.
macro_rules! impl_carried_tuple {
    // The empty tuple carries nothing.
    () => {
        impl<'k> Carried<'k> for () {
            fn map_values(self, _map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {}
        }
    };

    // A tuple of all names, followed by the shorter tuples.
    ($first:ident $(, $rest:ident)*) => {
        impl<'k, $first: Carried<'k> $(, $rest: Carried<'k>)*> Carried<'k> for ($first, $($rest,)*) {
            #[allow(non_snake_case)]
            #[track_caller]
            fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
                let ($first, $($rest,)*) = self;
                ($first.map_values(map), $($rest.map_values(map),)*)
            }
        }

        impl_carried_tuple!($($rest),*);
    };
}

impl_carried_tuple!(S1, S2, S3, S4, S5, S6, S7, S8);

/// Returns the operand with which `map` replaces the value in `operand`, which belongs into a register of `class`.
#[track_caller]
fn replace<'k>(
    kernel: KernelBuilder<'k>,
    operand: Operand,
    class: RegisterClass,
    map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>,
) -> Operand {
    let value = map(AnyValue::new(operand, class));
    if value.class() != class {
        let message = format!("a `{}` value cannot replace a `{}` value", value.class().name(), class.name());
        kernel.fail("map_values", message);
        return operand;
    }

    value.operand()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{instructions, trace_error};
    use crate::kernels::ptx::types::{BF16, Pair};

    use super::*;

    #[test]
    fn test_value_reinterpret() {
        let ptx = instructions(|k, data, sink| {
            let value = data.load();
            sink.keep((
                value.reinterpret::<f32>() + 1.0,
                k.value(1f32).reinterpret::<u32>(),
                value.reinterpret::<Pair<BF16>>(),
            ));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                add.f32 %r2, %r1, 0f3f800000;
            "},
        );

        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.load().reinterpret::<f64>())),
            ("reinterpret".to_string(), "cannot reinterpret `u32` as `f64` because their sizes differ".to_string(),),
        );
    }

    #[test]
    fn test_coordinate() {
        /// Limits a coordinate to the range from 2 to 5 and replaces it with 9 at or behind `bound`.
        fn limit<I: Coordinate>(coordinate: I, bound: I) -> I {
            coordinate.select_below(bound, coordinate.maximum(2).minimum(5), 9)
        }

        assert_eq!([0, 3, 6, 7, 8].map(|coordinate| limit(coordinate, 7)), [2, 3, 5, 9, 9]);
        assert_eq!(
            instructions(|_, data, sink| sink.keep(limit(data.load(), data.offset(1).load()))),
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                ld.global.b32 %r2, [%rd2+4];
                max.u32 %r3, %r1, 2;
                min.u32 %r4, %r3, 5;
                setp.lt.u32 %p1, %r1, %r2;
                selp.b32 %r5, %r4, 9, %p1;
            "},
        );
    }

    #[test]
    fn test_predicate_not() {
        let ptx = instructions(|k, data, _| {
            let predicate = data.load().equal(0);
            k.when(!predicate, || data.store(1));
            k.when(!!predicate, || data.store(2));
            k.when(!k.predicate(true), || data.store(3));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                ld.global.b32 %r1, [%rd1];
                setp.eq.u32 %p1, %r1, 0;
                @!%p1 st.global.b32 [%rd1], 1;
                @%p1 st.global.b32 [%rd1], 2;
            "},
        );
    }

    #[test]
    fn test_pointer_offset() {
        let ptx = instructions(|k, data, sink| {
            let index = data.load();
            let signed = index.reinterpret::<i32>();

            // Constants accumulate in the memory operand, and equal indices share the address computation.
            sink.keep((data.offset(index).load(), data.offset(4).offset(index).offset(-1i64).load()));
            sink.keep((data.offset(signed).load(), data.offset(index.convert::<u64>()).load()));
            sink.keep((data.offset(k.value(-2i32)).load(), data.offset(index.convert::<u16>()).load()));
            sink.keep((
                k.shared::<u32>(8, 16).offset(2).offset(index).load(),
                k.local::<u32>(8, 16).offset(index).load(),
            ));
        });
        assert_eq!(
            ptx,
            indoc! {"
                .local .align 16 .b8 ryft_local[32];
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                mul.wide.u32 %rd3, %r1, 4;
                add.u64 %rd4, %rd2, %rd3;
                ld.global.b32 %r2, [%rd4];
                ld.global.b32 %r3, [%rd4+12];
                mul.wide.s32 %rd5, %r1, 4;
                add.u64 %rd6, %rd2, %rd5;
                ld.global.b32 %r4, [%rd6];
                cvt.u64.u32 %rd7, %r1;
                mul.lo.u64 %rd8, %rd7, 4;
                add.u64 %rd9, %rd2, %rd8;
                ld.global.b32 %r5, [%rd9];
                ld.global.b32 %r6, [%rd2+-8];
                cvt.u16.u32 %rs1, %r1;
                cvt.u64.u16 %rd10, %rs1;
                mul.lo.u64 %rd11, %rd10, 4;
                add.u64 %rd12, %rd2, %rd11;
                ld.global.b32 %r7, [%rd12];
                mul.lo.u32 %r8, %r1, 4;
                mov.b32 %r9, ryft_shared;
                add.u32 %r10, %r9, %r8;
                ld.shared.b32 %r11, [%r10+8];
                mov.b32 %r12, ryft_local;
                add.u32 %r13, %r12, %r8;
                ld.local.b32 %r14, [%r13];
            "},
        );
    }

    #[test]
    fn test_pointer_offset_range() {
        let error = |count: i64| trace_error(|_, data, sink| sink.keep(data.offset(count)));
        for count in [i64::MAX, i64::MIN, 1 << 60] {
            let message = format!("an offset of {count} elements exceeds the range of an address");
            assert_eq!(error(count), ("offset".to_string(), message));
        }

        // Each of the offsets is valid, but their sum is not.
        assert_eq!(
            trace_error(|k, data, sink| {
                sink.keep(data.offset((1i64 << 60) - 1).offset(k.value(1u32)));
            }),
            ("offset".to_string(), "an offset of 1 elements exceeds the range of an address".to_string()),
        );
    }

    #[test]
    fn test_pointer_alignment() {
        instructions(|k, data, _| {
            assert_eq!(data.alignment(), 32);
            assert_eq!(data.offset(2).alignment(), 8);
            assert_eq!(data.offset(8).alignment(), 32);
            assert_eq!(data.offset(data.load()).alignment(), 4);
            assert_eq!(data.offset(data.load()).assume_aligned(16).alignment(), 16);
            assert_eq!(k.shared::<u32>(4, 64).cast::<BF16>().offset(1).alignment(), 2);

            // An index keeps the powers of two of its constant factors and terms.
            let index = data.load();
            assert_eq!(data.offset(index * 4).alignment(), 16);
            assert_eq!(data.offset(index * 12).alignment(), 16);
            assert_eq!(data.offset(index * 4096).alignment(), 32);
            assert_eq!(data.offset(index << 2).alignment(), 16);
            assert_eq!(data.offset(index << index).alignment(), 4);
            assert_eq!(data.offset((index * 2) * (index * 2)).alignment(), 16);
            assert_eq!(data.offset(index * 8 + index * 2).alignment(), 8);
            assert_eq!(data.offset(index * 8 - 4).alignment(), 16);
            assert_eq!(data.offset((index * 4).minimum(8)).alignment(), 16);
            assert_eq!(data.offset((index * 4).maximum(6)).alignment(), 8);
            assert_eq!(data.offset(index.mul_add(k.value(4), k.value(8))).alignment(), 16);
            assert_eq!(data.offset(index * 4 / 2).alignment(), 4);
            assert_eq!(data.offset(index.reinterpret::<i32>() * -4).alignment(), 16);
            assert_eq!(k.shared::<u32>(64, 64).offset(index * 4).alignment(), 16);

            // The encoding of a floating-point product says nothing about the integer with the same bits.
            let product = (index.reinterpret::<f32>() * 2.0).reinterpret::<u32>();
            assert_eq!(data.offset(product).alignment(), 4);

            // The body of a loop does not know the state of later iterations.
            k.repeat(index * 4, |iteration, index| {
                assert_eq!(data.offset(index).alignment(), 4);
                iteration.exit(index);
                index
            });
        });
        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.assume_aligned(12))),
            ("assume_aligned".to_string(), "the alignment 12 is not a power of two".to_string()),
        );
    }

    #[test]
    fn test_pointer_memory() {
        assert_eq!(
            trace_error(|k, _, sink| {
                k.shared::<u32>(4, 16);
                sink.keep(k.shared::<u32>(4, 16).offset(4).load());
            }),
            (
                "ld.shared.b32".to_string(),
                "the access to bytes 16..20 is outside the allocation of 16 bytes".to_string()
            ),
        );
        assert_eq!(
            trace_error(|k, _, sink| sink.keep(k.shared::<u32>(4, 16).offset(-1).load())).1,
            "the access to bytes -4..0 is outside the allocation of 16 bytes",
        );
        assert_eq!(
            trace_error(|_, data, sink| sink.keep(data.cast::<BF16>().offset(1).cast::<u32>().load())),
            (
                "ld.global.b32".to_string(),
                "the access needs an address that is a multiple of 4 bytes, but only 2 is known".to_string(),
            ),
        );
    }

    #[test]
    fn test_carried_map_values() {
        let ptx = instructions(|k, _, sink| {
            // A pointer becomes one register, including its constant offset.
            let shared = k.shared::<u32>(8, 16).offset(1);
            let (pointer, _) = k.repeat((shared, k.predicate(false)), |iteration, (pointer, done)| {
                iteration.exit_when(done, (pointer, done));
                (pointer.offset(1), pointer.load().equal(0))
            });
            sink.keep([pointer.load()]);
        });
        assert_eq!(
            ptx,
            indoc! {"
                mov.b32 %r1, ryft_shared;
                add.u32 %r2, %r1, 4;
                mov.b32 %r3, %r2;
                mov.pred %p1, 0;
                $L1:
                .pragma \"nounroll\";
                mov.b32 %r4, %r3;
                mov.pred %p2, %p1;
                @%p1 bra.uni $L2;
                ld.shared.b32 %r5, [%r3];
                setp.eq.u32 %p3, %r5, 0;
                add.u32 %r6, %r3, 4;
                mov.b32 %r3, %r6;
                mov.pred %p1, %p3;
                bra.uni $L1;
                $L2:
                ld.shared.b32 %r7, [%r4];
            "},
        );

        // A replacement has to fit into the register of the value.
        assert_eq!(
            trace_error(|k, _, _| {
                k.value(0u32).map_values(&mut |_| AnyValue::new(k.value(0u64).operand(), RegisterClass::Bits64));
            }),
            ("map_values".to_string(), "a `b64` value cannot replace a `b32` value".to_string()),
        );
    }
}
