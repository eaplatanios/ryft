//! Operations that move and count the bits of integer values. Each operation is defined by an [`Operation`] type
//! together with a value capability trait whose functions apply it to eager [`Array`]s and traced values alike, so the
//! same code executes immediately or records into a program depending on the value it runs on:
//!
//!   - [`Shift`] shifts the bits of one value by the amounts in another value, broadcasting them to a common shape.
//!     A [`ShiftKind`] selects the direction and how the vacated bits are filled. [`Shift`] additionally provides one
//!     named function per kind (e.g., [`shift_left`](Shift::shift_left)), and [`shift_right`](Shift::shift_right)
//!     selects the kind that preserves the sign of the element type, as `>>` does in Rust.
//!   - [`CountLeadingZeros`] counts the zero bits above the most significant set bit of each element.
//!
//! Both operations accept only signed and unsigned integers, including sub-byte integers, whose
//! [`bit_width`](DataType::bit_width) low bits are the only ones involved. Booleans are rejected. The logical and
//! bitwise counterparts of these operations are described in the documentation of [`And`](crate::And) and its siblings.
//!
//! # Shift Amounts
//!
//! The shifted value and the amounts must have the same data type, and the amounts are never reduced modulo the bit
//! width. An amount that is negative or at least the bit width shifts every bit out. A left shift and a logical right
//! shift then return zero, and an arithmetic right shift returns the sign fill (i.e., `0` for a non-negative value and
//! `-1` for a negative value). This matches XLA and therefore also
//! [`jax.lax.shift_left`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.shift_left.html) and its siblings. The
//! specification of StableHLO's [`shift_left`](https://openxla.org/stablehlo/spec#shift_left) does not define the
//! result for such amounts. Rust differs, because its shift operators on integer primitives panic or wrap the amount.
//!
//! # Differentiation
//!
//! Neither operation is differentiable. Their derivatives are structural zeros, and they cannot be transposed.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, CountLeadingZeros, ProgramError, Shift};
//! # fn main() -> Result<(), ProgramError> {
//! let input = Array::vector(vec![-8i8, 1, 64])?;
//! let amount = Array::scalar(2i8)?;
//! assert_eq!(input.shift_left(&amount)?, Array::vector(vec![-32i8, 4, 0])?);
//! assert_eq!(input.shift_right_logical(&amount)?, Array::vector(vec![62i8, 0, 16])?);
//! assert_eq!(input.shift_right_arithmetic(&amount)?, Array::vector(vec![-2i8, 0, 16])?);
//! assert_eq!(input.count_leading_zeros()?, Array::vector(vec![0i8, 7, 1])?);
//! # Ok(())
//! # }
//! ```

use std::fmt::Display;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::{Array, ArrayElement, ArrayIrType, ArrayType, DataType, i1, i2, i4, u1, u2, u4};
use crate::contexts::{Context, Domain};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{
    check_count, check_types, define_elementwise_capability, define_elementwise_operation,
    dispatch_on_array_element_type, impl_array_elementwise_operation, impl_differentiable_elementwise_operation,
    impl_parameterwise_operator, impl_tracer_operator,
};
use crate::operations::collectives::parallel_vary::ManualVariationAlignment;
use crate::operations::logical::infer_binary_logical_data_types;
use crate::operations::manipulation::conversions::ElementType;
use crate::operations::{Capability, ElementwiseOperation};
use crate::parameters::{Parameter, Parameterized, Parameterwise};
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::operations::OperationFormatter;
use crate::programs::{Operation, ProgramError, RegionInterface, Type, TypeError, Typed, Value, ValueDomainDispatch};

/// Direction of a [`ShiftOperation`] together with the values of the bits that it vacates. Refer to the
/// [module documentation](self#shift-amounts) for amounts that are negative or at least the bit width.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShiftKind {
    /// Shifts toward the most significant bit and fills the vacated bits with zeros.
    Left,

    /// Shifts toward the least significant bit and fills the vacated bits with zeros, including for signed values.
    RightLogical,

    /// Shifts toward the least significant bit and fills the vacated bits with copies of the most significant bit,
    /// including for unsigned values.
    RightArithmetic,
}

impl ShiftKind {
    /// Returns the kind of right shift that Rust's `>>` operator performs for elements of type `data_type`. This is
    /// [`RightLogical`](Self::RightLogical) for unsigned integers and [`RightArithmetic`](Self::RightArithmetic) for
    /// every other data type.
    #[inline]
    pub fn right(data_type: DataType) -> Self {
        if data_type.is_unsigned() { Self::RightLogical } else { Self::RightArithmetic }
    }

    /// Returns the canonical name of this [`ShiftKind`], which is used when rendering programs.
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::RightLogical => "right_logical",
            Self::RightArithmetic => "right_arithmetic",
        }
    }
}

impl Display for ShiftKind {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Canonical operation name for [`ShiftOperation`]. The operation's [`ShiftKind`] is rendered as its `kind` attribute.
pub const SHIFT_OPERATION_NAME: &str = "shift";

/// [`Operation`] that shifts the bits of its left-hand side input elementwise by the amounts in its right-hand side
/// input, broadcasting their shapes. Only integer inputs are supported, and both inputs must have the same data type,
/// which is also the data type of the output. Unreduced partial sums and mismatched reduced-axis markers are rejected.
/// Refer to [`Shift`] for the corresponding value-level semantics.
#[derive(Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent, bound = "")]
pub struct ShiftOperation<T: Type> {
    /// [`ShiftKind`] used by this [`ShiftOperation`].
    kind: ShiftKind,

    /// [`PhantomData`] marker tying this [`Operation`] to the [`Type`] universe in which it is valid.
    #[serde(skip)]
    marker: PhantomData<T>,
}

impl<T: Type> ShiftOperation<T> {
    /// Creates a new [`ShiftOperation`] with the provided [`ShiftKind`].
    #[inline]
    pub fn new(kind: ShiftKind) -> Self {
        Self { kind, marker: PhantomData }
    }

    /// Returns the [`ShiftKind`] used by this [`ShiftOperation`].
    #[inline]
    pub fn kind(&self) -> ShiftKind {
        self.kind
    }

    /// Renders this [`ShiftOperation`] independently of its type universe.
    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, SHIFT_OPERATION_NAME)?
            .bracketed(|operation| operation.field("kind", self.kind))
    }
}

impl<T: Type> Copy for ShiftOperation<T> {}

impl<T: Type> Clone for ShiftOperation<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Type> Display for ShiftOperation<T> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for ShiftOperation<DataType> {
    type Type = DataType;

    #[inline]
    fn name(&self) -> &'static str {
        SHIFT_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[DataType],
        region_interfaces: &[RegionInterface<DataType>],
    ) -> Result<Vec<DataType>, TypeError> {
        check_count!("input", input_types, 2, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        check_types!(@integer, SHIFT_OPERATION_NAME, input_types);
        infer_binary_logical_data_types(SHIFT_OPERATION_NAME, input_types)
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.render(formatter, indentation)
    }
}

impl Operation for ShiftOperation<ArrayType> {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        SHIFT_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("region", region_interfaces, 0, TypeError);
        ElementwiseOperation::infer_output_types(self, input_types)
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.render(formatter, indentation)
    }
}

impl ElementwiseOperation for ShiftOperation<ArrayType> {
    #[inline]
    fn input_count(&self) -> usize {
        2
    }

    fn infer_output_types(&self, input_types: &[ArrayType]) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 2, TypeError);
        ShiftOperation::<DataType>::new(self.kind)
            .infer_output_types(&[input_types[0].data_type(), input_types[1].data_type()], &[])?;
        check_types!(@no_unreduced, SHIFT_OPERATION_NAME, input_types);
        check_types!(@same_reduced_axes, SHIFT_OPERATION_NAME, input_types);
        Ok(vec![self.infer_elementwise_broadcast_type(input_types)?])
    }
}

impl<D: Domain<Value: Shift>> InterpretableOperation<D> for ShiftOperation<D::Type>
where
    ShiftOperation<D::Type>: Operation<Type = D::Type>,
{
    #[inline]
    fn interpret<I: InterpretationDriver<D>>(
        &self,
        _context: &D,
        _driver: &I,
        inputs: &[D::Value],
    ) -> Result<Vec<D::Value>, ProgramError> {
        check_count!("input", inputs, 2, ProgramError);
        Ok(vec![inputs[0].shift(&inputs[1], self.kind)?])
    }
}

impl<C> PartiallyEvaluatableOperation<C> for ShiftOperation<C::Type>
where
    C: Context<Operation: From<ShiftOperation<C::Type>>>,
    ShiftOperation<C::Type>: Operation<Type = C::Type>,
{
}

impl_differentiable_elementwise_operation!(@non_differentiable ShiftOperation);

/// Represents the ability to shift the bits of integer values elementwise. The shifted value and the amounts must have
/// the same integer data type and are broadcast to a common shape. The output has that shape and the data type of the
/// inputs. Array inputs carrying unreduced mesh axes are rejected, and both inputs must carry the same reduced-axis
/// set. Refer to the [module documentation](self#shift-amounts) for amounts that are negative or at least the bit
/// width.
///
/// Concrete arrays and host integers shift immediately. Context-carrying values apply [`ShiftOperation`] through their
/// context, aligning manual variation first. Array values additionally provide [`std::ops::Shl`] and [`std::ops::Shr`]
/// as ergonomic (albeit panicking) sugar for [`shift_left`](Self::shift_left) and [`shift_right`](Self::shift_right).
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`], array IR values implement it for [`ArrayIrType`] through their
/// array members, and host integers implement it in their own universes.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ProgramError, Shift};
/// # fn main() -> Result<(), ProgramError> {
/// // A right shift of an unsigned value fills with zeros while a right shift of a signed value copies the sign.
/// assert_eq!(Array::scalar(0xf0u8)?.shift_right(&Array::scalar(4u8)?)?, Array::scalar(0x0fu8)?);
/// assert_eq!(Array::scalar(-16i8)?.shift_right(&Array::scalar(4i8)?)?, Array::scalar(-1i8)?);
///
/// // Amounts that are negative or at least the bit width shift every bit out.
/// let amounts = Array::vector(vec![8i8, -1])?;
/// assert_eq!(Array::scalar(-16i8)?.shift_left(&amounts)?, Array::vector(vec![0i8, 0])?);
/// assert_eq!(Array::scalar(-16i8)?.shift_right_arithmetic(&amounts)?, Array::vector(vec![-1i8, -1])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Shift<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Shifts the bits of this value by `amount` according to `kind`. Returns an error if the input types are not
    /// integers, if they differ or if they cannot be broadcast together.
    ///
    /// # Parameters
    ///
    ///   - `amount`: Number of bit positions by which to shift each element.
    ///   - `kind`: Direction of the shift and values of the vacated bits.
    fn shift(&self, amount: &Self, kind: ShiftKind) -> Result<Self, ProgramError>;

    /// Shifts the bits of this value right by `amount`, with the broadcasting and type rules of [`Self::shift`]. The
    /// shift is logical for unsigned elements and arithmetic for signed elements, as it is for Rust's `>>` operator.
    fn shift_right(&self, amount: &Self) -> Result<Self, ProgramError>;

    /// Returns [`ShiftKind::Left`] applied to this value, with the broadcasting and type rules of [`Self::shift`].
    #[inline]
    fn shift_left(&self, amount: &Self) -> Result<Self, ProgramError> {
        self.shift(amount, ShiftKind::Left)
    }

    /// Returns [`ShiftKind::RightLogical`] applied to this value, with the broadcasting and type rules of
    /// [`Self::shift`].
    #[inline]
    fn shift_right_logical(&self, amount: &Self) -> Result<Self, ProgramError> {
        self.shift(amount, ShiftKind::RightLogical)
    }

    /// Returns [`ShiftKind::RightArithmetic`] applied to this value, with the broadcasting and type rules of
    /// [`Self::shift`].
    #[inline]
    fn shift_right_arithmetic(&self, amount: &Self) -> Result<Self, ProgramError> {
        self.shift(amount, ShiftKind::RightArithmetic)
    }
}

impl<T: ElementType, V: Value<Type = T, Dispatch = ValueDomainDispatch> + ManualVariationAlignment<T>> Shift<T> for V
where
    ShiftOperation<T>: Operation<Type = T>,
    V::Domain: Context<Type = T, Value = V, Operation: From<ShiftOperation<T>>>,
{
    #[inline]
    fn shift(&self, amount: &Self, kind: ShiftKind) -> Result<Self, ProgramError> {
        let inputs = [self.clone(), amount.clone()];
        let inputs = ManualVariationAlignment::align_manual_variation(&inputs)?;
        Ok(self.domain().bind(ShiftOperation::<T>::new(kind), Vec::new(), &inputs)?.remove(0))
    }

    #[inline]
    fn shift_right(&self, amount: &Self) -> Result<Self, ProgramError> {
        self.shift(amount, ShiftKind::right(self.r#type().element_type()))
    }
}

impl<T, P: Parameter + Shift<T>, S: Parameterized<P>> Shift<T> for Parameterwise<P, S> {
    #[inline]
    fn shift(&self, amount: &Self, kind: ShiftKind) -> Result<Self, ProgramError> {
        self.zip_map(amount, |value, amount| value.shift(amount, kind))
    }

    #[inline]
    fn shift_right(&self, amount: &Self) -> Result<Self, ProgramError> {
        self.zip_map(amount, Shift::shift_right)
    }
}

impl_tracer_operator!(@binary std::ops::Shl, shl, Shift, shift_left);
impl_tracer_operator!(@binary std::ops::Shr, shr, Shift, shift_right);

impl_parameterwise_operator!(@binary Shl, shl);
impl_parameterwise_operator!(@binary Shr, shr);

/// Implements [`Shift`] for one host integer primitive or checked sub-byte integer element.
macro_rules! impl_shift_for_primitive {
    // A sub-byte integer that is aligned with the high bits of a byte shifts exactly like that byte. The bits of the
    // amount form an unsigned value, so that a negative amount is at least the bit width.
    (@sub_byte $type:ty) => {
        impl Shift for $type {
            fn shift(&self, amount: &Self, kind: ShiftKind) -> Result<Self, ProgramError> {
                let padding = 8 - Self::data_type().bit_width();
                let bits = (self.to_bits() << padding).shift(&amount.to_bits(), kind)?;
                Ok(Self::from_bits(bits >> padding).unwrap())
            }

            #[inline]
            fn shift_right(&self, amount: &Self) -> Result<Self, ProgramError> {
                self.shift(amount, ShiftKind::right(Self::data_type()))
            }
        }
    };

    // The signed and unsigned types of the same width select the values of the bits that a right shift vacates.
    ($type:ty, signed = $signed:ty, unsigned = $unsigned:ty, right = $right:ident) => {
        impl Shift for $type {
            fn shift(&self, amount: &Self, kind: ShiftKind) -> Result<Self, ProgramError> {
                // Negative amounts and amounts that exceed `u32` are out of range for every bit width.
                let amount = u32::try_from(*amount).unwrap_or(u32::MAX);
                Ok(match kind {
                    ShiftKind::Left => self.checked_shl(amount).unwrap_or(0),
                    ShiftKind::RightLogical => (*self as $unsigned).checked_shr(amount).unwrap_or(0) as Self,
                    ShiftKind::RightArithmetic => ((*self as $signed) >> amount.min(Self::BITS - 1)) as Self,
                })
            }

            #[inline]
            fn shift_right(&self, amount: &Self) -> Result<Self, ProgramError> {
                self.shift(amount, ShiftKind::$right)
            }
        }
    };
}

impl_shift_for_primitive!(i8, signed = i8, unsigned = u8, right = RightArithmetic);
impl_shift_for_primitive!(i16, signed = i16, unsigned = u16, right = RightArithmetic);
impl_shift_for_primitive!(i32, signed = i32, unsigned = u32, right = RightArithmetic);
impl_shift_for_primitive!(i64, signed = i64, unsigned = u64, right = RightArithmetic);
impl_shift_for_primitive!(i128, signed = i128, unsigned = u128, right = RightArithmetic);
impl_shift_for_primitive!(isize, signed = isize, unsigned = usize, right = RightArithmetic);
impl_shift_for_primitive!(u8, signed = i8, unsigned = u8, right = RightLogical);
impl_shift_for_primitive!(u16, signed = i16, unsigned = u16, right = RightLogical);
impl_shift_for_primitive!(u32, signed = i32, unsigned = u32, right = RightLogical);
impl_shift_for_primitive!(u64, signed = i64, unsigned = u64, right = RightLogical);
impl_shift_for_primitive!(u128, signed = i128, unsigned = u128, right = RightLogical);
impl_shift_for_primitive!(usize, signed = isize, unsigned = usize, right = RightLogical);
impl_shift_for_primitive!(@sub_byte i1);
impl_shift_for_primitive!(@sub_byte i2);
impl_shift_for_primitive!(@sub_byte i4);
impl_shift_for_primitive!(@sub_byte u1);
impl_shift_for_primitive!(@sub_byte u2);
impl_shift_for_primitive!(@sub_byte u4);

impl Shift for Array {
    fn shift(&self, amount: &Self, kind: ShiftKind) -> Result<Self, ProgramError> {
        let input_types = [self.r#type().into_owned(), amount.r#type().into_owned()];
        let output_type = ElementwiseOperation::infer_output_types(&ShiftOperation::new(kind), &input_types)?.remove(0);
        dispatch_on_array_element_type!(@integer output_type.data_type(), |Element| {
            self.map_element_pairs::<Element, Element>(amount, output_type, |value, amount| value.shift(&amount, kind))
        })
    }

    #[inline]
    fn shift_right(&self, amount: &Self) -> Result<Self, ProgramError> {
        self.shift(amount, ShiftKind::right(self.r#type().data_type()))
    }
}

impl std::ops::Shl for Array {
    type Output = Self;

    #[inline]
    #[track_caller]
    fn shl(self, amount: Self) -> Self::Output {
        match self.shift_left(&amount) {
            Ok(output) => output,
            Err(error) => panic!("{error}"),
        }
    }
}

impl std::ops::Shr for Array {
    type Output = Self;

    #[inline]
    #[track_caller]
    fn shr(self, amount: Self) -> Self::Output {
        match self.shift_right(&amount) {
            Ok(output) => output,
            Err(error) => panic!("{error}"),
        }
    }
}

/// Canonical operation name for [`CountLeadingZerosOperation`].
pub const COUNT_LEADING_ZEROS_OPERATION_NAME: &str = "count_leading_zeros";

define_elementwise_operation!(
    @unary
    /// [`Operation`] that counts the zero bits above the most significant set bit of each element while preserving the
    /// array metadata. Only integer inputs are supported, and inputs that still carry partial sums are rejected. Refer
    /// to [`CountLeadingZeros`] for the corresponding value-level semantics.
    CountLeadingZerosOperation,
    COUNT_LEADING_ZEROS_OPERATION_NAME,
    CountLeadingZeros,
    count_leading_zeros,
    check_data_types = [@integer],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation!(@non_differentiable CountLeadingZerosOperation);

define_elementwise_capability!(
    @unary
    /// Represents the ability to count the leading zero bits of integer values elementwise. Concrete arrays and host
    /// integers count immediately while context-carrying values apply [`CountLeadingZerosOperation`] through their
    /// context. The output has the input type, as it does for StableHLO's
    /// [`count_leading_zeros`](https://openxla.org/stablehlo/spec#count_leading_zeros).
    ///
    /// The count for zero is the bit width of the element type, and the count for a negative value is zero. One-bit and
    /// two-bit signed integers cannot represent their own bit width, so the count for zero wraps to `-1` for
    /// [`I1`](DataType::I1) and to `-2` for [`I2`](DataType::I2).
    CountLeadingZeros,
    /// Counts the zero bits above the most significant set bit of each element, preserving the input type. Returns an
    /// error if the input type or its metadata is unsupported.
    count_leading_zeros,
    CountLeadingZerosOperation,
);

/// Implements [`CountLeadingZeros`] for one host integer primitive or checked sub-byte integer element.
macro_rules! impl_count_leading_zeros_for_primitive {
    // The unused high bits of the storage byte of a sub-byte integer are zeros that do not belong to its value.
    (@sub_byte $type:ty) => {
        impl CountLeadingZeros for $type {
            #[inline]
            fn count_leading_zeros(&self) -> Result<Self, ProgramError> {
                let padding = 8 - Self::data_type().bit_width();
                Ok(Self::from_bits(self.to_bits().leading_zeros() as u8 - padding as u8).unwrap())
            }
        }
    };

    ($type:ty) => {
        impl CountLeadingZeros for $type {
            #[inline]
            fn count_leading_zeros(&self) -> Result<Self, ProgramError> {
                Ok(self.leading_zeros() as Self)
            }
        }
    };
}

impl_count_leading_zeros_for_primitive!(i8);
impl_count_leading_zeros_for_primitive!(i16);
impl_count_leading_zeros_for_primitive!(i32);
impl_count_leading_zeros_for_primitive!(i64);
impl_count_leading_zeros_for_primitive!(i128);
impl_count_leading_zeros_for_primitive!(isize);
impl_count_leading_zeros_for_primitive!(u8);
impl_count_leading_zeros_for_primitive!(u16);
impl_count_leading_zeros_for_primitive!(u32);
impl_count_leading_zeros_for_primitive!(u64);
impl_count_leading_zeros_for_primitive!(u128);
impl_count_leading_zeros_for_primitive!(usize);
impl_count_leading_zeros_for_primitive!(@sub_byte i1);
impl_count_leading_zeros_for_primitive!(@sub_byte i2);
impl_count_leading_zeros_for_primitive!(@sub_byte i4);
impl_count_leading_zeros_for_primitive!(@sub_byte u1);
impl_count_leading_zeros_for_primitive!(@sub_byte u2);
impl_count_leading_zeros_for_primitive!(@sub_byte u4);

impl_array_elementwise_operation!(
    @unary
    CountLeadingZeros,
    count_leading_zeros,
    operation = COUNT_LEADING_ZEROS_OPERATION_NAME,
    inputs = @integer,
    checks = [@no_unreduced],
    |input| CountLeadingZeros::count_leading_zeros(&input),
);

/// Group of the elementwise bit manipulation capabilities [`Shift`] and [`CountLeadingZeros`]. It is implemented
/// automatically for every type that implements all of its members.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor and is passed to every member,
/// so that homogeneous array values implement this bundle for [`ArrayType`] and array IR values implement it for
/// [`ArrayIrType`], while host integers (e.g., `u32`) implement it in their own universes.
pub trait BitManipulationOperations<T = <Self as Capability>::Universe>:
    Capability + Shift<T> + CountLeadingZeros<T>
{
}

impl<T, V: Shift<T> + CountLeadingZeros<T>> BitManipulationOperations<T> for V {}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayType, DataType, DimensionValue, LogicalMesh,
        MeshAxis, MeshAxisType, Sharding, i1, i2, i4, u1, u4,
    };
    use crate::axes::NamedAxis;
    use crate::contexts::EagerContext;
    use crate::differentiation::{
        DifferentiableOperation, DifferentiationContext, DifferentiationDual, DifferentiationError,
        TransposableOperation, TranspositionContext,
    };
    use crate::interpretation::InterpretableOperation;
    use crate::macros::{check_operation_batching, check_operation_partial_evaluation, check_operation_type_inference};
    use crate::parameters::Parameterwise;
    use crate::partial::PartialValue;
    use crate::programs::{EmptyRegionDriver, MaybeZero};
    use crate::tracing::{Tracer, TracingContext};

    use super::*;

    #[test]
    fn test_shift_kind() {
        for (kind, name) in [
            (ShiftKind::Left, "left"),
            (ShiftKind::RightLogical, "right_logical"),
            (ShiftKind::RightArithmetic, "right_arithmetic"),
        ] {
            assert_eq!(kind.name(), name);
            assert_eq!(kind.to_string(), name);
        }
    }

    #[test]
    fn test_shift_kind_right() {
        assert_eq!(ShiftKind::right(DataType::U1), ShiftKind::RightLogical);
        assert_eq!(ShiftKind::right(DataType::U32), ShiftKind::RightLogical);
        assert_eq!(ShiftKind::right(DataType::I1), ShiftKind::RightArithmetic);
        assert_eq!(ShiftKind::right(DataType::I32), ShiftKind::RightArithmetic);
    }

    #[test]
    fn test_shift() {
        let operation = ShiftOperation::<ArrayType>::new(ShiftKind::Left);
        assert_eq!(operation.kind(), ShiftKind::Left);
        assert_eq!(operation.to_string(), "shift [kind=left]");
        assert_eq!(ShiftOperation::<DataType>::new(ShiftKind::RightLogical).to_string(), "shift [kind=right_logical]");
        assert_eq!(
            ShiftOperation::<ArrayType>::new(ShiftKind::RightArithmetic).to_string(),
            "shift [kind=right_arithmetic]",
        );
    }

    #[test]
    fn test_shift_type_inference() {
        check_operation_type_inference!(
            operation = ShiftOperation::<DataType>::new(ShiftKind::Left),
            cases = [
                {
                    input_types = [DataType::I8, DataType::I8],
                    output_types = [DataType::I8],
                },
                {
                    input_types = [DataType::U4, DataType::U4],
                    output_types = [DataType::U4],
                },
                {
                    input_types = [DataType::I32, DataType::U32],
                    error = format!(
                        "`{SHIFT_OPERATION_NAME}` requires inputs of the same data type but got `i32` and `u32`",
                    ),
                },
                {
                    input_types = [DataType::Boolean, DataType::Boolean],
                    error = format!("`{SHIFT_OPERATION_NAME}` does not support input data type `bool`"),
                },
                {
                    input_types = [DataType::I32, DataType::F32],
                    error = format!("`{SHIFT_OPERATION_NAME}` does not support input data type `f32`"),
                },
                {
                    input_types = [DataType::I32],
                    error = "expected 2 inputs but got 1",
                },
            ],
        );

        // Arrays apply the same data type rules and broadcast their shapes.
        check_operation_type_inference!(
            operation = ShiftOperation::<ArrayType>::new(ShiftKind::RightLogical),
            cases = [
                {
                    input_types = [
                        ArrayType::new_static(DataType::I32, [2, 1]),
                        ArrayType::new_static(DataType::I32, [3]),
                    ],
                    output_types = [ArrayType::new_static(DataType::I32, [2, 3])],
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::I32, [2]),
                        ArrayType::new_static(DataType::I32, [3]),
                    ],
                    error = format!(
                        "`{SHIFT_OPERATION_NAME}` input types are not broadcast-compatible; failed to broadcast shape \
                         `[3]` to shape `[2]`",
                    ),
                },
                {
                    input_types = [ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I64)],
                    error = format!(
                        "`{SHIFT_OPERATION_NAME}` requires inputs of the same data type but got `i32` and `i64`",
                    ),
                },
                {
                    input_types = [ArrayType::scalar(DataType::C64), ArrayType::scalar(DataType::C64)],
                    error = format!("`{SHIFT_OPERATION_NAME}` does not support input data type `c64`"),
                },
            ],
        );

        check_operation_type_inference!(
            @reject @unreduced,
            operation = ShiftOperation::<ArrayType>::new(ShiftKind::Left),
            input_types = [ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)],
        );

        check_operation_type_inference!(
            @reject @mismatched_reduced,
            operation = ShiftOperation::<ArrayType>::new(ShiftKind::Left),
            input_types = [ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)],
        );
    }

    #[test]
    fn test_shift_interpretation() {
        assert_eq!(
            ShiftOperation::<ArrayType>::new(ShiftKind::RightArithmetic).interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::vector(vec![-8i32, 8]).unwrap(), Array::scalar(2i32).unwrap()],
            ),
            Ok(vec![Array::vector(vec![-2i32, 2]).unwrap()]),
        );
    }

    #[test]
    fn test_shift_partial_evaluation() {
        // Check that known inputs fold and unknown inputs residualize.
        check_operation_partial_evaluation!(
            operation = ShiftOperation::new(ShiftKind::Left),
            inputs = [Array::scalar(3u32).unwrap(), Array::scalar(4u32).unwrap()],
            expected = Array::scalar(48u32).unwrap(),
        );
    }

    #[test]
    fn test_shift_batching() {
        // The inputs are not interchangeable, so check each mapped input on its own, both together, and neither.
        check_operation_batching!(
            @exact,
            operation = ShiftOperation::new(ShiftKind::Left),
            axis_size = 2,
            cases = [
                {
                    inputs = [
                        (@mapped(axis = 0), Array::vector(vec![1i32, 3]).unwrap()),
                        (@replicated, Array::scalar(2i32).unwrap()),
                    ],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![4i32, 12]).unwrap())],
                },
                {
                    inputs = [
                        (@replicated, Array::scalar(3i32).unwrap()),
                        (@mapped(axis = 0), Array::vector(vec![1i32, 2]).unwrap()),
                    ],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![6i32, 12]).unwrap())],
                },
                {
                    inputs = [
                        (@mapped(axis = 0), Array::vector(vec![1i32, 3]).unwrap()),
                        (@mapped(axis = 0), Array::vector(vec![4i32, 32]).unwrap()),
                    ],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![16i32, 0]).unwrap())],
                },
                {
                    inputs = [
                        (@replicated, Array::scalar(3i32).unwrap()),
                        (@replicated, Array::scalar(1i32).unwrap()),
                    ],
                    outputs = [(@replicated, Array::scalar(6i32).unwrap())],
                },
            ],
        );
    }

    #[test]
    fn test_shift_differentiation() {
        // Integers have no tangent space, so the tangent is a structural zero.
        let outputs = ShiftOperation::<ArrayType>::new(ShiftKind::Left)
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[
                    DifferentiationDual::new_with_zero_tangent(Array::scalar(3i32).unwrap()).unwrap(),
                    DifferentiationDual::new_with_zero_tangent(Array::scalar(2i32).unwrap()).unwrap(),
                ],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(12i32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::Zero))
        );
    }

    #[test]
    fn test_shift_transposition() {
        // Program transposition elides zero-space integer cotangents, so check the primitive's rejection directly.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        assert!(matches!(
            ShiftOperation::<ArrayType>::new(ShiftKind::Left).transpose(
                &mut TranspositionContext::new(context),
                &EmptyRegionDriver,
                &[
                    PartialValue::Unknown(ArrayType::scalar(DataType::I32)),
                    PartialValue::Unknown(ArrayType::scalar(DataType::I32)),
                ],
                &[MaybeZero::Zero(ArrayType::scalar(DataType::Zero))],
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!("operation `{SHIFT_OPERATION_NAME}` is not transposable"),
        ));
    }

    #[test]
    fn test_shift_for_tracers() {
        // Every function stages one instruction. Only `shift_right` and `>>` depend on the signedness of the elements.
        type ArrayIrContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

        let signed_type = ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2]));
        let unsigned_type = ArrayIrType::Array(ArrayType::scalar(DataType::U8));
        let (_, program) = ArrayIrContext::trace(
            |inputs: Vec<Tracer<ArrayIrContext>>| {
                let signed = inputs[0].shift_left(&inputs[1])?.shift_right_logical(&inputs[1])?;
                let signed = signed.shift_right_arithmetic(&inputs[1])?.shift_right(&inputs[1])?;
                let unsigned = inputs[2].shift_right(&inputs[2])?;
                Ok::<_, ProgramError>(vec![
                    (signed << inputs[1].clone()) >> inputs[1].clone(),
                    unsigned >> inputs[2].clone(),
                ])
            },
            vec![signed_type.clone(), signed_type, unsigned_type],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2], %1:i32[2], %2:u8[] .
                let %3:i32[2] = shift [kind=left] %0 %1
                    %4:i32[2] = shift [kind=right_logical] %3 %1
                    %5:i32[2] = shift [kind=right_arithmetic] %4 %1
                    %6:i32[2] = shift [kind=right_arithmetic] %5 %1
                    %7:u8[] = shift [kind=right_logical] %2 %2
                    %8:i32[2] = shift [kind=left] %6 %1
                    %9:i32[2] = shift [kind=right_arithmetic] %8 %1
                    %10:u8[] = shift [kind=right_logical] %7 %2
                in (%9, %10)"
            },
        );

        // Array IR values shift their array members and have no shift for first-class dimensions.
        let value = ArrayIrValue::Array(Array::scalar(5i32).unwrap());
        let amount = ArrayIrValue::Array(Array::scalar(1i32).unwrap());
        assert_eq!(value.shift_left(&amount), Ok(ArrayIrValue::Array(Array::scalar(10i32).unwrap())));
        assert_eq!(
            value.shift_left(&ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap())),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_shift_for_tracers_manual_variation() {
        // Traced shifts align manual variation before staging by inserting `parallel_vary` on the invariant input.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let invariant = ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh.clone(), 0)).unwrap();
        let varying = ArrayType::scalar(DataType::I32)
            .with_sharding(Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["m"]).unwrap())
            .unwrap();
        let (output, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |(value, amount)| value.shift_left(&amount),
            (invariant, varying.clone()),
            vec![("m".to_string(), NamedAxis::Mesh { axis: 0, size: 2, mesh, checks_manual_variation: true })],
        )
        .unwrap();
        assert_eq!(output, varying);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[][sharding={mesh<['m'=2:manual]>, []}], \
                    %1:i32[][sharding={mesh<['m'=2:manual]>, [], varying_manual={'m'}}] .
                let %2:i32[][sharding={mesh<['m'=2:manual]>, [], varying_manual={'m'}}] = \
                    parallel_vary [axis_name=\"m\"] %0
                    %3:i32[][sharding={mesh<['m'=2:manual]>, [], varying_manual={'m'}}] = shift [kind=left] %2 %1
                in (%3)"
            },
        );
    }

    #[test]
    fn test_shift_for_primitives() {
        // Rust's own shift operators would panic or wrap for amounts that are negative or at least the bit width.
        assert_eq!(3u32.shift_left(&31), Ok(1 << 31));
        assert_eq!(3u32.shift_left(&32), Ok(0));
        assert_eq!((-1i32).shift_right_logical(&1), Ok(i32::MAX));
        assert_eq!((-1i32).shift_right_logical(&-1), Ok(0));
        assert_eq!(i128::MIN.shift_right_arithmetic(&127), Ok(-1));
        assert_eq!(i128::MIN.shift_right_arithmetic(&i128::MIN), Ok(-1));
        assert_eq!(usize::MAX.shift_right_arithmetic(&usize::MAX), Ok(usize::MAX));
        assert_eq!((-16i8).shift_right(&2), Ok(-4));
        assert_eq!(0xf0u8.shift_right(&2), Ok(0x3c));

        // Amounts must not be truncated to the type that Rust uses for them.
        assert_eq!(1u64.shift_left(&(1 << 32)), Ok(0));
        assert_eq!(i64::MIN.shift_right_arithmetic(&(1 << 32)), Ok(-1));

        // Sub-byte integers shift within their own bit width.
        assert_eq!(i1::MIN.shift_right_arithmetic(&i1::MIN), Ok(i1::MIN));
        assert_eq!(i1::MIN.shift_right_logical(&i1::MIN), Ok(i1::MAX));
        assert_eq!(i2::MIN.shift_right_logical(&i2::MAX), Ok(i2::MAX));
        assert_eq!(i2::MIN.shift_right(&i2::MAX), i2::new(-1).map_err(ProgramError::from));
    }

    #[test]
    fn test_shift_for_array() {
        // The amounts are 0, 1, one less than the bit width, the bit width, more than the bit width, and -1.
        let amount = Array::vector(vec![0i8, 1, 7, 8, 9, -1]).unwrap();
        let negative = Array::scalar(0b1001_0011u8 as i8).unwrap();
        assert_eq!(negative.shift_left(&amount), Array::vector(vec![-109i8, 38, -128, 0, 0, 0]));
        assert_eq!(negative.shift_right_logical(&amount), Array::vector(vec![-109i8, 73, 1, 0, 0, 0]));
        assert_eq!(negative.shift_right_arithmetic(&amount), Array::vector(vec![-109i8, -55, -1, -1, -1, -1]));
        assert_eq!(negative.shift_right(&amount), negative.shift_right_arithmetic(&amount));

        let non_negative = Array::scalar(0b0101_0011i8).unwrap();
        assert_eq!(non_negative.shift_left(&amount), Array::vector(vec![83i8, -90, -128, 0, 0, 0]));
        assert_eq!(non_negative.shift_right_logical(&amount), Array::vector(vec![83i8, 41, 0, 0, 0, 0]));
        assert_eq!(non_negative.shift_right_arithmetic(&amount), Array::vector(vec![83i8, 41, 0, 0, 0, 0]));

        // The arithmetic right shift of an unsigned value also copies its most significant bit.
        let amount = Array::vector(vec![0u8, 1, 7, 8, 9, u8::MAX]).unwrap();
        let unsigned = Array::scalar(0b1001_0011u8).unwrap();
        assert_eq!(unsigned.shift_left(&amount), Array::vector(vec![147u8, 38, 128, 0, 0, 0]));
        assert_eq!(unsigned.shift_right_logical(&amount), Array::vector(vec![147u8, 73, 1, 0, 0, 0]));
        assert_eq!(unsigned.shift_right_arithmetic(&amount), Array::vector(vec![147u8, 201, 255, 255, 255, 255]));
        assert_eq!(unsigned.shift_right(&amount), unsigned.shift_right_logical(&amount));

        // Both inputs broadcast.
        let value = Array::from_elements(ArrayType::new_static(DataType::I64, [2, 1]), &[1i64, -3]).unwrap();
        let amount = Array::vector(vec![0i64, 63, 64]).unwrap();
        assert_eq!(
            value.shift_left(&amount),
            Array::from_elements(ArrayType::new_static(DataType::I64, [2, 3]), &[1i64, i64::MIN, 0, -3, i64::MIN, 0]),
        );

        // The `std::ops` sugar delegates to the fallible capability.
        assert_eq!(value.clone() << amount.clone(), value.shift_left(&amount).unwrap());
        assert_eq!(value.clone() >> amount.clone(), value.shift_right_arithmetic(&amount).unwrap());

        assert_eq!(
            value.shift_left(&Array::scalar(1i32).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{SHIFT_OPERATION_NAME}` requires inputs of the same data type but got `i64` and `i32`",
            )))),
        );
    }

    #[test]
    fn test_shift_for_array_with_sub_byte_elements() {
        let amount = Array::vector([0, 1, 3, 4, 5, -1].map(|value| i4::new(value).unwrap()).to_vec()).unwrap();
        let signed = Array::scalar(i4::new(-7).unwrap()).unwrap();
        let expected = |values: [i8; 6]| Array::vector(values.map(|value| i4::new(value).unwrap()).to_vec());
        assert_eq!(signed.shift_left(&amount), expected([-7, 2, -8, 0, 0, 0]));
        assert_eq!(signed.shift_right_logical(&amount), expected([-7, 4, 1, 0, 0, 0]));
        assert_eq!(signed.shift_right_arithmetic(&amount), expected([-7, -4, -1, -1, -1, -1]));

        let amount = Array::vector([0, 1, 3, 4, 5, 15].map(|value| u4::new(value).unwrap()).to_vec()).unwrap();
        let unsigned = Array::scalar(u4::new(9).unwrap()).unwrap();
        let expected = |values: [u8; 6]| Array::vector(values.map(|value| u4::new(value).unwrap()).to_vec());
        assert_eq!(unsigned.shift_left(&amount), expected([9, 2, 8, 0, 0, 0]));
        assert_eq!(unsigned.shift_right_logical(&amount), expected([9, 4, 1, 0, 0, 0]));
        assert_eq!(unsigned.shift_right_arithmetic(&amount), expected([9, 12, 15, 15, 15, 15]));
    }

    #[test]
    fn test_shift_parameterwise() {
        // Structures shift corresponding parameters, or every parameter by a single amount on the right.
        let value = Parameterwise::<u8, _>::from((vec![1u8, 2], 0x80u8));
        let amount = Parameterwise::from((vec![1u8, 8], 7u8));
        assert_eq!(value.shift_left(&amount).map(Parameterwise::into_inner), Ok((vec![2, 0], 0)));
        assert_eq!(value.shift_right(&amount).map(Parameterwise::into_inner), Ok((vec![0, 0], 1)));

        let value = Parameterwise::<Array, _>::from(vec![Array::scalar(-8i32).unwrap(), Array::scalar(3i32).unwrap()]);
        let amount = Array::scalar(1i32).unwrap();
        assert_eq!(
            (value.clone() << amount.clone()).into_inner(),
            vec![Array::scalar(-16i32).unwrap(), Array::scalar(6i32).unwrap()],
        );
        assert_eq!((value >> amount).into_inner(), vec![Array::scalar(-4i32).unwrap(), Array::scalar(1i32).unwrap()]);
    }

    #[test]
    fn test_count_leading_zeros() {
        assert_eq!(CountLeadingZerosOperation::<ArrayType>::new().to_string(), "count_leading_zeros");
    }

    #[test]
    fn test_count_leading_zeros_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = CountLeadingZerosOperation,
            cases = [
                {
                    input_data_types = [DataType::I8],
                    output_data_types = [DataType::I8],
                },
                {
                    input_data_types = [DataType::U4],
                    output_data_types = [DataType::U4],
                },
                {
                    input_data_types = [DataType::Boolean],
                    error = format!("`{COUNT_LEADING_ZEROS_OPERATION_NAME}` does not support input data type `bool`"),
                },
                {
                    input_data_types = [DataType::F32],
                    error = format!("`{COUNT_LEADING_ZEROS_OPERATION_NAME}` does not support input data type `f32`"),
                },
            ],
        );

        check_operation_type_inference!(
            @reject @unreduced,
            operation = CountLeadingZerosOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::I32)],
        );
    }

    #[test]
    fn test_count_leading_zeros_interpretation() {
        assert_eq!(
            CountLeadingZerosOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::vector(vec![0u32, 1]).unwrap()],
            ),
            Ok(vec![Array::vector(vec![32u32, 31]).unwrap()]),
        );
    }

    #[test]
    fn test_count_leading_zeros_partial_evaluation() {
        // Check that known inputs fold and unknown inputs residualize.
        check_operation_partial_evaluation!(
            operation = CountLeadingZerosOperation::new(),
            inputs = [Array::scalar(4i32).unwrap()],
            expected = Array::scalar(29i32).unwrap(),
        );
    }

    #[test]
    fn test_count_leading_zeros_batching() {
        // Check mapped and replicated batching behavior.
        check_operation_batching!(
            @exact,
            operation = CountLeadingZerosOperation::new(),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 0), Array::vector(vec![1u8, 16]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![7u8, 3]).unwrap())],
                },
                {
                    inputs = [(@replicated, Array::scalar(0u8).unwrap())],
                    outputs = [(@replicated, Array::scalar(8u8).unwrap())],
                },
            ],
        );
    }

    #[test]
    fn test_count_leading_zeros_differentiation() {
        // Integers have no tangent space, so the tangent is a structural zero.
        let outputs = CountLeadingZerosOperation::<ArrayType>::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[DifferentiationDual::new_with_zero_tangent(Array::scalar(1i32).unwrap()).unwrap()],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(31i32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::Zero))
        );
    }

    #[test]
    fn test_count_leading_zeros_transposition() {
        // Program transposition elides zero-space integer cotangents, so check the primitive's rejection directly.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        assert!(matches!(
            CountLeadingZerosOperation::<ArrayType>::new().transpose(
                &mut TranspositionContext::new(context),
                &EmptyRegionDriver,
                &[PartialValue::Unknown(ArrayType::scalar(DataType::I32))],
                &[MaybeZero::Zero(ArrayType::scalar(DataType::Zero))],
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!("operation `{COUNT_LEADING_ZEROS_OPERATION_NAME}` is not transposable"),
        ));
    }

    #[test]
    fn test_count_leading_zeros_for_primitives() {
        assert_eq!(0i128.count_leading_zeros(), Ok(128));
        assert_eq!((-1isize).count_leading_zeros(), Ok(0));
        assert_eq!(1u16.count_leading_zeros(), Ok(15));

        // One-bit and two-bit signed integers cannot represent their own bit width, so the count for zero wraps.
        assert_eq!(i1::MAX.count_leading_zeros(), Ok(i1::MIN));
        assert_eq!(i2::new(0).unwrap().count_leading_zeros(), Ok(i2::MIN));
        assert_eq!(i2::MAX.count_leading_zeros(), Ok(i2::MAX));
        assert_eq!(u1::MIN.count_leading_zeros(), Ok(u1::MAX));
    }

    #[test]
    fn test_count_leading_zeros_for_array() {
        assert_eq!(
            Array::vector(vec![0i8, 1, -1, i8::MIN]).unwrap().count_leading_zeros(),
            Array::vector(vec![8i8, 7, 0, 0]),
        );
        assert_eq!(
            Array::vector(vec![0i64, 1, -1, i64::MIN]).unwrap().count_leading_zeros(),
            Array::vector(vec![64i64, 63, 0, 0]),
        );
        assert_eq!(
            Array::vector(vec![0u32, 1, u32::MAX, 1 << 31]).unwrap().count_leading_zeros(),
            Array::vector(vec![32u32, 31, 0, 0]),
        );

        // The count of a sub-byte value excludes the unused bits of its storage byte.
        assert_eq!(
            Array::vector([0, 1, -1, -8].map(|value| i4::new(value).unwrap()).to_vec())
                .unwrap()
                .count_leading_zeros(),
            Array::vector([4, 3, 0, 0].map(|value| i4::new(value).unwrap()).to_vec()),
        );

        assert_eq!(
            Array::scalar(1.0f32).unwrap().count_leading_zeros(),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{COUNT_LEADING_ZEROS_OPERATION_NAME}` does not support input data type `f32`",
            )))),
        );
    }

    #[test]
    fn test_count_leading_zeros_parameterwise() {
        let structure = Parameterwise::<u8, _>::from((vec![0u8, 1], 0x80u8));
        assert_eq!(structure.count_leading_zeros().map(Parameterwise::into_inner), Ok((vec![8, 7], 0)));
    }
}
