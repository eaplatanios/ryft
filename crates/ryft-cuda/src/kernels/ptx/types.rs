//! Element types, address spaces and register classes of device values.
//!
//! A Rust type that implements [`Element`] names the type of a device value, and [`ElementType`] describes the same
//! type at run time. Host numbers of these types become immediate operands. [`F16`] and [`BF16`] hold the bits of
//! their 16-bit encodings, and [`Pair`] names the packed values that one instruction processes together.

use std::fmt::{Display, Formatter};

/// Type of the elements of a device value or a memory allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ElementType {
    /// Unsigned 16-bit integer.
    U16,

    /// Unsigned 32-bit integer.
    U32,

    /// Unsigned 64-bit integer.
    U64,

    /// Signed 32-bit integer.
    I32,

    /// Signed 64-bit integer.
    I64,

    /// IEEE 16-bit floating-point value with 5 exponent bits and 10 mantissa bits.
    F16,

    /// 16-bit floating-point value with 8 exponent bits and 7 mantissa bits.
    BF16,

    /// IEEE 32-bit floating-point value.
    F32,

    /// IEEE 64-bit floating-point value.
    F64,

    /// Two packed `F16` values in one 32-bit register.
    F16Pair,

    /// Two packed `BF16` values in one 32-bit register.
    BF16Pair,

    /// Two packed `F32` values in one 64-bit register.
    F32Pair,
}

impl ElementType {
    /// Returns the size of one element in bytes, which is also its natural alignment.
    pub const fn size_bytes(self) -> u32 {
        match self {
            Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 | Self::F16Pair | Self::BF16Pair => 4,
            Self::U64 | Self::I64 | Self::F64 | Self::F32Pair => 8,
        }
    }

    /// Returns whether this is an integer type.
    pub(super) const fn is_integer(self) -> bool {
        matches!(self, Self::U16 | Self::U32 | Self::U64 | Self::I32 | Self::I64)
    }

    /// Returns whether values of this type consist of one or two 16-bit floating-point numbers.
    pub(super) const fn is_half_precision(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F16Pair | Self::BF16Pair)
    }

    /// Returns whether this is a pair of packed elements.
    pub(super) const fn is_pair(self) -> bool {
        matches!(self, Self::F16Pair | Self::BF16Pair | Self::F32Pair)
    }

    /// Returns the PTX type name without the leading period (e.g., `s32` for [`Self::I32`]).
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I32 => "s32",
            Self::I64 => "s64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16Pair => "f16x2",
            Self::BF16Pair => "bf16x2",
            Self::F32Pair => "f32x2",
        }
    }

    /// Returns the class of the registers that hold one element.
    pub(super) const fn register_class(self) -> RegisterClass {
        match self.size_bytes() {
            2 => RegisterClass::Bits16,
            4 => RegisterClass::Bits32,
            _ => RegisterClass::Bits64,
        }
    }
}

impl Display for ElementType {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Class of a virtual register. PTX registers of a class hold any element type of that size.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum RegisterClass {
    /// Boolean flag that guards instructions.
    Predicate,

    /// 16 bits.
    Bits16,

    /// 32 bits.
    Bits32,

    /// 64 bits.
    Bits64,

    /// 128 bits, which only a few instructions read or write as a whole.
    Bits128,
}

impl RegisterClass {
    /// All classes in the order in which the emitter declares them.
    pub(super) const ALL: [Self; 5] = [Self::Predicate, Self::Bits16, Self::Bits32, Self::Bits64, Self::Bits128];

    /// Returns the PTX type name of the class without the leading period.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Predicate => "pred",
            Self::Bits16 => "b16",
            Self::Bits32 => "b32",
            Self::Bits64 => "b64",
            Self::Bits128 => "b128",
        }
    }

    /// Returns the prefix of the emitted register names, including the leading percent sign.
    pub(super) const fn prefix(self) -> &'static str {
        match self {
            Self::Predicate => "%p",
            Self::Bits16 => "%rs",
            Self::Bits32 => "%r",
            Self::Bits64 => "%rd",
            Self::Bits128 => "%rq",
        }
    }
}

/// Rust type whose device values, immediates and allocations a kernel can use. See [`ElementType`] for the encodings.
///
/// This trait is sealed because the instruction families know the encoding of every element type.
pub trait Element: private::Sealed + Copy + 'static {
    /// Run-time description of this type.
    const TYPE: ElementType;

    /// Returns the encoding of this host value in the low bits of a `u64`.
    fn to_bits(self) -> u64;
}

/// Element type that supports addition, subtraction, multiplication and negation, including packed pairs.
pub trait Numeric: Element {}

/// Element type with a total or partial order, which supports comparisons, minimum and maximum.
pub trait Ordered: Numeric {}

/// Integer element type, which supports bit manipulation, shifts and division with remainder.
pub trait Integer: Ordered {}

/// Floating-point element type, including packed pairs, which supports fused multiplication and addition with an
/// explicit [`Rounding`].
pub trait Float: Numeric {}

/// Half precision element type whose products accumulate directly into `f32`.
pub trait HalfPrecision: Float + Ordered {}

/// `F16` value in its 16-bit encoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct F16(u16);

impl F16 {
    /// Creates a value from its encoding (e.g., `0x3c00` for one).
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
}

/// `BF16` value in its 16-bit encoding, which consists of the upper half of the bits of an `f32`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BF16(u16);

impl BF16 {
    /// Creates a value from its encoding (e.g., `0x3f80` for one).
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
}

/// Two packed elements that one instruction processes together. The first element occupies the low bits, so it comes
/// first in memory.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pair<T>([T; 2]);

impl<T> Pair<T> {
    /// Packs two host values.
    pub const fn new(first: T, second: T) -> Self {
        Self([first, second])
    }
}

/// Element type with a packed representation that holds two elements in one register.
pub trait Pairable: Element {}

/// Direction in which an inexact result is rounded.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// To the nearest representable value, with ties to the even one.
    NearestEven,

    /// Toward zero.
    Zero,

    /// Toward negative infinity.
    Down,

    /// Toward positive infinity.
    Up,
}

impl Rounding {
    /// Returns the PTX modifier that rounds a floating-point result.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::NearestEven => "rn",
            Self::Zero => "rz",
            Self::Down => "rm",
            Self::Up => "rp",
        }
    }
}

/// Treatment of subnormal `f32` inputs and results.
///
/// The hardware approximations of exponentials, logarithms and reciprocals flush subnormals. Preserving them costs
/// extra scaling instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Subnormals {
    /// Keep subnormal values.
    Preserve,

    /// Replace subnormal inputs and results with zeros of the same sign.
    Flush,
}

impl Subnormals {
    /// Returns the PTX modifier, including its leading period, or an empty string.
    pub(super) const fn modifier(self) -> &'static str {
        match self {
            Self::Preserve => "",
            Self::Flush => ".ftz",
        }
    }
}

/// Memory that a [`Pointer`](super::Pointer) addresses.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AddressSpace {
    /// Device memory, visible to every block.
    Global,

    /// Shared memory of the block that executes the instruction.
    Shared,

    /// Shared memory of any block in the same cluster.
    ClusterShared,

    /// Private memory of one thread.
    Local,
}

impl AddressSpace {
    /// Returns the PTX name of the space without the leading period.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Shared => "shared",
            Self::ClusterShared => "shared::cluster",
            Self::Local => "local",
        }
    }

    /// Returns the element type of an address in this space. Only device memory needs 64 bits.
    pub(super) const fn address_type(self) -> ElementType {
        match self {
            Self::Global => ElementType::U64,
            Self::Shared | Self::ClusterShared | Self::Local => ElementType::U32,
        }
    }
}

/// Marker type that fixes the [`AddressSpace`] of a pointer at compile time.
pub trait Space: private::Sealed + Copy + 'static {
    /// Address space that the marker names.
    const SPACE: AddressSpace;
}

/// Address space that a kernel can write.
pub trait WritableSpace: Space {}

/// Marker of [`AddressSpace::Global`].
#[derive(Copy, Clone, Debug)]
pub struct Global;

/// Marker of [`AddressSpace::Shared`].
#[derive(Copy, Clone, Debug)]
pub struct Shared;

/// Marker of [`AddressSpace::ClusterShared`].
#[derive(Copy, Clone, Debug)]
pub struct ClusterShared;

/// Marker of [`AddressSpace::Local`].
#[derive(Copy, Clone, Debug)]
pub struct Local;

/// Implements [`Element`] for a Rust type.
macro_rules! impl_element {
    // The conversion receives the host value and returns its encoding.
    ($type:ty, $variant:ident, |$value:ident| $bits:expr) => {
        impl private::Sealed for $type {}

        impl Element for $type {
            const TYPE: ElementType = ElementType::$variant;

            fn to_bits(self) -> u64 {
                let $value = self;
                $bits
            }
        }

        impl Numeric for $type {}
    };
}

impl_element!(u16, U16, |value| u64::from(value));
impl_element!(u32, U32, |value| u64::from(value));
impl_element!(u64, U64, |value| value);
impl_element!(i32, I32, |value| u64::from(value as u32));
impl_element!(i64, I64, |value| value as u64);
impl_element!(F16, F16, |value| u64::from(value.0));
impl_element!(BF16, BF16, |value| u64::from(value.0));
impl_element!(f32, F32, |value| u64::from(value.to_bits()));
impl_element!(f64, F64, |value| value.to_bits());
impl_element!(Pair<F16>, F16Pair, |value| Element::to_bits(value.0[0]) | Element::to_bits(value.0[1]) << 16);
impl_element!(Pair<BF16>, BF16Pair, |value| Element::to_bits(value.0[0]) | Element::to_bits(value.0[1]) << 16);
impl_element!(Pair<f32>, F32Pair, |value| Element::to_bits(value.0[0]) | Element::to_bits(value.0[1]) << 32);

impl Ordered for u16 {}
impl Ordered for u32 {}
impl Ordered for u64 {}
impl Ordered for i32 {}
impl Ordered for i64 {}
impl Ordered for F16 {}
impl Ordered for BF16 {}
impl Ordered for f32 {}
impl Ordered for f64 {}

impl Integer for u16 {}
impl Integer for u32 {}
impl Integer for u64 {}
impl Integer for i32 {}
impl Integer for i64 {}

impl Float for F16 {}
impl Float for BF16 {}
impl Float for f32 {}
impl Float for f64 {}
impl Float for Pair<F16> {}
impl Float for Pair<BF16> {}
impl Float for Pair<f32> {}

impl HalfPrecision for F16 {}
impl HalfPrecision for BF16 {}

impl Pairable for F16 {}
impl Pairable for BF16 {}
impl Pairable for f32 {}

/// Implements [`Space`] for a marker type.
macro_rules! impl_space {
    ($type:ident) => {
        impl private::Sealed for $type {}

        impl Space for $type {
            const SPACE: AddressSpace = AddressSpace::$type;
        }
    };
}

impl_space!(Global);
impl_space!(Shared);
impl_space!(ClusterShared);
impl_space!(Local);

impl WritableSpace for Global {}
impl WritableSpace for Shared {}
impl WritableSpace for ClusterShared {}
impl WritableSpace for Local {}

/// Seals the traits of this module.
mod private {
    /// Prevents implementations outside this module.
    pub trait Sealed {}
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_element_type_size_bytes() {
        assert_eq!(ElementType::BF16.size_bytes(), 2);
        assert_eq!(ElementType::I32.size_bytes(), 4);
        assert_eq!(ElementType::F16Pair.size_bytes(), 4);
        assert_eq!(ElementType::F64.size_bytes(), 8);
        assert_eq!(ElementType::F32Pair.size_bytes(), 8);
    }

    #[test]
    fn test_element_type_families() {
        // Each row states whether the type is an integer, has half precision and is a pair.
        for (r#type, expected) in [
            (ElementType::U16, (true, false, false)),
            (ElementType::I64, (true, false, false)),
            (ElementType::F64, (false, false, false)),
            (ElementType::F16, (false, true, false)),
            (ElementType::BF16Pair, (false, true, true)),
            (ElementType::F32Pair, (false, false, true)),
        ] {
            assert_eq!((r#type.is_integer(), r#type.is_half_precision(), r#type.is_pair()), expected, "{type}");
        }
    }

    #[test]
    fn test_element_type_name() {
        assert_eq!(ElementType::U32.name(), "u32");
        assert_eq!(ElementType::I32.name(), "s32");
        assert_eq!(ElementType::BF16.name(), "bf16");
        assert_eq!(ElementType::F32Pair.to_string(), "f32x2");
    }

    #[test]
    fn test_element_type_register_class() {
        assert_eq!(ElementType::BF16.register_class(), RegisterClass::Bits16);
        assert_eq!(ElementType::BF16Pair.register_class(), RegisterClass::Bits32);
        assert_eq!(ElementType::F32Pair.register_class(), RegisterClass::Bits64);
    }

    #[test]
    fn test_register_class_name() {
        assert_eq!(RegisterClass::ALL.map(RegisterClass::name), ["pred", "b16", "b32", "b64", "b128"]);
        assert_eq!(RegisterClass::ALL.map(RegisterClass::prefix), ["%p", "%rs", "%r", "%rd", "%rq"]);
    }

    #[test]
    fn test_element_to_bits() {
        assert_eq!((-1i32).to_bits(), 0xffff_ffff);
        assert_eq!((-1i64).to_bits(), u64::MAX);
        assert_eq!(Element::to_bits(1f32), 0x3f80_0000);
        assert_eq!(Element::to_bits(-2f64), 0xc000_0000_0000_0000);
        assert_eq!(Pair::new(BF16::from_bits(0x1234), BF16::from_bits(0x5678)).to_bits(), 0x5678_1234);
        assert_eq!(Pair::new(1f32, 2f32).to_bits(), 0x4000_0000_3f80_0000);
    }

    #[test]
    fn test_rounding_name() {
        let roundings = [Rounding::NearestEven, Rounding::Zero, Rounding::Down, Rounding::Up];
        assert_eq!(roundings.map(Rounding::name), ["rn", "rz", "rm", "rp"]);
    }

    #[test]
    fn test_subnormals_modifier() {
        assert_eq!(Subnormals::Preserve.modifier(), "");
        assert_eq!(Subnormals::Flush.modifier(), ".ftz");
    }

    #[test]
    fn test_address_space_name() {
        let spaces = [AddressSpace::Global, AddressSpace::Shared, AddressSpace::ClusterShared, AddressSpace::Local];
        assert_eq!(spaces.map(AddressSpace::name), ["global", "shared", "shared::cluster", "local"]);
    }

    #[test]
    fn test_address_space_address_type() {
        assert_eq!(AddressSpace::Global.address_type(), ElementType::U64);
        assert_eq!(AddressSpace::Shared.address_type(), ElementType::U32);
        assert_eq!(AddressSpace::ClusterShared.address_type(), ElementType::U32);
        assert_eq!(AddressSpace::Local.address_type(), ElementType::U32);
    }
}
