//! Borrowed CUDA resources, typed execution arguments, and native argument packing.
//!
//! A [`CudaKernelLaunch`] owns its host argument storage through enqueue. The integration supplies the [`CudaStream`]
//! and [`CudaDevicePointer`] values and keeps the underlying resources live through asynchronous execution. Each
//! [`CudaKernelArgument`] exposes its native storage directly for the driver to copy during submission.
//!
//! Kernels that move tiles with the Tensor Memory Accelerator (TMA) take a [`CudaTensorMap`] by value.
//! Describe the array and its tiles with a [`CudaTensorMapLayout`] and encode the map with
//! [`CudaKernelLauncher::encode_tensor_map`](crate::CudaKernelLauncher::encode_tensor_map).

use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

#[cfg(any(feature = "cutile", feature = "xla"))]
use serde::{Deserialize, Serialize};

#[cfg(any(feature = "cutile", feature = "xla"))]
use ryft_core::{
    bf16, f4e2m1fn, f6e2m3fn, f6e3m2fn, f8e3m4, f8e4m3, f8e4m3b11fnuz, f8e4m3fn, f8e4m3fnuz, f8e5m2, f8e5m2fnuz,
    f8e5m3fnu, f8e8m0fnu, f16,
};

use crate::artifacts::CudaInputSnapshots;
use crate::{CudaKernelArtifact, CudaKernelParameterType, CudaScalarType, Error, ffi};

#[cfg(any(feature = "cutile", feature = "xla"))]
use crate::CudaKernelParameterBinding;

/// Scalar value supplied in one CUDA kernel launch frame.
///
/// Low-precision values carry their exact storage bits so launch packing never performs a numeric conversion or
/// canonicalizes NaN encodings. Equality and hashing compare exact IEEE 754 bit patterns, including NaN payloads and
/// signed zeros, on [`Self::F32`] and [`Self::F64`] so launch frames and serialized parameter bindings are reflexive
/// and lossless. [`From`] conversions from Rust primitive scalars, and from `ryft_core` floating-point scalars when the
/// `cutile` or `xla` feature is enabled, preserve exact bit patterns.
#[derive(Copy, Clone, Debug)]
#[cfg_attr(any(feature = "cutile", feature = "xla"), derive(Serialize, Deserialize))]
pub enum CudaScalarValue {
    /// 8-bit boolean value (i.e., `false` encoded as `0` and `true` encoded as `1`).
    Bool(bool),

    /// Signed 8-bit integer value.
    I8(i8),

    /// Signed 16-bit integer value.
    I16(i16),

    /// Signed 32-bit integer value.
    I32(i32),

    /// Signed 64-bit integer value.
    I64(i64),

    /// Unsigned 8-bit integer value.
    U8(u8),

    /// Unsigned 16-bit integer value.
    U16(u16),

    /// Unsigned 32-bit integer value.
    U32(u32),

    /// Unsigned 64-bit integer value.
    U64(u64),

    /// Exact 4-bit storage value of a [`CudaScalarType::F4E2M1FN`] scalar in the low nibble.
    #[cfg_attr(any(feature = "cutile", feature = "xla"), serde(with = "f4e2m1fn_bits"))]
    F4E2M1FN(u8),

    /// Exact 6-bit storage value of a [`CudaScalarType::F6E2M3FN`] scalar in the low six bits.
    #[cfg_attr(any(feature = "cutile", feature = "xla"), serde(with = "f6e2m3fn_bits"))]
    F6E2M3FN(u8),

    /// Exact 6-bit storage value of a [`CudaScalarType::F6E3M2FN`] scalar in the low six bits.
    #[cfg_attr(any(feature = "cutile", feature = "xla"), serde(with = "f6e3m2fn_bits"))]
    F6E3M2FN(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E3M4`] value.
    F8E3M4(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E4M3`] value.
    F8E4M3(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E4M3FN`] value.
    F8E4M3FN(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E4M3FNUZ`] value.
    F8E4M3FNUZ(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E4M3B11FNUZ`] value.
    F8E4M3B11FNUZ(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E5M2`] value.
    F8E5M2(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E5M2FNUZ`] value.
    F8E5M2FNUZ(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E5M3FNU`] value.
    F8E5M3FNU(u8),

    /// Exact storage bits of a [`CudaScalarType::F8E8M0FNU`] value.
    F8E8M0FNU(u8),

    /// Exact storage bits of a [`CudaScalarType::BF16`] value.
    BF16(u16),

    /// Exact storage bits of a [`CudaScalarType::F16`] value.
    F16(u16),

    /// IEEE 32-bit floating-point value.
    #[cfg_attr(any(feature = "cutile", feature = "xla"), serde(with = "f32_bits"))]
    F32(f32),

    /// IEEE 64-bit floating-point value.
    #[cfg_attr(any(feature = "cutile", feature = "xla"), serde(with = "f64_bits"))]
    F64(f64),
}

impl CudaScalarValue {
    /// Returns the immutable ABI type represented by this scalar value.
    pub const fn r#type(self) -> CudaScalarType {
        match self {
            Self::Bool(_) => CudaScalarType::Bool,
            Self::I8(_) => CudaScalarType::I8,
            Self::I16(_) => CudaScalarType::I16,
            Self::I32(_) => CudaScalarType::I32,
            Self::I64(_) => CudaScalarType::I64,
            Self::U8(_) => CudaScalarType::U8,
            Self::U16(_) => CudaScalarType::U16,
            Self::U32(_) => CudaScalarType::U32,
            Self::U64(_) => CudaScalarType::U64,
            Self::F4E2M1FN(_) => CudaScalarType::F4E2M1FN,
            Self::F6E2M3FN(_) => CudaScalarType::F6E2M3FN,
            Self::F6E3M2FN(_) => CudaScalarType::F6E3M2FN,
            Self::F8E3M4(_) => CudaScalarType::F8E3M4,
            Self::F8E4M3(_) => CudaScalarType::F8E4M3,
            Self::F8E4M3FN(_) => CudaScalarType::F8E4M3FN,
            Self::F8E4M3FNUZ(_) => CudaScalarType::F8E4M3FNUZ,
            Self::F8E4M3B11FNUZ(_) => CudaScalarType::F8E4M3B11FNUZ,
            Self::F8E5M2(_) => CudaScalarType::F8E5M2,
            Self::F8E5M2FNUZ(_) => CudaScalarType::F8E5M2FNUZ,
            Self::F8E5M3FNU(_) => CudaScalarType::F8E5M3FNU,
            Self::F8E8M0FNU(_) => CudaScalarType::F8E8M0FNU,
            Self::BF16(_) => CudaScalarType::BF16,
            Self::F16(_) => CudaScalarType::F16,
            Self::F32(_) => CudaScalarType::F32,
            Self::F64(_) => CudaScalarType::F64,
        }
    }

    /// Validates that sub-byte floating-point storage bytes have zero upper padding bits.
    pub(crate) fn validate(self) -> Result<(), Error> {
        match self {
            Self::F4E2M1FN(bits) if bits & !0x0f != 0 => Err(Error::invalid_argument(format!(
                "CUDA `f4e2m1fn` scalar storage byte `{bits:#04x}` has non-zero upper padding bits",
            ))),
            Self::F6E2M3FN(bits) | Self::F6E3M2FN(bits) if bits & !0x3f != 0 => Err(Error::invalid_argument(format!(
                "CUDA `{}` scalar storage byte `{bits:#04x}` has non-zero upper padding bits",
                self.r#type(),
            ))),
            Self::Bool(_)
            | Self::I8(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::U8(_)
            | Self::U16(_)
            | Self::U32(_)
            | Self::U64(_)
            | Self::F4E2M1FN(_)
            | Self::F6E2M3FN(_)
            | Self::F6E3M2FN(_)
            | Self::F8E3M4(_)
            | Self::F8E4M3(_)
            | Self::F8E4M3FN(_)
            | Self::F8E4M3FNUZ(_)
            | Self::F8E4M3B11FNUZ(_)
            | Self::F8E5M2(_)
            | Self::F8E5M2FNUZ(_)
            | Self::F8E5M3FNU(_)
            | Self::F8E8M0FNU(_)
            | Self::BF16(_)
            | Self::F16(_)
            | Self::F32(_)
            | Self::F64(_) => Ok(()),
        }
    }
}

impl PartialEq for CudaScalarValue {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Bool(left), Self::Bool(right)) => left == right,
            (Self::I8(left), Self::I8(right)) => left == right,
            (Self::I16(left), Self::I16(right)) => left == right,
            (Self::I32(left), Self::I32(right)) => left == right,
            (Self::I64(left), Self::I64(right)) => left == right,
            (Self::U8(left), Self::U8(right))
            | (Self::F4E2M1FN(left), Self::F4E2M1FN(right))
            | (Self::F6E2M3FN(left), Self::F6E2M3FN(right))
            | (Self::F6E3M2FN(left), Self::F6E3M2FN(right))
            | (Self::F8E3M4(left), Self::F8E3M4(right))
            | (Self::F8E4M3(left), Self::F8E4M3(right))
            | (Self::F8E4M3FN(left), Self::F8E4M3FN(right))
            | (Self::F8E4M3FNUZ(left), Self::F8E4M3FNUZ(right))
            | (Self::F8E4M3B11FNUZ(left), Self::F8E4M3B11FNUZ(right))
            | (Self::F8E5M2(left), Self::F8E5M2(right))
            | (Self::F8E5M2FNUZ(left), Self::F8E5M2FNUZ(right))
            | (Self::F8E5M3FNU(left), Self::F8E5M3FNU(right))
            | (Self::F8E8M0FNU(left), Self::F8E8M0FNU(right)) => left == right,
            (Self::U16(left), Self::U16(right))
            | (Self::BF16(left), Self::BF16(right))
            | (Self::F16(left), Self::F16(right)) => left == right,
            (Self::U32(left), Self::U32(right)) => left == right,
            (Self::U64(left), Self::U64(right)) => left == right,
            (Self::F32(left), Self::F32(right)) => left.to_bits() == right.to_bits(),
            (Self::F64(left), Self::F64(right)) => left.to_bits() == right.to_bits(),
            _ => false,
        }
    }
}

impl Eq for CudaScalarValue {}

impl Hash for CudaScalarValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match *self {
            Self::Bool(value) => value.hash(state),
            Self::I8(value) => value.hash(state),
            Self::I16(value) => value.hash(state),
            Self::I32(value) => value.hash(state),
            Self::I64(value) => value.hash(state),
            Self::U8(value)
            | Self::F4E2M1FN(value)
            | Self::F6E2M3FN(value)
            | Self::F6E3M2FN(value)
            | Self::F8E3M4(value)
            | Self::F8E4M3(value)
            | Self::F8E4M3FN(value)
            | Self::F8E4M3FNUZ(value)
            | Self::F8E4M3B11FNUZ(value)
            | Self::F8E5M2(value)
            | Self::F8E5M2FNUZ(value)
            | Self::F8E5M3FNU(value)
            | Self::F8E8M0FNU(value) => value.hash(state),
            Self::U16(value) | Self::BF16(value) | Self::F16(value) => value.hash(state),
            Self::U32(value) => value.hash(state),
            Self::U64(value) => value.hash(state),
            Self::F32(value) => value.to_bits().hash(state),
            Self::F64(value) => value.to_bits().hash(state),
        }
    }
}

/// Borrowed, non-null CUDA device pointer supplied by an external runtime.
///
/// Optional null pointer parameters are not represented with this API.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaDevicePointer<'o> {
    /// Non-null CUDA device address.
    pointer: NonNull<c_void>,

    /// Tracks the lifetime of the external allocation that owns the address.
    owner: PhantomData<&'o c_void>,
}

impl<'o> CudaDevicePointer<'o> {
    /// Borrows a raw CUDA device address owned by an external runtime.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if the address is null.
    ///
    /// # Safety
    ///
    /// Null pointers are always safe to pass and return an error. A non-null `pointer` must identify a valid CUDA
    /// allocation for `'o` and through completion of every asynchronous launch using it. Access bounds, permissions,
    /// aliasing and stream ordering must satisfy the contract of
    /// [`CudaKernelLauncher::launch`](crate::CudaKernelLauncher::launch). A mock runtime may supply an opaque identity
    /// if it stays within the mock and never reaches CUDA. This function allows integrations to borrow raw addresses
    /// from the runtime that owns the memory.
    pub unsafe fn from_c_api(pointer: *mut c_void) -> Result<Self, Error> {
        let pointer = NonNull::new(pointer)
            .ok_or_else(|| Error::invalid_argument("CUDA kernel device pointer is a null pointer"))?;
        Ok(Self { pointer, owner: PhantomData })
    }

    /// Returns the device address for interoperability with a CUDA runtime.
    ///
    /// # Safety
    ///
    /// Keep the external allocation live and respect access bounds, permissions, aliasing and stream ordering whenever
    /// using the returned address. Mock identities must stay within the mock runtime.
    pub unsafe fn to_c_api(&self) -> *mut c_void {
        self.pointer.as_ptr()
    }
}

/// Pattern that spreads the rows of a tile across shared memory banks. It permutes chunks of 16 bytes within each span,
/// and the kernel must apply the same permutation when it addresses the tile. [`Self::permute_offset`] describes it.
/// Every row occupies one whole span in shared memory, even if the tile is narrower.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(any(feature = "cutile", feature = "xla"), derive(Serialize, Deserialize))]
pub enum CudaTensorMapSwizzle {
    /// Consecutive chunks.
    #[default]
    None = 0,

    /// Permutation within 32 bytes.
    Bytes32 = 1,

    /// Permutation within 64 bytes.
    Bytes64 = 2,

    /// Permutation within 128 bytes.
    Bytes128 = 3,
}

impl CudaTensorMapSwizzle {
    /// Returns where the byte at `offset` of an unswizzled tile is in shared memory.
    ///
    /// Both offsets count from an address that is a multiple of eight spans, i.e. 256, 512 or 1,024 bytes for the three
    /// swizzles. Transfers write and read tiles in this arrangement, and so do matrix products. Ordinary loads and
    /// stores of such a tile have to apply it themselves. Applying it twice returns the original offset.
    ///
    /// The permutation changes every 128 bytes, so rows that are shorter than that share it. This is how
    /// [`Self::Bytes64`] arranges the four chunks of 16 bytes in each row of 64 bytes:
    ///
    /// ```text
    ///                offset in the row
    ///                0    16   32   48
    ///              ┌────┬────┬────┬────┐
    ///   rows 0, 1  │ 0  │ 1  │ 2  │ 3  │
    ///   rows 2, 3  │ 1  │ 0  │ 3  │ 2  │
    ///   rows 4, 5  │ 2  │ 3  │ 0  │ 1  │
    ///   rows 6, 7  │ 3  │ 2  │ 1  │ 0  │
    ///              └────┴────┴────┴────┘
    /// ```
    ///
    /// A kernel can compute the position of a chunk from its row. Here `row` is the offset divided by the span, so it
    /// counts from the aligned address and not from the start of a tile. The two differ for a tile that follows another
    /// one whose number of rows is not a multiple of eight. With the `ptx` feature, `chunk_position` computes the
    /// position from device values.
    ///
    /// | Swizzle            | Position of Chunk `chunk` in Row `row` |
    /// | ------------------ | -------------------------------------- |
    /// | [`Self::None`]     | `chunk`                                |
    /// | [`Self::Bytes32`]  | `chunk ^ (row / 4 % 2)`                |
    /// | [`Self::Bytes64`]  | `chunk ^ (row / 2 % 4)`                |
    /// | [`Self::Bytes128`] | `chunk ^ (row % 8)`                    |
    pub const fn permute_offset(self, offset: u32) -> u32 {
        // The index of a chunk in its row starts at bit 4, and the bits from 7 on change it.
        let chunk_bits = match self {
            Self::None => 0,
            Self::Bytes32 => 0x10,
            Self::Bytes64 => 0x30,
            Self::Bytes128 => 0x70,
        };
        offset ^ (offset >> 3 & chunk_bits)
    }
}

/// Granularity at which the L2 cache fetches global memory for a transfer.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(any(feature = "cutile", feature = "xla"), derive(Serialize, Deserialize))]
pub enum CudaTensorMapL2Promotion {
    /// No promotion beyond the bytes that a transfer requests.
    #[default]
    None = 0,

    /// Fetches of 64 bytes.
    Bytes64 = 1,

    /// Fetches of 128 bytes.
    Bytes128 = 2,

    /// Fetches of 256 bytes.
    Bytes256 = 3,
}

/// Value that a load stores for tile elements outside the array.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(any(feature = "cutile", feature = "xla"), derive(Serialize, Deserialize))]
pub enum CudaTensorMapFill {
    /// Zero.
    #[default]
    Zero = 0,

    /// The special NaN that CUDA's fused multiply-add instructions can treat as zero. It requires floating-point
    /// elements.
    NaN = 1,
}

/// Array and tile shapes that a [`CudaTensorMap`] encodes for transfers between global and shared memory.
///
/// Every list starts with the innermost dimension, which is contiguous in memory. This is the order of the coordinates
/// in PTX tensor copies and the reverse of a row-major array shape. For example, the following layout describes a dense
/// row-major `BF16` array of shape `[4096, 128]` that a kernel copies in tiles of 64 rows and 64 columns.
///
/// ```
/// # use ryft_cuda::{CudaScalarType, CudaTensorMapLayout, CudaTensorMapSwizzle};
/// let layout = CudaTensorMapLayout::new(CudaScalarType::BF16, [128, 4096], [256], [64, 64])
///     .with_swizzle(CudaTensorMapSwizzle::Bytes128);
/// ```
///
/// The strides may come in any order, so a permuted or partial view of an array is a valid description. CUDA documents
/// nested strides only for packed element formats, which this type does not support. The launcher checks the documented
/// constraints when it encodes the layout.
///
/// Transfers skip elements beyond the end of the array, but stores and additions round the end of the innermost
/// dimension up to a multiple of 16 bytes. A store into an array with 13 `F32` elements in that dimension can therefore
/// overwrite the three elements behind them. Loads are exact.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(any(feature = "cutile", feature = "xla"), derive(Serialize, Deserialize), serde(deny_unknown_fields))]
pub struct CudaTensorMapLayout {
    /// Type of the array elements.
    element_type: CudaScalarType,

    /// Number of array elements in each dimension.
    dimensions: Box<[u64]>,

    /// Distance in bytes between consecutive indices of each dimension after the innermost one.
    strides: Box<[u64]>,

    /// Number of array elements that a tile spans in each dimension.
    tile: Box<[u32]>,

    /// Bank permutation of the tile in shared memory.
    swizzle: CudaTensorMapSwizzle,

    /// Fetch granularity of the L2 cache.
    l2_promotion: CudaTensorMapL2Promotion,

    /// Value of tile elements outside the array.
    fill: CudaTensorMapFill,
}

impl CudaTensorMapLayout {
    /// Maximum rank of the array and its tiles.
    const MAXIMUM_RANK: usize = 5;

    /// Describes tiles of adjacent elements with no swizzling or L2 promotion and with zeros outside the array. This
    /// constructor accepts every description.
    /// [`CudaKernelLauncher::encode_tensor_map`](crate::CudaKernelLauncher::encode_tensor_map) validates it, and so
    /// does an XLA custom call when it is built or restored.
    ///
    /// # Parameters
    ///
    ///   - `element_type`: Type of the array elements. Transfers copy bits without any conversion.
    ///   - `dimensions`: Number of elements in each of 1 to 5 dimensions, up to 2³² each.
    ///   - `strides`: Byte strides of all dimensions except for the innermost one. Each must be a multiple of 16 bytes
    ///     below 2⁴⁰.
    ///   - `tile`: Number of elements in each dimension of a tile, up to 256 each. The innermost one must span a
    ///     multiple of 16 bytes. The driver also rejects a tile that does not fit in shared memory.
    pub fn new<D: Into<Box<[u64]>>, S: Into<Box<[u64]>>, T: Into<Box<[u32]>>>(
        element_type: CudaScalarType,
        dimensions: D,
        strides: S,
        tile: T,
    ) -> Self {
        Self {
            element_type,
            dimensions: dimensions.into(),
            strides: strides.into(),
            tile: tile.into(),
            swizzle: CudaTensorMapSwizzle::default(),
            l2_promotion: CudaTensorMapL2Promotion::default(),
            fill: CudaTensorMapFill::default(),
        }
    }

    /// Selects the bank permutation in shared memory. The innermost dimension of the tile must fit within the span of
    /// the permutation.
    pub fn with_swizzle(self, swizzle: CudaTensorMapSwizzle) -> Self {
        Self { swizzle, ..self }
    }

    /// Selects the fetch granularity of the L2 cache.
    pub fn with_l2_promotion(self, l2_promotion: CudaTensorMapL2Promotion) -> Self {
        Self { l2_promotion, ..self }
    }

    /// Selects the value of tile elements outside the array.
    pub fn with_fill(self, fill: CudaTensorMapFill) -> Self {
        Self { fill, ..self }
    }

    /// Checks this layout and that it only addresses elements of a dense array. The hardware clips transfers to the
    /// dimensions of the layout, except that stores round the end of the innermost one up to 16 bytes. The check
    /// includes these bytes for every layout, because it does not know whether the kernel stores.
    ///
    /// # Parameters
    ///
    ///   - `element_type`: Name of the array element type, which must be the one of this layout.
    ///   - `shape`: Row-major array shape, which must have the rank of this layout. The dimensions can still differ,
    ///     because a layout can describe a permuted or partial view.
    #[cfg(feature = "xla")]
    pub(crate) fn validate_array(&self, element_type: &str, shape: &[usize]) -> Result<(), Error> {
        // The alignment of the array is only known when a launch supplies its address.
        self.validate(0)?;

        if self.element_type.to_string() != element_type {
            return Err(Error::invalid_argument(format!(
                "a CUDA tensor map of `{}` elements cannot describe an array of `{}` elements",
                self.element_type, element_type,
            )));
        }

        let rank = self.dimensions.len();
        if rank != shape.len() {
            return Err(Error::invalid_argument(format!(
                "a CUDA tensor map of rank {} cannot describe an array of rank {}",
                rank,
                shape.len(),
            )));
        }

        // Validation bounds the rank, the dimensions and the strides, so only the array size could overflow.
        let (_, element_bytes, _) = self.element_format()?;
        let outer_dimensions = self.dimensions[1..].iter().zip(&self.strides);
        let bytes = (u128::from(self.dimensions[0]) * u128::from(element_bytes)).next_multiple_of(16)
            + outer_dimensions.map(|(&size, &stride)| u128::from(size - 1) * u128::from(stride)).sum::<u128>();
        let array_bytes =
            shape.iter().fold(u128::from(element_bytes), |bytes, &size| bytes.saturating_mul(size as u128));
        if bytes > array_bytes {
            return Err(Error::invalid_argument(format!(
                "a CUDA tensor map covers {bytes} bytes, exceeding the {array_bytes} bytes of its array",
            )));
        }
        Ok(())
    }

    /// Encodes this layout for the array at `address` in the current context of the calling thread. The driver only
    /// records the address, so this function never accesses device memory.
    pub(crate) fn encode(&self, api: &ffi::Api, address: u64) -> Result<ffi::CudaTensorMapDescriptor, Error> {
        let element_format = self.validate(address)?;
        let functions = api.tensor_map_api()?;
        let mut descriptor = ffi::CudaTensorMapDescriptor([0; 16]);

        // Tiles consist of adjacent elements in every dimension, and the array has no interleaved channels.
        let element_strides = [1; Self::MAXIMUM_RANK];
        let interleave = 0;

        // SAFETY: The output has the required size and alignment. Validation established that every array has at least
        // one entry per dimension, or one fewer for the strides, and all of them outlive this synchronous call.
        let status = unsafe {
            functions.encode_tiled()(
                &mut descriptor,
                element_format,
                self.dimensions.len() as u32,
                ptr::without_provenance_mut(address as usize),
                self.dimensions.as_ptr(),
                self.strides.as_ptr(),
                self.tile.as_ptr(),
                element_strides.as_ptr(),
                interleave,
                self.swizzle as u32,
                self.l2_promotion as u32,
                self.fill as u32,
            )
        };

        api.validate_status(status, "cuTensorMapEncodeTiled")?;
        Ok(descriptor)
    }

    /// Checks the documented requirements of `cuTensorMapEncodeTiled`, which reports every violation with the same
    /// status, and returns the `CUtensorMapDataType` value of the elements.
    fn validate(&self, address: u64) -> Result<u32, Error> {
        let (element_format, element_bytes, is_float) = self.element_format()?;
        let rank = self.dimensions.len();
        if !(1..=Self::MAXIMUM_RANK).contains(&rank) {
            return Err(Error::invalid_argument(format!(
                "CUDA tensor maps support 1 to {} dimensions, got {}",
                Self::MAXIMUM_RANK,
                rank,
            )));
        }

        for (name, actual, expected) in
            [("strides", self.strides.len(), rank - 1), ("tile dimensions", self.tile.len(), rank)]
        {
            if actual != expected {
                return Err(Error::invalid_argument(format!(
                    "the number of {name} of a CUDA tensor map of rank {rank} must be {expected}, got {actual}",
                )));
            }
        }

        if self.fill == CudaTensorMapFill::NaN && !is_float {
            return Err(Error::invalid_argument(format!(
                "a CUDA tensor map with NaN fill requires floating-point elements, got `{}`",
                self.element_type,
            )));
        }

        if !address.is_multiple_of(16) {
            return Err(Error::invalid_argument("a CUDA tensor map requires an array aligned to 16 bytes"));
        }

        // The CUDA 12 and 13.2 documentation allows 2^32 and so does the driver. Newer documentation states 2^31.
        for (index, &dimension) in self.dimensions.iter().enumerate() {
            if !(1..=1 << 32).contains(&dimension) {
                return Err(Error::invalid_argument(format!(
                    "CUDA tensor map dimension {index} must be between 1 and 2^32, got {dimension}",
                )));
            }
        }

        for (index, &stride) in self.strides.iter().enumerate() {
            if !stride.is_multiple_of(16) || stride >= 1 << 40 {
                return Err(Error::invalid_argument(format!(
                    "the stride of CUDA tensor map dimension {} must be a multiple of 16 bytes below 2^40, got {}",
                    index + 1,
                    stride,
                )));
            }
        }

        for (index, &extent) in self.tile.iter().enumerate() {
            if !(1..=256).contains(&extent) {
                return Err(Error::invalid_argument(format!(
                    "CUDA tensor map tile dimension {index} must be between 1 and 256, got {extent}",
                )));
            }
        }

        let bytes = self.tile[0] * element_bytes;
        if !bytes.is_multiple_of(16) {
            return Err(Error::invalid_argument(format!(
                "the innermost dimension of a CUDA tensor map tile must span a multiple of 16 bytes, got {bytes}",
            )));
        }

        let span = match self.swizzle {
            CudaTensorMapSwizzle::None => u32::MAX,
            CudaTensorMapSwizzle::Bytes32 => 32,
            CudaTensorMapSwizzle::Bytes64 => 64,
            CudaTensorMapSwizzle::Bytes128 => 128,
        };

        if bytes > span {
            return Err(Error::invalid_argument(format!(
                "the innermost dimension of a CUDA tensor map tile spans {bytes} bytes, exceeding its {span}-byte \
                 swizzle",
            )));
        }

        Ok(element_format)
    }

    /// Returns the `CUtensorMapDataType` value of the elements, their size in bytes and whether they are floating-point
    /// values.
    fn element_format(&self) -> Result<(u32, u32, bool), Error> {
        match self.element_type {
            CudaScalarType::U8 => Ok((0, 1, false)),
            CudaScalarType::U16 => Ok((1, 2, false)),
            CudaScalarType::U32 => Ok((2, 4, false)),
            CudaScalarType::I32 => Ok((3, 4, false)),
            CudaScalarType::U64 => Ok((4, 8, false)),
            CudaScalarType::I64 => Ok((5, 8, false)),
            CudaScalarType::F16 => Ok((6, 2, true)),
            CudaScalarType::F32 => Ok((7, 4, true)),
            CudaScalarType::F64 => Ok((8, 8, true)),
            CudaScalarType::BF16 => Ok((9, 2, true)),
            CudaScalarType::Bool
            | CudaScalarType::I8
            | CudaScalarType::I16
            | CudaScalarType::F4E2M1FN
            | CudaScalarType::F6E2M3FN
            | CudaScalarType::F6E3M2FN
            | CudaScalarType::F8E3M4
            | CudaScalarType::F8E4M3
            | CudaScalarType::F8E4M3FN
            | CudaScalarType::F8E4M3FNUZ
            | CudaScalarType::F8E4M3B11FNUZ
            | CudaScalarType::F8E5M2
            | CudaScalarType::F8E5M2FNUZ
            | CudaScalarType::F8E5M3FNU
            | CudaScalarType::F8E8M0FNU => Err(Error::invalid_argument(format!(
                "CUDA tensor maps do not support `{}` elements",
                self.element_type,
            ))),
        }
    }
}

/// Encoded TMA descriptor of an array in device memory, passed to a kernel by value.
///
/// The descriptor contains the address of the array, so it borrows the array for `'o` in the same way as the
/// [`CudaDevicePointer`] that it was encoded from. The host copy can be dropped as soon as the launch or graph capture
/// returns, because CUDA copies its bytes with the other arguments. Create one with
/// [`CudaKernelLauncher::encode_tensor_map`](crate::CudaKernelLauncher::encode_tensor_map).
///
/// A kernel can also read descriptors from device memory. Those are ordinary arrays, and the kernel receives each
/// address as a [`CudaKernelArgument::DevicePointer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaTensorMap<'o> {
    /// Start of the array that the descriptor addresses.
    pointer: CudaDevicePointer<'o>,

    /// Driver-encoded words copied into the kernel parameter. The driver copies them from their natural alignment. Only
    /// encoding needs the alignment of [`ffi::CudaTensorMapDescriptor`], which would grow every [`CudaKernelArgument`].
    descriptor: [u64; 16],
}

impl<'o> CudaTensorMap<'o> {
    /// Associates an encoded descriptor with the array that it addresses.
    pub(crate) fn new(pointer: CudaDevicePointer<'o>, descriptor: ffi::CudaTensorMapDescriptor) -> Self {
        Self { pointer, descriptor: descriptor.0 }
    }

    /// Returns the start of the array that this map addresses.
    pub const fn pointer(&self) -> CudaDevicePointer<'o> {
        self.pointer
    }
}

/// One per-execution CUDA kernel argument.
///
/// The launch ABI accepts non-null device addresses, tensor maps and the listed scalar types. Other by-value aggregates
/// require a separate ABI. [`From`] implementations convert [`CudaDevicePointer`], [`CudaTensorMap`],
/// [`CudaScalarValue`], and supported scalar primitives directly into launch arguments.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaKernelArgument<'o> {
    /// Device address borrowed from an external runtime.
    DevicePointer(CudaDevicePointer<'o>),

    /// Host scalar copied into the launch frame.
    Scalar(CudaScalarValue),

    /// TMA descriptor copied into the launch frame, which borrows the array that it addresses.
    TensorMap(CudaTensorMap<'o>),
}

impl<'o> CudaKernelArgument<'o> {
    /// Returns the immutable ABI type represented by this argument.
    pub const fn r#type(&self) -> CudaKernelParameterType {
        match self {
            Self::DevicePointer(_) => CudaKernelParameterType::DevicePointer,
            Self::Scalar(value) => CudaKernelParameterType::Scalar(value.r#type()),
            Self::TensorMap(_) => CudaKernelParameterType::TensorMap,
        }
    }

    /// Returns the device memory that this argument lets the kernel access, whether it holds the address itself or a
    /// descriptor of the array at that address.
    pub(crate) const fn device_pointer(&self) -> Option<CudaDevicePointer<'o>> {
        match self {
            Self::DevicePointer(pointer) => Some(*pointer),
            Self::Scalar(_) => None,
            Self::TensorMap(map) => Some(map.pointer()),
        }
    }

    /// Borrows the argument's native value for the driver's synchronous copy in `cuLaunchKernel`. CUDA declares these
    /// pointers mutable, though the driver only reads their contents, and every pointer remains valid for the borrow
    /// of `self`.
    pub(crate) fn parameter_pointer(&self) -> *mut c_void {
        match self {
            // `NonNull` has the layout and alignment of the device pointer it wraps.
            Self::DevicePointer(address) => ptr::from_ref(&address.pointer).cast::<c_void>(),
            Self::Scalar(value) => match value {
                CudaScalarValue::Bool(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::I8(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::I16(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::I32(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::I64(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::U8(value)
                | CudaScalarValue::F4E2M1FN(value)
                | CudaScalarValue::F6E2M3FN(value)
                | CudaScalarValue::F6E3M2FN(value)
                | CudaScalarValue::F8E3M4(value)
                | CudaScalarValue::F8E4M3(value)
                | CudaScalarValue::F8E4M3FN(value)
                | CudaScalarValue::F8E4M3FNUZ(value)
                | CudaScalarValue::F8E4M3B11FNUZ(value)
                | CudaScalarValue::F8E5M2(value)
                | CudaScalarValue::F8E5M2FNUZ(value)
                | CudaScalarValue::F8E5M3FNU(value)
                | CudaScalarValue::F8E8M0FNU(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::U16(value) | CudaScalarValue::BF16(value) | CudaScalarValue::F16(value) => {
                    ptr::from_ref(value).cast()
                }
                CudaScalarValue::U32(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::U64(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::F32(value) => ptr::from_ref(value).cast(),
                CudaScalarValue::F64(value) => ptr::from_ref(value).cast(),
            },
            Self::TensorMap(map) => ptr::from_ref(&map.descriptor).cast(),
        }
        .cast_mut()
    }
}

impl<'o> From<CudaDevicePointer<'o>> for CudaKernelArgument<'o> {
    fn from(pointer: CudaDevicePointer<'o>) -> Self {
        Self::DevicePointer(pointer)
    }
}

impl From<CudaScalarValue> for CudaKernelArgument<'_> {
    fn from(value: CudaScalarValue) -> Self {
        Self::Scalar(value)
    }
}

impl<'o> From<CudaTensorMap<'o>> for CudaKernelArgument<'o> {
    fn from(map: CudaTensorMap<'o>) -> Self {
        Self::TensorMap(map)
    }
}

/// Generates lossless `From` conversions for scalar types into `CudaScalarValue`, `CudaKernelArgument`, and
/// `CudaKernelParameterBinding`.
macro_rules! impl_cuda_scalar_from {
    // Converts a native Rust primitive directly into its matching `CudaScalarValue` variant.
    ($source:ty, $variant:ident) => {
        impl From<$source> for CudaScalarValue {
            fn from(value: $source) -> Self {
                Self::$variant(value)
            }
        }

        impl From<$source> for CudaKernelArgument<'_> {
            fn from(value: $source) -> Self {
                Self::Scalar(CudaScalarValue::from(value))
            }
        }

        #[cfg(any(feature = "cutile", feature = "xla"))]
        impl From<$source> for CudaKernelParameterBinding {
            fn from(value: $source) -> Self {
                Self::Scalar(CudaScalarValue::from(value))
            }
        }
    };

    // Converts a bit-backed `ryft_core` floating-point type via `to_bits()`.
    (@bits $source:ty, $variant:ident) => {
        #[cfg(any(feature = "cutile", feature = "xla"))]
        impl From<$source> for CudaScalarValue {
            fn from(value: $source) -> Self {
                Self::$variant(value.to_bits())
            }
        }

        #[cfg(any(feature = "cutile", feature = "xla"))]
        impl From<$source> for CudaKernelArgument<'_> {
            fn from(value: $source) -> Self {
                Self::Scalar(CudaScalarValue::from(value))
            }
        }

        #[cfg(any(feature = "cutile", feature = "xla"))]
        impl From<$source> for CudaKernelParameterBinding {
            fn from(value: $source) -> Self {
                Self::Scalar(CudaScalarValue::from(value))
            }
        }
    };
}

impl_cuda_scalar_from!(bool, Bool);
impl_cuda_scalar_from!(i8, I8);
impl_cuda_scalar_from!(i16, I16);
impl_cuda_scalar_from!(i32, I32);
impl_cuda_scalar_from!(i64, I64);
impl_cuda_scalar_from!(u8, U8);
impl_cuda_scalar_from!(u16, U16);
impl_cuda_scalar_from!(u32, U32);
impl_cuda_scalar_from!(u64, U64);
impl_cuda_scalar_from!(@bits f4e2m1fn, F4E2M1FN);
impl_cuda_scalar_from!(@bits f6e2m3fn, F6E2M3FN);
impl_cuda_scalar_from!(@bits f6e3m2fn, F6E3M2FN);
impl_cuda_scalar_from!(@bits f8e3m4, F8E3M4);
impl_cuda_scalar_from!(@bits f8e4m3, F8E4M3);
impl_cuda_scalar_from!(@bits f8e4m3fn, F8E4M3FN);
impl_cuda_scalar_from!(@bits f8e4m3fnuz, F8E4M3FNUZ);
impl_cuda_scalar_from!(@bits f8e4m3b11fnuz, F8E4M3B11FNUZ);
impl_cuda_scalar_from!(@bits f8e5m2, F8E5M2);
impl_cuda_scalar_from!(@bits f8e5m2fnuz, F8E5M2FNUZ);
impl_cuda_scalar_from!(@bits f8e5m3fnu, F8E5M3FNU);
impl_cuda_scalar_from!(@bits f8e8m0fnu, F8E8M0FNU);
impl_cuda_scalar_from!(@bits bf16, BF16);
impl_cuda_scalar_from!(@bits f16, F16);
impl_cuda_scalar_from!(f32, F32);
impl_cuda_scalar_from!(f64, F64);

/// Borrowed, explicitly created CUDA stream supplied by an external runtime.
///
/// Null, legacy default, and per-thread default stream handles are unsupported.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaStream<'o> {
    /// Non-null CUDA stream handle.
    handle: NonNull<ffi::CUstream_st>,

    /// Tracks the lifetime of the external runtime that owns the stream.
    owner: PhantomData<&'o c_void>,
}

impl<'o> CudaStream<'o> {
    /// Borrows a raw CUDA stream handle owned by an external runtime.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for a null, legacy default, or per-thread default stream.
    ///
    /// # Safety
    ///
    /// Null and default stream handles are always safe to pass and return an error. Any other `handle` must identify a
    /// live CUDA stream for `'o`. Its owning CUDA context must remain live and current while the stream is used. A mock
    /// runtime may supply an opaque identity if it stays within the mock and never reaches CUDA. This function allows
    /// integrations to borrow raw handles from the runtime that owns the stream.
    pub unsafe fn from_c_api(handle: *mut c_void) -> Result<Self, Error> {
        if matches!(handle.addr(), 1 | 2) {
            return Err(Error::invalid_argument("CUDA default stream handles are unsupported"));
        }
        let handle = NonNull::new(handle.cast::<ffi::CUstream_st>())
            .ok_or_else(|| Error::invalid_argument("CUDA stream handle is a null pointer"))?;
        Ok(Self { handle, owner: PhantomData })
    }

    /// Returns the borrowed handle for interoperability with a CUDA runtime.
    ///
    /// # Safety
    ///
    /// The caller must keep the stream and its owning context live and use the handle with the correct current context.
    /// The returned pointer carries no ownership. Mock identities must stay within the mock runtime.
    pub unsafe fn to_c_api(&self) -> *mut c_void {
        self.handle.as_ptr().cast()
    }
}

/// Per-execution CUDA kernel launch state.
///
/// This frame owns the host argument storage through enqueue. After [`launch`](crate::CudaKernelLauncher::launch)
/// returns, callers retain the external allocations through device completion and arrange synchronization before
/// reading results or releasing allocations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelLaunch<'o> {
    /// Externally owned CUDA stream on which the launch must be enqueued.
    stream: CudaStream<'o>,

    /// Per-execution device pointers, scalars and tensor maps in flattened ABI order.
    arguments: Box<[CudaKernelArgument<'o>]>,
}

impl<'o> CudaKernelLaunch<'o> {
    /// Creates a launch frame from an externally owned CUDA stream and its ordered arguments.
    pub fn new<A: Into<Box<[CudaKernelArgument<'o>]>>>(stream: CudaStream<'o>, arguments: A) -> Self {
        Self { stream, arguments: arguments.into() }
    }

    /// Returns the externally owned CUDA stream stored in this launch frame.
    pub const fn stream(&self) -> CudaStream<'o> {
        self.stream
    }

    /// Returns the per-execution kernel arguments.
    pub fn arguments(&self) -> &[CudaKernelArgument<'o>] {
        self.arguments.as_ref()
    }

    /// Validates the number, types, and bit encodings of the frame's arguments against the artifact ABI, and the
    /// addresses of device pointers against its [alignment](CudaKernelArtifact::pointer_alignment). Encoding a tensor
    /// map has already checked the requirements on the address of its array.
    pub(crate) fn validate(&self, artifact: &CudaKernelArtifact) -> Result<(), Error> {
        let expected = artifact.abi().parameters();
        if expected.len() != self.arguments.len() {
            return Err(Error::invalid_argument(format!(
                "invalid argument count for CUDA kernel `{}`: expected {}, got {}",
                artifact.symbol(),
                expected.len(),
                self.arguments.len(),
            )));
        }

        for (index, (expected, argument)) in expected.iter().zip(self.arguments.iter()).enumerate() {
            let actual = argument.r#type();
            if *expected != actual {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` parameter {} expects `{}` but received `{}`",
                    artifact.symbol(),
                    index,
                    expected,
                    actual,
                )));
            }

            match argument {
                CudaKernelArgument::DevicePointer(value) => {
                    let alignment = artifact.pointer_alignment();
                    if !(value.pointer.addr().get() as u64).is_multiple_of(alignment) {
                        return Err(Error::invalid_argument(format!(
                            "CUDA kernel `{}` parameter {} requires a device pointer aligned to {} bytes",
                            artifact.symbol(),
                            index,
                            alignment,
                        )));
                    }
                }
                CudaKernelArgument::Scalar(value) => value.validate()?,
                CudaKernelArgument::TensorMap(_) => {}
            }
        }

        Ok(())
    }
}

/// Native parameter pointers borrowing one validated launch frame. Only overlapping inputs need additional storage. The
/// driver copies each pointer value during submission, including any rebased pointers.
#[derive(Default)]
pub(crate) struct CudaLaunchParameters<'o> {
    /// Addresses of the host values passed to `cuLaunchKernel`.
    pointers: Vec<*mut c_void>,

    /// Overlapping inputs in argument order, or one binding per section in execution order.
    bindings: Vec<InputBinding>,

    /// Total storage needed by this launch, including alignment between inputs.
    scratch_bytes: usize,

    /// Keeps the borrowed host argument values live through submission.
    owner: PhantomData<&'o CudaKernelLaunch<'o>>,
}

impl<'o> CudaLaunchParameters<'o> {
    /// Alignment in bytes of a temporary CUDA allocation and each input snapshot within it.
    const SNAPSHOT_ALIGNMENT: usize = 256;

    /// Packs a validated frame and reserves space only for inputs at risk of being overwritten by another block.
    pub(crate) fn new(artifact: &CudaKernelArtifact, launch: &'o CudaKernelLaunch<'_>) -> Result<Self, Error> {
        let arguments = launch.arguments();
        let pointers = arguments.iter().map(CudaKernelArgument::parameter_pointer).collect();
        let mut bindings = Vec::new();
        let mut scratch_bytes = 0usize;
        if let Some(snapshots) = artifact.input_snapshots() {
            let conflicts = snapshots.conflicts(|slot| {
                let CudaKernelArgument::DevicePointer(pointer) = arguments[slot] else { unreachable!() };
                pointer.pointer.addr().get()
            });

            for (slot, source, bytes) in conflicts {
                // The launch checks the original pointers. Every section must preserve their declared alignment.
                let count = CudaInputSnapshots::SECTIONS as usize;
                let size = bytes / count;
                if let Some(output) = snapshots.section_output(artifact.launch_dimensions())
                    && (size as u64).is_multiple_of(artifact.pointer_alignment())
                {
                    let CudaKernelArgument::DevicePointer(pointer) = arguments[output] else { unreachable!() };
                    let destination = pointer.pointer.addr().get();
                    if source.abs_diff(destination) < size {
                        scratch_bytes = size;
                    }

                    // As in `memmove`, start at the end when shifting right. Each store then misses every unread
                    // section. Within a section blocks can run in any order, so snapshot it if needed.
                    for index in 0..count {
                        let section = if source < destination { count - 1 - index } else { index };
                        let offset = section * size;
                        bindings.push(InputBinding {
                            slot,
                            source: (source + offset) as u64,
                            destination: 0,
                            bytes: scratch_bytes,
                            output: Some((output, (destination + offset) as u64)),
                        });
                    }

                    break;
                }

                // Preserve the alignment of CUDA allocations even when the preceding array ends in a partial tile.
                let offset = scratch_bytes
                    .checked_next_multiple_of(Self::SNAPSHOT_ALIGNMENT)
                    .ok_or_else(|| Error::invalid_argument("CUDA input snapshots exceed addressable memory"))?;
                scratch_bytes = offset
                    .checked_add(bytes)
                    .ok_or_else(|| Error::invalid_argument("CUDA input snapshots exceed addressable memory"))?;

                bindings.push(InputBinding {
                    slot,
                    source: source as u64,
                    destination: offset as u64,
                    bytes,
                    output: None,
                });
            }

            // A snapshot replaces a caller's pointer with the address of a temporary CUDA allocation.
            if scratch_bytes != 0 && artifact.pointer_alignment() > Self::SNAPSHOT_ALIGNMENT as u64 {
                return Err(Error::invalid_argument(format!(
                    "CUDA input snapshots support alignment up to {} bytes, but kernel `{}` requires {} bytes",
                    Self::SNAPSHOT_ALIGNMENT,
                    artifact.symbol(),
                    artifact.pointer_alignment(),
                )));
            }
        }

        Ok(Self { pointers, bindings, scratch_bytes, owner: PhantomData })
    }

    /// Returns the size of the single temporary allocation required by this launch.
    pub(crate) fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// Returns the number of physical launches for this frame.
    pub(crate) fn section_count(&self) -> u32 {
        if self.section_addresses().is_some() { CudaInputSnapshots::SECTIONS } else { 1 }
    }

    /// Returns the input and output addresses of the first section in execution order. The driver uses these to check
    /// whether both allocations support CUDA graph updates.
    pub(crate) fn section_addresses(&self) -> Option<(u64, u64)> {
        let binding = self.bindings.first()?;
        Some((binding.source, binding.output?.1))
    }

    /// Returns the native argument list, passing a null pointer for a parameterless kernel.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut *mut c_void {
        if self.pointers.is_empty() { ptr::null_mut() } else { self.pointers.as_mut_ptr() }
    }

    /// Binds the native arguments for one section and yields the copies that must precede its kernel. Call once per
    /// section in order with enough scratch for the whole frame. Both ordinary submission and graph node updates use
    /// the same argument storage and copy offsets.
    pub(crate) fn bind(&mut self, scratch: u64, section: usize) -> impl Iterator<Item = (u64, u64, usize)> + '_ {
        let bindings =
            if self.section_count() == 1 { &mut self.bindings[..] } else { &mut self.bindings[section..=section] };
        for binding in bindings.iter_mut() {
            if binding.bytes != 0 {
                binding.destination += scratch;
            } else {
                binding.destination = binding.source;
            }

            // The vector is complete and stays allocated until CUDA has copied all native parameter values.
            self.pointers[binding.slot] = ptr::from_ref(&binding.destination).cast_mut().cast();
            if let Some((slot, address)) = &binding.output {
                self.pointers[*slot] = ptr::from_ref(address).cast_mut().cast();
            }
        }

        bindings
            .iter()
            .filter(|binding| binding.bytes != 0)
            .map(|binding| (binding.destination, binding.source, binding.bytes))
    }
}

/// A dense input and its optional paired output for one physical launch.
struct InputBinding {
    /// Pointer argument in the flattened ABI.
    slot: usize,

    /// Starting device address of the source span.
    source: u64,

    /// Offset in scratch until submission, then the input address passed to CUDA.
    destination: u64,

    /// Bytes to snapshot, or zero when the section's source and destination are disjoint.
    bytes: usize,

    /// Rebased output slot and device address for a section of a larger map.
    output: Option<(usize, u64)>,
}

/// Validated `serde` codec rejecting non-zero upper padding bits on 4-bit [`CudaScalarValue::F4E2M1FN`] storage bytes.
#[cfg(any(feature = "cutile", feature = "xla"))]
mod f4e2m1fn_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::CudaScalarValue;

    /// Serializes a validated 4-bit `f4e2m1fn` storage byte.
    pub(super) fn serialize<S: Serializer>(bits: &u8, serializer: S) -> Result<S::Ok, S::Error> {
        CudaScalarValue::F4E2M1FN(*bits).validate().map_err(serde::ser::Error::custom)?;
        bits.serialize(serializer)
    }

    /// Deserializes and validates a 4-bit `f4e2m1fn` storage byte.
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u8, D::Error> {
        let bits = u8::deserialize(deserializer)?;
        CudaScalarValue::F4E2M1FN(bits).validate().map_err(serde::de::Error::custom)?;
        Ok(bits)
    }
}

/// Validated `serde` codec rejecting non-zero upper padding bits on 6-bit [`CudaScalarValue::F6E2M3FN`] storage bytes.
#[cfg(any(feature = "cutile", feature = "xla"))]
mod f6e2m3fn_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::CudaScalarValue;

    /// Serializes a validated 6-bit `f6e2m3fn` storage byte.
    pub(super) fn serialize<S: Serializer>(bits: &u8, serializer: S) -> Result<S::Ok, S::Error> {
        CudaScalarValue::F6E2M3FN(*bits).validate().map_err(serde::ser::Error::custom)?;
        bits.serialize(serializer)
    }

    /// Deserializes and validates a 6-bit `f6e2m3fn` storage byte.
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u8, D::Error> {
        let bits = u8::deserialize(deserializer)?;
        CudaScalarValue::F6E2M3FN(bits).validate().map_err(serde::de::Error::custom)?;
        Ok(bits)
    }
}

/// Validated `serde` codec rejecting non-zero upper padding bits on 6-bit [`CudaScalarValue::F6E3M2FN`] storage bytes.
#[cfg(any(feature = "cutile", feature = "xla"))]
mod f6e3m2fn_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::CudaScalarValue;

    /// Serializes a validated 6-bit `f6e3m2fn` storage byte.
    pub(super) fn serialize<S: Serializer>(bits: &u8, serializer: S) -> Result<S::Ok, S::Error> {
        CudaScalarValue::F6E3M2FN(*bits).validate().map_err(serde::ser::Error::custom)?;
        bits.serialize(serializer)
    }

    /// Deserializes and validates a 6-bit `f6e3m2fn` storage byte.
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u8, D::Error> {
        let bits = u8::deserialize(deserializer)?;
        CudaScalarValue::F6E3M2FN(bits).validate().map_err(serde::de::Error::custom)?;
        Ok(bits)
    }
}

/// Bit-exact `serde` codec encoding `f32` values as `u32` bit patterns so non-finite payloads and signed zeros
/// roundtrip losslessly across formats such as JSON.
#[cfg(any(feature = "cutile", feature = "xla"))]
mod f32_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes `value` through its exact IEEE 754 `u32` bit pattern.
    pub(super) fn serialize<S: Serializer>(value: &f32, serializer: S) -> Result<S::Ok, S::Error> {
        value.to_bits().serialize(serializer)
    }

    /// Deserializes an `f32` from its exact IEEE 754 `u32` bit pattern.
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
        u32::deserialize(deserializer).map(f32::from_bits)
    }
}

/// Bit-exact `serde` codec encoding `f64` values as `u64` bit patterns so non-finite payloads and signed zeros
/// roundtrip losslessly across formats such as JSON.
#[cfg(any(feature = "cutile", feature = "xla"))]
mod f64_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes `value` through its exact IEEE 754 `u64` bit pattern.
    pub(super) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        value.to_bits().serialize(serializer)
    }

    /// Deserializes an `f64` from its exact IEEE 754 `u64` bit pattern.
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        u64::deserialize(deserializer).map(f64::from_bits)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    #[cfg(any(feature = "cutile", feature = "xla"))]
    use serde_json::json;

    #[cfg(feature = "cutile")]
    use ryft_core::{Add, ArrayType, DataType, ReferenceRead, ReferenceWrite};
    #[cfg(feature = "cutile")]
    use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess};

    use crate::ffi::CudaTensorMapDescriptor;
    use crate::tests::test_artifact;

    #[cfg(feature = "cutile")]
    use crate::kernels::cutile::CompiledKernel;
    #[cfg(feature = "cutile")]
    use crate::kernels::cutile::tests::{fixture_output_for, split_copy};

    use super::*;

    // Never pass these mock addresses or stream handles to a CUDA driver.

    /// Supplies an opaque device address for metadata comparisons and mock driver calls.
    pub(crate) fn test_device_pointer(address: usize) -> CudaDevicePointer<'static> {
        let pointer = NonNull::new(ptr::without_provenance_mut(address)).unwrap();
        CudaDevicePointer { pointer, owner: PhantomData }
    }

    /// Supplies an opaque, non-default stream identity for metadata comparisons and mock driver calls.
    pub(crate) fn test_stream(address: usize) -> CudaStream<'static> {
        assert!(address > 2);
        let handle = NonNull::new(ptr::without_provenance_mut(address)).unwrap();
        CudaStream { handle, owner: PhantomData }
    }

    /// Supplies a tensor map with recognizable contents for metadata comparisons and mock driver calls.
    pub(crate) fn test_tensor_map(address: usize) -> CudaTensorMap<'static> {
        CudaTensorMap::new(
            test_device_pointer(address),
            CudaTensorMapDescriptor(std::array::from_fn(|index| index as u64)),
        )
    }

    /// Supplies layouts that reach every documented limit.
    pub(crate) fn largest_layouts() -> [CudaTensorMapLayout; 2] {
        let extents = CudaTensorMapLayout::new(CudaScalarType::F32, [1 << 32; 5], [(1 << 40) - 16; 4], [8, 1, 1, 1, 1])
            .with_swizzle(CudaTensorMapSwizzle::Bytes32)
            .with_l2_promotion(CudaTensorMapL2Promotion::Bytes256)
            .with_fill(CudaTensorMapFill::NaN);

        // The driver rejects tiles beyond the size of shared memory, so only one dimension can have the largest extent.
        [extents, CudaTensorMapLayout::new(CudaScalarType::F32, [256, 256], [1024], [4, 256])]
    }

    /// Binds the dense vectors of [`split_copy`] to two synthetic device addresses.
    #[cfg(feature = "cutile")]
    pub(crate) fn shifted_copy(elements: i32, input: usize, output: usize) -> CudaKernelLaunch<'static> {
        CudaKernelLaunch::new(
            test_stream(42),
            [
                test_device_pointer(input).into(),
                elements.into(),
                1i32.into(),
                test_device_pointer(output).into(),
                elements.into(),
                1i32.into(),
            ],
        )
    }

    /// A subdivided sum and a copy with the same parameter declarations but different input reads.
    #[cfg(feature = "cutile")]
    pub(crate) fn split_sum(elements: usize, both: bool) -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::I64, [elements]);
        let input = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input.clone(), input, output]).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let left = references[0].read()?;
            let value = if both { left.add(&references[1].read()?)? } else { left };
            references[2].write(&value)
        })
        .unwrap()
    }

    /// Adds two vectors whose starts lie two elements to either side of the output. Both need snapshots.
    #[cfg(feature = "cutile")]
    pub(crate) fn shifted_sum() -> (CompiledKernel, CudaKernelLaunch<'static>) {
        let output = fixture_output_for(&split_sum(4097, true).verify().unwrap());
        let arguments = [0x1000000, 0x1000020, 0x1000010]
            .into_iter()
            .flat_map(|address| [CudaKernelArgument::from(test_device_pointer(address)), 4097i32.into(), 1i32.into()])
            .collect::<Vec<_>>();
        (output, CudaKernelLaunch::new(test_stream(42), arguments))
    }

    #[test]
    fn test_cuda_scalar_value_type() {
        for (value, expected) in [
            (CudaScalarValue::Bool(true), CudaScalarType::Bool),
            (CudaScalarValue::I8(1), CudaScalarType::I8),
            (CudaScalarValue::I16(1), CudaScalarType::I16),
            (CudaScalarValue::I32(1), CudaScalarType::I32),
            (CudaScalarValue::I64(1), CudaScalarType::I64),
            (CudaScalarValue::U8(1), CudaScalarType::U8),
            (CudaScalarValue::U16(1), CudaScalarType::U16),
            (CudaScalarValue::U32(1), CudaScalarType::U32),
            (CudaScalarValue::U64(1), CudaScalarType::U64),
            (CudaScalarValue::F4E2M1FN(1), CudaScalarType::F4E2M1FN),
            (CudaScalarValue::F6E2M3FN(1), CudaScalarType::F6E2M3FN),
            (CudaScalarValue::F6E3M2FN(1), CudaScalarType::F6E3M2FN),
            (CudaScalarValue::F8E3M4(1), CudaScalarType::F8E3M4),
            (CudaScalarValue::F8E4M3(1), CudaScalarType::F8E4M3),
            (CudaScalarValue::F8E4M3FN(1), CudaScalarType::F8E4M3FN),
            (CudaScalarValue::F8E4M3FNUZ(1), CudaScalarType::F8E4M3FNUZ),
            (CudaScalarValue::F8E4M3B11FNUZ(1), CudaScalarType::F8E4M3B11FNUZ),
            (CudaScalarValue::F8E5M2(1), CudaScalarType::F8E5M2),
            (CudaScalarValue::F8E5M2FNUZ(1), CudaScalarType::F8E5M2FNUZ),
            (CudaScalarValue::F8E5M3FNU(1), CudaScalarType::F8E5M3FNU),
            (CudaScalarValue::F8E8M0FNU(1), CudaScalarType::F8E8M0FNU),
            (CudaScalarValue::BF16(1), CudaScalarType::BF16),
            (CudaScalarValue::F16(1), CudaScalarType::F16),
            (CudaScalarValue::F32(1.0), CudaScalarType::F32),
            (CudaScalarValue::F64(1.0), CudaScalarType::F64),
        ] {
            assert_eq!(value.r#type(), expected);
        }
    }

    #[test]
    fn test_cuda_scalar_value_validate() {
        assert_eq!(CudaScalarValue::F4E2M1FN(0x0f).validate(), Ok(()));
        assert_eq!(CudaScalarValue::F6E2M3FN(0x3f).validate(), Ok(()));
        assert_eq!(CudaScalarValue::F6E3M2FN(0x3f).validate(), Ok(()));
        assert!(matches!(
            CudaScalarValue::F4E2M1FN(0x10).validate(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA `f4e2m1fn` scalar storage byte `0x10` has non-zero upper padding bits",
        ));
        assert!(matches!(
            CudaScalarValue::F6E2M3FN(0x40).validate(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA `f6e2m3fn` scalar storage byte `0x40` has non-zero upper padding bits",
        ));
        assert!(matches!(
            CudaScalarValue::F6E3M2FN(0x80).validate(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA `f6e3m2fn` scalar storage byte `0x80` has non-zero upper padding bits",
        ));
    }

    #[test]
    fn test_cuda_scalar_value_from() {
        assert_eq!(CudaScalarValue::from(true), CudaScalarValue::Bool(true));
        assert_eq!(CudaScalarValue::from(-5i8), CudaScalarValue::I8(-5));
        assert_eq!(CudaScalarValue::from(-5i16), CudaScalarValue::I16(-5));
        assert_eq!(CudaScalarValue::from(-5i32), CudaScalarValue::I32(-5));
        assert_eq!(CudaScalarValue::from(-5i64), CudaScalarValue::I64(-5));
        assert_eq!(CudaScalarValue::from(5u8), CudaScalarValue::U8(5));
        assert_eq!(CudaScalarValue::from(5u16), CudaScalarValue::U16(5));
        assert_eq!(CudaScalarValue::from(5u32), CudaScalarValue::U32(5));
        assert_eq!(CudaScalarValue::from(5u64), CudaScalarValue::U64(5));
        assert_eq!(CudaScalarValue::from(1.5f32), CudaScalarValue::F32(1.5));
        assert_eq!(CudaScalarValue::from(1.5f64), CudaScalarValue::F64(1.5));
        #[cfg(any(feature = "cutile", feature = "xla"))]
        {
            assert_eq!(CudaScalarValue::from(f4e2m1fn::from_bits(0x0f).unwrap()), CudaScalarValue::F4E2M1FN(0x0f));
            assert_eq!(CudaScalarValue::from(f6e2m3fn::from_bits(0x3f).unwrap()), CudaScalarValue::F6E2M3FN(0x3f));
            assert_eq!(CudaScalarValue::from(f6e3m2fn::from_bits(0x3f).unwrap()), CudaScalarValue::F6E3M2FN(0x3f));
            assert_eq!(CudaScalarValue::from(f8e3m4::from_bits(0x42)), CudaScalarValue::F8E3M4(0x42));
            assert_eq!(CudaScalarValue::from(f8e4m3::from_bits(0x42)), CudaScalarValue::F8E4M3(0x42));
            assert_eq!(CudaScalarValue::from(f8e4m3fn::from_bits(0x42)), CudaScalarValue::F8E4M3FN(0x42));
            assert_eq!(CudaScalarValue::from(f8e4m3fnuz::from_bits(0x42)), CudaScalarValue::F8E4M3FNUZ(0x42));
            assert_eq!(CudaScalarValue::from(f8e4m3b11fnuz::from_bits(0x42)), CudaScalarValue::F8E4M3B11FNUZ(0x42));
            assert_eq!(CudaScalarValue::from(f8e5m2::from_bits(0x42)), CudaScalarValue::F8E5M2(0x42));
            assert_eq!(CudaScalarValue::from(f8e5m2fnuz::from_bits(0x42)), CudaScalarValue::F8E5M2FNUZ(0x42));
            assert_eq!(CudaScalarValue::from(f8e5m3fnu::from_bits(0x42)), CudaScalarValue::F8E5M3FNU(0x42));
            assert_eq!(CudaScalarValue::from(f8e8m0fnu::from_bits(0x42)), CudaScalarValue::F8E8M0FNU(0x42));
            assert_eq!(CudaScalarValue::from(bf16::from_bits(0x3f80)), CudaScalarValue::BF16(0x3f80));
            assert_eq!(CudaScalarValue::from(f16::from_bits(0x3c00)), CudaScalarValue::F16(0x3c00));
        }
    }

    #[test]
    fn test_cuda_scalar_value_equality_hash_and_debug() {
        // Bit-exact comparison makes NaN values reflexive and distinguishes `-0.0` from `+0.0`.
        let nan_f32 = CudaScalarValue::F32(f32::from_bits(0x7fc0_0001));
        let other_nan_f32 = CudaScalarValue::F32(f32::from_bits(0x7fc0_0002));
        let nan_f64 = CudaScalarValue::F64(f64::from_bits(0x7ff8_0000_0000_0001));

        assert_eq!(format!("{nan_f32:?}"), "F32(NaN)");
        assert_eq!(nan_f32, nan_f32);
        assert_ne!(nan_f32, other_nan_f32);
        assert_eq!(nan_f64, nan_f64);
        assert_ne!(CudaScalarValue::F32(-0.0), CudaScalarValue::F32(0.0));
        assert_ne!(CudaScalarValue::F64(-0.0), CudaScalarValue::F64(0.0));
        assert_ne!(CudaScalarValue::U8(1), CudaScalarValue::F8E4M3FN(1));

        let map = HashMap::from([(nan_f32, "f32_nan"), (CudaScalarValue::F32(-0.0), "neg_zero")]);
        assert_eq!(map.get(&nan_f32), Some(&"f32_nan"));
        assert_eq!(map.get(&other_nan_f32), None);
        assert_eq!(map.get(&CudaScalarValue::F32(0.0)), None);
        assert_eq!(map.get(&CudaScalarValue::F32(-0.0)), Some(&"neg_zero"));
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_scalar_value_serde() {
        assert_eq!(serde_json::to_string(&CudaScalarValue::F32(-0.0)).unwrap(), r#"{"F32":2147483648}"#);
        for value in [
            CudaScalarValue::Bool(true),
            CudaScalarValue::I8(-8),
            CudaScalarValue::I16(-16),
            CudaScalarValue::I32(-42),
            CudaScalarValue::I64(-64),
            CudaScalarValue::U8(8),
            CudaScalarValue::U16(16),
            CudaScalarValue::U32(32),
            CudaScalarValue::U64(64),
            CudaScalarValue::F4E2M1FN(0x0f),
            CudaScalarValue::F6E2M3FN(0x3a),
            CudaScalarValue::F6E3M2FN(0x3b),
            CudaScalarValue::F8E3M4(0x71),
            CudaScalarValue::F8E4M3(0x72),
            CudaScalarValue::F8E4M3FN(0x73),
            CudaScalarValue::F8E4M3FNUZ(0x74),
            CudaScalarValue::F8E4M3B11FNUZ(0x75),
            CudaScalarValue::F8E5M2(0x76),
            CudaScalarValue::F8E5M2FNUZ(0x77),
            CudaScalarValue::F8E5M3FNU(0xfe),
            CudaScalarValue::F8E8M0FNU(0x78),
            CudaScalarValue::BF16(0x7fc1),
            CudaScalarValue::F16(0x7e01),
            CudaScalarValue::F32(-0.0),
            CudaScalarValue::F32(f32::INFINITY),
            CudaScalarValue::F32(f32::from_bits(0x7fc1_2345)),
            CudaScalarValue::F64(-0.0),
            CudaScalarValue::F64(f64::NEG_INFINITY),
            CudaScalarValue::F64(f64::from_bits(0x7ff8_1234_5678_9abc)),
        ] {
            let json = serde_json::to_string(&value).unwrap();
            assert_eq!(serde_json::from_str::<CudaScalarValue>(&json).unwrap(), value);
        }
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_scalar_value_serde_invalid_padding() {
        for (invalid, encoded, expected) in [
            (
                CudaScalarValue::F4E2M1FN(0x10),
                serde_json::json!({"F4E2M1FN": 16}),
                "CUDA `f4e2m1fn` scalar storage byte `0x10` has non-zero upper padding bits",
            ),
            (
                CudaScalarValue::F6E2M3FN(0x40),
                serde_json::json!({"F6E2M3FN": 64}),
                "CUDA `f6e2m3fn` scalar storage byte `0x40` has non-zero upper padding bits",
            ),
            (
                CudaScalarValue::F6E3M2FN(0x80),
                serde_json::json!({"F6E3M2FN": 128}),
                "CUDA `f6e3m2fn` scalar storage byte `0x80` has non-zero upper padding bits",
            ),
        ] {
            assert_eq!(serde_json::to_string(&invalid).unwrap_err().to_string(), expected);
            assert_eq!(serde_json::from_value::<CudaScalarValue>(encoded).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_cuda_device_pointer_from_c_api() {
        // SAFETY: The mock allocation identity is only compared on the host.
        assert_eq!(
            unsafe { CudaDevicePointer::from_c_api(ptr::without_provenance_mut(32)) },
            Ok(test_device_pointer(32)),
        );

        // SAFETY: Null addresses are rejected before constructing a pointer.
        assert!(matches!(
            unsafe { CudaDevicePointer::from_c_api(ptr::null_mut()) },
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel device pointer is a null pointer",
        ));
    }

    #[test]
    fn test_cuda_device_pointer_to_c_api() {
        // SAFETY: The mock address is only compared on the host.
        assert_eq!(unsafe { test_device_pointer(32).to_c_api() }, ptr::without_provenance_mut(32));
    }

    #[test]
    fn test_cuda_device_pointer_equality_hash_and_debug() {
        let pointer = test_device_pointer(32);
        let other = test_device_pointer(64);
        assert_eq!(pointer, pointer);
        assert_ne!(pointer, other);
        assert_eq!(HashMap::from([(pointer, 7)]).get(&pointer), Some(&7));
        assert_eq!(
            format!("{pointer:?}"),
            "CudaDevicePointer { pointer: 0x20, owner: PhantomData<&core::ffi::c_void> }",
        );
    }

    #[test]
    fn test_cuda_tensor_map_swizzle_permute_offset() {
        // Each entry is the position of the first chunks of successive groups of 128 bytes in units of 16 bytes.
        let chunks = |swizzle: CudaTensorMapSwizzle, count: u32| {
            let offsets = (0..8).map(|group| (0..count).map(|chunk| group * 128 + 16 * chunk).collect::<Vec<_>>());
            let chunk = |offset: u32| swizzle.permute_offset(offset) % 128 / 16;
            offsets.map(|offsets| offsets.into_iter().map(chunk).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        assert_eq!(chunks(CudaTensorMapSwizzle::None, 2), [[0, 1]; 8]);
        assert_eq!(
            chunks(CudaTensorMapSwizzle::Bytes32, 2),
            [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        );
        assert_eq!(
            chunks(CudaTensorMapSwizzle::Bytes64, 4),
            [
                [0, 1, 2, 3],
                [1, 0, 3, 2],
                [2, 3, 0, 1],
                [3, 2, 1, 0],
                [0, 1, 2, 3],
                [1, 0, 3, 2],
                [2, 3, 0, 1],
                [3, 2, 1, 0],
            ],
        );
        assert_eq!(chunks(CudaTensorMapSwizzle::Bytes128, 8)[3], [3, 2, 1, 0, 7, 6, 5, 4]);

        // The other bits do not change, and the documented formulas for rows agree.
        for offset in 0..2_048u32 {
            for (swizzle, span, divisor) in [
                (CudaTensorMapSwizzle::Bytes32, 32, 4),
                (CudaTensorMapSwizzle::Bytes64, 64, 2),
                (CudaTensorMapSwizzle::Bytes128, 128, 1),
            ] {
                let (row, chunk) = (offset / span, offset % span / 16);
                let expected = row * span + (chunk ^ (row / divisor % (span / 16))) * 16 + offset % 16;
                assert_eq!(swizzle.permute_offset(offset), expected);
                assert_eq!(swizzle.permute_offset(expected), offset);
            }
        }
    }

    #[test]
    fn test_cuda_tensor_map_layout_new() {
        assert_eq!(
            CudaTensorMapLayout::new(CudaScalarType::F32, [64, 32], [256], [16, 8]),
            CudaTensorMapLayout {
                element_type: CudaScalarType::F32,
                dimensions: [64, 32].into(),
                strides: [256].into(),
                tile: [16, 8].into(),
                swizzle: CudaTensorMapSwizzle::None,
                l2_promotion: CudaTensorMapL2Promotion::None,
                fill: CudaTensorMapFill::Zero,
            },
        );
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_tensor_map_layout_serde() {
        let layout = CudaTensorMapLayout::new(CudaScalarType::BF16, [128, 32], [256], [64, 8])
            .with_swizzle(CudaTensorMapSwizzle::Bytes128)
            .with_l2_promotion(CudaTensorMapL2Promotion::Bytes64)
            .with_fill(CudaTensorMapFill::NaN);
        let encoded = json!({
            "element_type": "BF16",
            "dimensions": [128, 32],
            "strides": [256],
            "tile": [64, 8],
            "swizzle": "Bytes128",
            "l2_promotion": "Bytes64",
            "fill": "NaN",
        });
        assert_eq!(serde_json::to_value(&layout).unwrap(), encoded);
        assert_eq!(serde_json::from_value::<CudaTensorMapLayout>(encoded.clone()).unwrap(), layout);

        let mut unknown = encoded;
        unknown["address"] = 16.into();
        assert!(serde_json::from_value::<CudaTensorMapLayout>(unknown).unwrap_err().is_data());
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_cuda_tensor_map_layout_validate_array() {
        let layout = |dimensions: &[u64], strides: &[u64]| {
            CudaTensorMapLayout::new(CudaScalarType::F32, dimensions, strides, vec![4; dimensions.len()])
        };

        // A dense array of shape `[4, 8, 16]` has row-major strides of 512 and 64 bytes and a size of 2,048 bytes.
        let shape = [4, 8, 16];
        for layout in [
            layout(&[16, 8, 4], &[64, 512]),
            layout(&[16, 4, 8], &[512, 64]),
            layout(&[8, 4, 2], &[64, 512]),
            layout(&[13, 8, 4], &[64, 512]),
            layout(&[16, 1, 1], &[(1 << 40) - 16, (1 << 40) - 16]),
        ] {
            assert_eq!(layout.validate_array("f32", &shape), Ok(()));
        }

        for (layout, element_type, shape, expected) in [
            (
                layout(&[16, 8, 4], &[64]),
                "f32",
                &shape[..],
                "the number of strides of a CUDA tensor map of rank 3 must be 2, got 1",
            ),
            (
                layout(&[16, 8, 4], &[64, 512]),
                "i32",
                &shape[..],
                "a CUDA tensor map of `f32` elements cannot describe an array of `i32` elements",
            ),
            (
                layout(&[16, 32], &[64]),
                "f32",
                &shape[..],
                "a CUDA tensor map of rank 2 cannot describe an array of rank 3",
            ),
            (
                layout(&[17, 8, 4], &[64, 512]),
                "f32",
                &shape[..],
                "a CUDA tensor map covers 2064 bytes, exceeding the 2048 bytes of its array",
            ),
            (
                // A store of the last tile also writes the 12 bytes after the array.
                layout(&[13], &[]),
                "f32",
                &[13],
                "a CUDA tensor map covers 64 bytes, exceeding the 52 bytes of its array",
            ),
            (
                layout(&[16, 8, 5], &[64, 512]),
                "f32",
                &shape[..],
                "a CUDA tensor map covers 2560 bytes, exceeding the 2048 bytes of its array",
            ),
            (
                layout(&[16, 8, 4], &[64, 528]),
                "f32",
                &shape[..],
                "a CUDA tensor map covers 2096 bytes, exceeding the 2048 bytes of its array",
            ),
            (
                layout(&[1 << 32; 5], &[(1 << 40) - 16; 4]),
                "f32",
                &[1; 5][..],
                "a CUDA tensor map covers 18889465926822836305984 bytes, exceeding the 4 bytes of its array",
            ),
        ] {
            assert!(
                matches!(
                    layout.validate_array(element_type, shape),
                    Err(Error::InvalidArgument { ref message, .. }) if message == expected,
                ),
                "{:?}",
                layout.validate_array(element_type, shape),
            );
        }
    }

    #[test]
    fn test_cuda_tensor_map_layout_validate() {
        let layout = |element_type| CudaTensorMapLayout::new(element_type, [64, 32], [256], [16, 8]);
        for (element_type, format) in [
            (CudaScalarType::U16, 1),
            (CudaScalarType::U32, 2),
            (CudaScalarType::I32, 3),
            (CudaScalarType::U64, 4),
            (CudaScalarType::I64, 5),
            (CudaScalarType::F16, 6),
            (CudaScalarType::F32, 7),
            (CudaScalarType::F64, 8),
            (CudaScalarType::BF16, 9),
            (CudaScalarType::U8, 0),
        ] {
            assert_eq!(layout(element_type).validate(16), Ok(format));
        }

        for layout in largest_layouts() {
            assert_eq!(layout.validate(16), Ok(7));
        }

        let matrix = |dimensions: [u64; 2], stride: u64, tile: [u32; 2]| {
            CudaTensorMapLayout::new(CudaScalarType::F32, dimensions, [stride], tile)
        };
        let valid = matrix([64, 32], 256, [16, 8]);
        for (layout, address, expected) in [
            (layout(CudaScalarType::I8), 16, "CUDA tensor maps do not support `i8` elements"),
            (
                CudaTensorMapLayout::new(CudaScalarType::F32, [], [], []),
                16,
                "CUDA tensor maps support 1 to 5 dimensions, got 0",
            ),
            (
                CudaTensorMapLayout::new(CudaScalarType::F32, [4; 6], [16; 5], [4; 6]),
                16,
                "CUDA tensor maps support 1 to 5 dimensions, got 6",
            ),
            (
                CudaTensorMapLayout::new(CudaScalarType::F32, [64, 32], [4, 256], [16, 8]),
                16,
                "the number of strides of a CUDA tensor map of rank 2 must be 1, got 2",
            ),
            (
                CudaTensorMapLayout::new(CudaScalarType::F32, [64, 32], [256], [16]),
                16,
                "the number of tile dimensions of a CUDA tensor map of rank 2 must be 2, got 1",
            ),
            (
                layout(CudaScalarType::U32).with_fill(CudaTensorMapFill::NaN),
                16,
                "a CUDA tensor map with NaN fill requires floating-point elements, got `u32`",
            ),
            (valid.clone(), 8, "a CUDA tensor map requires an array aligned to 16 bytes"),
            (matrix([64, 0], 256, [16, 8]), 16, "CUDA tensor map dimension 1 must be between 1 and 2^32, got 0"),
            (
                matrix([(1 << 32) + 1, 32], 256, [16, 8]),
                16,
                "CUDA tensor map dimension 0 must be between 1 and 2^32, got 4294967297",
            ),
            (
                matrix([64, 32], 260, [16, 8]),
                16,
                "the stride of CUDA tensor map dimension 1 must be a multiple of 16 bytes below 2^40, got 260",
            ),
            (
                matrix([64, 32], 1 << 40, [16, 8]),
                16,
                "the stride of CUDA tensor map dimension 1 must be a multiple of 16 bytes below 2^40, got \
                 1099511627776",
            ),
            (
                matrix([64, 32], 256, [16, 257]),
                16,
                "CUDA tensor map tile dimension 1 must be between 1 and 256, got 257",
            ),
            (
                matrix([64, 32], 256, [3, 8]),
                16,
                "the innermost dimension of a CUDA tensor map tile must span a multiple of 16 bytes, got 12",
            ),
            (
                valid.with_swizzle(CudaTensorMapSwizzle::Bytes32),
                16,
                "the innermost dimension of a CUDA tensor map tile spans 64 bytes, exceeding its 32-byte swizzle",
            ),
        ] {
            assert!(
                matches!(layout.validate(address), Err(Error::InvalidArgument { message, .. }) if message == expected),
                "{expected}",
            );
        }
    }

    #[test]
    fn test_cuda_tensor_map_pointer() {
        assert_eq!(test_tensor_map(32).pointer(), test_device_pointer(32));
    }

    #[test]
    fn test_cuda_kernel_argument_type() {
        let pointer = test_device_pointer(32);
        assert_eq!(CudaKernelArgument::DevicePointer(pointer).r#type(), CudaKernelParameterType::DevicePointer);
        assert_eq!(
            CudaKernelArgument::Scalar(CudaScalarValue::I32(-1)).r#type(),
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
        );
        assert_eq!(CudaKernelArgument::TensorMap(test_tensor_map(32)).r#type(), CudaKernelParameterType::TensorMap);
    }

    #[test]
    fn test_cuda_kernel_argument_device_pointer() {
        let pointer = test_device_pointer(32);
        assert_eq!(CudaKernelArgument::DevicePointer(pointer).device_pointer(), Some(pointer));
        assert_eq!(CudaKernelArgument::Scalar(CudaScalarValue::U64(32)).device_pointer(), None);
        assert_eq!(CudaKernelArgument::TensorMap(test_tensor_map(32)).device_pointer(), Some(pointer));
    }

    #[test]
    fn test_cuda_kernel_argument_parameter_pointer() {
        /// Checks the exact bytes copied by the driver and their alignment and location within the launch frame.
        fn check_argument<T: Copy + std::fmt::Debug + PartialEq>(argument: CudaKernelArgument, expected: T) {
            let launch = CudaKernelLaunch::new(test_stream(16), [argument]);
            let argument = &launch.arguments()[0];
            let value = argument.parameter_pointer().cast::<T>();
            let start = ptr::from_ref(argument).addr();
            assert!(value.is_aligned());
            assert!(value.addr() >= start && value.addr() + size_of::<T>() <= start + size_of_val(argument));

            // SAFETY: Each case supplies the native storage type or an integer of the same width for its bits. The
            // launch frame owns the aligned, initialized argument storage through this read.
            assert_eq!(unsafe { value.read() }, expected);
        }

        check_argument(
            CudaKernelArgument::DevicePointer(test_device_pointer(32)),
            ptr::without_provenance_mut::<c_void>(32),
        );

        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::Bool(false)), 0u8);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::Bool(true)), 1u8);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::I8(-7)), -7i8);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::I16(-513)), -513i16);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::I32(i32::MIN)), i32::MIN);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::I64(i64::MIN)), i64::MIN);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::U8(0x81)), 0x81u8);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::U16(0x8102)), 0x8102u16);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::U32(0x8123_4567)), 0x8123_4567u32);
        check_argument(
            CudaKernelArgument::Scalar(CudaScalarValue::U64(0x8123_4567_89ab_cdef)),
            0x8123_4567_89ab_cdefu64,
        );
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::F4E2M1FN(0x0d)), 0x0du8);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::F6E2M3FN(0x35)), 0x35u8);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::F6E3M2FN(0x35)), 0x35u8);

        for value in [
            CudaScalarValue::F8E3M4(0x81),
            CudaScalarValue::F8E4M3(0x81),
            CudaScalarValue::F8E4M3FN(0x81),
            CudaScalarValue::F8E4M3FNUZ(0x81),
            CudaScalarValue::F8E4M3B11FNUZ(0x81),
            CudaScalarValue::F8E5M2(0x81),
            CudaScalarValue::F8E5M2FNUZ(0x81),
            CudaScalarValue::F8E5M3FNU(0x81),
            CudaScalarValue::F8E8M0FNU(0x81),
        ] {
            check_argument(CudaKernelArgument::Scalar(value), 0x81u8);
        }

        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::BF16(0x7fc1)), 0x7fc1u16);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::F16(0x7e01)), 0x7e01u16);
        check_argument(CudaKernelArgument::Scalar(CudaScalarValue::F32(f32::from_bits(0x7fc1_2345))), 0x7fc1_2345u32);
        check_argument(
            CudaKernelArgument::Scalar(CudaScalarValue::F64(f64::from_bits(0x7ff8_1234_5678_9abc))),
            0x7ff8_1234_5678_9abcu64,
        );

        let map = test_tensor_map(32);
        check_argument(CudaKernelArgument::TensorMap(map), map.descriptor);

        // Launches without tensor maps also pay for this size.
        assert_eq!(size_of::<CudaKernelArgument>(), 144);
    }

    #[test]
    fn test_cuda_kernel_argument_from() {
        let pointer = test_device_pointer(32);
        assert_eq!(CudaKernelArgument::from(pointer), CudaKernelArgument::DevicePointer(pointer));
        assert_eq!(
            CudaKernelArgument::from(CudaScalarValue::U8(9)),
            CudaKernelArgument::Scalar(CudaScalarValue::U8(9)),
        );
        let map = test_tensor_map(32);
        assert_eq!(CudaKernelArgument::from(map), CudaKernelArgument::TensorMap(map));
        assert_eq!(CudaKernelArgument::from(true), CudaKernelArgument::Scalar(CudaScalarValue::Bool(true)));
        assert_eq!(CudaKernelArgument::from(-8i8), CudaKernelArgument::Scalar(CudaScalarValue::I8(-8)));
        assert_eq!(CudaKernelArgument::from(-16i16), CudaKernelArgument::Scalar(CudaScalarValue::I16(-16)));
        assert_eq!(CudaKernelArgument::from(42i32), CudaKernelArgument::Scalar(CudaScalarValue::I32(42)));
        assert_eq!(CudaKernelArgument::from(-64i64), CudaKernelArgument::Scalar(CudaScalarValue::I64(-64)));
        assert_eq!(CudaKernelArgument::from(8u8), CudaKernelArgument::Scalar(CudaScalarValue::U8(8)));
        assert_eq!(CudaKernelArgument::from(16u16), CudaKernelArgument::Scalar(CudaScalarValue::U16(16)));
        assert_eq!(CudaKernelArgument::from(32u32), CudaKernelArgument::Scalar(CudaScalarValue::U32(32)));
        assert_eq!(CudaKernelArgument::from(64u64), CudaKernelArgument::Scalar(CudaScalarValue::U64(64)));

        let nan_f32 = f32::from_bits(0x7fc1_2345);
        let nan_f64 = f64::from_bits(0x7ff8_1234_5678_9abc);
        assert_eq!(CudaKernelArgument::from(nan_f32), CudaKernelArgument::Scalar(CudaScalarValue::F32(nan_f32)));
        assert_eq!(CudaKernelArgument::from(nan_f64), CudaKernelArgument::Scalar(CudaScalarValue::F64(nan_f64)));
        #[cfg(any(feature = "cutile", feature = "xla"))]
        {
            assert_eq!(
                CudaKernelArgument::from(f8e4m3fn::from_bits(0x42)),
                CudaKernelArgument::Scalar(CudaScalarValue::F8E4M3FN(0x42)),
            );
            assert_eq!(
                CudaKernelArgument::from(bf16::from_bits(0x3f80)),
                CudaKernelArgument::Scalar(CudaScalarValue::BF16(0x3f80)),
            );
            assert_eq!(
                CudaKernelArgument::from(f16::from_bits(0x3c00)),
                CudaKernelArgument::Scalar(CudaScalarValue::F16(0x3c00)),
            );
        }
    }

    #[test]
    fn test_cuda_kernel_argument_equality_hash_and_debug() {
        let argument = CudaKernelArgument::Scalar(CudaScalarValue::I32(-1));
        let nan_argument = CudaKernelArgument::from(f32::from_bits(0x7fc0_0001));
        assert_eq!(argument, argument);
        assert_eq!(nan_argument, nan_argument);
        assert_ne!(argument, CudaKernelArgument::Scalar(CudaScalarValue::I32(1)));
        assert_eq!(HashMap::from([(nan_argument, 7)]).get(&nan_argument), Some(&7));
        assert_eq!(format!("{argument:?}"), "Scalar(I32(-1))");
    }

    #[test]
    fn test_cuda_stream_from_c_api() {
        // SAFETY: The mock stream identity is only compared on the host.
        assert_eq!(unsafe { CudaStream::from_c_api(ptr::without_provenance_mut(16)) }, Ok(test_stream(16)));

        // SAFETY: Null and default stream handles are rejected before constructing a stream.
        assert!(matches!(
            unsafe { CudaStream::from_c_api(ptr::null_mut()) },
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA stream handle is a null pointer",
        ));
        for address in [1, 2] {
            assert!(matches!(
                unsafe { CudaStream::from_c_api(ptr::without_provenance_mut(address)) },
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA default stream handles are unsupported",
            ));
        }
    }

    #[test]
    fn test_cuda_stream_to_c_api() {
        // SAFETY: The mock handle is only compared on the host.
        assert_eq!(unsafe { test_stream(16).to_c_api() }, ptr::without_provenance_mut(16));
    }

    #[test]
    fn test_cuda_stream_equality_hash_and_debug() {
        let stream = test_stream(16);
        let other = test_stream(32);
        assert_eq!(stream, stream);
        assert_ne!(stream, other);
        assert_eq!(HashMap::from([(stream, 7)]).get(&stream), Some(&7));
        assert_eq!(format!("{stream:?}"), "CudaStream { handle: 0x10, owner: PhantomData<&core::ffi::c_void> }");
    }

    #[test]
    fn test_cuda_kernel_launch_new() {
        let arguments = vec![CudaKernelArgument::from(-7i32)];
        let launch = CudaKernelLaunch::new(test_stream(16), arguments.clone());
        assert_eq!(launch.stream(), test_stream(16));
        assert_eq!(launch.arguments.as_ref(), arguments);
    }

    #[test]
    fn test_cuda_kernel_launch_stream() {
        let launch = CudaKernelLaunch::new(test_stream(16), Vec::new());
        assert_eq!(launch.stream(), test_stream(16));
    }

    #[test]
    fn test_cuda_kernel_launch_arguments() {
        let arguments = vec![CudaKernelArgument::from(7u32), CudaKernelArgument::from(1.5f64)];
        assert_eq!(CudaKernelLaunch::new(test_stream(16), arguments.clone()).arguments(), arguments);
        assert_eq!(CudaKernelLaunch::new(test_stream(16), Vec::new()).arguments(), &[]);
    }

    #[test]
    fn test_cuda_kernel_launch_validate() {
        let artifact = test_artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::I32)]);
        let launch = CudaKernelLaunch::new(test_stream(16), vec![CudaKernelArgument::from(-1i32)]);
        assert_eq!(launch.validate(&artifact), Ok(()));
        assert_eq!(CudaKernelLaunch::new(test_stream(16), Vec::new()).validate(&test_artifact(Vec::new())), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launch_validate_parameter_count() {
        let artifact = test_artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::I32)]);
        assert!(matches!(
            CudaKernelLaunch::new(test_stream(16), Vec::new()).validate(&artifact),
            Err(Error::InvalidArgument { message, .. })
                if message == "invalid argument count for CUDA kernel `test_kernel`: expected 1, got 0",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_validate_parameter_type() {
        let artifact = test_artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::I32)]);
        let launch = CudaKernelLaunch::new(test_stream(16), vec![CudaKernelArgument::from(1u32)]);
        assert!(matches!(
            launch.validate(&artifact),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel `test_kernel` parameter 0 expects `i32` but received `u32`",
        ));

        let artifact = test_artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::F16)]);
        let launch =
            CudaKernelLaunch::new(test_stream(16), vec![CudaKernelArgument::Scalar(CudaScalarValue::BF16(0x3f80))]);
        assert!(matches!(
            launch.validate(&artifact),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel `test_kernel` parameter 0 expects `f16` but received `bf16`",
        ));

        // A descriptor in device memory is an ordinary array and cannot replace one passed by value.
        let artifact = test_artifact(vec![CudaKernelParameterType::TensorMap]);
        assert_eq!(CudaKernelLaunch::new(test_stream(16), [test_tensor_map(32).into()]).validate(&artifact), Ok(()));
        assert!(matches!(
            CudaKernelLaunch::new(test_stream(16), [test_device_pointer(32).into()]).validate(&artifact),
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `test_kernel` parameter 0 expects `tensor_map` but received `device_pointer`",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_validate_scalar_bits() {
        let artifact = test_artifact(vec![CudaKernelParameterType::Scalar(CudaScalarType::F4E2M1FN)]);
        let launch =
            CudaKernelLaunch::new(test_stream(16), vec![CudaKernelArgument::Scalar(CudaScalarValue::F4E2M1FN(0x10))]);
        assert!(matches!(
            launch.validate(&artifact),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA `f4e2m1fn` scalar storage byte `0x10` has non-zero upper padding bits",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_validate_pointer_alignment() {
        let artifact = test_artifact(vec![
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
            CudaKernelParameterType::DevicePointer,
        ]);
        let launch = CudaKernelLaunch::new(test_stream(16), [1i32.into(), test_device_pointer(0x1004).into()]);
        assert_eq!(launch.validate(&artifact), Ok(()));
        assert_eq!(launch.validate(&artifact.clone().with_pointer_alignment(4).unwrap()), Ok(()));

        let artifact = artifact.with_pointer_alignment(16).unwrap();
        let aligned = CudaKernelLaunch::new(test_stream(16), [1i32.into(), test_device_pointer(0x1000).into()]);
        assert_eq!(aligned.validate(&artifact), Ok(()));
        assert!(matches!(
            launch.validate(&artifact),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel `test_kernel` parameter 1 requires a device pointer aligned to 16 bytes",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_clone_equality_hash_and_debug() {
        let launch = CudaKernelLaunch::new(test_stream(16), [CudaKernelArgument::from(f32::NAN)]);
        let cloned = launch.clone();
        let other = CudaKernelLaunch::new(test_stream(16), [CudaKernelArgument::from(1.0f32)]);

        assert_eq!(launch, cloned);
        assert_ne!(launch, other);
        assert_eq!(HashMap::from([(launch.clone(), 9)]).get(&cloned), Some(&9));
        assert_eq!(
            format!("{other:?}"),
            format!("CudaKernelLaunch {{ stream: {:?}, arguments: [Scalar(F32(1.0))] }}", test_stream(16)),
        );
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_launch_parameters_new() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact();
        let size = 2 * 1024 * 1024;
        let base = 0x1000000;

        // Copy in reverse order for a right shift, and skip the copy at exactly one section of displacement.
        for (input, destination, order, scratch) in [
            (base, base + 16, [3, 2, 1, 0], size),
            (base + size - 16, base, [0, 1, 2, 3], size),
            (base, base + size, [3, 2, 1, 0], 0),
        ] {
            let launch = shifted_copy(1 << 20, input, destination);
            launch.validate(artifact).unwrap();
            let mut parameters = CudaLaunchParameters::new(artifact, &launch).unwrap();
            assert_eq!(parameters.scratch_bytes(), scratch);
            assert_eq!(parameters.section_count(), 4);

            for (section, index) in order.into_iter().enumerate() {
                let source = (input + index * size) as u64;
                let copies = parameters.bind(0x100000, section).collect::<Vec<_>>();
                assert_eq!(copies, if scratch == 0 { vec![] } else { vec![(0x100000, source, size)] });

                // SAFETY: Both slots point to live host storage in the prepared frame until the next binding.
                unsafe {
                    let slots = parameters.as_mut_ptr();
                    assert_eq!(*(*slots).cast::<u64>(), if scratch == 0 { source } else { 0x100000 });
                    assert_eq!(*(*slots.add(3)).cast::<u64>(), (destination + index * size) as u64);
                }
            }
        }

        // A caller-supplied grid no longer proves the original correspondence between blocks and addresses.
        let dimensions = artifact.launch_dimensions().with_grid([512, 1, 1]).unwrap();
        let launch = shifted_copy(1 << 20, base, base + 16);
        let parameters = CudaLaunchParameters::new(&artifact.with_launch_dimensions(dimensions), &launch).unwrap();
        assert_eq!(parameters.section_count(), 1);
        assert_eq!(parameters.scratch_bytes(), 4 * size);
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_launch_parameters_new_snapshot_alignment() {
        let output = fixture_output_for(&split_copy(1 << 20).verify().unwrap());
        let artifact = output.artifact().clone().with_pointer_alignment(512).unwrap();
        let base = 0x1000000;

        // Both pointers are aligned, but the overlapping sections require temporary storage.
        let launch = shifted_copy(1 << 20, base, base + 512);
        assert_eq!(launch.validate(&artifact), Ok(()));
        assert!(matches!(
            CudaLaunchParameters::new(&artifact, &launch),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA input snapshots support alignment up to 256 bytes, but kernel \
                               `ryft_cutile_kernel` requires 512 bytes",
        ));

        // A shift of one section needs no temporary storage and preserves the alignment.
        let launch = shifted_copy(1 << 20, base, base + (1 << 21));
        let parameters = CudaLaunchParameters::new(&artifact, &launch).unwrap();
        assert_eq!(parameters.section_count(), 4);
        assert_eq!(parameters.scratch_bytes(), 0);

        // At 4 MiB alignment, rebasing by the 2 MiB section size would itself violate the contract.
        let artifact = artifact.with_pointer_alignment(1 << 22).unwrap();
        let launch = shifted_copy(1 << 20, base, base + (1 << 22));
        assert_eq!(launch.validate(&artifact), Ok(()));
        assert!(matches!(
            CudaLaunchParameters::new(&artifact, &launch),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA input snapshots support alignment up to 256 bytes, but kernel \
                               `ryft_cutile_kernel` requires 4194304 bytes",
        ));
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_launch_parameters_bind_padded_snapshots() {
        let (output, launch) = shifted_sum();
        launch.validate(output.artifact()).unwrap();
        let mut parameters = CudaLaunchParameters::new(output.artifact(), &launch).unwrap();
        assert_eq!(parameters.section_count(), 1);

        // One element past 32 KiB leaves 248 bytes of padding before the second 256-byte aligned snapshot.
        let bytes = 4097 * size_of::<i64>();
        let second = 0x100000 + 32 * 1024 + 256;
        assert_eq!(parameters.scratch_bytes(), bytes + 248 + bytes);
        assert_eq!(
            parameters.bind(0x100000, 0).collect::<Vec<_>>(),
            [(0x100000, 0x1000000, bytes), (second, 0x1000020, bytes)],
        );

        // SAFETY: The two input slots point to live host storage for the bound device addresses.
        unsafe {
            assert_eq!(*parameters.pointers[0].cast::<u64>(), 0x100000);
            assert_eq!(*parameters.pointers[3].cast::<u64>(), second);
        }
        assert_eq!(parameters.pointers[6], launch.arguments()[6].parameter_pointer());
    }
}
