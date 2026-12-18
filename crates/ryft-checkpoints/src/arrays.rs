//! Inspect a checkpoint and read only the arrays or slices you need.
//!
//! An [`ArrayCheckpoint`] lets you look up an array by name before reading any of its elements. Its [`ArrayDescriptor`]
//! tells you what the checkpoint stores. An [`ArraySpecification`] describes the parameter you want after decoding.
//! Importers and handlers use one specification per parameter to describe a parameterized structure.
//!
//! Use [`ArrayCheckpoint::read`] to load a host [`Array`] or [`ArrayCheckpoint::read_leading`] to load a range along
//! the first dimension. For example, if a layer stacks the projections of many experts in one array, you can upload one
//! expert's projection at a time without holding the whole stack in host memory.
//!
//! The `safetensors` feature provides `SafetensorsCheckpoint` and the `zarr` feature provides `ZarrCheckpoint`. Both
//! expose the same logical bytes through [`ArrayCheckpoint::read_bytes`], even when an array spans several files.

use std::ops::Range;

#[cfg(any(feature = "zarr", test))]
use std::borrow::Cow;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use ryft_core::{Array, ArrayAddressing, ArrayType, DataType, Parameter};

#[cfg(any(feature = "safetensors", feature = "zarr", test))]
use ryft_core::Typed;
#[cfg(any(feature = "zarr", test))]
use ryft_core::decode_logical_bytes;

use crate::CheckpointError;

#[cfg(any(feature = "safetensors", feature = "zarr"))]
use crate::CheckpointOperationContext;
#[cfg(any(feature = "safetensors", feature = "zarr"))]
use crate::formats::for_each_chunk_range;
#[cfg(any(feature = "safetensors", feature = "zarr"))]
use crate::memory::Budget;

/// Describes one array as stored in an [`ArrayCheckpoint`], including its name, element [`DataType`], shape and byte
/// range. The range locates the array in the checkpoint's logical data section. A format that splits arrays across
/// files can assign virtual ranges in array order.
///
/// When Ryft saves a structure, it uses the displayed path from [`ParameterMetadata`](crate::ParameterMetadata) as the
/// array name. For a vector of two weights named `$.0`, the descriptor might give the element type `DataType::F32`,
/// shape `[2]` and byte range `0..8`.
///
/// The array format supplies these descriptors even if the checkpoint has no Ryft `_METADATA` file. For example, an
/// Inkling 2 checkpoint can store a projection `w` as packed [`NVFP4`](crate::codecs::nvfp4) weights. Each byte holds
/// two weights, so a row of 16 weights occupies 8 `U8` elements in `w`. The checkpoint has a separate descriptor for
/// each of `w`, `w_scale`, `w_amax` and `w_outer_scale_denominator`. One [`ArraySpecification`] describes the parameter
/// decoded from all four arrays.
///
/// In JSON, `data_type` is the [`DataType`] variant name and `byte_range` is `[start, end]`,
/// with an exclusive end. Like [`Self::new`], deserialization leaves the byte range unchecked.
/// [`Manifest::from_json`](crate::Manifest::from_json) checks that the range holds exactly the declared elements.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrayDescriptor {
    /// Name of the array, which is unique within its checkpoint.
    name: String,

    /// Element data type.
    data_type: DataType,

    /// Extent of each dimension in order. A scalar has an empty shape.
    shape: Vec<usize>,

    /// Half-open byte range in the checkpoint's logical data section.
    #[serde(serialize_with = "serialize_byte_range", deserialize_with = "deserialize_byte_range")]
    byte_range: Range<u64>,
}

impl ArrayDescriptor {
    /// Creates an [`ArrayDescriptor`] without checking the byte range. [`ArrayCheckpoint`] implementations must verify
    /// that `byte_range` holds exactly the elements described by `data_type` and `shape`.
    #[inline]
    pub fn new<N: Into<String>, S: Into<Vec<usize>>>(
        name: N,
        data_type: DataType,
        shape: S,
        byte_range: Range<u64>,
    ) -> Self {
        Self { name: name.into(), data_type, shape: shape.into(), byte_range }
    }

    /// Returns the name of this array.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the element [`DataType`].
    #[inline]
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the extent of each dimension in order, or an empty slice for a scalar.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the half-open range in the checkpoint's logical data section. [`ArrayCheckpoint::read_bytes`] counts
    /// from this array's first byte, so use `0..descriptor.byte_count()` to read it all.
    #[inline]
    pub fn byte_range(&self) -> Range<u64> {
        self.byte_range.clone()
    }

    /// Returns the number of elements, or [`None`] if the count overflows `usize`. A scalar has one element. A zero
    /// extent in any dimension makes the count zero.
    #[inline]
    pub fn element_count(&self) -> Option<usize> {
        element_count(&self.shape)
    }

    /// Returns the length of this array's byte range. An empty or reversed range has length zero.
    #[inline]
    pub fn byte_count(&self) -> u64 {
        self.byte_range.end.saturating_sub(self.byte_range.start)
    }

    /// Returns the dense, static [`ArrayType`] of the host [`Array`] that [`ArrayCheckpoint::read`] returns.
    #[inline]
    pub fn array_type(&self) -> ArrayType {
        ArrayType::new_static(self.data_type, self.shape.clone())
    }

    /// Rejects reversed ranges and checks that the range holds exactly the bytes required by the shape and data type.
    pub(crate) fn validate_byte_range(&self) -> Result<(), CheckpointError> {
        let Range { start, end } = self.byte_range;
        if start > end {
            return Err(CheckpointError::InvalidArray {
                name: self.name.clone(),
                message: format!("byte range {start}..{end} ends before it starts"),
            });
        }

        let expected_byte_count = array_byte_count(self.data_type, &self.shape).ok_or_else(|| {
            CheckpointError::InvalidArray { name: self.name.clone(), message: "byte count overflows".to_string() }
        })?;

        if self.byte_count() != expected_byte_count {
            return Err(CheckpointError::InvalidArray {
                name: self.name.clone(),
                message: format!(
                    "byte range {}..{} holds {} bytes but `{}` elements of shape {:?} occupy {} bytes",
                    start,
                    end,
                    self.byte_count(),
                    self.data_type,
                    self.shape,
                    expected_byte_count,
                ),
            });
        }

        Ok(())
    }

    /// Checks that this array contains the requested range and returns its length if it fits in a host buffer. Both
    /// offsets are relative to the first byte of the array.
    pub(crate) fn validate_read_range(&self, range: &Range<u64>) -> Result<usize, CheckpointError> {
        let Range { start, end } = *range;
        if start > end || end > self.byte_count() {
            return Err(CheckpointError::InvalidArray {
                name: self.name.clone(),
                message: format!(
                    "byte range {}..{} is not within the {} bytes of the array",
                    start,
                    end,
                    self.byte_count(),
                ),
            });
        }

        if end - start > isize::MAX as u64 {
            return Err(CheckpointError::InvalidArray {
                name: self.name.clone(),
                message: format!("byte range {start}..{end} is too large for a host buffer"),
            });
        }

        Ok((end - start) as usize)
    }
}

/// Pairs a checkpoint array name with the expected [`ArrayType`] of the parameter after decoding or conversion.
///
/// For example, the [`ArrayDescriptor`] for an Inkling 2 projection `w` might describe 8 packed `U8` elements per row.
/// The specification for `w` requests 16 `F32` values per row. The importer uses the packed weights and their scales to
/// [decode](crate::codecs::decode_nvfp4) one parameter with that type.
///
/// Converting an [`ArrayDescriptor`] to a specification keeps its name and dense, static array type and drops the byte
/// range. Use [`Self::new`] when the parameter needs a different type. Importers, exporters and initializers can share
/// the same structure of specifications.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArraySpecification {
    /// Name of the checkpoint array for this parameter.
    name: String,

    /// Expected parameter type after any decoding or conversion.
    r#type: ArrayType,
}

impl ArraySpecification {
    /// Pairs `name` in the checkpoint with the [`ArrayType`] of the decoded parameter.
    #[inline]
    pub fn new<N: Into<String>>(name: N, r#type: ArrayType) -> Self {
        Self { name: name.into(), r#type }
    }

    /// Returns the name of the checkpoint array for this parameter.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the expected parameter type after any decoding or conversion.
    #[inline]
    pub fn r#type(&self) -> &ArrayType {
        &self.r#type
    }

    /// Checks that the produced array matches the type used to lay out the checkpoint.
    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    pub(crate) fn validate_array(&self, array: &Array) -> Result<(), CheckpointError> {
        if array.r#type().as_ref() != self.r#type() {
            return Err(CheckpointError::InvalidArray {
                name: self.name.clone(),
                message: format!(
                    "the produced array has type `{}` but its specification has type `{}`",
                    array.r#type(),
                    self.r#type,
                ),
            });
        }
        Ok(())
    }
}

impl Parameter for ArraySpecification {}

impl From<&ArrayDescriptor> for ArraySpecification {
    #[inline]
    fn from(descriptor: &ArrayDescriptor) -> Self {
        Self::new(descriptor.name(), descriptor.array_type())
    }
}

/// A collection of named arrays on durable storage.
///
/// Implementations check descriptors and require unique names when opening the checkpoint. They read the elements on
/// demand, so a later read can still fail if a file is missing or truncated or an element has an invalid encoding.
pub trait ArrayCheckpoint {
    /// Returns all [`ArrayDescriptor`]s in logical byte range order without reading array contents.
    fn arrays(&self) -> &[ArrayDescriptor];

    /// Looks up an array's [`ArrayDescriptor`] by name. Returns [`None`] if the array is absent.
    fn array(&self, name: &str) -> Option<&ArrayDescriptor>;

    /// Returns the temporary bytes that a read of `name` needs in addition to its destination. For example, decoding a
    /// compressed chunk can require a whole chunk of scratch space even for a one-byte read. Callers leave this space
    /// in the read budget for the format to reserve. The default is zero.
    #[inline]
    fn read_scratch_bytes(&self, name: &str) -> usize {
        let _ = name;
        0
    }

    /// Reads a half-open byte range relative to the first byte of the named array. The logical bytes represent
    /// little-endian elements in row-major order, even if the format splits the array across files. The range
    /// can start or end inside an element. Use [`Self::read`] to decode a complete array.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::UnknownArray`] for an unknown name, [`CheckpointError::InvalidArray`] for a reversed
    /// or out-of-bounds range or a length that exceeds the host buffer limit, and [`CheckpointError::Io`] if the read
    /// fails.
    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError>;

    /// Copies ranges of the named array into `bytes` in iterator order. Offsets start at the array's first byte.
    /// The lengths must add up to exactly `bytes.len()`. Empty ranges contribute no bytes.
    ///
    /// The default implementation calls [`Self::read_bytes`] for each range. Formats can combine adjacent reads or
    /// issue independent reads concurrently. Repeated and overlapping ranges still contribute their bytes each time.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::read_bytes`]. Returns [`CheckpointError::InvalidArray`] if a read returns the
    /// wrong byte count or [`CheckpointError::InvalidArgument`] if the ranges do not exactly fill `bytes`. A failure
    /// can leave the destination partially filled.
    fn read_ranges_into(
        &self,
        name: &str,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        mut bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let array = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        for range in ranges {
            let count = array.validate_read_range(&range)?;
            let (buffer, rest) = bytes.split_at_mut_checked(count).ok_or_else(|| CheckpointError::InvalidArgument {
                message: "the byte ranges must exactly fill the destination".to_string(),
            })?;

            let data = self.read_bytes(name, range)?;
            if data.len() != count {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: format!("expected to read {} bytes but received {}", count, data.len()),
                });
            }

            buffer.copy_from_slice(&data);

            bytes = rest;
        }

        if !bytes.is_empty() {
            return Err(CheckpointError::InvalidArgument {
                message: "the byte ranges must exactly fill the destination".to_string(),
            });
        }

        Ok(())
    }

    /// Reads the complete named array into a dense host [`Array`] in native byte order.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::read_bytes`] and returns [`CheckpointError::Program`] if the bytes do not encode
    /// a valid array of the declared type.
    fn read(&self, name: &str) -> Result<Array, CheckpointError> {
        let descriptor = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let bytes = self.read_bytes(name, 0..descriptor.byte_count())?;
        Ok(Array::new(descriptor.array_type(), convert_byte_order(bytes, descriptor.data_type()))?)
    }

    /// Reads a range of entries along the first dimension into a host [`Array`]. The leading extent becomes the length
    /// of `range`. All other extents stay the same.
    ///
    /// For example, reading `1..3` from a stack of shape `[3, 1, 2]` returns the last two entries with shape
    /// `[2, 1, 2]`. Reading `2..2` returns an empty array of shape `[0, 1, 2]`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::read`]. A rank-0 array has no leading dimension, so any range returns
    /// [`CheckpointError::InvalidArray`]. A reversed or out-of-bounds range returns the same error.
    fn read_leading(&self, name: &str, range: Range<usize>) -> Result<Array, CheckpointError> {
        let descriptor = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let Some((&leading_extent, trailing_shape)) = descriptor.shape().split_first() else {
            return Err(CheckpointError::InvalidArray {
                name: name.to_string(),
                message: "a rank-0 array has no leading axis to read a range of".to_string(),
            });
        };

        if range.start > range.end || range.end > leading_extent {
            return Err(CheckpointError::InvalidArray {
                name: name.to_string(),
                message: format!(
                    "leading axis range {}..{} is not within the leading extent {}",
                    range.start, range.end, leading_extent,
                ),
            });
        }

        // Validation guarantees that each entry has the same byte count. With a zero leading extent, only `0..0` is
        // valid and both byte offsets are zero.
        let entry_byte_count = if leading_extent == 0 { 0 } else { descriptor.byte_count() / leading_extent as u64 };
        let bytes =
            self.read_bytes(name, range.start as u64 * entry_byte_count..range.end as u64 * entry_byte_count)?;

        let mut shape = Vec::with_capacity(descriptor.shape().len());
        shape.push(range.end - range.start);
        shape.extend_from_slice(trailing_shape);
        let array_type = ArrayType::new_static(descriptor.data_type(), shape);

        Ok(Array::new(array_type, convert_byte_order(bytes, descriptor.data_type()))?)
    }
}

/// Keeps each descriptor compact by writing just the two offsets.
fn serialize_byte_range<S: Serializer>(range: &Range<u64>, serializer: S) -> Result<S::Ok, S::Error> {
    [range.start, range.end].serialize(serializer)
}

/// Reads the start and exclusive end of the byte range.
fn deserialize_byte_range<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Range<u64>, D::Error> {
    let [start, end] = <[u64; 2]>::deserialize(deserializer)?;
    Ok(start..end)
}

/// Counts the elements of a shape. A zero extent makes the product zero even if an earlier partial product overflows.
fn element_count(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |count, &extent| count.checked_mul(extent))
}

/// Returns the number of logical bytes of a dense array, or [`None`] if its element or byte count overflows.
pub(crate) fn array_byte_count(data_type: DataType, shape: &[usize]) -> Option<u64> {
    (element_count(shape)? as u64).checked_mul(ArrayAddressing::element_byte_width_for_data_type(data_type) as u64)
}

/// Validates and returns the logical elements in little-endian row-major order. A synchronous writer can borrow dense
/// row-major storage on a little-endian host. Otherwise, the returned buffer omits holes and padding and converts the
/// byte order as needed.
#[cfg(any(feature = "zarr", test))]
pub(crate) fn little_endian_bytes(array: &Array) -> Result<Cow<'_, [u8]>, CheckpointError> {
    let addressing = ArrayAddressing::new(array.r#type().into_owned())?;
    let bytes = array.storage_bytes();
    if cfg!(target_endian = "little") && addressing.is_dense_row_major() {
        addressing.validate_storage_bytes(bytes)?;
        return Ok(Cow::Borrowed(bytes));
    }

    let bytes = decode_logical_bytes(addressing.r#type(), bytes)?;
    Ok(Cow::Owned(convert_byte_order(bytes, addressing.r#type().data_type())))
}

/// Streams the entire array to a sequential writer in logical row-major order.
#[cfg(any(feature = "safetensors", all(test, feature = "zarr")))]
pub(crate) fn write_little_endian_bytes(
    context: &CheckpointOperationContext,
    array: &Array,
    write: impl FnMut(u64, &[u8]) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let shape = array.r#type().static_dimensions().unwrap();
    write_little_endian_chunks(context, array, &shape, 0, write)
}

/// Streams one chunk at a time, passing logical byte offsets to `write` and leaving edge padding to the writer. Dense
/// little-endian arrays need no scratch space. Otherwise, gather whole elements in one reusable buffer, leaving room
/// for the writer's scratch space and any multipart upload.
#[cfg(any(feature = "safetensors", feature = "zarr"))]
pub(crate) fn write_little_endian_chunks(
    context: &CheckpointOperationContext,
    array: &Array,
    chunk_shape: &[usize],
    writer_scratch: usize,
    mut write: impl FnMut(u64, &[u8]) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    const MAXIMUM_CHUNK_BYTES: usize = 8 << 20;

    let addressing = ArrayAddressing::new(array.r#type().into_owned())?;
    let bytes = array.storage_bytes();

    addressing.validate_storage_bytes(bytes)?;

    if addressing.logical_byte_len() == 0 {
        return Ok(());
    }

    let dense = cfg!(target_endian = "little") && addressing.is_dense_row_major();
    let width = addressing.element_byte_width();
    let limit = if dense {
        MAXIMUM_CHUNK_BYTES
    } else {
        Budget::Write
            .limit(context)
            .saturating_sub(writer_scratch)
            .min(Budget::Write.capacity(context).div_ceil(2))
            .min(MAXIMUM_CHUNK_BYTES)
    };

    let elements = (limit / width).max(1).min(addressing.element_count()).min(element_count(chunk_shape).unwrap_or(0));
    let scratch = if dense { 0 } else { elements * width };

    // Hold space for one scratch buffer across all writes. Each iteration refills the same allocation.
    let _reservation = Budget::Write.reserve(context, scratch)?;
    let mut buffer = Vec::with_capacity(scratch);
    for_each_chunk_range(&addressing, chunk_shape, |_, range| {
        let range = range.start as usize / width..range.end as usize / width;
        for start in (range.start..range.end).step_by(elements) {
            context.validate_not_canceled()?;
            let end = start.saturating_add(elements).min(range.end);
            let chunk = if dense {
                &bytes[start * width..end * width]
            } else {
                buffer.clear();
                for element in start..end {
                    buffer.extend_from_slice(&bytes[addressing.byte_range_for_flat_index(element)]);
                }
                convert_byte_order_in_place(&mut buffer, addressing.r#type().data_type());
                &buffer
            };
            write((start * width) as u64, chunk)?;
        }
        Ok(())
    })
}

/// Converts between native and little-endian order in either direction.
pub(crate) fn convert_byte_order(mut bytes: Vec<u8>, data_type: DataType) -> Vec<u8> {
    convert_byte_order_in_place(&mut bytes, data_type);
    bytes
}

/// Converts whole elements in a reusable buffer between native and little-endian order.
pub(crate) fn convert_byte_order_in_place(bytes: &mut [u8], data_type: DataType) {
    if cfg!(target_endian = "big") {
        // Reverse the bytes of each component separately so the real component stays first.
        let width =
            ArrayAddressing::element_byte_width_for_data_type(data_type) / if data_type.is_complex() { 2 } else { 1 };
        if width > 1 {
            bytes.chunks_exact_mut(width).for_each(<[u8]>::reverse);
        }
    }
}

/// [Safetensors tags](https://docs.rs/safetensors/latest/safetensors/tensor/enum.Dtype.html) used in safetensors
/// headers and Zarr attributes for raw data types. For example, safetensors stores [`DataType::F8E4M3FN`] as `F8_E4M3`.
#[cfg(any(feature = "safetensors", feature = "zarr"))]
const DATA_TYPE_TAGS: &[(DataType, &str)] = &[
    (DataType::Boolean, "BOOL"),
    (DataType::I8, "I8"),
    (DataType::I16, "I16"),
    (DataType::I32, "I32"),
    (DataType::I64, "I64"),
    (DataType::U8, "U8"),
    (DataType::U16, "U16"),
    (DataType::U32, "U32"),
    (DataType::U64, "U64"),
    (DataType::F8E4M3FN, "F8_E4M3"),
    (DataType::F8E5M2, "F8_E5M2"),
    (DataType::F8E8M0FNU, "F8_E8M0"),
    (DataType::BF16, "BF16"),
    (DataType::F16, "F16"),
    (DataType::F32, "F32"),
    (DataType::F64, "F64"),
    (DataType::C64, "C64"),
];

/// Returns the Ryft [`DataType`] for a safetensors tag, or [`None`] for an unknown tag.
#[cfg(any(feature = "safetensors", feature = "zarr"))]
pub(crate) fn data_type_from_tag(tag: &str) -> Option<DataType> {
    DATA_TYPE_TAGS.iter().find_map(|&(data_type, name)| (name == tag).then_some(data_type))
}

/// Returns the safetensors tag of `data_type`, or [`None`] if the type has no tag.
#[cfg(any(feature = "safetensors", feature = "zarr"))]
pub(crate) fn data_type_tag(data_type: DataType) -> Option<&'static str> {
    DATA_TYPE_TAGS.iter().find_map(|&(r#type, tag)| (r#type == data_type).then_some(tag))
}

#[cfg(test)]
pub(crate) mod tests {
    #[cfg(feature = "safetensors")]
    use std::collections::BTreeMap;
    #[cfg(feature = "safetensors")]
    use std::io::Cursor;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "safetensors")]
    use ryft_core::bf16;
    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use ryft_core::{Layout, StridedLayout};

    use crate::formats::tests::TestFormat;
    use crate::{ArrayFormat, CheckpointPath};

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use crate::MemoryLimits;
    #[cfg(feature = "safetensors")]
    use crate::{SafetensorsCheckpoint, write_safetensors};

    use super::*;

    /// Builds an in-memory safetensors checkpoint with a `BF16` matrix, a rank-3 `F32` array and a `U8` scalar.
    #[cfg(feature = "safetensors")]
    pub(crate) fn test_checkpoint() -> SafetensorsCheckpoint<Cursor<Vec<u8>>> {
        let arrays = vec![
            (
                "matrix".to_string(),
                Array::from_elements(
                    ArrayType::new_static(DataType::BF16, [2, 2]),
                    &[1.0f32, 2.0, 3.0, 4.0].map(bf16::from_f32),
                )
                .unwrap(),
            ),
            (
                "stack".to_string(),
                Array::from_elements(
                    ArrayType::new_static(DataType::F32, [3, 1, 2]),
                    &[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0],
                )
                .unwrap(),
            ),
            ("scalar".to_string(), Array::scalar(7u8).unwrap()),
        ];

        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();
        SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "memory").unwrap()
    }

    /// Simulates a checkpoint that contains the descriptor but has lost all the array data.
    pub(crate) struct ShortReadCheckpoint(ArrayDescriptor);

    impl ShortReadCheckpoint {
        /// Advertises the full range of `array` even though every read returns zero bytes.
        pub(crate) fn new(array: ArrayDescriptor) -> Self {
            Self(array)
        }
    }

    impl ArrayCheckpoint for ShortReadCheckpoint {
        fn arrays(&self) -> &[ArrayDescriptor] {
            std::slice::from_ref(&self.0)
        }

        fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
            (self.0.name() == name).then_some(&self.0)
        }

        fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
            let _ = (name, byte_range);
            Ok(Vec::new())
        }
    }

    #[test]
    fn test_array_descriptor_new() {
        let descriptor = ArrayDescriptor::new("weights", DataType::BF16, [2, 3], 8..20);
        assert_eq!(descriptor.name(), "weights");
        assert_eq!(descriptor.data_type(), DataType::BF16);
        assert_eq!(descriptor.shape(), &[2, 3]);
        assert_eq!(descriptor.byte_range(), 8..20);
        assert_eq!(descriptor.element_count(), Some(6));
        assert_eq!(descriptor.byte_count(), 12);
        assert_eq!(descriptor.array_type(), ArrayType::new_static(DataType::BF16, [2, 3]));
    }

    #[test]
    fn test_array_descriptor_serialization() {
        let descriptor = ArrayDescriptor::new("weights", DataType::F8E4M3FN, [2, 3], 4..10);
        let json = r#"{"name":"weights","data_type":"F8E4M3FN","shape":[2,3],"byte_range":[4,10]}"#;
        assert_eq!(serde_json::to_string(&descriptor).unwrap(), json);
        assert_eq!(serde_json::from_str::<ArrayDescriptor>(json).unwrap(), descriptor);
    }

    #[test]
    fn test_array_descriptor_element_count() {
        // A zero extent makes the array empty even if multiplying the preceding extents would overflow.
        assert_eq!(ArrayDescriptor::new("scalar", DataType::F32, [], 0..4).element_count(), Some(1));
        assert_eq!(ArrayDescriptor::new("huge", DataType::U8, [usize::MAX, 2], 0..0).element_count(), None);
        assert_eq!(ArrayDescriptor::new("empty", DataType::U8, [usize::MAX, 2, 0], 0..0).element_count(), Some(0));
    }

    #[test]
    fn test_array_descriptor_validate_read_range() {
        // A small slice can fit in a host buffer even when the entire array cannot.
        let end = isize::MAX as u64 + 1;
        let array = ArrayDescriptor::new("large", DataType::U8, [end as usize], 0..end);
        assert_eq!(array.validate_read_range(&(end - 1..end)), Ok(1));
        assert_eq!(
            array.validate_read_range(&(0..end)),
            Err(CheckpointError::InvalidArray {
                name: "large".to_string(),
                message: format!("byte range 0..{end} is too large for a host buffer"),
            }),
        );
    }

    #[test]
    fn test_array_specification_new() {
        let specification = ArraySpecification::new("weights", ArrayType::new_static(DataType::F32, [2]));
        assert_eq!(specification.name(), "weights");
        assert_eq!(specification.r#type(), &ArrayType::new_static(DataType::F32, [2]));
        let descriptor = ArrayDescriptor::new("weights", DataType::F32, [2], 4..12);
        assert_eq!(ArraySpecification::from(&descriptor), specification);
    }

    #[test]
    fn test_array_checkpoint_read_scratch_bytes() {
        let checkpoint = ShortReadCheckpoint::new(ArrayDescriptor::new("a", DataType::U8, [2], 0..2));
        assert_eq!(checkpoint.read_scratch_bytes("a"), 0);
    }

    #[test]
    fn test_array_checkpoint_read_ranges_into() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path());
        let values = Array::vector(vec![0f32, 1.0, 2.0]).unwrap();
        let specification = ArraySpecification::new("stack", ArrayType::new_static(DataType::F32, [3]));
        TestFormat.write(&path, &[specification], &mut |_| Ok(Cow::Borrowed(&values))).unwrap();
        let checkpoint = TestFormat.open(&path).unwrap();
        let ranges = [8..12, 4..4, 4..8];
        let mut bytes = [0; 8];
        assert_eq!(checkpoint.read_ranges_into("stack", &mut ranges.iter().cloned(), &mut bytes), Ok(()));
        assert_eq!(bytes.as_slice(), [2f32.to_le_bytes(), 1f32.to_le_bytes()].concat());

        let mismatch = Err(CheckpointError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        });
        assert_eq!(checkpoint.read_ranges_into("stack", &mut ranges.iter().cloned(), &mut [0; 7]), mismatch);
        assert_eq!(checkpoint.read_ranges_into("stack", &mut ranges.iter().cloned(), &mut [0; 9]), mismatch);
    }

    #[test]
    fn test_array_checkpoint_read_ranges_into_short_read() {
        let checkpoint = ShortReadCheckpoint::new(ArrayDescriptor::new("a", DataType::U8, [2], 0..2));
        assert_eq!(
            checkpoint.read_ranges_into("a", &mut std::iter::once(0..2), &mut [0; 2]),
            Err(CheckpointError::InvalidArray {
                name: "a".to_string(),
                message: "expected to read 2 bytes but received 0".to_string(),
            }),
        );
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_array_checkpoint_read() {
        let checkpoint = test_checkpoint();
        assert_eq!(
            checkpoint.read("stack"),
            Ok(Array::from_elements(
                ArrayType::new_static(DataType::F32, [3, 1, 2]),
                &[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0],
            )
            .unwrap()),
        );
        assert_eq!(checkpoint.read("scalar"), Ok(Array::scalar(7u8).unwrap()));

        assert_eq!(checkpoint.read("missing"), Err(CheckpointError::UnknownArray { name: "missing".to_string() }));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_array_checkpoint_read_leading() {
        let checkpoint = test_checkpoint();
        assert_eq!(
            checkpoint.read_leading("stack", 1..3),
            Ok(Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 2]), &[2.0f32, 3.0, 4.0, 5.0])
                .unwrap()),
        );
        assert_eq!(
            checkpoint.read_leading("stack", 2..2),
            Ok(Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0, 1, 2]), &[]).unwrap()),
        );

        assert_eq!(
            checkpoint.read_leading("stack", 2..4),
            Err(CheckpointError::InvalidArray {
                name: "stack".to_string(),
                message: "leading axis range 2..4 is not within the leading extent 3".to_string(),
            }),
        );
        assert_eq!(
            checkpoint.read_leading("scalar", 0..1),
            Err(CheckpointError::InvalidArray {
                name: "scalar".to_string(),
                message: "a rank-0 array has no leading axis to read a range of".to_string(),
            }),
        );
        assert_eq!(
            checkpoint.read_leading("missing", 0..1),
            Err(CheckpointError::UnknownArray { name: "missing".to_string() }),
        );
    }

    #[test]
    fn test_array_checkpoint_read_leading_zero_extent() {
        let array = ArrayDescriptor::new("empty", DataType::U8, [0, 2], 0..0);
        let expected = Array::new(array.array_type(), Vec::new()).unwrap();
        assert_eq!(ShortReadCheckpoint::new(array).read_leading("empty", 0..0), Ok(expected));
    }

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    #[test]
    fn test_write_little_endian_bytes() {
        let r#type =
            ArrayType::new_static(DataType::U16, [5]).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        let array = Array::from_elements(r#type, &[1u16, 2, 3, 4, 5]).unwrap();
        let mut chunks = Vec::new();
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(8));
        write_little_endian_bytes(&context, &array, |offset, bytes| {
            assert_eq!(Budget::Write.limit(&context), 4);
            chunks.push((offset, bytes.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(Budget::Write.limit(&context), 8);
        assert_eq!(chunks, vec![(0, vec![1, 0, 2, 0]), (4, vec![3, 0, 4, 0]), (8, vec![5, 0])]);

        // Cancellation during the first write must release the buffer before gathering another chunk.
        let result = write_little_endian_bytes(&context, &array, |offset, _| {
            assert_eq!(offset, 0);
            context.cancel();
            Ok(())
        });
        assert_eq!(result, Err(CheckpointError::Canceled));
        assert_eq!(Budget::Write.limit(&context), 8);

        // A single element cannot be gathered if the scratch space only fits one of its bytes.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(1));
        let result = write_little_endian_bytes(&context, &array, |_, _| panic!("wrote a partial element"));
        assert_eq!(
            result,
            Err(CheckpointError::InvalidArgument {
                message: "the checkpoint buffer needs 2 bytes but its limit allows 1".to_string(),
            }),
        );
    }

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    #[test]
    fn test_write_little_endian_chunks() {
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(16));
        let dense = ArrayType::new_static(DataType::U16, [3, 4]);
        let strided = dense.clone().with_layout(Layout::Strided(StridedLayout::new(vec![10, -2])));
        let values = (1u16..=12).collect::<Vec<_>>();

        // Both layouts must finish the left chunk before returning to column three of the first row.
        for r#type in [dense, strided] {
            let array = Array::from_elements(r#type, &values).unwrap();
            let mut writes = Vec::new();
            write_little_endian_chunks(&context, &array, &[2, 3], 10, |offset, bytes| {
                // Keep the writer's ten bytes live while copying the gathered elements.
                let _reservation = Budget::Write.reserve(&context, 10)?;
                writes.push((offset, bytes.to_vec()));
                Ok(())
            })
            .unwrap();

            assert_eq!(
                writes,
                vec![
                    (0, vec![1, 0, 2, 0, 3, 0]),
                    (8, vec![5, 0, 6, 0, 7, 0]),
                    (6, vec![4, 0]),
                    (14, vec![8, 0]),
                    (16, vec![9, 0, 10, 0, 11, 0]),
                    (22, vec![12, 0]),
                ],
            );
            assert_eq!(Budget::Write.limit(&context), 16);
        }
    }
}
