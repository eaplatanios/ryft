//! Named arrays on durable storage and read access to them.
//!
//! A [`Checkpoint`] exposes the arrays of one collection through [`ArrayDescriptor`]s and reads their contents on
//! demand, either completely or as a range of leading axis entries, so that large arrays (e.g., the stacked expert
//! projections of a mixture of experts layer) can be streamed to their destination without holding a second copy in
//! host memory. The `safetensors` and `zarr` features provide `SafetensorsCheckpoint` and `ZarrCheckpoint`. An
//! [`ArraySpecification`] names an array together with the type that a consumer expects it to have, and parameter
//! structures of specifications describe what importers and handlers read.

#[cfg(any(feature = "safetensors", feature = "zarr", test))]
use std::borrow::Cow;
use std::ops::Range;

use ryft_core::{Array, ArrayAddressing, ArrayType, DataType, Parameter};
#[cfg(any(feature = "safetensors", feature = "zarr", test))]
use ryft_core::{Typed, decode_logical_bytes};

use crate::CheckpointError;

// TODO(eaplatanios): Review this module.

/// Description of one array of a [`Checkpoint`], consisting of its name, its element [`DataType`], its shape, and the
/// byte range of its contents. A format with several files can assign virtual ranges in the order of its arrays.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArrayDescriptor {
    /// Name of the array, which is unique within its checkpoint.
    name: String,

    /// Data type of the elements of the array.
    data_type: DataType,

    /// Extents of the dimensions of the array.
    shape: Vec<usize>,

    /// Byte range of the array contents within the checkpoint's logical data section.
    byte_range: Range<u64>,
}

impl ArrayDescriptor {
    /// Creates a new [`ArrayDescriptor`]. [`Checkpoint`] implementations validate that `byte_range` holds exactly the
    /// elements that `data_type` and `shape` describe.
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

    /// Returns the data type of the elements of this array.
    #[inline]
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the extents of the dimensions of this array.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the byte range of this array within the checkpoint's logical data section.
    #[inline]
    pub fn byte_range(&self) -> Range<u64> {
        self.byte_range.clone()
    }

    /// Returns the number of elements of this array, or [`None`] if that number overflows `usize`.
    #[inline]
    pub fn element_count(&self) -> Option<usize> {
        element_count(&self.shape)
    }

    /// Returns the length of this array's byte range. An empty or reversed range has length zero.
    #[inline]
    pub fn byte_count(&self) -> u64 {
        self.byte_range.end.saturating_sub(self.byte_range.start)
    }

    /// Returns the dense static [`ArrayType`] of the host [`Array`] that [`Checkpoint::read`] materializes.
    #[inline]
    pub fn array_type(&self) -> ArrayType {
        ArrayType::new_static(self.data_type, self.shape.clone())
    }

    /// Validates that the byte range holds exactly the logical elements described by the shape and data type.
    pub(crate) fn validate_byte_range(&self) -> Result<(), String> {
        let Range { start, end } = self.byte_range;
        if start > end {
            return Err(format!("byte range {start}..{end} ends before it starts"));
        }

        let expected_byte_count =
            array_byte_count(self.data_type, &self.shape).ok_or_else(|| "byte count overflows".to_string())?;
        if self.byte_count() != expected_byte_count {
            return Err(format!(
                "byte range {start}..{end} holds {} bytes but `{}` elements of shape {:?} occupy \
                 {expected_byte_count} bytes",
                self.byte_count(),
                self.data_type,
                self.shape,
            ));
        }
        Ok(())
    }

    /// Checks a range relative to this array and returns its length as a host buffer size.
    pub(crate) fn validate_read_range(&self, range: &Range<u64>) -> Result<usize, CheckpointError> {
        let Range { start, end } = *range;
        if start > end || end > self.byte_count() {
            return Err(CheckpointError::InvalidArray {
                name: self.name.clone(),
                message: format!(
                    "byte range {start}..{end} is not within the {} bytes of the array",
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

/// Leaf of a parameter structure that describes where the leaf comes from and what it must look like once imported. A
/// structure of specifications is the single description of the parameters of a model that importers, exporters, and
/// initializers share. It names the checkpoint array of every leaf and states the [`ArrayType`] of the imported leaf,
/// which may differ from the stored type of the array when an importer decodes or converts the array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArraySpecification {
    /// Name of the checkpoint array that the leaf is imported from.
    name: String,

    /// Type of the imported leaf.
    r#type: ArrayType,
}

impl ArraySpecification {
    /// Creates a new [`ArraySpecification`] for a leaf of type `type` that is imported from the array named `name`.
    #[inline]
    pub fn new<N: Into<String>>(name: N, r#type: ArrayType) -> Self {
        Self { name: name.into(), r#type }
    }

    /// Returns the name of the checkpoint array that the leaf is imported from.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the type of the imported leaf.
    #[inline]
    pub fn r#type(&self) -> &ArrayType {
        &self.r#type
    }
}

impl From<&ArrayDescriptor> for ArraySpecification {
    #[inline]
    fn from(descriptor: &ArrayDescriptor) -> Self {
        Self::new(descriptor.name(), descriptor.array_type())
    }
}

impl Parameter for ArraySpecification {}

/// Named collection of arrays on durable storage. Implementations validate descriptors and require unique array names
/// when opening a checkpoint. Reads can still fail if a file is missing, truncated, or contains invalid elements.
pub trait Checkpoint {
    /// Returns the descriptors of all arrays of this checkpoint in the order of their byte ranges.
    fn arrays(&self) -> &[ArrayDescriptor];

    /// Returns the descriptor of the array named `name`, or [`None`] if this checkpoint has no such array.
    fn array(&self, name: &str) -> Option<&ArrayDescriptor>;

    /// Reads `byte_range` of the contents of the array named `name`, where the range is relative to the start of the
    /// array contents. The bytes are returned exactly as they are stored (i.e., as little-endian elements in row-major
    /// order).
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::UnknownArray`] if this checkpoint has no array named `name`,
    /// [`CheckpointError::InvalidArray`] if `byte_range` exceeds the array or the host buffer size limit, and
    /// [`CheckpointError::Io`] if the underlying storage cannot be read.
    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError>;

    /// Fills `bytes` with the concatenation of logical byte ranges of `name`, in order. The default implementation
    /// reads each range separately. A format can combine reads of ranges that are consecutive in storage.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::read_bytes`], [`CheckpointError::InvalidArray`] if a read returns the wrong number
    /// of bytes, or [`CheckpointError::InvalidArgument`] if the ranges do not exactly fill `bytes`. A failed read can
    /// leave the destination partially filled.
    fn read_ranges_into(
        &self,
        name: &str,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        mut bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let array = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        for range in ranges {
            let count = array.validate_read_range(&range)?;
            let (buffer, rest) = bytes.split_at_mut_checked(count).ok_or_else(invalid_read_length)?;
            let data = self.read_bytes(name, range)?;
            if data.len() != count {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: format!("expected to read {count} bytes but received {}", data.len()),
                });
            }
            buffer.copy_from_slice(&data);
            bytes = rest;
        }
        if !bytes.is_empty() {
            return Err(invalid_read_length());
        }
        Ok(())
    }

    /// Reads the complete array named `name` into a host [`Array`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::read_bytes`], and [`CheckpointError::Program`] if the stored bytes are not a valid
    /// encoding of the data type of the array.
    fn read(&self, name: &str) -> Result<Array, CheckpointError> {
        let descriptor = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let bytes = self.read_bytes(name, 0..descriptor.byte_count())?;
        Ok(Array::new(descriptor.array_type(), convert_byte_order(bytes, descriptor.data_type()))?)
    }

    /// Reads the entries `range` along the leading axis of the array named `name` into a host [`Array`] whose leading
    /// extent is the length of `range` and whose remaining extents are those of the array. This is how stacked arrays
    /// (e.g., one projection per expert) are streamed in bounded pieces.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::read`], and [`CheckpointError::InvalidArray`] if the array has rank 0 or if
    /// `range` does not lie within its leading extent.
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
                    "leading axis range {}..{} is not within the leading extent {leading_extent}",
                    range.start, range.end,
                ),
            });
        }

        // The descriptor was validated when the checkpoint was opened, so the byte count is an exact multiple of the
        // leading extent whenever that extent is not zero.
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

/// Counts the elements of a shape. A zero extent makes the product zero even if an earlier partial product overflows.
fn element_count(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |count, &extent| count.checked_mul(extent))
}

/// Reports a mismatch between the requested ranges and the destination of [`Checkpoint::read_ranges_into`].
pub(crate) fn invalid_read_length() -> CheckpointError {
    CheckpointError::InvalidArgument { message: "the byte ranges must exactly fill the destination".to_string() }
}

/// Returns the number of logical bytes of a dense array, or [`None`] if its element or byte count overflows.
pub(crate) fn array_byte_count(data_type: DataType, shape: &[usize]) -> Option<u64> {
    (element_count(shape)? as u64).checked_mul(ArrayAddressing::element_byte_width_for_data_type(data_type) as u64)
}

/// Validates and returns logical elements in little-endian row-major order. Dense arrays on little-endian hosts can
/// share their storage with a synchronous writer, while other layouts must omit any holes and padding.
#[cfg(any(feature = "safetensors", feature = "zarr", test))]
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

/// Converts between native and little-endian order in either direction.
pub(crate) fn convert_byte_order(mut bytes: Vec<u8>, data_type: DataType) -> Vec<u8> {
    if cfg!(target_endian = "big") {
        // Complex elements consist of two components that are swapped separately.
        let width =
            ArrayAddressing::element_byte_width_for_data_type(data_type) / if data_type.is_complex() { 2 } else { 1 };
        if width > 1 {
            bytes.chunks_exact_mut(width).for_each(<[u8]>::reverse);
        }
    }
    bytes
}

/// Safetensors tags shared by the format, manifests and leaf metadata.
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
    (DataType::BF16, "BF16"),
    (DataType::F16, "F16"),
    (DataType::F32, "F32"),
    (DataType::F64, "F64"),
    (DataType::C64, "C64"),
];

/// Returns the Ryft [`DataType`] for a safetensors tag, or [`None`] for an unknown tag.
pub(crate) fn data_type_from_tag(tag: &str) -> Option<DataType> {
    DATA_TYPE_TAGS.iter().find_map(|&(data_type, name)| (name == tag).then_some(data_type))
}

/// Returns the safetensors tag of `data_type`. Leaf metadata falls back to the Ryft name for types without a tag.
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

    #[cfg(feature = "safetensors")]
    use crate::{SafetensorsCheckpoint, write_safetensors};

    use super::*;

    /// Returns an in-memory safetensors checkpoint with a `bf16` matrix, an `f32` rank-3 array, and a `u8` scalar.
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

        // Rank-0 arrays hold one element, and element counts that overflow are reported rather than wrapped.
        assert_eq!(ArrayDescriptor::new("scalar", DataType::F32, [], 0..4).element_count(), Some(1));
        assert_eq!(ArrayDescriptor::new("huge", DataType::U8, [usize::MAX, 2], 0..0).element_count(), None);
        assert_eq!(ArrayDescriptor::new("empty", DataType::U8, [usize::MAX, 2, 0], 0..0).element_count(), Some(0));
    }

    #[test]
    fn test_array_specification_new() {
        let specification = ArraySpecification::new("weights", ArrayType::new_static(DataType::F32, [2]));
        assert_eq!(specification.name(), "weights");
        assert_eq!(specification.r#type(), &ArrayType::new_static(DataType::F32, [2]));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_checkpoint_read_ranges_into() {
        let checkpoint = test_checkpoint();
        let ranges = [8..12, 4..4, 4..8];
        let mut bytes = [0; 8];
        checkpoint.read_ranges_into("stack", &mut ranges.iter().cloned(), &mut bytes).unwrap();
        assert_eq!(bytes.as_slice(), [2f32.to_le_bytes(), 1f32.to_le_bytes()].concat());

        for length in [7, 9] {
            assert_eq!(
                checkpoint.read_ranges_into("stack", &mut ranges.iter().cloned(), &mut vec![0; length]),
                Err(invalid_read_length()),
            );
        }
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_checkpoint_read() {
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
    fn test_checkpoint_read_leading() {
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

        // Ranges outside the leading extent, rank-0 arrays, and unknown arrays are rejected.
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
}
