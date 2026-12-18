//! Read a chunk of a restored parameter. Host and device handlers both request ranges in the destination shape.
//! When a dimension changes, translate those ranges to the stored shape and skip every element outside the overlap.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use ryft_core::{Array, ArrayAddressing, ArrayType, ConvertElementType, DataType};

use crate::arrays::convert_byte_order;
use crate::filesystems::read_buffer;
use crate::{ArrayCheckpoint, ArrayDescriptor, CheckpointError, CheckpointOperationContext};

/// Returns the extra bytes needed per element while the destination is live. Conversion holds the source chunk
/// and, when resizing, one flag per element to distinguish padding from stored values.
pub(crate) fn conversion_bytes_per_element(stored: DataType, target: DataType, fill: Option<&Array>) -> usize {
    if stored == target {
        0
    } else {
        ArrayAddressing::element_byte_width_for_data_type(stored) + usize::from(fill.is_some())
    }
}

/// Returns the native bytes of `count` destination elements in range order. The caller validates the descriptor
/// and fill value, then reserves any [conversion space](conversion_bytes_per_element) alongside the output.
pub(crate) fn read_elements(
    checkpoint: &dyn ArrayCheckpoint,
    descriptor: &ArrayDescriptor,
    target: &ArrayType,
    fill: Option<&Array>,
    count: usize,
    ranges: &mut dyn Iterator<Item = Range<usize>>,
    context: &CheckpointOperationContext,
) -> Result<Vec<u8>, CheckpointError> {
    context.check_cancellation()?;
    let name = descriptor.name();
    let stored = descriptor.data_type();
    let width = ArrayAddressing::element_byte_width_for_data_type(stored);
    if count == 0 || width == 0 {
        return Ok(Vec::new());
    }

    let length = count.checked_mul(width).ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: "the source chunk byte count overflows".to_string(),
    })?;

    let mut padding = Vec::new();
    let data = if let Some(fill) = fill {
        let shape = target.static_dimensions().unwrap();
        let mut data = read_buffer(name, length)?;
        let scalar = if stored != target.data_type() {
            // A destination value such as 0.5 cannot always be represented by the stored element type.
            padding = read_buffer(name, count)?;
            None
        } else if cfg!(target_endian = "big") {
            Some(Cow::Owned(convert_byte_order(fill.logical_bytes(), stored)))
        } else {
            Some(Cow::Borrowed(fill.storage_bytes()))
        };

        let mut position = 0;
        for mut range in ranges {
            while !range.is_empty() {
                context.check_cancellation()?;
                let (source, elements) = span(descriptor.shape(), &shape, range.start);
                let size = range.len().min(elements);
                let destination = &mut data[position * width..(position + size) * width];
                if let Some(start) = source {
                    let start = start as u64 * width as u64;
                    let mut bytes = std::iter::once(start..start + destination.len() as u64);
                    checkpoint.read_ranges_into(name, &mut bytes, destination)?;
                } else if let Some(scalar) = &scalar {
                    for element in destination.chunks_exact_mut(width) {
                        element.copy_from_slice(scalar);
                    }
                } else {
                    padding[position..position + size].fill(1);
                }

                range.start += size;
                position += size;
            }
        }

        data
    } else {
        // Preserve the format's ability to combine strided reads and return a contiguous buffer directly.
        let width = width as u64;
        let mut ranges = ranges.map(|range| range.start as u64 * width..range.end as u64 * width).peekable();
        let first = ranges.peek().unwrap();
        if first.end - first.start == length as u64 {
            let data = checkpoint.read_bytes(name, first.clone())?;
            if data.len() != length {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: format!("expected to read {} bytes but received {}", length, data.len()),
                });
            }
            data
        } else {
            let mut data = read_buffer(name, length)?;
            checkpoint.read_ranges_into(name, &mut ranges, &mut data)?;
            data
        }
    };

    let data = convert_byte_order(data, stored);
    if stored == target.data_type() {
        return Ok(data);
    }

    let source = Array::new(ArrayType::new_static(stored, [count]), data)?;
    let bytes = source.convert_element_type(target.data_type())?.shared_storage_bytes().clone();
    let mut converted = Arc::unwrap_or_clone(bytes);
    if let Some(fill) = fill {
        let scalar = fill.storage_bytes();
        for (element, flag) in converted.chunks_exact_mut(scalar.len()).zip(padding) {
            if flag != 0 {
                element.copy_from_slice(scalar);
            }
        }
    }

    Ok(converted)
}

/// Returns the stored index corresponding to `index` and how many consecutive elements can be copied. A missing
/// index denotes a run of padding. Both shapes are static and have the same rank, and `index` lies in `target`.
fn span(stored: &[usize], target: &[usize], index: usize) -> (Option<usize>, usize) {
    if stored.contains(&0) {
        return (None, usize::MAX);
    }

    // Trailing axes of equal size occupy one contiguous span. The innermost changed axis ends the span at the
    // first element that either array lacks. If an outer coordinate lies outside the stored shape, the rest of
    // that entire block consists of padding.
    let mut source = Some(0);
    let mut length = usize::MAX;
    let mut stored_stride = 1;
    let mut target_stride = 1;
    for (&old, &new) in stored.iter().zip(target).rev() {
        let coordinate = index / target_stride % new;
        let offset = index % (new * target_stride);
        if coordinate >= old {
            source = None;
            length = new * target_stride - offset;
        } else {
            source = source.map(|start| start + coordinate * stored_stride);
            if old != new && length == usize::MAX {
                length = old.min(new) * target_stride - offset;
            }
        }
        stored_stride *= old;
        target_stride *= new;
    }

    (source, length)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::Typed;

    use crate::arrays::tests::ShortReadCheckpoint;
    use crate::formats::tests::TestFormat;
    use crate::tests::RecordingFileSystem;
    use crate::{ArrayFormat, ArraySpecification, CheckpointPath};

    use super::*;

    #[test]
    fn test_conversion_bytes_per_element() {
        let fill = Array::scalar(0.5f32).unwrap();
        assert_eq!(conversion_bytes_per_element(DataType::F32, DataType::F32, Some(&fill)), 0);
        assert_eq!(conversion_bytes_per_element(DataType::U16, DataType::F32, None), 2);
        assert_eq!(conversion_bytes_per_element(DataType::U16, DataType::F32, Some(&fill)), 3);
    }

    #[test]
    fn test_read_elements() {
        let temporary = tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path());
        let table = Array::matrix(3, 4, (1u16..=12).collect()).unwrap();
        let arrays = [ArraySpecification::new("table", table.r#type().into_owned())];
        TestFormat.write(&directory, &arrays, &mut |_| Ok(Cow::Borrowed(&table))).unwrap();
        let checkpoint = TestFormat.open(&directory).unwrap();
        let descriptor = checkpoint.array("table").unwrap();
        let file = temporary.path().join("array_0");

        // A strided shard starts inside the first row, skips a row and reaches the new last row. The fourth
        // column was truncated, so its bytes never appear in the read log.
        let target = ArrayType::new_static(DataType::U16, [4, 3]);
        let fill = Array::scalar(500u16).unwrap();
        let mut ranges = [1..3, 6..10].into_iter();
        assert_eq!(
            read_elements(checkpoint.as_ref(), descriptor, &target, Some(&fill), 6, &mut ranges, directory.context()),
            Ok(Array::vector(vec![2u16, 3, 9, 10, 11, 500]).unwrap().logical_bytes()),
        );
        assert_eq!(filesystem.take_reads(), vec![(file.clone(), 2..6), (file, 16..22)]);
    }

    #[test]
    fn test_read_elements_short_read() {
        let checkpoint = ShortReadCheckpoint::new(ArrayDescriptor::new("table", DataType::U8, [2], 0..2));
        let array = checkpoint.array("table").unwrap();
        let context = CheckpointOperationContext::default();
        let mut ranges = std::iter::once(0..2);
        assert_eq!(
            read_elements(&checkpoint, array, &array.array_type(), None, 2, &mut ranges, &context),
            Err(CheckpointError::InvalidArray {
                name: "table".to_string(),
                message: "expected to read 2 bytes but received 0".to_string(),
            }),
        );
    }

    #[test]
    fn test_span() {
        // Keep a full trailing dimension together. The middle axis grows from two rows to three and the
        // leading axis shrinks from three planes to two.
        let (stored, target) = ([3, 2, 4], [2, 3, 4]);
        assert_eq!(span(&stored, &target, 1), (Some(1), 7));
        assert_eq!(span(&stored, &target, 8), (None, 4));
        assert_eq!(span(&stored, &target, 13), (Some(9), 7));

        // An entire new plane is padding, even if its inner dimensions would cross several row boundaries.
        assert_eq!(span(&target, &stored, 17), (None, 7));
    }
}
