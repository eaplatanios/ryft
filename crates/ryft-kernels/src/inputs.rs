//! Contains functionality for transferring several read-only kernel inputs as a single byte vector.
//!
//! A [`KernelInputBatch`] fixes the types and order of the inputs. Pack each new set of host values with the same batch
//! and stage its inverse once before the kernel call. The kernel still receives its original typed inputs. The packed
//! vector carries no lengths, type tags or other metadata.

use std::ops::Range;

use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayAddressing, ArrayType, ConvertElementType, DataType, MAX_DIMENSION_EXTENT, Memory, ProgramError,
    Reshape, Slice, TypeError, Typed,
};

/// The ordered input types and byte ranges of one dense host transfer.
///
/// The encoding concatenates logical row-major array bytes without padding, least significant byte first within each
/// element. It preserves the bits of floating-point values, including NaN payloads and signed zeros. The sender and
/// receiver must agree on the batch, since the byte count alone cannot identify it.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ArrayType, DataType, ProgramError};
/// # use ryft_kernels::KernelInputBatch;
/// # fn example() -> Result<(), ProgramError> {
/// let batch = KernelInputBatch::new(vec![
///     ArrayType::scalar(DataType::U32),
///     ArrayType::new_static(DataType::I16, [2]),
/// ])?;
/// let count = Array::scalar(2u32)?;
/// let offsets = Array::vector(vec![7i16, -1])?;
/// let packed = batch.pack(&[&count, &offsets])?;
/// assert_eq!(packed.storage_bytes(), &[2, 0, 0, 0, 7, 0, 255, 255]);
/// assert_eq!(batch.unpack(&packed)?, vec![count, offsets]);
/// # Ok(())
/// # }
/// # example().unwrap();
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelInputBatch {
    /// Types in the same order as the host inputs and unpacked values.
    input_types: Vec<ArrayType>,

    /// `U8` vector with the aggregate byte count.
    packed_type: ArrayType,

    /// Exclusive byte ranges in the vector, including empty ranges for zero-element arrays.
    ranges: Vec<Range<usize>>,
}

impl KernelInputBatch {
    /// Checks a fixed signature and computes the byte range of each input.
    ///
    /// # Parameters
    ///
    ///   - `types`: Unplaced, statically shaped integer or real floating-point arrays with whole-byte elements.
    ///     Use default memory and no explicit layout or sharding. Scalars, zero-element arrays and the empty
    ///     signature are supported.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for unsupported types or metadata, or if any dimension, input size or
    /// aggregate size cannot be represented on the host or by the staged operations.
    pub fn new(types: Vec<ArrayType>) -> Result<Self, ProgramError> {
        let mut ranges = Vec::with_capacity(types.len());
        let mut start = 0usize;
        for (index, input) in types.iter().enumerate() {
            let data_type = input.data_type();
            if !(data_type.is_integer() || data_type.is_floating_point()) || !data_type.bit_width().is_multiple_of(8) {
                return Err(TypeError::invalid(format!(
                    "kernel input batch cannot reinterpret input {index} of element type `{data_type}` as bytes",
                ))
                .into());
            }

            if input.layout().is_some() || input.sharding().is_some() || input.memory() != Memory::Device {
                return Err(TypeError::invalid(format!(
                    "kernel input batch requires default memory and no layout or sharding for input {index}",
                ))
                .into());
            }

            let dimensions = input.static_dimensions().ok_or_else(|| {
                TypeError::invalid(format!("kernel input batch requires a static shape for input {index}"))
            })?;

            // A zero element count can otherwise conceal an unrepresentable extent on another axis.
            if dimensions.iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
                return Err(TypeError::invalid(format!(
                    "kernel input batch input {index} exceeds the maximum dimension extent",
                ))
                .into());
            }

            let bytes = ArrayAddressing::new(input.clone())?.logical_byte_len();
            let end = start
                .checked_add(bytes)
                .filter(|&end| end <= isize::MAX as usize)
                .ok_or_else(|| TypeError::invalid("kernel input batch byte count exceeds the host array limit"))?;
            ranges.push(start..end);
            start = end;
        }

        Ok(Self { input_types: types, packed_type: ArrayType::new_static(DataType::U8, [start]), ranges })
    }

    /// Returns the input types in packing order.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        &self.input_types
    }

    /// Returns the type of the single byte vector to transfer.
    #[inline]
    pub fn packed_type(&self) -> &ArrayType {
        &self.packed_type
    }

    /// Copies the inputs into one host vector in the order declared by [`Self::new`].
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Borrowed host arrays matching [`Self::input_types`] exactly.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an incorrect input count or any input whose type or storage size differs from
    /// the corresponding entry of [`Self::input_types`]. All inputs are checked before allocating the result.
    pub fn pack(&self, inputs: &[&Array]) -> Result<Array, ProgramError> {
        check_count!("input", inputs, self.input_types.len(), ProgramError);
        for (index, (array, expected)) in inputs.iter().zip(&self.input_types).enumerate() {
            let actual = array.r#type();
            if actual.as_ref() != expected {
                return Err(TypeError::invalid(format!(
                    "kernel input batch expected input {index} of type `{expected}` but got `{actual}`",
                ))
                .into());
            }

            if array.storage_bytes().len() != self.ranges[index].len() {
                return Err(TypeError::invalid(format!(
                    "kernel input batch expected {} bytes for input {} but got {}",
                    self.ranges[index].len(),
                    index,
                    array.storage_bytes().len(),
                ))
                .into());
            }
        }

        // The ranges partition a dense U8 vector. Every bit pattern is valid, so assembling the packet directly avoids
        // validating its contents again one byte at a time.
        let mut packet = Array::uninitialized(self.packed_type.clone())?;
        let bytes = packet.storage_bytes_mut();
        for (input, range) in inputs.iter().zip(&self.ranges) {
            bytes[range.clone()].copy_from_slice(input.storage_bytes());
        }

        Ok(packet)
    }

    /// Recovers the typed inputs using ordinary array operations, eagerly or while staging a program.
    ///
    /// Each wider element consumes a trailing axis of bytes in [`ConvertElementType::bitcast_element_type`].
    /// The bitcast has a zero derivative. No numerical conversion or host readback is required.
    ///
    /// # Parameters
    ///
    ///   - `packed`: A byte vector produced by [`Self::pack`] or a staged value representing that vector.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `packed` does not have exactly [`Self::packed_type`] or the value's domain rejects
    /// a slice, reshape, or bitcast.
    pub fn unpack<V>(&self, packed: &V) -> Result<Vec<V>, ProgramError>
    where
        V: Typed<Type = ArrayType> + Slice + Reshape + ConvertElementType,
    {
        let actual = packed.r#type();
        if actual.as_ref() != &self.packed_type {
            return Err(TypeError::invalid(format!(
                "kernel input batch expected packed type `{}` but got `{}`",
                self.packed_type, actual,
            ))
            .into());
        }
        self.input_types
            .iter()
            .zip(&self.ranges)
            .map(|(input, range)| {
                let data_type = input.data_type();
                let mut dimensions = input.static_dimensions().unwrap();
                let width = data_type.bit_width() / 8;
                if width > 1 {
                    dimensions.push(width);
                }
                let bytes = packed.slice_axis(0, range.start, range.end, 1)?.reshape(dimensions)?;
                if data_type == DataType::U8 { Ok(bytes) } else { bytes.bitcast_element_type(data_type) }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrType, ArrayIrValue, Dimension, DimensionBounds, DimensionVariable, Layout, LogicalMesh, MeshAxis,
        MeshAxisType, ParameterProjection, Sharding, ShardingDimension, StridedLayout, TracingContext, bf16,
    };

    use crate::calls::KernelTracer;
    use crate::operations::KernelOperation;

    use super::*;

    #[test]
    fn test_kernel_input_batch_new() {
        let batch = KernelInputBatch::new(vec![
            ArrayType::scalar(DataType::I8),
            ArrayType::new_static(DataType::U16, [0, 5]),
            ArrayType::new_static(DataType::U32, [2, 3]),
            ArrayType::scalar(DataType::F64),
        ])
        .unwrap();
        assert_eq!(batch.ranges, [0..1, 1..1, 1..25, 25..33]);
        assert_eq!(KernelInputBatch::new(vec![]).unwrap().ranges, Vec::<Range<usize>>::new());
    }

    #[test]
    fn test_kernel_input_batch_new_element_types() {
        for data_type in [
            DataType::Boolean,
            DataType::I4,
            DataType::U2,
            DataType::F6E2M3FN,
            DataType::C64,
            DataType::C128,
            DataType::Zero,
            DataType::Token,
        ] {
            assert_eq!(
                KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8), ArrayType::scalar(data_type)]),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch cannot reinterpret input 1 of element type `{data_type}` as bytes",
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_new_metadata() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        for input in [
            vector.clone().with_memory(Memory::Host { pinned: true }),
            vector.clone().with_sharding(sharding).unwrap(),
            vector.with_layout(Layout::Strided(StridedLayout::new(vec![8]))),
        ] {
            assert_eq!(
                KernelInputBatch::new(vec![input]),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel input batch requires default memory and no layout or sharding for input 0",
                ))),
            );
        }

        // The zero axis makes the element count known even though the shape is dynamic.
        let n = DimensionVariable::new("n", DimensionBounds::non_negative(Some(8)).unwrap());
        let input = ArrayType::from_dimensions(DataType::U32, &[Dimension::Static(0), n.into()]);
        assert_eq!(
            KernelInputBatch::new(vec![input]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch requires a static shape for input 0"))),
        );
    }

    #[test]
    fn test_kernel_input_batch_new_overflow() {
        let huge = ArrayType::new_static(DataType::U64, [MAX_DIMENSION_EXTENT]);
        assert_eq!(KernelInputBatch::new(vec![huge.clone()]), Err(ArrayAddressing::new(huge).unwrap_err()));
        let limit = ArrayType::new_static(DataType::U8, [isize::MAX as usize]);
        assert_eq!(
            KernelInputBatch::new(vec![limit, ArrayType::scalar(DataType::I8)]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch byte count exceeds the host array limit"))),
        );
        if let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                KernelInputBatch::new(vec![ArrayType::new_static(DataType::U8, [extent, 0])]),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel input batch input 0 exceeds the maximum dimension extent",
                ))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_input_types() {
        let types = [ArrayType::scalar(DataType::U64), ArrayType::new_static(DataType::BF16, [3, 1])];
        let batch = KernelInputBatch::new(types.to_vec()).unwrap();
        assert_eq!(batch.input_types(), types);
    }

    #[test]
    fn test_kernel_input_batch_packed_type() {
        let batch = KernelInputBatch::new(vec![ArrayType::new_static(DataType::F16, [3, 4])]).unwrap();
        assert_eq!(batch.packed_type(), &ArrayType::new_static(DataType::U8, [24]));
        assert_eq!(KernelInputBatch::new(vec![]).unwrap().packed_type(), &ArrayType::new_static(DataType::U8, [0]));
    }

    #[test]
    fn test_kernel_input_batch_pack() {
        let batch = KernelInputBatch::new(vec![
            ArrayType::scalar(DataType::I8),
            ArrayType::new_static(DataType::U32, [2]),
            ArrayType::scalar(DataType::BF16),
        ])
        .unwrap();
        let tag = Array::scalar(-2i8).unwrap();
        let indices = Array::vector(vec![0x12345678u32, 9]).unwrap();
        // The U32 values start at an odd byte offset. Preserve the sign bit of the trailing zero.
        for bits in [0x8000, 0x7fc1] {
            let scalar = Array::scalar(bf16::from_bits(bits)).unwrap();
            let packed = batch.pack(&[&tag, &indices, &scalar]).unwrap();
            let [lo, hi] = bits.to_le_bytes();
            assert_eq!(packed.storage_bytes(), &[254, 120, 86, 52, 18, 9, 0, 0, 0, lo, hi]);
        }
    }

    #[test]
    fn test_kernel_input_batch_pack_mismatch() {
        let scalar = Array::scalar(1u32).unwrap();
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        assert_eq!(batch.pack(&[]), Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
        assert_eq!(batch.pack(&[&scalar, &scalar]), Err(ProgramError::InvalidInputCount { expected: 1, actual: 2 }));
        for other in [Array::scalar(1i32).unwrap(), Array::vector(vec![1u32]).unwrap()] {
            assert_eq!(
                batch.pack(&[&other]),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch expected input 0 of type `u32[]` but got `{}`",
                    other.r#type(),
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_pack_storage_size() {
        let scalar = ArrayType::scalar(DataType::U32);
        let batch = KernelInputBatch::new(vec![scalar.clone(), scalar.clone()]).unwrap();

        // The total size is correct but neither field has the required byte count.
        let short = Array::new_unchecked(scalar.clone(), vec![0; 3].into());
        let long = Array::new_unchecked(scalar, vec![0; 5].into());
        assert_eq!(
            batch.pack(&[&short, &long]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch expected 4 bytes for input 0 but got 3"))),
        );
    }

    #[test]
    fn test_kernel_input_batch_unpack() {
        let inputs = vec![
            Array::vector(vec![1u8, 3, 5]).unwrap(),
            Array::scalar(-3i8).unwrap(),
            Array::vector(vec![bf16::from_bits(0xff81), bf16::from_bits(0x8000)]).unwrap(),
            Array::matrix(2, 1, vec![i32::MIN, i32::MAX]).unwrap(),
            Array::scalar(f64::from_bits(0xfff8000000000123)).unwrap(),
        ];
        let batch = KernelInputBatch::new(inputs.iter().map(|array| array.r#type().into_owned()).collect()).unwrap();
        let packed = batch.pack(&inputs.iter().collect::<Vec<_>>()).unwrap();
        // Array equality treats NaNs as unequal and both signs of zero as equal. Check the actual encodings.
        let outputs = batch.unpack(&packed).unwrap();
        assert_eq!(outputs.len(), inputs.len());
        for (actual, expected) in outputs.iter().zip(&inputs) {
            assert_eq!(actual.r#type(), expected.r#type());
            assert_eq!(actual.storage_bytes(), expected.storage_bytes());
        }
    }

    #[test]
    fn test_kernel_input_batch_unpack_empty() {
        let empty = Array::vector(Vec::<u8>::new()).unwrap();
        let batch = KernelInputBatch::new(vec![]).unwrap();
        assert_eq!(batch.pack(&[]), Ok(empty.clone()));
        assert_eq!(batch.unpack(&empty), Ok(vec![]));
        let shape = ArrayType::new_static(DataType::U64, [3, 0, 4]);
        let batch = KernelInputBatch::new(vec![shape.clone()]).unwrap();
        assert_eq!(batch.unpack(&empty), Ok(vec![Array::new(shape, vec![]).unwrap()]));
    }

    #[test]
    fn test_kernel_input_batch_unpack_mismatch() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        for packed in [
            Array::vector(vec![0u8; 3]).unwrap(),
            Array::vector(vec![0u8; 5]).unwrap(),
            Array::vector(vec![0i8; 4]).unwrap(),
            Array::matrix(2, 2, vec![0u8; 4]).unwrap(),
        ] {
            assert_eq!(
                batch.unpack(&packed),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch expected packed type `u8[4]` but got `{}`",
                    packed.r#type(),
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_unpack_staged() {
        let types = vec![
            ArrayType::new_static(DataType::BF16, [2, 8, 128]),
            ArrayType::new_static(DataType::BF16, [2, 8, 128]),
            ArrayType::new_static(DataType::U32, [4]),
            ArrayType::new_static(DataType::U32, [4]),
            ArrayType::new_static(DataType::BF16, [2, 32, 128]),
            ArrayType::new_static(DataType::U32, [2, 2, 2]),
            ArrayType::new_static(DataType::U32, [2, 2]),
        ];
        let batch = KernelInputBatch::new(types.clone()).unwrap();
        let (outputs, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                Ok(batch.unpack(&inputs[0])?.into_iter().map(|array| array.into_value()).collect::<Vec<_>>())
            },
            vec![ArrayIrType::Array(batch.packed_type().clone())],
        )
        .unwrap();
        assert_eq!(outputs, types.iter().cloned().map(ArrayIrType::Array).collect::<Vec<_>>());
        assert!(program.effects().is_pure());

        // Change all data without retracing. Distinct byte ranges catch swaps between equally shaped fields.
        for seed in [7u8, 191] {
            let arrays = types
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let size = ArrayAddressing::new(input.clone()).unwrap().storage_byte_len();
                    Array::new(input.clone(), vec![seed + index as u8; size]).unwrap()
                })
                .collect::<Vec<_>>();
            let packed = batch.pack(&arrays.iter().collect::<Vec<_>>()).unwrap();
            let expected = arrays.into_iter().map(ArrayIrValue::Array).collect::<Vec<_>>();
            assert_eq!(program.interpret(vec![ArrayIrValue::Array(packed)]), Ok(expected));
        }
    }
}
