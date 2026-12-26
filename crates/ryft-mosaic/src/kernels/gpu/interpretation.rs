//! Host interpretation of Mosaic GPU operations.
//!
//! The [kernel interpreter](ryft_kernels::KernelDefinition::interpret) owns reference lifetimes and the visibility of
//! asynchronous writes. These rules supply the logical contents of the tiles. A two-block product owns a single tile of
//! 256 rows. The first 128 rows belong to the first block and the remaining rows to its peer. The interpreter computes
//! the whole tile without simulating the timing of the two blocks or the physical layout of tensor memory.
//!
//! Each native matrix instruction contributes one eager partial product, rounded to the type of the accumulator.
//! Hardware can round differently within an instruction, which matters most for `f16` accumulators. Products of `i8`
//! inputs are exact, with `i32` sums that wrap like the native ones. Portable array operations retain their own
//! accumulation rules.

use ryft_core::{
    Abs, Add, And, Array, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayReference, ArrayType, AssertionError,
    BlockDequantize, BlockQuantize, BlockQuantizedValue, BlockScaleRule, ConvertElementType, DataType, Dot,
    DotDimensionNumbers, EagerContext, InterpretableOperation, InterpretationDriver, Maximum, Minimum, Mul,
    Nvfp4GlobalScaling, Nvfp4ScaleSelection, Operation, Or, ProgramError, Reduce, ReferenceType, Reshape, Slice,
    Transpose, TypeError, Typed, ValueProjection, Xor, bf16, f16,
};
use ryft_kernels::KernelOperation;

use crate::kernels::gpu::operations::{AtomicOperation, GpuOperation};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::tmem::{TmemOperation, format_tmem_sparse_metadata};
use crate::kernels::gpu::wgmma_issue_width;

impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Self>>> for GpuOperation {
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<Self>>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, KernelOperation<Self>>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = context;
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let output_types = self.infer_output_types(&input_types, &driver.region_interfaces())?;
        let array = |index: usize| ValueProjection::<ArrayType>::projected(&inputs[index]);
        let wgmma = |left: &Array, right: &Array, initial: Option<Array>| {
            let accumulator = output_types[0].as_array_type()?.data_type();
            matmul(left, right, initial, accumulator, wgmma_issue_width(left.r#type().data_type()))
        };

        let outputs = match *self {
            Self::Tmem(operation) => return operation.interpret(inputs, &output_types),
            Self::Quantization(operation) => operation.interpret(inputs)?,
            Self::Atomic(operation) => {
                let destination = ValueProjection::<ReferenceType<ArrayType>>::projected(&inputs[0])?;
                let update = array(1)?;

                // Updating the entire tile under one lock selects one allowed ordering of the elementwise updates.
                destination.update(|current| {
                    let value = operation.combine(current, update)?;
                    Ok((value, ()))
                })?;
                return Ok(vec![]);
            }
            Self::Native(_) => {
                return Err(ProgramError::UnsupportedOperation {
                    message: "the host interpreter cannot execute unchecked native code".into(),
                });
            }
            Self::Exchange { .. } => {
                // The protocol interpreter stores the received arrays while the body is suspended.
                return Ok(vec![]);
            }
            Self::Swizzle { bytes, inverse } => vec![swizzle(array(0)?, usize::from(bytes), inverse)?],
            Self::WarpMma => vec![matmul(array(1)?, array(2)?, Some(array(0)?.clone()), DataType::F32, 16)?],
            Self::Wgmma { accumulate: false } => vec![wgmma(array(0)?, array(1)?, None)?],
            Self::Wgmma { accumulate: true } => vec![wgmma(array(1)?, array(2)?, Some(array(0)?.clone()))?],
            Self::BlockScaledMatmul => {
                vec![block_scaled_matmul(array(0)?, array(1)?, array(2)?, array(3)?, None, None)?]
            }
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                let metadata = if matches!(self, Self::Nvfp4Sparse { .. }) { Some(array(5)?) } else { None };
                let mut product = block_scaled_matmul(array(0)?, array(1)?, array(2)?, array(3)?, metadata, None)?;
                if tensor_scale {
                    product = product.mul(array(inputs.len() - 1)?)?;
                }
                vec![product.add(array(4)?)?]
            }
        };

        outputs
            .into_iter()
            .zip(output_types)
            .map(|(array, output)| {
                let ArrayIrType::Array(output) = output else { unreachable!() };
                Ok(with_layout(array, &output)?.into())
            })
            .collect()
    }
}

/// An eager operation can discard a physical layout. An NVFP4 result inherits the addend's layout and a tensor memory
/// product inherits its destination's layout, even when the contraction used a contiguous temporary.
fn with_layout(array: Array, output: &ArrayType) -> Result<Array, ProgramError> {
    if array.r#type().layout() == output.layout() {
        Ok(array)
    } else {
        Array::from_logical_bytes(output.clone(), &array.logical_bytes())
    }
}

impl AtomicOperation {
    /// PTX extrema ignore a single NaN and order signed zeros. The ordinary array extrema propagate NaNs.
    fn combine(self, current: &Array, update: &Array) -> Result<Array, ProgramError> {
        let r#type = current.r#type();
        let combine = |x: f32, y: f32| match self {
            Self::Add => x + y,
            _ if x.is_nan() => y,
            _ if y.is_nan() => x,
            Self::Min if x.total_cmp(&y).is_gt() => y,
            Self::Max if x.total_cmp(&y).is_lt() => y,
            _ => x,
        };
        match r#type.data_type() {
            DataType::F16 => current.map_element_pairs(update, r#type.into_owned(), |x: f16, y| {
                Ok(f16::from_f32(combine(x.to_f32(), y.to_f32())))
            }),
            DataType::BF16 => current.map_element_pairs(update, r#type.into_owned(), |x: bf16, y| {
                Ok(bf16::from_f32(combine(x.to_f32(), y.to_f32())))
            }),
            _ => match self {
                Self::Add => unreachable!(),
                Self::Min => current.minimum(update),
                Self::Max => current.maximum(update),
                Self::And => current.and(update),
                Self::Or => current.or(update),
                Self::Xor => current.xor(update),
            },
        }
    }
}

/// Moves complete 16-byte sectors, preserving every bit of packed elements, signed zeros and NaNs. The high bits of the
/// sector number select the 128-byte group within a tile. They are unchanged by the exclusive or.
fn swizzle(input: &Array, bytes: usize, inverse: bool) -> Result<Array, ProgramError> {
    let r#type = input.r#type();
    let stride = r#type.static_dimensions().unwrap()[1] * (r#type.data_type().bit_width() / 8);
    let source = input.logical_bytes();
    let mut output = vec![0; source.len()];
    for offset in (0..source.len()).step_by(16) {
        let row = offset / stride;
        let column = offset % stride;
        let tile = (row / 8) * (stride / bytes) + column / bytes;
        let local = row % 8 * bytes + column % bytes;
        let packed = tile * 8 * bytes + (local ^ (local / 128 * 16));
        let (from, to) = if inverse { (packed, offset) } else { (offset, packed) };
        output[to..to + 16].copy_from_slice(&source[from..from + 16]);
    }
    Array::from_logical_bytes(r#type.into_owned(), &output)
}

impl TmemOperation {
    /// A host allocation holds one logical tile. Each copy or product writes the destination when issued. The
    /// surrounding kernel interpreter reserves that destination until the matching wait, checks initialization before
    /// reads, enforces the commit protocol and retires consumed tokens and allocations. A direct invocation of this
    /// rule alone performs only the data movement and arithmetic.
    fn interpret(
        self,
        inputs: &[ArrayIrValue<Array>],
        output_types: &[ArrayIrType],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let array = |index: usize| ValueProjection::<ArrayType>::projected(&inputs[index]);
        let reference = |index: usize| ValueProjection::<ReferenceType<ArrayType>>::projected(&inputs[index]);

        let (destination, value) = match self {
            Self::Allocate { .. }
            | Self::AllocateInput { .. }
            | Self::AllocateScales { .. }
            | Self::AllocateSparseMetadata { .. } => {
                let allocation = <&ReferenceType<ArrayType>>::try_from(&output_types[0])?;
                let contents = Array::uninitialized(allocation.referent().clone())?;
                return Ok(vec![ArrayReference::new(contents).into()]);
            }
            Self::Copy | Self::CopyScales => (reference(1)?, array(0)?.clone()),
            Self::CopySparseMetadata => {
                let input = array(0)?;
                let mut bytes = input.logical_bytes();
                for byte in &mut bytes {
                    let ordered = |pair: u8| if pair & 3 < pair >> 2 { pair } else { 4 };
                    *byte = ordered(*byte & 15) | (ordered(*byte >> 4) << 4);
                }
                (reference(1)?, Array::from_logical_bytes(input.r#type().into_owned(), &bytes)?)
            }
            Self::Mma { accumulate } | Self::MmaFromTmem { accumulate } => {
                let left =
                    if matches!(self, Self::MmaFromTmem { .. }) { reference(0)?.read()? } else { array(0)?.clone() };
                let destination = reference(2)?;
                let initial = if accumulate { Some(destination.read()?) } else { None };
                let accumulator = destination.r#type().referent().data_type();
                let step = 256 / left.r#type().data_type().bit_width();
                (destination, matmul(&left, array(1)?, initial, accumulator, step)?)
            }
            Self::MmaSparse { accumulate } | Self::MmaSparseBlockScaled { accumulate } => {
                let destination = reference(inputs.len() - 1)?;
                let initial = if accumulate { Some(destination.read()?) } else { None };
                let metadata = reference(inputs.len() - 2)?.read()?;
                let scales = if matches!(self, Self::MmaSparseBlockScaled { .. }) {
                    Some([reference(2)?.read()?, reference(3)?.read()?])
                } else {
                    None
                };
                let accumulator = destination.r#type().referent().data_type();
                (destination, sparse_matmul(array(0)?, array(1)?, &metadata, scales, initial, accumulator)?)
            }
            Self::MmaBlockScaled { accumulate } | Self::MmaNvfp4 { accumulate } => {
                let destination = reference(4)?;
                let initial = if accumulate { Some(destination.read()?) } else { None };
                let left_scales = reference(2)?.read()?;
                let right_scales = reference(3)?.read()?;
                let product = block_scaled_matmul(array(0)?, array(1)?, &left_scales, &right_scales, None, initial)?;
                (destination, product)
            }
            Self::Commit | Self::Wait | Self::Release => return Ok(vec![]),
            Self::Load => return Ok(vec![reference(0)?.read()?.into()]),
            Self::LoadReduce { kind, absolute } => {
                let matrix = reference(0)?.read()?;
                let reduced = if absolute { matrix.abs()?.reduce(&[1], kind)? } else { matrix.reduce(&[1], kind)? };
                return Ok(vec![matrix.into(), reduced.into()]);
            }
            Self::Store => {
                reference(1)?.write(array(0)?.clone())?;
                return Ok(vec![]);
            }
        };

        destination.write(with_layout(value, destination.r#type().referent())?)?;
        let token = Array::new(ArrayType::scalar(DataType::Token), vec![])?;
        Ok(vec![ArrayReference::new(token).into()])
    }
}

impl QuantizationOperation {
    /// Uses the same block axes and scale rules as the corresponding portable tile operations. Multiplication by the
    /// block and outer scales precedes the single conversion to `bf16`.
    fn interpret(self, inputs: &[ArrayIrValue<Array>]) -> Result<Vec<Array>, ProgramError> {
        let array = |index: usize| ValueProjection::<ArrayType>::projected(&inputs[index]);
        let input = array(0)?;
        match self {
            Self::Nvfp4Quantize { global_scaling, scale_selection } => {
                nvfp4_quantize(input, global_scaling, scale_selection, None)
            }
            Self::Nvfp4QuantizeWithMaximum(selection) => {
                nvfp4_quantize(input, Nvfp4GlobalScaling::PerGroup, selection, Some(array(1)?))
            }
            Self::Mxfp8Quantize => {
                let tile = input.convert_element_type(DataType::F32)?.block_quantize(
                    32,
                    DataType::F8E4M3FN,
                    DataType::F8E8M0FNU,
                )?;
                Ok(vec![tile.elements, tile.scales])
            }
            Self::Nvfp4Dequantize | Self::Mxfp8Dequantize => {
                let scales = array(1)?.clone();
                let tile = if self == Self::Nvfp4Dequantize {
                    BlockQuantizedValue::new(unpack_pairs(input)?, scales).with_global_scale(array(2)?.clone())
                } else {
                    BlockQuantizedValue::new(input.clone(), scales)
                };
                let output = tile.block_dequantize(-1, DataType::F32)?.convert_element_type(DataType::BF16)?;
                Ok(vec![output])
            }
        }
    }
}

/// Packs each pair in contraction order, with the first element in the low nibble. The global scale always retains two
/// axes, including when one maximum covers the entire tile.
fn nvfp4_quantize(
    input: &Array,
    global_scaling: Nvfp4GlobalScaling,
    scale_selection: Nvfp4ScaleSelection,
    maximum: Option<&Array>,
) -> Result<Vec<Array>, ProgramError> {
    let tile = input.convert_element_type(DataType::F32)?.block_quantize_with_options(
        16,
        DataType::F4E2M1FN,
        DataType::F8E4M3FN,
        BlockScaleRule::Nvfp4 { global_scaling, scale_selection },
        -1,
        maximum,
        None,
    )?;
    let shape = input.r#type().static_shape().unwrap();
    let [rows, columns] = shape.dimensions() else { unreachable!() };
    let pairs = tile.elements.reshape([*rows, columns / 2, 2])?.bitcast_element_type(DataType::U8)?;
    let outer = tile.global_scale.unwrap();
    let outer = if global_scaling == Nvfp4GlobalScaling::PerGroup { outer.reshape([1, 1])? } else { outer };
    Ok(vec![pairs, tile.scales, outer])
}

/// Contracts `step` elements per instruction. Each instruction rounds its partial product to the type of the
/// accumulator before updating it, even when it starts at zero. An initial value participates in the first update.
/// Adding it to the completed product could lose later contributions when the first update cancels a large value.
fn matmul(
    left: &Array,
    right: &Array,
    initial: Option<Array>,
    accumulator: DataType,
    step: usize,
) -> Result<Array, ProgramError> {
    let dimensions = DotDimensionNumbers::matmul();
    let width = left.r#type().dimension(1).value().unwrap();

    // Empty matrices can have a large contraction despite occupying no storage.
    let empty = left.r#type().dimension(0).value() == Some(0) || right.r#type().dimension(1).value() == Some(0);
    if empty || width == 0 || (initial.is_none() && width <= step) {
        return initial.map_or_else(|| left.dot_with_accumulation_type(right, &dimensions, accumulator), Ok);
    }

    let mut sum = initial;
    for start in (0..width).step_by(step) {
        let end = (start + step).min(width);
        let left = left.slice_axis(1, start, end, 1)?;
        let right = right.slice_axis(0, start, end, 1)?;
        let product = left.dot_with_accumulation_type(&right, &dimensions, accumulator)?;
        sum = Some(match sum {
            Some(value) => value.add(&product)?,
            None => product,
        });
    }

    Ok(sum.unwrap())
}

/// The right scales always index output columns first. Only NVFP4 also transposes the right elements. Keep the expanded
/// values in `f32` so the reference introduces no intermediate `bf16` rounding.
fn block_scaled_matmul(
    left: &Array,
    right: &Array,
    left_scales: &Array,
    right_scales: &Array,
    metadata: Option<&Array>,
    initial: Option<Array>,
) -> Result<Array, ProgramError> {
    let (left, right, step) = if let Some(metadata) = metadata {
        let left = expand_sparse_pairs(left, metadata)?;
        (unpack_pairs(&left)?, unpack_pairs(right)?.transpose([1, 0])?, 128)
    } else if left.r#type().data_type() == DataType::U8 {
        (unpack_pairs(left)?, unpack_pairs(right)?.transpose([1, 0])?, 64)
    } else {
        (left.clone(), right.clone(), 32)
    };

    let left = BlockQuantizedValue::new(left, left_scales.clone()).block_dequantize(1, DataType::F32)?;
    let right = BlockQuantizedValue::new(right, right_scales.transpose([1, 0])?).block_dequantize(0, DataType::F32)?;

    matmul(&left, &right, initial, DataType::F32, step)
}

/// Decodes each byte into two consecutive `E2M1` elements along the last axis.
fn unpack_pairs(input: &Array) -> Result<Array, ProgramError> {
    let shape = input.r#type().static_shape().unwrap();
    let [rows, columns] = shape.dimensions() else { unreachable!() };
    let width = columns
        .checked_mul(2)
        .ok_or_else(|| TypeError::invalid("the decoded row width overflows `usize`"))?;
    input.bitcast_element_type(DataType::F4E2M1FN)?.reshape([*rows, width])
}

/// Multiplies only the retained elements in each instruction. An omitted position skips the corresponding right-hand
/// side value even if it is infinite or NaN. A retained zero still multiplies that value. Every instruction rounds its
/// partial product to the type of the accumulator. The `f32` partial products of `i8` inputs are exact.
fn sparse_matmul(
    left: &Array,
    right: &Array,
    metadata: &Array,
    scales: Option<[Array; 2]>,
    initial: Option<Array>,
    accumulator: DataType,
) -> Result<Array, ProgramError> {
    let rows = left.r#type().dimension(0).value().unwrap();
    let contraction = right.r#type().dimension(0).value().unwrap();
    let columns = right.r#type().dimension(1).value().unwrap();
    let data_type = left.r#type().data_type();
    let step = 512 / data_type.bit_width();

    // Formatting an individual tile a second time restores the position order within that tile. Then join the tiles
    // across each row, with four retained positions per byte.
    let tiles = metadata.reshape([rows * (contraction / 128), 16])?;
    let selectors = format_tmem_sparse_metadata(&tiles, data_type)?
        .reshape([rows / 128, contraction / 128, 128, 16])?
        .transpose([0, 2, 1, 3])?
        .logical_bytes();

    let (left, right) = if let Some([left_scales, right_scales]) = scales {
        let left = BlockQuantizedValue::new(left.clone(), left_scales).block_dequantize(1, DataType::F32)?;
        let right = BlockQuantizedValue::new(right.clone(), right_scales.transpose([1, 0])?)
            .block_dequantize(0, DataType::F32)?;
        (left, right)
    } else {
        (left.convert_element_type(DataType::F32)?, right.convert_element_type(DataType::F32)?)
    };

    let left = left.elements::<f32>()?;
    let right = right.elements::<f32>()?;
    let mut sum = initial;
    for start in (0..contraction).step_by(step) {
        let mut partial = vec![0.0f32; rows * columns];
        for (row, output) in partial.chunks_mut(columns).enumerate() {
            for i in 0..step / 2 {
                let index = (row * contraction + start) / 2 + i;
                let selector = (selectors[index / 4] >> (2 * (i % 4))) & 3;
                let k = start + 4 * (i / 2) + usize::from(selector);
                for (sum, &value) in output.iter_mut().zip(&right[k * columns..]) {
                    *sum += left[index] * value;
                }
            }
        }

        let product = Array::matrix(rows, columns, partial)?.convert_element_type(accumulator)?;
        sum = Some(match sum {
            Some(value) => value.add(&product)?,
            None => product,
        });
    }

    Ok(sum.unwrap())
}

/// A byte holds one adjacent pair of values. Each group of eight logical elements retains two pairs in increasing
/// order. Reject an invalid selector before evaluating any part of the product.
fn expand_sparse_pairs(input: &Array, metadata: &Array) -> Result<Array, ProgramError> {
    let shape = input.r#type().static_shape().unwrap();
    let [rows, columns] = shape.dimensions() else { unreachable!() };
    let output_type = input.r#type().into_owned().with_layout(None).with_shape([*rows, columns * 2]);
    let retained = input.elements::<u8>()?;
    let mut pairs = vec![0u8; Array::element_count(&output_type)?];

    for (index, code) in metadata.elements::<u8>()?.into_iter().enumerate() {
        let first = usize::from(code & 3);
        let second = usize::from(code >> 2);
        if first >= second || second >= 4 {
            return Err(AssertionError::Failed {
                message: "`mosaic_gpu.nvfp4_sparse` requires two ordered pair indices in each metadata byte".to_owned(),
                observations: vec![
                    ("index".to_owned(), index.to_string()),
                    ("byte".to_owned(), format!("0x{code:02x}")),
                ],
            }
            .into());
        }

        pairs[4 * index + first] = retained[2 * index];
        pairs[4 * index + second] = retained[2 * index + 1];
    }

    Array::from_elements(output_type, &pairs)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "xla")]
    use std::path::PathBuf;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Context, EmptyRegionDriver, Layout, ReductionKind, ReferenceRead, ReferenceWrite, StridedLayout, TiledLayout,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelDebugOptions, KernelDefinition, KernelParameter,
        KernelParameterAccess, ParameterWindow,
    };

    #[cfg(feature = "xla")]
    use ryft_core::{
        AbsOperation, ArrayElement, ArrayOperation, Atan2Operation, CeilOperation, ClampOperation,
        ConcatenateOperation, CosOperation, CountLeadingZerosOperation, DivOperation, ErfOperation, ExpM1Operation,
        FloorOperation, Ln1pOperation, LogOperation, LogisticOperation, MeshAxis, MeshAxisType, PowOperation,
        RemOperation, RoundOperation, RoundingMethod, ShiftKind, ShiftOperation, SignOperation, SinOperation,
        SliceOperation, SqrtOperation, TanOperation, TanhOperation,
    };
    #[cfg(feature = "xla")]
    use ryft_kernels::{BoundaryPolicy, KernelSchedule, MappingExpression};
    #[cfg(feature = "xla")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, Value as PjrtValue, load_plugin};
    #[cfg(feature = "xla")]
    use ryft_xla::{Array as XlaArray, CompilationOptions, KernelCompilerBinding, Session};

    use crate::kernels::gpu::operations::GpuOperation::Tmem;

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::{Compiler, Options, Target};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Runs one operation on immutable tiles, checking its declared output types against the host arrays.
    fn interpret(operation: GpuOperation, inputs: &[Array]) -> Result<Vec<Array>, ProgramError> {
        let inputs = inputs.iter().cloned().map(ArrayIrValue::Array).collect::<Vec<_>>();
        let outputs = operation.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs)?;
        let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        assert_eq!(
            operation.infer_output_types(&types, &[]),
            Ok(outputs.iter().map(|output| output.r#type().into_owned()).collect()),
        );
        outputs
            .into_iter()
            .map(|output| Ok(ValueProjection::<ArrayType>::into_projected(output)?))
            .collect()
    }

    /// Builds a single grid point that reads whole matrices and writes one product.
    fn product_call(inputs: &[Array]) -> KernelCallOperation {
        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        let rows = inputs[0].r#type().dimension(0).value().unwrap();
        let output = ArrayType::new_static(DataType::F32, [rows, 32]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        KernelCallOperation::new(Grid::empty(), parameters).unwrap()
    }

    // Compares compiled array operations with the host interpreter on a CUDA device.

    /// Returns three square matrices that combine all pairs of `values` with a varying third value.
    #[cfg(feature = "xla")]
    fn combinations<T: ArrayElement + Copy>(values: &[T]) -> [Array; 3] {
        let count = values.len();
        [|row, _, _| row, |_, column, _| column, |row, column, count| (3 * row + 5 * column + 1) % count].map(
            |position: fn(usize, usize, usize) -> usize| {
                let elements = (0..count * count).map(|index| values[position(index / count, index % count, count)]);
                Array::matrix(count, count, elements.collect()).unwrap()
            },
        )
    }

    /// Returns the array operations to check for matrices of one row and `count` columns. Each comes with the positions
    /// of its inputs, where the constant divisor follows the three matrices, and with the permitted error in units in
    /// the last place.
    #[cfg(feature = "xla")]
    fn arithmetic(data_type: DataType, count: usize) -> Vec<(ArrayOperation<Array>, Vec<usize>, u64)> {
        /// Bound for functions of the native library, which leaves room for the errors of the device and the host.
        const LIBRARY: u64 = 16;

        // XLA selects the full-range `F32` division of the device for its whole process, which is not correctly
        // rounded.
        let division = if data_type == DataType::F32 { 2 } else { 0 };
        let slice = SliceOperation::new(vec![0, 3], vec![1, count]).with_strides(vec![1, 5]).unwrap();
        let mut cases = vec![
            (ArrayOperation::Div(DivOperation::new()), vec![0, 1], division),
            (ArrayOperation::Rem(RemOperation::new()), vec![0, 1], 0),
            (ArrayOperation::Clamp(ClampOperation::new()), vec![1, 0, 2], 0),
            (ArrayOperation::Sign(SignOperation::new()), vec![0], 0),
            (ArrayOperation::Slice(slice), vec![1], 0),
            (ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(1, 2).unwrap()), vec![2, 0, 1], 0),
        ];

        if !matches!(data_type, DataType::U32 | DataType::U64) {
            cases.push((ArrayOperation::Abs(AbsOperation::new()), vec![0], 0));
        }

        if matches!(data_type, DataType::F32 | DataType::F64) {
            let away = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero);
            cases.extend([
                (ArrayOperation::Pow(PowOperation::new()), vec![0, 1], LIBRARY),
                (ArrayOperation::Sqrt(SqrtOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Sin(SinOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Cos(CosOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Tan(TanOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Tanh(TanhOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Atan2(Atan2Operation::new()), vec![0, 1], LIBRARY),
                (ArrayOperation::ExpM1(ExpM1Operation::new()), vec![0], LIBRARY),
                (ArrayOperation::Log(LogOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Ln1p(Ln1pOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Logistic(LogisticOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Erf(ErfOperation::new()), vec![0], LIBRARY),
                (ArrayOperation::Floor(FloorOperation::new()), vec![0], 0),
                (ArrayOperation::Ceil(CeilOperation::new()), vec![0], 0),
                (ArrayOperation::Round(RoundOperation::new()), vec![0], 0),
                (ArrayOperation::Round(away), vec![0], 0),
            ]);
        } else {
            cases.extend([
                (ArrayOperation::Div(DivOperation::new()), vec![0, 3], 0),
                (ArrayOperation::Rem(RemOperation::new()), vec![0, 3], 0),
                (ArrayOperation::Shift(ShiftOperation::new(ShiftKind::Left)), vec![0, 1], 0),
                (ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightLogical)), vec![0, 1], 0),
                (ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightArithmetic)), vec![0, 1], 0),
                (ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new()), vec![0], 0),
            ]);
        }

        cases
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem() {
        // Each block owns a different half of the logical accumulator and shares the same right input.
        let left = Array::matrix(256, 32, [vec![2.0f32; 128 * 32], vec![-1.0; 128 * 32]].concat())
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let right = Array::matrix(32, 32, vec![0.5f32; 32 * 32]).unwrap().convert_element_type(DataType::BF16).unwrap();
        let inputs = vec![left, right];
        let definition = KernelDefinition::<GpuOperation>::trace(product_call(&inputs), |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let input = TmemOperation::AllocateInput { rows: 256, columns: 32, data_type: DataType::BF16 };
            let input = context.bind(Extension(Tmem(input)), vec![], &[])?.remove(0);
            context.bind(Extension(Tmem(TmemOperation::Store)), vec![], &[left.clone(), input.clone()])?;
            let allocate = TmemOperation::Allocate { rows: 256, columns: 32, data_type: DataType::F32 };
            let accumulator = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);

            // Start with the immutable array, then accumulate from the stored copy after the first wait.
            for (operation, source) in [
                (TmemOperation::Mma { accumulate: false }, left),
                (TmemOperation::MmaFromTmem { accumulate: true }, input.clone()),
            ] {
                let inputs = [source, right.clone(), accumulator.clone()];
                let token = context.bind(Extension(Tmem(operation)), vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
            }

            let result =
                context.bind(Extension(Tmem(TmemOperation::Load)), vec![], std::slice::from_ref(&accumulator))?;
            context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[input])?;
            context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[accumulator])?;
            references[2].write(&result[0])
        })
        .unwrap();

        let expected = Array::matrix(256, 32, [vec![64.0f32; 128 * 32], vec![-32.0; 128 * 32]].concat()).unwrap();
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected]));
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_zero_accumulator() {
        // Both instructions produce a partial sum before updating the accumulator. The second rounds -2^24 + 0.5 to
        // -2^24. One dot over the full contraction would cancel first and leave 0.5.
        let zero = Array::matrix(128, 32, vec![0.0f32; 128 * 32]).unwrap();
        let check = |operation: fn(bool) -> TmemOperation, tiles: &[Array]| {
            let mut inputs = vec![tiles[0].clone().into(), tiles[1].clone().into()];
            if tiles.len() == 4 {
                let product = interpret(GpuOperation::BlockScaledMatmul, tiles).unwrap();
                assert_eq!(product, vec![zero.clone()]);
                for scale in &tiles[2..] {
                    inputs.push(ArrayReference::new(scale.clone()).into());
                }
            }

            // Both updates must preserve the destination layout even though eager dots use row-major temporaries.
            let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
            let output = ArrayType::new_static(DataType::F32, [128, 32]).with_layout(layout);
            let destination = ArrayReference::new(Array::uninitialized(output).unwrap());
            inputs.push(destination.clone().into());
            for accumulate in [false, true] {
                Tmem(operation(accumulate)).interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
                let values = destination.read().unwrap().elements::<f32>().unwrap();
                assert_eq!(values.into_iter().find(|&value| value != 0.0), None);
            }
        };

        let left = Array::matrix(128, 32, vec![1.0f32; 128 * 32])
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap();
        let mut right = vec![0.0f32; 32 * 32];
        right[..32].fill(16_777_216.0);
        right[16 * 32..17 * 32].fill(-16_777_216.0);
        right[17 * 32..18 * 32].fill(0.5);
        let right = Array::matrix(32, 32, right).unwrap().convert_element_type(DataType::BF16).unwrap();
        check(|accumulate| TmemOperation::Mma { accumulate }, &[left, right]);

        // MXFP8 consumes 32 elements and one scale from each input per instruction.
        let mut row = [0.0f32; 64];
        row[0] = 256.0;
        row[32] = 256.0;
        row[48] = 0.03125;
        let fp8 = DataType::F8E4M3FN;
        let left = Array::matrix(128, 64, row.repeat(128)).unwrap().convert_element_type(fp8).unwrap();
        row[32] = -256.0;
        row[48] = 0.0625;
        let right = Array::matrix(32, 64, row.repeat(32)).unwrap().transpose([1, 0]).unwrap();
        let right = right.convert_element_type(fp8).unwrap();
        let scales = |rows, values: &[f32], data_type| {
            let tile = Array::matrix(rows, values.len(), values.repeat(rows)).unwrap();
            tile.convert_element_type(data_type).unwrap()
        };
        let left_scales = scales(128, &[16.0; 2], DataType::F8E8M0FNU);
        let right_scales = scales(32, &[16.0; 2], DataType::F8E8M0FNU);
        check(|accumulate| TmemOperation::MmaBlockScaled { accumulate }, &[left, right, left_scales, right_scales]);

        // NVFP4 consumes 64 elements. Sixteen products of 1,024 and ±1,024 contribute ±2^24.
        let mut row = [0u8; 64];
        row[..8].fill(0x66);
        row[32..40].fill(0x66);
        row[48] = 0x02;
        let left = Array::matrix(128, 64, row.repeat(128)).unwrap();
        row[32..40].fill(0xee);
        row[48] = 0x01;
        let right = Array::matrix(32, 64, row.repeat(32)).unwrap();
        let values = [256.0, 1.0, 1.0, 1.0, 256.0, 1.0, 1.0, 1.0];
        let left_scales = scales(128, &values, fp8);
        let right_scales = scales(32, &values, fp8);
        check(|accumulate| TmemOperation::MmaNvfp4 { accumulate }, &[left, right, left_scales, right_scales]);
    }

    #[test]
    fn test_gpu_operation_interpretation_accumulation_type() {
        /// Adds the same product with both explicit operations.
        fn check(accumulator: Array, left: Array, right: Array, expected: &Array) {
            let inputs = [accumulator.clone(), left.clone(), right.clone()];
            assert_eq!(interpret(GpuOperation::Wgmma { accumulate: true }, &inputs), Ok(vec![expected.clone()]));

            let destination = ArrayReference::new(accumulator);
            let inputs = [left.into(), right.into(), destination.clone().into()];
            let product = Tmem(TmemOperation::Mma { accumulate: true });
            product.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
            assert_eq!(destination.read().unwrap(), *expected);
        }

        // The largest partial products have magnitude 2^14 * 32. Every sum starts at a limit and can wrap.
        let left = (0..128 * 64).map(|i| (i * 37 + i / 64) as i8).collect::<Vec<_>>();
        let right = (0..64 * 32).map(|i| (i * 91 + i / 32) as i8).collect::<Vec<_>>();
        let initial = (0..128 * 32).map(|i| if i % 2 == 0 { i32::MAX } else { i32::MIN }).collect::<Vec<_>>();
        let sums = (0..128 * 32).map(|i| {
            (0..64).map(|k| i32::from(left[i / 32 * 64 + k]) * i32::from(right[k * 32 + i % 32])).sum::<i32>()
        });
        let sums = sums.collect::<Vec<_>>();
        let expected = initial.iter().zip(&sums).map(|(initial, sum)| initial.wrapping_add(*sum)).collect::<Vec<_>>();
        assert!(initial.iter().zip(&sums).any(|(initial, sum)| initial.checked_add(*sum).is_none()));
        let expected = Array::matrix(128, 32, expected).unwrap();
        let left = Array::matrix(128, 64, left).unwrap();
        let right = Array::matrix(64, 32, right).unwrap();
        check(Array::matrix(128, 32, initial).unwrap(), left, right, &expected);

        // Adjacent `F16` values differ by two at 2^11. Even columns add one in each of two instructions, and both ties
        // round back to 2^11. Odd columns add two in one instruction. An `F32` accumulator keeps both sums exact.
        let half = |array: Array| array.convert_element_type(DataType::F16).unwrap();
        let initial = Array::matrix(128, 32, vec![2048.0f32; 128 * 32]).unwrap();
        let rounded = half(Array::matrix(128, 32, [2048.0f32, 2050.0].repeat(128 * 16)).unwrap());
        let exact = Array::matrix(128, 32, vec![2050.0f32; 128 * 32]).unwrap();
        for [left_type, right_type] in [[DataType::F16; 2], [DataType::F8E4M3FN, DataType::F8E5M2]] {
            let step = 256 / left_type.bit_width();
            let mut right = vec![0.0f32; 2 * step * 32];
            for column in 0..32 {
                right[column] = 1.0;
                right[if column % 2 == 0 { step } else { 1 } * 32 + column] = 1.0;
            }
            let left = Array::matrix(128, 2 * step, vec![1.0f32; 128 * 2 * step]).unwrap();
            let left = left.convert_element_type(left_type).unwrap();
            let right = Array::matrix(2 * step, 32, right).unwrap().convert_element_type(right_type).unwrap();
            check(half(initial.clone()), left.clone(), right.clone(), &rounded);
            check(initial.clone(), left, right, &exact);
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_copy() {
        // Column-major storage exposes a copy that ignores the logical order of its source.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let matrix = ArrayType::new_static(DataType::F32, [128, 32]).with_layout(layout);
        let values = (0..128 * 32).map(|value| value as f32).collect::<Vec<_>>();
        let source = Array::from_elements(matrix.clone(), &values).unwrap();
        let destination = ArrayReference::new(Array::uninitialized(matrix).unwrap());
        let inputs = [source.clone().into(), destination.clone().into()];
        let outputs = Tmem(TmemOperation::Copy).interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
        let types = outputs.iter().map(|output| output.r#type().into_owned()).collect::<Vec<_>>();
        assert_eq!(types, vec![ReferenceType::new(ArrayType::scalar(DataType::Token)).into()]);
        assert_eq!(destination.read().unwrap(), source);
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_load_reduce() {
        // The first three rows hold a signed minimum, both signed zeros and a NaN next to larger values.
        let mut values = vec![1.0f32; 128 * 32];
        values[5] = -4.0;
        values[32..64].fill(0.0);
        values[32 + 7] = -0.0;
        values[2 * 32 + 9] = f32::NAN;
        values[2 * 32 + 10] = f32::INFINITY;
        let matrix = Array::matrix(128, 32, values.clone()).unwrap();
        let inputs = [ArrayReference::new(matrix).into()];
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (kind, absolute, expected) in [
            (ReductionKind::Min, false, [-4.0f32, -0.0]),
            (ReductionKind::Min, true, [1.0, 0.0]),
            (ReductionKind::Max, false, [1.0, 0.0]),
            (ReductionKind::Max, true, [4.0, 0.0]),
        ] {
            let load = Tmem(TmemOperation::LoadReduce { kind, absolute });
            let outputs = load.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
            let [ArrayIrValue::Array(loaded), ArrayIrValue::Array(reduced)] = &outputs[..] else { unreachable!() };

            // The matrix keeps its signs and NaN even when the reduction takes absolute values.
            assert_eq!(bits(loaded.elements().unwrap()), bits(values.clone()));
            let reduced = reduced.elements::<f32>().unwrap();
            assert_eq!(bits(reduced[..2].to_vec()), bits(expected.to_vec()));
            assert!(reduced[2].is_nan());
            assert_eq!(reduced[3..], [1.0; 125]);
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_interleavings() {
        // Two programs copy the same tile into separate allocations. Each issues, commits and waits on its own token,
        // so every order of the ten instructions completes both copies.
        let input = ArrayType::new_static(DataType::F32, [128, 32]);
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let parameters = vec![(input, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)];
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
            let inputs = [references[0].read()?, allocation];
            let token = context.bind(Extension(Tmem(TmemOperation::Copy)), vec![], &inputs)?;
            context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
            context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
            Ok(())
        })
        .unwrap();

        let inputs = vec![Array::matrix(128, 32, vec![1.0f32; 128 * 32]).unwrap()];
        let interleavings = definition.interpret_interleavings(inputs, &KernelDebugOptions::new(), 252).unwrap();
        assert_eq!(interleavings.len(), 252);
        for interleaving in interleavings {
            assert_eq!(interleaving.trace().len(), 10);
            assert_eq!(interleaving.into_result(), Ok(vec![]));
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_quantization() {
        // The first pair encodes 1 and −2, in that order. Each row uses a different outer scale.
        let input =
            Array::matrix(2, 16, [[1.0f32, -2.0, 6.0, 0.0].repeat(4), [0.5, -1.0, 3.0, 0.0].repeat(4)].concat())
                .unwrap()
                .convert_element_type(DataType::BF16)
                .unwrap();
        let operation = GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
            global_scaling: Nvfp4GlobalScaling::PerSlice,
            scale_selection: Nvfp4ScaleSelection::Six,
        });
        let packed = interpret(operation, std::slice::from_ref(&input)).unwrap();
        assert_eq!(packed[0], Array::matrix(2, 8, [0xc2u8, 0x07].repeat(8)).unwrap());
        assert_eq!(packed[2], Array::matrix(2, 1, vec![1.0f32 / 256.0, 1.0 / 512.0]).unwrap());
        let decode = GpuOperation::Quantization(QuantizationOperation::Nvfp4Dequantize);
        assert_eq!(interpret(decode, &packed), Ok(vec![input.clone()]));

        // A shared maximum outside the tile changes the two block scales and leaves the decoded values unchanged.
        let operation = GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
            global_scaling: Nvfp4GlobalScaling::PerGroup,
            scale_selection: Nvfp4ScaleSelection::FourOverSix,
        });
        let local = interpret(operation, std::slice::from_ref(&input)).unwrap();
        assert_eq!(local[2], Array::matrix(1, 1, vec![6.0f32 / 2688.0]).unwrap());
        let shared = GpuOperation::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(
            Nvfp4ScaleSelection::FourOverSix,
        ));
        let supplied = interpret(shared, &[input.clone(), Array::matrix(1, 1, vec![2688.0f32]).unwrap()]).unwrap();
        assert_ne!(local[1], supplied[1]);
        assert_eq!(supplied[2], Array::matrix(1, 1, vec![1.0f32]).unwrap());
        assert_eq!(interpret(decode, &supplied), Ok(vec![input]));

        // MXFP8 retains the input layout on both outputs, including scales for a column-major tile.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let input_type = ArrayType::new_static(DataType::F32, [2, 32]).with_layout(layout);
        let input = Array::from_elements(input_type, &[1.0f32, -2.0].repeat(32)).unwrap();
        let encode = GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize);
        let decode = GpuOperation::Quantization(QuantizationOperation::Mxfp8Dequantize);
        let tile = interpret(encode, std::slice::from_ref(&input)).unwrap();
        let scales = tile[1].convert_element_type(DataType::F32).unwrap();
        assert_eq!(scales.elements::<f32>(), Ok(vec![1.0f32 / 128.0; 2]));
        assert_eq!(interpret(decode, &tile), Ok(vec![input.convert_element_type(DataType::BF16).unwrap()]));
    }

    #[test]
    fn test_gpu_operation_interpretation_warp_mma() {
        // The first slice cancels the accumulator exactly. Summing the product first would round away the second
        // slice's contribution before cancellation.
        let accumulator = Array::matrix(16, 8, vec![16_777_216.0f32; 16 * 8]).unwrap();
        let left = Array::matrix(16, 32, vec![1.0f32; 16 * 32]).unwrap().convert_element_type(DataType::BF16).unwrap();
        let mut right = vec![0.0f32; 32 * 8];
        right[..8].fill(-16_777_216.0);
        right[128..136].fill(0.5);
        let right = Array::matrix(32, 8, right).unwrap().convert_element_type(DataType::BF16).unwrap();
        let expected = Array::matrix(16, 8, vec![0.5f32; 16 * 8]).unwrap();
        assert_eq!(interpret(GpuOperation::WarpMma, &[accumulator, left, right]), Ok(vec![expected]));
    }

    #[test]
    fn test_gpu_operation_interpretation_wgmma() {
        let left = Array::matrix(64, 16, vec![1.0f32; 64 * 16]).unwrap().convert_element_type(DataType::F16).unwrap();
        let right = Array::matrix(16, 8, [1.0f32, -0.5].repeat(16 * 4))
            .unwrap()
            .convert_element_type(DataType::F16)
            .unwrap();
        let expected = Array::matrix(64, 8, [16.0f32, -8.0].repeat(64 * 4)).unwrap();
        assert_eq!(interpret(GpuOperation::Wgmma { accumulate: false }, &[left, right]), Ok(vec![expected]));

        // The left input needs the exponent range of E5M2 and the right needs the extra fraction bit of E4M3.
        let left = Array::matrix(64, 32, vec![1024.0f32; 64 * 32])
            .unwrap()
            .convert_element_type(DataType::F8E5M2)
            .unwrap();
        let right = Array::matrix(32, 8, [1.125f32, -0.3125].repeat(32 * 4))
            .unwrap()
            .convert_element_type(DataType::F8E4M3FN)
            .unwrap();
        let expected = Array::matrix(64, 8, [36_864.0f32, -10_240.0].repeat(64 * 4)).unwrap();
        assert_eq!(interpret(GpuOperation::Wgmma { accumulate: false }, &[left, right]), Ok(vec![expected]));

        // Direct interpretation checks the instruction signature even without a surrounding kernel.
        assert_eq!(
            interpret(GpuOperation::Wgmma { accumulate: false }, &[]),
            Err(TypeError::invalid("`mosaic_gpu.wgmma` requires two array inputs").into()),
        );
    }

    #[test]
    fn test_gpu_operation_interpretation_wgmma_zero_accumulator() {
        // The second FP8 group rounds -2^24 + 0.5 to -2^24, canceling the first group exactly. A single contraction
        // over both groups would cancel before reaching the final half.
        let mut row = [1.0f32; 64];
        row[..2].fill(256.0);
        row[32..34].fill(256.0);
        let left = Array::matrix(64, 64, row.repeat(64)).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap();
        let mut right = vec![0.0f32; 64 * 8];
        right[..16].fill(32_768.0);
        right[256..272].fill(-32_768.0);
        right[272..280].fill(0.5);
        let right = Array::matrix(64, 8, right).unwrap().convert_element_type(DataType::F8E5M2).unwrap();
        let zero = Array::matrix(64, 8, vec![0.0f32; 64 * 8]).unwrap();
        let inputs = [zero.clone(), left, right];
        let expected = Ok(vec![zero]);
        assert_eq!(interpret(GpuOperation::Wgmma { accumulate: false }, &inputs[1..]), expected);
        assert_eq!(interpret(GpuOperation::Wgmma { accumulate: true }, &inputs), expected);
    }

    #[test]
    fn test_gpu_operation_interpretation_wgmma_accumulate_empty() {
        let accumulator = Array::matrix(0, 0, Vec::<f32>::new()).unwrap();
        let empty = |m, n| Array::matrix(m, n, Vec::<f32>::new()).unwrap().convert_element_type(DataType::F16).unwrap();
        let inputs = [accumulator.clone(), empty(0, 32), empty(32, 0)];
        assert_eq!(interpret(GpuOperation::Wgmma { accumulate: true }, &inputs), Ok(vec![accumulator]));
    }

    #[test]
    fn test_gpu_operation_interpretation_block_scaled_matmul() {
        let element = DataType::F8E4M3FN;
        let scale = DataType::F8E8M0FNU;
        let mxfp8 = vec![
            Array::matrix(128, 64, vec![1.0f32; 128 * 64]).unwrap().convert_element_type(element).unwrap(),
            Array::matrix(64, 32, [1.0f32, 2.0].repeat(64 * 16)).unwrap().convert_element_type(element).unwrap(),
            Array::matrix(128, 2, [1.0f32, 2.0].repeat(128)).unwrap().convert_element_type(scale).unwrap(),
            Array::matrix(32, 2, [4.0f32, 0.5].repeat(32)).unwrap().convert_element_type(scale).unwrap(),
        ];
        let nvfp4 = vec![
            Array::matrix(128, 32, vec![0x42u8; 128 * 32]).unwrap(),
            Array::matrix(32, 32, vec![0x22u8; 32 * 32]).unwrap(),
            Array::matrix(128, 4, [1.0f32, -2.0, 0.5, 2.0].repeat(128))
                .unwrap()
                .convert_element_type(element)
                .unwrap(),
            Array::matrix(32, 4, [0.5f32, 1.0, 2.0, 0.5].repeat(32))
                .unwrap()
                .convert_element_type(element)
                .unwrap(),
        ];

        // Each tensor memory product reuses the same scale copies. The second adds to the first after its wait.
        for (inputs, expected) in [(mxfp8, [160.0f32, 320.0].repeat(128 * 16)), (nvfp4, vec![12.0f32; 128 * 32])] {
            let expected = Array::matrix(128, 32, expected).unwrap();
            assert_eq!(interpret(GpuOperation::BlockScaledMatmul, &inputs), Ok(vec![expected.clone()]));

            let definition = KernelDefinition::<GpuOperation>::trace(product_call(&inputs), |(references, _)| {
                let context = references[0].context();
                let mut values = vec![references[0].read()?, references[1].read()?];
                for (index, rows) in [(2, 128), (3, 32)] {
                    let data_type = inputs[index].r#type().data_type();
                    let blocks = if data_type == DataType::F8E8M0FNU { 2 } else { 4 };
                    let allocate = TmemOperation::AllocateScales { rows, blocks, data_type };
                    let scales = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                    let copy = Extension(Tmem(TmemOperation::CopyScales));
                    let token = context.bind(copy, vec![], &[references[index].read()?, scales.clone()])?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                    values.push(scales);
                }

                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let accumulator = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
                values.extend_from_slice(&accumulator);
                for accumulate in [false, true] {
                    let operation = if inputs[0].r#type().data_type() == DataType::U8 {
                        TmemOperation::MmaNvfp4 { accumulate }
                    } else {
                        TmemOperation::MmaBlockScaled { accumulate }
                    };
                    let token = context.bind(Extension(Tmem(operation)), vec![], &values)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                }

                let result = context.bind(Extension(Tmem(TmemOperation::Load)), vec![], &accumulator)?;
                for allocation in &values[2..] {
                    context.bind(Extension(Tmem(TmemOperation::Release)), vec![], std::slice::from_ref(allocation))?;
                }
                references[4].write(&result[0])
            })
            .unwrap();
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected.add(&expected).unwrap()]));
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_sparse() {
        // Direct interpretation also accepts padded storage. Check that the copy handles the selectors in logical order
        // and preserves the holes in the destination layout.
        let context = EagerContext::new();
        let layout = Layout::Strided(StridedLayout::new(vec![4096, 4096, 32, 2]));
        let tile = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]).with_layout(layout);
        let selectors = Array::from_elements(tile.clone(), &vec![0x44u8; 128 * 16]).unwrap();
        let metadata = ArrayReference::new(Array::uninitialized(tile).unwrap());
        let inputs = [selectors.clone().into(), metadata.clone().into()];
        Tmem(TmemOperation::CopySparseMetadata).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
        assert_eq!(metadata.read().unwrap(), selectors);

        // The selectors retain positions zero and one and omit positions two and three in every group.
        let mut right = vec![0.0f32; 128 * 32];
        right[2 * 32] = f32::NAN;
        right[32 + 1] = f32::NAN;
        right[3 * 32 + 2] = f32::INFINITY;
        right[3] = f32::INFINITY;
        let data_type = DataType::BF16;
        let left = Array::matrix(128, 64, vec![0.0f32; 128 * 64]).unwrap().convert_element_type(data_type).unwrap();
        let right = Array::matrix(128, 32, right).unwrap().convert_element_type(data_type).unwrap();
        let layout = Layout::Strided(StridedLayout::new(vec![256, 8]));
        let output = ArrayType::new_static(DataType::F32, [128, 32]).with_layout(layout);
        let destination = ArrayReference::new(Array::uninitialized(output).unwrap());
        let inputs = [left.into(), right.into(), metadata.into(), destination.clone().into()];
        let product = TmemOperation::MmaSparse { accumulate: false };
        Tmem(product).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
        let result = destination.read().unwrap().elements::<f32>().unwrap();
        assert_eq!([result[0], result[2]], [0.0, 0.0]);
        assert!(result[1].is_nan() && result[3].is_nan());
    }

    #[test]
    fn test_gpu_operation_interpretation_nvfp4() {
        // The first and third pairs contribute 1 and 8. A negative scale reverses the sign of their sum.
        let mut right = vec![0u8; 16];
        right[0] = 0x02;
        right[2] = 0x40;
        let scales = |value, count| {
            Array::matrix(1, count, vec![value; count])
                .unwrap()
                .convert_element_type(DataType::F8E4M3FN)
                .unwrap()
        };
        let mut inputs = vec![
            Array::matrix(1, 8, vec![0x42u8, 0x64, 0, 0, 0, 0, 0, 0]).unwrap(),
            Array::matrix(1, 16, right).unwrap(),
            scales(-2.0f32, 1),
            scales(0.5, 1),
            Array::matrix(1, 1, vec![3.0f32]).unwrap(),
            Array::matrix(1, 4, vec![0x8u8, 0x4, 0xc, 0xe]).unwrap(),
            Array::scalar(2.0f32).unwrap(),
        ];
        let sparse = GpuOperation::Nvfp4Sparse { tensor_scale: true };
        assert_eq!(interpret(sparse, &inputs), Ok(vec![Array::matrix(1, 1, vec![-15.0f32]).unwrap()]));

        // Both the upper bits and the order of the two selected pairs are significant.
        for byte in [0x18u8, 0x01, 0x05] {
            inputs[5] = Array::matrix(1, 4, vec![0x4u8, byte, 0xc, 0xe]).unwrap();
            let error = interpret(sparse, &inputs).unwrap_err();
            assert_eq!(
                error.downcast_custom::<AssertionError>(),
                Some(&AssertionError::Failed {
                    message: "`mosaic_gpu.nvfp4_sparse` requires two ordered pair indices in each metadata byte"
                        .to_owned(),
                    observations: vec![
                        ("index".to_owned(), "1".to_owned()),
                        ("byte".to_owned(), format!("0x{byte:02x}")),
                    ],
                }),
            );
        }

        // Dense blocks cover half as many elements. Omitting the tensor scale keeps the original product.
        let mut left = vec![0u8; 16];
        left[0] = 0x42;
        left[2] = 0x64;
        inputs.truncate(5);
        inputs[0] = Array::matrix(1, 16, left).unwrap();
        inputs[2] = scales(-2.0f32, 2);
        inputs[3] = scales(0.5, 2);
        let dense = GpuOperation::Nvfp4 { tensor_scale: false };
        assert_eq!(interpret(dense, &inputs), Ok(vec![Array::matrix(1, 1, vec![-6.0f32]).unwrap()]));
    }

    #[test]
    fn test_gpu_operation_interpretation_nvfp4_sparse_accumulation() {
        // The first two pairs of each group survive. A sparse instruction spans 128 logical elements. Its second half
        // contributes 0.5 to -2^24, which rounds away before cancellation with the first issue.
        let mut left = vec![0u8; 64];
        left[..8].fill(0x66);
        left[32..40].fill(0x66);
        left[48] = 0x02;
        let mut right = vec![0u8; 128];
        for i in 0..4 {
            right[4 * i..4 * i + 2].fill(0x66);
            right[64 + 4 * i..66 + 4 * i].fill(0xee);
        }
        right[96] = 0x01;
        let scales = Array::matrix(1, 8, [256.0f32, 1.0, 1.0, 1.0].repeat(2))
            .unwrap()
            .convert_element_type(DataType::F8E4M3FN)
            .unwrap();
        let inputs = [
            Array::matrix(1, 64, left).unwrap(),
            Array::matrix(1, 128, right).unwrap(),
            scales.clone(),
            scales,
            Array::matrix(1, 1, vec![1.0f32]).unwrap(),
            Array::matrix(1, 32, vec![0x04u8; 32]).unwrap(),
        ];
        let sparse = GpuOperation::Nvfp4Sparse { tensor_scale: false };
        assert_eq!(interpret(sparse, &inputs), Ok(vec![inputs[4].clone()]));
    }

    /// Compares one kernel per element type with the interpreter on ordinary and special values. NaN payloads can
    /// differ.
    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a CUDA GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_arithmetic_gpu() {
        let path = PathBuf::from(std::env::var_os("PJRT_PLUGIN_CUDA_13_LIB").unwrap());
        let options = ClientOptions::GPU(GpuClientOptions {
            allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
            ..Default::default()
        });
        let session = Session::builder().plugin(load_plugin(&path).unwrap()).client_options(options).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let session = session.with_device_mesh(mesh.clone());
        let device = session.client().addressable_devices().unwrap().remove(0);
        let PjrtValue::String(capability) = device.attribute("compute_capability").unwrap() else { panic!() };
        let (major, minor) = capability.split_once('.').unwrap();
        let binding = KernelCompilerBinding::new(
            Compiler,
            Target::new(major.parse().unwrap(), minor.parse().unwrap()).unwrap(),
            Options::default(),
            KernelSchedule::default(),
            MosaicGpuCustomCallAdapter,
            64,
        )
        .unwrap();

        // The list covers ties, the largest `F32` value below one half, subnormals and an odd integer that `F32` cannot
        // increase by one half.
        let singles = [
            0.0f32,
            0.3,
            0.49999997,
            0.5,
            1.0,
            1.5,
            2.5,
            3.7,
            100.0,
            8388609.0,
            1e-10,
            1e-40,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ]
        .into_iter()
        .flat_map(|value| [value, -value])
        .collect::<Vec<_>>();
        let doubles = singles
            .iter()
            .map(|&value| f64::from(value))
            .chain([0.49999999999999994, 1e-310, -1e-310, f64::MIN_POSITIVE, f64::MAX, f64::MIN])
            .collect::<Vec<_>>();
        let words = [0, 1, -1, 2, -2, 6, 7, -8, 31, 32, 33, 64, i32::MAX, i32::MIN, i32::MIN + 1];
        let longs = words.iter().map(|&value| i64::from(value)).chain([63, 1 << 40, i64::MAX, i64::MIN]);
        let longs = longs.collect::<Vec<_>>();

        for (inputs, divisor) in [
            (combinations(&singles), Array::scalar(7.0f32)),
            (combinations(&doubles), Array::scalar(7.0f64)),
            (combinations(&words), Array::scalar(7i32)),
            (combinations(&longs), Array::scalar(7i64)),
            (combinations(&words.map(|value| value as u32)), Array::scalar(7u32)),
            (combinations(&longs.iter().map(|&value| value as u64).collect::<Vec<_>>()), Array::scalar(7u64)),
        ] {
            // Every program handles one row, which keeps the results of all operations within its shared memory.
            let divisor = divisor.unwrap();
            let data_type = divisor.r#type().data_type();
            let count = inputs[0].r#type().element_count().unwrap().unwrap().isqrt();
            let row = ArrayType::new_static(data_type, [1, count]);
            let types = [row.clone(), row.clone(), row, divisor.r#type().into_owned()];
            let cases = arithmetic(data_type, count);
            let outputs = cases.iter().map(|(operation, positions, _)| {
                let types = positions.iter().map(|&position| types[position].clone()).collect::<Vec<_>>();
                let output = operation.infer_output_types(&types, &[]).unwrap().remove(0);
                (output.element_count().unwrap().unwrap(), KernelParameterAccess::WriteOnly)
            });
            let parameters = [(count, KernelParameterAccess::ReadOnly); 3].into_iter().chain(outputs);
            let parameters = parameters.map(|(columns, access)| {
                let window = ParameterWindow::BlockIndices {
                    block_shape: vec![1, columns],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
                };
                (ArrayType::new_static(data_type, [count, columns]), access, window)
            });

            let grid = Grid::new(vec![GridAxis::parallel(count)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters.collect(), vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let mut values = references[..3].iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
                values.push(context.lift(ArrayIrValue::Array(divisor))?);
                for ((operation, positions, _), output) in cases.iter().zip(&references[3..]) {
                    let inputs = positions.iter().map(|&position| values[position].clone()).collect::<Vec<_>>();
                    output.write(&context.bind(operation.clone(), vec![], &inputs)?[0])?;
                }
                Ok(())
            })
            .unwrap();

            let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding.clone());
            let compiled = session.compile_kernel(&definition, options, count).unwrap();
            let loaded = session.load_kernel(&compiled, &binding, &mesh).unwrap();
            let arguments = inputs.iter().map(|input| {
                XlaArray::from_host_buffer(&session, input.r#type().into_owned(), None, None, input.storage_bytes())
                    .unwrap()
            });
            let outputs = loaded.execute(arguments.collect()).unwrap();
            let expected = definition.interpret(inputs.to_vec(), count).unwrap();
            assert_eq!([outputs.len(), expected.len()], [cases.len(); 2]);

            // Compare encodings, whose distance counts units in the last place and which also tell apart signed zeros.
            let width = data_type.bit_width() / 8;
            let infinity = match data_type {
                DataType::F32 => u64::from(f32::INFINITY.to_bits()),
                DataType::F64 => f64::INFINITY.to_bits(),
                _ => u64::MAX,
            };
            let is_nan = |bits: u64| bits & (u64::MAX >> (65 - 8 * width)) > infinity;
            let decode = |bytes: &[u8]| {
                let mut bits = [0; 8];
                bits[..width].copy_from_slice(bytes);
                u64::from_le_bytes(bits)
            };
            for (((operation, _, tolerance), output), expected) in cases.iter().zip(&outputs).zip(&expected) {
                let output = output.copy_to_host_bytes().unwrap();
                assert_eq!(output.len(), expected.storage_bytes().len());
                for (index, (actual, expected)) in
                    output.chunks_exact(width).zip(expected.storage_bytes().chunks_exact(width)).enumerate()
                {
                    let (actual, expected) = (decode(actual), decode(expected));
                    assert!(
                        is_nan(actual) && is_nan(expected) || actual.abs_diff(expected) <= *tolerance,
                        "{operation:?} of {data_type} returned {actual:#x} instead of {expected:#x} at index {index}",
                    );
                }
            }
        }
    }
}
