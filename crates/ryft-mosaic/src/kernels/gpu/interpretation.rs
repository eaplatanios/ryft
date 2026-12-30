//! Host interpretation of Mosaic GPU operations.
//!
//! The [kernel interpreter](ryft_kernels::KernelDefinition::interpret) owns reference lifetimes and the visibility of
//! asynchronous writes. These rules supply the logical contents of the tiles. A two-block product owns a single tile of
//! 128 or 256 rows. The first half of the rows belongs to the first block and the remaining rows to its peer. The
//! interpreter computes the whole tile without simulating the timing of the two blocks or the physical layout of tensor
//! memory.
//!
//! Each native matrix instruction contributes one eager partial product, rounded to the type of the accumulator.
//! Hardware can round differently within an instruction, which matters most for `f16` accumulators. Two kinds of tensor
//! memory products instead follow the arithmetic measured on compute capability 10.0, whatever the target. Products of
//! `f32` inputs match its results bit for bit. So do its dense block-scaled products and 4:8 sparse products of packed
//! `E2M1` inputs unless a partial sum is subnormal. Products of `i8` inputs are exact, with `i32` sums that wrap like
//! the native ones. Portable array operations retain their own accumulation rules.

use std::ops::Range;

use ryft_core::{
    Abs, Add, And, Array, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayReference, ArrayType, AssertionError,
    BlockDequantize, BlockQuantize, BlockQuantizedValue, BlockScaleRule, Concretizable, ConvertElementType, DataType,
    Dot, DotDimensionNumbers, EagerContext, InterpretableOperation, InterpretationDriver, Maximum, Minimum, Mul,
    Nvfp4GlobalScaling, Nvfp4ScaleSelection, Operation, Or, ProgramError, Reduce, ReferenceAccessOperation,
    ReferenceType, Reshape, Slice, Transpose, TypeError, Typed, ValueProjection, Xor, bf16, f16,
};
use ryft_kernels::{KernelExtension, KernelOperation};

use crate::kernels::gpu::operations::{AtomicOperation, GpuOperation};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::tmem::{Accumulation, TmemOperation, format_tmem_sparse_metadata, sparse_shape};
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
            Self::Tmem(access) => {
                // Keep the original allocation behind each view. A write through the selected reference must be
                // visible to later accesses through the root after the corresponding wait.
                let operation = access.operation();
                let mut selected = inputs[..operation.base_input_count()].to_vec();
                for (index, input) in selected.iter_mut().enumerate() {
                    if let Some(slice) = self.reference_slice(index) {
                        let reference = ValueProjection::<ReferenceType<ArrayType>>::projected(input)?;
                        *input = slice.select(reference, inputs)?.into();
                    }
                }

                // Sparse metadata is copied in formatted tiles. Only after undoing the format can we select
                // the requested contraction interval from each row.
                let mut bytes = None;
                if let Some(input) = access.metadata_input() {
                    let slice = access.reference_slice(input).unwrap();
                    let offset =
                        if let Some(index) = slice.index() { Some(array(index.input)?.concretize()?) } else { None };
                    let reference = ValueProjection::<ReferenceType<ArrayType>>::projected(&inputs[input])?;
                    let shape = sparse_shape(reference.r#type().referent()).unwrap();
                    let logical = ArrayType::new_static(DataType::U8, shape);
                    let axis = slice.axes(&logical, offset)?[1];
                    let start = axis.start() / 8;
                    bytes = Some(start..start + axis.size() / 8);
                }

                return operation.interpret(&selected, &output_types, bytes);
            }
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
            Self::Trace { id } => {
                let buffer = ValueProjection::<ReferenceType<ArrayType>>::projected(&inputs[0])?;
                buffer.update(|current| {
                    let mut words = current.elements::<u64>()?;
                    let capacity = (words.len() - 1) / 2;

                    // Clamp before incrementing so even an arbitrary initial count cannot wrap or index past
                    // the window. The interpreter has no device clock.
                    let count = words[0].min(capacity as u64);
                    if count < capacity as u64 {
                        let index = 1 + 2 * count as usize;
                        words[index] = u64::from(id);
                        words[index + 1] = 0;
                    }

                    words[0] = count + 1;

                    Ok((Array::from_elements(current.r#type().into_owned(), &words)?, ()))
                })?;

                return Ok(vec![]);
            }
            Self::Native(_) => {
                return Err(ProgramError::UnsupportedOperation {
                    message: "the host interpreter cannot execute unchecked native code".into(),
                });
            }
            Self::Exchange(_) => {
                // The protocol interpreter stores the received arrays while the body is suspended.
                return Ok(vec![]);
            }
            Self::Swizzle { bytes, inverse } => vec![swizzle(array(0)?, usize::from(bytes), inverse)?],
            Self::WarpMma => vec![matmul(array(1)?, array(2)?, Some(array(0)?.clone()), DataType::F32, 16)?],
            Self::Wgmma { accumulate: false } => vec![wgmma(array(0)?, array(1)?, None)?],
            Self::Wgmma { accumulate: true } => vec![wgmma(array(1)?, array(2)?, Some(array(0)?.clone()))?],
            Self::BlockScaledMatmul => {
                vec![block_scaled_matmul(array(0)?, array(1)?, array(2)?, array(3)?, false, None)?]
            }
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                let (left, step) = if matches!(self, Self::Nvfp4Sparse { .. }) {
                    (expand_sparse_fp4(array(0)?, &array(5)?.elements::<u8>()?)?, 128)
                } else {
                    (array(0)?.clone(), 64)
                };

                // The right matrix and its scales index output columns first. Keep the expanded values in `f32`
                // so the reference introduces no intermediate `bf16` rounding.
                let left = BlockQuantizedValue::new(unpack_pairs(&left)?, array(2)?.clone());
                let right = unpack_pairs(array(1)?)?.transpose([1, 0])?;
                let right = BlockQuantizedValue::new(right, array(3)?.transpose([1, 0])?);
                let left = left.block_dequantize(1, DataType::F32)?;
                let right = right.block_dequantize(0, DataType::F32)?;
                let mut product = matmul(&left, &right, None, DataType::F32, step)?;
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
        metadata_bytes: Option<Range<usize>>,
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let array = |index: usize| ValueProjection::<ArrayType>::projected(&inputs[index]);
        let reference = |index: usize| ValueProjection::<ReferenceType<ArrayType>>::projected(&inputs[index]);
        let left = || if self.left_in_tmem() { reference(0)?.read() } else { Ok(array(0)?.clone()) };

        // The first product can initialize the destination. Resolve its condition before reading any prior sum.
        let accumulator = |accumulate| -> Result<_, ProgramError> {
            let index = self.destination_index();
            let accumulate = match accumulate {
                Accumulation::Constant(value) => value,
                Accumulation::Runtime => array(index + 1)?.concretize()?,
            };
            let destination = reference(index)?;
            let initial = if accumulate { Some(destination.read()?) } else { None };
            Ok((destination, initial))
        };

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
            Self::Mma { accumulate, .. } => {
                let left = left()?;
                let (destination, initial) = accumulator(accumulate)?;
                let accumulator = destination.r#type().referent().data_type();
                let data_type = left.r#type().data_type();
                let product = if data_type == DataType::F32 {
                    tf32_matmul(&left, array(1)?, initial)?
                } else {
                    matmul(&left, array(1)?, initial, accumulator, 256 / data_type.bit_width())?
                };
                (destination, product)
            }
            Self::MmaSparse { accumulate, .. } | Self::MmaSparseBlockScaled { accumulate } => {
                let (destination, initial) = accumulator(accumulate)?;
                let metadata = reference(self.destination_index() - 1)?.read()?;
                let scales = if matches!(self, Self::MmaSparseBlockScaled { .. }) {
                    Some([reference(2)?.read()?, reference(3)?.read()?])
                } else {
                    None
                };

                let accumulator = destination.r#type().referent().data_type();
                let left = left()?;
                let selectors = sparse_selectors(&metadata, left.r#type().data_type(), metadata_bytes)?;
                let product = match scales {
                    Some([left_scales, right_scales]) if left.r#type().data_type() == DataType::U8 => {
                        // An omitted element can become zero because `E2M1` has no infinities or NaNs and every scale
                        // also covers retained elements.
                        let groups = selectors.iter().flat_map(|code| [code & 15, code >> 4]).collect::<Vec<_>>();
                        let left = expand_sparse_fp4(&left, &groups)?;
                        block_scaled_matmul(&left, array(1)?, &left_scales, &right_scales, true, initial)?
                    }
                    scales => sparse_matmul(&left, array(1)?, &selectors, scales, initial, accumulator)?,
                };

                (destination, product)
            }
            Self::MmaBlockScaled { accumulate, .. } | Self::MmaNvfp4 { accumulate, .. } => {
                let (destination, initial) = accumulator(accumulate)?;
                let mut left_scales = reference(2)?.read()?;
                let right_scales = reference(3)?.read()?;

                // The device cannot fold the signs of the left scales into an input that is already in tensor memory.
                if self.left_in_tmem() && left_scales.r#type().data_type() == DataType::F8E4M3FN {
                    left_scales = left_scales.abs()?;
                }

                let product = block_scaled_matmul(&left()?, array(1)?, &left_scales, &right_scales, false, initial)?;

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

/// Contracts eight elements per instruction with the `TF32` arithmetic of tensor memory products.
///
/// NVIDIA does not specify this arithmetic. The rules come from measurements on compute capability 10.0 (i.e., B200)
/// and reproduce its results bit for bit, including for infinities, subnormal values and sums that overflow. The other
/// targets with tensor memory have not been measured.
///
///   1. Each input loses its low 13 mantissa bits before anything else, so a NaN whose payload fits in those bits
///      becomes an infinity. Subnormal values keep their remaining bits.
///   2. The eight exact products and the accumulator align to the largest exponent among the non-zero terms, where the
///      exponent of a product is the sum of the exponents of its inputs. Each term loses the bits more than 25 binary
///      places below that exponent.
///   3. The exact sum of the aligned terms rounds toward zero to `f32`. Only a sum of at least `2^128` in magnitude
///      becomes infinite. A zero result is always positive and a NaN result always has the bits `0x7fffffff`.
fn tf32_matmul(left: &Array, right: &Array, initial: Option<Array>) -> Result<Array, ProgramError> {
    /// Alignment exponent when every term is smaller, also measured on compute capability 10.0.
    const MINIMUM_EXPONENT: i32 = -133;

    let rows = left.r#type().dimension(0).value().unwrap();
    let contraction = right.r#type().dimension(0).value().unwrap();
    let columns = right.r#type().dimension(1).value().unwrap();

    let truncate = |value: f32| {
        let value = f64::from(f32::from_bits(value.to_bits() & !0x1fff));
        (value, exponent(value).max(f32::MIN_EXP - 1))
    };

    let left = left.elements::<f32>()?.into_iter().map(truncate).collect::<Vec<_>>();
    let right = right.elements::<f32>()?.into_iter().map(truncate).collect::<Vec<_>>();
    let mut output = match initial {
        Some(initial) => initial.elements::<f32>()?,
        None => vec![0.0; rows * columns],
    };

    for (index, output) in output.iter_mut().enumerate() {
        let (row, column) = (index / columns, index % columns);
        for start in (0..contraction).step_by(8) {
            let initial = f64::from(*output);
            let mut terms = [(initial, exponent(initial).max(f32::MIN_EXP - 1)); 9];
            for (k, term) in (start..).zip(&mut terms[1..]) {
                let (left, right) = (left[row * contraction + k], right[k * columns + column]);
                *term = (left.0 * right.0, left.1 + right.1);
            }

            // A zero can have a larger exponent than every other term but does not affect the alignment.
            let exponents = terms.iter().filter(|term| term.0 != 0.0).map(|term| term.1);
            *output = instruction_sum(&terms.map(|term| term.0), exponents.fold(MINIMUM_EXPONENT, i32::max) - 25);
        }
    }

    Array::matrix(rows, columns, output)
}

/// Computes a tensor memory product with block scales. The right scales always index output columns first and can have
/// more rows than there are columns. Only the packed right input also stores its elements in that order. With `sparse`,
/// the packed left input holds zeros at its omitted positions and every instruction consumes twice as many logical
/// elements.
///
/// Each native instruction adds its terms to the accumulator and rounds once toward zero. An overflow therefore gives
/// an infinity instead of the NaN that separately dequantized `f32` inputs can give. A term is the product of two
/// scaled `fp8` elements or the exact sum of 16 consecutive products of `E2M1` elements, which share their scales. In a
/// sparse product, only the retained elements count toward the 16. Before the addition, the device drops the bits of
/// every term and of the accumulator that lie too far below the largest exponent. It keeps 25 places for `fp8` inputs
/// and 35 places for `E2M1` inputs. The exponent of a product is the sum of the exponents of its inputs, which
/// [`scaled_elements`] defines. Products that are zero do not count, but products that cancel do.
///
/// These rules come from measurements on compute capability 10.0 (B200). They reproduce its results bit-for-bit unless
/// a partial sum is subnormal, which can change its last bits. For scale formats and sparse products that require
/// compute capability 10.7, the interpreter applies the same rounding model without a bit-for-bit guarantee.
fn block_scaled_matmul(
    left: &Array,
    right: &Array,
    left_scales: &Array,
    right_scales: &Array,
    sparse: bool,
    initial: Option<Array>,
) -> Result<Array, ProgramError> {
    let packed = left.r#type().data_type() == DataType::U8;
    let (left, right) =
        if packed { (unpack_pairs(left)?, unpack_pairs(right)?) } else { (left.clone(), right.transpose([1, 0])?) };

    let (step, group, places) = match (packed, sparse) {
        (true, true) => (128, 32, 35),
        (true, false) => (64, 16, 35),
        (false, _) => (32, 1, 25),
    };

    let rows = left.r#type().dimension(0).value().unwrap();
    let columns = right.r#type().dimension(0).value().unwrap();
    let contraction = left.r#type().dimension(1).value().unwrap();
    let left = scaled_elements(&left, left_scales)?;
    let right = scaled_elements(&right, right_scales)?;
    let mut output = match initial {
        Some(initial) => initial.elements::<f32>()?,
        None => vec![0.0; rows * columns],
    };

    for (index, output) in output.iter_mut().enumerate() {
        let left = left[index / columns * contraction..][..contraction].chunks(step);
        let right = right[index % columns * contraction..][..contraction].chunks(step);
        for (left, right) in left.zip(right) {
            let initial = f64::from(*output);
            let mut terms = vec![initial];
            terms.extend(
                left.chunks(group)
                    .zip(right.chunks(group))
                    .map(|(left, right)| left.iter().zip(right).map(|(left, right)| left.0 * right.0).sum::<f64>()),
            );

            // Without any non-zero term, the sum is zero for every alignment.
            let products = left.iter().zip(right).filter(|(left, right)| left.0 * right.0 != 0.0);
            let products = products.map(|(left, right)| left.1 + right.1);
            let accumulator = (initial != 0.0).then(|| exponent(initial).max(f32::MIN_EXP - 1));
            *output = instruction_sum(&terms, products.chain(accumulator).max().unwrap_or(0) - places);
        }
    }

    Array::matrix(rows, columns, output)
}

/// Adds the exact terms of one native instruction the way the device does. It drops the bits of every term below
/// `2^place`, adds the rest exactly and rounds the sum toward zero. Infinities and NaNs propagate, sums of at least
/// `2^128` in magnitude become infinite, zero results are positive and NaN results have the bits `0x7fffffff`.
fn instruction_sum(terms: &[f64], place: i32) -> f32 {
    let mut sum = terms.iter().sum::<f64>();
    if sum.is_finite() {
        let unit = 2.0f64.powi(place);
        sum = terms.iter().map(|term| (term / unit).trunc() * unit).sum();
    }

    // The conversion rounds to nearest. Step back if it moved away from zero.
    let rounded = sum as f32;
    let away = f64::from(rounded).abs() > sum.abs() && sum.abs() < 2.0f64.powi(128);
    let rounded = if away { f32::from_bits(rounded.to_bits() - 1) } else { rounded };

    if rounded.is_nan() { f32::from_bits(0x7fff_ffff) } else { rounded + 0.0 }
}

/// Returns every element of a matrix times the scale of its block along the rows, together with the exponent that
/// aligns its products. For an `fp8` element this is the sum of the exponents of the element and its scale. For an
/// `E2M1` element it is only the exponent of the scale. Subnormal elements and scales use the exponent of the
/// smallest normal value of their respective types.
fn scaled_elements(input: &Array, scales: &Array) -> Result<Vec<(f64, i32)>, ProgramError> {
    let smallest = match input.r#type().data_type() {
        DataType::F8E4M3FN => Some(-6),
        DataType::F8E5M2 => Some(-14),
        _ => None,
    };

    let smallest_scale = match scales.r#type().data_type() {
        DataType::F8E4M3FN => -6,
        DataType::F8E5M3FNU => -14,
        _ => -127,
    };
    let columns = input.r#type().dimension(1).value().unwrap();
    let blocks = scales.r#type().dimension(1).value().unwrap();
    let elements = input.convert_element_type(DataType::F64)?.elements::<f64>()?;
    let scales = scales.convert_element_type(DataType::F64)?.elements::<f64>()?;

    let scaled = elements.iter().enumerate().map(|(index, &element)| {
        let scale = scales[index / columns * blocks + index % columns / (columns / blocks)];
        let element_exponent = smallest.map_or(0, |smallest| exponent(element).max(smallest));
        (element * scale, element_exponent + exponent(scale).max(smallest_scale))
    });

    Ok(scaled.collect())
}

/// Returns the unbiased exponent of a normal `f64` value.
fn exponent(value: f64) -> i32 {
    ((value.to_bits() >> 52) & 0x7ff) as i32 - 1023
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

/// Returns the selectors of a formatted metadata tile in row-major order, with four retained positions per byte.
fn sparse_selectors(
    metadata: &Array,
    input_type: DataType,
    selection: Option<Range<usize>>,
) -> Result<Vec<u8>, ProgramError> {
    let shape = metadata.r#type().static_shape().unwrap();
    let [row_tiles, column_tiles, height, bytes] = *shape.dimensions() else { unreachable!() };

    // Formatting an individual tile a second time restores the position order within that tile. Then join the tiles
    // across each row.
    let tiles = metadata.reshape([row_tiles * column_tiles * height, bytes])?;
    let selectors = format_tmem_sparse_metadata(&tiles, input_type)?
        .reshape([row_tiles, column_tiles, height, bytes])?
        .transpose([0, 2, 1, 3])?;

    let mut selectors = selectors.logical_bytes();
    if let Some(range) = selection {
        let width = column_tiles * bytes;
        let selected = range.len();
        for row in 0..row_tiles * height {
            let start = row * width + range.start;
            selectors.copy_within(start..start + selected, row * selected);
        }
        selectors.truncate(row_tiles * height * selected);
    }

    Ok(selectors)
}

/// Multiplies only the retained elements in each instruction. An omitted position skips the corresponding right-hand
/// side value even if it is infinite or NaN. A retained zero still multiplies that value. Each unscaled instruction
/// rounds its partial product to the type of the accumulator before addition. The `F32` partial products of `I8` inputs
/// are exact. With block scales the interpreter applies the rounding rule of [`block_scaled_matmul`] to the combined
/// sum of the accumulator and retained products.
fn sparse_matmul(
    left: &Array,
    right: &Array,
    selectors: &[u8],
    scales: Option<[Array; 2]>,
    initial: Option<Array>,
    accumulator: DataType,
) -> Result<Array, ProgramError> {
    let rows = left.r#type().dimension(0).value().unwrap();
    let contraction = right.r#type().dimension(0).value().unwrap();
    let columns = right.r#type().dimension(1).value().unwrap();
    let data_type = left.r#type().data_type();
    let step = 512 / data_type.bit_width();

    let position = |index: usize| {
        let selector = (selectors[index / 4] >> (2 * (index % 4))) & 3;
        4 * (index / 2) % contraction + usize::from(selector)
    };

    // A scaled input can exceed `F32` even when its product is small. Apply the dense alignment rule to the
    // 32 retained products of each sparse instruction and round only after adding the accumulator.
    if let Some([left_scales, right_scales]) = scales {
        let left = scaled_elements(left, &left_scales)?;
        let right = scaled_elements(&right.transpose([1, 0])?, &right_scales)?;
        let mut output = match initial {
            Some(initial) => initial.elements::<f32>()?,
            None => vec![0.0; rows * columns],
        };

        for (index, output) in output.iter_mut().enumerate() {
            let row = index / columns * (contraction / 2);
            let column = index % columns * contraction;
            for start in (row..row + contraction / 2).step_by(32) {
                let initial = f64::from(*output);
                let mut terms = [(initial, exponent(initial).max(f32::MIN_EXP - 1)); 33];
                for (i, term) in (start..).zip(&mut terms[1..]) {
                    let (left, right) = (left[i], right[column + position(i)]);
                    *term = (left.0 * right.0, left.1 + right.1);
                }

                let exponents = terms.iter().filter(|term| term.0 != 0.0).map(|term| term.1);
                *output = instruction_sum(&terms.map(|term| term.0), exponents.max().unwrap_or(0) - 25);
            }
        }

        return Array::matrix(rows, columns, output);
    }

    let left = left.convert_element_type(DataType::F32)?.elements::<f32>()?;
    let right = right.convert_element_type(DataType::F32)?.elements::<f32>()?;
    let mut sum = initial;
    for start in (0..contraction).step_by(step) {
        let mut partial = vec![0.0f32; rows * columns];
        for (row, output) in partial.chunks_mut(columns).enumerate() {
            for i in 0..step / 2 {
                let index = (row * contraction + start) / 2 + i;
                let k = position(index);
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

/// Restores the omitted zeros of a sparse `E2M1` matrix. Each code selects two positions out of four. In the 4:8
/// format each position holds a pair of elements, so one code consumes two input bytes. The 2:4 format uses twice
/// as many codes and places the two elements of each input byte independently.
fn expand_sparse_fp4(input: &Array, codes: &[u8]) -> Result<Array, ProgramError> {
    let shape = input.r#type().static_shape().unwrap();
    let [rows, columns] = shape.dimensions() else { unreachable!() };
    let output_type = input.r#type().into_owned().with_layout(None).with_shape([*rows, columns * 2]);
    let retained = input.elements::<u8>()?;
    let individual = codes.len() == retained.len();
    let mut expanded = vec![0u8; Array::element_count(&output_type)?];

    for (index, &code) in codes.iter().enumerate() {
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

        if individual {
            let byte = retained[index];
            for (position, value) in [(first, byte & 15), (second, byte >> 4)] {
                expanded[2 * index + position / 2] |= value << (4 * (position % 2));
            }
        } else {
            expanded[4 * index + first] = retained[2 * index];
            expanded[4 * index + second] = retained[2 * index + 1];
        }
    }

    Array::from_elements(output_type, &expanded)
}

#[cfg(test)]
pub(super) mod tests {
    #[cfg(feature = "xla")]
    use std::collections::HashSet;
    #[cfg(feature = "xla")]
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Context, EmptyRegionDriver, Layout, Provenance, ReductionKind, ReferenceRead, ReferenceWrite, StridedLayout,
        TiledLayout,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelDebugOptions, KernelDefinition,
        KernelInterpretationError, KernelParameter, KernelParameterAccess, MappingExpression, ParameterWindow,
    };

    #[cfg(feature = "xla")]
    use ryft_core::{
        AbsOperation, Add, ArrayElement, ArrayOperation, Atan2Operation, Broadcast, CeilOperation, ClampOperation,
        Compare, ComparisonDirection, ConcatenateOperation, Condition, ConvertElementType, CosOperation,
        CountLeadingZerosOperation, DimensionToScalar, DivOperation, ErfOperation, ExpM1Operation, FloorOperation,
        Ln1pOperation, LogOperation, LogisticOperation, MeshAxis, MeshAxisType, Mul, NamedAxes, PowOperation,
        RemOperation, Reshape, RoundOperation, RoundingMethod, Select, ShiftKind, ShiftOperation, SignOperation,
        SinOperation, SliceOperation, SqrtOperation, StagingContext, Sub, TanOperation, TanhOperation, Tracer, bf16,
    };
    #[cfg(feature = "xla")]
    use ryft_kernels::{
        KernelCompilationError, KernelCompiler, KernelContextExtension, KernelOperation, KernelReferenceTarget,
        KernelSchedule,
    };
    #[cfg(feature = "xla")]
    use ryft_pjrt::Value as PjrtValue;
    #[cfg(feature = "xla")]
    use ryft_xla::{Array as XlaArray, CompilationOptions, KernelCompilerBinding, Session};

    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::tests::{sliced_scale_product, sliced_sparse_product, trace_events};
    use crate::kernels::gpu::tmem::TmemSlice;

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{
        gpu_session, long_scale_product, run_gpu_kernel, run_gpu_kernel_outputs, tmem_product,
    };
    #[cfg(feature = "xla")]
    use crate::kernels::gpu::{Compiler, Error, Launch, Options, Target};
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

    /// Checks the square, event order, counts and both guards of each program against the same reference on the
    /// host and device. Only device execution supplies timestamps.
    fn check_trace_events(device: bool, run: impl Fn(&KernelDefinition<GpuOperation>, &[Array]) -> Vec<Vec<u8>>) {
        let values = (0..512).map(|index| ((index % 17) as f32 - 8.0) / 8.0).collect::<Vec<_>>();
        let squares = Array::vector(values.iter().map(|&x| x * x).collect()).unwrap();
        let input = Array::vector(values).unwrap();
        let baseline = run(&trace_events(0, &[]), std::slice::from_ref(&input));
        assert_eq!(baseline, [squares.logical_bytes()]);

        // A counter alone, an exact fill, and repeated events with uneven initial counts. The last program
        // starts with a count that would wrap on an unchecked increment.
        for (words, ids, counts) in
            [(1, &[1, 2][..], [0; 4]), (5, &[1, 2], [0; 4]), (7, &[u32::MAX, 3, 3, 7], [0, 1, 3, u64::MAX])]
        {
            let definition = trace_events(words, ids);
            let stride = words + 2;
            let mut expected = (0..4 * stride).map(|index| 100 + index as u64).collect::<Vec<_>>();
            for (program, &count) in counts.iter().enumerate() {
                expected[program * stride + 1] = count;
                // An unwritten timestamp must fail the check even if the initial contents are monotonic.
                if device {
                    let first = program * stride + 3;
                    for slot in count as usize..words / 2 {
                        expected[first + 2 * slot] = 0;
                    }
                }
            }
            let buffer = Array::vector(expected.clone()).unwrap();
            let outputs = run(&definition, &[input.clone(), buffer]);
            let [actual, trace] = outputs.as_slice() else { panic!("expected a square and trace buffer") };
            assert_eq!(actual, &baseline[0]);
            let trace = trace.as_chunks::<8>().0.iter().copied().map(u64::from_ne_bytes).collect::<Vec<_>>();
            let capacity = words / 2;
            for (program, count) in counts.into_iter().enumerate() {
                let first = program * stride + 1;
                expected[first] = count.saturating_add(ids.len() as u64).min(capacity as u64 + 1);
                let mut previous = 0;
                for (slot, &id) in (count as usize..capacity).zip(ids) {
                    let index = first + 1 + 2 * slot;
                    expected[index] = u64::from(id);
                    let time = trace[index + 1];
                    assert_eq!(time != 0, device);
                    assert!(time >= previous);
                    previous = time;
                    expected[index + 1] = time;
                }
            }

            assert_eq!(trace, expected);
        }
    }

    /// Builds a single grid point that reads whole matrices and writes one product.
    fn product_call(inputs: &[Array], columns: usize) -> KernelCallOperation {
        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        let rows = inputs[0].r#type().dimension(0).value().unwrap();
        let output = ArrayType::new_static(DataType::F32, [rows, columns]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        KernelCallOperation::new(Grid::empty(), parameters).unwrap()
    }

    /// Stores two disjoint tiles in one allocation, then selects the second tile or the tile named by the low bit
    /// of a runtime scalar. Every element is distinct so a wrong row or column changes the answer.
    fn sliced_accumulator(rows: usize, index: Option<u32>) -> (KernelDefinition<GpuOperation>, Vec<Array>) {
        let tile = |start: usize| {
            let values = (start..start + rows * 64).map(|element| element as f32).collect();
            Array::matrix(rows, 64, values).unwrap()
        };
        let mut inputs = vec![tile(0), tile(rows * 64)];
        if let Some(index) = index {
            inputs.push(Array::scalar(index).unwrap());
        }

        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        let output = inputs[0].r#type().into_owned();
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();

        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: rows as u16, columns: 128, data_type: DataType::F32 };
            let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
            let tiles = [references[0].read()?, references[1].read()?];
            for (tile, start) in tiles.into_iter().zip([0, 64]) {
                let store = TmemOperation::Store.with_slice(1, TmemSlice::new(start, 64)?)?;
                context.bind(Extension(Tmem(store)), vec![], &[tile, allocation.clone()])?;
            }

            let mut inputs = vec![allocation.clone()];
            let slice = if index.is_some() {
                let mask = context.lift(ArrayIrValue::Array(Array::scalar(1u32)?))?;
                inputs.push(references[2].read()?.and(&mask)?);
                TmemSlice::new(0, 64)?.with_index(64, 2)?
            } else {
                TmemSlice::new(64, 64)?
            };
            let load = TmemOperation::Load.with_slice(0, slice)?;
            let result = context.bind(Extension(Tmem(load)), vec![], &inputs)?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[allocation])?;
            references.last().unwrap().write(&result[0])
        })
        .unwrap();
        (definition, inputs)
    }

    /// An identity right input exposes the retained positions of each sparse row. The first half of the metadata
    /// selects even positions and the second half selects odd positions.
    fn sparse_slice(start: u16) -> (Vec<Array>, Array) {
        let values = (0..128 * 32).map(|index| (1 + index % 29) as f32).collect::<Vec<_>>();
        let mut expected = vec![0.0; 128 * 64];
        for (index, &value) in values.iter().enumerate() {
            expected[2 * index + usize::from(start / 64)] = value;
        }

        let left = Array::matrix(128, 32, values).unwrap().convert_element_type(DataType::BF16).unwrap();
        let right = (0..64 * 64).map(|i| f32::from(i % 65 == 0)).collect();
        let right = Array::matrix(64, 64, right).unwrap().convert_element_type(DataType::BF16).unwrap();
        let selectors = [vec![0x88u8; 8], vec![0xdd; 8]].concat().repeat(128);
        let metadata = Array::matrix(128, 16, selectors).unwrap();
        let metadata = format_tmem_sparse_metadata(&metadata, DataType::BF16).unwrap();
        (vec![left, right, metadata], Array::matrix(128, 64, expected).unwrap())
    }

    /// An identity right matrix exposes the four retained elements of every group of eight. An instruction reads
    /// 64 selector positions in pairs or 128 individually. The same four scales of two multiply both inputs.
    pub(crate) fn packed_sparse_slice(start: u16, width: u16) -> (KernelDefinition<GpuOperation>, Vec<Array>, Array) {
        let (codes, positions) = match width {
            64 => ([0x88u8, 0xdd], [[0, 1, 4, 5], [2, 3, 6, 7]]),
            128 => ([0xe4, 0xc9], [[0, 1, 6, 7], [1, 2, 4, 7]]),
            _ => unreachable!(),
        };
        let positions = positions[usize::from(start / width)];
        let values = (0..128 * 64).map(|index| (1 + index % 3) as f32).collect::<Vec<_>>();
        let mut expected = vec![0.0; 128 * 128];
        for (group, values) in values.as_chunks::<4>().0.iter().enumerate() {
            for (position, &value) in positions.into_iter().zip(values) {
                expected[8 * group + position] = 4.0 * value;
            }
        }

        let pack = |columns, elements| {
            Array::matrix(128, columns, elements)
                .unwrap()
                .convert_element_type(DataType::F4E2M1FN)
                .unwrap()
                .reshape([128, columns / 2, 2])
                .unwrap()
                .bitcast_element_type(DataType::U8)
                .unwrap()
        };
        let left = pack(64, values);
        let right = pack(128, (0..128 * 128).map(|i| f32::from(i % 129 == 0)).collect());
        let bytes = usize::from(width / 8);
        let selectors = codes.map(|code| vec![code; bytes]).concat().repeat(128);
        let metadata = Array::matrix(128, 2 * bytes, selectors).unwrap();
        let metadata = format_tmem_sparse_metadata(&metadata, DataType::U8).unwrap();
        let scales = Array::matrix(128, 4, vec![2.0f32; 128 * 4]).unwrap();
        let scales = scales.convert_element_type(DataType::F8E4M3FN).unwrap();
        let inputs = vec![left, right, metadata, scales];

        let definition = KernelDefinition::trace(product_call(&inputs, 128), |(references, _)| {
            let context = references[0].context();
            let bind = |operation: TmemOperation, inputs: &[_]| {
                context.bind(Extension(Tmem(operation.into())), vec![], inputs)
            };
            let complete = |token: &[_]| {
                bind(TmemOperation::Commit, token)?;
                bind(TmemOperation::Wait, token)
            };
            let sum = bind(TmemOperation::Allocate { rows: 128, columns: 128, data_type: DataType::F32 }, &[])?;
            let metadata = bind(TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 2 * width }, &[])?;
            let scales = TmemOperation::AllocateScales { rows: 128, blocks: 4, data_type: DataType::F8E4M3FN };
            let scales = bind(scales, &[])?;
            complete(&bind(TmemOperation::CopySparseMetadata, &[references[2].read()?, metadata[0].clone()])?)?;
            complete(&bind(TmemOperation::CopyScales, &[references[3].read()?, scales[0].clone()])?)?;

            let product = TmemOperation::MmaSparseBlockScaled { accumulate: false.into() };
            let product = product.with_slice(4, TmemSlice::new(start, width)?)?;
            let inputs = [
                references[0].read()?,
                references[1].read()?,
                scales[0].clone(),
                scales[0].clone(),
                metadata[0].clone(),
                sum[0].clone(),
            ];
            complete(&context.bind(Extension(Tmem(product)), vec![], &inputs)?)?;
            let result = bind(TmemOperation::Load, &sum)?;
            bind(TmemOperation::Release, &scales)?;
            bind(TmemOperation::Release, &metadata)?;
            bind(TmemOperation::Release, &sum)?;
            references[4].write(&result[0])
        })
        .unwrap();
        (definition, inputs, Array::matrix(128, 128, expected).unwrap())
    }

    /// Both matrices use the same scale allocation. The first and last four scales vary by row and by contraction
    /// group. Multiplication by the scaled identity keeps every result exact.
    fn scale_slices() -> (Vec<Array>, Array) {
        let mut scales = vec![127u8; 128 * 132];
        for row in 0..128 {
            for group in 0..4 {
                scales[row * 132 + group] += ((row + group) % 3) as u8;
                scales[row * 132 + 128 + group] += (1 + (2 * row + group) % 3) as u8;
            }
        }

        let values = (0..128 * 128).map(|i| (i % 7 + 1) as f32).collect::<Vec<_>>();
        let expected = values.iter().enumerate().map(|(i, value)| {
            let (row, column) = (i / 128, i % 128);
            let left = scales[row * 132 + column / 32] - 127;
            let right = scales[column * 132 + 128 + column / 32] - 127;
            value * f32::from(1u8 << (left + right))
        });

        let expected = Array::matrix(128, 128, expected.collect()).unwrap();
        let left = Array::matrix(128, 128, values).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap();
        let right = (0..128 * 128).map(|i| f32::from(i % 129 == 0)).collect();
        let right = Array::matrix(128, 128, right).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap();
        let scales = Array::matrix(128, 132, scales).unwrap().bitcast_element_type(DataType::F8E8M0FNU).unwrap();
        (vec![left, right, scales], expected)
    }

    /// Scaling the left input in `F32` would overflow. The scales are 2^127 and 2^-126, so each retained product is
    /// exactly 4. Selectors `0x44` omit the NaN in the third row of the right input.
    fn sparse_mxfp8_inputs() -> [Array; 4] {
        let element = DataType::F8E4M3FN;
        let left = Array::matrix(128, 64, vec![2.0f32; 128 * 64]).unwrap().convert_element_type(element).unwrap();
        let mut right = vec![1.0f32; 128 * 32];
        right[2 * 32] = f32::NAN;
        let right = Array::matrix(128, 32, right).unwrap().convert_element_type(element).unwrap();
        let left_scales = Array::matrix(128, 2, vec![254u8; 128 * 2]).unwrap();
        let right_scales = Array::matrix(32, 2, vec![1u8; 32 * 2]).unwrap();

        [
            left,
            right,
            left_scales.bitcast_element_type(DataType::F8E8M0FNU).unwrap(),
            right_scales.bitcast_element_type(DataType::F8E8M0FNU).unwrap(),
        ]
    }

    // Compares compiled array operations and tensor memory products with the host interpreter on a CUDA device.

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
    /// of its inputs, where a constant exponent or divisor follows the three matrices, and with the permitted error
    /// in units in the last place.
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
                (ArrayOperation::Pow(PowOperation::new()), vec![0, 3], 0),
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

    /// Returns `count` pseudorandom words that depend on their position and `seed`.
    #[cfg(feature = "xla")]
    fn random(count: usize, seed: u32) -> impl Iterator<Item = u32> {
        (0..count as u32).map(move |index| {
            let word = (index ^ seed.wrapping_mul(0x85eb_ca6b)).wrapping_mul(0x9e37_79b1);
            (word ^ (word >> 15)).wrapping_mul(0xc2b2_ae35)
        })
    }

    /// Returns a matrix of pseudorandom elements. `F32` elements cover 40 binary orders of magnitude and use all
    /// mantissa bits. All other elements are small integers, so that every sum of products is exact.
    #[cfg(feature = "xla")]
    fn matrix(data_type: DataType, [rows, columns]: [usize; 2], seed: u32) -> Array {
        let elements = random(rows * columns, seed).map(|word| match data_type {
            DataType::F32 => f32::from_bits((word & 0x807f_ffff) | ((107 + (word >> 23) % 40) << 23)),
            _ => ((word >> 16) % 5) as f32 - 2.0,
        });
        Array::matrix(rows, columns, elements.collect()).unwrap().convert_element_type(data_type).unwrap()
    }

    /// Returns a matrix of 8-bit elements with pseudorandom encodings from `codes`. `FP8` elements also get a random
    /// sign. The main diagonal starts with the encodings in `special` instead.
    #[cfg(feature = "xla")]
    fn encoded(data_type: DataType, shape: [usize; 2], codes: Range<u32>, special: &[u8], seed: u32) -> Array {
        let signed = matches!(data_type, DataType::F8E4M3FN | DataType::F8E5M2);
        let elements = random(shape[0] * shape[1], seed).map(|word| {
            let sign = if signed { (word >> 31) << 7 } else { 0 };
            ((codes.start + (word >> 8) % codes.len() as u32) | sign) as u8
        });
        let mut elements = elements.collect::<Vec<_>>();
        for (index, &code) in special.iter().enumerate() {
            elements[index * (shape[1] + 1)] = code;
        }

        Array::from_logical_bytes(ArrayType::new_static(data_type, shape), &elements).unwrap()
    }

    /// Both targets support the integer products. Only 11.0 can reduce the floating-point rows during the load.
    #[cfg(feature = "xla")]
    fn product_target(session: &Session) -> Target {
        let device = session.client().addressable_devices().unwrap().remove(0);
        let PjrtValue::String(capability) = device.attribute("compute_capability").unwrap() else { panic!() };
        let target = match capability.as_str() {
            "10.0" => Target::new(10, 0).unwrap(),
            "11.0" => Target::new(11, 0).unwrap().with_ptx_version(9, 0),
            _ => panic!("expected compute capability 10.0 or 11.0, got {capability}"),
        };
        target.with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Copies the scales once. Each right matrix uses the first `width` rows of the same tensor memory allocation.
    #[cfg(feature = "xla")]
    fn scaled_products(rows: usize, scales: usize, widths: &[usize]) -> (KernelDefinition<GpuOperation>, Vec<Array>) {
        let right_rows = if widths.len() == 1 { widths[0] } else { 256 };
        let data_type = DataType::F8E8M0FNU;
        let mut inputs = vec![
            encoded(data_type, [rows, scales], 125..130, &[], 1),
            encoded(data_type, [right_rows, scales], 125..130, &[], 2),
            matrix(DataType::F8E4M3FN, [rows, scales * 32], 3),
        ];
        for &width in widths {
            inputs.push(matrix(DataType::F8E5M2, [scales * 32, width], 4));
        }

        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        for &width in widths {
            let output = ArrayType::new_static(DataType::F32, [rows, width]);
            parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        }
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let bind = |operation: TmemOperation, values: &[_]| {
                context.bind(Extension(Tmem(operation.into())), vec![], values)
            };
            let complete = |token: Vec<_>| {
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)
            };

            // Allocate the wide accumulator before the scales. Tensor memory widths cannot increase.
            let allocate = |columns| TmemOperation::Allocate { rows: rows as u16, columns, data_type: DataType::F32 };
            let wide = if widths.len() > 1 { bind(allocate(widths[0] as u16), &[])? } else { vec![] };
            let mut allocations = Vec::new();
            for (input, rows) in references.iter().zip([rows, right_rows]) {
                let allocate = TmemOperation::AllocateScales { rows: rows as u16, blocks: scales as u16, data_type };
                let allocation = bind(allocate, &[])?.remove(0);
                complete(bind(TmemOperation::CopyScales, &[input.read()?, allocation.clone()])?)?;
                allocations.push(allocation);
            }

            let left = references[2].read()?;
            for (index, &width) in widths.iter().enumerate() {
                let sum = match wide.get(index) {
                    Some(sum) => sum.clone(),
                    None => bind(allocate(width as u16), &[])?.remove(0),
                };
                let right = references[3 + index].read()?;
                let values = [left.clone(), right, allocations[0].clone(), allocations[1].clone(), sum.clone()];
                let product = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
                complete(bind(product, &values)?)?;
                let result = bind(TmemOperation::Load, std::slice::from_ref(&sum))?;
                references[inputs.len() + index].write(&result[0])?;
                bind(TmemOperation::Release, &[sum])?;
            }
            for allocation in allocations {
                bind(TmemOperation::Release, &[allocation])?;
            }
            Ok(())
        })
        .unwrap();
        (definition, inputs)
    }

    #[test]
    fn test_gpu_operation_interpretation_atomic() {
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::Constant(1)],
        };
        let update = Array::vector(vec![f16::ONE, f16::MAX]).unwrap();
        let initial = Array::vector(vec![f16::INFINITY, f16::ZERO, f16::MAX]).unwrap();
        let parameters = vec![
            (update.r#type().into_owned(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            (initial.r#type().into_owned(), KernelParameterAccess::ReadWrite, window),
        ];
        let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            AtomicOperation::Add.update(&references[1], &references[0].read()?)
        })
        .unwrap();

        let inputs = vec![update, initial];
        let expected = Array::vector(vec![f16::INFINITY, f16::ONE, f16::INFINITY]).unwrap();
        assert_eq!(definition.interpret(inputs.clone(), 1), Ok(vec![expected]));

        // The first infinity is outside the window. The second is produced by the update and never read again.
        let options = KernelDebugOptions::new().with_infinity_checks(true);
        let error = definition.interpret_with_options(inputs, &options).unwrap_err();
        assert_eq!(
            error.downcast_custom::<KernelInterpretationError>(),
            Some(&KernelInterpretationError::Infinity {
                operation: "mosaic_gpu.atomic_add",
                position: "output",
                value: 0,
                element: 1,
                data_type: DataType::F16,
                coordinate: vec![],
                provenance: Provenance::unknown(),
            }),
        );
    }

    #[test]
    fn test_gpu_operation_interpretation_trace() {
        check_trace_events(false, |definition, inputs| {
            definition.interpret(inputs.to_vec(), 4).unwrap().iter().map(Array::logical_bytes).collect()
        });
    }

    /// Multiplies the rows of each group by a right matrix of its own.
    ///
    /// The inputs are the left matrix, the right matrices of all groups one after the other and the number of rows of
    /// each group. Each program computes one tile with the elements of `output`. The first group in the tile
    /// initializes all rows, and each later one replaces the rows from its start onward. Every group runs its own loop
    /// over `steps` products. A product before the loop starts the sum if `leading` is set. Otherwise, the loop
    /// compares its counter with zero.
    #[cfg(feature = "xla")]
    fn grouped_products(
        inputs: &[Array],
        [rows, columns]: [usize; 2],
        steps: usize,
        output: DataType,
        leading: bool,
    ) -> KernelDefinition<GpuOperation> {
        /// Computes the product with the right matrix of `group`. `state` holds the accumulator and both matrices.
        fn multiply<C>(
            state: &[Tracer<C>],
            group: &Tracer<C>,
            [rows, columns, depth]: [usize; 3],
            steps: usize,
            leading: bool,
        ) -> Result<Tracer<C>, ProgramError>
        where
            C: NamedAxes
                + StagingContext<
                    Type = ArrayIrType,
                    Constant = ArrayIrValue<Array>,
                    Operation = KernelOperation<GpuOperation>,
                >,
        {
            /// Issues the product of iteration `step` and waits for it.
            fn issue<C>(
                step: &Tracer<C>,
                state: &[Tracer<C>],
                [rows, columns, depth]: [usize; 3],
                accumulate: Accumulation,
            ) -> Result<(), ProgramError>
            where
                C: NamedAxes
                    + StagingContext<
                        Type = ArrayIrType,
                        Constant = ArrayIrValue<Array>,
                        Operation = KernelOperation<GpuOperation>,
                    >,
            {
                let context = step.context();
                let zero = context.scalar::<i64>(0)?;
                let left = context.tile_load(&state[1], [rows, depth], &[zero.clone(), step.clone()], None::<bf16>)?;
                let index = [state[3].add(step)?, zero];
                let right = context.tile_load(&state[2], [depth, columns], &index, None::<bf16>)?;
                let product = TmemOperation::Mma { accumulate, left_in_tmem: false };
                let mut inputs = vec![left, right, state[0].clone()];
                if accumulate == Accumulation::Runtime {
                    inputs.push(step.greater_than(&context.scalar::<i64>(0)?)?);
                }
                let token = context.bind(Extension(Tmem(product.into())), vec![], &inputs)?;
                for operation in [TmemOperation::Commit, TmemOperation::Wait] {
                    context.bind(Extension(Tmem(operation.into())), vec![], &token)?;
                }
                Ok(())
            }

            let context = group.context();
            let tile = [rows, columns, depth];
            let mut state = state[..3].to_vec();
            state.push(group.convert_element_type(DataType::I64)?.mul(&context.scalar::<i64>(steps)?)?);
            let accumulate = if leading { Accumulation::Constant(true) } else { Accumulation::Runtime };
            if leading {
                issue(&context.scalar::<i64>(0)?, &state, tile, Accumulation::Constant(false))?;
            }
            let state = context.for_loop(usize::from(leading)..steps, None, state, |step, state| {
                issue(&step, &state, tile, accumulate)?;
                Ok(state)
            })?;
            Ok(context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?.remove(0))
        }

        let [left, right, sizes] = [0, 1, 2].map(|index| inputs[index].r#type().into_owned());
        let extent = |r#type: &ArrayType, axis| r#type.dimension(axis).value().unwrap();
        let [length, right_rows, groups] = [extent(&left, 1), extent(&right, 0), extent(&sizes, 0)];
        let depth = length / steps;
        let grid = Grid::new(vec![
            GridAxis::parallel(extent(&right, 1) / columns),
            GridAxis::parallel(extent(&left, 0) / rows),
        ])
        .unwrap();
        let [column, row] = [0, 1].map(MappingExpression::GridCoordinate);
        let zero = MappingExpression::Constant(0);
        let result = ArrayType::new_static(output, [extent(&left, 0), extent(&right, 1)]);
        let parameters = [
            (left, vec![rows, length], vec![row.clone(), zero.clone()], KernelParameterAccess::ReadOnly),
            (right, vec![right_rows, columns], vec![zero.clone(), column.clone()], KernelParameterAccess::ReadOnly),
            (sizes, vec![groups], vec![zero], KernelParameterAccess::ReadOnly),
            (result, vec![rows, columns], vec![row, column], KernelParameterAccess::WriteOnly),
        ]
        .map(|(r#type, block_shape, indices, access)| {
            let window = ParameterWindow::BlockIndices { block_shape, boundary: BoundaryPolicy::InBounds, indices };
            (r#type, access, window)
        });

        let call = KernelCallOperation::from_windows(grid, parameters.to_vec(), vec![]).unwrap();
        KernelDefinition::trace(call, |(references, coordinates)| {
            let [left, right, sizes, destination] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let [zero, one, height] = [0, 1, rows]
                .map(|value| context.scalar::<u32>(value))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .unwrap();
            let base = coordinates[1].to_scalar()?.convert_element_type(DataType::U32)?.mul(&height)?;
            let limit = base.add(&height)?;

            // Find the first and the last group of the tile.
            let mut starts = vec![zero.clone()];
            let mut first = zero.clone();
            let mut last = zero.clone();
            for group in 0..groups {
                let size = context.tile_load(sizes, [1], &[context.scalar::<i64>(group)?], None::<u32>)?.reshape([])?;
                let end = starts[group].add(&size)?;
                if group + 1 < groups {
                    first = first.add(&end.less_than_or_equal(&base)?.select(&one, &zero)?)?;
                    last = last.add(&end.less_than(&limit)?.select(&one, &zero)?)?;
                }
                starts.push(end);
            }

            let allocation =
                TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: DataType::F32 };
            let accumulator = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
            let tile = [rows, columns, depth];
            let state = [accumulator.clone(), left.clone(), right.clone()];
            let mut value = multiply(&state, &first, tile, steps, leading)?;
            if output != DataType::F32 {
                value = value.convert_element_type(output)?;
            }
            destination.write(&value)?;

            if groups > 1 {
                let mut outer = vec![zero, last.sub(&first)?];
                outer.extend(state);
                outer.extend([destination.clone(), base, first]);
                outer.extend(starts);
                context.while_loop(
                    groups,
                    None,
                    outer,
                    |_, state| state[0].less_than(&state[1]),
                    |context, mut state| {
                        let next = state[0].add(&context.scalar::<u32>(1)?)?;
                        let group = state[7].add(&next)?;
                        let mut start = context.scalar::<u32>(0)?;
                        for (other, candidate) in state[8..].iter().enumerate() {
                            start = context.scalar::<u32>(other)?.equal(&group)?.select(candidate, &start)?;
                        }
                        let ids = context.iota::<u32>([rows, 1], 0)?;
                        let mask = ids.greater_than_or_equal(&start.sub(&state[6])?)?.broadcast_to([rows, columns])?;
                        let mut value = multiply(&state[2..5], &group, tile, steps, leading)?;
                        if output != DataType::F32 {
                            value = value.convert_element_type(output)?;
                        }
                        context.masked_store(&state[5], &value, &mask)?;
                        state[0] = next;
                        Ok(state)
                    },
                )?;
            }
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[accumulator])?;
            Ok(())
        })
        .unwrap()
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
        let definition = KernelDefinition::<GpuOperation>::trace(product_call(&inputs, 32), |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let input = TmemOperation::AllocateInput { rows: 256, columns: 32, data_type: DataType::BF16 };
            let input = context.bind(Extension(Tmem(input.into())), vec![], &[])?.remove(0);
            context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[left.clone(), input.clone()])?;
            let allocate = TmemOperation::Allocate { rows: 256, columns: 32, data_type: DataType::F32 };
            let accumulator = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);

            // Start with the immutable array, then accumulate from the stored copy after the first wait.
            for (operation, source) in [
                (TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false }, left),
                (TmemOperation::Mma { accumulate: true.into(), left_in_tmem: true }, input.clone()),
            ] {
                let inputs = [source, right.clone(), accumulator.clone()];
                let token = context.bind(Extension(Tmem(operation.into())), vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
            }

            let result = context.bind(
                Extension(Tmem(TmemOperation::Load.into())),
                vec![],
                std::slice::from_ref(&accumulator),
            )?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[input])?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[accumulator])?;
            references[2].write(&result[0])
        })
        .unwrap();

        let expected = Array::matrix(256, 32, [vec![64.0f32; 128 * 32], vec![-32.0; 128 * 32]].concat()).unwrap();
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected]));
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_slices() {
        for index in [None, Some(0), Some(3)] {
            let (definition, inputs) = sliced_accumulator(128, index);
            let expected = inputs[index.unwrap_or(1) as usize & 1].clone();

            let output = definition.interpret(inputs, 1).unwrap();

            assert_eq!(output, vec![expected]);
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_sparse_slices() {
        for start in [0, 64] {
            let (inputs, expected) = sparse_slice(start);
            let definition = sliced_sparse_product(start);

            let output = definition.interpret(inputs, 1).unwrap();

            assert_eq!(output, vec![expected]);
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_runtime_accumulation() {
        let (inputs, product) = sparse_slice(64);
        let product = product.elements::<f32>().unwrap();
        let metadata = ArrayReference::new(inputs[2].clone());
        let initial = Array::matrix(128, 128, vec![7.0f32; 128 * 128]).unwrap();
        let operation = TmemOperation::MmaSparse { accumulate: Accumulation::Runtime, left_in_tmem: false };
        let slice = TmemSlice::new(0, 64).unwrap().with_index(64, 2).unwrap();
        let operation = Tmem(operation.with_slice(2, slice).unwrap().with_slice(3, slice).unwrap());

        // The predicate follows the destination and precedes the two slice indices. Use opposite halves for the
        // metadata and the destination so exchanging the indices changes both the product and its location.
        for accumulate in [false, true] {
            let destination = ArrayReference::new(initial.clone());
            let arguments = [
                inputs[0].clone().into(),
                inputs[1].clone().into(),
                metadata.clone().into(),
                destination.clone().into(),
                Array::scalar(accumulate).unwrap().into(),
                Array::scalar(1u32).unwrap().into(),
                Array::scalar(0u32).unwrap().into(),
            ];
            let mut expected = initial.elements::<f32>().unwrap();
            for (row, values) in expected.as_chunks_mut::<128>().0.iter_mut().zip(product.as_chunks::<64>().0) {
                for (output, value) in row.iter_mut().zip(values) {
                    *output = if accumulate { *output + value } else { *value };
                }
            }

            operation.interpret(&EagerContext::new(), &EmptyRegionDriver, &arguments).unwrap();

            assert_eq!(destination.read().unwrap(), Array::matrix(128, 128, expected).unwrap());
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_packed_sparse_slices() {
        for (start, width) in [(0, 64), (64, 64), (0, 128), (128, 128)] {
            let (definition, inputs, expected) = packed_sparse_slice(start, width);

            let output = definition.interpret(inputs, 1).unwrap();

            assert_eq!(output, vec![expected]);
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_scale_slices() {
        let (inputs, expected) = scale_slices();
        let definition = sliced_scale_product();

        let output = definition.interpret(inputs, 1).unwrap();

        assert_eq!(output, vec![expected]);
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_zero_accumulator() {
        // An unscaled product rounds the partial sum of its second instruction from -2^24 + 0.5 to -2^24 and gives 0. A
        // block-scaled product adds the exact terms to the accumulator, which leaves 0.5.
        let check = |operation: fn(Accumulation) -> TmemOperation, tiles: &[Array]| {
            let expected = if tiles.len() == 4 { 0.5 } else { 0.0 };
            let mut inputs = vec![tiles[0].clone().into(), tiles[1].clone().into()];
            if tiles.len() == 4 {
                let product = interpret(GpuOperation::BlockScaledMatmul, tiles).unwrap();
                assert_eq!(product, vec![Array::matrix(128, 32, vec![expected; 128 * 32]).unwrap()]);
                for scale in &tiles[2..] {
                    inputs.push(ArrayReference::new(scale.clone()).into());
                }
            }

            // Both updates must preserve the destination layout even though eager dots use row-major temporaries.
            let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
            let output = ArrayType::new_static(DataType::F32, [128, 32]).with_layout(layout);
            let destination = ArrayReference::new(Array::uninitialized(output.clone()).unwrap());
            inputs.push(destination.clone().into());
            for accumulate in [false, true] {
                Tmem(operation(accumulate.into()).into())
                    .interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs)
                    .unwrap();
                let values = destination.read().unwrap().elements::<f32>().unwrap();
                assert_eq!(values.into_iter().find(|&value| value != expected), None);
            }

            // Four survives the first large addition exactly. A runtime replacement discards it.
            let product = Tmem(operation(Accumulation::Runtime).into());
            let initial = Array::from_elements(output, &vec![4.0f32; 128 * 32]).unwrap();
            for (condition, result) in [(false, expected), (true, expected + 4.0)] {
                destination.write(initial.clone()).unwrap();
                inputs.push(Array::scalar(condition).unwrap().into());
                product.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
                let values = destination.read().unwrap().elements::<f32>().unwrap();
                assert_eq!(values.into_iter().find(|&value| value != result), None);
                inputs.pop();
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
        check(|accumulate| TmemOperation::Mma { accumulate, left_in_tmem: false }, &[left, right]);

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
        check(
            |accumulate| TmemOperation::MmaBlockScaled { accumulate, left_in_tmem: false },
            &[left, right, left_scales, right_scales],
        );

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
        check(
            |accumulate| TmemOperation::MmaNvfp4 { accumulate, left_in_tmem: false },
            &[left, right, left_scales, right_scales],
        );
    }

    #[test]
    fn test_gpu_operation_interpretation_tmem_tf32() {
        // Each case lists the bits of up to three pairs of factors, the initial sum and the result on a B200.
        let cases: [(&[(u32, u32)], u32, u32); 24] = [
            // Inputs lose their low 13 bits before the product, which turns the first NaN into an infinity.
            (&[(0x3f80_1fff, 0x3f80_1fff)], 0, 0x3f80_0000),
            (&[(0x3f80_2000, 0x3f80_3fff)], 0, 0x3f80_4008),
            (&[(0x7f80_1fff, 0x3f80_0000)], 0, 0x7f80_0000),
            (&[(0x7f80_2000, 0x3f80_0000)], 0, 0x7fff_ffff),
            // Conflicting infinities and an infinity times zero produce a NaN with fixed bits.
            (&[(0x7f80_0000, 0x3f80_0000), (0xff80_0000, 0x3f80_0000)], 0, 0x7fff_ffff),
            (&[(0x7f80_0000, 0)], 0, 0x7fff_ffff),
            (&[(0x3f80_0000, 0x3f80_0000)], 0xff80_0000, 0xff80_0000),
            // Bits more than 25 places below the largest exponent vanish even if larger terms cancel, and sums
            // truncate.
            (&[(0x3f80_0000, 0x3f80_0000), (0x3900_0000, 0x3900_0000), (0x3900_0000, 0x3900_0000)], 0, 0x3f80_0000),
            (&[(0x3f80_0000, 0x3f80_0000), (0x39c0_0000, 0x3880_0000), (0xbf80_0000, 0x3f80_0000)], 0, 0),
            (&[(0x3f80_0000, 0x3f80_0000), (0x39c0_0000, 0x3900_0000), (0xbf80_0000, 0x3f80_0000)], 0, 0x3300_0000),
            (&[(0xbf80_0000, 0x3f80_0000), (0xb980_0000, 0x39c0_0000)], 0, 0xbf80_0000),
            (&[(0x3f80_0000, 0x3980_0000), (0x3900_0000, 0x3960_0000)], 0x3f80_0000, 0x3f80_0800),
            // A zero does not affect the alignment, however large the other factor.
            (&[(0, 0x7f00_0000), (0x2b80_0000, 0x3f80_0000)], 0, 0x2b80_0000),
            // Only sums of at least `2^128` in magnitude overflow. Intermediate terms can exceed that range.
            (&[(0x5f80_0000, 0x5f00_0000), (0x5f80_0000, 0x5eff_e000)], 0x7e7f_ffac, 0x7f80_0000),
            (&[(0x5f80_0000, 0x5f00_0000), (0x5f80_0000, 0x5eff_e000)], 0x797f_fc00, 0x7f7f_ffff),
            (&[(0x5f80_0000, 0x5f00_0000), (0x5f80_0000, 0x5f00_0000)], 0, 0x7f80_0000),
            (&[(0xdf80_0000, 0x5f80_0000)], 0, 0xff80_0000),
            (&[(0x5f80_0000, 0x5f80_0000), (0xdf80_0000, 0x5f00_0000)], 0, 0x7f00_0000),
            // Terms far below the subnormal range align to `2^-133`. A result of zero is positive.
            (&[(0x0040_2000, 0x3f00_0000), (0x0000_1fff, 0x4980_0000)], 0x0000_0001, 0x0020_1001),
            (&[(0x9a00_0000, 0x1a7f_8000), (0x97ff_e000, 0x1800_0000), (0x9780_0000, 0x1800_0000)], 0, 0),
            (&[(0x9a00_0000, 0x1a00_0000)], 0x8000_0001, 0x8000_0001),
            (&[(0x97c0_0000, 0x1800_0000), (0x9a00_0000, 0x1a00_0000)], 0, 0),
            (&[(0x9a00_0000, 0x1a00_0000)], 0, 0),
            (&[(0x8000_0000, 0x3f80_0000), (0x8000_0000, 0x3f80_0000), (0x8000_0000, 0x3f80_0000)], 0x8000_0000, 0),
        ];
        let columns = 32;
        for (factors, initial, expected) in cases {
            let mut left = vec![0.0f32; 128 * 8];
            let mut right = vec![0.0f32; 8 * columns];
            for (k, &(x, y)) in factors.iter().enumerate() {
                left.iter_mut().skip(k).step_by(8).for_each(|value| *value = f32::from_bits(x));
                right[k * columns..][..columns].fill(f32::from_bits(y));
            }
            let left = Array::matrix(128, 8, left).unwrap();
            let right = Array::matrix(8, columns, right).unwrap();
            let sum = Array::matrix(128, columns, vec![f32::from_bits(initial); 128 * columns]).unwrap();
            let destination = ArrayReference::new(sum);

            let inputs = [left.into(), right.into(), destination.clone().into()];
            let product = Tmem(TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false }.into());
            product.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
            let bits = destination.read().unwrap().elements::<f32>().unwrap().into_iter().map(f32::to_bits);
            assert_eq!(bits.collect::<Vec<_>>(), vec![expected; 128 * columns]);
        }
    }

    #[test]
    fn test_gpu_operation_interpretation_accumulation_type() {
        /// Adds the same product with both explicit operations.
        fn check(accumulator: Array, left: Array, right: Array, expected: &Array) {
            let inputs = [accumulator.clone(), left.clone(), right.clone()];
            assert_eq!(interpret(GpuOperation::Wgmma { accumulate: true }, &inputs), Ok(vec![expected.clone()]));

            let destination = ArrayReference::new(accumulator);
            let inputs = [left.into(), right.into(), destination.clone().into()];
            let product = Tmem(TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false }.into());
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
        let outputs = Tmem(TmemOperation::Copy.into())
            .interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs)
            .unwrap();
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
            let load = Tmem(TmemOperation::LoadReduce { kind, absolute }.into());
            let outputs = load.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
            let [ArrayIrValue::Array(loaded), ArrayIrValue::Array(reduced)] = &outputs[..] else { unreachable!() };

            // The matrix keeps its signs and NaN even when the reduction takes absolute values.
            assert_eq!(bits(loaded.elements().unwrap()), bits(values.clone()));
            let reduced = reduced.elements::<f32>().unwrap();
            assert_eq!(bits(reduced[..2].to_vec()), bits(expected.to_vec()));
            assert!(reduced[2].is_nan());
            assert_eq!(reduced[3..], [1.0; 125]);
        }

        // Each row holds consecutive integers with the high bit set in the odd columns, so signed and unsigned
        // comparisons select different elements.
        let words = (0..128 * 64u32).map(|index| index | (index % 2) << 31).collect::<Vec<_>>();
        let words = Array::matrix(128, 64, words).unwrap();
        for (data_type, kind, first) in [
            (DataType::I32, ReductionKind::Min, 0x8000_0001),
            (DataType::I32, ReductionKind::Max, 62),
            (DataType::U32, ReductionKind::Min, 0),
            (DataType::U32, ReductionKind::Max, 0x8000_003fu32),
        ] {
            let matrix = words.bitcast_element_type(data_type).unwrap();
            let load = Tmem(TmemOperation::LoadReduce { kind, absolute: false }.into());
            let inputs = [ArrayReference::new(matrix.clone()).into()];
            let outputs = load.interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
            let expected = Array::vector((0..128).map(|row| first + 64 * row).collect::<Vec<_>>()).unwrap();
            assert_eq!(outputs, vec![matrix.into(), expected.bitcast_element_type(data_type).unwrap().into()]);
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
            let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
            let inputs = [references[0].read()?, allocation];
            let token = context.bind(Extension(Tmem(TmemOperation::Copy.into())), vec![], &inputs)?;
            context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
            context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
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
        let packed = |groups: usize| {
            vec![
                Array::matrix(128, 32 * groups, vec![0x42u8; 128 * 32 * groups]).unwrap(),
                Array::matrix(32, 32 * groups, vec![0x22u8; 32 * 32 * groups]).unwrap(),
                Array::matrix(128, 4 * groups, [1.0f32, -2.0, 0.5, 2.0].repeat(128 * groups))
                    .unwrap()
                    .convert_element_type(element)
                    .unwrap(),
                Array::matrix(32, 4 * groups, [0.5f32, 1.0, 2.0, 0.5].repeat(32 * groups))
                    .unwrap()
                    .convert_element_type(element)
                    .unwrap(),
            ]
        };
        let nvfp4 = packed(1);

        // Only the explicit products accept these types. The mixed one ignores the last 96 rows of its right scales.
        // Each power-of-two scale of the packed input covers 32 elements.
        let mixed = vec![mxfp8[0].clone(), mxfp8[1].convert_element_type(DataType::F8E5M2).unwrap()];
        let scales = Array::matrix(128, 2, [[4.0f32, 0.5].repeat(32), vec![1.0; 96 * 2]].concat()).unwrap();
        let mixed = [mixed, vec![mxfp8[2].clone(), scales.convert_element_type(scale).unwrap()]].concat();
        let powers = [nvfp4[..2].to_vec(), mxfp8[2..].to_vec()].concat();

        // Each tensor memory product reuses the same scale copies. The second adds to the first after its wait. A
        // stored left input ignores the sign of its second scale.
        let mxfp8_product = [160.0f32, 320.0].repeat(128 * 16);
        for (inputs, implicit, left_in_tmem, expected) in [
            (mxfp8, true, false, mxfp8_product.clone()),
            (nvfp4, true, false, vec![12.0f32; 128 * 32]),
            (mixed.clone(), false, false, mxfp8_product.clone()),
            (mixed, false, true, mxfp8_product),
            (powers, false, false, vec![240.0; 128 * 32]),
            (packed(2), false, true, vec![216.0; 128 * 32]),
        ] {
            let expected = Array::matrix(128, 32, expected).unwrap();
            if implicit {
                assert_eq!(interpret(GpuOperation::BlockScaledMatmul, &inputs), Ok(vec![expected.clone()]));
            }

            let nvfp4 = inputs[0].r#type().data_type() == DataType::U8;
            let definition = KernelDefinition::<GpuOperation>::trace(product_call(&inputs, 32), |(references, _)| {
                let context = references[0].context();
                let mut values = vec![references[0].read()?, references[1].read()?];
                if left_in_tmem {
                    let allocate = TmemOperation::AllocateInput {
                        rows: 128,
                        columns: 64,
                        data_type: inputs[0].r#type().data_type(),
                    };
                    let input = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                    context.bind(
                        Extension(Tmem(TmemOperation::Store.into())),
                        vec![],
                        &[values[0].clone(), input.clone()],
                    )?;
                    values[0] = input;
                }
                for index in [2, 3] {
                    let data_type = inputs[index].r#type().data_type();
                    let [rows, blocks] =
                        [0, 1].map(|axis| inputs[index].r#type().dimension(axis).value().unwrap() as u16);
                    let allocate = TmemOperation::AllocateScales { rows, blocks, data_type };
                    let scales = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                    let copy = Extension(Tmem(TmemOperation::CopyScales.into()));
                    let token = context.bind(copy, vec![], &[references[index].read()?, scales.clone()])?;
                    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                    values.push(scales);
                }

                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let accumulator = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
                values.extend_from_slice(&accumulator);
                for accumulate in [false.into(), true.into()] {
                    let operation = if nvfp4 {
                        TmemOperation::MmaNvfp4 { accumulate, left_in_tmem }
                    } else {
                        TmemOperation::MmaBlockScaled { accumulate, left_in_tmem }
                    };
                    let token = context.bind(Extension(Tmem(operation.into())), vec![], &values)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                }

                let result = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &accumulator)?;
                let input = left_in_tmem.then_some(&values[0]);
                for allocation in input.into_iter().chain(&values[2..]) {
                    context.bind(
                        Extension(Tmem(TmemOperation::Release.into())),
                        vec![],
                        std::slice::from_ref(allocation),
                    )?;
                }
                references[4].write(&result[0])
            })
            .unwrap();
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected.add(&expected).unwrap()]));
        }
    }

    #[test]
    fn test_block_scaled_matmul() {
        // Each case gives the first elements and all scales of both inputs, followed by the accumulator and the bits of
        // one product. `U8` elements hold two `E2M1` values.
        let check = |types: [DataType; 2],
                     scale_type,
                     elements: [&[f32]; 2],
                     scales: [&[f32]; 2],
                     initial: f32,
                     expected: f32| {
            let [left, right] = [0, 1].map(|index| {
                let mut values = vec![0.0f32; 32];
                values[..elements[index].len()].copy_from_slice(elements[index]);
                let shape = if index == 0 || types[1] == DataType::U8 { [1, 32] } else { [32, 1] };
                Array::matrix(shape[0], shape[1], values).unwrap().convert_element_type(types[index]).unwrap()
            });
            let [left_scales, right_scales] = scales.map(|scales| {
                Array::matrix(1, scales.len(), scales.to_vec()).unwrap().convert_element_type(scale_type).unwrap()
            });
            let initial = Array::matrix(1, 1, vec![initial]).unwrap();
            let output = block_scaled_matmul(&left, &right, &left_scales, &right_scales, false, Some(initial)).unwrap();
            assert_eq!(output.elements::<f32>().unwrap()[0].to_bits(), expected.to_bits());
        };
        let (e4m3, e5m2, scale) = (DataType::F8E4M3FN, DataType::F8E5M2, DataType::F8E8M0FNU);
        let ones: [&[f32]; 2] = [&[1.0], &[1.0]];

        // The sum rounds toward zero, and a canceled sum is a positive zero.
        check([e4m3; 2], scale, [&[1.0], &[1.0]], ones, 16777216.0, 16777216.0);
        check([e4m3; 2], scale, [&[3.0], &[1.0]], ones, 16777216.0, 16777218.0);
        check([e4m3; 2], scale, [&[1.0], &[-1.0]], ones, 1.0, 0.0);

        // The largest exponent is 30, so the unit in the last kept place is 32. Without that limit the sum is 16.
        check([e5m2; 2], scale, [&[32768.0, 32768.0, 4.0], &[32768.0, -32768.0, 4.0]], ones, 0.0, 0.0);
        check([e5m2; 2], scale, [&[32768.0, 32768.0, 8.0], &[32768.0, -32768.0, 4.0]], ones, 0.0, 32.0);

        // Scaling an input alone overflows or underflows `f32`, but the product does not.
        let power = |exponent| 2.0f32.powi(exponent);
        check([e4m3; 2], scale, [&[4.0], &[1.0]], [&[power(127)], &[power(-127)]], 0.0, 4.0);
        check([e4m3; 2], scale, [&[4.0], &[-1.0]], [&[power(127)], &[1.0]], 0.0, f32::NEG_INFINITY);
        check([e4m3, e5m2], scale, [&[1.0, 1.0], &[f32::INFINITY, 1.0]], ones, 0.0, f32::INFINITY);

        // Every NaN result has the same bits.
        let nan = f32::from_bits(0x7fff_ffff);
        check([e4m3, e5m2], scale, [&[1.0, -1.0], &[f32::INFINITY, f32::INFINITY]], ones, 0.0, nan);
        check([e4m3; 2], scale, ones, ones, f32::from_bits(0xffc0_0001), nan);

        // A subnormal accumulator has the exponent of the smallest normal value, so the device drops this term.
        let subnormal = f32::from_bits(1 << 9);
        check([e4m3; 2], scale, [&[1.0], &[-1.0]], [&[power(-127)], &[power(-36)]], subnormal, subnormal);

        // The first two blocks of 16 packed elements cancel. The third holds one or two products of 2^-36, which is
        // half of the unit in the last kept place. The products of a block add up before the device drops any bits.
        let packed = |code: usize| {
            let mut pairs = [0.0f32; 17];
            pairs[0] = 2.0;
            pairs[8] = 2.0;
            pairs[16] = code as f32;
            pairs
        };
        let negated = |code: usize| {
            let mut pairs = packed(code);
            pairs[8] = 10.0;
            pairs
        };
        let scales: [&[f32]; 2] = [&[1.0, 1.0, power(-36), 1.0], &[1.0; 4]];
        check([DataType::U8; 2], scale, [&packed(0x02), &negated(0x02)], scales, 0.0, 0.0);
        check([DataType::U8; 2], scale, [&packed(0x22), &negated(0x22)], scales, 0.0, power(-35));

        // The same holds for the largest and smallest `F8E4M3FN` scales, whose products are 2^16 and 2^-18.
        let scales = [256.0, 256.0, power(-9), 1.0];
        check([DataType::U8; 2], e4m3, [&packed(0x01), &negated(0x01)], [&scales, &scales], 0.0, 0.0);
        check([DataType::U8; 2], e4m3, [&packed(0x11), &negated(0x11)], [&scales, &scales], 0.0, power(-19));

        // The first scale covers the two canceling terms and the second weights the surviving product.
        let scales: [&[f32]; 2] = [&[1.5, 2.25], &[2.0, 0.5]];
        for scale_type in [e4m3, DataType::F8E5M3FNU] {
            check([DataType::U8; 2], scale_type, [&packed(2), &negated(2)], scales, 0.0, 1.125);
        }

        // A product with a zero does not affect the alignment, even if the other element has the largest exponent.
        let below = 1.0 - power(-24);
        check([e4m3; 2], scale, [&[1.0, 0.0], &[1.0, 256.0]], ones, -power(-25), below);
        check([DataType::U8; 2], scale, [&[2.0], &[2.0]], [&[1.0, 4.0, 1.0, 1.0], &[1.0; 4]], -power(-35), below);
    }

    #[test]
    fn test_scaled_elements() {
        // The first subnormal of each scale type is three powers of two below the first normal. They share the
        // same alignment exponent even though the values differ.
        let input = Array::matrix(1, 2, vec![1.0f32; 2]).unwrap().convert_element_type(DataType::F4E2M1FN).unwrap();
        for (data_type, minimum) in [(DataType::F8E4M3FN, -6), (DataType::F8E5M3FNU, -14)] {
            let normal = 2.0f64.powi(minimum);
            let scales =
                Array::matrix(1, 2, vec![normal / 8.0, normal]).unwrap().convert_element_type(data_type).unwrap();
            assert_eq!(scaled_elements(&input, &scales), Ok(vec![(normal / 8.0, minimum), (normal, minimum)]));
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
        Tmem(TmemOperation::CopySparseMetadata.into())
            .interpret(&context, &EmptyRegionDriver, &inputs)
            .unwrap();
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
        let inputs = [left.into(), right.into(), metadata.clone().into(), destination.clone().into()];
        let product = TmemOperation::MmaSparse { accumulate: false.into(), left_in_tmem: false };
        Tmem(product.into()).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
        let result = destination.read().unwrap().elements::<f32>().unwrap();
        assert_eq!([result[0], result[2]], [0.0, 0.0]);
        assert!(result[1].is_nan() && result[3].is_nan());

        // Two sparse instructions each retain 32 products of 4.
        let [left, right, left_scales, right_scales] = sparse_mxfp8_inputs();
        let inputs = [
            left.into(),
            right.into(),
            ArrayReference::new(left_scales).into(),
            ArrayReference::new(right_scales).into(),
            metadata.into(),
            destination.clone().into(),
        ];
        let product = TmemOperation::MmaSparseBlockScaled { accumulate: false.into() };
        Tmem(product.into()).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
        assert_eq!(destination.read().unwrap().elements::<f32>().unwrap(), vec![256.0; 128 * 32]);

        let product = Tmem(TmemOperation::MmaSparseBlockScaled { accumulate: Accumulation::Runtime }.into());
        for (condition, expected) in [(true, 512.0), (false, 256.0)] {
            let mut inputs = inputs.to_vec();
            inputs.push(Array::scalar(condition).unwrap().into());
            product.interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
            assert_eq!(destination.read().unwrap().elements::<f32>().unwrap(), vec![expected; 128 * 32]);
        }

        // Both formats retain the same elements. A 4:8 group picks pairs one and three (0xdd), while two 2:4
        // groups each pick elements two and three (0xee). The retained values alternate between pairs of 1 and
        // pairs of 2. A scale covers 16 or 32 retained products, which add up to 24 or 48.
        let left = Array::matrix(128, 64, vec![0x22u8; 128 * 64]).unwrap();
        let right = Array::matrix(32, 128, [0x77u8, 0x22, 0x77, 0x44].repeat(32 * 32)).unwrap();
        let check = |data_type, (bytes, code), left_scales: &[f32], right_scales: &[f32], expected: f32| {
            let selectors = Array::matrix(128, bytes, vec![code; 128 * bytes]).unwrap();
            let metadata = ArrayReference::new(format_tmem_sparse_metadata(&selectors, DataType::U8).unwrap());
            let scales = |rows, values: &[f32]| {
                let scales = Array::matrix(rows, values.len(), values.repeat(rows)).unwrap();
                ArrayReference::new(scales.convert_element_type(data_type).unwrap())
            };
            let destination = ArrayReference::new(Array::matrix(128, 32, vec![1.0f32; 128 * 32]).unwrap());
            let inputs = [
                left.clone().into(),
                right.clone().into(),
                scales(128, left_scales).into(),
                scales(32, right_scales).into(),
                metadata.into(),
                destination.clone().into(),
            ];
            let product = TmemOperation::MmaSparseBlockScaled { accumulate: true.into() };
            Tmem(product.into()).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
            assert_eq!(destination.read().unwrap(), Array::matrix(128, 32, vec![expected; 128 * 32]).unwrap());
        };
        check(
            DataType::F8E4M3FN,
            (16, 0xddu8),
            &[1.0, -2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5],
            &[1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, -8.0],
            -143.0,
        );
        check(DataType::F8E5M3FNU, (32, 0xee), &[1.0, 2.0, 4.0, 8.0], &[1.0; 4], 721.0);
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

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a CUDA GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_arithmetic_gpu() {
        let session = gpu_session();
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

        // The exponent rounds to an even integer in `F32` and stays odd in `F64`. The negative bases therefore
        // produce opposite signs, including at zero and infinity.
        for (inputs, constant) in [
            (combinations(&singles), Array::scalar((1i64 << 24) + 1)),
            (combinations(&doubles), Array::scalar((1i64 << 24) + 1)),
            (combinations(&words), Array::scalar(7i32)),
            (combinations(&longs), Array::scalar(7i64)),
            (combinations(&words.map(|value| value as u32)), Array::scalar(7u32)),
            (combinations(&longs.iter().map(|&value| value as u64).collect::<Vec<_>>()), Array::scalar(7u64)),
        ] {
            // Every program handles one row, which keeps the results of all operations within its shared memory.
            let constant = constant.unwrap();
            let data_type = inputs[0].r#type().data_type();
            let count = inputs[0].r#type().element_count().unwrap().unwrap().isqrt();
            let row = ArrayType::new_static(data_type, [1, count]);
            let types = [row.clone(), row.clone(), row, constant.r#type().into_owned()];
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
                values.push(context.lift(ArrayIrValue::Array(constant))?);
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
            // NaN payloads can differ.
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

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_integer_conversion_gpu() {
        let session = gpu_session();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap(),
            Options::default(),
            KernelSchedule::new(),
            MosaicGpuCustomCallAdapter,
            1,
        )
        .unwrap();
        let targets = [DataType::I8, DataType::U8, DataType::I32, DataType::U32, DataType::I64, DataType::U64];
        for (source, epsilon, smallest, largest) in [
            (DataType::F64, f64::EPSILON, f64::from_bits(1), f64::MAX),
            (DataType::F32, f64::from(f32::EPSILON), f64::from(f32::from_bits(1)), f64::from(f32::MAX)),
            (DataType::F16, f16::EPSILON.to_f64(), f16::from_bits(1).to_f64(), f16::MAX.to_f64()),
            (DataType::BF16, bf16::EPSILON.to_f64(), bf16::from_bits(1).to_f64(), bf16::MAX.to_f64()),
        ] {
            let mut values = [f64::NAN, f64::INFINITY, largest, 1.75, 0.75, smallest, 0.0]
                .into_iter()
                .flat_map(|value| [value, -value])
                .collect::<Vec<_>>();

            // At each power of two the spacing toward zero is half the spacing away from zero. Include both
            // neighbors in the input precision as well as the exact integer endpoints when representable.
            for width in [8, 32, 64] {
                let limit = 2.0f64.powi(width - 1);
                if limit > largest {
                    break;
                }

                for bound in [-limit, limit, 2.0 * limit] {
                    values.extend([
                        bound * (1.0 - epsilon / 2.0),
                        bound - 1.0,
                        bound,
                        bound + 1.0,
                        bound * (1.0 + epsilon),
                    ]);
                }
            }

            let count = values.len();
            let input = Array::vector(values).unwrap().converted_to(source).unwrap();
            let mut parameters = vec![
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
            ];
            parameters.extend(targets.map(|target| {
                KernelParameter::whole_array(ArrayType::new_static(target, [count]), KernelParameterAccess::WriteOnly)
                    .unwrap()
            }));
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let value = references[0].read()?;
                for (output, target) in references[1..].iter().zip(targets) {
                    output.write(&value.convert_element_type(target)?)?;
                }
                Ok(())
            })
            .unwrap();

            let outputs = run_gpu_kernel_outputs(&session, &definition, binding.clone(), std::slice::from_ref(&input));
            let expected = definition.interpret(vec![input], 1).unwrap();
            assert_eq!(outputs.len(), targets.len());
            assert_eq!(expected.len(), targets.len());
            for ((actual, expected), target) in outputs.iter().zip(expected).zip(targets) {
                assert_eq!(*actual, expected.logical_bytes(), "{source} to {target}");
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a CUDA GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_trace_gpu() {
        let session = gpu_session();
        let device = session.client().addressable_devices().unwrap().remove(0);
        let PjrtValue::String(capability) = device.attribute("compute_capability").unwrap() else { panic!() };
        let (major, minor) = capability.split_once('.').unwrap();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(major.parse().unwrap(), minor.parse().unwrap()).unwrap(),
            Options::default().with_launch(Launch::new(128).unwrap()),
            KernelSchedule::default(),
            MosaicGpuCustomCallAdapter,
            4,
        )
        .unwrap();
        check_trace_events(true, |definition, inputs| {
            run_gpu_kernel_outputs(&session, definition, binding.clone(), inputs)
        });
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_tmem_slices_gpu() {
        let session = gpu_session();
        let check = |definition: KernelDefinition<GpuOperation>, inputs: &[Array], expected: &Array| {
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                target,
                Options::default(),
                KernelSchedule::new(),
                MosaicGpuCustomCallAdapter,
                1,
            )
            .unwrap();

            let actual = run_gpu_kernel(&session, &definition, binding, inputs);
            let expected = expected.logical_bytes();

            assert_eq!(actual.len(), expected.len());
            assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
        };

        for (rows, index) in [(128, None), (128, Some(0)), (128, Some(1)), (256, Some(1))] {
            let (definition, inputs) = sliced_accumulator(rows, index);
            check(definition, &inputs, &inputs[index.unwrap_or(1) as usize]);
        }

        for start in [0, 64] {
            let (inputs, expected) = sparse_slice(start);
            check(sliced_sparse_product(start), &inputs, &expected);

            let (definition, inputs, expected) = packed_sparse_slice(start, 64);
            check(definition, &inputs, &expected);
        }

        let (inputs, expected) = scale_slices();
        check(sliced_scale_product(), &inputs, &expected);

        // A packed input can expose a 16-byte tail to a load even when no product consumes that tail.
        for (data_type, columns) in [(DataType::BF16, 8), (DataType::F32, 4), (DataType::BF16, 24)] {
            let values = (0..128 * columns).map(|i| (i % 251) as f32).collect();
            let input = Array::matrix(128, columns, values).unwrap().convert_element_type(data_type).unwrap();
            let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(input.r#type().into_owned(), access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let allocate = TmemOperation::AllocateInput { rows: 128, columns: columns as u16, data_type };
                let tile = bind(allocate, &[])?;
                let token = bind(TmemOperation::Copy, &[references[0].read()?, tile[0].clone()])?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                let result = bind(TmemOperation::Load, &tile)?;
                bind(TmemOperation::Release, &tile)?;
                references[1].write(&result[0])
            })
            .unwrap();

            check(definition, std::slice::from_ref(&input), &input);
        }

        // Even rows set the high bit in alternating columns and odd rows set it in the second half. Signed and unsigned
        // comparisons then select different elements both within a group of 32 columns and between the two groups. The
        // tile with 256 rows spans two blocks.
        for (rows, data_type) in [(128u16, DataType::I32), (128, DataType::U32), (256, DataType::U32)] {
            let words = (0..u32::from(rows) * 64).map(|index| index | (index >> (index / 64 % 2 * 5) & 1) << 31);
            let words = Array::matrix(rows.into(), 64, words.collect::<Vec<_>>()).unwrap();
            let input = words.bitcast_element_type(data_type).unwrap();
            for kind in [ReductionKind::Min, ReductionKind::Max] {
                let parameters = [
                    (input.r#type().into_owned(), KernelParameterAccess::ReadOnly),
                    (ArrayType::new_static(data_type, [usize::from(rows)]), KernelParameterAccess::WriteOnly),
                ];
                let parameters =
                    parameters.map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap());
                let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
                let definition = KernelDefinition::trace(call, |(references, _)| {
                    let context = references[0].context();
                    let bind = |operation: TmemOperation, values: &[_]| {
                        context.bind(Extension(Tmem(operation.into())), vec![], values)
                    };
                    let tile = bind(TmemOperation::Allocate { rows, columns: 64, data_type }, &[])?;
                    let token = bind(TmemOperation::Copy, &[references[0].read()?, tile[0].clone()])?;
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)?;
                    let results = bind(TmemOperation::LoadReduce { kind, absolute: false }, &tile)?;
                    bind(TmemOperation::Release, &tile)?;
                    references[1].write(&results[1])
                })
                .unwrap();

                let expected = definition.interpret(vec![input.clone()], 1).unwrap().remove(0);
                check(definition, std::slice::from_ref(&input), &expected);
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires compute capability 10.0 or 11.0, 227 KiB of shared memory and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_tmem_products_gpu() {
        const E4M3: DataType = DataType::F8E4M3FN;
        const E5M2: DataType = DataType::F8E5M2;

        let session = gpu_session();
        let target = product_target(&session);
        let mut cases = Vec::new();

        // Products with 128 rows per block also run with the left input in tensor memory, unless the accumulator fills
        // the tensor memory of the block.
        for (blocks, rows, columns, contraction) in [
            (1, 128, 24, 8),
            (1, 128, 256, 40),
            (1, 128, 512, 16),
            (1, 64, 64, 24),
            (2, 256, 64, 64),
            (2, 128, 256, 40),
        ] {
            let inputs = vec![
                matrix(DataType::F32, [rows, contraction], 1),
                matrix(DataType::F32, [contraction, columns], 2),
                matrix(DataType::F32, [rows, columns], 3),
            ];

            // Exercise each division of the result into native instructions. Only the first instruction along
            // the contraction of each part may replace the initial sum.
            if contraction > 8 {
                let operation = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
                cases.push((blocks, operation, inputs.clone()));
                if rows == 128 * blocks && columns < 512 {
                    let operation = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: true };
                    cases.push((blocks, operation, inputs.clone()));
                }
            }
            if rows == 128 * blocks && columns < 512 {
                cases.push((
                    blocks,
                    TmemOperation::Mma { accumulate: true.into(), left_in_tmem: true },
                    inputs.clone(),
                ));
            }
            cases.push((blocks, TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false }, inputs));
        }

        for blocks in [1, 2] {
            // Each block owns 64 rows, whose output columns lie in two halves of its tensor memory.
            let rows = 64 * blocks;
            for (columns, contraction, left, right, sum) in [
                (32, 16, DataType::F16, DataType::F16, DataType::F32),
                (96, 48, DataType::F16, DataType::F16, DataType::F16),
                (96, 32, DataType::BF16, DataType::BF16, DataType::F32),
                (256, 32, DataType::I8, DataType::I8, DataType::I32),
                (64, 64, E4M3, E5M2, DataType::F32),
                (256, 32, E5M2, E5M2, DataType::F16),
            ] {
                let inputs = vec![
                    matrix(left, [rows, contraction], 4),
                    matrix(right, [contraction, columns], 5),
                    matrix(DataType::F16, [rows, columns], 6).convert_element_type(sum).unwrap(),
                ];
                cases.push((
                    blocks,
                    TmemOperation::Mma { accumulate: (columns != 64).into(), left_in_tmem: false },
                    inputs,
                ));
            }

            // The left input of a sparse product holds only its retained half. These products need 128 rows per block.
            let rows = 128 * blocks;
            for (columns, left, right, sum) in [
                (64, DataType::F16, DataType::F16, DataType::F32),
                (48 * blocks, DataType::BF16, DataType::BF16, DataType::F32),
                (48 * blocks, DataType::I8, DataType::I8, DataType::I32),
                (64, E4M3, E5M2, DataType::F32),
                (64, E5M2, E4M3, DataType::F16),
            ] {
                let selectors = encoded(DataType::U8, [rows, 32], 0..256, &[], 7);
                let inputs = vec![
                    matrix(left, [rows, 128], 8),
                    matrix(right, [256, columns], 9),
                    format_tmem_sparse_metadata(&selectors, left).unwrap(),
                    matrix(DataType::F16, [rows, columns], 10).convert_element_type(sum).unwrap(),
                ];
                for accumulate in [false.into(), true.into()] {
                    for left_in_tmem in [false, true] {
                        cases.push((blocks, TmemOperation::MmaSparse { accumulate, left_in_tmem }, inputs.clone()));
                    }
                }

                // Small scales keep the sums exact.
                if left == E4M3 {
                    let sparse = TmemOperation::MmaSparse { accumulate: Accumulation::Runtime, left_in_tmem: false };
                    cases.push((blocks, sparse, inputs.clone()));
                    let powers = |rows, seed| encoded(DataType::F8E8M0FNU, [rows, 4], 125..130, &[], seed);
                    let mut inputs = inputs;
                    inputs.splice(2..2, [powers(rows, 20), powers(128 * blocks, 21)]);
                    for accumulate in [false.into(), true.into(), Accumulation::Runtime] {
                        cases.push((blocks, TmemOperation::MmaSparseBlockScaled { accumulate }, inputs.clone()));
                    }
                }
            }
        }

        // Opposite scale exponents keep the retained products finite even when one scaled input exceeds `F32`.
        let mut inputs = sparse_mxfp8_inputs().to_vec();
        let selectors = Array::matrix(128, 16, vec![0x44u8; 128 * 16]).unwrap();
        inputs.push(format_tmem_sparse_metadata(&selectors, E4M3).unwrap());
        inputs.push(matrix(DataType::F32, [128, 32], 10));
        cases.push((1, TmemOperation::MmaSparseBlockScaled { accumulate: false.into() }, inputs));

        // The interpreter models the rounding of block-scaled products, so all finite elements can occur. The first row
        // and column have a NaN scale. The next ones have infinite and NaN elements. Two cooperating blocks can also
        // own 64 rows each, but then the left input cannot come from tensor memory. Each pair of element types has its
        // own number of output columns and scales. A left input must not need more tensor memory than the accumulator.
        for (blocks, rows, sizes) in [
            (1, 128, [(8, 1), (24, 3), (40, 8), (48, 8)]),
            (2, 256, [(64, 8); 4]),
            (2, 128, [(32, 1), (96, 5), (96, 5), (32, 5)]),
            (2, 128, [(128, 5); 4]),
            (2, 128, [(256, 5); 4]),
        ] {
            let initial = |columns| matrix(DataType::F32, [rows, columns], 11);
            let elements = |data_type, shape, seed| match data_type {
                E4M3 => encoded(E4M3, shape, 0..0x7f, &[0, 0x7f, 0xff], seed),
                _ => encoded(E5M2, shape, 0..0x7c, &[0, 0x7c, 0xfc, 0x7e], seed),
            };
            let powers = |rows, scales, codes, seed| encoded(DataType::F8E8M0FNU, [rows, scales], codes, &[0xff], seed);

            // The larger scales overflow to infinity. No result is subnormal.
            let data_types = [[E4M3, E4M3], [E4M3, E5M2], [E5M2, E4M3], [E5M2, E5M2]];
            for ([left, right], (columns, scales)) in data_types.into_iter().zip(sizes) {
                for (accumulate, codes) in [(false, 180..200), (true, 110..141)] {
                    // Products with 128 rows per block can ignore the last rows of the right scales.
                    let right_rows = if accumulate && rows == 128 * blocks { 256 } else { columns };
                    let inputs = vec![
                        elements(left, [rows, 32 * scales], 12),
                        elements(right, [32 * scales, columns], 13),
                        powers(rows, scales, codes.clone(), 14),
                        powers(right_rows, scales, codes, 15),
                        initial(columns),
                    ];
                    let accumulate = accumulate.into();
                    if rows == 128 * blocks {
                        let product = TmemOperation::MmaBlockScaled { accumulate, left_in_tmem: true };
                        cases.push((blocks, product, inputs.clone()));
                        if accumulate == Accumulation::Constant(true) && [left, right] == [E5M2, E4M3] {
                            let product = TmemOperation::MmaBlockScaled {
                                accumulate: Accumulation::Runtime,
                                left_in_tmem: false,
                            };
                            cases.push((blocks, product, inputs.clone()));
                        }
                    }
                    cases.push((blocks, TmemOperation::MmaBlockScaled { accumulate, left_in_tmem: false }, inputs));
                }
            }

            // Every packed pair occurs. The right input is transposed. Signed scales exercise the signs of both inputs.
            let bytes = if rows == 128 * blocks { 128 } else { 96 };
            let formats = [(DataType::F8E8M0FNU, bytes / 8), (DataType::F8E8M0FNU, bytes / 16), (E4M3, bytes / 8)];
            for ((scale_type, scales), (columns, _)) in formats.into_iter().zip(sizes) {
                let encoded_scales = |rows, scales, seed| match scale_type {
                    E4M3 => encoded(E4M3, [rows, scales], 0..0x7f, &[0x7f], seed),
                    _ => powers(rows, scales, 100..151, seed),
                };
                let right_rows = if scale_type == E4M3 && rows == 128 * blocks { 256 } else { columns };
                let inputs = vec![
                    encoded(DataType::U8, [rows, bytes], 0..256, &[], 16),
                    encoded(DataType::U8, [columns, bytes], 0..256, &[], 17),
                    encoded_scales(rows, scales, 18),
                    encoded_scales(right_rows, scales, 19),
                    initial(columns),
                ];

                // A sparse product retains half of the left pairs, and each scale covers twice as many logical
                // elements. The second one ignores the last rows of its right scales.
                if rows == 128 * blocks {
                    let columns = columns.next_multiple_of(16);
                    let selectors = encoded(DataType::U8, [rows, bytes / 8], 0..256, &[], 22);
                    let metadata = format_tmem_sparse_metadata(&selectors, DataType::U8).unwrap();
                    for (accumulate, right_rows) in [(false, columns), (true, 256)] {
                        let inputs = vec![
                            encoded(DataType::U8, [rows, bytes / 2], 0..256, &[], 23),
                            encoded(DataType::U8, [columns, bytes], 0..256, &[], 17),
                            encoded_scales(rows, scales / 2, 24),
                            encoded_scales(right_rows, scales / 2, 25),
                            metadata.clone(),
                            initial(columns),
                        ];
                        cases.push((
                            blocks,
                            TmemOperation::MmaSparseBlockScaled { accumulate: accumulate.into() },
                            inputs,
                        ));
                    }
                }

                if rows == 128 * blocks && scale_type == E4M3 {
                    let product = TmemOperation::MmaNvfp4 { accumulate: Accumulation::Runtime, left_in_tmem: false };
                    cases.push((blocks, product, inputs.clone()));
                }
                for accumulate in [false.into(), true.into()] {
                    if rows == 128 * blocks {
                        cases.push((
                            blocks,
                            TmemOperation::MmaNvfp4 { accumulate, left_in_tmem: true },
                            inputs.clone(),
                        ));
                    }
                    cases.push((blocks, TmemOperation::MmaNvfp4 { accumulate, left_in_tmem: false }, inputs.clone()));
                }
            }
        }

        // This packed input fills 24 of its 32 columns. The initial sums are small integers, so all results are exact.
        let inputs = vec![
            matrix(DataType::BF16, [128, 48], 27),
            matrix(DataType::BF16, [48, 32], 28),
            matrix(DataType::F16, [128, 32], 29).convert_element_type(DataType::F32).unwrap(),
        ];
        cases.push((1, TmemOperation::Mma { accumulate: true.into(), left_in_tmem: true }, inputs));

        // With 192 threads, a single block issues the products from a separate warp. With two programs, one persistent
        // worker runs both of them. The unscaled dense products then use the same tensor memory allocations, which must
        // all have the same width.
        let variants = [(false, 128, 1), (true, 128, 1), (false, 192, 1), (false, 128, 2)];

        // Every product returns its sum in all variants. The first one also reads back each layout of a left input or
        // scales and reduces `I32` and `F32` sums and `F32` inputs. Only left inputs differ with `shared`, because
        // scales always go through shared memory. The three kinds of keys have different lengths.
        let mut layouts = HashSet::new();
        let mut loads = Vec::new();
        for (case, (blocks, operation, inputs)) in cases.iter().enumerate() {
            let last = inputs.len() - 1;

            // The interpreter models the rounding of `F32`, block-scaled `FP8` and packed inputs as measured on compute
            // capability 10.0. Other targets can round these sums differently, so only exact sums are compared there.
            let rounded = matches!(inputs[0].r#type().data_type(), DataType::F32 | DataType::U8)
                || matches!(operation, TmemOperation::MmaBlockScaled { .. });
            let comparable = !rounded || target.compute_capability() == (10, 0);

            if operation.accumulation() == Some(Accumulation::Runtime) {
                // Runtime products exercise the two-iteration loop. Constant products cover the other launches.
                if comparable {
                    loads.push((case, last, TmemOperation::Load, &variants[..1]));
                }
                continue;
            }

            if comparable {
                loads.push((case, last, TmemOperation::Load, &variants[..]));
            }

            let rows = inputs[0].r#type().dimension(0).value().unwrap();
            for (index, input) in inputs.iter().enumerate() {
                let data_type = input.r#type().data_type();
                let [input_rows, columns] = [0, 1].map(|axis| input.r#type().dimension(axis).value().unwrap());
                if index == 0 && operation.left_in_tmem() {
                    let bits = data_type.bit_width();
                    if layouts.insert(vec![*blocks, bits, usize::from(columns * bits >= 32 * 32)]) {
                        loads.push((case, index, TmemOperation::Load, &variants[..2]));
                        if data_type == DataType::F32 {
                            let operation = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: true };
                            loads.push((case, index, operation, &variants[..1]));
                        }
                    }
                } else if (2..last).contains(&index) && data_type != DataType::U8 {
                    let [signed, sparse] = [data_type == E4M3, operation.sparse()].map(usize::from);
                    if layouts.insert(vec![*blocks, rows, index, input_rows, signed, columns % 4, sparse]) {
                        loads.push((case, index, TmemOperation::Load, &variants[..1]));
                    }
                } else if index == last
                    && comparable
                    && matches!(data_type, DataType::I32 | DataType::F32)
                    && rows == 128 * blocks
                    && layouts.insert(vec![*blocks, usize::from(data_type == DataType::F32)])
                {
                    for kind in [ReductionKind::Min, ReductionKind::Max] {
                        let operation = TmemOperation::LoadReduce { kind, absolute: false };
                        loads.push((case, index, operation, &variants[..1]));
                    }
                }
            }
        }

        for (index, source, load, variants) in loads {
            let (blocks, operation, inputs) = cases[index].clone();

            // The doubled array has 32-bit elements and does not fit next to the largest sums and inputs. Arrays with
            // 8-bit elements are not doubled.
            let loaded = inputs[source].r#type();
            let large = loaded.data_type().bit_width() > 8 && loaded.element_count().unwrap().unwrap() > 1 << 14;
            let [contraction, columns] =
                [&inputs[0], &inputs[inputs.len() - 1]].map(|input| input.r#type().dimension(1).value().unwrap());
            let repeated = match operation {
                TmemOperation::Mma { left_in_tmem, .. } => !left_in_tmem || contraction == columns,
                _ => false,
            };
            for &(shared, threads, programs) in variants {
                if (shared && large) || (threads == 192 && blocks == 2) || (programs == 2 && !repeated) {
                    continue;
                }

                let definition = tmem_product(operation, &inputs, source, load, shared, programs);
                let launch = Launch::new(threads).unwrap().with_blocks_per_cluster(blocks as u32).unwrap();

                // Multicast the right scales for one variant of each block-scaled split product. Keep
                // ordinary reads for the other variant so both paths see the same scale values and signs.
                let multicast = blocks == 2
                    && !shared
                    && source == inputs.len() - 1
                    && matches!(operation, TmemOperation::MmaNvfp4 { .. } | TmemOperation::MmaBlockScaled { .. });
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target.clone(),
                    Options::default().with_launch(launch).with_tma(multicast),
                    KernelSchedule::default().with_persistent_workers(NonZeroUsize::MIN),
                    MosaicGpuCustomCallAdapter,
                    programs,
                )
                .unwrap();
                let actual = run_gpu_kernel(&session, &definition, binding, &inputs);
                let expected = definition.interpret(inputs.clone(), programs).unwrap().remove(0);
                let width = expected.r#type().data_type().bit_width() / 8;
                let expected = expected.logical_bytes();
                assert_eq!(actual.len(), expected.len());

                // Every result must match the interpreter bit for bit, including the payloads of NaNs. Report the bytes
                // of the first wrong element, since a comparison of the arrays would print both.
                let mut elements = actual.chunks(width).zip(expected.chunks(width)).enumerate();
                assert_eq!(
                    elements.find(|(_, (actual, expected))| actual != expected),
                    None,
                    "case {index} ({operation}) of {} and {}, {load} of input {source}, {blocks} blocks, {threads} \
                     threads, {programs} programs, shared = {shared}",
                    inputs[0].r#type(),
                    inputs[1].r#type(),
                );
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_compile_kernel_tmem_scale_capacity() {
        // Each of the 64 scales covers 32 elements. At 2,048 bytes per row a single block cannot even
        // stage the left matrix. Two blocks split both matrices and leave room for the scales.
        let (definition, _) = scaled_products(128, 64, &[32]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let compile = |blocks| {
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            Compiler.compile(&kernel, &target, &options, &KernelSchedule::default())
        };
        assert!(matches!(
            compile(1),
            Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                if required >= 128 * 2048 && maximum == 227 * 1024,
        ));
        compile(2).unwrap();
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires compute capability 10.0 or 11.0, 227 KiB of shared memory and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_tmem_scales_gpu() {
        let session = gpu_session();
        let target = product_target(&session);

        // The product with 132 scales per row fits in one block because its matrices have half a byte per element and
        // share one scale allocation. Scales of one and two keep its sums exact.
        let long_inputs = vec![
            encoded(DataType::U8, [128, 1056], 0..256, &[], 1),
            encoded(DataType::U8, [32, 1056], 0..256, &[], 2),
            encoded(DataType::F8E8M0FNU, [128, 136], 127..129, &[], 3),
        ];

        // The wider product reads both 128-row tiles of the right scales. The third case stages 64 rows of the left
        // matrix per block to fit all 64 scales of a long contraction.
        for (blocks, (definition, inputs)) in [
            (1, scaled_products(128, 2, &[160, 32])),
            (2, scaled_products(256, 2, &[160, 32])),
            (2, scaled_products(128, 64, &[32])),
            (1, (long_scale_product(), long_inputs)),
        ] {
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                target.clone(),
                Options::default().with_launch(launch),
                KernelSchedule::new(),
                MosaicGpuCustomCallAdapter,
                1,
            )
            .unwrap();
            let results = run_gpu_kernel_outputs(&session, &definition, binding, &inputs);
            let expected = definition.interpret(inputs, 1).unwrap();
            assert_eq!(results.len(), expected.len());
            for (actual, expected) in results.iter().zip(expected) {
                let expected = expected.logical_bytes();
                assert_eq!(actual.len(), expected.len());
                assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires compute capability 10.0 or 11.0, 227 KiB of shared memory and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_tmem_streams_gpu() {
        let session = gpu_session();
        let target = product_target(&session);

        // Report the bytes of the first wrong element, since a comparison of the arrays would print both.
        let compare = |actual: &[u8], expected: &Array, label: &str| {
            let width = expected.r#type().data_type().bit_width() / 8;
            let expected = expected.logical_bytes();
            assert_eq!(actual.len(), expected.len());

            let mut elements = actual.chunks(width).zip(expected.chunks(width)).enumerate();
            assert_eq!(elements.find(|(_, (actual, expected))| actual != expected), None, "{label}");
        };

        // The cases cover one and several groups, empty groups, both kinds of stores, both ways to start a sum and
        // loops that are shorter and longer than the ring. One cluster runs all programs, each cluster runs one of
        // them, or the clusters request them. The tiles have one or two column groups along each axis. The unused rows
        // of the second case prevent copies that interleave the groups of the right matrix. The last two cases have
        // more programs than clusters fit on the GPU, so each cluster then receives several of them.
        let cases = [
            ([2, 3], [256, 64], 2, 3, DataType::BF16, &[100u32, 0, 412, 256][..], 0, true),
            ([2, 3], [256, 64], 7, 3, DataType::F32, &[768], 4, true),
            ([2, 3], [128, 64], 5, 4, DataType::F16, &[40, 30, 200, 498], 0, true),
            ([2, 3], [128, 128], 5, 3, DataType::BF16, &[300, 468], 0, false),
            ([2, 3], [128, 64], 4, 2, DataType::F32, &[768], 0, false),
            ([16, 10], [128, 64], 2, 2, DataType::F16, &[1000, 1560], 0, true),
            ([16, 10], [128, 64], 3, 2, DataType::F16, &[1000, 1560], 0, false),
        ];

        for (blocks, case) in [1, 2].into_iter().flat_map(|blocks| cases.map(|case| (blocks, case))) {
            // One block stores half of the rows of two, so its grid has twice as many.
            let ([grid_columns, grid_rows], [columns, depth], steps, stages, output, sizes, unused, leading) = case;
            let rows = 128 * blocks;
            let grid_rows = grid_rows * 2 / blocks;
            let data_type = if output == DataType::F32 { DataType::F16 } else { output };
            let inputs = vec![
                matrix(data_type, [grid_rows * rows, steps * depth], 40),
                matrix(data_type, [sizes.len() * steps * depth + unused, grid_columns * columns], 41),
                Array::vector(sizes.to_vec()).unwrap(),
            ];
            let programs = grid_columns * grid_rows;
            let definition = grouped_products(&inputs, [rows, columns], steps, output, leading);

            // All sums are small integers, so their order does not matter.
            let [left, right] = [0, 1]
                .map(|index| inputs[index].convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap());
            let [height, width, length] = [grid_rows * rows, grid_columns * columns, steps * depth];
            let groups = sizes.iter().enumerate().flat_map(|(group, &size)| std::iter::repeat_n(group, size as usize));
            let mut sums = vec![0f32; height * width];
            for ((sums, left), group) in sums.chunks_mut(width).zip(left.chunks(length)).zip(groups) {
                for (factor, right) in left.iter().zip(right.chunks(width).skip(group * length)) {
                    for (sum, value) in sums.iter_mut().zip(right) {
                        *sum += factor * value;
                    }
                }
            }
            let expected = Array::matrix(height, width, sums).unwrap().convert_element_type(output).unwrap();

            // The interpreter is slow, so it only confirms the expected result of the smallest case with several
            // groups.
            if programs == 6 && steps == 2 {
                let interpreted = definition.interpret(inputs.clone(), programs).unwrap().remove(0);
                compare(&interpreted.logical_bytes(), &expected, "interpreter");
            }

            let kernel = definition.verify().unwrap();
            let dynamic = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
            let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let single = schedule.with_persistent_workers(NonZeroUsize::MIN);
            let launch = Launch::new(192).unwrap().with_blocks_per_cluster(blocks as u32).unwrap();
            let options = Options::default().with_launch(launch).with_tma(true);
            for (name, options, schedule) in [
                ("one worker", options.clone(), single),
                ("static", options.clone(), schedule),
                ("dynamic", options.with_loop_schedule(dynamic), schedule),
            ] {
                let label = format!(
                    "{name} stream of {blocks} blocks and {columns} columns with {steps} steps, {stages} stages, \
                     {output} and leading = {leading}",
                );

                let report = Compiler.report(&kernel, &target, &options, &schedule);
                assert!(report.settings().contains_key("product_stream"), "{label}");

                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target.clone(),
                    options,
                    schedule,
                    MosaicGpuCustomCallAdapter,
                    programs,
                )
                .unwrap();
                compare(&run_gpu_kernel(&session, &definition, binding, &inputs), &expected, &label);
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compile_kernel_tmem_product_pairs_gpu() {
        const ROWS: usize = 256;
        const COLUMNS: usize = 64;
        const CONTRACTION: usize = 16;

        let session = gpu_session();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();

        // With one persistent cluster, only its first pair has a second program. A static grid leaves one pair
        // idle at the end. The dynamic grid has enough clusters to give a running cluster work to claim.
        for (blocks, programs, workers, dynamic, delayed) in [
            (4, 3, Some(2), false, false),
            (6, 4, Some(3), false, false),
            (8, 5, Some(4), false, false),
            (8, 5, Some(4), false, true),
            (8, 7, None, false, false),
            (8, 513, None, true, false),
        ] {
            let left = (0..programs * ROWS).flat_map(|row| {
                let program = row / ROWS;
                [f16::from_f32((row % ROWS + program + 1) as f32); CONTRACTION]
            });
            let right = (0..programs * CONTRACTION * COLUMNS).map(|index| {
                let program = index / (CONTRACTION * COLUMNS);
                f16::from_f32((index % COLUMNS + program + 1) as f32)
            });
            let initial = (0..programs * ROWS * COLUMNS).map(|index| (index / (ROWS * COLUMNS) + 1) as f32);
            let inputs = [
                Array::matrix(programs * ROWS, CONTRACTION, left.collect()).unwrap(),
                Array::matrix(programs * CONTRACTION, COLUMNS, right.collect()).unwrap(),
                Array::matrix(programs * ROWS, COLUMNS, initial.collect()).unwrap(),
            ];

            // Map a different tile of every input to each program.
            let parameter = |array: &Array, access| {
                let mut block_shape = array.r#type().static_dimensions().unwrap();
                block_shape[0] /= programs;
                let window = ParameterWindow::BlockIndices {
                    block_shape,
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
                };
                (array.r#type().into_owned(), access, window)
            };
            let mut parameters =
                inputs.iter().map(|array| parameter(array, KernelParameterAccess::ReadOnly)).collect::<Vec<_>>();
            parameters.push(parameter(&inputs[2], KernelParameterAccess::WriteOnly));
            let grid = Grid::new(vec![GridAxis::parallel(programs)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, coordinates)| {
                let context = references[0].context();
                if delayed {
                    // Pair zero runs programs 0 and 4. Delay both with 32 copies of a half tile while the other
                    // three pairs can finish their products and drain independently.
                    let first = context.compare_dimension(&coordinates[0], ComparisonDirection::Equal, 0)?;
                    let last = context.compare_dimension(&coordinates[0], ComparisonDirection::Equal, 4)?;
                    first.or(&last)?.condition(
                        |source| {
                            source.context().for_loop(0..32, None, vec![source.clone()], |index, inputs| {
                                let context = index.context();
                                let tile = inputs[0].slice_ranges(&[Some(0..ROWS / 2), None])?;
                                let scratch = context.scratch::<f16>([ROWS / 2, CONTRACTION], 16)?;
                                scratch.write(&tile.read()?)?;
                                Ok(inputs)
                            })?;
                            Ok(())
                        },
                        |_| Ok(()),
                        references[0].clone(),
                    )?;
                }

                let tmem = |operation: TmemOperation, inputs: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], inputs)
                };
                let left = references[0].read()?;
                let right = references[1].read()?;
                let initial = references[2].read()?;
                let allocate =
                    TmemOperation::Allocate { rows: ROWS as u16, columns: COLUMNS as u16, data_type: DataType::F32 };
                let accumulator = tmem(allocate, &[])?;
                tmem(TmemOperation::Store, &[initial, accumulator[0].clone()])?;
                let operation = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false };
                let token = tmem(operation, &[left, right, accumulator[0].clone()])?;
                tmem(TmemOperation::Commit, &token)?;
                tmem(TmemOperation::Wait, &token)?;

                // The addition can use the same register vector twice. In the test with a delayed pair, give
                // the load another consumer so each block must gather the peer's rows before either write.
                let sum = tmem(TmemOperation::Load, &accumulator)?.remove(0);
                if delayed {
                    references[3].write(&sum)?;
                }
                references[3].write(&sum.add(&sum)?)?;
                tmem(TmemOperation::Release, &accumulator)?;
                Ok(())
            })
            .unwrap();

            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let mut options = Options::default().with_launch(launch);
            let mut schedule = KernelSchedule::new();
            if let Some(workers) = workers {
                schedule = schedule.with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            }
            if dynamic {
                let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
                options = options.with_loop_schedule(Schedule::ordinary(&work).with_dynamic_grid().unwrap());
            }

            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                target.clone(),
                options,
                schedule,
                MosaicGpuCustomCallAdapter,
                programs,
            )
            .unwrap();
            let actual = run_gpu_kernel(&session, &definition, binding, &inputs);

            // All inputs and intermediate sums are exactly representable, including those in the last program.
            assert_eq!(actual.len(), programs * ROWS * COLUMNS * size_of::<f32>());
            for (index, &bytes) in actual.as_chunks::<4>().0.iter().enumerate() {
                let program = index / (ROWS * COLUMNS);
                let row = index / COLUMNS % ROWS;
                let column = index % COLUMNS;
                let product = CONTRACTION * (row + program + 1) * (column + program + 1);
                let expected = 2 * (product + program + 1);
                assert_eq!(
                    f32::from_le_bytes(bytes),
                    expected as f32,
                    "{blocks} blocks, {programs} programs, delayed = {delayed}, program {program}, row {row}, \
                     column {column}",
                );
            }
        }
    }
}
