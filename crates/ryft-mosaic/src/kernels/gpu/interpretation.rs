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
//! `f32` inputs match its results bit for bit. So do dense block-scaled products and sparse ones of packed `E2M1`
//! inputs unless a partial sum is subnormal. Products of `i8` inputs are exact, with `i32` sums that wrap like the
//! native ones. Portable array operations retain their own accumulation rules.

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
                vec![block_scaled_matmul(array(0)?, array(1)?, array(2)?, array(3)?, false, None)?]
            }
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                let (left, step) = if matches!(self, Self::Nvfp4Sparse { .. }) {
                    (expand_sparse_pairs(array(0)?, array(5)?)?, 128)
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
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let array = |index: usize| ValueProjection::<ArrayType>::projected(&inputs[index]);
        let reference = |index: usize| ValueProjection::<ReferenceType<ArrayType>>::projected(&inputs[index]);
        let left = || if self.left_in_tmem() { reference(0)?.read() } else { Ok(array(0)?.clone()) };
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
                let destination = reference(2)?;
                let initial = if accumulate { Some(destination.read()?) } else { None };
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
                let destination = reference(inputs.len() - 1)?;
                let initial = if accumulate { Some(destination.read()?) } else { None };
                let metadata = reference(inputs.len() - 2)?.read()?;
                let scales = if matches!(self, Self::MmaSparseBlockScaled { .. }) {
                    Some([reference(2)?.read()?, reference(3)?.read()?])
                } else {
                    None
                };

                let accumulator = destination.r#type().referent().data_type();
                let left = left()?;
                let product = match scales {
                    Some([left_scales, right_scales]) if left.r#type().data_type() == DataType::U8 => {
                        // An omitted pair can become two zeros because `E2M1` has no infinities or NaNs and every scale
                        // also covers retained pairs.
                        let rows = left.r#type().dimension(0).value().unwrap();
                        let groups = sparse_selectors(&metadata, DataType::U8)?;
                        let groups = groups.iter().flat_map(|code| [code & 15, code >> 4]).collect::<Vec<_>>();
                        let groups = Array::matrix(rows, groups.len() / rows, groups)?;
                        let left = expand_sparse_pairs(&left, &groups)?;
                        block_scaled_matmul(&left, array(1)?, &left_scales, &right_scales, true, initial)?
                    }
                    scales => sparse_matmul(&left, array(1)?, &metadata, scales, initial, accumulator)?,
                };

                (destination, product)
            }
            Self::MmaBlockScaled { accumulate, .. } | Self::MmaNvfp4 { accumulate, .. } => {
                let destination = reference(4)?;
                let initial = if accumulate { Some(destination.read()?) } else { None };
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
/// a partial sum is subnormal, which can change its last bits.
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
/// `E2M1` element it is only the exponent of the scale. Subnormal `fp8` elements and `F8E4M3FN` scales have the
/// exponent of the smallest normal value.
fn scaled_elements(input: &Array, scales: &Array) -> Result<Vec<(f64, i32)>, ProgramError> {
    let smallest = match input.r#type().data_type() {
        DataType::F8E4M3FN => Some(-6),
        DataType::F8E5M2 => Some(-14),
        _ => None,
    };

    let smallest_scale = if scales.r#type().data_type() == DataType::F8E4M3FN { -6 } else { -127 };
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
fn sparse_selectors(metadata: &Array, input_type: DataType) -> Result<Vec<u8>, ProgramError> {
    let shape = metadata.r#type().static_shape().unwrap();
    let [row_tiles, column_tiles, height, bytes] = *shape.dimensions() else { unreachable!() };

    // Formatting an individual tile a second time restores the position order within that tile. Then join the tiles
    // across each row.
    let tiles = metadata.reshape([row_tiles * column_tiles * height, bytes])?;
    let selectors = format_tmem_sparse_metadata(&tiles, input_type)?
        .reshape([row_tiles, column_tiles, height, bytes])?
        .transpose([0, 2, 1, 3])?;

    Ok(selectors.logical_bytes())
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

    let selectors = sparse_selectors(metadata, data_type)?;

    let (left, right) = if let Some([left_scales, right_scales]) = scales {
        let left = BlockQuantizedValue::new(left.clone(), left_scales).block_dequantize(1, DataType::F32)?;
        let right_scales = right_scales.slice_axis(0, 0, columns, 1)?;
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
    use std::collections::HashSet;
    #[cfg(feature = "xla")]
    use std::num::NonZeroUsize;
    #[cfg(feature = "xla")]
    use std::ops::Range;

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
    use ryft_pjrt::Value as PjrtValue;
    #[cfg(feature = "xla")]
    use ryft_xla::{Array as XlaArray, CompilationOptions, KernelCompilerBinding};

    use crate::kernels::gpu::operations::GpuOperation::Tmem;

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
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

    /// Stages a program that adds the product of the first two inputs to the last one, or ignores the last one if the
    /// operation does not accumulate. The inputs in between are the two scale matrices of a block-scaled product or the
    /// selectors of a sparse product. With `shared`, the program doubles the sum in `F32` or its own integer type,
    /// which requires the sum in shared memory. A left input in tensor memory then arrives with a store instead of a
    /// copy. The kernel runs the program `programs` times and concatenates the equal results along the rows.
    ///
    /// The result is the last output of `load`, which reads the allocation of input `source`. The program loads and
    /// writes a product input before it waits for the product. With `shared`, a result with 8-bit elements stays
    /// unchanged but is written twice, which also requires shared memory.
    #[cfg(feature = "xla")]
    fn product(
        operation: TmemOperation,
        inputs: &[Array],
        source: usize,
        load: TmemOperation,
        shared: bool,
        programs: usize,
    ) -> KernelDefinition<GpuOperation> {
        let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let sum = types.last().unwrap().clone();
        let extents = |r#type: &ArrayType| [0, 1].map(|axis| r#type.dimension(axis).value().unwrap() as u16);
        let loaded = &types[source];
        let doubled = shared && loaded.data_type().bit_width() > 8;
        let output = match loaded.data_type() {
            DataType::F16 | DataType::BF16 if doubled => DataType::F32,
            data_type => data_type,
        };
        let mut shape = extents(loaded).map(usize::from).to_vec();
        if load != TmemOperation::Load {
            shape.truncate(1);
        }
        let mut indices = vec![MappingExpression::Constant(0); shape.len()];
        indices[0] = MappingExpression::GridCoordinate(0);
        let window =
            ParameterWindow::BlockIndices { block_shape: shape.clone(), boundary: BoundaryPolicy::InBounds, indices };
        shape[0] *= programs;
        let results = ArrayType::new_static(output, shape);
        let parameters = types
            .iter()
            .map(|r#type| (r#type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
            .chain([(results, KernelParameterAccess::WriteOnly, window)]);
        let grid = Grid::new(vec![GridAxis::parallel(programs)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters.collect(), vec![]).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let tmem = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
            let complete = |token: &[_]| {
                tmem(TmemOperation::Commit, token)?;
                tmem(TmemOperation::Wait, token)
            };

            let mut values =
                references[..types.len()].iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let [rows, columns] = extents(&sum);
            let allocate = TmemOperation::Allocate { rows, columns, data_type: sum.data_type() };
            let accumulator = tmem(allocate, &[])?.remove(0);
            tmem(TmemOperation::Store, &[values.pop().unwrap(), accumulator.clone()])?;

            // Replace the inputs that the product reads from tensor memory by their allocations.
            let mut allocations = vec![accumulator.clone()];
            if operation.left_in_tmem() {
                let [rows, columns] = extents(&types[0]);
                let allocate = TmemOperation::AllocateInput { rows, columns, data_type: types[0].data_type() };
                let input = tmem(allocate, &[])?.remove(0);
                let write = [values[0].clone(), input.clone()];
                if shared {
                    tmem(TmemOperation::Store, &write)?;
                } else {
                    complete(&tmem(TmemOperation::Copy, &write)?)?;
                }
                allocations.push(input.clone());
                values[0] = input;
            }
            for (value, r#type) in values.iter_mut().zip(&types).skip(2) {
                let (allocate, copy) = if r#type.data_type() == DataType::U8 {
                    let contraction = 128 * extents(r#type)[1];
                    (TmemOperation::AllocateSparseMetadata { rows, contraction }, TmemOperation::CopySparseMetadata)
                } else {
                    let [rows, blocks] = extents(r#type);
                    let data_type = r#type.data_type();
                    (TmemOperation::AllocateScales { rows, blocks, data_type }, TmemOperation::CopyScales)
                };
                let allocation = tmem(allocate, &[])?.remove(0);
                complete(&tmem(copy, &[value.clone(), allocation.clone()])?)?;
                allocations.push(allocation.clone());
                *value = allocation;
            }

            values.push(accumulator);
            let token = tmem(operation, &values)?;
            tmem(TmemOperation::Commit, &token)?;

            // Only a load of the accumulator must wait for the product.
            let pending = source + 1 < types.len();
            if !pending {
                tmem(TmemOperation::Wait, &token)?;
            }

            // The compiler writes the result without a shared copy only if the write directly follows the load.
            let result = tmem(load, &values[source..=source])?.pop().unwrap();
            if doubled {
                let result = result.convert_element_type(output)?;
                references[types.len()].write(&result.add(&result)?)?;
            } else {
                references[types.len()].write(&result)?;
                if shared {
                    references[types.len()].write(&result)?;
                }
            }

            if pending {
                tmem(TmemOperation::Wait, &token)?;
            }

            for allocation in allocations {
                tmem(TmemOperation::Release, &[allocation])?;
            }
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
                (TmemOperation::Mma { accumulate: false, left_in_tmem: false }, left),
                (TmemOperation::Mma { accumulate: true, left_in_tmem: true }, input.clone()),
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
        // An unscaled product rounds the partial sum of its second instruction from -2^24 + 0.5 to -2^24 and gives 0. A
        // block-scaled product adds the exact terms to the accumulator, which leaves 0.5.
        let check = |operation: fn(bool) -> TmemOperation, tiles: &[Array]| {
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
            let destination = ArrayReference::new(Array::uninitialized(output).unwrap());
            inputs.push(destination.clone().into());
            for accumulate in [false, true] {
                Tmem(operation(accumulate)).interpret(&EagerContext::new(), &EmptyRegionDriver, &inputs).unwrap();
                let values = destination.read().unwrap().elements::<f32>().unwrap();
                assert_eq!(values.into_iter().find(|&value| value != expected), None);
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
            let product = Tmem(TmemOperation::Mma { accumulate: true, left_in_tmem: false });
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
            let product = Tmem(TmemOperation::Mma { accumulate: true, left_in_tmem: false });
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
            let definition = KernelDefinition::<GpuOperation>::trace(product_call(&inputs), |(references, _)| {
                let context = references[0].context();
                let mut values = vec![references[0].read()?, references[1].read()?];
                if left_in_tmem {
                    let allocate = TmemOperation::AllocateInput {
                        rows: 128,
                        columns: 64,
                        data_type: inputs[0].r#type().data_type(),
                    };
                    let input = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                    context.bind(Extension(Tmem(TmemOperation::Store)), vec![], &[values[0].clone(), input.clone()])?;
                    values[0] = input;
                }
                for index in [2, 3] {
                    let data_type = inputs[index].r#type().data_type();
                    let [rows, blocks] =
                        [0, 1].map(|axis| inputs[index].r#type().dimension(axis).value().unwrap() as u16);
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
                    let operation = if nvfp4 {
                        TmemOperation::MmaNvfp4 { accumulate, left_in_tmem }
                    } else {
                        TmemOperation::MmaBlockScaled { accumulate, left_in_tmem }
                    };
                    let token = context.bind(Extension(Tmem(operation)), vec![], &values)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                }

                let result = context.bind(Extension(Tmem(TmemOperation::Load)), vec![], &accumulator)?;
                let input = left_in_tmem.then_some(&values[0]);
                for allocation in input.into_iter().chain(&values[2..]) {
                    context.bind(Extension(Tmem(TmemOperation::Release)), vec![], std::slice::from_ref(allocation))?;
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

        // A product with a zero does not affect the alignment, even if the other element has the largest exponent.
        let below = 1.0 - power(-24);
        check([e4m3; 2], scale, [&[1.0, 0.0], &[1.0, 256.0]], ones, -power(-25), below);
        check([DataType::U8; 2], scale, [&[2.0], &[2.0]], [&[1.0, 4.0, 1.0, 1.0], &[1.0; 4]], -power(-35), below);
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
        let product = TmemOperation::MmaSparse { accumulate: false, left_in_tmem: false };
        Tmem(product).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
        let result = destination.read().unwrap().elements::<f32>().unwrap();
        assert_eq!([result[0], result[2]], [0.0, 0.0]);
        assert!(result[1].is_nan() && result[3].is_nan());

        // Each selector picks a pair of packed elements. Positions one and three hold pairs of 1 and 2, and the omitted
        // ones hold pairs of 6. A scale covers four groups, whose retained products add up to 24.
        let left = Array::matrix(128, 64, vec![0x22u8; 128 * 64]).unwrap();
        let right = Array::matrix(32, 128, [0x77u8, 0x22, 0x77, 0x44].repeat(32 * 32)).unwrap();
        let selectors = Array::matrix(128, 16, vec![0xddu8; 128 * 16]).unwrap();
        let metadata = ArrayReference::new(format_tmem_sparse_metadata(&selectors, DataType::U8).unwrap());
        let scales = |rows, values: &[f32]| {
            let scales = Array::matrix(rows, 8, values.repeat(rows)).unwrap();
            ArrayReference::new(scales.convert_element_type(DataType::F8E4M3FN).unwrap())
        };
        let left_scales = scales(128, &[1.0, -2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]);
        let right_scales = scales(32, &[1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, -8.0]);
        let destination = ArrayReference::new(Array::matrix(128, 32, vec![1.0f32; 128 * 32]).unwrap());
        let inputs = [
            left.into(),
            right.into(),
            left_scales.into(),
            right_scales.into(),
            metadata.into(),
            destination.clone().into(),
        ];
        let product = TmemOperation::MmaSparseBlockScaled { accumulate: true };
        Tmem(product).interpret(&context, &EmptyRegionDriver, &inputs).unwrap();
        let expected = Array::matrix(128, 32, vec![-143.0f32; 128 * 32]).unwrap();
        assert_eq!(destination.read().unwrap(), expected);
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
    fn test_compile_kernel_tmem_products_gpu() {
        const E4M3: DataType = DataType::F8E4M3FN;
        const E5M2: DataType = DataType::F8E5M2;

        let session = gpu_session();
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
            if rows == 128 * blocks && columns < 512 {
                cases.push((blocks, TmemOperation::Mma { accumulate: true, left_in_tmem: true }, inputs.clone()));
            }
            cases.push((blocks, TmemOperation::Mma { accumulate: true, left_in_tmem: false }, inputs));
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
                cases.push((blocks, TmemOperation::Mma { accumulate: columns != 64, left_in_tmem: false }, inputs));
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
                for accumulate in [false, true] {
                    for left_in_tmem in [false, true] {
                        cases.push((blocks, TmemOperation::MmaSparse { accumulate, left_in_tmem }, inputs.clone()));
                    }
                }

                // Small scales keep the sums exact.
                if left == E4M3 {
                    let powers = |rows, seed| encoded(DataType::F8E8M0FNU, [rows, 4], 125..130, &[], seed);
                    let mut inputs = inputs;
                    inputs.splice(2..2, [powers(rows, 20), powers(128 * blocks, 21)]);
                    for accumulate in [false, true] {
                        cases.push((blocks, TmemOperation::MmaSparseBlockScaled { accumulate }, inputs.clone()));
                    }
                }
            }
        }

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
                    if rows == 128 * blocks {
                        let product = TmemOperation::MmaBlockScaled { accumulate, left_in_tmem: true };
                        cases.push((blocks, product, inputs.clone()));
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
                        cases.push((blocks, TmemOperation::MmaSparseBlockScaled { accumulate }, inputs));
                    }
                }

                for accumulate in [false, true] {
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
        cases.push((1, TmemOperation::Mma { accumulate: true, left_in_tmem: true }, inputs));

        // With 192 threads, a single block issues the products from a separate warp. With two programs, one persistent
        // worker runs both of them. The unscaled dense products then use the same tensor memory allocations, which must
        // all have the same width.
        let variants = [(false, 128, 1), (true, 128, 1), (false, 192, 1), (false, 128, 2)];

        // Every product returns its sum in all variants. The first one also reads back each layout of a left input or
        // scales and reduces `I32` sums and `F32` inputs. Only left inputs then differ with `shared`, because scales
        // always go through shared memory. The three kinds of keys have different lengths.
        let mut layouts = HashSet::new();
        let mut loads = Vec::new();
        for (case, (blocks, operation, inputs)) in cases.iter().enumerate() {
            let last = inputs.len() - 1;
            loads.push((case, last, TmemOperation::Load, &variants[..]));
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
                    && data_type == DataType::I32
                    && rows == 128 * blocks
                    && layouts.insert(vec![*blocks])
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

                let definition = product(operation, &inputs, source, load, shared, programs);
                let target = Target::new(10, 0).unwrap().with_threads_per_block(threads).unwrap();
                let target = target.with_blocks_per_cluster(blocks as u32).unwrap();
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target.with_maximum_shared_memory_bytes(227 * 1024).unwrap(),
                    Options::default(),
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
}
