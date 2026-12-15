//! Lowers canonical array operations to scalar computations over flat storage. Each thread computes a subset of the
//! result elements. A thread can also evaluate a view at a single index on demand, avoiding a shared copy.

use ryft_core::{
    Accuracy, Array, ArrayAddressing, ArrayOperation, ArrayType, ComparisonDirection, DataType, Operation,
    ReductionKind,
};
use ryft_mlir::dialects::{arith, math, scf};
use ryft_mlir::{Block, DetachedBlock, Operation as MlirOperation, Type, Value};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::{Buffer, KernelValue, Lowering, append, element_count, shape};

// TODO(eaplatanios): Review this module.

/// Checks the exact array lowering subset before any native operations are constructed.
pub(super) fn validate(
    operation: &ArrayOperation<Array>,
    inputs: &[ArrayType],
    output: &ArrayType,
) -> Result<(), Error> {
    // The exemplar inputs of the like operations contribute only their shape, which the output type already carries,
    // so their element types never reach the scalar implementation and must not restrict which operations lower.
    let value_inputs = match operation {
        ArrayOperation::FillLike(_) | ArrayOperation::IotaLike(_) => &inputs[..0],
        ArrayOperation::BroadcastLike(_) => &inputs[..inputs.len().min(1)],
        _ => inputs,
    };

    for r#type in inputs.iter().chain(std::iter::once(output)) {
        checked_count(operation, &shape(r#type)?)?;
    }
    for r#type in value_inputs.iter().chain(std::iter::once(output)) {
        if !matches!(
            r#type.data_type(),
            DataType::Boolean
                | DataType::U8
                | DataType::F8E4M3FN
                | DataType::F8E8M0FNU
                | DataType::F16
                | DataType::BF16
                | DataType::I32
                | DataType::U32
                | DataType::I64
                | DataType::U64
                | DataType::F32
                | DataType::F64
        ) {
            return Err(unsupported(operation, "element type has no baseline scalar implementation"));
        }
    }

    // A scalar dot can consume BF16 storage by widening each input before multiplying. Keep all other half-precision
    // arithmetic out of the scalar path, including products that would need rounding at each accumulation step.
    let widened_dot = matches!(operation, ArrayOperation::Dot(dot) if dot.accumulation_type() == Some(DataType::F32))
        && matches!(inputs, [left, right] if left.data_type() == DataType::BF16 && right.data_type() == DataType::BF16);
    if !widened_dot
        && value_inputs
            .iter()
            .chain(std::iter::once(output))
            .any(|r#type| matches!(r#type.data_type(), DataType::F16 | DataType::BF16))
        && !matches!(
            operation,
            ArrayOperation::FillLike(_)
                | ArrayOperation::Constant(_)
                | ArrayOperation::ConvertElementType(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Reshape(_)
                | ArrayOperation::StopGradient(_)
                | ArrayOperation::Select(_)
        )
    {
        return Err(unsupported(
            operation,
            "half-precision storage supports only bit-preserving operations, numeric conversion and BF16 dots with \
             F32 accumulation",
        ));
    }

    if value_inputs
        .iter()
        .chain(std::iter::once(output))
        .any(|r#type| matches!(r#type.data_type(), DataType::U8 | DataType::F8E4M3FN | DataType::F8E8M0FNU))
        && !matches!(
            operation,
            ArrayOperation::FillLike(_)
                | ArrayOperation::Constant(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Reshape(_)
                | ArrayOperation::StopGradient(_)
                | ArrayOperation::Select(_)
        )
    {
        return Err(unsupported(
            operation,
            "packed operand and scale storage supports only bit-preserving array operations",
        ));
    }

    let expected = operation.infer_output_types(inputs, &[])?;
    if expected.as_slice() != [output.clone()] {
        return Err(unsupported(operation, "result type differs from canonical array inference"));
    }
    let data_inputs = if matches!(operation, ArrayOperation::Select(_)) { &inputs[1..] } else { value_inputs };
    if data_inputs.windows(2).any(|pair| pair[0].data_type() != pair[1].data_type()) {
        return Err(unsupported(operation, "arithmetic operand element types must agree"));
    }

    match operation {
        ArrayOperation::SaturatingSub(_) => {
            Err(unsupported(operation, "integer saturation has no baseline scalar implementation"))
        }
        ArrayOperation::Zero(_)
        | ArrayOperation::ZeroLike(_)
        | ArrayOperation::One(_)
        | ArrayOperation::OneLike(_)
        | ArrayOperation::FillLike(_)
        | ArrayOperation::Constant(_)
        | ArrayOperation::Transpose(_)
        | ArrayOperation::Broadcast(_)
        | ArrayOperation::BroadcastLike(_)
        | ArrayOperation::Add(_)
        | ArrayOperation::Sub(_)
        | ArrayOperation::Mul(_)
        | ArrayOperation::Neg(_)
        | ArrayOperation::And(_)
        | ArrayOperation::Or(_)
        | ArrayOperation::Xor(_)
        | ArrayOperation::Not(_)
        | ArrayOperation::Select(_)
        | ArrayOperation::Compare(_)
        | ArrayOperation::StopGradient(_) => Ok(()),
        ArrayOperation::Iota(_) | ArrayOperation::IotaLike(_) if output.data_type() != DataType::Boolean => Ok(()),
        ArrayOperation::Max(_) if is_float(output.data_type()) => Ok(()),
        ArrayOperation::Div(_) if is_float(output.data_type()) => Ok(()),
        ArrayOperation::Rsqrt(rsqrt) if rsqrt.accuracy() == Accuracy::Default && is_float(output.data_type()) => Ok(()),
        ArrayOperation::Exp(exponential) if matches!(output.data_type(), DataType::F32 | DataType::F64) => {
            // The single implementation also satisfies `Highest`, but it provides no explicit error bound.
            match exponential.accuracy() {
                Accuracy::Default | Accuracy::Highest => Ok(()),
                Accuracy::Tolerance(_) => {
                    Err(unsupported(operation, "cannot guarantee the requested exponential error tolerance"))
                }
            }
        }
        ArrayOperation::ConvertElementType(operation)
            if !operation.bitcast()
                && ((is_float(inputs[0].data_type()) && is_float(output.data_type()))
                    || (inputs[0].data_type().is_integer() && output.data_type().is_integer())) =>
        {
            Ok(())
        }
        ArrayOperation::Reduce(reduction)
            if reduction.output_sharding().is_none()
                && (reduction.kind() == ReductionKind::Sum
                    || reduction.kind() == ReductionKind::Max
                        && matches!(output.data_type(), DataType::F32 | DataType::F64)) =>
        {
            let input_shape = shape(&inputs[0])?;
            checked_count(operation, &reduction.axes().iter().map(|&axis| input_shape[axis]).collect::<Vec<_>>())?;
            Ok(())
        }
        ArrayOperation::Reduce(reduction) => Err(unsupported(
            operation,
            &format!("kind `{}` or the reduction's metadata has no baseline scalar implementation", reduction.kind()),
        )),
        ArrayOperation::ArgMax(_) if inputs[0].data_type() == DataType::F32 && output.data_type() == DataType::I32 => {
            Ok(())
        }
        ArrayOperation::Dot(dot)
            if dot.precision().is_default()
                && (widened_dot || dot.accumulation_type().is_none())
                && dot.output_sharding().is_none()
                && output.data_type() != DataType::Boolean =>
        {
            let input_shape = shape(&inputs[0])?;
            checked_count(
                operation,
                &dot.dimensions()
                    .lhs_contracting_dimensions()
                    .iter()
                    .map(|&axis| input_shape[axis])
                    .collect::<Vec<_>>(),
            )?;
            Ok(())
        }
        ArrayOperation::Reshape(reshape) if reshape.output_sharding().is_none() => Ok(()),
        _ => Err(unsupported(operation, "operation or its metadata has no baseline scalar implementation")),
    }
}

/// Checks products used as native loop bounds, including contractions of otherwise empty arrays.
fn checked_count(operation: &ArrayOperation<Array>, dimensions: &[usize]) -> Result<usize, Error> {
    // A zero extent eliminates all iterations even when a prefix product would overflow. Still check each extent.
    let initial = if dimensions.contains(&0) { 0usize } else { 1 };
    dimensions.iter().try_fold(initial, |count, &extent| {
        (extent <= i64::MAX as usize)
            .then_some(count)
            .and_then(|count| count.checked_mul(extent))
            .filter(|&count| count <= i64::MAX as usize)
            .ok_or_else(|| unsupported(operation, "array loop extent exceeds signed native index bounds"))
    })
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits one ordinary array operation. Each result element has exactly one owning lane.
    pub(super) fn array(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Buffer<'c, 't>],
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        validate(operation, &inputs.iter().map(|input| input.r#type.clone()).collect::<Vec<_>>(), &output.r#type)?;
        let output_shape = shape(&output.r#type)?;
        let data_type = output.r#type.data_type();
        let count = element_count(&output_shape);
        if count == 0 {
            return self.barrier(block);
        }

        if let ArrayOperation::Constant(constant) = operation {
            // Admission guarantees dense row-major storage, so the element encodings are already in logical order.
            let bytes = constant.value().storage_bytes();
            let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
            let first = &bytes[..width];

            // Compare encodings so signed zeros and NaN payloads remain distinct.
            if bytes[width..].chunks_exact(width).all(|element| element == first) {
                let value = self.literal(block, data_type, element_bits(first))?;
                self.distributed(block, count, |lowering, body, index| lowering.store(body, output, index, value))?;
            } else {
                // One thread per block initializes each element once. Searching the literal for each output index
                // would perform quadratic work.
                self.with_participants(block, false, false, |lowering, body| {
                    for (index, element) in bytes.chunks_exact(width).enumerate() {
                        let position = lowering.index(body, index)?;
                        let value = lowering.literal(body, data_type, element_bits(element))?;
                        lowering.store(body, output, position, value)?;
                    }
                    Ok(())
                })?;
            }

            return self.barrier(block);
        }

        self.distributed(block, count, |lowering, body, index| {
            let result = match operation {
                ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_) => lowering.literal(body, data_type, 0)?,
                ArrayOperation::One(_) | ArrayOperation::OneLike(_) => {
                    lowering.literal(body, data_type, one_bits(data_type))?
                }
                ArrayOperation::FillLike(fill) => {
                    // The literal is a rank-0 array of the output data type, so its logical bytes encode one element.
                    lowering.literal(body, data_type, element_bits(&fill.value().logical_bytes()))?
                }
                ArrayOperation::Iota(iota) => {
                    let coordinates = lowering.coordinates(body, index, &output_shape)?;
                    lowering.iota(body, operation, coordinates[iota.dimension()], data_type)?
                }
                ArrayOperation::IotaLike(iota) => {
                    let coordinates = lowering.coordinates(body, index, &output_shape)?;
                    lowering.iota(body, operation, coordinates[iota.dimension()], data_type)?
                }
                ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Select(_)
                | ArrayOperation::Dot(_) => lowering.view_element(body, operation, inputs, &output.r#type, index)?,
                ArrayOperation::Add(_) if inputs.iter().all(|input| input.r#type == output.r#type) => {
                    let left = lowering.load(body, &inputs[0], index)?;
                    let right = lowering.load(body, &inputs[1], index)?;
                    lowering.add(body, data_type, left, right)?
                }
                ArrayOperation::Reduce(reduction) if reduction.axes().is_empty() => {
                    lowering.load(body, &inputs[0], index)?
                }
                ArrayOperation::Reduce(reduction) => {
                    let coordinates = lowering.coordinates(body, index, &output_shape)?;
                    let input_shape = shape(&inputs[0].r#type)?;
                    let axes = reduction.axes();
                    let reduction_shape = axes.iter().map(|&axis| input_shape[axis]).collect::<Vec<_>>();
                    lowering.accumulate(
                        body,
                        element_count(&reduction_shape),
                        data_type,
                        match (reduction.kind(), data_type) {
                            (ReductionKind::Max, DataType::F32) => f32::NEG_INFINITY.to_bits() as u64,
                            (ReductionKind::Max, DataType::F64) => f64::NEG_INFINITY.to_bits(),
                            _ => 0,
                        },
                        |lowering, body, reduction_index, accumulator| {
                            let reduction_coordinates =
                                lowering.coordinates(body, reduction_index, &reduction_shape)?;
                            let mut source_coordinates = vec![index; input_shape.len()];
                            let mut result_axis = 0;
                            for (axis, coordinate) in source_coordinates.iter_mut().enumerate() {
                                if let Some(position) = axes.iter().position(|&reduction_axis| reduction_axis == axis) {
                                    *coordinate = reduction_coordinates[position];
                                } else {
                                    *coordinate = coordinates[result_axis];
                                    result_axis += 1;
                                }
                            }
                            let source = lowering.flat_index(body, &source_coordinates, &input_shape)?;
                            let value = lowering.load(body, &inputs[0], source)?;
                            if reduction.kind() == ReductionKind::Max {
                                append(body, arith::maximumf(accumulator, value, lowering.location)?)
                            } else {
                                lowering.add(body, data_type, accumulator, value)
                            }
                        },
                    )?
                }
                ArrayOperation::ArgMax(argmax) => {
                    let coordinates = lowering.coordinates(body, index, &output_shape)?;
                    lowering.argmax(body, &inputs[0], &shape(&inputs[0].r#type)?, coordinates, argmax.axis())?
                }
                _ => lowering.pointwise(body, operation, inputs, &output.r#type, index)?,
            };
            lowering.store(body, output, index, result)
        })?;
        self.barrier(block)
    }

    /// Computes one row-major element of a validated array expression. A consumer may load the element directly
    /// when all of its sources remain available, avoiding a shared allocation and a barrier for the entire result.
    pub(super) fn view_element(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Buffer<'c, 't>],
        output: &ArrayType,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        match operation {
            ArrayOperation::Reshape(_) => self.load(block, &inputs[0], index),
            ArrayOperation::Transpose(transpose) => {
                let input_shape = shape(&inputs[0].r#type)?;
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                let mut source_coordinates = coordinates.clone();
                for (axis, source_axis) in transpose.permutation().normalize(input_shape.len())?.into_iter().enumerate()
                {
                    source_coordinates[source_axis] = coordinates[axis];
                }
                let source = self.flat_index(block, &source_coordinates, &input_shape)?;
                self.load(block, &inputs[0], source)
            }
            ArrayOperation::Broadcast(broadcast) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.broadcast(block, &inputs[0], broadcast.output_axes(), &coordinates)
            }
            ArrayOperation::BroadcastLike(broadcast) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.broadcast(block, &inputs[0], broadcast.output_axes(), &coordinates)
            }
            ArrayOperation::Select(_) => self.pointwise(block, operation, inputs, output, index),
            ArrayOperation::Dot(dot) => {
                // Finish the contraction from zero before a consuming addition. Seeding it with the other input
                // to the addition would change rounding at each step.
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                let input_shapes = [shape(&inputs[0].r#type)?, shape(&inputs[1].r#type)?];
                let data_type = output.data_type();
                let dimensions = dot.dimensions();
                let left_contracting = dimensions.lhs_contracting_dimensions();
                let right_contracting = dimensions.rhs_contracting_dimensions();
                let left_batching = dimensions.lhs_batching_dimensions();
                let right_batching = dimensions.rhs_batching_dimensions();
                let contraction_shape = left_contracting.iter().map(|&axis| input_shapes[0][axis]).collect::<Vec<_>>();
                self.accumulate(
                    block,
                    element_count(&contraction_shape),
                    data_type,
                    0,
                    |lowering, body, contraction_index, accumulator| {
                        let contraction_coordinates =
                            lowering.coordinates(body, contraction_index, &contraction_shape)?;
                        let mut left = vec![index; input_shapes[0].len()];
                        let mut right = vec![index; input_shapes[1].len()];
                        for (position, (&left_axis, &right_axis)) in
                            left_batching.iter().zip(right_batching).enumerate()
                        {
                            left[left_axis] = coordinates[position];
                            right[right_axis] = coordinates[position];
                        }
                        for (position, (&left_axis, &right_axis)) in
                            left_contracting.iter().zip(right_contracting).enumerate()
                        {
                            left[left_axis] = contraction_coordinates[position];
                            right[right_axis] = contraction_coordinates[position];
                        }
                        let mut output_axis = left_batching.len();
                        for (axis, coordinate) in left.iter_mut().enumerate() {
                            if !left_batching.contains(&axis) && !left_contracting.contains(&axis) {
                                *coordinate = coordinates[output_axis];
                                output_axis += 1;
                            }
                        }
                        for (axis, coordinate) in right.iter_mut().enumerate() {
                            if !right_batching.contains(&axis) && !right_contracting.contains(&axis) {
                                *coordinate = coordinates[output_axis];
                                output_axis += 1;
                            }
                        }
                        let left_index = lowering.flat_index(body, &left, &input_shapes[0])?;
                        let right_index = lowering.flat_index(body, &right, &input_shapes[1])?;
                        let left = lowering.load(body, &inputs[0], left_index)?;
                        let right = lowering.load(body, &inputs[1], right_index)?;
                        let product = if inputs[0].r#type.data_type() == DataType::BF16 {
                            let wide = lowering.context.float32_type();
                            let left = append(body, arith::extf(left, wide, lowering.location)?)?;
                            let right = append(body, arith::extf(right, wide, lowering.location)?)?;
                            append(body, arith::mulf(left, right, lowering.location)?)?
                        } else if is_float(data_type) {
                            append(body, arith::mulf(left, right, lowering.location)?)?
                        } else {
                            append(body, arith::muli(left, right, lowering.location)?)?
                        };
                        lowering.add(body, data_type, accumulator, product)
                    },
                )
            }
            _ => Err(unsupported(operation, "array operation cannot be loaded as a view")),
        }
    }

    /// Constructs row-major coordinates. Empty dimensions occur only inside loops whose trip count is zero.
    pub(super) fn coordinates(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        mut index: KernelValue<'c, 't>,
        dimensions: &[usize],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let mut coordinates = Vec::with_capacity(dimensions.len());
        for &extent in dimensions.iter().rev() {
            let divisor = self.index(block, extent.max(1))?;
            coordinates.push(append(block, arith::remui(index, divisor, self.location)?)?);
            index = append(block, arith::divui(index, divisor, self.location)?)?;
        }
        coordinates.reverse();
        Ok(coordinates)
    }

    /// Converts logical coordinates into a flat physical element index.
    pub(super) fn flat_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        coordinates: &[KernelValue<'c, 't>],
        dimensions: &[usize],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let mut index = self.index(block, 0)?;
        for (&coordinate, &extent) in coordinates.iter().zip(dimensions) {
            let scale = self.index(block, extent)?;
            let scaled = append(block, arith::muli(index, scale, self.location)?)?;
            index = append(block, arith::addi(scaled, coordinate, self.location)?)?;
        }
        Ok(index)
    }

    /// Converts the output coordinate along the varying axis of an iota to the output element type.
    fn iota(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        coordinate: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer_type = self.context.signless_integer_type(64);
        let value = append(block, arith::index_cast(coordinate, integer_type, self.location)?)?;
        Ok(match data_type {
            DataType::F32 | DataType::F64 => {
                append(block, arith::sitofp(value, element_type(self.context, data_type)?, self.location)?)?
            }
            DataType::I64 | DataType::U64 => value,
            DataType::I32 | DataType::U32 => {
                append(block, arith::trunci(value, element_type(self.context, data_type)?, self.location)?)?
            }
            _ => return Err(unsupported(operation, "iota requires a supported numeric element type")),
        })
    }

    /// Loads the input element that a broadcast copies to the output element at `coordinates`. Unit input axes always
    /// read their only element, so they stretch to any output extent.
    fn broadcast(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        output_axes: &[usize],
        coordinates: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let input_shape = shape(&input.r#type)?;
        let source_coordinates = output_axes
            .iter()
            .enumerate()
            .map(
                |(axis, &output_axis)| {
                    if input_shape[axis] == 1 { self.index(block, 0) } else { Ok(coordinates[output_axis]) }
                },
            )
            .collect::<Result<Vec<_>, _>>()?;
        let source = self.flat_index(block, &source_coordinates, &input_shape)?;
        self.load(block, input, source)
    }

    /// Emits an exact scalar encoding, including NaN payloads and signed zeros.
    pub(super) fn literal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        bits: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let width = match data_type {
            DataType::Boolean => 1,
            DataType::U8 | DataType::F8E4M3FN | DataType::F8E8M0FNU => 8,
            DataType::F16 | DataType::BF16 => 16,
            DataType::F32 | DataType::I32 | DataType::U32 => 32,
            _ => 64,
        };
        let integer = append(
            block,
            arith::constant(
                self.context.integer_attribute(self.context.signless_integer_type(width), bits as i64),
                self.location,
            )?,
        )?;
        if is_float(data_type) {
            append(block, arith::bitcast(integer, element_type(self.context, data_type)?, self.location)?)
        } else {
            Ok(integer)
        }
    }

    /// Accumulates a static Cartesian contraction in a runtime SCF loop with a scalar carried value.
    fn accumulate(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        count: usize,
        data_type: DataType,
        identity: u64,
        function: impl FnOnce(
            &Self,
            &mut DetachedBlock<'c, 't>,
            KernelValue<'c, 't>,
            KernelValue<'c, 't>,
        ) -> Result<KernelValue<'c, 't>, Error>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let identity = self.literal(block, data_type, identity)?;
        if count == 0 {
            return Ok(identity);
        }

        let lower = self.index(block, 0)?;
        let upper = self.index(block, count)?;
        let step = self.index(block, 1)?;
        let mut body = self.context.block(&[
            (self.context.index_type().as_ref(), self.location),
            (element_type(self.context, data_type)?, self.location),
        ]);
        let index = body.argument(0)?.as_ref();
        let accumulator = body.argument(1)?.as_ref();
        let result = function(self, &mut body, index, accumulator)?;
        body.append_operation(scf::r#yield(&[result], self.location)?)?;
        append(block, scf::r#for(lower, upper, step, &[identity], false, body.try_into()?, self.location)?)
    }

    /// Scans exactly the logical extent of the reduced axis in increasing index order. Carrying both the largest
    /// element and its index avoids rereading the winning element. Type inference has established a non-empty axis
    /// whose last index fits the I32 result.
    fn argmax(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        shape: &[usize],
        mut coordinates: Vec<KernelValue<'c, 't>>,
        axis: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let lower = self.index(block, 0)?;
        let upper = self.index(block, shape[axis])?;
        let step = self.index(block, 1)?;
        let initial = self.literal(block, DataType::F32, u64::from(f32::NEG_INFINITY.to_bits()))?;
        let index_type = self.context.index_type().as_ref();
        let mut body = self.context.block(&[
            (index_type, location),
            (self.context.float32_type().as_ref(), location),
            (index_type, location),
        ]);
        let index = body.argument(0)?.as_ref();
        let maximum = body.argument(1)?.as_ref();
        let position = body.argument(2)?.as_ref();
        coordinates.insert(axis, index);
        let source = self.flat_index(&mut body, &coordinates, shape)?;
        let candidate = self.load(&mut body, input, source)?;

        // A NaN wins against every number and then remains selected. Strict comparison preserves the first of
        // equal maxima, including opposite signed zeros and rows containing only negative infinity.
        let ordered = append(
            &mut body,
            arith::cmpf(maximum, maximum, arith::FloatingPointComparisonPredicate::Ordered, location)?,
        )?;
        let greater = append(
            &mut body,
            arith::cmpf(candidate, maximum, arith::FloatingPointComparisonPredicate::UnorderedOrGreaterThan, location)?,
        )?;
        let replace = append(&mut body, arith::andi(ordered, greater, location)?)?;
        let value = append(&mut body, arith::select(replace, candidate, maximum, location)?)?;
        let selected = append(&mut body, arith::select(replace, index, position, location)?)?;
        body.append_operation(scf::r#yield(&[value, selected], location)?)?;
        let result = block.append_operation(scf::r#for(
            lower,
            upper,
            step,
            &[initial, lower],
            false,
            body.try_into()?,
            location,
        )?)?;
        append(block, arith::index_cast(result.result(1)?.as_ref(), self.context.signless_integer_type(32), location)?)
    }

    /// Adds values using the admitted scalar element type.
    pub(super) fn add(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if is_float(data_type) {
            append(block, arith::addf(left, right, self.location)?)
        } else {
            append(block, arith::addi(left, right, self.location)?)
        }
    }

    /// Broadcasts each input to the result shape and applies the scalar operation at one row-major index.
    fn pointwise(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Buffer<'c, 't>],
        output: &ArrayType,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let data_type = output.data_type();
        let coordinates = self.coordinates(block, index, &shape(output)?)?;
        let values = inputs
            .iter()
            .map(|input| {
                let offset = output
                    .rank()
                    .checked_sub(input.r#type.rank())
                    .ok_or_else(|| unsupported(operation, "operand rank exceeds the pointwise result rank"))?;
                let axes = (offset..output.rank()).collect::<Vec<_>>();
                self.broadcast(block, input, &axes, &coordinates)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let location = self.location;
        Ok(match operation {
            ArrayOperation::Max(_) => append(block, arith::maximumf(values[0], values[1], location)?)?,
            ArrayOperation::Rsqrt(_) => append(block, math::rsqrt(values[0], location)?)?,
            ArrayOperation::Exp(_) => append(block, math::exp(values[0], location)?)?,
            ArrayOperation::ConvertElementType(_) => {
                let source = inputs[0].r#type.data_type();
                let source_width = source.bit_width();
                let target_width = data_type.bit_width();
                let target_type = element_type(self.context, data_type)?;
                if source == data_type || (source.is_integer() && source_width == target_width) {
                    values[0]
                } else if source.is_integer() {
                    // Integer narrowing keeps the low bits. Widening follows the source's signedness, including when
                    // an index changes signedness on its way from a loop counter to an unsigned tile coordinate.
                    if source_width > target_width {
                        append(block, arith::trunci(values[0], target_type, location)?)?
                    } else if source.is_signed() {
                        append(block, arith::extsi(values[0], target_type, location)?)?
                    } else {
                        append(block, arith::extui(values[0], target_type, location)?)?
                    }
                } else if source_width < target_width {
                    append(block, arith::extf(values[0], target_type, location)?)?
                } else if source_width > target_width {
                    append(block, arith::truncf(values[0], target_type, location)?)?
                } else {
                    // F16 and BF16 share a storage width but have different exponent and significand ranges.
                    let widened = append(block, arith::extf(values[0], self.context.float32_type(), location)?)?;
                    append(block, arith::truncf(widened, target_type, location)?)?
                }
            }
            ArrayOperation::Add(_) => self.add(block, data_type, values[0], values[1])?,
            ArrayOperation::Sub(_) if is_float(data_type) => {
                append(block, arith::subf(values[0], values[1], location)?)?
            }
            ArrayOperation::Sub(_) => append(block, arith::subi(values[0], values[1], location)?)?,
            ArrayOperation::Mul(_) if is_float(data_type) => {
                append(block, arith::mulf(values[0], values[1], location)?)?
            }
            ArrayOperation::Mul(_) => append(block, arith::muli(values[0], values[1], location)?)?,
            ArrayOperation::Div(_) if is_float(data_type) => {
                append(block, arith::divf(values[0], values[1], location)?)?
            }
            ArrayOperation::Neg(_) if is_float(data_type) => append(block, arith::negf(values[0], location)?)?,
            ArrayOperation::Neg(_) => {
                let zero = self.literal(block, data_type, 0)?;
                append(block, arith::subi(zero, values[0], location)?)?
            }
            ArrayOperation::And(_) => append(block, arith::andi(values[0], values[1], location)?)?,
            ArrayOperation::Or(_) => append(block, arith::ori(values[0], values[1], location)?)?,
            ArrayOperation::Xor(_) => append(block, arith::xori(values[0], values[1], location)?)?,
            ArrayOperation::Not(_) => {
                let ones = self.literal(block, data_type, u64::MAX)?;
                append(block, arith::xori(values[0], ones, location)?)?
            }
            ArrayOperation::Select(_) => append(block, arith::select(values[0], values[1], values[2], location)?)?,
            ArrayOperation::StopGradient(_) => values[0],
            ArrayOperation::Compare(compare) => {
                let direction = compare.direction();
                if is_float(inputs[0].r#type.data_type()) {
                    let predicate = match direction {
                        ComparisonDirection::Equal => arith::FloatingPointComparisonPredicate::Equal,
                        ComparisonDirection::NotEqual => arith::FloatingPointComparisonPredicate::NotEqual,
                        ComparisonDirection::LessThan => arith::FloatingPointComparisonPredicate::LessThan,
                        ComparisonDirection::LessThanOrEqual => {
                            arith::FloatingPointComparisonPredicate::LessThanOrEqual
                        }
                        ComparisonDirection::GreaterThan => arith::FloatingPointComparisonPredicate::GreaterThan,
                        ComparisonDirection::GreaterThanOrEqual => {
                            arith::FloatingPointComparisonPredicate::GreaterThanOrEqual
                        }
                    };
                    append(block, arith::cmpf(values[0], values[1], predicate, location)?)?
                } else {
                    let unsigned =
                        matches!(inputs[0].r#type.data_type(), DataType::U32 | DataType::U64 | DataType::Boolean);
                    let predicate = match (direction, unsigned) {
                        (ComparisonDirection::Equal, _) => arith::IntegerComparisonPredicate::Equal,
                        (ComparisonDirection::NotEqual, _) => arith::IntegerComparisonPredicate::NotEqual,
                        (ComparisonDirection::LessThan, false) => arith::IntegerComparisonPredicate::SignedLessThan,
                        (ComparisonDirection::LessThanOrEqual, false) => {
                            arith::IntegerComparisonPredicate::SignedLessThanOrEqual
                        }
                        (ComparisonDirection::GreaterThan, false) => {
                            arith::IntegerComparisonPredicate::SignedGreaterThan
                        }
                        (ComparisonDirection::GreaterThanOrEqual, false) => {
                            arith::IntegerComparisonPredicate::SignedGreaterThanOrEqual
                        }
                        (ComparisonDirection::LessThan, true) => arith::IntegerComparisonPredicate::UnsignedLessThan,
                        (ComparisonDirection::LessThanOrEqual, true) => {
                            arith::IntegerComparisonPredicate::UnsignedLessThanOrEqual
                        }
                        (ComparisonDirection::GreaterThan, true) => {
                            arith::IntegerComparisonPredicate::UnsignedGreaterThan
                        }
                        (ComparisonDirection::GreaterThanOrEqual, true) => {
                            arith::IntegerComparisonPredicate::UnsignedGreaterThanOrEqual
                        }
                    };
                    append(block, arith::cmpi(values[0], values[1], predicate, location)?)?
                }
            }
            _ => return Err(unsupported(operation, "operation has no baseline scalar implementation")),
        })
    }
}

/// Identifies scalar floating-point types admitted by the baseline.
fn is_float(data_type: DataType) -> bool {
    matches!(data_type, DataType::F16 | DataType::BF16 | DataType::F32 | DataType::F64)
}

/// Zero-extends the little-endian logical bytes of one element, which every admitted data type keeps within 8 bytes.
fn element_bits(bytes: &[u8]) -> u64 {
    let mut encoding = [0u8; 8];
    encoding[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(encoding)
}

/// Returns the exact encoding of one at the admitted scalar type.
fn one_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::F32 => 1.0f32.to_bits().into(),
        DataType::F64 => 1.0f64.to_bits(),
        _ => 1,
    }
}

/// Reports an unsupported semantic contract without discarding operation metadata.
fn unsupported(operation: &ArrayOperation<Array>, reason: &str) -> Error {
    Error::Unsupported { operation: operation.name(), reason: reason.to_owned() }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArgMaxOperation, ArrayIrOperation, BroadcastLikeOperation, BroadcastOperation, ConstantOperation,
        Context, ConvertElementTypeOperation, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotOperation,
        ExpOperation, FillLikeOperation, IotaLikeOperation, IotaOperation, MaxOperation, ReduceOperation,
        ReferenceRead, ReferenceWrite, RsqrtOperation, SaturatingSubOperation, SelectOperation, Tolerance,
        TransposeOperation, f16,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelDefinition, KernelParameter,
        KernelParameterAccess, KernelSchedule,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context as MlirContext, Module, WalkOrder, WalkResult};

    use crate::kernels::gpu::lowering::tests::producer;
    use crate::kernels::gpu::{Compiler, Options, Target};

    use super::*;

    /// Traces an array operation that consumes only the first `used` inputs. Reading all inputs keeps the kernel
    /// parameters and reads identical when comparing operations with different numbers of inputs.
    fn definition(operation: ArrayOperation<Array>, input_types: Vec<ArrayType>, used: usize) -> KernelDefinition {
        let output_type = operation.infer_output_types(&input_types[..used], &[]).unwrap().remove(0);
        let mut parameters = input_types
            .into_iter()
            .map(|r#type| KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        parameters.push(KernelParameter::whole_array(output_type, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let input_count = references.len() - 1;
            let inputs = references[..input_count].iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let value = references[input_count]
                .context()
                .bind(ArrayIrOperation::Array(operation), vec![], &inputs[..used])?
                .remove(0);
            references[input_count].write(&value)
        })
        .unwrap()
    }

    /// Lowers one traced array operation and verifies the resulting GPU module.
    fn lowered_module<'c, 't>(
        context: &'c MlirContext<'t>,
        operation: ArrayOperation<Array>,
        input_types: Vec<ArrayType>,
        used: usize,
    ) -> Module<'c, 't> {
        let definition = definition(operation, input_types, used);
        let kernel = definition.verify().unwrap();
        let module = Compiler
            .module(context, &kernel, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert!(module.verify().unwrap());
        module
    }

    /// Returns the operation names in walk order, the integer literal that each `arith.bitcast` reinterprets, and
    /// the values of all 8-bit integer literals, which hold byte elements without a bitcast.
    fn lowered(
        operation: ArrayOperation<Array>,
        input_types: Vec<ArrayType>,
        used: usize,
    ) -> (Vec<String>, Vec<i64>, Vec<i64>) {
        let context = MlirContext::new();
        let module = lowered_module(&context, operation, input_types, used);

        let mut names = Vec::new();
        let mut bitcasts = Vec::new();
        let mut bytes = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name().to_string();
            if name == "arith.constant"
                && operation.result(0).unwrap().r#type().unwrap() == context.signless_integer_type(8).as_ref()
            {
                bytes.push(operation.integer_attribute("value").unwrap().signless_value());
            } else if name == "arith.bitcast" {
                let input = producer(operation.operand_value(0).unwrap());
                bitcasts.push(input.integer_attribute("value").unwrap().signless_value());
            }
            names.push(name);
            WalkResult::Advance
        });
        (names, bitcasts, bytes)
    }

    /// Records scalar arithmetic and conversions in the lowered GPU module.
    fn lowered_arithmetic(operation: ArrayOperation<Array>, input_types: Vec<ArrayType>) -> Vec<String> {
        let used = input_types.len();
        lowered(operation, input_types, used)
            .0
            .into_iter()
            .filter(|name| {
                matches!(
                    name.as_str(),
                    "arith.addf"
                        | "arith.mulf"
                        | "arith.maximumf"
                        | "math.rsqrt"
                        | "math.exp"
                        | "arith.extf"
                        | "arith.truncf"
                        | "arith.extsi"
                        | "arith.extui"
                        | "arith.trunci"
                )
            })
            .collect()
    }

    #[test]
    fn test_validate() {
        let operation =
            ArrayOperation::Dot(DotOperation::new(DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0])));
        let inputs = [ArrayType::new_static(DataType::F32, [2, 3, 4]), ArrayType::new_static(DataType::F32, [2, 4, 5])];
        assert!(validate(&operation, &inputs, &ArrayType::new_static(DataType::F32, [2, 3, 5])).is_ok());

        let reduction = ArrayOperation::Reduce(ReduceOperation::new(vec![0, 2], ReductionKind::Sum));
        assert!(validate(&reduction, &inputs[..1], &ArrayType::new_static(DataType::F32, [3])).is_ok());
    }

    #[test]
    fn test_validate_mixed_element_types() {
        let operation = ArrayOperation::Add(AddOperation::new());
        assert!(matches!(
            validate(
                &operation,
                &[ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F64)],
                &ArrayType::scalar(DataType::F64),
            ),
            Err(Error::Unsupported { operation: "add", reason })
                if reason == "arithmetic operand element types must agree",
        ));
    }

    #[test]
    fn test_validate_saturating_sub() {
        let operation = ArrayOperation::SaturatingSub(SaturatingSubOperation::new());
        let r#type = ArrayType::scalar(DataType::I32);
        assert!(matches!(
            validate(&operation, &[r#type.clone(), r#type.clone()], &r#type),
            Err(Error::Unsupported { operation: "saturating_sub", reason })
                if reason == "integer saturation has no baseline scalar implementation",
        ));
    }

    #[test]
    fn test_validate_like_operations_ignore_exemplar_element_types() {
        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        let iota = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::I64).unwrap());
        assert!(
            validate(&iota, std::slice::from_ref(&exemplar), &ArrayType::new_static(DataType::I64, [2, 3])).is_ok()
        );

        let broadcast = ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1]));
        let inputs = [ArrayType::new_static(DataType::I32, [3]), exemplar];
        assert!(validate(&broadcast, &inputs, &ArrayType::new_static(DataType::I32, [2, 3])).is_ok());

        let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(7u8).unwrap()).unwrap());
        let r#type = ArrayType::new_static(DataType::U8, [2, 3]);
        assert!(validate(&fill, std::slice::from_ref(&r#type), &r#type).is_ok());
    }

    #[test]
    fn test_validate_iota_like_half_precision() {
        // Iota values are converted numerically, so half-precision outputs are rejected even though the exemplar's
        // element type does not matter.
        let operation = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::F16).unwrap());
        assert!(matches!(
            validate(
                &operation,
                &[ArrayType::new_static(DataType::F32, [2, 3])],
                &ArrayType::new_static(DataType::F16, [2, 3]),
            ),
            Err(Error::Unsupported { operation: "iota_like", reason })
                if reason == "half-precision storage supports only bit-preserving operations, numeric conversion and \
                              BF16 dots with F32 accumulation",
        ));
    }

    #[test]
    fn test_validate_dot_precision() {
        // Keep the ordinary F32 path restricted to its established default precision and implicit accumulation.
        let inputs = [ArrayType::new_static(DataType::F32, [2, 2]), ArrayType::new_static(DataType::F32, [2, 2])];
        let output = ArrayType::new_static(DataType::F32, [2, 2]);
        assert!(validate(&ArrayOperation::Dot(DotOperation::matmul()), &inputs, &output).is_ok());
        for operation in [
            DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32),
            DotOperation::matmul().with_precision(DotAlgorithmPreset::F32_F32_F32),
            DotOperation::matmul().with_precision(DotInputPrecision::Highest),
            DotOperation::matmul().with_accumulation_type(DataType::F32),
        ] {
            assert!(matches!(
                validate(&ArrayOperation::Dot(operation), &inputs, &output),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "operation or its metadata has no baseline scalar implementation",
            ));
        }
    }

    #[test]
    fn test_validate_bf16_dot() {
        let inputs =
            [ArrayType::new_static(DataType::BF16, [4, 128]), ArrayType::new_static(DataType::BF16, [128, 16])];
        let output = ArrayType::new_static(DataType::F32, [4, 16]);
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        assert!(validate(&ArrayOperation::Dot(dot.clone()), &inputs, &output).is_ok());
        assert!(matches!(
            validate(&ArrayOperation::Dot(dot.with_precision(DotInputPrecision::Highest)), &inputs, &output),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "operation or its metadata has no baseline scalar implementation",
        ));

        let narrow = ArrayType::new_static(DataType::BF16, [4, 16]);
        assert!(matches!(
            validate(&ArrayOperation::Dot(DotOperation::matmul()), &inputs, &narrow),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "half-precision storage supports only bit-preserving operations, numeric conversion and \
                              BF16 dots with F32 accumulation",
        ));
    }

    #[test]
    fn test_validate_argmax() {
        let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(1, DataType::I32));
        for (rows, columns) in [(0, 3), (2, 3), (1, 1)] {
            let input = ArrayType::new_static(DataType::F32, [rows, columns]);
            assert!(validate(&operation, &[input], &ArrayType::new_static(DataType::I32, [rows])).is_ok());
        }

        for (shape, message) in [
            (vec![3], "`argmax` axis 1 is out of bounds for rank 1"),
            (vec![2, 0], "`argmax` requires a non-empty axis but axis 1 has extent `0`"),
            (
                vec![1, i32::MAX as usize + 2],
                "`argmax` index data type `i32` cannot represent index 2147483648 of axis 1",
            ),
        ] {
            let input = ArrayType::new_static(DataType::F32, shape);
            let error = validate(&operation, &[input], &ArrayType::new_static(DataType::I32, [2])).unwrap_err();
            assert!(matches!(error, Error::Type(_)));
            assert_eq!(error.to_string(), message);
        }

        for (input, result) in [(DataType::I32, DataType::I32), (DataType::F32, DataType::I64)] {
            let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(0, result));
            assert!(matches!(
                validate(&operation, &[ArrayType::new_static(input, [3])], &ArrayType::scalar(result)),
                Err(Error::Unsupported { operation: "argmax", reason })
                    if reason == "operation or its metadata has no baseline scalar implementation",
            ));
        }
    }

    #[test]
    fn test_validate_unsupported_reduction() {
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Mean));
        assert!(matches!(
            validate(&operation, &[ArrayType::new_static(DataType::F32, [2])], &ArrayType::scalar(DataType::F32)),
            Err(Error::Unsupported { operation: "reduce", reason })
                if reason == "kind `mean` or the reduction's metadata has no baseline scalar implementation",
        ));

        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::LogSumExp));
        assert!(matches!(
            validate(&operation, &[ArrayType::new_static(DataType::F32, [2])], &ArrayType::scalar(DataType::F32)),
            Err(Error::Unsupported { operation: "reduce", reason })
                if reason == "kind `log_sum_exp` or the reduction's metadata has no baseline scalar implementation",
        ));
    }

    #[test]
    fn test_validate_inconsistent_result() {
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum));
        assert!(matches!(
            validate(
                &operation,
                &[ArrayType::new_static(DataType::F32, [2])],
                &ArrayType::new_static(DataType::F32, [1]),
            ),
            Err(Error::Unsupported { operation: "reduce", reason })
                if reason == "result type differs from canonical array inference",
        ));
    }

    #[test]
    fn test_validate_invalid_axis() {
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum));
        let error =
            validate(&operation, &[ArrayType::new_static(DataType::F32, [2])], &ArrayType::scalar(DataType::F32))
                .unwrap_err();
        assert!(matches!(error, Error::Type(_)));
        assert_eq!(error.to_string(), "`reduce` axis 1 is out of bounds for rank 1");
    }

    #[test]
    fn test_lowering_array() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Add(AddOperation::new()),
                vec![ArrayType::new_static(DataType::F32, [2, 1]), ArrayType::new_static(DataType::F32, [1, 3])],
            ),
            vec!["arith.addf"],
        );
    }

    #[test]
    fn test_lowering_array_constant() {
        // Repeated NaNs need only one literal. Comparing floating-point values would miss this case.
        let repeated = Array::vector(vec![f32::from_bits(0x7fc0_0001); 128]).unwrap();
        let (_, bits, _) = lowered(ArrayOperation::Constant(ConstantOperation::new(repeated)), vec![], 0);
        assert_eq!(bits, [0x7fc0_0001]);

        // Opposite signed zeros must remain separate. Every nonuniform element is stored once without a search.
        let zeros = Array::vector(vec![0.0f32, -0.0]).unwrap();
        let (names, bits, _) = lowered(ArrayOperation::Constant(ConstantOperation::new(zeros)), vec![], 0);
        assert_eq!(bits, [0, i64::from(i32::MIN)]);
        assert_eq!(names.iter().filter(|name| *name == "arith.select").count(), 0);

        let halves = Array::vector(vec![f16::ONE, f16::from_f32(-2.0)]).unwrap();
        let (_, bits, _) = lowered(ArrayOperation::Constant(ConstantOperation::new(halves)), vec![], 0);
        assert_eq!(bits, [0x3c00, i64::from(0xc000u16 as i16)]);

        let values = Array::vector(vec![7u8, 200, 3]).unwrap();
        let (_, _, bytes) = lowered(ArrayOperation::Constant(ConstantOperation::new(values)), vec![], 0);
        assert_eq!(bytes, [7, i64::from(200u8 as i8), 3]);
    }

    #[test]
    fn test_lowering_array_fill_like() {
        // Literals are emitted as integer bits and reinterpreted, which preserves signs and NaN payloads exactly. The
        // leading zero is the fallback of the exemplar's read, which the fill never consumes.
        let fill = |value: Array, r#type: ArrayType| {
            lowered(ArrayOperation::FillLike(FillLikeOperation::new(value).unwrap()), vec![r#type], 1).1
        };
        assert_eq!(
            fill(Array::scalar(2.5f32).unwrap(), ArrayType::new_static(DataType::F32, [2, 3])),
            vec![0, i64::from(2.5f32.to_bits() as i32)],
        );
        assert_eq!(
            fill(Array::scalar(f32::from_bits(0xffc0_0001)).unwrap(), ArrayType::new_static(DataType::F32, [3])),
            vec![0, i64::from(0xffc0_0001u32 as i32)],
        );
        assert_eq!(
            fill(Array::scalar(-2.5f64).unwrap(), ArrayType::new_static(DataType::F64, [2])),
            vec![0, (-2.5f64).to_bits() as i64],
        );
    }

    #[test]
    fn test_lowering_array_iota_like() {
        // The lowering never loads the exemplar, so the kernel matches one that reads the same input but binds an iota.
        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        for data_type in [DataType::I32, DataType::F32, DataType::U64] {
            let output = ArrayType::new_static(data_type, [2, 3]);
            assert_eq!(
                lowered(
                    ArrayOperation::IotaLike(IotaLikeOperation::new(1, data_type).unwrap()),
                    vec![exemplar.clone()],
                    1,
                ),
                lowered(ArrayOperation::Iota(IotaOperation::new(output, 1).unwrap()), vec![exemplar.clone()], 0),
            );
        }
    }

    #[test]
    fn test_lowering_array_broadcast_like() {
        // Both kernels read the exemplar, and the lowering of a broadcast like it never loads the exemplar, so the two
        // kernels must match. The second case also stretches a unit axis and uses an exemplar of another element type.
        for (value, exemplar, output_axes) in [
            (ArrayType::new_static(DataType::F32, [3]), ArrayType::new_static(DataType::F32, [2, 3]), vec![1]),
            (ArrayType::new_static(DataType::I32, [1, 3]), ArrayType::new_static(DataType::F16, [2, 3]), vec![0, 1]),
        ] {
            let output = ArrayType::new_static(value.data_type(), [2, 3]);
            let inputs = vec![value, exemplar];
            assert_eq!(
                lowered(
                    ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(output_axes.clone())),
                    inputs.clone(),
                    2,
                ),
                lowered(ArrayOperation::Broadcast(BroadcastOperation::new(output, output_axes)), inputs, 1),
            );
        }
    }

    #[test]
    fn test_lowering_array_reduce() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0, 2], ReductionKind::Sum)),
                vec![ArrayType::new_static(DataType::F32, [2, 3, 4])],
            ),
            vec!["arith.addf"],
        );
    }

    #[test]
    fn test_lowering_array_reduce_max() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Max)),
                vec![ArrayType::new_static(DataType::F32, [2, 3])],
            ),
            vec!["arith.maximumf"],
        );
    }

    #[test]
    fn test_lowering_array_reduce_identity() {
        // An empty axis list copies bits. Adding zero would change negative zeros and signaling NaNs.
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Reduce(ReduceOperation::new(vec![], ReductionKind::Sum)),
                vec![ArrayType::new_static(DataType::F32, [2])],
            ),
            Vec::<String>::new(),
        );
    }

    #[test]
    fn test_lowering_array_max() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Max(MaxOperation::new()),
                vec![ArrayType::new_static(DataType::F32, [4, 1]), ArrayType::scalar(DataType::F32)],
            ),
            vec!["arith.maximumf"],
        );
    }

    #[test]
    fn test_lowering_array_rsqrt() {
        let scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(
            lowered_arithmetic(ArrayOperation::Rsqrt(RsqrtOperation::new()), vec![scalar.clone()]),
            vec!["math.rsqrt"],
        );

        let operation = ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(Accuracy::Highest));
        assert!(matches!(
            validate(&operation, std::slice::from_ref(&scalar), &scalar),
            Err(Error::Unsupported { operation: "rsqrt", reason })
                if reason == "operation or its metadata has no baseline scalar implementation",
        ));
    }

    #[test]
    fn test_lowering_array_exp() {
        let input = ArrayType::new_static(DataType::F32, [2, 3]);
        let default = ArrayOperation::Exp(ExpOperation::new());
        let highest = ArrayOperation::Exp(ExpOperation::new().with_accuracy(Accuracy::Highest));
        assert_eq!(lowered_arithmetic(default, vec![input.clone()]), ["math.exp"]);
        assert_eq!(lowered_arithmetic(highest, vec![ArrayType::scalar(DataType::F64)]), ["math.exp"]);

        // Even the closest F32 representation of exp(1) misses this relative tolerance.
        let accuracy = Accuracy::Tolerance(Tolerance::new(0.0, 1e-8, 0).unwrap());
        let operation = ArrayOperation::Exp(ExpOperation::new().with_accuracy(accuracy));
        let definition = definition(operation, vec![input], 1);
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Compiler.admit(&kernel, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
            Err(KernelCompilationError::Unsupported { operation: "exp", requested, location: Some(location), .. })
                if requested == "cannot guarantee the requested exponential error tolerance"
                    && location.instruction().index() == 1,
        ));
    }

    #[test]
    fn test_lowering_array_convert_element_type() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F16, false)),
                vec![ArrayType::new_static(DataType::F32, [2, 3])],
            ),
            vec!["arith.truncf"],
        );
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, false)),
                vec![ArrayType::new_static(DataType::BF16, [2, 3])],
            ),
            vec!["arith.extf"],
        );
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::BF16, false)),
                vec![ArrayType::new_static(DataType::F16, [2, 3])],
            ),
            vec!["arith.extf", "arith.truncf"],
        );
    }

    #[test]
    fn test_lowering_array_convert_element_type_integers() {
        for (source, target, expected) in [
            (DataType::I64, DataType::U32, vec!["arith.trunci"]),
            (DataType::U64, DataType::I32, vec!["arith.trunci"]),
            (DataType::I32, DataType::U64, vec!["arith.extsi"]),
            (DataType::U32, DataType::I64, vec!["arith.extui"]),
            (DataType::I32, DataType::U32, vec![]),
        ] {
            assert_eq!(
                lowered_arithmetic(
                    ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false)),
                    vec![ArrayType::scalar(source)],
                ),
                expected,
            );
        }
    }

    #[test]
    fn test_lowering_array_dot() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Dot(DotOperation::new(DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]))),
                vec![ArrayType::new_static(DataType::F32, [2, 3, 4]), ArrayType::new_static(DataType::F32, [2, 4, 5])],
            ),
            vec!["arith.mulf", "arith.addf"],
        );
    }

    #[test]
    fn test_lowering_array_dot_bf16_inputs() {
        let context = MlirContext::new();
        let left = ArrayType::new_static(DataType::BF16, [2, 3]);
        let right = ArrayType::new_static(DataType::BF16, [3, 5]);
        let operation = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
        let module = lowered_module(&context, operation, vec![left, right], 2);

        // Distinct extents identify the row, contraction and column coordinates. Check the row-major address of
        // each widened load, including which coordinate varies fastest and the stride of the other coordinate.
        let mut addresses = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("arith.extf") {
                assert_eq!(operation.result(0).unwrap().r#type().unwrap(), context.float32_type().as_ref());
                let load = producer(operation.operand_value(0).unwrap());
                assert_eq!(load.name().as_str(), Ok("memref.load"));
                let index = producer(load.operand_value(1).unwrap());
                let scaled = producer(index.operand_value(0).unwrap());
                let row = producer(scaled.operand_value(0).unwrap()).operand_value(1).unwrap();
                let column = index.operand_value(1).unwrap();
                let stride = producer(scaled.operand_value(1).unwrap());
                let extents = [row, column].map(|coordinate| {
                    let remainder = producer(coordinate);
                    assert_eq!(remainder.name().as_str(), Ok("arith.remui"));
                    let extent = producer(remainder.operand_value(1).unwrap());
                    extent.integer_attribute("value").unwrap().signless_value()
                });
                addresses.push((extents, stride.integer_attribute("value").unwrap().signless_value()));
            }
            WalkResult::Advance
        });
        assert_eq!(addresses, [([2, 3], 3), ([3, 5], 5)]);
    }

    #[test]
    fn test_lowering_array_dot_add() {
        /// Accumulate a separately rounded contraction into an existing matrix.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] result: &mut Array,
        ) {
            let total = result.load();
            result.store(total + left.load().dot::<f32>(right.load()));
        }

        let context = MlirContext::new();
        let matrix = ArrayType::new_static(DataType::BF16, [4, 4]);
        let total = ArrayType::new_static(DataType::F32, [4, 4]);
        let definition = product::definition(&matrix, &matrix, &total).unwrap();
        let kernel = definition.verify().unwrap();
        let module = Compiler
            .module(&context, &kernel, &Target::new(12, 1).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert!(module.verify().unwrap());

        // Only the contraction has a loop-carried scalar. The final add consumes its result directly.
        let mut additions = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("arith.addf") {
                let right = producer(operation.operand_value(1).unwrap());
                additions.push(right.name().to_string());
                if right.name().as_str() == Ok("scf.for") {
                    let seed = producer(right.operand_value(3).unwrap());
                    let bits = producer(seed.operand_value(0).unwrap());
                    assert_eq!(bits.integer_attribute("value").unwrap().signless_value(), 0);
                }
            }
            WalkResult::Advance
        });
        assert_eq!(additions, ["arith.mulf", "scf.for"]);
    }

    #[test]
    fn test_lowering_array_select_bf16() {
        // The padding scalar is broadcast across the masked page without converting its BF16 representation.
        let mask = ArrayType::new_static(DataType::Boolean, [16, 128]);
        let page = ArrayType::new_static(DataType::BF16, [16, 128]);
        let scalar = ArrayType::scalar(DataType::BF16);
        let (names, bitcasts, _) = lowered(ArrayOperation::Select(SelectOperation::new()), vec![mask, page, scalar], 3);
        assert_eq!(names.iter().filter(|name| *name == "arith.select").count(), 1);
        assert_eq!(bitcasts, vec![0, 0]);
    }

    #[test]
    fn test_lowering_view_element() {
        // Transpose maps each output axis to its source. A broadcast with the inverse mapping must emit exactly
        // the same loads, including all three coordinates of this non-self-inverse permutation.
        let context = MlirContext::new();
        let input = ArrayType::new_static(DataType::BF16, [2, 3, 4]);
        let output = ArrayType::new_static(DataType::BF16, [4, 2, 3]);
        let transpose = ArrayOperation::Transpose(TransposeOperation::new([2, 0, 1]));
        let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(output, vec![1, 2, 0]));
        assert_eq!(
            lowered_module(&context, transpose, vec![input.clone()], 1).to_string(),
            lowered_module(&context, broadcast, vec![input], 1).to_string(),
        );
    }

    #[test]
    fn test_lowering_accumulate_empty_contraction() {
        // The reduced extent is zero even though the prefix product does not fit in a native index.
        let input = ArrayType::new_static(DataType::F32, [1 << 22, 1 << 22, 1 << 22, 0]);
        for (kind, identity) in [(ReductionKind::Sum, 0f32), (ReductionKind::Max, f32::NEG_INFINITY)] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0, 1, 2, 3], kind));
            let (names, bits, _) = lowered(operation, vec![input.clone()], 1);
            assert_eq!(bits.last().copied(), Some(i64::from(identity.to_bits() as i32)));
            assert!(!names.iter().any(|name| matches!(name.as_str(), "arith.addf" | "arith.maximumf")));
        }

        let dot = ArrayOperation::Dot(DotOperation::matmul());
        let inputs = vec![ArrayType::new_static(DataType::F32, [2, 0]), ArrayType::new_static(DataType::F32, [0, 3])];
        let (names, bits, _) = lowered(dot, inputs, 2);
        assert_eq!(bits.last().copied(), Some(0));
        assert!(!names.iter().any(|name| matches!(name.as_str(), "arith.mulf" | "arith.addf")));
    }

    #[test]
    fn test_lowering_argmax() {
        let context = MlirContext::new();
        for (shape, axis) in [([2, 3], 1), ([1, 2], 0), ([3, 2], 0)] {
            let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(axis, DataType::I32));
            let module = lowered_module(&context, operation, vec![ArrayType::new_static(DataType::F32, shape)], 1);
            let mut predicates = Vec::new();
            let mut selections = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().to_string().as_str() {
                    "arith.cmpf" => {
                        predicates.push(
                            operation.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap().signless_value(),
                        );
                    }
                    "arith.select" => {
                        selections.push((
                            operation.operand_value(0).unwrap(),
                            operation.result(0).unwrap().r#type().unwrap(),
                        ));
                    }
                    _ => {}
                }
                WalkResult::Advance
            });

            // Only an ordered incumbent can lose. Replace it for a NaN or a strict improvement, and use that
            // same predicate for both carried values so the index follows the selected maximum.
            assert_eq!(
                predicates,
                vec![
                    arith::FloatingPointComparisonPredicate::Ordered as i64,
                    arith::FloatingPointComparisonPredicate::UnorderedOrGreaterThan as i64,
                ],
            );
            assert_eq!(selections.len(), 2);
            assert_eq!(selections[0].0, selections[1].0);
            assert_eq!(selections[0].1, context.float32_type().as_ref());
            assert_eq!(selections[1].1, context.index_type().as_ref());
        }
    }

    #[test]
    fn test_checked_count() {
        let operation = ArrayOperation::Dot(DotOperation::matmul());
        assert_eq!(checked_count(&operation, &[]).unwrap(), 1);
        assert_eq!(checked_count(&operation, &[2, 3]).unwrap(), 6);
        assert_eq!(checked_count(&operation, &[0, 1 << 22, 1 << 22, 1 << 22]).unwrap(), 0);
        assert_eq!(checked_count(&operation, &[1 << 22, 1 << 22, 1 << 22, 0]).unwrap(), 0);

        // Check both an unrepresentable product and an unrepresentable extent in an otherwise empty array.
        for dimensions in [[i64::MAX as usize, 2], [0, usize::MAX]] {
            assert!(matches!(
                checked_count(&operation, &dimensions),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "array loop extent exceeds signed native index bounds",
            ));
        }
    }

    #[test]
    fn test_one_bits() {
        assert_eq!(one_bits(DataType::F32), u64::from(1.0f32.to_bits()));
        assert_eq!(one_bits(DataType::F64), 1.0f64.to_bits());
        assert_eq!(one_bits(DataType::I64), 1);
        assert_eq!(one_bits(DataType::Boolean), 1);
    }
}
