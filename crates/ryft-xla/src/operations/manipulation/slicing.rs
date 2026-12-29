use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ComparisonDirection, DYNAMIC_SLICE_OPERATION_NAME, DataType, Dimension, DimensionBounds, DimensionType,
    DynamicSliceBounds, DynamicSliceOperation, DynamicUpdateSliceOperation, ProgramError, Shape, SliceOperation,
    UpdateSliceOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::assertions::Assertion;
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError,
    PhysicalStoragePadding, ProgramLoweringOperation, Type, ValueRefExtension, dimension_extent_to_i32,
    lower_index_constant,
};

impl LowerableOperation for SliceOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Static limits slice the input directly. A dynamic limit keeps its bounded dynamic axis whole, so the input is
        // first exposed as its static physical allocation (i.e., each dynamic axis is widened to its physical bound),
        // sliced with that bound as the limit along each such axis, and the logical extents of the output's dynamic
        // axes are then restored from the same axes of the input. The elements beyond each logical extent are never
        // masked, because restoring the logical extents discards them again.
        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();

        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let static_limits = self.limits().iter().map(Dimension::value).collect::<Option<Vec<_>>>();
        if let Some(limits) = static_limits {
            let result = block.append_operation(stable_hlo::slice(
                input_values[0],
                self.start_indices(),
                &limits,
                self.strides(),
                location,
            )?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        let input_type = &input_types[0];
        let physical = input_type.lower_physical_storage(input_values[0], block, mlir_context, location)?;

        // Every dimension of the physical bound type is static, so each axis has a static limit.
        let limits = self
            .limits()
            .iter()
            .zip(input_type.physical_bound_type()?.shape().dimensions())
            .map(|(limit, physical_extent)| limit.value().or(physical_extent.value()).unwrap())
            .collect::<Vec<_>>();
        let result = block.append_operation(stable_hlo::slice(
            physical,
            self.start_indices(),
            &limits,
            self.strides(),
            location,
        )?)?;
        let result = result.result(0)?.as_ref();
        let sources = (0..input_type.rank()).map(|axis| (input_values[0], axis)).collect::<Vec<_>>();

        Ok(vec![output_types[0].restore_dynamic_dimensions(result, &sources, block, mlir_context, location)?])
    }
}

impl LowerableOperation for UpdateSliceOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 2, ProgramError);
        check_count!("input", input_types, 2, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let location = context.location();
        let block = &mut context.block();
        let starts = self
            .start_indices()
            .iter()
            .map(|index| lower_index_constant(*index, block, location))
            .collect::<Result<Vec<_>, _>>()?;
        lower_update_slice(context, input_values, input_types, &output_types[0], &starts)
    }
}

impl LowerableOperation for DynamicSliceOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, self.sizes().len() + 1, ProgramError);
        check_count!("input", input_types, self.sizes().len() + 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let starts = lower_slice_start_indices(
            input_values[0],
            &input_types[0],
            &input_values[1..],
            &input_types[1..],
            self.sizes(),
            self.allows_negative_indices(),
            block,
            mlir_context,
            location,
        )?;
        if let Some(sizes) = output_types[0].static_dimensions() {
            let result =
                block.append_operation(stable_hlo::dynamic_slice(input_values[0], &starts, &sizes, location)?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        // StableHLO requires static slice sizes. After clamping against the logical extents, slice the entire
        // allocation along each retained dynamic axis and restore its logical extent from the input.
        let physical = input_types[0].lower_physical_storage(input_values[0], block, mlir_context, location)?;
        let sizes = output_types[0].physical_bound_type()?.static_dimensions().unwrap();
        let result = block.append_operation(stable_hlo::dynamic_slice(physical, &starts, &sizes, location)?)?;
        let result = result.result(0)?.as_ref();
        let sources = (0..input_types[0].rank()).map(|axis| (input_values[0], axis)).collect::<Vec<_>>();

        Ok(vec![output_types[0].restore_dynamic_dimensions(result, &sources, block, mlir_context, location)?])
    }
}

impl LowerableOperation for DynamicSliceOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let effect_tokens = context.effect_tokens_mut();

        check_count!("input", input_types, input_values.len(), ProgramError);

        let Some((input, bounds)) = input_values.split_first() else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
        };

        let input_type = <&ArrayType>::try_from(&input_types[0])?;
        let [output_type] = output_types else {
            return Err(ProgramError::InvalidOutputCount { expected: 1, actual: output_types.len() }.into());
        };

        let output_type = <&ArrayType>::try_from(output_type)?;
        let rank = output_type.rank();
        if bounds.len() != 2 * rank {
            return Err(ProgramError::InvalidInputCount { expected: 1 + 2 * rank, actual: input_values.len() }.into());
        }

        let (starts, sizes) = bounds.split_at(rank);
        let mut starts = starts.to_vec();
        let start_types = &input_types[1..1 + rank];
        let size_types = &input_types[1 + rank..];
        let mut physical_sizes = Vec::with_capacity(rank);
        let mut physical_spans = Vec::with_capacity(rank);
        for axis in 0..rank {
            // An array start (e.g., one that differs across devices) is first converted to the signed `i64` carrier
            // of dimension starts. Unsigned starts saturate at the largest `i64` value, which is out of bounds for
            // every input, and a start whose value is unknown before it runs proves no window, so it is checked at
            // runtime.
            let unknown_start = DimensionType::new("start", DimensionBounds::unbounded());
            let mut unsigned_start = None;
            let start_type = match &start_types[axis] {
                Type::Array(array_start_type) => {
                    let start = starts[axis];
                    let signed_type = ArrayType::scalar(DataType::I64).lower(mlir_context, location)?;
                    starts[axis] = if !array_start_type.data_type().is_unsigned() {
                        let start = block
                            .append_operation(stable_hlo::convert(start, signed_type, location)?)?
                            .result(0)?
                            .as_ref();
                        if array_start_type.data_type() == DataType::I1 {
                            block.append_operation(stable_hlo::negate(start, location)?)?.result(0)?.as_ref()
                        } else {
                            start
                        }
                    } else {
                        let unsigned_scalar_type = ArrayType::scalar(DataType::U64);
                        let unsigned_type = unsigned_scalar_type.lower(mlir_context, location)?;
                        let start = block
                            .append_operation(stable_hlo::convert(start, unsigned_type, location)?)?
                            .result(0)?
                            .as_ref();
                        unsigned_start = Some(start);
                        let maximum = unsigned_scalar_type.lower_i64_splat(i64::MAX, block, location)?;
                        let start =
                            block.append_operation(stable_hlo::minimum(start, maximum, location)?)?.result(0)?.as_ref();
                        block.append_operation(stable_hlo::convert(start, signed_type, location)?)?.result(0)?.as_ref()
                    };
                    &unknown_start
                }
                start_type => <&DimensionType>::try_from(start_type)?,
            };

            let size_type = <&DimensionType>::try_from(&size_types[axis])?;

            // Clamping is relative to the logical span, not the larger physical allocation window.
            // Normalize once and reuse the same origin for validation and extraction.
            let zero_start = DimensionType::new("start", DimensionBounds::new(0, Some(1))?);
            let start_type = if self.bounds() == DynamicSliceBounds::Clamp {
                let zero = lower_index_constant(0, block, location)?;
                let one = lower_index_constant(1, block, location)?;
                let stride = lower_index_constant(self.strides()[axis], block, location)?;
                let difference =
                    block.append_operation(stable_hlo::subtract(sizes[axis], one, location)?)?.result(0)?.as_ref();
                let steps =
                    block.append_operation(stable_hlo::maximum(difference, zero, location)?)?.result(0)?.as_ref();
                let steps = block.append_operation(stable_hlo::multiply(steps, stride, location)?)?.result(0)?.as_ref();
                let occupied =
                    block.append_operation(stable_hlo::minimum(sizes[axis], one, location)?)?.result(0)?.as_ref();
                let span = block.append_operation(stable_hlo::add(steps, occupied, location)?)?.result(0)?.as_ref();
                let input_size = input.widen_dimension_to_i64(axis, block, location)?;
                let maximum_start =
                    block.append_operation(stable_hlo::subtract(input_size, span, location)?)?.result(0)?.as_ref();
                let maximum_start =
                    block.append_operation(stable_hlo::maximum(maximum_start, zero, location)?)?.result(0)?.as_ref();
                if matches!(start_types[axis], Type::Array(_)) {
                    // Unlike dimension starts, array starts can be negative, which clamping raises to zero.
                    starts[axis] =
                        block.append_operation(stable_hlo::maximum(starts[axis], zero, location)?)?.result(0)?.as_ref();
                }
                starts[axis] = block
                    .append_operation(stable_hlo::minimum(starts[axis], maximum_start, location)?)?
                    .result(0)?
                    .as_ref();
                &zero_start
            } else {
                start_type
            };

            let plan = DynamicSliceAxisPlan::new(
                axis,
                self.strides()[axis],
                &input_type.shape().dimensions()[axis],
                start_type,
                size_type,
            )?;
            if plan.needs_runtime_assertion {
                let input_size = input.widen_dimension_to_i64(axis, block, location)?;
                let size = sizes[axis];
                let stride = self.strides()[axis];

                // The host validates the window directly from the observed extent, start, and size.
                let zero = lower_index_constant(0, block, location)?;
                let predicate = ComparisonDirection::LessThan.lower_comparison(starts[axis], zero, block, location)?;

                // A checked unsigned start is reported with its `u64` value rather than the saturated `i64` value that
                // the slice uses, so that the diagnostic names the true limit. A clamped start is already in bounds.
                let start = match unsigned_start {
                    Some(start) if self.bounds() == DynamicSliceBounds::Checked => start,
                    _ => starts[axis],
                };

                Assertion::DynamicSlice { axis, stride }.lower(
                    predicate,
                    &[input_size, start, size],
                    effect_tokens,
                    block,
                    location,
                )?;
            }

            physical_sizes.push(plan.size);
            physical_spans.push(plan.span);
        }

        // Reserve enough trailing storage for the maximum window at every valid runtime start. Without this,
        // native `stablehlo.dynamic_slice` clamps a small valid runtime slice near the end to fit the larger bound
        // window. Only the requested logical size is exposed, so padded values never become observable elements.
        let padding_value = if input_type.data_type() == DataType::F8E8M0FNU { 1 } else { 0 };
        let (physical_input, padding) = if matches!(input_type.data_type(), DataType::F6E2M3FN | DataType::F6E3M2FN) {
            // XLA aborts on any `FP6` constant, including one that it folds, so the `FP6` padding value is converted
            // from an `f32` zero behind an optimization barrier.
            let zero = ArrayType::scalar(DataType::F32).lower_i64_splat(0, block, location)?;
            let zero =
                block.append_operation(stable_hlo::optimization_barrier(&[zero], location)?)?.result(0)?.as_ref();
            let padding_type = ArrayType::scalar(input_type.data_type()).lower(mlir_context, location)?;
            let padding =
                block.append_operation(stable_hlo::convert(zero, padding_type, location)?)?.result(0)?.as_ref();
            let physical_input = input_type.lower_padded_physical_storage(
                *input,
                PhysicalStoragePadding::Scalar(padding),
                block,
                mlir_context,
                location,
            )?;
            (physical_input, padding)
        } else {
            let physical_input = input_type.lower_padded_physical_storage(
                *input,
                PhysicalStoragePadding::Constant(padding_value as f64),
                block,
                mlir_context,
                location,
            )?;
            let padding = ArrayType::scalar(input_type.data_type()).lower_i64_splat(padding_value, block, location)?;
            (physical_input, padding)
        };

        let high_padding = physical_spans.iter().map(|span| *span as i64).collect::<Vec<_>>();
        let padded = block
            .append_operation(stable_hlo::pad(
                physical_input,
                padding,
                &vec![0; rank],
                &high_padding,
                &vec![0; rank],
                location,
            )?)?
            .result(0)?
            .as_ref();
        let slice =
            block.append_operation(stable_hlo::dynamic_slice(padded, &starts, physical_spans.as_slice(), location)?)?;
        let mut result = slice.result(0)?.as_ref();
        if self.strides().iter().any(|stride| *stride != 1) {
            let start_indices = vec![0; rank];
            let slice = block.append_operation(stable_hlo::slice(
                result,
                start_indices.as_slice(),
                physical_spans.as_slice(),
                self.strides(),
                location,
            )?)?;
            result = slice.result(0)?.as_ref();
        }

        let i32_scalar_type = mlir_context.tensor_type(mlir_context.signless_integer_type(32), &[], None, location)?;
        let mut refined_type = output_type
            .clone()
            .with_shape(Shape::new(physical_sizes.iter().copied().map(Dimension::Static).collect()));
        for (axis, dimension) in output_type.shape().dimensions().iter().cloned().enumerate() {
            if !matches!(dimension, Dimension::Dynamic(_)) {
                continue;
            }
            let size = block.append_operation(stable_hlo::convert(sizes[axis], i32_scalar_type, location)?)?;
            let size = size.result(0)?.as_ref();
            let mut dimensions = refined_type.shape().dimensions().to_vec();
            dimensions[axis] = dimension;
            refined_type = refined_type.with_shape(Shape::new(dimensions));
            let refined_tensor_type = refined_type.lower(mlir_context, location)?;
            let refined = block.append_operation(stable_hlo::set_dimension_size(
                result,
                size,
                refined_tensor_type,
                axis,
                location,
            )?)?;
            result = refined.result(0)?.as_ref();
        }

        Ok(vec![result])
    }
}

impl LowerableOperation for DynamicUpdateSliceOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("output", output_types, 1, ProgramError);
        check_count!("input", input_values, output_types[0].rank() + 2, ProgramError);
        check_count!("input", input_types, output_types[0].rank() + 2, ProgramError);

        let starts = lower_slice_start_indices(
            input_values[0],
            &input_types[0],
            &input_values[2..],
            &input_types[2..],
            input_types[1].shape().dimensions(),
            self.allows_negative_indices(),
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        lower_update_slice(context, input_values, input_types, &output_types[0], &starts)
    }
}

/// Physical lowering plan for one axis of a first-class dynamic shape slice.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct DynamicSliceAxisPlan {
    /// Maximum logical output size admitted by the size input's type.
    size: usize,

    /// Maximum physical input span needed to realize [`Self::size`] elements at the static stride.
    span: usize,

    /// Whether declared bounds leave some runtime combinations of input, start, and size that need a checked assertion.
    needs_runtime_assertion: bool,
}

impl DynamicSliceAxisPlan {
    /// Plans one axis of a first-class dynamic shape slice from its declared input, start, and size bounds.
    fn new(
        axis: usize,
        stride: usize,
        input_dimension: &Dimension,
        start_type: &DimensionType,
        size_type: &DimensionType,
    ) -> Result<Self, Error> {
        let Some(size_upper) = size_type.bounds().upper() else {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: DYNAMIC_SLICE_OPERATION_NAME.to_string(),
                reason: format!("`{DYNAMIC_SLICE_OPERATION_NAME}` size on axis {axis} needs a finite upper bound"),
            }));
        };

        let size = size_upper - 1;
        let span = if size == 0 {
            0
        } else {
            (size - 1).checked_mul(stride).and_then(|size| size.checked_add(1)).ok_or_else(|| {
                Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: DYNAMIC_SLICE_OPERATION_NAME.to_string(),
                    reason: format!("`{DYNAMIC_SLICE_OPERATION_NAME}` physical span overflows on axis {axis}"),
                })
            })?
        };

        let (input_minimum, input_physical_size) = match input_dimension {
            Dimension::Static(extent) => (*extent, *extent),
            Dimension::Dynamic(variable) => {
                let Some(upper) = variable.bounds().upper() else {
                    return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: DYNAMIC_SLICE_OPERATION_NAME.to_string(),
                        reason: format!(
                            "`{DYNAMIC_SLICE_OPERATION_NAME}` input on axis {axis} needs a finite upper bound"
                        ),
                    }));
                };
                (variable.bounds().lower(), upper - 1)
            }
        };

        let padded_size = input_physical_size.checked_add(span).ok_or_else(|| {
            Error::Lowering(LoweringError::UnsupportedOperation {
                operation: DYNAMIC_SLICE_OPERATION_NAME.to_string(),
                reason: format!("`{DYNAMIC_SLICE_OPERATION_NAME}` padded input size overflows on axis {axis}"),
            })
        })?;

        dimension_extent_to_i32(padded_size)?;

        let bounds_prove_runtime_in_bounds = start_type
            .bounds()
            .upper()
            .and_then(|upper| upper.checked_sub(1))
            .and_then(|start_maximum| start_maximum.checked_add(span))
            .is_some_and(|limit| limit <= input_minimum);

        Ok(Self { size, span, needs_runtime_assertion: !bounds_prove_runtime_in_bounds })
    }
}

/// Applies a slice update at constant or normalized runtime starts. Each dynamic update axis spans the corresponding
/// input axis, so exposing both physical allocations may write to padding. Restoring the input extents discards those
/// writes without a mask.
fn lower_update_slice<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_type: &ArrayType,
    starts: &[ValueRef<'b, 'c, 't>],
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let mlir_context = context.mlir_context();
    let location = context.location();
    let block = &mut context.block();

    let dynamic_update = input_types[1].shape().dimensions().iter().any(|dimension| dimension.value().is_none());
    let (input, update) = if dynamic_update {
        (
            input_types[0].lower_physical_storage(input_values[0], block, mlir_context, location)?,
            input_types[1].lower_physical_storage(input_values[1], block, mlir_context, location)?,
        )
    } else {
        (input_values[0], input_values[1])
    };

    let result = block.append_operation(stable_hlo::dynamic_update_slice(input, update, starts, location)?)?;
    let result = result.result(0)?.as_ref();
    if !dynamic_update {
        return Ok(vec![result]);
    }

    let sources = (0..input_types[0].rank()).map(|axis| (input_values[0], axis)).collect::<Vec<_>>();
    Ok(vec![output_type.restore_dynamic_dimensions(result, &sources, block, mlir_context, location)?])
}

/// Normalizes scalar starts against logical input dimensions before native allocation-based clamping.
/// A whole dynamic axis always starts at zero. For static windows, negative signed starts count from the end once when
/// `allow_negative_indices` is set. Unsigned indices are widened before clamping and converted to the common signed
/// `i64` carrier only once bounded.
#[allow(clippy::too_many_arguments)]
fn lower_slice_start_indices<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    starts: &[ValueRef<'b, 'c, 't>],
    start_types: &[ArrayType],
    sizes: &[Dimension],
    allow_negative_indices: bool,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("input", starts, input_type.rank(), ProgramError);
    check_count!("input", start_types, input_type.rank(), ProgramError);
    check_count!("input", sizes, input_type.rank(), ProgramError);

    // A signed start wraps only under the negative index policy, including the set bit of a signed one-bit start,
    // which is -1. Unsigned starts cannot be negative.
    let wraps = |start_type: &ArrayType| allow_negative_indices && !start_type.data_type().is_unsigned();

    // Native clamping already has the right bounds for static inputs and uniformly typed ordinary signed indices.
    // Keep that common path direct, wrapping negative starts in their own type when the static extents fit it.
    // Unsigned extremes, one-bit starts, mixed scalar types, and extents beyond the index type need normalization.
    if let Some(static_shape) = input_type.static_shape()
        && start_types.first().is_none_or(|first| {
            let data_type = first.data_type();
            let maximum_extent = match data_type {
                DataType::I8 => i64::from(i8::MAX),
                DataType::I16 => i64::from(i16::MAX),
                DataType::I32 => i64::from(i32::MAX),
                DataType::I64 => i64::MAX,
                _ => return false,
            };
            start_types.iter().all(|r#type| r#type.data_type() == data_type)
                && static_shape
                    .dimensions()
                    .iter()
                    .all(|&extent| i64::try_from(extent).is_ok_and(|extent| extent <= maximum_extent))
        })
    {
        if !allow_negative_indices {
            return Ok(starts.to_vec());
        }
        return starts
            .iter()
            .zip(start_types)
            .enumerate()
            .map(|(axis, (start, start_type))| {
                let scalar_type = ArrayType::scalar(start_type.data_type());
                let zero = scalar_type.lower_i64_splat(0, block, location)?;
                let extent = scalar_type.lower_i64_splat(static_shape[axis] as i64, block, location)?;
                let negative = block
                    .append_operation(stable_hlo::compare(
                        *start,
                        zero,
                        stable_hlo::ComparisonDirection::LessThan,
                        stable_hlo::ComparisonType::Signed,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();
                let wrapped = block.append_operation(stable_hlo::add(*start, extent, location)?)?.result(0)?.as_ref();
                Ok(block
                    .append_operation(stable_hlo::select(negative, wrapped, *start, location)?)?
                    .result(0)?
                    .as_ref())
            })
            .collect();
    }

    let signed_type = ArrayType::scalar(DataType::I64).lower(mlir_context, location)?;
    starts
        .iter()
        .zip(start_types)
        .zip(sizes)
        .enumerate()
        .map(|(axis, ((start, start_type), size))| {
            // Only a zero start can keep the entire dynamic axis, regardless of the supplied index.
            let Dimension::Static(size) = size else {
                return lower_index_constant(0, block, location);
            };

            let data_type = if start_type.data_type().is_unsigned() { DataType::U64 } else { DataType::I64 };
            let scalar_type = ArrayType::scalar(data_type);
            let tensor_type = scalar_type.lower(mlir_context, location)?;
            let mut start =
                block.append_operation(stable_hlo::convert(*start, tensor_type, location)?)?.result(0)?.as_ref();
            if start_type.data_type() == DataType::I1 {
                start = block.append_operation(stable_hlo::negate(start, location)?)?.result(0)?.as_ref();
            }
            let extent = input.widen_dimension_to_i64(axis, block, location)?;
            let zero = scalar_type.lower_i64_splat(0, block, location)?;
            if wraps(start_type) {
                // The start is a signed `i64` here, like the extent: `select(start < 0, start + extent, start)`.
                let negative = block
                    .append_operation(stable_hlo::compare(
                        start,
                        zero,
                        stable_hlo::ComparisonDirection::LessThan,
                        stable_hlo::ComparisonType::Signed,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();
                let wrapped = block.append_operation(stable_hlo::add(start, extent, location)?)?.result(0)?.as_ref();
                start = block
                    .append_operation(stable_hlo::select(negative, wrapped, start, location)?)?
                    .result(0)?
                    .as_ref();
            }
            let size = lower_index_constant(*size, block, location)?;
            let maximum = block.append_operation(stable_hlo::subtract(extent, size, location)?)?.result(0)?.as_ref();
            let maximum =
                block.append_operation(stable_hlo::convert(maximum, tensor_type, location)?)?.result(0)?.as_ref();
            let start = block.append_operation(stable_hlo::maximum(start, zero, location)?)?.result(0)?.as_ref();
            let start = block.append_operation(stable_hlo::minimum(start, maximum, location)?)?.result(0)?.as_ref();
            Ok(block.append_operation(stable_hlo::convert(start, signed_type, location)?)?.result(0)?.as_ref())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array as CoreArray, ArrayOperation, BatchAxis, ConstantOperation, Context, CotangentDestinationKind,
        DimensionConstant, DimensionFromScalar, DimensionFromScalarOperation, DimensionOperation, DimensionValue,
        DimensionVariable, Div, DynamicBroadcastOperation, DynamicSlice, DynamicSliceWithDimensions,
        DynamicUpdateSlice, Error as CoreError, FlatProgram, Linearization, Pad, Placeholder,
        ProgramBuilder as ArrayIrProgramBuilder, Reshape, Slice, StagingContext, TracingContext, Typed, TypedProgram,
        UpdateSlice, ValueProjection, batch,
    };
    use ryft_mlir::{Location, Type as MlirType};
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, test_matrix_type, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::sessions::tests::{
        domain_mesh, f32_vector, program_array, read_first_shard, replicated_scalar_type, replicated_vector_type,
    };
    use crate::tests::{
        execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::types::DataTypeExtension;
    use crate::{
        Array, ArrayConstant, ArrayTracer, CompilationOptions, Constant, LoweringOptions, ProgramLoweringExtension,
        Session, Value, stage,
    };

    use super::*;
    use crate::operations::manipulation::tests::execute_primal_and_pullback;

    /// Extracts the unsupported operation diagnostic produced by [`DynamicSliceAxisPlan::new`].
    fn unsupported_operation(error: Error) -> String {
        let Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }) = error else {
            panic!("expected an unsupported-operation error but received {error}");
        };
        reason
    }

    #[test]
    fn test_slice_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(test_matrix_type(2, 3));
        let output = builder.add_instruction(
            SliceOperation::new(vec![1, 1], vec![2, 3]).with_strides(vec![1, 1])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<1x2xf32> {
                    %0 = stablehlo.slice %arg0 [1:2, 1:3] : (tensor<2x3xf32>) -> tensor<1x2xf32>
                    return %0 : tensor<1x2xf32>
                  }
                }
            "#},
        );

        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[1f32, 2.0, 3.0, 4.0]));
        assert_eq!(input.slice(&[1], &[3], &[1])?.copy_to_host()?.elements::<f32>()?, vec![2.0, 3.0]);
        Ok(())
    }

    #[test]
    fn test_slice_operation_lower_dynamic_limit() -> Result<(), Error> {
        // A dynamic limit keeps its bounded dynamic axis whole. The lowering slices the physical allocation, whose
        // dynamic axis is widened to its bound, and then restores that axis's logical extent from the input.
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(5))?);
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(batch.clone()), Dimension::Static(4)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(
            SliceOperation::new(vec![0, 1], vec![Dimension::Dynamic(batch), Dimension::Static(4)])
                .with_strides(vec![1, 2])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<i32>) -> (tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %1 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x4xf32>
                    %2 = stablehlo.slice %1 [0:4, 1:4:2] : (tensor<4x4xf32>) -> tensor<4x2xf32>
                    %3 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %4 = stablehlo.set_dimension_size %2, %3, dim = 0 : (tensor<4x2xf32>, tensor<i32>) -> tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %5 = stablehlo.get_dimension_size %4, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                    return %4, %6 : tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_slice_operation_lower_pullbacks() -> Result<(), Error> {
        // The static slice pullback writes the cotangent into a zero array at the static offsets via the
        // statically indexed `update_slice`, which lowers to `stablehlo.dynamic_update_slice` with constant indices.
        // The structural zero destination is emitted as a `ZeroOperation` instruction in the pullback, which lowers
        // through the canonical zero path to a scalar constant broadcast to the array shape. The reverse path
        // stages the pullback over the primal operation family taking `[output_cotangents ++ residuals]`. This slice
        // pullback captures no residuals, so the pullback consumes only the single output cotangent.
        let render_pullback = |linearization: Linearization<Constant, Operation>| -> Result<String, Error> {
            linearization
                .pullback()?
                .into_program()
                .to_rendered_mlir("main", &LoweringOptions::new().without_pruning())
        };
        let primal = crate::trace_with_context(
            |_, x: ArrayTracer| x.slice(&[1], &[3], &[1]),
            ArrayType::new_static(DataType::F64, [4]),
        )?;
        let stablehlo = render_pullback(primal.into_flat_program().linearize()?)?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<4xf64> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.dynamic_update_slice %0, %arg0, %c : (tensor<4xf64>, tensor<2xf64>, tensor<i64>) -> tensor<4xf64>
                    return %1 : tensor<4xf64>
                  }
                }
            "#},
        );

        // The strided slice pullback pads the cotangent with a zero scalar using the inverse padding
        // (i.e., `low = start` and `interior = stride - 1`), which lowers to `stablehlo.pad`.
        let primal = crate::trace_with_context(
            |_, x: ArrayTracer| x.slice(&[1], &[6], &[2]),
            ArrayType::new_static(DataType::F64, [6]),
        )?;
        let stablehlo = render_pullback(primal.into_flat_program().linearize()?)?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3xf64>) -> tensor<6xf64> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.pad %arg0, %cst, low = [1], high = [0], interior = [1] : (tensor<3xf64>, tensor<f64>) -> tensor<6xf64>
                    return %0 : tensor<6xf64>
                  }
                }
            "#},
        );

        // The pad pullback first removes the edge padding from the cotangent and then slices it with the non-unit
        // interior stride for the input. It constructs a Boolean padding position mask for the padding value cotangent
        // so non-finite values at input positions cannot contaminate its sum.
        let primal = crate::trace_with_context(
            |_, (x, padding_value): (ArrayTracer, ArrayTracer)| x.pad(&padding_value, &[1], &[2], &[1]),
            (ArrayType::new_static(DataType::F64, [3]), ArrayType::scalar(DataType::F64)),
        )?;
        let stablehlo = render_pullback(primal.into_flat_program().linearize()?)?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<8xf64>) -> (tensor<3xf64>, tensor<f64>) {
                    %0 = stablehlo.slice %arg0 [1:6:2] : (tensor<8xf64>) -> tensor<3xf64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %1 = stablehlo.pad %0, %cst, low = [0], high = [0], interior = [0] : (tensor<3xf64>, tensor<f64>) -> tensor<3xf64>
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %2 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<3xi1>
                    %c_0 = stablehlo.constant dense<true> : tensor<i1>
                    %3 = stablehlo.pad %2, %c_0, low = [1], high = [2], interior = [1] : (tensor<3xi1>, tensor<i1>) -> tensor<8xi1>
                    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %4 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<8xf64>
                    %5 = stablehlo.select %3, %arg0, %4 : tensor<8xi1>, tensor<8xf64>
                    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %6 = stablehlo.reduce(%5 init: %cst_2) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
                    return %1, %6 : tensor<3xf64>, tensor<f64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_slice_operation_lower_mixed_dynamic_pullback() -> Result<(), Error> {
        // Keep every column but select rows 1 and 3. The pullback pads between the selected rows before updating
        // a zero array whose two runtime extents come from the primal. Neither axis fills its allocation.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(4, Some(6))?);
        let columns = dynamic_dimension("columns", Some(4));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows.into(), columns.clone()])));
        let output = builder.add_instruction(
            SliceOperation::new(vec![1, 0], vec![4.into(), columns]).with_strides(vec![2, 1])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let pullback = unproject_plain_program(program).linearize()?.pullback()?.into_program();
        let inputs = [
            MixedValue::Array(vec![1., 2., f64::NAN, 3., 4., f64::NAN], vec![2, 3]),
            MixedValue::Dimension(4),
            MixedValue::Dimension(2),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &pullback, &inputs, &[2], None)?,
            [
                MixedValue::Array(vec![0., 0., 1., 2., 0., 0., 3., 4.], vec![4, 2]),
                MixedValue::Dimension(4),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_update_slice_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(test_matrix_type(2, 3));
        let update = builder.add_input(test_matrix_type(1, 2));
        let output =
            builder.add_instruction(UpdateSliceOperation::new(vec![0, 1]), Vec::new(), vec![input, update], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<1x2xf32>) -> tensor<2x3xf32> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %c_0 = stablehlo.constant dense<1> : tensor<i64>
                    %0 = stablehlo.dynamic_update_slice %arg0, %arg1, %c, %c_0 : (tensor<2x3xf32>, tensor<1x2xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
                    return %0 : tensor<2x3xf32>
                  }
                }
            "#},
        );

        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[1f32, 2.0, 3.0, 4.0]));
        let update = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[5f32, 6.0]));
        assert_eq!(input.update_slice(&update, &[1])?.copy_to_host()?.elements::<f32>()?, vec![1.0, 5.0, 6.0, 4.0]);
        Ok(())
    }

    #[test]
    fn test_update_slice_operation_lower_dynamic_update() -> Result<(), Error> {
        let rows = dynamic_dimension("rows", Some(4));
        let columns = DimensionVariable::new("columns", DimensionBounds::new(3, Some(5))?);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows.clone(), columns.into()])));
        let update = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows, 2.into()])));
        let output =
            builder.add_instruction(UpdateSliceOperation::new(vec![0, 1]), Vec::new(), vec![input, update], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let pullback = unproject_plain_program(program.transpose_with_respect_to(&[0, 1], &[])?);
        let program = unproject_plain_program(program);

        // The update replaces two columns of every live row. The result keeps both runtime extents of the input,
        // even when there are no rows to update.
        let client = execution_client();
        let inputs = [
            MixedValue::Array(vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.], vec![3, 4]),
            MixedValue::Array(vec![20., 30., 60., 70., f64::NAN, f64::NAN], vec![3, 2]),
        ];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 3, 2], None)?,
            [
                MixedValue::Array(vec![1., 20., 30., 5., 60., 70.], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(3),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[0, 4, 0], None)?,
            [MixedValue::Array(Vec::new(), vec![0, 4]), MixedValue::Dimension(0), MixedValue::Dimension(4)],
        );

        // Split the cotangent between the untouched input and the overwritten window at the same runtime shape.
        assert_eq!(
            execute_mixed_program(client, &pullback, &inputs[..1], &[2, 3], None)?,
            [
                MixedValue::Array(vec![1., 0., 0., 5., 0., 0.], vec![2, 3]),
                MixedValue::Array(vec![2., 3., 6., 7.], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(3),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower() -> Result<(), Error> {
        // Uniformly typed signed starts over a static input wrap negative values in their own type and leave the
        // remaining clamping to `stablehlo.dynamic_slice`.
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(test_matrix_type(2, 3));
        let row = builder.add_input(ArrayType::scalar(DataType::I32));
        let column = builder.add_input(ArrayType::scalar(DataType::I32));
        let output = builder.add_instruction(
            DynamicSliceOperation::new(vec![1, 2]),
            Vec::new(),
            vec![input, row, column],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> tensor<1x2xf32> {
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %c_0 = stablehlo.constant dense<2> : tensor<i32>
                    %0 = stablehlo.compare LT, %arg1, %c, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %1 = stablehlo.add %arg1, %c_0 : tensor<i32>
                    %2 = stablehlo.select %0, %1, %arg1 : tensor<i1>, tensor<i32>
                    %c_1 = stablehlo.constant dense<0> : tensor<i32>
                    %c_2 = stablehlo.constant dense<3> : tensor<i32>
                    %3 = stablehlo.compare LT, %arg2, %c_1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %4 = stablehlo.add %arg2, %c_2 : tensor<i32>
                    %5 = stablehlo.select %3, %4, %arg2 : tensor<i1>, tensor<i32>
                    %6 = stablehlo.dynamic_slice %arg0, %2, %5, sizes = [1, 2] : (tensor<2x3xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
                    return %6 : tensor<1x2xf32>
                  }
                }
            "#},
        );

        // A negative start counts from the end once and the window then clamps into bounds, unless negative indices
        // are disallowed, in which case it clamps to zero directly.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::I32, &[4], &values_to_bytes(&[10i32, 20, 30, 40]));
        for (start, allow_negative_indices, expected) in [
            (1i32, true, vec![20i32, 30]),
            (-3, true, vec![20, 30]),
            (-1, true, vec![30, 40]),
            (-9, true, vec![10, 20]),
            (9, true, vec![30, 40]),
            (-1, false, vec![10, 20]),
        ] {
            let start = replicated_array(&session, &mesh, DataType::I32, &[], &values_to_bytes(&[start]));
            assert_eq!(
                input
                    .dynamic_slice_with_negative_indices(&[start], &[2], allow_negative_indices)?
                    .copy_to_host()?
                    .elements::<i32>()?,
                expected,
            );
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_dynamic_input() -> Result<(), Error> {
        // Static `sizes` make the output exact even when an input axis is dynamic, so neither a first-class output
        // extent nor a dynamic slice size input is needed. Starts are normalized against the runtime extents.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(5))?);
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows), Dimension::Static(3)]));
        let index_type = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let index_0 = builder.add_input(index_type.clone());
        let index_1 = builder.add_input(index_type);
        let output = builder.add_instruction(
            DynamicSliceOperation::new(vec![1, 2]),
            Vec::new(),
            vec![input, index_0, index_1],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x3xf32>, %arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> tensor<1x2xf32> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg3, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.convert %arg1 : (tensor<i32>) -> tensor<i64>
                    %2 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %4 = stablehlo.compare LT, %1, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %5 = stablehlo.add %1, %3 : tensor<i64>
                    %6 = stablehlo.select %4, %5, %1 : tensor<i1>, tensor<i64>
                    %c_0 = stablehlo.constant dense<1> : tensor<i64>
                    %7 = stablehlo.subtract %3, %c_0 : tensor<i64>
                    %8 = stablehlo.convert %7 : tensor<i64>
                    %9 = stablehlo.maximum %6, %c : tensor<i64>
                    %10 = stablehlo.minimum %9, %8 : tensor<i64>
                    %11 = stablehlo.convert %10 : tensor<i64>
                    %12 = stablehlo.convert %arg2 : (tensor<i32>) -> tensor<i64>
                    %13 = stablehlo.get_dimension_size %0, dim = 1 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %14 = stablehlo.convert %13 : (tensor<i32>) -> tensor<i64>
                    %c_1 = stablehlo.constant dense<0> : tensor<i64>
                    %15 = stablehlo.compare LT, %12, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %16 = stablehlo.add %12, %14 : tensor<i64>
                    %17 = stablehlo.select %15, %16, %12 : tensor<i1>, tensor<i64>
                    %c_2 = stablehlo.constant dense<2> : tensor<i64>
                    %18 = stablehlo.subtract %14, %c_2 : tensor<i64>
                    %19 = stablehlo.convert %18 : tensor<i64>
                    %20 = stablehlo.maximum %17, %c_1 : tensor<i64>
                    %21 = stablehlo.minimum %20, %19 : tensor<i64>
                    %22 = stablehlo.convert %21 : tensor<i64>
                    %23 = stablehlo.dynamic_slice %0, %11, %22, sizes = [1, 2] : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<i64>, tensor<i64>) -> tensor<1x2xf32>
                    return %23 : tensor<1x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_dynamic_size() -> Result<(), Error> {
        let rows = dynamic_dimension("rows", Some(4));
        let columns = DimensionVariable::new("columns", DimensionBounds::new(3, Some(5))?);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows.clone(), columns.into()])));
        let row = builder.add_input(ArrayType::scalar(DataType::I32));
        let column = builder.add_input(ArrayType::scalar(DataType::I32));
        let output = builder.add_instruction(
            DynamicSliceOperation::new(vec![rows, 2.into()]),
            Vec::new(),
            vec![input, row, column],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);

        // Keep every row. The negative start selects the last two logical columns, excluding the padded fourth.
        let client = execution_client();
        let row = MixedValue::Integers(vec![i32::MAX], vec![]);
        let column = MixedValue::Integers(vec![-2], vec![]);
        let inputs = [
            MixedValue::Array(vec![1., 2., 3., f64::NAN, 5., 6., 7., f64::NAN, 9., 10., 11., 12.], vec![3, 4]),
            row.clone(),
            column.clone(),
        ];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 3], None)?,
            [MixedValue::Array(vec![2., 3., 6., 7.], vec![2, 2]), MixedValue::Dimension(2)],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[0, 4], None)?,
            [MixedValue::Array(Vec::new(), vec![0, 2]), MixedValue::Dimension(0)],
        );

        // Scatter the cotangent back into the same columns of the original logical shape.
        let pullback = program.linearize_with_respect_to(&[0])?.pullback()?.into_program();
        let inputs = [
            MixedValue::Array(vec![1., 2., 3., 4., f64::NAN, f64::NAN], vec![3, 2]),
            row,
            column,
            MixedValue::Dimension(2),
            MixedValue::Dimension(3),
        ];
        assert_eq!(
            execute_mixed_program(client, &pullback, &inputs, &[2], None)?,
            [
                MixedValue::Array(vec![0., 1., 2., 0., 3., 4.], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(3),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_index_types() -> Result<(), Error> {
        // Starts are resolved against the runtime extent of a dynamic input. The set bit of a signed one-bit start is
        // -1, which counts from the end like any other negative start, a negative `i8` start wraps once, and an
        // unsigned start beyond the largest `i64` value clamps to the last origin instead of wrapping negative.
        let client = execution_client();
        for (index_type, index_bytes, distance_from_end) in [
            (DataType::I1, vec![1u8], 1),
            (DataType::I8, vec![(-2i8) as u8], 2),
            (DataType::U64, values_to_bytes(&[u64::MAX]), 1),
        ] {
            let input_type = ArrayType::new(
                DataType::I64,
                Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(2, Some(5))?))]),
            );
            let update_type = ArrayType::new_static(DataType::I64, [1]);
            let index_type = ArrayType::scalar(index_type);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let update = builder.add_input(update_type.clone());
            let index = builder.add_input(index_type.clone());
            let sliced =
                builder.add_instruction(DynamicSliceOperation::new(vec![1]), Vec::new(), vec![input, index], None)?[0];
            let updated = builder.add_instruction(
                DynamicUpdateSliceOperation::new(),
                Vec::new(),
                vec![input, update, index],
                None,
            )?[0];
            let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![sliced, updated],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )?);
            let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
            let executable = client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            )?;
            let device = executable.addressable_devices()?.remove(0);
            let values = [i64::MAX, i64::MIN, 9_007_199_254_740_993, -9_007_199_254_740_993];
            for size in [2i32, 4] {
                let inputs = [
                    (values_to_bytes(&values), BufferType::I64, vec![4]),
                    (values_to_bytes(&[42i64]), BufferType::I64, vec![1]),
                    (index_bytes.clone(), index_type.data_type().executable_buffer_type(), vec![]),
                    (values_to_bytes(&[size]), BufferType::I32, vec![]),
                ]
                .into_iter()
                .map(|(bytes, data_type, shape)| {
                    Ok(ExecutionInput {
                        buffer: Arc::new(client.buffer(
                            bytes.as_slice(),
                            data_type,
                            shape.as_slice(),
                            None,
                            device.clone(),
                            None,
                        )?),
                        donatable: false,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?;
                let outputs = executable
                    .execute(
                        vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    )?
                    .block_until_ready()?
                    .remove(0)
                    .outputs;
                let axis = size as usize - distance_from_end;
                assert_eq!(values_from_bytes::<i64>(&outputs[0].copy_to_host(None)?.r#await()?), vec![values[axis]]);
                let mut expected = values[..size as usize].to_vec();
                expected[axis] = 42;
                let bytes = outputs[1].copy_to_host(None)?.r#await()?;
                assert_eq!(values_from_bytes::<i64>(&bytes[..size as usize * 8]), expected);
                assert_eq!(values_from_bytes::<i64>(&outputs[2].copy_to_host(None)?.r#await()?), vec![i64::from(size)]);
            }
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_clamps_unsigned_indices_without_narrowing() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let input = Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]));
        let index = Value::Array(Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::U64),
            mesh.clone(),
            None,
            u64::MAX.to_ne_bytes(),
        )?);

        // An unsigned index larger than `i64::MAX` selects the last valid slice, rather than wrapping negative.
        let sliced = session.bind(
            Operation::Array(ArrayOperation::DynamicSlice(DynamicSliceOperation::new(vec![1]))),
            Vec::new(),
            &[input.clone(), index.clone()],
        )?;
        assert_eq!(read_first_shard::<f32>(client, program_array(&sliced[0])), vec![3.0]);
        let updated = session.bind(
            Operation::Array(ArrayOperation::DynamicUpdateSlice(DynamicUpdateSliceOperation::new())),
            Vec::new(),
            &[input, Value::Array(f32_vector(&session, &mesh, &[9.0])), index],
        )?;
        assert_eq!(read_first_shard::<f32>(client, program_array(&updated[0])), vec![1.0, 2.0, 9.0]);
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_pullback() -> Result<(), Error> {
        // The dynamic slice pullback scatters the cotangent at the index saved by the forward pass.
        let render_pullback = |linearization: Linearization<Constant, Operation>| -> Result<String, Error> {
            linearization
                .pullback()?
                .into_program()
                .to_rendered_mlir("main", &LoweringOptions::new().without_pruning())
        };
        let index_literal = ConstantOperation::new(CoreArray::scalar(1i32)?);
        let primal = crate::trace_with_context(
            |context, x: ArrayTracer| {
                let start = context.bind(index_literal.clone(), Vec::new(), &[])?.remove(0);
                x.dynamic_slice(&[ValueProjection::<ArrayType>::into_projected(start)?], &[2])
            },
            ArrayType::new_static(DataType::F64, [4]),
        )?;
        let linearization = primal.into_flat_program().linearize()?;
        let forward = linearization.primal();
        let start = &forward.instructions()[0];
        assert_eq!(start.operation(), &Operation::from(index_literal));
        assert_eq!(&forward.output_ids()[1..], start.outputs());
        let stablehlo = render_pullback(linearization)?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>, %arg1: tensor<i32>) -> tensor<4xf64> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %1 = stablehlo.compare LT, %arg1, %c, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %2 = stablehlo.add %arg1, %c_0 : tensor<i32>
                    %3 = stablehlo.select %1, %2, %arg1 : tensor<i1>, tensor<i32>
                    %4 = stablehlo.dynamic_update_slice %0, %arg0, %3 : (tensor<4xf64>, tensor<2xf64>, tensor<i32>) -> tensor<4xf64>
                    return %4 : tensor<4xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_reference_pullback_without_dense_zero() -> Result<(), Error> {
        // The runtime index remains an input after transposition. Functionalizing the buffer update must keep
        // only the selected block addition, without constructing a full size zero cotangent first.
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(Type::Array(ArrayType::new_static(DataType::F64, [5])));
        let start = builder.add_input(Type::Array(ArrayType::scalar(DataType::I32)));
        let output = builder.add_instruction(
            ArrayOperation::DynamicSlice(DynamicSliceOperation::new(vec![2])),
            Vec::new(),
            vec![input, start],
            None,
        )?[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let pullback = program.transpose_with_respect_to(&[0], &[CotangentDestinationKind::Reference])?;
        let discharged = pullback.discharge_references(0)?;
        let stablehlo = discharged.program().to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>, %arg1: tensor<5xf64>, %arg2: tensor<i32>) -> tensor<5xf64> {
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %c_0 = stablehlo.constant dense<5> : tensor<i32>
                    %0 = stablehlo.compare LT, %arg2, %c, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %1 = stablehlo.add %arg2, %c_0 : tensor<i32>
                    %2 = stablehlo.select %0, %1, %arg2 : tensor<i1>, tensor<i32>
                    %3 = stablehlo.dynamic_slice %arg1, %2, sizes = [2] : (tensor<5xf64>, tensor<i32>) -> tensor<2xf64>
                    %4 = stablehlo.add %3, %arg0 : tensor<2xf64>
                    %c_1 = stablehlo.constant dense<0> : tensor<i32>
                    %c_2 = stablehlo.constant dense<5> : tensor<i32>
                    %5 = stablehlo.compare LT, %arg2, %c_1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %6 = stablehlo.add %arg2, %c_2 : tensor<i32>
                    %7 = stablehlo.select %5, %6, %arg2 : tensor<i1>, tensor<i32>
                    %8 = stablehlo.dynamic_update_slice %arg1, %4, %7 : (tensor<5xf64>, tensor<2xf64>, tensor<i32>) -> tensor<5xf64>
                    return %8 : tensor<5xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_symbolic_extent_pullback() -> Result<(), Error> {
        // Static sizes take a fixed window out of an input with a symbolic extent. The retained graph and its pullback
        // are built once and replayed at two concrete extents, so the pullback must write the cotangent into a zero
        // array of whichever extent it is specialized at.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input =
            builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)])).into());
        builder.add_input(ArrayType::new_static(DataType::I32, [3, 1]).into());
        let start = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let zero = builder.add_input(ArrayType::scalar(DataType::I32).into());
        builder.add_input(ArrayType::new_static(DataType::F64, [3, 4]).into());
        let output = builder.add_instruction(
            Operation::Array(ArrayOperation::DynamicSlice(DynamicSliceOperation::new(vec![2, 4]))),
            Vec::new(),
            vec![input, start, zero],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 5], vec![Placeholder])?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let mut gradient = vec![0f64; size * 4];
            gradient[4..12].fill(1.);
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[2, 4])?,
                (values[4..12].to_vec(), gradient),
                "n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_batched_starts_pullback() -> Result<(), Error> {
        // Batching the row start of a dynamic slice of an input with a symbolic extent stages one clipped gather of
        // whole windows, which replays at two concrete extents through both the primal and its pullback.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));

        // The staged closure cannot return errors, so it unwraps them.
        let staged = stage::<Vec<ArrayType>, Vec<ArrayType>, _>(
            |inputs| {
                let starts = inputs[1].reshape(Shape::new(vec![Dimension::Static(3)])).unwrap();
                vec![
                    batch(
                        |(input, start, zero)| input.dynamic_slice(&[start, zero], &[2, 4]),
                        (inputs[0].clone(), starts, inputs[3].clone()),
                        (BatchAxis::replicated(), BatchAxis::new(0), BatchAxis::replicated()),
                        BatchAxis::new(0),
                        None,
                    )
                    .unwrap(),
                ]
            },
            vec![
                ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)])),
                ArrayType::new_static(DataType::I32, [3, 1]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [3, 4]),
            ],
            CompilationOptions::new(mesh),
        )?
        .into_inner();
        let program = staged.source_program().program().clone();
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let start = 3.min(size - 2) * 4;

            // Overlapping windows accumulate rather than overwrite their input cotangents.
            let rows = if size == 4 { vec![0., 2., 3., 1.] } else { vec![0., 2., 2., 1., 1.] };
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[3, 2, 4])?,
                (
                    [&values[4..12], &values[4..12], &values[start..start + 8]].concat(),
                    rows.into_iter().flat_map(|value| [value; 4]).collect(),
                ),
                "n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_batched_over_non_leading_input_axis_pullback() -> Result<(), Error> {
        // Batching a dynamic slice over the second input axis and one start per column stages a gather whose batching
        // axis is not the leading input axis, which replays at two concrete extents through both the primal and its
        // pullback.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));

        // The staged closure cannot return errors, so it unwraps them.
        let staged = stage::<Vec<ArrayType>, Vec<ArrayType>, _>(
            |inputs| {
                let starts = inputs[1].reshape(Shape::new(vec![Dimension::Static(4)])).unwrap();
                vec![
                    batch(
                        |(input, start)| input.dynamic_slice(&[start], &[2]),
                        (inputs[0].clone(), starts),
                        (BatchAxis::new(1), BatchAxis::new(0)),
                        BatchAxis::new(0),
                        None,
                    )
                    .unwrap(),
                ]
            },
            vec![
                ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)])),
                ArrayType::new_static(DataType::I32, [4, 1]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [4, 4]),
            ],
            CompilationOptions::new(mesh),
        )?
        .into_inner();
        let program = staged.source_program().program().clone();
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let expected = [1usize, 1, 3, 0]
                .into_iter()
                .enumerate()
                .flat_map(|(column, start)| {
                    let start = start.min(size - 2);
                    [values[start * 4 + column], values[(start + 1) * 4 + column]]
                })
                .collect();

            // Each mapped column contributes only to its own clipped window, including the non-leading map.
            let mut gradient = vec![0f64; size * 4];
            for (column, start) in [1usize, 1, 3, 0].into_iter().enumerate() {
                let start = start.min(size - 2);
                gradient[start * 4 + column] = 1.;
                gradient[(start + 1) * 4 + column] = 1.;
            }
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3, 0], [4, 4], &[4, 2])?,
                (expected, gradient),
                "n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_vector_type(&mesh, 6);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let start = builder.add_instruction(
            Operation::Dimension(DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(1)?))),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let size = builder.add_instruction(
            Operation::Dimension(DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(3)?))),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let output = builder.add_instruction(
            Operation::DynamicSlice(DynamicSliceOperation::<Type>::from_rank(1).with_strides(vec![2])?),
            Vec::new(),
            vec![input, start, size],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;

        let lowering = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))?;
        assert_eq!(
            lowering.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %0 = stablehlo.pad %arg0, %cst, low = [0], high = [5], interior = [0] : (tensor<6xf32>, tensor<f32>) -> tensor<11xf32>
                    %1 = stablehlo.dynamic_slice %0, %c, sizes = [5] : (tensor<11xf32>, tensor<i64>) -> tensor<5xf32>
                    %2 = stablehlo.slice %1 [0:5:2] : (tensor<5xf32>) -> tensor<3xf32>
                    return %2 : tensor<3xf32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowering)?;
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh,
            None,
            values_to_bytes::<f32>(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        )?;
        let outputs = session.execute_using_arrays(&compiled, vec![input])?;

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape().as_slice(), &[3]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![1.0, 3.0, 5.0]);
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_fp6() -> Result<(), Error> {
        // XLA aborts on any `FP6` constant, so the padding that reserves storage for the window must not be one.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        for data_type in [DataType::F6E2M3FN, DataType::F6E3M2FN] {
            let input_type = ArrayType::new_static(data_type, [6]);
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            let start = builder.add_constant(Constant::Dimension(DimensionValue::constant(1)?));
            let size = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
            let output = builder.add_instruction(
                DynamicSliceOperation::<Type>::from_rank(1).with_strides(vec![2])?,
                Vec::new(),
                vec![input, start, size],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            let lowering = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowering)?;
            let bytes = [0x01u8, 0x12, 0x23, 0x34, 0x05, 0x3f];
            let input = Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, bytes)?;
            let outputs = session.execute_using_arrays(&compiled, vec![input])?;
            assert_eq!(
                outputs[0].copy_to_host()?.logical_bytes(),
                CoreArray::from_logical_bytes(input_type, &bytes)?.slice(&[1], &[6], &[2])?.logical_bytes(),
            );
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_runtime_windows() -> Result<(), Error> {
        let client = execution_client();
        crate::operations::assertions::ensure_assertion_handler_is_registered(client)?;
        let input_type = ArrayType::new_static(DataType::I64, [4]);
        let scalar_type = ArrayType::scalar(DataType::I64);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let mut bounds = Vec::new();
        for name in ["start", "size"] {
            let scalar = builder.add_input(scalar_type.clone().into());
            bounds.push(
                builder.add_instruction(
                    DimensionFromScalarOperation::new(
                        DimensionVariable::new(name, DimensionBounds::new(0, Some(5))?).into(),
                    ),
                    Vec::new(),
                    vec![scalar],
                    None,
                )?[0],
            );
        }
        let result = builder.add_instruction(
            DynamicSliceOperation::<Type>::from_rank(1),
            Vec::new(),
            vec![input, bounds[0], bounds[1]],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![result], vec![Placeholder; 3], vec![Placeholder])?;
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);
        let values = [i64::MAX, i64::MIN, 9_007_199_254_740_993, -9_007_199_254_740_993];
        for (start, size) in [(3i64, 1i64), (2, 2), (0, 4), (4, 0), (3, 2)] {
            let inputs = [
                (values_to_bytes(&values), vec![4]),
                (values_to_bytes(&[start]), vec![]),
                (values_to_bytes(&[size]), vec![]),
            ]
            .into_iter()
            .map(|(bytes, shape)| {
                Ok(ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        bytes.as_slice(),
                        BufferType::I64,
                        shape.as_slice(),
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
            let result = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    vec![],
                    0,
                    None,
                    None,
                    None,
                    None,
                    &[],
                )
                .and_then(|execution| execution.block_until_ready());
            if start + size > 4 {
                assert_eq!(
                    result.map(|_| ()).map_err(|error| error.to_string()),
                    Err(format!("`dynamic_slice` limit {} exceeds input axis 0 extent 4", start + size)),
                );
            } else {
                let outputs = result?.remove(0).outputs;
                let bytes = outputs[0].copy_to_host(None)?.r#await()?;
                assert_eq!(
                    values_from_bytes::<i64>(&bytes[..size as usize * 8]),
                    &values[start as usize..(start + size) as usize],
                );
                assert_eq!(values_from_bytes::<i64>(&outputs[1].copy_to_host(None)?.r#await()?), vec![size]);
            }
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_array_starts() -> Result<(), Error> {
        // An array start (e.g., one that differs across devices) is converted to the `i64` carrier of dimension starts.
        // Checked bounds reject a negative start and a window past the end at runtime, and report the exact limit of an
        // unsigned start beyond the largest `i64` value, while clamped bounds move all of them into the input.
        let client = execution_client();
        crate::operations::assertions::ensure_assertion_handler_is_registered(client)?;
        let input_type = ArrayType::new_static(DataType::I64, [4]);
        let size_type = ArrayType::scalar(DataType::I64);
        let values = [10i64, 20, 30, 40];
        for (bounds, start_type, starts) in [
            (
                DynamicSliceBounds::Checked,
                DataType::I64,
                vec![(1u64, Ok(1usize)), (2, Ok(2)), (3, Err("`dynamic_slice` limit 5 exceeds input axis 0 extent 4"))],
            ),
            (
                DynamicSliceBounds::Checked,
                DataType::I64,
                vec![((-1i64) as u64, Err("`dynamic_slice` start -1 is out of bounds for input axis 0 extent 4"))],
            ),
            (
                DynamicSliceBounds::Checked,
                DataType::U64,
                vec![
                    (1, Ok(1)),
                    (3, Err("`dynamic_slice` limit 5 exceeds input axis 0 extent 4")),
                    (1 << 63, Err("`dynamic_slice` limit 9223372036854775810 exceeds input axis 0 extent 4")),
                ],
            ),
            (DynamicSliceBounds::Clamp, DataType::I64, vec![((-1i64) as u64, Ok(0)), (3, Ok(2))]),
            (DynamicSliceBounds::Clamp, DataType::U64, vec![(u64::MAX, Ok(2)), (1, Ok(1))]),
        ] {
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            let start = builder.add_input(ArrayType::scalar(start_type).into());
            let size = builder.add_input(size_type.clone().into());
            let size = builder.add_instruction(
                DimensionFromScalarOperation::new(
                    DimensionVariable::new("size", DimensionBounds::new(0, Some(5))?).into(),
                ),
                Vec::new(),
                vec![size],
                None,
            )?[0];
            let result = builder.add_instruction(
                DynamicSliceOperation::<Type>::from_rank(1).with_bounds(bounds),
                Vec::new(),
                vec![input, start, size],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![result], vec![Placeholder; 3], vec![Placeholder])?;
            let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
            let executable = client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            )?;
            let device = executable.addressable_devices()?.remove(0);
            let start_buffer_type = if start_type == DataType::U64 { BufferType::U64 } else { BufferType::I64 };
            for (start, expected_start) in starts {
                let inputs = [
                    (values_to_bytes(&values), BufferType::I64, vec![4]),
                    (start.to_ne_bytes().to_vec(), start_buffer_type, vec![]),
                    (values_to_bytes(&[2i64]), BufferType::I64, vec![]),
                ]
                .into_iter()
                .map(|(bytes, buffer_type, shape)| {
                    Ok(ExecutionInput {
                        buffer: Arc::new(client.buffer(
                            bytes.as_slice(),
                            buffer_type,
                            shape.as_slice(),
                            None,
                            device.clone(),
                            None,
                        )?),
                        donatable: false,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?;
                let result = executable
                    .execute(
                        vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    )
                    .and_then(|execution| execution.block_until_ready());
                match expected_start {
                    Err(expected_error) => {
                        assert_eq!(
                            result.map(|_| ()).map_err(|error| error.to_string()),
                            Err(expected_error.to_string())
                        )
                    }
                    Ok(expected_start) => {
                        let outputs = result?.remove(0).outputs;
                        let bytes = outputs[0].copy_to_host(None)?.r#await()?;
                        assert_eq!(values_from_bytes::<i64>(&bytes[..16]), &values[expected_start..expected_start + 2]);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_runtime_extents() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let value_type = replicated_scalar_type(&mesh, DataType::F32);
        let input_extent = DimensionVariable::new("input_extent", DimensionBounds::new(1, Some(5))?);
        let output_extent = DimensionVariable::new("output_extent", DimensionBounds::new(0, Some(5))?);

        // The output extent is independent of the input extent at the type level. Lowering uses their finite physical
        // bounds for one specialization and preserves the eager `output_extent <= input_extent` contract with an
        // ordered runtime assertion.
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input_size = builder.add_input(size_type.clone().into());
        let output_size = builder.add_input(size_type.clone().into());
        let value = builder.add_input(value_type.clone().into());
        let input_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(input_extent.into()),
            Vec::new(),
            vec![input_size],
            None,
        )?[0];
        let output_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(output_extent.into()),
            Vec::new(),
            vec![output_size],
            None,
        )?[0];
        let input = builder.add_instruction(
            DynamicBroadcastOperation::new(Vec::new()),
            Vec::new(),
            vec![value, input_dimension],
            None,
        )?[0];
        let start = builder.add_constant(Constant::Dimension(DimensionValue::constant(0)?));
        let output = builder.add_instruction(
            DynamicSliceOperation::<Type>::from_rank(1),
            Vec::new(),
            vec![input, start, output_dimension],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder, Placeholder],
            vec![Placeholder],
        )?;

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))?;
        assert_eq!(lowered.stable_hlo().matches("@ryft.assert").count(), 3, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered)?;
        let scalar = |r#type: ArrayType, bytes: &[u8]| -> Result<Array, Error> {
            Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes)
        };
        let inputs = |input_size: i64, output_size: i64| -> Result<Vec<Array>, Error> {
            Ok(vec![
                scalar(size_type.clone(), input_size.to_ne_bytes().as_slice())?,
                scalar(size_type.clone(), output_size.to_ne_bytes().as_slice())?,
                scalar(value_type.clone(), 7.0f32.to_ne_bytes().as_slice())?,
            ])
        };

        let eager =
            program.interpret_in_context(&session, inputs(4, 2)?.into_iter().map(Value::Array).collect::<Vec<_>>())?;
        let compiled_valid = session.execute_using_arrays(&compiled, inputs(4, 2)?)?;
        assert_eq!(read_first_shard::<f32>(client, program_array(&eager[0])), vec![7.0, 7.0]);
        assert_eq!(
            read_first_shard::<f32>(client, &compiled_valid[0]),
            read_first_shard::<f32>(client, program_array(&eager[0]))
        );

        let error = match session.execute_using_arrays(&compiled, inputs(2, 4)?) {
            Ok(invalid) => invalid[0].block_until_ready().map_or_else(|error| error.to_string(), |_| String::new()),
            Err(error) => error.to_string(),
        };
        assert_eq!(error, "`dynamic_slice` limit 4 exceeds input axis 0 extent 2");
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_pullback_with_runtime_size() -> Result<(), Error> {
        // The size comes from device data and changes without recompilation. Seed the pullback with the sliced
        // values so this fixture tests both the strided forward slice and its adjoint, which scatters individual
        // points, including an empty output.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_vector_type(&mesh, 6);
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let size = builder.add_input(size_type.clone().into());
        let size = builder.add_instruction(
            DimensionFromScalarOperation::new(DimensionVariable::new("size", DimensionBounds::new(0, Some(4))?).into()),
            Vec::new(),
            vec![size],
            None,
        )?[0];
        let start = builder.add_constant(Constant::Dimension(DimensionValue::constant(9)?));
        let output = builder.add_instruction(
            DynamicSliceOperation::<Type>::from_rank(1)
                .with_strides(vec![2])?
                .with_bounds(DynamicSliceBounds::Clamp),
            Vec::new(),
            vec![input, start, size],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        let context = TracingContext::<Constant, Operation>::new();
        let inputs = vec![context.input(input_type.clone().into()), context.input(size_type.clone().into())];
        let mut outputs = linearization.primal().interpret_in_context(&context, inputs)?;
        let mut pullback_inputs = vec![outputs[0].clone()];
        pullback_inputs.extend(outputs.split_off(1));
        outputs.extend(pullback.interpret_in_context(&context, pullback_inputs)?);
        let combined = context.builder().borrow().clone().build::<Vec<Constant>, Vec<Constant>>(
            outputs.iter().map(|output| output.atom_id()).collect::<Result<_, _>>()?,
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?;
        let lowered = session.lower_program(&combined, 0, &CompilationOptions::new(mesh.clone()))?;
        let compiled = session.compile_program(&lowered)?;
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes(&[0f32, 1., 2., 3., 4., 5.]),
        )?;
        let size = Array::from_host_buffer(&session, size_type.clone(), mesh.clone(), None, values_to_bytes(&[2i64]))?;
        let outputs = session.execute_using_arrays(&compiled, vec![input.clone(), size])?;
        assert_eq!(outputs[0].shape().as_slice(), &[2]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![3., 5.]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![0., 0., 0., 3., 0., 5.]);
        let size = Array::from_host_buffer(&session, size_type, mesh, None, values_to_bytes(&[0i64]))?;
        let outputs = session.execute_using_arrays(&compiled, vec![input, size])?;
        assert_eq!(outputs[0].shape().as_slice(), &[0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![0f32; 6]);
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_pullback_with_runtime_input_shape() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = ArrayType::new_static(DataType::F32, [4, 5]);
        let scalar_type = ArrayType::scalar(DataType::I64);
        let context = TracingContext::<Constant, Operation>::new();
        let input = context.input(input_type.clone().into());
        let rows = context
            .input(scalar_type.clone().into())
            .to_dimension(DimensionVariable::new("rows", DimensionBounds::new(0, Some(5))?))?;
        let columns = context
            .input(scalar_type.clone().into())
            .to_dimension(DimensionVariable::new("columns", DimensionBounds::new(0, Some(6))?))?;
        let zero = context.dimension_constant(0)?;
        let one = ValueProjection::<DimensionType>::into_projected(context.dimension_constant(1)?)?;
        let two = ValueProjection::<DimensionType>::into_projected(context.dimension_constant(2)?)?;
        let height = ValueProjection::<DimensionType>::into_projected(rows.clone())?;
        let height = height.add(&one)?.div(&two)?.into_value();
        let width = ValueProjection::<DimensionType>::into_projected(columns.clone())?;
        let width = width.add(&one)?.div(&two)?.into_value();
        // The inner slice receives an array whose shape is only known at runtime. Its pullback must allocate that
        // exact shape, before the outer prefix slice embeds it back into the original static input shape.
        let prefix = input.dynamic_slice_with_dimensions(&[zero.clone(), zero.clone()], &[rows, columns], &[1, 1])?;
        let output = prefix.dynamic_slice_with_dimensions(&[zero.clone(), zero], &[height, width], &[2, 2])?;
        let program = context.builder().borrow().clone().build::<Vec<Constant>, Vec<Constant>>(
            vec![output.atom_id()?],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        let context = TracingContext::<Constant, Operation>::new();
        let inputs = vec![
            context.input(input_type.clone().into()),
            context.input(scalar_type.clone().into()),
            context.input(scalar_type.clone().into()),
        ];
        let mut outputs = linearization.primal().interpret_in_context(&context, inputs)?;
        let mut pullback_inputs = vec![outputs[0].clone()];
        pullback_inputs.extend(outputs.split_off(1));
        // Replaying arithmetic dimensions creates fresh identities. Instantiate this standalone pullback's
        // formal dimension identities for the replayed residual signature before importing its operations.
        let input_types = pullback_inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();
        let pullback = pullback.with_instantiated_type_identities(&input_types)?;
        outputs.extend(pullback.interpret_in_context(&context, pullback_inputs)?);
        let combined = context.builder().borrow().clone().build::<Vec<Constant>, Vec<Constant>>(
            outputs.iter().map(|output| output.atom_id()).collect::<Result<_, _>>()?,
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;
        let lowered = session.lower_program(&combined, 0, &CompilationOptions::new(mesh.clone()))?;
        let compiled = session.compile_program(&lowered)?;
        let values = [
            0f32,
            1.,
            2.,
            3.,
            f32::NAN,
            5.,
            6.,
            7.,
            8.,
            f32::NAN,
            10.,
            11.,
            12.,
            13.,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        let input = Array::from_host_buffer(&session, input_type, mesh.clone(), None, values_to_bytes(&values))?;
        let rows =
            Array::from_host_buffer(&session, scalar_type.clone(), mesh.clone(), None, values_to_bytes(&[3i64]))?;
        let columns =
            Array::from_host_buffer(&session, scalar_type.clone(), mesh.clone(), None, values_to_bytes(&[4i64]))?;
        let outputs = session.execute_using_arrays(&compiled, vec![input.clone(), rows, columns.clone()])?;
        assert_eq!(outputs[0].shape().as_slice(), &[2, 2]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![0., 2., 10., 12.]);
        assert_eq!(
            read_first_shard::<f32>(client, &outputs[1]),
            vec![0., 0., 2., 0., 0., 0., 0., 0., 0., 0., 10., 0., 12., 0., 0., 0., 0., 0., 0., 0.]
        );
        let rows = Array::from_host_buffer(&session, scalar_type, mesh, None, values_to_bytes(&[0i64]))?;
        let outputs = session.execute_using_arrays(&compiled, vec![input, rows, columns])?;
        assert_eq!(outputs[0].shape().as_slice(), &[0, 2]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![0f32; 20]);
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_operation_lower_with_dimensions_input_type_count() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let index_type = ArrayType::scalar(DataType::I64).lower(&context, location)?;
        let block = context.block(&[
            (ArrayType::new_static(DataType::I64, [4]).lower(&context, location)?, location),
            (index_type, location),
            (index_type, location),
        ]);
        let inputs = (0..3).map(|index| Ok(block.argument(index)?.as_ref())).collect::<Result<Vec<_>, Error>>()?;
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let output_types = vec![Type::Array(ArrayType::new_static(DataType::I64, [2]))];
        assert!(matches!(
            DynamicSliceOperation::<Type>::from_rank(1).lower(&mut lowering_context, &inputs, &[], &output_types),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 3, actual: 0 }),
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_dynamic_update_slice_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(test_matrix_type(2, 3));
        let update = builder.add_input(test_matrix_type(1, 2));
        let row = builder.add_input(ArrayType::scalar(DataType::I32));
        let column = builder.add_input(ArrayType::scalar(DataType::I32));
        let output = builder.add_instruction(
            DynamicUpdateSliceOperation::new(),
            Vec::new(),
            vec![input, update, row, column],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 4],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<1x2xf32>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> tensor<2x3xf32> {
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %c_0 = stablehlo.constant dense<2> : tensor<i32>
                    %0 = stablehlo.compare LT, %arg2, %c, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %1 = stablehlo.add %arg2, %c_0 : tensor<i32>
                    %2 = stablehlo.select %0, %1, %arg2 : tensor<i1>, tensor<i32>
                    %c_1 = stablehlo.constant dense<0> : tensor<i32>
                    %c_2 = stablehlo.constant dense<3> : tensor<i32>
                    %3 = stablehlo.compare LT, %arg3, %c_1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                    %4 = stablehlo.add %arg3, %c_2 : tensor<i32>
                    %5 = stablehlo.select %3, %4, %arg3 : tensor<i1>, tensor<i32>
                    %6 = stablehlo.dynamic_update_slice %arg0, %arg1, %2, %5 : (tensor<2x3xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<2x3xf32>
                    return %6 : tensor<2x3xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_update_slice_operation_lower_dynamic_update() -> Result<(), Error> {
        let rows = DimensionVariable::new("rows", DimensionBounds::new(3, Some(5))?);
        let columns = dynamic_dimension("columns", Some(4));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows.into(), columns.clone()])));
        let update = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![2.into(), columns])));
        let row = builder.add_input(ArrayType::scalar(DataType::I32));
        let column = builder.add_input(ArrayType::scalar(DataType::I32));
        let output = builder.add_instruction(
            DynamicUpdateSliceOperation::new().with_allow_negative_indices(false),
            Vec::new(),
            vec![input, update, row, column],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 4],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);

        // With wrapping disabled, the negative row start selects the first two rows. The update spans all columns.
        let client = execution_client();
        let input = MixedValue::Array(vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.], vec![4, 3]);
        let update = MixedValue::Array(vec![10., 20., f64::NAN, 40., 50., f64::NAN], vec![2, 3]);
        let row = MixedValue::Integers(vec![-1], vec![]);
        let column = MixedValue::Integers(vec![i32::MIN], vec![]);
        let inputs = [input.clone(), update, row.clone(), column.clone()];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[3, 2, 2], None)?,
            [
                MixedValue::Array(vec![10., 20., 40., 50., 7., 8.], vec![3, 2]),
                MixedValue::Dimension(3),
                MixedValue::Dimension(2),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[3, 0, 0], None)?,
            [MixedValue::Array(Vec::new(), vec![3, 0]), MixedValue::Dimension(3), MixedValue::Dimension(0)],
        );

        // Both transpose branches use the same starts and preserve the runtime column count.
        let pullback = program.linearize_with_respect_to(&[0, 1])?.pullback()?.into_program();
        assert_eq!(
            execute_mixed_program(client, &pullback, &[input, row, column], &[3, 2], None)?,
            [
                MixedValue::Array(vec![0., 0., 0., 0., 7., 8.], vec![3, 2]),
                MixedValue::Array(vec![1., 2., 4., 5.], vec![2, 2]),
                MixedValue::Dimension(3),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_update_slice_operation_lower_partial_pullbacks() -> Result<(), Error> {
        // The transpose of `DynamicUpdateSliceOperation` stages only the contributions whose accumulators are needed.
        // With only the input cotangent requested, it stages one `dynamic_update_slice` of the cotangent with a zero
        // update and no `dynamic_slice`, and with only the update cotangent requested, it stages one `dynamic_slice`
        // of the cotangent and no zero. The shared symbolic manipulation harness always differentiates with respect
        // to every array input, so this runs both pruned pullbacks on the test execution client at symbolic input
        // extents, with an in-bounds start and a start that clamps to the last rows.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));
        let staged = stage::<Vec<ArrayType>, Vec<ArrayType>, _>(
            // The staged function has an infallible signature, so a staging failure panics here.
            |inputs| vec![inputs[0].dynamic_update_slice(&inputs[1], &inputs[2..]).unwrap()],
            vec![
                ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)])),
                ArrayType::new_static(DataType::F64, [2, 4]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
            ],
            CompilationOptions::new(mesh.clone()),
        )?
        .into_inner();
        let program = staged.source_program().program().clone();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:f64[2, 4], %2:i32[], %3:i32[] .
                let %4:f64[n, 4] = dynamic_update_slice %0 %1 %2 %3
                in (%4)
            "}
            .trim_end(),
        );
        // Specializes the primal at the concrete extent `size`, compiles the primal followed by its pullback at an
        // all-ones cotangent with an all-100 update and the given row start, runs it on the client, and returns the
        // primal output and the single requested gradient, whose shape is checked against `gradient_shape`.
        let execute = |linearization: &Linearization<Constant, Operation>,
                       pullback: &FlatProgram<Session>,
                       size: usize,
                       values: &[f64],
                       row: i32,
                       gradient_shape: &[usize]|
         -> Result<Vec<Vec<f64>>, Error> {
            let input_types = vec![
                ArrayType::new_static(DataType::F64, [size, 4]),
                ArrayType::new_static(DataType::F64, [2, 4]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [size, 4]),
            ];
            let specialized = linearization
                .primal()
                .as_ref()
                .clone()
                .specialize(&input_types[..4].iter().cloned().map(Type::from).collect::<Vec<_>>())
                .unwrap_or_else(|error| panic!("n={size} specialization: {error}\n{}", linearization.primal()));
            assert_eq!(specialized.output_types()[0], Type::from(input_types[0].clone()), "n={size}");
            let compiled = crate::compile::<Vec<ArrayType>, Vec<ArrayType>, _>(
                // The compiled function has an infallible signature, so its failures panic.
                |inputs| {
                    let mut inputs = inputs.into_iter().map(|input| input.into_value()).collect::<Vec<_>>();
                    let cotangent = inputs.pop().unwrap();
                    let context = inputs[0].context().clone();
                    let mut outputs = linearization
                        .primal()
                        .interpret_in_context(&context, inputs)
                        .unwrap_or_else(|error| panic!("n={size} primal: {error}\n{}", linearization.primal()));
                    let mut pullback_inputs = vec![cotangent];
                    pullback_inputs.extend(outputs.split_off(1));
                    outputs.extend(
                        pullback
                            .interpret_in_context(&context, pullback_inputs)
                            .unwrap_or_else(|error| panic!("n={size} pullback: {error}\n{pullback}")),
                    );
                    outputs
                        .into_iter()
                        .map(|output| ValueProjection::<ArrayType>::into_projected(output).unwrap())
                        .collect()
                },
                input_types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap_or_else(|error| panic!("n={size} compilation: {error}"));
            let bytes = [
                values_to_bytes(values),
                values_to_bytes(&[100f64; 8]),
                values_to_bytes(&[row]),
                values_to_bytes(&[0i32]),
                values_to_bytes(&vec![1f64; size * 4]),
            ];
            let inputs = input_types
                .into_iter()
                .zip(bytes)
                .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = compiled.executable().execute(&session, inputs)?;
            assert_eq!(outputs.len(), 2, "n={size}, row={row}");
            for output in &outputs {
                assert_eq!(output.data_type(), DataType::F64);
                assert_eq!(output.mesh(), &mesh);
            }
            assert_eq!(outputs[0].shape().as_slice(), &[size, 4], "n={size}, row={row}");
            assert_eq!(outputs[1].shape().as_slice(), gradient_shape, "n={size}, row={row}");
            Ok(outputs.iter().map(|output| read_first_shard::<f64>(client, output)).collect::<Vec<_>>())
        };
        // Row start 1 updates rows 1 and 2, and row start 9 clamps to the last two rows of the input.
        let four_rows = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.];
        let five_rows = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17., 18., 19.];
        let four_rows_in_bounds = [0., 1., 2., 3., 100., 100., 100., 100., 100., 100., 100., 100., 12., 13., 14., 15.];
        let five_rows_in_bounds =
            [0., 1., 2., 3., 100., 100., 100., 100., 100., 100., 100., 100., 12., 13., 14., 15., 16., 17., 18., 19.];
        let four_rows_clamped = [0., 1., 2., 3., 4., 5., 6., 7., 100., 100., 100., 100., 100., 100., 100., 100.];
        let five_rows_clamped =
            [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 100., 100., 100., 100., 100., 100., 100., 100.];

        // The symbolic input extent keeps the linearization inside a `linear_call`, so each pullback is the
        // transposed call. Its forward region runs the transpose rule, while its transpose region carries the
        // original forward for re-transposition. Pinning both regions checks which contributions were pruned.

        // With only the input cotangent requested, the update accumulator is unneeded, so the transpose zeroes the
        // updated window of the cotangent without slicing it.
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:i32[], %2:i32[] .
                let %3:f64[n, 4] = linear_call [residual_count=2] %1 %2 %0 [
                    forward={
                        lambda %0:i32[], %1:i32[], %2:f64[n, 4] .
                        let %3:f64[2, 4] = zero [type=f64[2, 4]]
                            %4:f64[n, 4] = dynamic_update_slice %2 %3 %0 %1
                        in (%4)
                    },
                    transpose={
                        lambda %0:i32[], %1:i32[], %2:f64[n, 4] .
                        let %3:f64[2, 4] = zero [type=f64[2, 4]]
                            %4:f64[n, 4] = dynamic_update_slice %2 %3 %0 %1
                        in (%4)
                    },
                ]
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            execute(&linearization, &pullback, 4, &four_rows, 1, &[4, 4])?,
            vec![four_rows_in_bounds.to_vec(), vec![1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1.]],
        );
        assert_eq!(
            execute(&linearization, &pullback, 5, &five_rows, 1, &[5, 4])?,
            vec![
                five_rows_in_bounds.to_vec(),
                vec![1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1.],
            ],
        );
        assert_eq!(
            execute(&linearization, &pullback, 4, &four_rows, 9, &[4, 4])?,
            vec![four_rows_clamped.to_vec(), vec![1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.]],
        );
        assert_eq!(
            execute(&linearization, &pullback, 5, &five_rows, 9, &[5, 4])?,
            vec![
                five_rows_clamped.to_vec(),
                vec![1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
            ],
        );

        // With only the update cotangent requested, the input accumulator is unneeded, so the transpose slices the
        // updated window out of the cotangent without materializing a zero update. The retained input extent and the
        // zero input tangent belong to the original forward region, which materializes the missing input tangent.
        let linearization = program.linearize_with_respect_to(&[1])?;
        let pullback = linearization.pullback()?.into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:i32[], %2:i32[], %3:dimension<n ∈ [4, 6)> .
                let %4:f64[2, 4] = linear_call [residual_count=3] %1 %2 %3 %0 [
                    forward={
                        lambda %0:i32[], %1:i32[], %2:dimension<n ∈ [4, 6)>, %3:f64[n, 4] .
                        let %4:f64[2, 4] = dynamic_slice [sizes=[2, 4]] %3 %0 %1
                        in (%4)
                    },
                    transpose={
                        lambda %0:i32[], %1:i32[], %2:dimension<n ∈ [4, 6)>, %3:f64[2, 4] .
                        let %4:f64[n, 4] = zero [type=f64[n, 4]] %2
                            %5:f64[n, 4] = dynamic_update_slice %4 %3 %0 %1
                        in (%5)
                    },
                ]
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            execute(&linearization, &pullback, 4, &four_rows, 1, &[2, 4])?,
            vec![four_rows_in_bounds.to_vec(), vec![1.; 8]],
        );
        assert_eq!(
            execute(&linearization, &pullback, 5, &five_rows, 1, &[2, 4])?,
            vec![five_rows_in_bounds.to_vec(), vec![1.; 8]],
        );
        assert_eq!(
            execute(&linearization, &pullback, 4, &four_rows, 9, &[2, 4])?,
            vec![four_rows_clamped.to_vec(), vec![1.; 8]],
        );
        assert_eq!(
            execute(&linearization, &pullback, 5, &five_rows, 9, &[2, 4])?,
            vec![five_rows_clamped.to_vec(), vec![1.; 8]],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_slice_axis_plan_new() -> Result<(), Error> {
        let unbounded = DimensionType::new("unbounded", DimensionBounds::unbounded());
        let bounded_start = DimensionType::new("start", DimensionBounds::non_negative(Some(5))?);
        let bounded_size = DimensionType::new("size", DimensionBounds::non_negative(Some(5))?);

        assert_eq!(
            unsupported_operation(
                DynamicSliceAxisPlan::new(2, 1, &Dimension::Static(4), &bounded_start, &unbounded).unwrap_err(),
            ),
            "`dynamic_slice` size on axis 2 needs a finite upper bound",
        );

        let unbounded_input = Dimension::Dynamic(DimensionVariable::new("input", DimensionBounds::unbounded()));
        assert_eq!(
            unsupported_operation(
                DynamicSliceAxisPlan::new(1, 1, &unbounded_input, &bounded_start, &bounded_size).unwrap_err(),
            ),
            "`dynamic_slice` input on axis 1 needs a finite upper bound",
        );

        let overflowing_size = DimensionType::new("size", DimensionBounds::non_negative(Some(usize::MAX))?);
        assert_eq!(
            unsupported_operation(
                DynamicSliceAxisPlan::new(3, 2, &Dimension::Static(usize::MAX), &bounded_start, &overflowing_size)
                    .unwrap_err(),
            ),
            "`dynamic_slice` physical span overflows on axis 3",
        );

        let unit_size = DimensionType::new("size", DimensionBounds::non_negative(Some(2))?);
        assert_eq!(
            unsupported_operation(
                DynamicSliceAxisPlan::new(0, 1, &Dimension::Static(usize::MAX), &bounded_start, &unit_size)
                    .unwrap_err(),
            ),
            "`dynamic_slice` padded input size overflows on axis 0",
        );

        assert_eq!(
            DynamicSliceAxisPlan::new(0, 1, &Dimension::Static(3), &bounded_start, &bounded_size)?,
            DynamicSliceAxisPlan { size: 4, span: 4, needs_runtime_assertion: true },
        );

        let bounded_input = Dimension::Dynamic(DimensionVariable::new("input", DimensionBounds::positive(Some(5))?));
        assert_eq!(
            DynamicSliceAxisPlan::new(0, 1, &bounded_input, &bounded_start, &bounded_size)?,
            DynamicSliceAxisPlan { size: 4, span: 4, needs_runtime_assertion: true },
        );

        let proven_start = DimensionType::new("start", DimensionBounds::non_negative(Some(1))?);
        let proven_size = DimensionType::new("size", DimensionBounds::non_negative(Some(4))?);
        assert_eq!(
            DynamicSliceAxisPlan::new(0, 1, &Dimension::Static(4), &proven_start, &proven_size)?,
            DynamicSliceAxisPlan { size: 3, span: 3, needs_runtime_assertion: false },
        );
        Ok(())
    }

    #[test]
    fn test_lower_slice_start_indices() -> Result<(), Error> {
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let input_type = ArrayType::new_static(DataType::I32, [i8::MAX as usize]);
        let wider_input_type = ArrayType::new_static(DataType::I32, [i8::MAX as usize + 1]);
        let start_type = ArrayType::scalar(DataType::I8);
        let block = mlir_context.block(&[
            (input_type.lower(&mlir_context, location)?, location),
            (wider_input_type.lower(&mlir_context, location)?, location),
            (start_type.lower(&mlir_context, location)?, location),
        ]);
        let input = block.argument(0)?.as_ref();
        let wider_input = block.argument(1)?.as_ref();
        let start = block.argument(2)?.as_ref();
        let mut block_ref = block.as_ref();
        let location = location.as_ref();

        // Native clamping already resolves a uniformly typed signed start over a static input when negative starts
        // do not wrap, so the start passes through unchanged.
        let starts = lower_slice_start_indices(
            input,
            &input_type,
            &[start],
            std::slice::from_ref(&start_type),
            &[2.into()],
            false,
            &mut block_ref,
            &mlir_context,
            location,
        )?;
        assert_eq!(starts, vec![start]);

        // An extent one greater than the signed start type can represent requires normalization in `i64`.
        let starts = lower_slice_start_indices(
            wider_input,
            &wider_input_type,
            &[start],
            &[start_type],
            &[2.into()],
            false,
            &mut block_ref,
            &mlir_context,
            location,
        )?;
        assert_eq!(starts[0].r#type()?, ArrayType::scalar(DataType::I64).lower(&mlir_context, location)?.as_ref());

        // Every input axis needs exactly one start.
        assert!(matches!(
            lower_slice_start_indices(
                input,
                &input_type,
                &[],
                &[],
                &[2.into()],
                true,
                &mut block_ref,
                &mlir_context,
                location,
            ),
            Err(Error::Core(error)) if matches!(
                error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
            ),
        ));
        Ok(())
    }
}
