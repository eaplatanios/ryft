use ryft_core::macros::check_count;

use ryft_core::{
    Array as CoreArray, ArrayType, ConstantOperation, DataType, Dimension, DimensionError, FillLikeOperation,
    IotaLikeOperation, IotaOperation, Memory, OneLikeOperation, OneOperation, Operation, ProgramError, Shape,
    TypeError, ZeroLikeOperation, ZeroOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::lowering::values::ArrayLiteralLoweringExtension;
use crate::operations::assertions::lower_output_extent_validation;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, DimensionExtension, Error, LowerableOperation, LoweringContext,
    LoweringError, MemberLowerableOperation, MemoryLoweringExtension, OpenDimensions, ProgramLoweringOperation, Type,
};

impl LowerableOperation for ConstantOperation<CoreArray> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 0, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        let constant_value =
            self.value().lower_constant(&mut context.block(), context.mlir_context(), context.location())?;
        Ok(vec![constant_value])
    }
}

impl LowerableOperation for FillLikeOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // The exemplar only provides the logical sizes of the dynamic axes, so the scalar is broadcast to the
        // statically shaped physical allocation, like the static `fill`.
        let physical_type = output_types[0].physical_bound_type()?;
        let physical_tensor_type = context.lower_tensor_type(&physical_type)?;
        let value = self.value().lower_constant(&mut context.block(), context.mlir_context(), context.location())?;
        let result = context.block().append_operation(stable_hlo::broadcast(
            value,
            physical_tensor_type,
            &[],
            context.location(),
        )?)?;
        let result = result.result(0)?.as_ref();

        lower_exemplar_shape(
            context,
            result,
            input_values[0],
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl LowerableOperation for IotaOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 0, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        let result = lower_iota(
            &output_types[0],
            self.dimension(),
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let result = match output_types[0].memory() {
            Memory::Device => result,
            memory => {
                memory.lower_transfer(&[result], &mut context.block(), context.mlir_context(), context.location())?[0]
            }
        };
        lower_constructor_sharding_constraint(
            context,
            vec![result],
            output_types.first(),
            &mut context.block(),
            context.location(),
        )
    }
}

impl MemberLowerableOperation<Type> for IotaOperation<ArrayType> {
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let input_values =
            dynamic_constructor_inputs(context, self.name(), self.r#type(), input_values, input_types, output_types)?;
        let block = &mut context.block();
        let (output_type, physical_type) = dynamic_constructor_types(self.name(), input_values.len(), output_types)?;
        let result = lower_iota(&physical_type, self.dimension(), block, mlir_context, location)?;

        // The declared memory applies to the allocation at the bounds, like for the other dynamic constructors.
        let result = match physical_type.memory() {
            Memory::Device => result,
            memory => memory.lower_transfer(&[result], block, mlir_context, location)?[0],
        };

        let result = refine_dynamic_constructor_result(
            result,
            &input_values,
            &output_type,
            physical_type,
            block,
            mlir_context,
            location,
        )?;

        lower_constructor_sharding_constraint(context, result, Some(&output_type), &mut context.block(), location)
    }
}

impl LowerableOperation for IotaLikeOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // Coordinates do not depend on the extent of their axis, so the coordinates of the physical allocation are
        // correct inside every logical size that the exemplar provides.
        let physical_type = output_types[0].physical_bound_type()?;
        let result = lower_iota(
            &physical_type,
            self.dimension(),
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        lower_exemplar_shape(
            context,
            result,
            input_values[0],
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl LowerableOperation for OneOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 0, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        let output_type = &output_types[0];
        let result = output_type.lower_i64_splat_in_declared_memory(1, &mut context.block(), context.location())?;
        lower_constructor_sharding_constraint(
            context,
            vec![result],
            Some(output_type),
            &mut context.block(),
            context.location(),
        )
    }
}

impl MemberLowerableOperation<Type> for OneOperation<ArrayType> {
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let input_values =
            dynamic_constructor_inputs(context, self.name(), self.r#type(), input_values, input_types, output_types)?;
        let block = &mut context.block();
        let result =
            lower_dynamic_constructor(self.name(), 1, &input_values, output_types, block, mlir_context, location)?;
        let output_type = match output_types {
            [Type::Array(output_type)] => Some(output_type),
            _ => None,
        };
        lower_constructor_sharding_constraint(context, result, output_type, &mut context.block(), location)
    }
}

impl LowerableOperation for OneLikeOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        lower_like_constant(
            context,
            input_values,
            output_types,
            1,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl LowerableOperation for ZeroOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 0, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        let output_type = &output_types[0];
        let result = output_type.lower_i64_splat_in_declared_memory(0, &mut context.block(), context.location())?;
        lower_constructor_sharding_constraint(
            context,
            vec![result],
            Some(output_type),
            &mut context.block(),
            context.location(),
        )
    }
}

impl MemberLowerableOperation<Type> for ZeroOperation<ArrayType> {
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let input_values =
            dynamic_constructor_inputs(context, self.name(), self.r#type(), input_values, input_types, output_types)?;
        let block = &mut context.block();
        let result =
            lower_dynamic_constructor(self.name(), 0, &input_values, output_types, block, mlir_context, location)?;
        let output_type = match output_types {
            [Type::Array(output_type)] => Some(output_type),
            _ => None,
        };
        lower_constructor_sharding_constraint(context, result, output_type, &mut context.block(), location)
    }
}

impl LowerableOperation for ZeroLikeOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        lower_like_constant(
            context,
            input_values,
            output_types,
            0,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

/// Derives the declared and statically bounded physical types shared by dynamic array constructors. The physical type
/// replaces each dynamic dimension of the single output type with its largest admitted extent.
///
/// # Errors
///
/// Returns [`ProgramError::InvalidOutputCount`] unless there is exactly one output type,
/// [`ProgramError::InvalidInputCount`] unless `input_count` equals the number of dynamic dimensions of that type,
/// [`LoweringError::UnsupportedOperation`] when a dynamic dimension has no finite upper bound, and
/// [`DimensionError::ExtentExceedsBackendWidth`] when a bound does not fit in an `i32`.
pub(crate) fn dynamic_constructor_types(
    name: &str,
    input_count: usize,
    output_types: &[Type],
) -> Result<(ArrayType, ArrayType), Error> {
    let [output_type] = output_types else {
        return Err(ProgramError::InvalidOutputCount { expected: 1, actual: output_types.len() }.into());
    };
    let output_type = <&ArrayType>::try_from(output_type)?;

    let dynamic_count = output_type
        .shape()
        .dimensions()
        .iter()
        .filter(|dimension| matches!(dimension, Dimension::Dynamic(_)))
        .count();
    if input_count != dynamic_count {
        return Err(ProgramError::InvalidInputCount { expected: dynamic_count, actual: input_count }.into());
    }

    let physical_dimensions = output_type
        .shape()
        .dimensions()
        .iter()
        .map(|dimension| match dimension {
            Dimension::Static(extent) => Ok(Dimension::Static(*extent)),
            Dimension::Dynamic(variable) => {
                let bound = dimension.stable_hlo_dynamic_bound().ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: name.to_string(),
                        reason: format!(
                            "`{name}` output dimension `{variable}` needs a finite upper bound for physical buffer \
                             allocation",
                        ),
                    })
                })?;
                i32::try_from(bound).map_err(|_| DimensionError::ExtentExceedsBackendWidth {
                    value: bound,
                    maximum: i32::MAX as usize,
                })?;
                Ok(Dimension::Static(bound))
            }
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let physical_type = output_type.clone().with_shape(Shape::new(physical_dimensions));

    Ok((output_type.clone(), physical_type))
}

/// Refines one statically bounded constructor output from its compact first-class dimension inputs. `result` must have
/// the type `refined_type`, which is the physical type that [`dynamic_constructor_types`] derives from `output_type`.
/// This function constrains `result` to the layout of that type and then attaches the runtime extent of each dynamic
/// dimension of `output_type` from `input_values`, which must hold one scalar extent per dynamic dimension, in axis
/// order.
///
/// # Errors
///
/// Returns [`ProgramError::InvalidInputCount`] when `input_values` has fewer entries than `output_type` has dynamic
/// dimensions, and propagates layout and MLIR construction errors.
pub(crate) fn refine_dynamic_constructor_result<'b, 'c: 'b, 't: 'c>(
    mut result: ValueRef<'b, 'c, 't>,
    input_values: &[ValueRef<'b, 'c, 't>],
    output_type: &ArrayType,
    mut refined_type: ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    result = refined_type.lower_layout_constraint(result, block, location)?;
    let i32_scalar_type = mlir_context.tensor_type(mlir_context.signless_integer_type(32), &[], None, location)?;

    // The dimension inputs are compact (i.e., one per dynamic axis, in axis order), so advance the input iterator only
    // when a dynamic axis is encountered rather than indexing by the physical axis number.
    let dynamic_count = output_type
        .shape()
        .dimensions()
        .iter()
        .filter(|dimension| matches!(dimension, Dimension::Dynamic(_)))
        .count();

    let mut inputs = input_values.iter();
    for (axis, dimension) in output_type.shape().dimensions().iter().cloned().enumerate() {
        if !matches!(dimension, Dimension::Dynamic(_)) {
            continue;
        }

        let Some(input) = inputs.next() else {
            return Err(ProgramError::InvalidInputCount { expected: dynamic_count, actual: input_values.len() }.into());
        };

        let extent = block.append_operation(stable_hlo::convert(*input, i32_scalar_type, location)?)?;
        let extent = extent.result(0)?.as_ref();
        let mut dimensions = refined_type.shape().dimensions().to_vec();
        dimensions[axis] = dimension;
        refined_type = refined_type.with_shape(Shape::new(dimensions));

        let refined_tensor_type = refined_type.lower(mlir_context, location)?;
        let operation = block.append_operation(stable_hlo::set_dimension_size(
            result,
            extent,
            refined_tensor_type,
            axis,
            location,
        )?)?;

        result = operation.result(0)?.as_ref();
    }

    Ok(vec![result])
}

/// Finishes a constructor whose output takes the type and the runtime shape of an exemplar. `result` must have the
/// [`ArrayTypeExtension::physical_bound_type`] of `output_type`, because allocation uses the declared bounds. This
/// function applies the declared memory placement and layout to that allocation, restores the logical size of each
/// dynamic axis from `exemplar`, including zero extents, and constrains the result to its declared sharding, if any.
fn lower_exemplar_shape<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    result: ValueRef<'b, 'c, 't>,
    exemplar: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let physical_type = output_type.physical_bound_type()?;
    let result = match physical_type.memory() {
        Memory::Device => result,
        memory => memory.lower_transfer(&[result], block, mlir_context, location)?[0],
    };

    let result = physical_type.lower_layout_constraint(result, block, location)?;
    let sources = (0..output_type.rank()).map(|axis| (exemplar, axis)).collect::<Vec<_>>();
    let result = output_type.restore_dynamic_dimensions(result, &sources, block, mlir_context, location)?;
    let result = match output_type.sharding() {
        Some(sharding) => {
            lowering_context.lower_sharding_constraint(sharding, result, OpenDimensions::All, block, location)?
        }
        None => result,
    };

    Ok(vec![result])
}

/// Emits the coordinates of the statically shaped `array_type` along `dimension`, which increase from zero.
/// StableHLO's [`iota`](https://openxla.org/stablehlo/spec#iota) has no one-bit result type, so [`DataType::I1`] and
/// [`DataType::U1`] coordinates count in `ui8` and keep only their low bit. That bit is the two's complement narrowing
/// of each coordinate, and converting the masked carrier to the `i1` representation of both data types is exact,
/// because it maps a nonzero value to one. Wrapping of the carrier for long axes preserves the low bit.
fn lower_iota<'b, 'c: 'b, 't: 'c>(
    array_type: &ArrayType,
    dimension: usize,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let tensor_type = array_type.lower(mlir_context, location)?;
    if !matches!(array_type.data_type(), DataType::I1 | DataType::U1) {
        let iota = block.append_operation(stable_hlo::iota(tensor_type, dimension, location)?)?;
        return Ok(iota.result(0)?.as_ref());
    }
    let carrier_type = ArrayType::new(DataType::U8, array_type.shape().clone());
    let carrier_tensor_type = carrier_type.lower(mlir_context, location)?;
    let iota = block.append_operation(stable_hlo::iota(carrier_tensor_type, dimension, location)?)?;
    let one = carrier_type.lower_i64_splat(1, block, location)?;
    let low_bit = block.append_operation(stable_hlo::and(iota.result(0)?.as_ref(), one, location)?)?;
    let result = block.append_operation(stable_hlo::convert(low_bit.result(0)?.as_ref(), tensor_type, location)?)?;
    Ok(result.result(0)?.as_ref())
}

/// Constrains the output of a nullary constructor (i.e., a zero, a one, or an iota) to the sharding that its type
/// declares, if any, as the constructors with an exemplar do (refer to [`lower_like_constant`] and
/// [`lower_exemplar_shape`]). Staging lowers a `zero_like` or an `iota_like` whose type is static to such a
/// constructor, so without the constraint an explicitly sharded constant would rely on sharding propagation
/// rather than keep the placement that its type declares, just as JAX's `full` keeps an explicit sharding.
fn lower_constructor_sharding_constraint<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    result: Vec<ValueRef<'b, 'c, 't>>,
    output_type: Option<&ArrayType>,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let Some(sharding) = output_type.and_then(ArrayType::sharding) else {
        return Ok(result);
    };
    check_count!("input", result, 1, ProgramError);
    let result =
        lowering_context.lower_sharding_constraint(sharding, result[0], OpenDimensions::All, block, location)?;
    Ok(vec![result])
}

/// Selects the compact first-class dimension inputs of a dynamic array constructor whose output axes remain dynamic.
/// The constructor consumes one input per dynamic axis of its declared payload type, but type inference refines every
/// axis of a dimension identity to a static extent when one of its inputs has that exact extent (e.g., an eager
/// dimension value). This function omits the inputs of refined axes after validating them. It emits runtime assertions,
/// through [`lower_output_extent_validation`], that every symbolic input of a refined axis equals the refined extent.
fn dynamic_constructor_inputs<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
    name: &str,
    declared_type: &ArrayType,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[Type],
    output_types: &[Type],
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let [output_type] = output_types else {
        return Err(ProgramError::InvalidOutputCount { expected: 1, actual: output_types.len() }.into());
    };

    let output_type = <&ArrayType>::try_from(output_type)?;
    let declared_dimensions = declared_type.shape().dimensions();
    let dynamic_count =
        declared_dimensions.iter().filter(|dimension| matches!(dimension, Dimension::Dynamic(_))).count();
    check_count!("input", input_values, dynamic_count, ProgramError);

    if declared_dimensions.len() != output_type.rank() {
        return Err(ProgramError::MalformedProgram(format!(
            "`{name}` output type `{output_type}` does not have the rank of its declared type `{declared_type}`",
        ))
        .into());
    }

    let (mut block, mlir_context, location) =
        (lowering_context.block(), lowering_context.mlir_context(), lowering_context.location());

    lower_output_extent_validation(
        name,
        std::slice::from_ref(declared_type),
        input_values,
        input_types,
        std::slice::from_ref(output_type),
        lowering_context.effect_tokens_mut(),
        &mut block,
        mlir_context,
        location,
    )?;

    let mut inputs = input_values.iter();

    Ok(declared_dimensions
        .iter()
        .zip(output_type.shape().dimensions())
        .filter_map(|(declared, output)| match declared {
            Dimension::Static(_) => None,
            Dimension::Dynamic(_) => {
                let input = *inputs.next().unwrap();
                matches!(output, Dimension::Dynamic(_)).then_some(input)
            }
        })
        .collect())
}

/// Lowers one bounded dynamic integer-valued array constructor from its compact first-class dimension inputs.
fn lower_dynamic_constructor<'b, 'c: 'b, 't: 'c>(
    name: &str,
    integer_value: i64,
    input_values: &[ValueRef<'b, 'c, 't>],
    output_types: &[Type],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let (output_type, physical_type) = dynamic_constructor_types(name, input_values.len(), output_types)?;
    let result = physical_type.lower_i64_splat_in_declared_memory(integer_value, block, location)?;
    refine_dynamic_constructor_result(result, input_values, &output_type, physical_type, block, mlir_context, location)
}

/// Lowers a zero or one with its exemplar's runtime shape.
fn lower_like_constant<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    output_types: &[ArrayType],
    integer_value: i64,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("input", input_values, 1, ProgramError);
    check_count!("output", output_types, 1, ProgramError);

    let data_type = output_types[0].data_type();
    match (integer_value, data_type) {
        (0, DataType::Token | DataType::F8E8M0FNU) => {
            return Err(ProgramError::Type(TypeError::invalid(format!(
                "data type `{data_type}` cannot represent zero",
            )))
            .into());
        }
        (1, DataType::Token | DataType::Zero) => {
            return Err(ProgramError::Type(TypeError::invalid(format!(
                "data type `{data_type}` cannot represent one",
            )))
            .into());
        }
        _ => {}
    }

    let output_type = &output_types[0];
    let result = if output_type.static_shape().is_some() {
        vec![output_type.lower_i64_splat_in_declared_memory(integer_value, block, location)?]
    } else {
        // Allocation uses the declared bounds, while logical sizes come from the exemplar, including zero extents.
        let mut dimensions = Vec::new();
        for (axis, dimension) in output_type.shape().dimensions().iter().enumerate() {
            if matches!(dimension, Dimension::Dynamic(_)) {
                let size = block.append_operation(stable_hlo::get_dimension_size(input_values[0], axis, location)?)?;
                dimensions.push(size.result(0)?.as_ref());
            }
        }

        let name = if integer_value == 0 { "zero_like" } else { "one_like" };

        lower_dynamic_constructor(
            name,
            integer_value,
            &dimensions,
            &[output_type.clone().into()],
            block,
            mlir_context,
            location,
        )?
    };

    let Some(sharding) = output_type.sharding() else {
        return Ok(result);
    };

    check_count!("input", result, 1, ProgramError);

    let result =
        lowering_context.lower_sharding_constraint(sharding, result[0], OpenDimensions::All, block, location)?;

    Ok(vec![result])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use half::{bf16, f16};
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrOperation, ArrayOperation, Complex, DimensionBounds, DimensionType, DimensionValue, DimensionVariable,
        Error as CoreError, Fill, Layout, LogicalMesh, MeshAxis, MeshAxisType, Placeholder,
        ProgramBuilder as CoreProgramBuilder, ProjectedContext, Sharding, ShardingDimension, StaticShape, TiledLayout,
        TracingContext, Typed, TypedProgram, i1, i2, i4, u1, u2, u4,
    };
    use ryft_mlir::Location;
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, test_vector_type, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::operations::assertions::ensure_assertion_handler_registered;
    use crate::sessions::tests::read_first_shard;
    use crate::tests::{cpu_client, execution_client, test_compilation_options, values_from_bytes, values_to_bytes};
    use crate::{ArrayConstant, Constant, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    #[test]
    fn test_dynamic_constructor_types() -> Result<(), Error> {
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5))?);
        let output_type = ArrayType::new(DataType::C64, Shape::new(vec![size.into(), 2.into()]));
        assert_eq!(
            dynamic_constructor_types("one_like", 1, &[output_type.clone().into()])?,
            (output_type, ArrayType::new_static(DataType::C64, [4, 2])),
        );

        let size = DimensionVariable::new("size", DimensionBounds::unbounded());
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![size.into()]));
        assert!(matches!(
            dynamic_constructor_types("zero_like", 1, &[output_type.into()]),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason
                    == "`zero_like` output dimension `size` needs a finite upper bound for physical buffer \
                        allocation",
        ));

        let bound = i32::MAX as usize + 1;
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(bound + 1))?);
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![size.into()]));
        let error = dynamic_constructor_types("one_like", 1, &[output_type.into()]).unwrap_err();
        let Error::Core(core_error) = error else { unreachable!() };
        let CoreError::Type(error) = *core_error else { unreachable!() };
        assert_eq!(
            error.downcast_custom::<DimensionError>(),
            Some(&DimensionError::ExtentExceedsBackendWidth { value: bound, maximum: i32::MAX as usize }),
        );

        // The inputs supply one extent per dynamic dimension of the single output.
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5))?);
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![size.into()]));
        assert_eq!(
            dynamic_constructor_types("zero", 0, &[output_type.into()]).err(),
            Some(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })),
        );
        assert_eq!(
            dynamic_constructor_types("zero", 0, &[]).err(),
            Some(Error::from(ProgramError::InvalidOutputCount { expected: 1, actual: 0 })),
        );
        Ok(())
    }

    #[test]
    fn test_refine_dynamic_constructor_result() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let module = context.module(location)?;
        let mut block = module.body()?;
        let extent = ArrayType::scalar(DataType::I64).lower_i64_splat(3, &mut block, location)?;
        let physical_type = ArrayType::new_static(DataType::F32, [2, 4]);
        let allocation = physical_type.lower_f64_splat(1.0, &mut block, location)?;
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5))?);
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![2.into(), size.into()]));

        // The inputs are compact, so the only input supplies the extent of axis 1 rather than of axis 0.
        let result = refine_dynamic_constructor_result(
            allocation,
            &[extent],
            &output_type,
            physical_type.clone(),
            &mut block,
            &context,
            location,
        )?;
        assert_eq!(result.len(), 1);
        assert_eq!(
            module.to_string(),
            indoc! {"
                module {
                  %c = stablehlo.constant dense<3> : tensor<i64>
                  %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x4xf32>
                  %1 = stablehlo.convert %c : (tensor<i64>) -> tensor<i32>
                  %2 = stablehlo.set_dimension_size %0, %1, dim = 1 : (tensor<2x4xf32>, tensor<i32>) -> \
                      tensor<2x?xf32, #stablehlo.bounds<?, 4>>
                }
            "},
        );

        // Missing extents are reported instead of being read past the end of the inputs.
        assert_eq!(
            refine_dynamic_constructor_result(
                allocation,
                &[],
                &output_type,
                physical_type,
                &mut block,
                &context,
                location,
            )
            .err(),
            Some(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })),
        );
        Ok(())
    }

    #[test]
    fn test_constant_operation_lower() -> Result<(), Error> {
        // Literals keep their exact element encodings through lowering and execution, including signed zeros, NaN
        // payloads, integers beyond the exact range of `f64`, one-bit and sub-byte integers, and complex components.
        let bf16_values = [bf16::from_bits(0x8000), bf16::from_bits(0x7fc1)];
        let f16_values = [f16::from_bits(0x8000), f16::from_bits(0x7e01)];
        let f32_values = [f32::from_bits(0x8000_0000), f32::from_bits(0x7fc0_1234)];
        let f64_values = [f64::from_bits(0x8000_0000_0000_0000), f64::from_bits(0x7ff8_0000_0000_1234)];
        let c64_components = [1.5f32, -2.0, f32::from_bits(0x8000_0000), f32::from_bits(0x7fc0_1234)];
        let c128_components =
            [1.5f64, -2.0, f64::from_bits(0x8000_0000_0000_0000), f64::from_bits(0x7ff8_0000_0000_1234)];
        let cases = vec![
            (CoreArray::vector(vec![true, false, true])?, vec![1u8, 0, 1]),
            (CoreArray::vector(vec![-0x1234i16, 0x2345])?, values_to_bytes(&[-0x1234i16, 0x2345])),
            (
                CoreArray::vector(vec![(1u64 << 53) + 1, u64::MAX - 1])?,
                values_to_bytes(&[(1u64 << 53) + 1, u64::MAX - 1]),
            ),
            (CoreArray::vector(bf16_values.to_vec())?, values_to_bytes(&bf16_values)),
            (CoreArray::vector(f16_values.to_vec())?, values_to_bytes(&f16_values)),
            (CoreArray::vector(f32_values.to_vec())?, values_to_bytes(&f32_values)),
            (CoreArray::vector(f64_values.to_vec())?, values_to_bytes(&f64_values)),
            (
                CoreArray::vector(vec![
                    Complex::new(c64_components[0], c64_components[1]),
                    Complex::new(c64_components[2], c64_components[3]),
                ])?,
                values_to_bytes(&c64_components),
            ),
            (
                CoreArray::vector(vec![
                    Complex::new(c128_components[0], c128_components[1]),
                    Complex::new(c128_components[2], c128_components[3]),
                ])?,
                values_to_bytes(&c128_components),
            ),
            (CoreArray::vector(vec![i1::new(-1)?, i1::new(0)?])?, vec![0x01, 0x00]),
            (CoreArray::vector(vec![i2::new(-2)?, i2::new(1)?])?, vec![0x02, 0x01]),
            (CoreArray::vector(vec![i4::new(-8)?, i4::new(7)?])?, vec![0x08, 0x07]),
            (CoreArray::vector(vec![u1::new(0)?, u1::new(1)?])?, vec![0x00, 0x01]),
            (CoreArray::vector(vec![u2::new(0)?, u2::new(3)?])?, vec![0x00, 0x03]),
            (CoreArray::vector(vec![u4::new(1)?, u4::new(15)?])?, vec![0x01, 0x0f]),
            (CoreArray::vector(Vec::<i32>::new())?, Vec::new()),
            // A rank-1 literal with a single element stays a shaped dense constant rather than becoming a rank-0
            // constant and a broadcast.
            (CoreArray::vector(vec![2.5f32])?, values_to_bytes(&[2.5f32])),
        ];

        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let outputs = cases
            .iter()
            .map(|(literal, _)| {
                let constant = ConstantOperation::new(literal.clone());
                Ok(builder.add_instruction(constant, Vec::new(), Vec::new(), None)?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, Vec::new(), vec![Placeholder; cases.len()])?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main() -> (tensor<3xi1>, tensor<2xi16>, tensor<2xui64>, tensor<2xbf16>, tensor<2xf16>, \
                      tensor<2xf32>, tensor<2xf64>, tensor<2xcomplex<f32>>, tensor<2xcomplex<f64>>, tensor<2xi1>, \
                      tensor<2xi2>, tensor<2xi4>, tensor<2xi1>, tensor<2xui2>, tensor<2xui4>, tensor<0xi32>, \
                      tensor<1xf32>) {
                    %c = stablehlo.constant dense<[true, false, true]> : tensor<3xi1>
                    %c_0 = stablehlo.constant dense<[-4660, 9029]> : tensor<2xi16>
                    %c_1 = stablehlo.constant dense<[9007199254740993, 18446744073709551614]> : tensor<2xui64>
                    %cst = stablehlo.constant dense<[-0.000000e+00, 0x7FC1]> : tensor<2xbf16>
                    %cst_2 = stablehlo.constant dense<[-0.000000e+00, 0x7E01]> : tensor<2xf16>
                    %cst_3 = stablehlo.constant dense<[-0.000000e+00, 0x7FC01234]> : tensor<2xf32>
                    %cst_4 = stablehlo.constant dense<[-0.000000e+00, 0x7FF8000000001234]> : tensor<2xf64>
                    %cst_5 = stablehlo.constant dense<[(1.500000e+00,-2.000000e+00), (-0.000000e+00,0x7FC01234)]> : \
                        tensor<2xcomplex<f32>>
                    %cst_6 = stablehlo.constant dense<[(1.500000e+00,-2.000000e+00), \
                        (-0.000000e+00,0x7FF8000000001234)]> : tensor<2xcomplex<f64>>
                    %c_7 = stablehlo.constant dense<[true, false]> : tensor<2xi1>
                    %c_8 = stablehlo.constant dense<[-2, 1]> : tensor<2xi2>
                    %c_9 = stablehlo.constant dense<[-8, 7]> : tensor<2xi4>
                    %c_10 = stablehlo.constant dense<[false, true]> : tensor<2xi1>
                    %c_11 = stablehlo.constant dense<[0, 3]> : tensor<2xui2>
                    %c_12 = stablehlo.constant dense<[1, 15]> : tensor<2xui4>
                    %c_13 = stablehlo.constant dense<> : tensor<0xi32>
                    %cst_14 = stablehlo.constant dense<2.500000e+00> : tensor<1xf32>
                    return %c, %c_0, %c_1, %cst, %cst_2, %cst_3, %cst_4, %cst_5, %cst_6, %c_7, %c_8, %c_9, %c_10, \
                        %c_11, %c_12, %c_13, %cst_14 : tensor<3xi1>, tensor<2xi16>, tensor<2xui64>, tensor<2xbf16>, \
                        tensor<2xf16>, tensor<2xf32>, tensor<2xf64>, tensor<2xcomplex<f32>>, tensor<2xcomplex<f64>>, \
                        tensor<2xi1>, tensor<2xi2>, tensor<2xi4>, tensor<2xi1>, tensor<2xui2>, tensor<2xui4>, \
                        tensor<0xi32>, tensor<1xf32>
                  }
                }
            "},
        );

        let client = cpu_client(1);
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let mut executions = executable
            .execute(vec![ExecutionDeviceInputs::default()], Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?;

        let outputs = executions.remove(0).outputs;
        assert_eq!(outputs.len(), cases.len());
        for (output, (literal, expected)) in outputs.into_iter().zip(cases) {
            let actual = output.copy_to_host(None)?.r#await()?;
            assert_eq!(actual, expected, "executed literal type {}", literal.r#type());
        }
        Ok(())
    }

    #[test]
    fn test_constant_operation_lower_memory_placement() -> Result<(), Error> {
        for (memory, expected) in [
            (
                Memory::Device,
                indoc! {"
                    module {
                      func.func @main() -> tensor<4xf32> {
                        %cst = stablehlo.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]> : \
                            tensor<4xf32>
                        return %cst : tensor<4xf32>
                      }
                    }
                "},
            ),
            (
                Memory::Host { pinned: true },
                indoc! {"
                    module {
                      func.func @main() -> (tensor<4xf32> {mhlo.memory_kind = \"pinned_host\"}) {
                        %cst = stablehlo.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]> : \
                            tensor<4xf32>
                        %0 = stablehlo.custom_call @annotate_device_placement(%cst) {backend_config = \"\", \
                            has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                            \"pinned_host\"}} : (tensor<4xf32>) -> tensor<4xf32>
                        return %0 : tensor<4xf32>
                      }
                    }
                "},
            ),
            (
                Memory::Host { pinned: false },
                indoc! {"
                    module {
                      func.func @main() -> (tensor<4xf32> {mhlo.memory_kind = \"unpinned_host\"}) {
                        %cst = stablehlo.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]> : \
                            tensor<4xf32>
                        %0 = stablehlo.custom_call @annotate_device_placement(%cst) {backend_config = \"\", \
                            has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                            \"unpinned_host\"}} : (tensor<4xf32>) -> tensor<4xf32>
                        return %0 : tensor<4xf32>
                      }
                    }
                "},
            ),
        ] {
            let value =
                CoreArray::from_elements::<f32>(test_vector_type(4).with_memory(memory), &[1.0, 2.0, 3.0, 4.0])?;
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let output = builder.add_instruction(ConstantOperation::new(value), Vec::new(), Vec::new(), None)?[0];
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder])?;

            let stablehlo = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
            assert_eq!(stablehlo, expected);
        }
        Ok(())
    }

    #[test]
    fn test_constant_operation_lower_scalar_fill() -> Result<(), Error> {
        // A staged `fill` embeds its value as a rank-0 constant in the declared memory and broadcasts that constant
        // to the requested shape, so a rank-0 fill is the constant alone.
        for (memory, (expected_vector, expected_scalar)) in [
            (
                Memory::Device,
                (
                    indoc! {"
                        module {
                          func.func @main() -> tensor<4xf32> {
                            %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                            %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                            return %0 : tensor<4xf32>
                          }
                        }
                    "},
                    indoc! {"
                        module {
                          func.func @main() -> tensor<f32> {
                            %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                            return %cst : tensor<f32>
                          }
                        }
                    "},
                ),
            ),
            (
                Memory::Host { pinned: true },
                (
                    indoc! {"
                        module {
                          func.func @main() -> (tensor<4xf32> {mhlo.memory_kind = \"pinned_host\"}) {
                            %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                            %0 = stablehlo.custom_call @annotate_device_placement(%cst) {backend_config = \"\", \
                                has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                                \"pinned_host\"}} : (tensor<f32>) -> tensor<f32>
                            %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4xf32>
                            return %1 : tensor<4xf32>
                          }
                        }
                    "},
                    indoc! {"
                        module {
                          func.func @main() -> (tensor<f32> {mhlo.memory_kind = \"pinned_host\"}) {
                            %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                            %0 = stablehlo.custom_call @annotate_device_placement(%cst) {backend_config = \"\", \
                                has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                                \"pinned_host\"}} : (tensor<f32>) -> tensor<f32>
                            return %0 : tensor<f32>
                          }
                        }
                    "},
                ),
            ),
            (
                Memory::Host { pinned: false },
                (
                    indoc! {"
                        module {
                          func.func @main() -> (tensor<4xf32> {mhlo.memory_kind = \"unpinned_host\"}) {
                            %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                            %0 = stablehlo.custom_call @annotate_device_placement(%cst) {backend_config = \"\", \
                                has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                                \"unpinned_host\"}} : (tensor<f32>) -> tensor<f32>
                            %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4xf32>
                            return %1 : tensor<4xf32>
                          }
                        }
                    "},
                    indoc! {"
                        module {
                          func.func @main() -> (tensor<f32> {mhlo.memory_kind = \"unpinned_host\"}) {
                            %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                            %0 = stablehlo.custom_call @annotate_device_placement(%cst) {backend_config = \"\", \
                                has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                                \"unpinned_host\"}} : (tensor<f32>) -> tensor<f32>
                            return %0 : tensor<f32>
                          }
                        }
                    "},
                ),
            ),
        ] {
            let context = TracingContext::<ArrayConstant, ArrayOperation<ArrayConstant>>::new();
            let output_type = test_vector_type(4).with_memory(memory);
            let output = context.fill(&output_type, 2.5f64)?;
            assert_eq!(*output.r#type(), output_type);
            let program = context.builder().borrow().clone().build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output.atom_id()?],
                Vec::new(),
                vec![Placeholder],
            )?;

            let stablehlo = unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
            assert_eq!(stablehlo, expected_vector);

            let context = TracingContext::<ArrayConstant, ArrayOperation<ArrayConstant>>::new();
            let output_type = ArrayType::scalar(DataType::F32).with_memory(memory);
            let output = context.fill(&output_type, 2.5f64)?;
            assert_eq!(*output.r#type(), output_type);
            let program = context.builder().borrow().clone().build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output.atom_id()?],
                Vec::new(),
                vec![Placeholder],
            )?;
            let stablehlo = unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
            assert_eq!(stablehlo, expected_scalar);
        }
        Ok(())
    }

    #[test]
    fn test_constant_operation_lower_scalar_fill_execution() -> Result<(), Error> {
        // An eager `fill` executes the same rank-0 constant and broadcast in every memory space.
        let client = cpu_client(1);
        let context = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build()?);

        for memory in [Memory::Device, Memory::Host { pinned: true }, Memory::Host { pinned: false }] {
            let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)])).with_memory(memory);

            let output = context.fill(&r#type, 2.5f64)?;

            assert_eq!(output.r#type().memory(), memory);
            assert_eq!(output.shape(), StaticShape::new(vec![3]));
            assert_eq!(read_first_shard::<f32>(client, &output), vec![2.5, 2.5, 2.5]);
        }

        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]));
        let value = Complex::new(1.5f64, -2.0f64);
        let output = context.fill(&r#type, value)?;
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.5, 1.5]);

        // A complex fill value lowers as two real part splats composed through `stablehlo.complex`, and a `c64`
        // buffer's bytes are the interleaved `f32` real and imaginary parts of its elements.
        let r#type = ArrayType::new(DataType::C64, Shape::new(vec![Dimension::Static(2)]));
        let value = Complex::new(1.5f32, -2.0f32);
        let output = context.fill(&r#type, value)?;

        assert_eq!(output.shape(), StaticShape::new(vec![2]));
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.5, -2.0, 1.5, -2.0]);

        // Integer literals remain exact through conversion and scalar constant lowering, including values that
        // cannot be represented exactly by the floating-point intermediary used for floating-point constants.
        let r#type = ArrayType::new(DataType::U64, Shape::new(vec![Dimension::Static(2)]));
        let value = u64::MAX - 1;
        let output = context.fill(&r#type, value)?;
        assert_eq!(read_first_shard::<u64>(client, &output), vec![value, value]);
        Ok(())
    }

    #[test]
    fn test_fill_like_operation_lower() -> Result<(), Error> {
        // A static exemplar provides no runtime sizes, so the fill only keeps the sharding of its type.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type =
            test_vector_type(4).with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let fill = FillLikeOperation::<ArrayType>::new(CoreArray::scalar(2.5f32)?)?;
        let fill = builder.add_instruction(fill, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![fill],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_iota_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let iota = IotaOperation::new(ArrayType::new_static(DataType::I32, [2, 3]), 1)?;
        let output = builder.add_instruction(ArrayOperation::Iota(iota), Vec::new(), Vec::new(), None)?[0];
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], Vec::new(), vec![Placeholder])?;
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {"
                module {
                  func.func @main() -> tensor<2x3xi32> {
                    %0 = stablehlo.iota dim = 1 : tensor<2x3xi32>
                    return %0 : tensor<2x3xi32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_iota_operation_lower_one_bit() -> Result<(), Error> {
        // StableHLO's `iota` has no one-bit result type, so one-bit coordinates count in a wider carrier and keep only
        // their low bit, which is the two's complement narrowing of the coordinates for both signedness variants.
        let mut builder = ProgramBuilder::new();
        let signed = IotaOperation::new(ArrayType::new_static(DataType::I1, [4]), 0)?;
        let signed = builder.add_instruction(ArrayOperation::Iota(signed), Vec::new(), Vec::new(), None)?[0];
        let unsigned = IotaOperation::new(ArrayType::new_static(DataType::U1, [2, 2]), 1)?;
        let unsigned = builder.add_instruction(ArrayOperation::Iota(unsigned), Vec::new(), Vec::new(), None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![signed, unsigned],
            Vec::new(),
            vec![Placeholder; 2],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main() -> (tensor<4xi1>, tensor<2x2xi1>) {
                    %0 = stablehlo.iota dim = 0 : tensor<4xui8>
                    %c = stablehlo.constant dense<1> : tensor<ui8>
                    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui8>) -> tensor<4xui8>
                    %2 = stablehlo.and %0, %1 : tensor<4xui8>
                    %3 = stablehlo.convert %2 : (tensor<4xui8>) -> tensor<4xi1>
                    %4 = stablehlo.iota dim = 1 : tensor<2x2xui8>
                    %c_0 = stablehlo.constant dense<1> : tensor<ui8>
                    %5 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<ui8>) -> tensor<2x2xui8>
                    %6 = stablehlo.and %4, %5 : tensor<2x2xui8>
                    %7 = stablehlo.convert %6 : (tensor<2x2xui8>) -> tensor<2x2xi1>
                    return %3, %7 : tensor<4xi1>, tensor<2x2xi1>
                  }
                }
            "},
        );

        let client = cpu_client(1);
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let execution = executable
            .execute(vec![ExecutionDeviceInputs::default()], Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?
            .remove(0);
        let outputs = execution
            .outputs
            .iter()
            .map(|output| Ok(output.copy_to_host(None)?.r#await()?))
            .collect::<Result<Vec<_>, Error>>()?;
        assert_eq!(outputs, vec![vec![0u8, 1, 0, 1], vec![0u8, 1, 0, 1]]);
        Ok(())
    }

    #[test]
    fn test_iota_operation_lower_in_parent() -> Result<(), Error> {
        // The coordinates of the allocation at the bounds are correct inside every runtime extent.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(3))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let iota = ArrayIrOperation::<ArrayConstant>::Iota(IotaOperation::new(output_type.clone(), 0)?);
        let output = builder.add_instruction(iota, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&[ArrayType::scalar(DataType::I64)])
                .with_output_types(&[output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>) {
                    %0 = stablehlo.iota dim = 0 : tensor<2xf64>
                    %1 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %1, dim = 0 : (tensor<2xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<2>>
                    %3 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?xf64, #stablehlo.bounds<2>>) -> \
                        tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    return %2, %4 : tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>
                  }
                }
            "},
        );
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[MixedValue::Dimension(2)], &[], None)?,
            vec![MixedValue::Array(vec![0.0, 1.0], vec![2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_iota_operation_lower_in_parent_memory_placement() -> Result<(), Error> {
        // The declared memory applies to the allocation at the bounds, before the logical extent is attached to it.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(3))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]))
            .with_memory(Memory::Host { pinned: true });
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let iota = ArrayIrOperation::<ArrayConstant>::Iota(IotaOperation::new(output_type.clone(), 0)?);
        let output = builder.add_instruction(iota, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&[ArrayType::scalar(DataType::I64)])
                .with_output_types(&[output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?xf64, #stablehlo.bounds<2>> {mhlo.memory_kind = \
                      \"pinned_host\"}, tensor<i64>) {
                    %0 = stablehlo.iota dim = 0 : tensor<2xf64>
                    %1 = stablehlo.custom_call @annotate_device_placement(%0) {backend_config = \"\", \
                        has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                        \"pinned_host\"}} : (tensor<2xf64>) -> tensor<2xf64>
                    %2 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %3 = stablehlo.set_dimension_size %1, %2, dim = 0 : (tensor<2xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<2>>
                    %4 = stablehlo.get_dimension_size %3, dim = 0 : (tensor<?xf64, #stablehlo.bounds<2>>) -> \
                        tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    return %3, %5 : tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_iota_like_operation_lower() -> Result<(), Error> {
        // A static exemplar provides no runtime sizes, so the coordinates only keep the sharding of their type.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type =
            test_vector_type(4).with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let iota = IotaLikeOperation::<ArrayType>::new(0, DataType::I64)?;
        let iota = builder.add_instruction(iota, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![iota],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xi64> {
                    %0 = stablehlo.iota dim = 0 : tensor<4xi64>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xi64>
                    return %1 : tensor<4xi64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_one_operation_lower() -> Result<(), Error> {
        // A complex one has a zero imaginary component.
        let mut builder = ProgramBuilder::new();
        let one = OneOperation::new(ArrayType::new_static(DataType::C64, [2]));
        let output = builder.add_instruction(one, Vec::new(), Vec::new(), None)?[0];
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], Vec::new(), vec![Placeholder])?;
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {"
                module {
                  func.func @main() -> tensor<2xcomplex<f32>> {
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %0 = stablehlo.complex %cst, %cst_0 : tensor<complex<f32>>
                    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
                    return %1 : tensor<2xcomplex<f32>>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_one_operation_lower_in_parent() -> Result<(), Error> {
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(3))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let one = ArrayIrOperation::<ArrayConstant>::One(OneOperation::new(output_type.clone()));
        let output = builder.add_instruction(one, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&[ArrayType::scalar(DataType::I64)])
                .with_output_types(&[output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>) {
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<2xf64>
                    %1 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %1, dim = 0 : (tensor<2xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<2>>
                    %3 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?xf64, #stablehlo.bounds<2>>) -> \
                        tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    return %2, %4 : tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>
                  }
                }
            "},
        );
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[MixedValue::Dimension(2)], &[], None)?,
            vec![MixedValue::Array(vec![1.0, 1.0], vec![2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_one_like_operation_lower_rejects_zero_data_type() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        // A data type that cannot represent the constant is rejected during inference, before lowering.
        assert_eq!(
            builder.add_instruction(OneLikeOperation::new(), Vec::new(), vec![input], None),
            Err(ProgramError::Type(TypeError::invalid("data type `zero` cannot represent one"))),
        );
        Ok(())
    }

    #[test]
    fn test_zero_operation_lower() -> Result<(), Error> {
        // A zero of a sharded type, which staging produces for a `zero_like` of a static type, keeps the sharding of
        // its type through a constraint, as a `zero_like` of the same type does. A zero of an unsharded type has no
        // constraint.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let unsharded_type = ArrayType::new_static(DataType::F32, [4]);
        let sharded_type = unsharded_type
            .clone()
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        for (output_type, expected) in [
            (
                unsharded_type,
                indoc! {"
                    module {
                      func.func @main() -> tensor<4xf32> {
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                        %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        return %0 : tensor<4xf32>
                      }
                    }
                "},
            ),
            (
                sharded_type,
                indoc! {"
                    module {
                      sdy.mesh @mesh = <[\"x\"=2]>
                      func.func @main() -> tensor<4xf32> {
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                        %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{\"x\"}]> : tensor<4xf32>
                        return %1 : tensor<4xf32>
                      }
                    }
                "},
            ),
        ] {
            let mut builder = ProgramBuilder::new();
            let output = builder.add_instruction(ZeroOperation::new(output_type), Vec::new(), Vec::new(), None)?[0];
            let program =
                builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], Vec::new(), vec![Placeholder])?;
            let options = ProgramLoweringOptions::new().without_pruning().without_boundary_shardings();
            assert_eq!(unproject_plain_program(program).to_rendered_mlir("main", &options)?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_zero_operation_lower_zero_data_type() -> Result<(), Error> {
        let output_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let output = builder.add_instruction(ZeroOperation::new(output_type), Vec::new(), Vec::new(), None)?[0];
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], Vec::new(), vec![Placeholder])?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;

        // Static arrays of the zero data type are erased at the executable boundary. Inside the program the zero is an
        // `i1` tensor.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main() {
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<3xi1>
                    return
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_zero_operation_lower_in_parent() -> Result<(), Error> {
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(3))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let zero = ArrayIrOperation::<ArrayConstant>::Zero(ZeroOperation::new(output_type.clone()));
        let output = builder.add_instruction(zero, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&[ArrayType::scalar(DataType::I64)])
                .with_output_types(&[output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<2xf64>
                    %1 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %1, dim = 0 : (tensor<2xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<2>>
                    %3 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?xf64, #stablehlo.bounds<2>>) -> \
                        tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    return %2, %4 : tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>
                  }
                }
            "},
        );
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[MixedValue::Dimension(2)], &[], None)?,
            vec![MixedValue::Array(vec![0.0, 0.0], vec![2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_zero_operation_lower_in_parent_sharded() -> Result<(), Error> {
        // A member zero of a static sharded type keeps the sharding of its type like the array family zero does, and a
        // member zero of an unsharded type has no constraint.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let unsharded_type = ArrayType::new_static(DataType::F32, [4]);
        let sharded_type = unsharded_type
            .clone()
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        for (output_type, expected) in [
            (
                unsharded_type,
                indoc! {"
                    module {
                      func.func @main() -> tensor<4xf32> {
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                        %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        return %0 : tensor<4xf32>
                      }
                    }
                "},
            ),
            (
                sharded_type,
                indoc! {"
                    module {
                      sdy.mesh @mesh = <[\"x\"=2]>
                      func.func @main() -> tensor<4xf32> {
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                        %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{\"x\"}]> : tensor<4xf32>
                        return %1 : tensor<4xf32>
                      }
                    }
                "},
            ),
        ] {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let zero = ArrayIrOperation::<ArrayConstant>::Zero(ZeroOperation::new(output_type));
            let output = builder.add_instruction(zero, Vec::new(), Vec::new(), None)?[0];
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder])?;
            let options = ProgramLoweringOptions::new().without_pruning().without_boundary_shardings();
            assert_eq!(program.to_rendered_mlir("main", &options)?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_zero_operation_lower_in_parent_memory_placement() -> Result<(), Error> {
        // The declared memory applies to the allocation at the bounds, before the logical extent is attached to it.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(3))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]))
            .with_memory(Memory::Host { pinned: true });
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let zero = ArrayIrOperation::<ArrayConstant>::Zero(ZeroOperation::new(output_type.clone()));
        let output = builder.add_instruction(zero, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&[ArrayType::scalar(DataType::I64)])
                .with_output_types(&[output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?xf64, #stablehlo.bounds<2>> {mhlo.memory_kind = \
                      \"pinned_host\"}, tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<2xf64>
                    %1 = stablehlo.custom_call @annotate_device_placement(%0) {backend_config = \"\", \
                        has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \
                        \"pinned_host\"}} : (tensor<2xf64>) -> tensor<2xf64>
                    %2 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %3 = stablehlo.set_dimension_size %1, %2, dim = 0 : (tensor<2xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<2>>
                    %4 = stablehlo.get_dimension_size %3, dim = 0 : (tensor<?xf64, #stablehlo.bounds<2>>) -> \
                        tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    return %3, %5 : tensor<?xf64, #stablehlo.bounds<2>>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_zero_like_operation_lower_rejects_f8e8m0fnu() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        // A data type that cannot represent the constant is rejected during inference, before lowering.
        assert_eq!(
            builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None),
            Err(ProgramError::Type(TypeError::invalid("data type `f8e8m0fnu` cannot represent zero"))),
        );
        Ok(())
    }

    #[test]
    fn test_lower_exemplar_shape() -> Result<(), Error> {
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", Some(5)), Dimension::Static(2)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let fill = FillLikeOperation::<ArrayType>::new(CoreArray::scalar(2.5f32)?)?;
        let fill = builder.add_instruction(fill, Vec::new(), vec![input], None)?[0];
        let iota = IotaLikeOperation::<ArrayType>::new(0, DataType::I32)?;
        let iota = builder.add_instruction(iota, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![fill, iota],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x2xf32>, %arg1: tensor<i32>) -> (tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<?x2xi32, #stablehlo.bounds<4, ?>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x2xf32>, tensor<i32>) -> tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %cst = stablehlo.constant dense<2.500000e+00> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
                    %2 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %3 = stablehlo.set_dimension_size %1, %2, dim = 0 : (tensor<4x2xf32>, tensor<i32>) -> tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %4 = stablehlo.iota dim = 0 : tensor<4x2xi32>
                    %5 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %5, dim = 0 : (tensor<4x2xi32>, tensor<i32>) -> tensor<?x2xi32, #stablehlo.bounds<4, ?>>
                    %7:2 = stablehlo.optimization_barrier %3, %6 : tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<?x2xi32, #stablehlo.bounds<4, ?>>
                    %8 = stablehlo.get_dimension_size %3, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %9 = stablehlo.convert %8 : (tensor<i32>) -> tensor<i64>
                    %10 = stablehlo.get_dimension_size %6, dim = 0 : (tensor<?x2xi32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %11 = stablehlo.convert %10 : (tensor<i32>) -> tensor<i64>
                    return %7#0, %7#1, %9, %11 : tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<?x2xi32, #stablehlo.bounds<4, ?>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_exemplar_shape_execution() -> Result<(), Error> {
        // One compiled program serves every runtime extent of the exemplar, including an empty one, and the
        // exemplar's elements never reach the outputs.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(5))?);
        let exemplar_type = ArrayType::new(DataType::F64, Shape::new(vec![rows.into(), Dimension::Static(2)]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let exemplar = builder.add_input(exemplar_type.into());
        let fill = FillLikeOperation::<Type>::new(CoreArray::scalar(2.5f64)?)?;
        let fill = ArrayIrOperation::<ArrayConstant>::from(fill);
        let fill = builder.add_instruction(fill, Vec::new(), vec![exemplar], None)?[0];
        let iota = IotaLikeOperation::<Type>::new(0, DataType::I32)?;
        let iota = ArrayIrOperation::<ArrayConstant>::from(iota);
        let iota = builder.add_instruction(iota, Vec::new(), vec![exemplar], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![fill, iota], vec![Placeholder], vec![Placeholder; 2])?;
        for extent in [3, 0] {
            let length = extent as usize;
            let outputs = execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array(vec![7.0; 8], vec![4, 2])],
                &[extent],
                None,
            )?;
            assert_eq!(
                outputs,
                vec![
                    MixedValue::Array(vec![2.5; 2 * length], vec![length as u64, 2]),
                    MixedValue::Integers((0..extent).flat_map(|row| [row, row]).collect(), vec![length as u64, 2]),
                    MixedValue::Dimension(extent as i64),
                    MixedValue::Dimension(extent as i64),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_lower_exemplar_shape_metadata() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("size", Some(5))]))
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Some(TiledLayout::new(vec![0], Vec::new()).into()))
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let fill = FillLikeOperation::<ArrayType>::new(CoreArray::scalar(2.5f64)?)?;
        let fill = builder.add_instruction(fill, Vec::new(), vec![input], None)?[0];
        let iota = IotaLikeOperation::<ArrayType>::new(0, DataType::I32)?;
        let iota = builder.add_instruction(iota, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![fill, iota],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        // Byte strides do not carry across element widths, so the coordinates take the default layout.
        let iota_type = input_type.clone().with_data_type(DataType::I32).with_layout(None);
        assert_eq!(program.output_types(), vec![input_type, iota_type]);
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xf64> {mhlo.layout_mode = \"{0}\", mhlo.memory_kind = \
                      \"pinned_host\"}, %arg1: tensor<i32>) -> (tensor<?xf64, #stablehlo.bounds<4>> {mhlo.layout_mode \
                      = \"{0}\", mhlo.memory_kind = \"pinned_host\"}, tensor<?xi32, #stablehlo.bounds<4>> \
                      {mhlo.memory_kind = \"pinned_host\"}, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                        tensor<?xf64, #stablehlo.bounds<4>>
                    %cst = stablehlo.constant dense<2.500000e+00> : tensor<f64>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %2 = stablehlo.custom_call @annotate_device_placement(%1) {backend_config = \"\", has_side_effect \
                        = true, mhlo.frontend_attributes = {_xla_buffer_placement = \"pinned_host\"}} : \
                        (tensor<4xf64>) -> tensor<4xf64>
                    %3 = stablehlo.custom_call @LayoutConstraint(%2) {operand_layouts = [dense<0> : tensor<1xindex>], \
                        result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<4xf64>) -> tensor<4xf64>
                    %4 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> tensor<i32>
                    %5 = stablehlo.set_dimension_size %3, %4, dim = 0 : (tensor<4xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<4>>
                    %6 = sdy.sharding_constraint %5 <@mesh, [{\"x\"}]> : tensor<?xf64, #stablehlo.bounds<4>>
                    %7 = stablehlo.iota dim = 0 : tensor<4xi32>
                    %8 = stablehlo.custom_call @annotate_device_placement(%7) {backend_config = \"\", has_side_effect \
                        = true, mhlo.frontend_attributes = {_xla_buffer_placement = \"pinned_host\"}} : \
                        (tensor<4xi32>) -> tensor<4xi32>
                    %9 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> tensor<i32>
                    %10 = stablehlo.set_dimension_size %8, %9, dim = 0 : (tensor<4xi32>, tensor<i32>) -> tensor<?xi32, \
                        #stablehlo.bounds<4>>
                    %11 = sdy.sharding_constraint %10 <@mesh, [{\"x\"}]> : tensor<?xi32, #stablehlo.bounds<4>>
                    %12:2 = stablehlo.optimization_barrier %6, %11 : tensor<?xf64, #stablehlo.bounds<4>>, \
                        tensor<?xi32, #stablehlo.bounds<4>>
                    %13 = stablehlo.get_dimension_size %6, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %14 = stablehlo.convert %13 : (tensor<i32>) -> tensor<i64>
                    %15 = stablehlo.get_dimension_size %11, dim = 0 : (tensor<?xi32, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %16 = stablehlo.convert %15 : (tensor<i32>) -> tensor<i64>
                    return %12#0, %12#1, %14, %16 : tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xi32, \
                        #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lower_exemplar_shape_requires_finite_bound() -> Result<(), Error> {
        let fill = FillLikeOperation::<ArrayType>::new(CoreArray::scalar(2.5f32)?)?;
        let iota = IotaLikeOperation::<ArrayType>::new(0, DataType::I32)?;
        for operation in [ArrayOperation::FillLike(fill), ArrayOperation::IotaLike(iota)] {
            let input_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", None)]));
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type);
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let error = unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
                .unwrap_err();
            assert!(matches!(
                error,
                Error::Lowering(LoweringError::UnsupportedOperation { reason, .. })
                    if reason == "dynamic dimension `size` needs a finite positive physical bound",
            ));
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_constructor_inputs() -> Result<(), Error> {
        // Distinct inputs that share a symbolic identity are equal by construction because entry refinements
        // validate identities shared by boundary inputs. Both axes therefore stay dynamic without any assertion.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(DimensionType::from(size.clone()).into());
        let second = builder.add_input(DimensionType::from(size).into());
        let output =
            builder.add_instruction(ZeroOperation::new(output_type.clone()), Vec::new(), vec![first, second], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&vec![ArrayType::scalar(DataType::I64); 2])
                .with_output_types(&vec![output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> (tensor<?x?xf64, #stablehlo.bounds<8, 8>>, tensor<i64>, tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<8x8xf64>
                    %1 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %1, dim = 0 : (tensor<8x8xf64>, tensor<i32>) -> tensor<?x8xf64, #stablehlo.bounds<8, ?>>
                    %3 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                    %4 = stablehlo.set_dimension_size %2, %3, dim = 1 : (tensor<?x8xf64, #stablehlo.bounds<8, ?>>, tensor<i32>) -> tensor<?x?xf64, #stablehlo.bounds<8, 8>>
                    %5 = stablehlo.get_dimension_size %4, dim = 0 : (tensor<?x?xf64, #stablehlo.bounds<8, 8>>) -> tensor<i32>
                    %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                    %7 = stablehlo.get_dimension_size %4, dim = 1 : (tensor<?x?xf64, #stablehlo.bounds<8, 8>>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    return %4, %6, %8 : tensor<?x?xf64, #stablehlo.bounds<8, 8>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Dimension(3), MixedValue::Dimension(3)],
                &[],
                None,
            )?,
            vec![MixedValue::Array(vec![0.0; 9], vec![3, 3]), MixedValue::Dimension(3), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_constructor_inputs_singleton_dimension() -> Result<(), Error> {
        // A symbolic dimension whose bounds admit a single extent is an input identity rather than a static extent,
        // which a dimension constant would supply instead, so the constructors keep it dynamic.
        let size = DimensionVariable::new("size", DimensionBounds::new(3, Some(4))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let zero = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::Zero(ZeroOperation::new(output_type.clone())),
            Vec::new(),
            vec![dimension],
            None,
        )?[0];
        let one = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::One(OneOperation::new(output_type.clone())),
            Vec::new(),
            vec![dimension],
            None,
        )?[0];
        let iota = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::Iota(IotaOperation::new(output_type.clone(), 0)?),
            Vec::new(),
            vec![dimension],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![zero, one, iota],
            vec![Placeholder],
            vec![Placeholder; 3],
        )?;
        assert_eq!(program.output_types(), vec![Type::Array(output_type.clone()); 3]);
        let input_types = vec![ArrayType::scalar(DataType::I64)];
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&input_types)
                .with_output_types(&vec![output_type; 3]),
        )?;
        // Even a singleton dimension retains its declared identity and logical extent in the lowered signature.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?xf64, #stablehlo.bounds<3>>, tensor<?xf64, \
                      #stablehlo.bounds<3>>, tensor<?xf64, #stablehlo.bounds<3>>, tensor<i64>, tensor<i64>, \
                      tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3xf64>
                    %1 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %1, dim = 0 : (tensor<3xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<3>>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<3xf64>
                    %4 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %5 = stablehlo.set_dimension_size %3, %4, dim = 0 : (tensor<3xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<3>>
                    %6 = stablehlo.iota dim = 0 : tensor<3xf64>
                    %7 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %8 = stablehlo.set_dimension_size %6, %7, dim = 0 : (tensor<3xf64>, tensor<i32>) -> tensor<?xf64, \
                        #stablehlo.bounds<3>>
                    %9:3 = stablehlo.optimization_barrier %2, %5, %8 : tensor<?xf64, #stablehlo.bounds<3>>, \
                        tensor<?xf64, #stablehlo.bounds<3>>, tensor<?xf64, #stablehlo.bounds<3>>
                    %10 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?xf64, #stablehlo.bounds<3>>) -> \
                        tensor<i32>
                    %11 = stablehlo.convert %10 : (tensor<i32>) -> tensor<i64>
                    %12 = stablehlo.get_dimension_size %5, dim = 0 : (tensor<?xf64, #stablehlo.bounds<3>>) -> \
                        tensor<i32>
                    %13 = stablehlo.convert %12 : (tensor<i32>) -> tensor<i64>
                    %14 = stablehlo.get_dimension_size %8, dim = 0 : (tensor<?xf64, #stablehlo.bounds<3>>) -> \
                        tensor<i32>
                    %15 = stablehlo.convert %14 : (tensor<i32>) -> tensor<i64>
                    return %9#0, %9#1, %9#2, %11, %13, %15 : tensor<?xf64, #stablehlo.bounds<3>>, tensor<?xf64, \
                        #stablehlo.bounds<3>>, tensor<?xf64, #stablehlo.bounds<3>>, tensor<i64>, tensor<i64>, \
                        tensor<i64>
                  }
                }
            "},
        );
        // Each dynamic output is followed by its trailing hidden runtime extent.
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[MixedValue::Dimension(3)], &[], None)?,
            vec![
                MixedValue::Array(vec![0.0, 0.0, 0.0], vec![3]),
                MixedValue::Array(vec![1.0, 1.0, 1.0], vec![3]),
                MixedValue::Array(vec![0.0, 1.0, 2.0], vec![3]),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_constructor_inputs_shared_symbolic_input() -> Result<(), Error> {
        // Reusing one input for every axis of a symbolic identity needs no assertion, like distinct inputs do.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(DimensionType::from(size).into());
        let output =
            builder.add_instruction(ZeroOperation::new(output_type.clone()), Vec::new(), vec![input, input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&vec![ArrayType::scalar(DataType::I64)])
                .with_output_types(&vec![output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<?x?xf64, #stablehlo.bounds<8, 8>>, tensor<i64>, tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<8x8xf64>
                    %1 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %1, dim = 0 : (tensor<8x8xf64>, tensor<i32>) -> tensor<?x8xf64, #stablehlo.bounds<8, ?>>
                    %3 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<i32>
                    %4 = stablehlo.set_dimension_size %2, %3, dim = 1 : (tensor<?x8xf64, #stablehlo.bounds<8, ?>>, tensor<i32>) -> tensor<?x?xf64, #stablehlo.bounds<8, 8>>
                    %5 = stablehlo.get_dimension_size %4, dim = 0 : (tensor<?x?xf64, #stablehlo.bounds<8, 8>>) -> tensor<i32>
                    %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                    %7 = stablehlo.get_dimension_size %4, dim = 1 : (tensor<?x?xf64, #stablehlo.bounds<8, 8>>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    return %4, %6, %8 : tensor<?x?xf64, #stablehlo.bounds<8, 8>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[MixedValue::Dimension(3)], &[], None)?,
            vec![MixedValue::Array(vec![0.0; 9], vec![3, 3]), MixedValue::Dimension(3), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_constructor_inputs_exact_extents() -> Result<(), Error> {
        // Exact inputs refine every axis to their static extent and prove it, so they need no assertion and do not
        // reach the lowered constructor.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let second = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let output =
            builder.add_instruction(ZeroOperation::new(output_type), Vec::new(), vec![first, second], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![], vec![Placeholder])?;
        let output_type = ArrayType::new_static(DataType::F64, [3, 3]);
        assert_eq!(program.output_types(), vec![Type::Array(output_type.clone())]);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main() -> tensor<3x3xf64> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
                    return %0 : tensor<3x3xf64>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[], &[], None)?,
            vec![MixedValue::Array(vec![0.0; 9], vec![3, 3])],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_constructor_inputs_mixed_repeated_extents() -> Result<(), Error> {
        // An exact input makes both repeated axes static, but the symbolic peer must still equal that extent. The
        // constructors share the mixed boundary and cover both input orders.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let zero = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::Zero(ZeroOperation::new(output_type.clone())),
            Vec::new(),
            vec![symbolic, exact],
            None,
        )?[0];
        let one = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::One(OneOperation::new(output_type.clone())),
            Vec::new(),
            vec![exact, symbolic],
            None,
        )?[0];
        let iota = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::Iota(IotaOperation::new(output_type, 0)?),
            Vec::new(),
            vec![symbolic, exact],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![zero, one, iota],
            vec![Placeholder],
            vec![Placeholder; 3],
        )?;
        let output_type = ArrayType::new_static(DataType::F64, [3, 3]);
        assert_eq!(program.output_types(), vec![Type::Array(output_type.clone()); 3]);
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&vec![ArrayType::scalar(DataType::I64)])
                .with_output_types(&vec![output_type; 3]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<3x3xf64>, tensor<3x3xf64>, tensor<3x3xf64>) {
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {actor = "zero", kind = "generic", label_0 = "size", label_count = "1", message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
                    %c_0 = stablehlo.constant dense<3> : tensor<i64>
                    %4 = stablehlo.compare EQ, %arg0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %5 = stablehlo.custom_call @ryft.assert(%4, %arg0, %2) {api_version = 4 : i32, backend_config = {actor = "one", kind = "generic", label_0 = "size", label_count = "1", message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %6 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
                    %c_2 = stablehlo.constant dense<3> : tensor<i64>
                    %7 = stablehlo.compare EQ, %arg0, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %8 = stablehlo.custom_call @ryft.assert(%7, %arg0, %5) {api_version = 4 : i32, backend_config = {actor = "iota", kind = "generic", label_0 = "size", label_count = "1", message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %9 = stablehlo.iota dim = 0 : tensor<3x3xf64>
                    return %3, %6, %9 : tensor<3x3xf64>, tensor<3x3xf64>, tensor<3x3xf64>
                  }
                }
            "#},
        );
        let client = execution_client();
        ensure_assertion_handler_registered(client)?;
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(3)], &[], None)?,
            vec![
                MixedValue::Array(vec![0.0; 9], vec![3, 3]),
                MixedValue::Array(vec![1.0; 9], vec![3, 3]),
                MixedValue::Array(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], vec![3, 3]),
            ],
        );
        let error = execute_mixed_program(client, &program, &[MixedValue::Dimension(4)], &[], None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("input dimension `size` expected 3"), "{error}");
        Ok(())
    }

    #[test]
    fn test_dynamic_constructor_inputs_mixed_repeated_extents_shared_symbolic_input() -> Result<(), Error> {
        // A symbolic input repeated across axes refined to the same extent needs only one assertion.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![size.clone().into(), size.clone().into(), size.clone().into()]),
        );
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(2)?));
        let output = builder.add_instruction(
            ZeroOperation::new(output_type),
            Vec::new(),
            vec![symbolic, symbolic, exact],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let output_type = ArrayType::new_static(DataType::F64, [2, 2, 2]);
        assert_eq!(program.output_types(), vec![Type::Array(output_type.clone())]);
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&vec![ArrayType::scalar(DataType::I64)])
                .with_output_types(&vec![output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> tensor<2x2x2xf64> {
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {actor = "zero", kind = "generic", label_0 = "size", label_count = "1", message = "input dimension `size` expected 2"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<2x2x2xf64>
                    return %3 : tensor<2x2x2xf64>
                  }
                }
            "#},
        );
        let client = execution_client();
        ensure_assertion_handler_registered(client)?;
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(2)], &[], None)?,
            vec![MixedValue::Array(vec![0.0; 8], vec![2, 2, 2])],
        );
        let error = execute_mixed_program(client, &program, &[MixedValue::Dimension(3)], &[], None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("input dimension `size` expected 2"), "{error}");
        Ok(())
    }

    #[test]
    fn test_lower_like_constant() -> Result<(), Error> {
        // A static exemplar provides no runtime sizes, so the constants only keep the sharding of their type.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type =
            test_vector_type(4).with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let one = builder.add_instruction(OneLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![zero, one],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xf32>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %2 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %1, %3 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_like_constant_dynamic_shape() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", Some(5))]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let one = builder.add_instruction(OneLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![zero, one],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<4>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %2 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %3 = stablehlo.convert %1 : tensor<i32>
                    %4 = stablehlo.set_dimension_size %2, %3, dim = 0 : (tensor<4xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<4>>
                    %5 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<i32>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %6 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %7 = stablehlo.convert %5 : tensor<i32>
                    %8 = stablehlo.set_dimension_size %6, %7, dim = 0 : (tensor<4xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<4>>
                    %9:2 = stablehlo.optimization_barrier %4, %8 : tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>
                    %10 = stablehlo.get_dimension_size %4, dim = 0 : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<i32>
                    %11 = stablehlo.convert %10 : (tensor<i32>) -> tensor<i64>
                    %12 = stablehlo.get_dimension_size %8, dim = 0 : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<i32>
                    %13 = stablehlo.convert %12 : (tensor<i32>) -> tensor<i64>
                    return %9#0, %9#1, %11, %13 : tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_like_constant_dynamic_shape_execution() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::C64, Shape::new(vec![dynamic_dimension("size", Some(5))]))
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0], Vec::new())));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let one = builder.add_instruction(OneLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![zero, one],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xcomplex<f32>> {mhlo.layout_mode = \"{0}\"}, %arg1: tensor<i32>) -> \
                      (tensor<?xcomplex<f32>, #stablehlo.bounds<4>> {mhlo.layout_mode = \"{0}\"}, \
                      tensor<?xcomplex<f32>, #stablehlo.bounds<4>> {mhlo.layout_mode = \"{0}\"}, tensor<i64>, \
                      tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4xcomplex<f32>>, tensor<i32>) -> \
                        tensor<?xcomplex<f32>, #stablehlo.bounds<4>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xcomplex<f32>, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %2 = stablehlo.complex %cst, %cst_0 : tensor<complex<f32>>
                    %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<complex<f32>>) -> tensor<4xcomplex<f32>>
                    %4 = stablehlo.custom_call @LayoutConstraint(%3) {operand_layouts = [dense<0> : tensor<1xindex>], \
                        result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<4xcomplex<f32>>) -> \
                        tensor<4xcomplex<f32>>
                    %5 = stablehlo.convert %1 : tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %5, dim = 0 : (tensor<4xcomplex<f32>>, tensor<i32>) -> \
                        tensor<?xcomplex<f32>, #stablehlo.bounds<4>>
                    %7 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xcomplex<f32>, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %8 = stablehlo.complex %cst_1, %cst_2 : tensor<complex<f32>>
                    %9 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<complex<f32>>) -> tensor<4xcomplex<f32>>
                    %10 = stablehlo.custom_call @LayoutConstraint(%9) {operand_layouts = [dense<0> : tensor<1xindex>], \
                        result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<4xcomplex<f32>>) -> \
                        tensor<4xcomplex<f32>>
                    %11 = stablehlo.convert %7 : tensor<i32>
                    %12 = stablehlo.set_dimension_size %10, %11, dim = 0 : (tensor<4xcomplex<f32>>, tensor<i32>) -> \
                        tensor<?xcomplex<f32>, #stablehlo.bounds<4>>
                    %13:2 = stablehlo.optimization_barrier %6, %12 : tensor<?xcomplex<f32>, #stablehlo.bounds<4>>, \
                        tensor<?xcomplex<f32>, #stablehlo.bounds<4>>
                    %14 = stablehlo.get_dimension_size %6, dim = 0 : (tensor<?xcomplex<f32>, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %15 = stablehlo.convert %14 : (tensor<i32>) -> tensor<i64>
                    %16 = stablehlo.get_dimension_size %12, dim = 0 : (tensor<?xcomplex<f32>, #stablehlo.bounds<4>>) \
                        -> tensor<i32>
                    %17 = stablehlo.convert %16 : (tensor<i32>) -> tensor<i64>
                    return %13#0, %13#1, %15, %17 : tensor<?xcomplex<f32>, #stablehlo.bounds<4>>, \
                        tensor<?xcomplex<f32>, #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>
                  }
                }
            "},
        );
        let client = cpu_client(1);
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);
        for extent in [2i32, 0] {
            let inputs = vec![
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&[3f32, 1.0, 5.0, 2.0, 7.0, 3.0, 9.0, 4.0]).as_slice(),
                        BufferType::C64,
                        [4],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&[extent]).as_slice(),
                        BufferType::I32,
                        [],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
            ];
            let execution = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    Vec::new(),
                    0,
                    None,
                    Some(file!()),
                    None,
                    None,
                    &[],
                )?
                .block_until_ready()?
                .remove(0);
            assert_eq!(execution.outputs[0].unpadded_dimensions()?, &[extent as u64]);
            assert_eq!(execution.outputs[1].unpadded_dimensions()?, &[extent as u64]);
            let outputs = execution
                .outputs
                .iter()
                .map(|output| Ok(output.copy_to_host(None)?.r#await()?))
                .collect::<Result<Vec<_>, Error>>()?;
            assert_eq!(
                &values_from_bytes::<f32>(outputs[0].as_slice())[..2 * extent as usize],
                vec![0.0; 2 * extent as usize],
            );
            assert_eq!(
                &values_from_bytes::<f32>(outputs[1].as_slice())[..2 * extent as usize],
                [1.0, 0.0].repeat(extent as usize),
            );
            assert_eq!(values_from_bytes::<i64>(outputs[2].as_slice()), vec![i64::from(extent)]);
            assert_eq!(values_from_bytes::<i64>(outputs[3].as_slice()), vec![i64::from(extent)]);
        }
        Ok(())
    }

    #[test]
    fn test_lower_like_constant_dynamic_shape_requires_supported_bound() -> Result<(), Error> {
        for (operation, name) in [
            (ArrayOperation::ZeroLike(ZeroLikeOperation::new()), "zero_like"),
            (ArrayOperation::OneLike(OneLikeOperation::new()), "one_like"),
        ] {
            let input_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", None)]));
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type);
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let error = unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
                .unwrap_err();
            assert!(matches!(
                error,
                Error::Lowering(LoweringError::UnsupportedOperation { reason, .. })
                    if reason == format!(
                           "`{name}` output dimension `size` needs a finite upper bound for physical buffer allocation",
                       ),
            ));
        }

        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", Some(i32::MAX as usize + 2))]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let error = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
            .unwrap_err();
        let Error::Core(core_error) = error else { unreachable!() };
        let CoreError::Type(error) = *core_error else { unreachable!() };
        assert_eq!(
            error.downcast_custom::<DimensionError>(),
            Some(&DimensionError::ExtentExceedsBackendWidth {
                value: i32::MAX as usize + 1,
                maximum: i32::MAX as usize,
            }),
        );
        Ok(())
    }

    #[test]
    fn test_lower_like_constant_dynamic_metadata() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type = ArrayType::new(DataType::C128, Shape::new(vec![dynamic_dimension("size", Some(5))]))
            .with_memory(Memory::Host { pinned: true })
            .with_layout(Some(TiledLayout::new(vec![0], Vec::new()).into()))
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let one = builder.add_instruction(OneLikeOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![zero, one],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        assert_eq!(program.output_types(), vec![input_type.clone(), input_type]);
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xcomplex<f64>> {mhlo.layout_mode = \"{0}\", mhlo.memory_kind = \
                      \"pinned_host\"}, %arg1: tensor<i32>) -> (tensor<?xcomplex<f64>, #stablehlo.bounds<4>> \
                      {mhlo.layout_mode = \"{0}\", mhlo.memory_kind = \"pinned_host\"}, tensor<?xcomplex<f64>, \
                      #stablehlo.bounds<4>> {mhlo.layout_mode = \"{0}\", mhlo.memory_kind = \"pinned_host\"}, \
                      tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4xcomplex<f64>>, tensor<i32>) -> \
                        tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %2 = stablehlo.complex %cst, %cst_0 : tensor<complex<f64>>
                    %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<complex<f64>>) -> tensor<4xcomplex<f64>>
                    %4 = stablehlo.custom_call @annotate_device_placement(%3) {backend_config = \"\", has_side_effect \
                        = true, mhlo.frontend_attributes = {_xla_buffer_placement = \"pinned_host\"}} : \
                        (tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>>
                    %5 = stablehlo.custom_call @LayoutConstraint(%4) {operand_layouts = [dense<0> : tensor<1xindex>], \
                        result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<4xcomplex<f64>>) -> \
                        tensor<4xcomplex<f64>>
                    %6 = stablehlo.convert %1 : tensor<i32>
                    %7 = stablehlo.set_dimension_size %5, %6, dim = 0 : (tensor<4xcomplex<f64>>, tensor<i32>) -> \
                        tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                    %8 = sdy.sharding_constraint %7 <@mesh, [{\"x\"}]> : tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                    %9 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %10 = stablehlo.complex %cst_1, %cst_2 : tensor<complex<f64>>
                    %11 = stablehlo.broadcast_in_dim %10, dims = [] : (tensor<complex<f64>>) -> tensor<4xcomplex<f64>>
                    %12 = stablehlo.custom_call @annotate_device_placement(%11) {backend_config = \"\", \
                        has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \"pinned_host\"}} \
                        : (tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>>
                    %13 = stablehlo.custom_call @LayoutConstraint(%12) {operand_layouts = [dense<0> : \
                        tensor<1xindex>], result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<4xcomplex<f64>>) -> \
                        tensor<4xcomplex<f64>>
                    %14 = stablehlo.convert %9 : tensor<i32>
                    %15 = stablehlo.set_dimension_size %13, %14, dim = 0 : (tensor<4xcomplex<f64>>, tensor<i32>) -> \
                        tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                    %16 = sdy.sharding_constraint %15 <@mesh, [{\"x\"}]> : tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                    %17:2 = stablehlo.optimization_barrier %8, %16 : tensor<?xcomplex<f64>, #stablehlo.bounds<4>>, \
                        tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                    %18 = stablehlo.get_dimension_size %8, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %19 = stablehlo.convert %18 : (tensor<i32>) -> tensor<i64>
                    %20 = stablehlo.get_dimension_size %16, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>) \
                        -> tensor<i32>
                    %21 = stablehlo.convert %20 : (tensor<i32>) -> tensor<i64>
                    return %17#0, %17#1, %19, %21 : tensor<?xcomplex<f64>, #stablehlo.bounds<4>>, \
                        tensor<?xcomplex<f64>, #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lower_like_constant_constructed_exemplar() -> Result<(), Error> {
        // The exemplar's runtime extent comes from another dynamic constructor rather than from an entry input.
        // `zero_like(zero)` also equals the `zero` output, which XLA merges into one bounded dynamic buffer. Each
        // output must nevertheless report its own logical extent.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(5))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(DimensionType::from(size).into());
        let zero = builder.add_instruction(
            ArrayIrOperation::<ArrayConstant>::Zero(ZeroOperation::new(output_type.clone())),
            Vec::new(),
            vec![dimension],
            None,
        )?[0];
        let one_like = ArrayIrOperation::<ArrayConstant>::from(OneLikeOperation::<Type>::new());
        let one_like = builder.add_instruction(one_like, Vec::new(), vec![zero], None)?[0];
        let zero_like = ArrayIrOperation::<ArrayConstant>::from(ZeroLikeOperation::<Type>::new());
        let zero_like = builder.add_instruction(zero_like, Vec::new(), vec![zero], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![zero, one_like, zero_like],
            vec![Placeholder],
            vec![Placeholder; 3],
        )?;
        assert_eq!(program.output_types(), vec![Type::Array(output_type); 3]);
        for extent in [3, 0] {
            let length = extent as usize;
            assert_eq!(
                execute_mixed_program(execution_client(), &program, &[MixedValue::Dimension(extent)], &[], None)?,
                vec![
                    MixedValue::Array(vec![0.0; length], vec![length as u64]),
                    MixedValue::Array(vec![1.0; length], vec![length as u64]),
                    MixedValue::Array(vec![0.0; length], vec![length as u64]),
                    MixedValue::Dimension(extent),
                    MixedValue::Dimension(extent),
                    MixedValue::Dimension(extent),
                ],
            );
        }
        Ok(())
    }
}
