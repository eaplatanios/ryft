use std::collections::HashMap;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CompositeKey, DataType, Dimension, DomainTracingContext, EmptyRegionDriver, FlatProgram,
    MemberInterpretableOperation, ProgramError, ScaledDotOperation, Shape, Value,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::{CustomCallApiVersion, CustomCallMemoryLayouts};
use ryft_mlir::{
    Attribute, Block, Operation as MlirOperation, StringRef, Type as MlirType, Value as MlirValue, ValueRef,
};

use crate::operations::calls::lower_private_function_call;
use crate::operations::composites::named_composition_input_types;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, DataTypeLoweringExtension, Error, LowerableOperation,
    LoweringContext, NamedCompositionKey, PhysicalStoragePadding, ProgramLoweringOperation, Session, Tracer, Type,
};

/// Name of the StableHLO composite that a scaled dot lowers to, which also names the private function that holds its
/// decomposition.
const SCALED_DOT_COMPOSITION_NAME: &str = "xla.scaled_dot";

impl LowerableOperation for ScaledDotOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // On CUDA, eligible calls lower to `__op$block_scaled_dot`, which XLA hands to cuDNN's block-scaled matrix
        // product on capable devices. Every other call lowers to the exact four-operand `stablehlo.composite
        // "xla.scaled_dot"` boundary consumed by XLA's block-scaling replacement pass. Either scale omitted by the
        // public Ryft call is represented by the same JAX-compatible identity scale used by the pinned composite
        // contract. The typed decomposition remains the portable fallback when XLA does not replace the composite.
        let block = &mut context.block();
        let (mlir_context, location) = (context.mlir_context(), context.location());
        let expected_input_count = 2 + usize::from(self.has_lhs_scale()) + usize::from(self.has_rhs_scale());

        check_count!("input", input_values, expected_input_count, ProgramError);
        check_count!("input", input_types, input_values.len(), ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // Keep conversions to narrow floating-point inputs visible to XLA. The portable decomposition converts these
        // inputs to `BF16`, and folding both conversions into one would erase quantization before contraction.
        let narrow = input_types
            .iter()
            .map(|r#type| r#type.data_type().is_floating_point() && r#type.data_type().bit_width() <= 8)
            .collect::<Vec<_>>();
        let barrier_inputs = input_values
            .iter()
            .zip(&narrow)
            .filter(|(_, narrow)| **narrow)
            .map(|(value, _)| *value)
            .collect::<Vec<_>>();
        let input_values = &if barrier_inputs.is_empty() {
            input_values.to_vec()
        } else {
            let barrier =
                block.append_operation(stable_hlo::optimization_barrier(barrier_inputs.as_slice(), location)?)?;
            let mut barrier_index = 0;
            input_values
                .iter()
                .zip(narrow)
                .map(|(value, narrow)| {
                    if !narrow {
                        return Ok(*value);
                    }
                    barrier_index += 1;
                    Ok(barrier.result(barrier_index - 1)?.as_ref())
                })
                .collect::<Result<Vec<_>, Error>>()?
        };

        // XLA's CUDA block scaled dot replacement requires bounded static carriers. Its lowering masks padding
        // and restores the logical output dimensions afterwards.
        let uses_physical_boundary =
            scaled_dot_uses_cuda_physical_boundary(self, input_types, context.target_platform())?;

        // The custom call uses [batch, free, contracting] order and omits batch when it has no batching dimension.
        // XLA's BlockScalingRewriter uses cuDNN on devices with compute capability 10 or higher and cuDNN 9.10 or
        // later, and a dequantized dot_general elsewhere. The custom call accepts `NVFP4` on both sides, or `MXFP8`
        // with at least one `F8E4M3FN` input. Derive each block size from the contracting extents.
        let dimensions = self.dimensions();
        let batching_dimension_count = dimensions.lhs_batching_dimensions().len();
        let custom_call_permutations = if uses_physical_boundary
            && self.has_lhs_scale()
            && self.has_rhs_scale()
            && matches!(self.accumulation_type(), DataType::F32 | DataType::BF16)
            && dimensions.lhs_contracting_dimensions().len() == 1
            && batching_dimension_count <= 1
        {
            let input_layout = |element_index: usize,
                                scale_index: usize,
                                batching_dimensions: &[usize],
                                contracting_dimension: usize| {
                let (elements, scales) = (&input_types[element_index], &input_types[scale_index]);
                let rank = elements.rank();
                if rank != batching_dimension_count + 2 {
                    return None;
                }
                let (Dimension::Static(element_extent), Dimension::Static(scale_extent)) =
                    (elements.dimension(contracting_dimension), scales.dimension(contracting_dimension))
                else {
                    return None;
                };
                if scale_extent == 0 || element_extent % scale_extent != 0 {
                    return None;
                }
                let format = (elements.data_type(), scales.data_type(), element_extent / scale_extent);
                let free_dimension =
                    (0..rank).find(|axis| *axis != contracting_dimension && !batching_dimensions.contains(axis))?;
                let permutation = batching_dimensions
                    .iter()
                    .copied()
                    .chain([free_dimension, contracting_dimension])
                    .collect::<Vec<_>>();
                Some((format, permutation))
            };

            if let Some((lhs_format, lhs_permutation)) =
                input_layout(0, 2, dimensions.lhs_batching_dimensions(), dimensions.lhs_contracting_dimensions()[0])
                && let Some((rhs_format, rhs_permutation)) =
                    input_layout(1, 3, dimensions.rhs_batching_dimensions(), dimensions.rhs_contracting_dimensions()[0])
                && matches!(
                    (lhs_format, rhs_format),
                    ((DataType::F4E2M1FN, DataType::F8E4M3FN, 16), (DataType::F4E2M1FN, DataType::F8E4M3FN, 16))
                        | (
                            (DataType::F8E4M3FN, DataType::F8E8M0FNU, 32),
                            (DataType::F8E4M3FN, DataType::F8E8M0FNU, 32)
                        )
                        | ((DataType::F8E4M3FN, DataType::F8E8M0FNU, 32), (DataType::F8E5M2, DataType::F8E8M0FNU, 32))
                        | ((DataType::F8E5M2, DataType::F8E8M0FNU, 32), (DataType::F8E4M3FN, DataType::F8E8M0FNU, 32))
                )
            {
                Some([lhs_permutation, rhs_permutation])
            } else {
                None
            }
        } else {
            None
        };

        if let Some(permutations) = custom_call_permutations {
            // cuDNN reads at least 128 bits along the contracting dimension. A 16-element NVFP4 block occupies only
            // 64 bits, so complete the final pair of blocks together with its scale.
            let contracting = dimensions.lhs_contracting_dimensions()[0];
            let pad_block = input_types[0].data_type() == DataType::F4E2M1FN
                && matches!(input_types[2].dimension(contracting), Dimension::Static(blocks) if blocks % 2 == 1);

            // The custom call needs bounded storage in `[batch, free, contracting]` order. Pad elements with zeros
            // so they contribute nothing, and pad scales with ones, which `f8e8m0fnu` can represent.
            let mut operands = Vec::with_capacity(input_values.len());
            for (index, (value, r#type)) in input_values.iter().zip(input_types).enumerate() {
                let padding_value = if index < 2 { 0.0 } else { 1.0 };
                let mut value = r#type.lower_padded_physical_storage(
                    *value,
                    PhysicalStoragePadding::Constant(padding_value),
                    block,
                    mlir_context,
                    location,
                )?;

                let permutation = &permutations[index % 2];
                if permutation.iter().enumerate().any(|(axis, source)| axis != *source) {
                    let transposed = block.append_operation(stable_hlo::transpose(value, permutation, location)?)?;
                    value = transposed.result(0)?.as_ref();
                }

                if pad_block {
                    let fill = ArrayType::scalar(r#type.data_type()).lower_f64_splat(padding_value, block, location)?;
                    let rank = r#type.rank();

                    let mut high = vec![0; rank];
                    high[rank - 1] = if index < 2 { 16 } else { 1 };

                    let padded = block.append_operation(stable_hlo::pad(
                        value,
                        fill,
                        &vec![0; rank],
                        &high,
                        &vec![0; rank],
                        location,
                    )?)?;

                    value = padded.result(0)?.as_ref();
                }

                operands.push(value);
            }

            let output_type = output_types[0].physical_bound_type()?.lower(mlir_context, location)?;

            // XLA can use a permuted layout to make a transpose a bitcast. Declaring default layouts forces
            // materialization so the block-scaling rewriter can hand the transposed inputs to cuDNN.
            let default_layout = |rank: usize| (0..rank).rev().collect::<Vec<_>>();
            let custom_call = block.append_operation(stable_hlo::custom_call(
                operands.as_slice(),
                "__op$block_scaled_dot",
                false,
                None,
                CustomCallApiVersion::Original,
                &[],
                Some(CustomCallMemoryLayouts {
                    operands: input_types.iter().map(|r#type| default_layout(r#type.rank())).collect(),
                    results: vec![default_layout(output_types[0].rank())],
                }),
                &[],
                None,
                &[output_type],
                location,
            )?)?;

            let result = custom_call.result(0)?.as_ref();

            // The result already has axis order `[batch, lhs free, rhs free]`. Restore its logical extents.
            return Ok(vec![output_types[0].restore_dynamic_dimensions(
                result,
                scaled_dot_output_sources(self, input_values, input_types).as_slice(),
                block,
                mlir_context,
                location,
            )?]);
        }

        // The portable decomposition uses logical types when the call needs dynamic contracting extents.
        let (composition_input_types, composition_output_types) = if uses_physical_boundary {
            (
                input_types.iter().map(|r#type| r#type.physical_bound_type()).collect::<Result<Vec<_>, _>>()?,
                output_types.iter().map(|r#type| r#type.physical_bound_type()).collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            (input_types.to_vec(), output_types.to_vec())
        };

        // The module emits the decomposition as a private function because this call requests it here.
        let key = scaled_dot_composition_key(self, &composition_input_types, &composition_output_types)?;
        let symbol = context.require_function(key, SCALED_DOT_COMPOSITION_NAME, || {
            trace_scaled_dot_composition(self, &composition_input_types)
        })?;

        if context.target_platform() == Some("cuda") && !uses_physical_boundary {
            let output_types = output_types.iter().cloned().map(Type::from).collect::<Vec<_>>();
            return lower_private_function_call(
                symbol.as_ref(),
                &output_types,
                input_values,
                block,
                mlir_context,
                location,
            );
        }

        let composition_input_values = if uses_physical_boundary {
            input_values
                .iter()
                .zip(input_types)
                .map(|(value, r#type)| {
                    r#type.lower_padded_physical_storage(
                        *value,
                        PhysicalStoragePadding::Constant(0.0),
                        block,
                        mlir_context,
                        location,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            input_values.to_vec()
        };

        let mut composite_values = vec![composition_input_values[0], composition_input_values[1]];
        let mut scale_index = 2;
        for (present, element_index, contracting_dimensions) in [
            (self.has_lhs_scale(), 0, self.dimensions().lhs_contracting_dimensions()),
            (self.has_rhs_scale(), 1, self.dimensions().rhs_contracting_dimensions()),
        ] {
            if present {
                composite_values.push(composition_input_values[scale_index]);
                scale_index += 1;
                continue;
            }
            let dummy_type =
                scaled_dot_dummy_scale_type(&composition_input_types[element_index], contracting_dimensions);
            let physical_type = dummy_type.physical_bound_type()?;
            let dummy = physical_type.lower_f64_splat(1.0, block, location)?;
            if uses_physical_boundary {
                composite_values.push(dummy);
            } else {
                let sources =
                    (0..dummy_type.rank()).map(|axis| (input_values[element_index], axis)).collect::<Vec<_>>();
                composite_values.push(dummy_type.restore_dynamic_dimensions(
                    dummy,
                    sources.as_slice(),
                    block,
                    mlir_context,
                    location,
                )?);
            }
        }

        let render_axes = |axes: &[usize]| axes.iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
        let dimensions = format!(
            "[[[{}], [{}]], [[{}], [{}]]]",
            render_axes(self.dimensions().lhs_contracting_dimensions()),
            render_axes(self.dimensions().rhs_contracting_dimensions()),
            render_axes(self.dimensions().lhs_batching_dimensions()),
            render_axes(self.dimensions().rhs_batching_dimensions()),
        );

        let attributes = HashMap::from([
            (StringRef::from("dimension_numbers"), mlir_context.parse_attribute(dimensions.as_str())?),
            (
                StringRef::from("preferred_element_type"),
                mlir_context.type_attribute(self.accumulation_type().lower(mlir_context)?).as_ref(),
            ),
        ]);

        let result_types = composition_output_types
            .iter()
            .map(|r#type| r#type.lower(mlir_context, location).map(|r#type| r#type.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;

        let composite = block.append_operation(stable_hlo::composite(
            SCALED_DOT_COMPOSITION_NAME,
            0,
            Some(&attributes),
            composite_values.as_slice(),
            symbol.as_ref(),
            Vec::new(),
            result_types.as_slice(),
            location,
        )?)?;

        let result = composite.result(0)?.as_ref();
        if !uses_physical_boundary {
            return Ok(vec![result]);
        }

        Ok(vec![output_types[0].restore_dynamic_dimensions(
            result,
            scaled_dot_output_sources(self, input_values, input_types).as_slice(),
            block,
            mlir_context,
            location,
        )?])
    }
}

/// Traces the canonical scaled dot decomposition for one validated operation boundary.
fn trace_scaled_dot_composition(
    operation: &ScaledDotOperation,
    input_types: &[ArrayType],
) -> Result<FlatProgram<Session>, Error> {
    let input_types = named_composition_input_types(&scaled_dot_composite_input_types(operation, input_types)?)?;
    let (_, program) = DomainTracingContext::<Session>::trace(
        |inputs: Vec<Tracer>| {
            let [left, right, left_scale, right_scale] = inputs.as_slice() else {
                return Err(ProgramError::InvalidInputCount { expected: 4, actual: inputs.len() });
            };
            let mut inputs = vec![left.clone(), right.clone()];
            inputs.extend(operation.has_lhs_scale().then(|| left_scale.clone()));
            inputs.extend(operation.has_rhs_scale().then(|| right_scale.clone()));
            operation.interpret_in_parent(&left.domain(), &EmptyRegionDriver, &inputs)
        },
        input_types,
    )?;
    Ok(program.into_simplified()?)
}

/// Builds the canonical named composition identity for one scaled dot boundary.
fn scaled_dot_composition_key(
    operation: &ScaledDotOperation,
    input_types: &[ArrayType],
    output_types: &[ArrayType],
) -> Result<NamedCompositionKey, Error> {
    let dimensions = operation.dimensions();
    Ok(NamedCompositionKey::new(
        CompositeKey::new(SCALED_DOT_COMPOSITION_NAME, 0)
            .with_attribute(
                "dimension_numbers",
                vec![
                    vec![
                        dimensions.lhs_contracting_dimensions().to_vec(),
                        dimensions.rhs_contracting_dimensions().to_vec(),
                    ],
                    vec![dimensions.lhs_batching_dimensions().to_vec(), dimensions.rhs_batching_dimensions().to_vec()],
                ],
            )
            .with_attribute("preferred_element_type", operation.accumulation_type()),
        scaled_dot_composite_input_types(operation, input_types)?,
        output_types.to_vec(),
    ))
}

/// Returns the input value and axis that carry the runtime extent of each scaled dot output dimension, in the
/// `[batch, lhs free, rhs free]` output order of `dot_general`.
fn scaled_dot_output_sources<'b, 'c: 'b, 't: 'c>(
    operation: &ScaledDotOperation,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
) -> Vec<(ValueRef<'b, 'c, 't>, usize)> {
    let dimensions = operation.dimensions();
    dimensions
        .lhs_batching_dimensions()
        .iter()
        .copied()
        .chain(dimensions.lhs_result_dimensions(input_types[0].rank()))
        .map(|axis| (input_values[0], axis))
        .chain(
            dimensions
                .rhs_result_dimensions(input_types[1].rank())
                .into_iter()
                .map(|axis| (input_values[1], axis)),
        )
        .collect()
}

/// Expands one public scaled dot boundary to the exact four inputs consumed by the StableHLO composite.
fn scaled_dot_composite_input_types(
    operation: &ScaledDotOperation,
    input_types: &[ArrayType],
) -> Result<Vec<ArrayType>, Error> {
    let expected_input_count = 2 + usize::from(operation.has_lhs_scale()) + usize::from(operation.has_rhs_scale());

    check_count!("input", input_types, expected_input_count, ProgramError);

    let mut scale_index = 2;
    let left_scale = if operation.has_lhs_scale() {
        let r#type = input_types[scale_index].clone();
        scale_index += 1;
        r#type
    } else {
        scaled_dot_dummy_scale_type(&input_types[0], operation.dimensions().lhs_contracting_dimensions())
    };

    let right_scale = if operation.has_rhs_scale() {
        input_types[scale_index].clone()
    } else {
        scaled_dot_dummy_scale_type(&input_types[1], operation.dimensions().rhs_contracting_dimensions())
    };

    Ok(vec![input_types[0].clone(), input_types[1].clone(), left_scale, right_scale])
}

/// Returns the dummy scale type used by JAX's four-operand `xla.scaled_dot` boundary for one absent scale.
fn scaled_dot_dummy_scale_type(elements: &ArrayType, contracting_dimensions: &[usize]) -> ArrayType {
    ArrayType::new(
        DataType::F8E8M0FNU,
        Shape::new(
            elements
                .shape()
                .dimensions()
                .iter()
                .enumerate()
                .map(
                    |(axis, dimension)| {
                        if contracting_dimensions.contains(&axis) { Dimension::Static(1) } else { dimension.clone() }
                    },
                )
                .collect(),
        ),
    )
}

/// Returns whether scaled dot can use a physical CUDA composite boundary without losing a runtime contracting axis
/// requirement. Dynamic contracting element or scale dimensions retain the logical portable decomposition, whose
/// ordinary dimension SSA proves their block ratio before computing the result.
fn scaled_dot_uses_cuda_physical_boundary(
    operation: &ScaledDotOperation,
    input_types: &[ArrayType],
    target_platform: Option<&str>,
) -> Result<bool, Error> {
    if target_platform != Some("cuda") {
        return Ok(false);
    }

    let expected_input_count = 2 + usize::from(operation.has_lhs_scale()) + usize::from(operation.has_rhs_scale());

    check_count!("input", input_types, expected_input_count, ProgramError);

    let mut scale_index = 2;
    for (element_index, has_scale, contracting_dimensions) in [
        (0, operation.has_lhs_scale(), operation.dimensions().lhs_contracting_dimensions()),
        (1, operation.has_rhs_scale(), operation.dimensions().rhs_contracting_dimensions()),
    ] {
        if contracting_dimensions
            .iter()
            .any(|axis| matches!(input_types[element_index].dimension(*axis), Dimension::Dynamic(_)))
        {
            return Ok(false);
        }

        if has_scale {
            if contracting_dimensions
                .iter()
                .any(|axis| matches!(input_types[scale_index].dimension(*axis), Dimension::Dynamic(_)))
            {
                return Ok(false);
            }

            scale_index += 1;
        }
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, Array as CoreArray, ArrayOperation, BlockQuantize, BlockQuantizedValue, BlockScaleFormat,
        BlockScaleRule, BlockScaledDotConfiguration, BlockScaledDotResidualPolicy, BlockScaledGlobalScaling,
        ConvertElementType, Device, DeviceMesh, DimensionBounds, DimensionVariable, DotDimensionNumbers, EagerContext,
        Error as CoreError, LogicalMesh, MeshAxis, MeshAxisType, Nvfp4GlobalScaling, Nvfp4ScaleSelection, Placeholder,
        ProgramBuilder as ArrayIrProgramBuilder, ProjectedContext, RandomAlgorithm, RandomState, ScaledDot, Sharding,
        Typed, block_scaled_dot, differentiate_at, f4e2m1fn, f8e4m3fn,
    };
    use ryft_mlir::Context as MlirContext;

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, add_call, execute_mixed_program, unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayConstant, CompilationOptions, CompiledFunction, Constant, FromPjrt, LoweringError, LoweringOptions,
        Operation, ProgramLoweringExtension, compile,
    };

    use super::*;

    /// Builds the `NVFP4` scaled dot program shared by the platform-dependent lowering tests below, with `f4e2m1fn [2,
    /// 16]` inputs and `f8e4m3fn [2, 1]` scales over blocks of 16.
    fn scaled_dot_fixture_program() -> Result<FlatProgram<Session>, Error> {
        let element_type = ArrayType::new_static(DataType::F4E2M1FN, [2, 16]);
        let scale_type = ArrayType::new_static(DataType::F8E4M3FN, [2, 1]);
        let mut builder = ProgramBuilder::new();
        let inputs = vec![
            builder.add_input(element_type.clone()),
            builder.add_input(element_type),
            builder.add_input(scale_type.clone()),
            builder.add_input(scale_type),
        ];
        let output = builder.add_instruction(
            ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
                DataType::F32,
                true,
                true,
            ),
            Vec::new(),
            inputs,
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 4],
            vec![Placeholder],
        )?;
        Ok(unproject_plain_program(program))
    }

    /// Compiles one `NVFP4` rule and returns its element codes, block scales and outer scales.
    fn compile_nvfp4(values: &[f32], shape: [usize; 2], rule: BlockScaleRule) -> Result<(Array, Array, Array), Error> {
        let client = execution_client();
        let device = Device::from_pjrt(&client.addressable_devices()?[0])?;
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?, vec![device])?;
        let session = Session::builder().client(client).build()?;
        let input = replicated_array(&session, &mesh, DataType::F32, &shape, &values_to_bytes(values));
        let compiled: CompiledFunction<ArrayType, (ArrayType, ArrayType, ArrayType)> = compile(
            // The traced function cannot return errors, so it panics on the errors of the operations it stages.
            move |input| {
                let BlockQuantizedValue { elements, scales, global_scale } = input
                    .block_quantize_with_options(16, DataType::F4E2M1FN, DataType::F8E4M3FN, rule, -1, None, None)
                    .unwrap();
                (elements, scales, global_scale.unwrap())
            },
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh),
        )?;

        compiled.executable().execute(&session, input)
    }

    #[test]
    fn test_compile_block_quantize_dynamic_extents() -> Result<(), Error> {
        let client = execution_client();
        for (element_type, scale_type) in
            [(DataType::F8E4M3FN, DataType::F8E8M0FNU), (DataType::F4E2M1FN, DataType::F8E4M3FN)]
        {
            let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(9))?);
            let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
            let (_, program) = DomainTracingContext::<Session>::trace(
                |inputs: Vec<Tracer>| {
                    let BlockQuantizedValue { elements, scales, .. } =
                        inputs[0].block_quantize(4, element_type, scale_type)?;
                    // Return ordinary floating-point arrays so that the mixed executable fixture can decode them.
                    Ok(vec![elements.convert_element_type(DataType::F64)?, scales.convert_element_type(DataType::F64)?])
                },
                vec![Type::Array(input_type)],
            )?;
            let program = program.into_flat_program().into_simplified()?;
            let input = CoreArray::vector(vec![3.0f64, 1.5, 0.5, 6.0])?;
            let BlockQuantizedValue { elements, scales, .. } = input.block_quantize(4, element_type, scale_type)?;
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[MixedValue::Array(vec![3.0, 1.5, 0.5, 6.0, 0.0, 0.0, 0.0, 0.0], vec![8])],
                    &[4],
                    None,
                )?,
                vec![
                    MixedValue::Array(elements.to_f64s(), vec![4]),
                    MixedValue::Array(scales.to_f64s(), vec![1]),
                    MixedValue::Dimension(4),
                    MixedValue::Dimension(1),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_compile_block_quantize_nvfp4_global_scale() -> Result<(), Error> {
        // With separate `f32` divisions, the scaled magnitude of 3.5 lies just below the halfway point. Combining the
        // denominators gives exactly 3.5, which rounds to 4 instead of 3. In the second block, multiplying by the
        // rounded reciprocal of six rounds the scale up instead of down.
        let client = execution_client();
        let device = Device::from_pjrt(&client.addressable_devices()?[0])?;
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?, vec![device])?;
        let session = Session::builder().client(client).build()?;
        let mut values = [0.0f32; 32];
        values[..4].copy_from_slice(&[6.0, 3.5, -3.5, -6.0]);
        values[16] = 7.125f32.next_down();
        let input = replicated_array(&session, &mesh, DataType::F32, &[1, 2, 16], &values_to_bytes(&values));
        let scales = [6.0f32 / 2688.0, 1.0];
        let scale = replicated_array(&session, &mesh, DataType::F32, &[1, 2, 1], &values_to_bytes(&scales));
        let compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            // The traced function cannot return errors, so it panics on the errors of the operations it stages.
            |(input, scale)| {
                let BlockQuantizedValue { elements, scales, .. } = input
                    .block_quantize_with_options(
                        16,
                        DataType::F4E2M1FN,
                        DataType::F8E4M3FN,
                        BlockScaleRule::Standard,
                        -1,
                        Some(&scale),
                        None,
                    )
                    .unwrap();
                (elements, scales)
            },
            (input.r#type().into_owned(), scale.r#type().into_owned()),
            &session,
            CompilationOptions::new(mesh),
        )?;

        let (elements, scales) = compiled.executable().execute(&session, (input, scale))?;
        assert_eq!(scales.copy_to_host_bytes()?, vec![126, 57]);
        let mut codes = vec![0u8; 32];
        codes[..4].copy_from_slice(&[7, 5, 13, 15]);
        codes[16] = 7;
        assert_eq!(elements.copy_to_host_bytes()?, codes);
        Ok(())
    }

    #[test]
    fn test_compile_block_quantize_four_over_six_per_slice_matches_codec() -> Result<(), Error> {
        // The compiled four-over-six rule reproduces the bytes of the `NVFP4` checkpoint codec, like the reference
        // backend does. The first row ties with adjacent pairs but favors four with a left fold, and it has a subnormal
        // scale. Encoders derived from rounded global scales would change an element in the second and fourth rows and
        // the scale of the second block in the third row. In the last row, an approximate division can move the scaled
        // value of `31.875` just below the midpoint `0.75`, changing its code from 2 to 1.
        let mut values = [0f32; 160];
        values[..8].copy_from_slice(&[8.0, 5.0, 6.0, 7.0, 1.0, 2.0, 5.0, 3.0]);
        values[16] = -0.000_1;
        [(32, -1456.0), (37, 182.0), (44, 912.0)]
            .into_iter()
            .for_each(|(index, value)| values[index] = value);
        [(69, -14336.0), (83, -592.0), (85, -8512.0)]
            .into_iter()
            .for_each(|(index, value)| values[index] = value);
        [(119, -1792.0), (123, 10240.0), (124, -1280.0)]
            .into_iter()
            .for_each(|(index, value)| values[index] = value);
        values[128..131].copy_from_slice(&[255.0, 31.875, 42.5]);
        let (elements, scales, global_scale) =
            compile_nvfp4(&values, [5, 32], BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice))?;

        let global_scales = values
            .as_chunks::<32>()
            .0
            .iter()
            .map(|row| row.iter().copied().map(f32::abs).fold(0.0, f32::max) * (1.0f32 / 1536.0))
            .collect::<Vec<_>>();
        assert_eq!(values_from_bytes::<f32>(&global_scale.copy_to_host_bytes()?), global_scales);
        assert_eq!(scales.copy_to_host_bytes()?, vec![120, 2, 120, 0, 120, 118, 0, 120, 120, 0]);
        let mut codes = vec![0u8; 160];
        codes[..8].copy_from_slice(&[7, 6, 6, 7, 2, 3, 6, 4]);
        codes[16] = 14;
        [(32, 15), (37, 2), (44, 6)].into_iter().for_each(|(index, code)| codes[index] = code);
        [(69, 15), (83, 9), (85, 14)].into_iter().for_each(|(index, code)| codes[index] = code);
        [(119, 10), (123, 7), (124, 10)].into_iter().for_each(|(index, code)| codes[index] = code);
        codes[128..131].copy_from_slice(&[7, 2, 2]);
        assert_eq!(elements.copy_to_host_bytes()?, codes);
        Ok(())
    }

    #[test]
    fn test_compile_block_quantize_nvfp4_per_group_matches_codec() -> Result<(), Error> {
        // Both rows use the second row's maximum. Dividing by 2688 favors four in the first block. Multiplying by the
        // rounded reciprocal would favor six and change both non-zero elements.
        let mut values = [0f32; 32];
        values[..2].copy_from_slice(&[1.375, 0.25]);
        values[16] = 33.0;

        for (scale_selection, first_scale, first_codes) in
            [(Nvfp4ScaleSelection::Six, 0x59, [7, 2]), (Nvfp4ScaleSelection::FourOverSix, 0x5e, [6, 1])]
        {
            let rule = BlockScaleRule::Nvfp4 { global_scaling: Nvfp4GlobalScaling::PerGroup, scale_selection };
            let (elements, scales, global_scale) = compile_nvfp4(&values, [2, 16], rule)?;

            assert_eq!(values_from_bytes::<f32>(&global_scale.copy_to_host_bytes()?), vec![33f32 / 2688.0]);
            assert_eq!(scales.copy_to_host_bytes()?, vec![first_scale, 0x7e]);
            let mut codes = vec![0u8; 32];
            codes[..2].copy_from_slice(&first_codes);
            codes[16] = 7;
            assert_eq!(elements.copy_to_host_bytes()?, codes);
        }
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower() -> Result<(), Error> {
        // StableHLO that does not depend on a target contains the exact named composite plus its portable typed
        // decomposition, and the eventual XLA target decides whether to replace that boundary. The narrow inputs pass
        // through an optimization barrier, so their producers' conversions cannot fold into the decomposition's
        // conversions.
        let module = scaled_dot_fixture_program()?.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func private @xla.scaled_dot(%arg0: tensor<2x16xf4E2M1FN>, %arg1: tensor<2x16xf4E2M1FN>, %arg2: tensor<2x1xf8E4M3FN>, %arg3: tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x16xf4E2M1FN>) -> tensor<2x16xbf16>
                    %1 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<2x1xf8E4M3FN>) -> tensor<2x1x16xf8E4M3FN>
                    %2 = stablehlo.reshape %1 : (tensor<2x1x16xf8E4M3FN>) -> tensor<2x16xf8E4M3FN>
                    %3 = stablehlo.convert %2 : (tensor<2x16xf8E4M3FN>) -> tensor<2x16xbf16>
                    %4 = stablehlo.convert %0 : (tensor<2x16xbf16>) -> tensor<2x16xf32>
                    %5 = stablehlo.convert %3 : (tensor<2x16xbf16>) -> tensor<2x16xf32>
                    %6 = stablehlo.multiply %4, %5 : tensor<2x16xf32>
                    %7 = stablehlo.convert %6 : (tensor<2x16xf32>) -> tensor<2x16xbf16>
                    %8 = stablehlo.convert %arg1 : (tensor<2x16xf4E2M1FN>) -> tensor<2x16xbf16>
                    %9 = stablehlo.broadcast_in_dim %arg3, dims = [0, 1] : (tensor<2x1xf8E4M3FN>) -> tensor<2x1x16xf8E4M3FN>
                    %10 = stablehlo.reshape %9 : (tensor<2x1x16xf8E4M3FN>) -> tensor<2x16xf8E4M3FN>
                    %11 = stablehlo.convert %10 : (tensor<2x16xf8E4M3FN>) -> tensor<2x16xbf16>
                    %12 = stablehlo.convert %8 : (tensor<2x16xbf16>) -> tensor<2x16xf32>
                    %13 = stablehlo.convert %11 : (tensor<2x16xbf16>) -> tensor<2x16xf32>
                    %14 = stablehlo.multiply %12, %13 : tensor<2x16xf32>
                    %15 = stablehlo.convert %14 : (tensor<2x16xf32>) -> tensor<2x16xbf16>
                    %16 = stablehlo.dot_general %7, %15, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<2x16xbf16>, tensor<2x16xbf16>) -> tensor<2x2xf32>
                    return %16 : tensor<2x2xf32>
                  }
                  func.func @main(%arg0: tensor<2x16xf4E2M1FN>, %arg1: tensor<2x16xf4E2M1FN>, %arg2: tensor<2x1xf8E4M3FN>, %arg3: tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0:4 = stablehlo.optimization_barrier %arg0, %arg1, %arg2, %arg3 : tensor<2x16xf4E2M1FN>, tensor<2x16xf4E2M1FN>, tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>
                    %1 = stablehlo.composite "xla.scaled_dot" %0#0, %0#1, %0#2, %0#3 {composite_attributes = {dimension_numbers = [[[1], [1]], [[], []]], preferred_element_type = f32}, decomposition = @xla.scaled_dot} : (tensor<2x16xf4E2M1FN>, tensor<2x16xf4E2M1FN>, tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_materializes_absent_scales() -> Result<(), Error> {
        // The public API with optional scales still lowers to JAX's exact four-operand composite. Contracting dummy
        // scale axes have size one, non-contracting axes retain the corresponding element extents, and the
        // decomposition ignores the identity operands rather than imposing block ratio requirements on an absent
        // scale.
        let element_type = ArrayType::new_static(DataType::F8E4M3FN, [2, 2]);
        let mut builder = ProgramBuilder::new();
        let inputs = vec![builder.add_input(element_type.clone()), builder.add_input(element_type)];
        let output = builder.add_instruction(
            ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()),
                DataType::F32,
                false,
                false,
            ),
            Vec::new(),
            inputs,
            None,
        )?[0];
        let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func private @xla.scaled_dot(%arg0: tensor<2x2xf8E4M3FN>, %arg1: tensor<2x2xf8E4M3FN>, %arg2: \
                      tensor<2x1xf8E8M0FNU>, %arg3: tensor<1x2xf8E8M0FNU>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x2xf8E4M3FN>) -> tensor<2x2xbf16>
                    %1 = stablehlo.convert %arg1 : (tensor<2x2xf8E4M3FN>) -> tensor<2x2xbf16>
                    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : \
                        (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2x2xf32>
                    return %2 : tensor<2x2xf32>
                  }
                  func.func @main(%arg0: tensor<2x2xf8E4M3FN>, %arg1: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0:2 = stablehlo.optimization_barrier %arg0, %arg1 : tensor<2x2xf8E4M3FN>, tensor<2x2xf8E4M3FN>
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f8E8M0FNU>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f8E8M0FNU>) -> tensor<2x1xf8E8M0FNU>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f8E8M0FNU>
                    %2 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f8E8M0FNU>) -> tensor<1x2xf8E8M0FNU>
                    %3 = stablehlo.composite \"xla.scaled_dot\" %0#0, %0#1, %1, %2 {composite_attributes = \
                        {dimension_numbers = [[[1], [0]], [[], []]], preferred_element_type = f32}, decomposition = \
                        @xla.scaled_dot} : (tensor<2x2xf8E4M3FN>, tensor<2x2xf8E4M3FN>, tensor<2x1xf8E8M0FNU>, \
                        tensor<1x2xf8E8M0FNU>) -> tensor<2x2xf32>
                    return %3 : tensor<2x2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // `NVFP4` inputs (`f4e2m1fn [2, 16]` elements with one `f8e4m3fn` scale per block of 16) produce the same `f32`
        // product on both backends. Every element, scale, product, and sum is exact, so the comparison is exact whether
        // XLA runs the portable decomposition of the `xla.scaled_dot` composite or a native kernel.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let element_candidates = [0f64, 0.5, 1.0, 1.5, 2.0, 3.0, -0.5, -1.0];
        let elements = |seed: usize| -> Result<CoreArray, Error> {
            let values = (0..32)
                .map(|index| f4e2m1fn::from_f64(element_candidates[(index * 5 + seed) % 8]))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CoreArray::from_elements(ArrayType::new_static(DataType::F4E2M1FN, [2, 16]), &values)?)
        };
        let scales = |values: [f64; 2]| -> Result<CoreArray, Error> {
            let values = [f8e4m3fn::from_f64(values[0])?, f8e4m3fn::from_f64(values[1])?];
            Ok(CoreArray::from_elements(ArrayType::new_static(DataType::F8E4M3FN, [2, 1]), &values)?)
        };
        let reference_left = BlockQuantizedValue::new(elements(0)?, scales([0.5, 2.0])?);
        let reference_right = BlockQuantizedValue::new(elements(3)?, scales([2.0, 0.5])?);
        let device = |value: &BlockQuantizedValue<CoreArray>| {
            BlockQuantizedValue::new(
                replicated_array(&session, &mesh, DataType::F4E2M1FN, &[2, 16], &value.elements.logical_bytes()),
                replicated_array(&session, &mesh, DataType::F8E4M3FN, &[2, 1], &value.scales.logical_bytes()),
            )
        };

        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let product = device(&reference_left).scaled_dot(&device(&reference_right), Some(&dimensions), None)?;
        let reference_product = reference_left.scaled_dot(&reference_right, Some(&dimensions), None)?;
        assert_eq!(
            product.r#type().into_owned(),
            ArrayType::new_static(DataType::F32, [2, 2])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))?,
        );
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_emits_block_scaled_dot_custom_call_on_cuda() -> Result<(), Error> {
        // On CUDA, `NVFP4` inputs lower to the `__op$block_scaled_dot` custom call, which XLA hands to cuDNN's
        // block-scaled matrix product on capable devices, instead of the composite. The narrow inputs still pass
        // through the optimization barrier, because XLA's dequantized fallback for other devices would otherwise expose
        // foldable conversion pairs.
        let module = scaled_dot_fixture_program()?
            .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))?
            .into_stable_hlo();
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x16xf4E2M1FN>, %arg1: tensor<2x16xf4E2M1FN>, %arg2: tensor<2x1xf8E4M3FN>, %arg3: tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0:4 = stablehlo.optimization_barrier %arg0, %arg1, %arg2, %arg3 : tensor<2x16xf4E2M1FN>, tensor<2x16xf4E2M1FN>, tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f4E2M1FN>
                    %1 = stablehlo.pad %0#0, %cst, low = [0, 0], high = [0, 16], interior = [0, 0] : (tensor<2x16xf4E2M1FN>, tensor<f4E2M1FN>) -> tensor<2x32xf4E2M1FN>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f4E2M1FN>
                    %2 = stablehlo.pad %0#1, %cst_0, low = [0, 0], high = [0, 16], interior = [0, 0] : (tensor<2x16xf4E2M1FN>, tensor<f4E2M1FN>) -> tensor<2x32xf4E2M1FN>
                    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f8E4M3FN>
                    %3 = stablehlo.pad %0#2, %cst_1, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<2x1xf8E4M3FN>, tensor<f8E4M3FN>) -> tensor<2x2xf8E4M3FN>
                    %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f8E4M3FN>
                    %4 = stablehlo.pad %0#3, %cst_2, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<2x1xf8E4M3FN>, tensor<f8E4M3FN>) -> tensor<2x2xf8E4M3FN>
                    %5 = stablehlo.custom_call @__op$block_scaled_dot(%1, %2, %3, %4) {operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : (tensor<2x32xf4E2M1FN>, tensor<2x32xf4E2M1FN>, tensor<2x2xf8E4M3FN>, tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32>
                    return %5 : tensor<2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_transposes_block_scaled_dot_custom_call_inputs_on_cuda() -> Result<(), Error> {
        // A product that contracts the middle right dimension (e.g., the input gradient of a block-scaled dot)
        // transposes the right elements and scales to the `[batch, free, contracting]` layout of the custom call. The
        // left inputs already have that layout and stay untransposed.
        let element_type = |shape: [usize; 3]| ArrayType::new_static(DataType::F4E2M1FN, shape);
        let scale_type = |shape: [usize; 3]| ArrayType::new_static(DataType::F8E4M3FN, shape);
        let input_types =
            [element_type([1, 2, 32]), element_type([1, 32, 4]), scale_type([1, 2, 2]), scale_type([1, 2, 4])];
        let mut builder = ProgramBuilder::new();
        let inputs = input_types.iter().cloned().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let output = builder.add_instruction(
            ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
                DataType::BF16,
                true,
                true,
            ),
            Vec::new(),
            inputs,
            None,
        )?[0];
        let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 4],
            vec![Placeholder],
        )?);
        let module = program
            .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))?
            .into_stable_hlo();
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<1x2x32xf4E2M1FN>, %arg1: tensor<1x32x4xf4E2M1FN>, %arg2: tensor<1x2x2xf8E4M3FN>, %arg3: tensor<1x2x4xf8E4M3FN>) -> tensor<1x2x4xbf16> {
                    %0:4 = stablehlo.optimization_barrier %arg0, %arg1, %arg2, %arg3 : tensor<1x2x32xf4E2M1FN>, tensor<1x32x4xf4E2M1FN>, tensor<1x2x2xf8E4M3FN>, tensor<1x2x4xf8E4M3FN>
                    %1 = stablehlo.transpose %0#1, dims = [0, 2, 1] : (tensor<1x32x4xf4E2M1FN>) -> tensor<1x4x32xf4E2M1FN>
                    %2 = stablehlo.transpose %0#3, dims = [0, 2, 1] : (tensor<1x2x4xf8E4M3FN>) -> tensor<1x4x2xf8E4M3FN>
                    %3 = stablehlo.custom_call @__op$block_scaled_dot(%0#0, %1, %0#2, %2) {operand_layouts = [dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>], result_layouts = [dense<[2, 1, 0]> : tensor<3xindex>]} : (tensor<1x2x32xf4E2M1FN>, tensor<1x4x32xf4E2M1FN>, tensor<1x2x2xf8E4M3FN>, tensor<1x4x2xf8E4M3FN>) -> tensor<1x2x4xbf16>
                    return %3 : tensor<1x2x4xbf16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_selects_block_scaled_dot_custom_call() -> Result<(), Error> {
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let types = |element_type: DataType, scale_type: DataType, block_size: usize| {
            [
                ArrayType::new_static(element_type, [2, 32]),
                ArrayType::new_static(element_type, [3, 32]),
                ArrayType::new_static(scale_type, [2, 32 / block_size]),
                ArrayType::new_static(scale_type, [3, 32 / block_size]),
            ]
        };
        let nvfp4 = types(DataType::F4E2M1FN, DataType::F8E4M3FN, 16);
        let mxfp8 = types(DataType::F8E4M3FN, DataType::F8E8M0FNU, 32);

        // Exercise the lowering choice for valid dots that vary the target, format, block size, precision, or scales.
        for (platform, input_types, accumulation_type, has_rhs_scale, uses_custom_call) in [
            ("cuda", mxfp8, DataType::F32, true, true),
            ("cpu", nvfp4.clone(), DataType::F32, true, false),
            ("cuda", types(DataType::F8E5M2, DataType::F8E8M0FNU, 32), DataType::F32, true, false),
            ("cuda", types(DataType::F4E2M1FN, DataType::F8E4M3FN, 32), DataType::F32, true, false),
            ("cuda", nvfp4.clone(), DataType::F64, true, false),
            ("cuda", nvfp4, DataType::F32, false, false),
        ] {
            let mut builder = ProgramBuilder::new();
            let inputs = input_types
                .into_iter()
                .take(3 + usize::from(has_rhs_scale))
                .map(|r#type| builder.add_input(r#type))
                .collect::<Vec<_>>();
            let input_count = inputs.len();
            let output = builder.add_instruction(
                ScaledDotOperation::new(dimensions.clone(), accumulation_type, true, has_rhs_scale),
                Vec::new(),
                inputs,
                None,
            )?[0];
            let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; input_count],
                vec![Placeholder],
            )?);
            let module = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some(platform)))?;
            let stable_hlo = module.stable_hlo();
            assert_eq!(
                stable_hlo.contains("stablehlo.custom_call @__op$block_scaled_dot"),
                uses_custom_call,
                "{stable_hlo}"
            );
            assert_eq!(
                stable_hlo.contains("stablehlo.composite \"xla.scaled_dot\""),
                !uses_custom_call,
                "{stable_hlo}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_preserves_composite_for_unsupported_formats_on_cuda() -> Result<(), Error> {
        // `MXFP4` (i.e., `f4e2m1fn` elements with `f8e8m0fnu` scales over blocks of 32) is not a format pair that cuDNN
        // accepts, so CUDA lowering keeps the named composite and its private decomposition.
        let element_type = ArrayType::new_static(DataType::F4E2M1FN, [2, 32]);
        let scale_type = ArrayType::new_static(DataType::F8E8M0FNU, [2, 1]);
        let input_types = [element_type.clone(), element_type, scale_type.clone(), scale_type];
        let mut builder = ProgramBuilder::new();
        let inputs = input_types.iter().cloned().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let output = builder.add_instruction(
            ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
                DataType::F32,
                true,
                true,
            ),
            Vec::new(),
            inputs,
            None,
        )?[0];
        let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 4],
            vec![Placeholder],
        )?);
        let module = program
            .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))?
            .into_stable_hlo();
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func private @xla.scaled_dot(%arg0: tensor<2x32xf4E2M1FN>, %arg1: tensor<2x32xf4E2M1FN>, %arg2: \
                      tensor<2x1xf8E8M0FNU>, %arg3: tensor<2x1xf8E8M0FNU>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x32xf4E2M1FN>) -> tensor<2x32xbf16>
                    %1 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<2x1xf8E8M0FNU>) -> \
                        tensor<2x1x32xf8E8M0FNU>
                    %2 = stablehlo.reshape %1 : (tensor<2x1x32xf8E8M0FNU>) -> tensor<2x32xf8E8M0FNU>
                    %3 = stablehlo.convert %2 : (tensor<2x32xf8E8M0FNU>) -> tensor<2x32xbf16>
                    %4 = stablehlo.convert %0 : (tensor<2x32xbf16>) -> tensor<2x32xf32>
                    %5 = stablehlo.convert %3 : (tensor<2x32xbf16>) -> tensor<2x32xf32>
                    %6 = stablehlo.multiply %4, %5 : tensor<2x32xf32>
                    %7 = stablehlo.convert %6 : (tensor<2x32xf32>) -> tensor<2x32xbf16>
                    %8 = stablehlo.convert %arg1 : (tensor<2x32xf4E2M1FN>) -> tensor<2x32xbf16>
                    %9 = stablehlo.broadcast_in_dim %arg3, dims = [0, 1] : (tensor<2x1xf8E8M0FNU>) -> \
                        tensor<2x1x32xf8E8M0FNU>
                    %10 = stablehlo.reshape %9 : (tensor<2x1x32xf8E8M0FNU>) -> tensor<2x32xf8E8M0FNU>
                    %11 = stablehlo.convert %10 : (tensor<2x32xf8E8M0FNU>) -> tensor<2x32xbf16>
                    %12 = stablehlo.convert %8 : (tensor<2x32xbf16>) -> tensor<2x32xf32>
                    %13 = stablehlo.convert %11 : (tensor<2x32xbf16>) -> tensor<2x32xf32>
                    %14 = stablehlo.multiply %12, %13 : tensor<2x32xf32>
                    %15 = stablehlo.convert %14 : (tensor<2x32xf32>) -> tensor<2x32xbf16>
                    %16 = stablehlo.dot_general %7, %15, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : \
                        (tensor<2x32xbf16>, tensor<2x32xbf16>) -> tensor<2x2xf32>
                    return %16 : tensor<2x2xf32>
                  }
                  func.func @main(%arg0: tensor<2x32xf4E2M1FN>, %arg1: tensor<2x32xf4E2M1FN>, %arg2: \
                      tensor<2x1xf8E8M0FNU>, %arg3: tensor<2x1xf8E8M0FNU>) -> tensor<2x2xf32> {
                    %0:4 = stablehlo.optimization_barrier %arg0, %arg1, %arg2, %arg3 : tensor<2x32xf4E2M1FN>, \
                        tensor<2x32xf4E2M1FN>, tensor<2x1xf8E8M0FNU>, tensor<2x1xf8E8M0FNU>
                    %1 = stablehlo.composite \"xla.scaled_dot\" %0#0, %0#1, %0#2, %0#3 {composite_attributes = \
                        {dimension_numbers = [[[1], [1]], [[], []]], preferred_element_type = f32}, decomposition = \
                        @xla.scaled_dot} : (tensor<2x32xf4E2M1FN>, tensor<2x32xf4E2M1FN>, tensor<2x1xf8E8M0FNU>, \
                        tensor<2x1xf8E8M0FNU>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_physicalizes_dynamic_inputs_on_cuda() -> Result<(), Error> {
        // XLA's block-scaling expansion requires a static boundary. Ryft masks the bounded physical inputs of the
        // `MXFP8` custom call, padding elements with zeros and scales with ones, and restores the logical row extent on
        // the result.
        let rows = Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(5))?));
        let input_types = [
            ArrayType::new(DataType::F8E4M3FN, Shape::new(vec![rows.clone(), Dimension::Static(32)])),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 32]),
            ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![rows, Dimension::Static(1)])),
            ArrayType::new_static(DataType::F8E8M0FNU, [1, 1]),
        ];
        let mut builder = ProgramBuilder::new();
        let inputs = input_types.iter().cloned().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let output = builder.add_instruction(
            ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
                DataType::F32,
                true,
                true,
            ),
            Vec::new(),
            inputs,
            None,
        )?[0];
        let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 4],
            vec![Placeholder],
        )?);
        let module = program
            .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))?
            .into_stable_hlo();
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x32xf8E4M3FN>, %arg1: tensor<1x32xf8E4M3FN>, %arg2: tensor<4x1xf8E8M0FNU>, %arg3: tensor<1x1xf8E8M0FNU>, %arg4: tensor<i32>, %arg5: tensor<i32>) -> (tensor<?x1xf32, #stablehlo.bounds<4, ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg4, dim = 0 : (tensor<4x32xf8E4M3FN>, tensor<i32>) -> tensor<?x32xf8E4M3FN, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %arg2, %arg5, dim = 0 : (tensor<4x1xf8E8M0FNU>, tensor<i32>) -> tensor<?x1xf8E8M0FNU, #stablehlo.bounds<4, ?>>
                    %2:4 = stablehlo.optimization_barrier %0, %arg1, %1, %arg3 : tensor<?x32xf8E4M3FN, #stablehlo.bounds<4, ?>>, tensor<1x32xf8E4M3FN>, tensor<?x1xf8E8M0FNU, #stablehlo.bounds<4, ?>>, tensor<1x1xf8E8M0FNU>
                    %3 = stablehlo.get_dimension_size %2#0, dim = 0 : (tensor<?x32xf8E4M3FN, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %4 = stablehlo.set_dimension_size %2#0, %c, dim = 0 : (tensor<?x32xf8E4M3FN, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x32xf8E4M3FN>
                    %5 = stablehlo.iota dim = 0 : tensor<4x32xi32>
                    %6 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<i32>) -> tensor<4x32xi32>
                    %7 = stablehlo.compare LT, %5, %6, SIGNED : (tensor<4x32xi32>, tensor<4x32xi32>) -> tensor<4x32xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f8E4M3FN>
                    %8 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f8E4M3FN>) -> tensor<4x32xf8E4M3FN>
                    %9 = stablehlo.select %7, %4, %8 : tensor<4x32xi1>, tensor<4x32xf8E4M3FN>
                    %10 = stablehlo.get_dimension_size %2#2, dim = 0 : (tensor<?x1xf8E8M0FNU, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %11 = stablehlo.set_dimension_size %2#2, %c_0, dim = 0 : (tensor<?x1xf8E8M0FNU, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x1xf8E8M0FNU>
                    %12 = stablehlo.iota dim = 0 : tensor<4x1xi32>
                    %13 = stablehlo.broadcast_in_dim %10, dims = [] : (tensor<i32>) -> tensor<4x1xi32>
                    %14 = stablehlo.compare LT, %12, %13, SIGNED : (tensor<4x1xi32>, tensor<4x1xi32>) -> tensor<4x1xi1>
                    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f8E8M0FNU>
                    %15 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f8E8M0FNU>) -> tensor<4x1xf8E8M0FNU>
                    %16 = stablehlo.select %14, %11, %15 : tensor<4x1xi1>, tensor<4x1xf8E8M0FNU>
                    %17 = stablehlo.custom_call @__op$block_scaled_dot(%9, %2#1, %16, %2#3) {operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : (tensor<4x32xf8E4M3FN>, tensor<1x32xf8E4M3FN>, tensor<4x1xf8E8M0FNU>, tensor<1x1xf8E8M0FNU>) -> tensor<4x1xf32>
                    %18 = stablehlo.get_dimension_size %2#0, dim = 0 : (tensor<?x32xf8E4M3FN, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %19 = stablehlo.set_dimension_size %17, %18, dim = 0 : (tensor<4x1xf32>, tensor<i32>) -> tensor<?x1xf32, #stablehlo.bounds<4, ?>>
                    %20 = stablehlo.get_dimension_size %19, dim = 0 : (tensor<?x1xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %21 = stablehlo.convert %20 : (tensor<i32>) -> tensor<i64>
                    return %19, %21 : tensor<?x1xf32, #stablehlo.bounds<4, ?>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_dynamic_composition_on_cuda() -> Result<(), Error> {
        // Dynamic contracting dimensions stay on the logical decomposition rather than CUDA's static fused
        // boundary, which CUDA calls as a plain function rather than a composite. A single block makes divisibility
        // trivial, and folding the dimension arithmetic also preserves the reshape extent identity without an
        // equality assertion. Multiple possible blocks still fail when their physical reshape capacities differ.
        for block_bound in [2, 3] {
            let elements = DimensionVariable::new("elements", DimensionBounds::new(32, Some(65))?);
            let blocks = DimensionVariable::new("blocks", DimensionBounds::new(1, Some(block_bound))?);
            let element_type = ArrayType::new(
                DataType::F8E4M3FN,
                Shape::new(vec![Dimension::Static(1), Dimension::Dynamic(elements)]),
            );
            let scale_type = ArrayType::new(
                DataType::F8E8M0FNU,
                Shape::new(vec![
                    Dimension::Static(1),
                    if block_bound == 2 { Dimension::Static(1) } else { Dimension::Dynamic(blocks) },
                ]),
            );
            let input_types = [element_type.clone(), element_type, scale_type.clone(), scale_type];
            let mut builder = ProgramBuilder::new();
            let inputs = input_types.iter().cloned().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let output = builder.add_instruction(
                ScaledDotOperation::new(
                    DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
                    DataType::F32,
                    true,
                    true,
                ),
                Vec::new(),
                inputs,
                None,
            )?[0];
            let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; 4],
                vec![Placeholder],
            )?);
            let module = program.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")));
            if block_bound == 3 {
                assert!(matches!(
                    module,
                    Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                        if reason
                            == "`reshape` with unequal physical capacities (input 128, output 64); dynamic bounds \
                                must preserve the physical element count",
                ));
                continue;
            }
            assert_eq!(
                module?.into_stable_hlo(),
                indoc! {r#"
                    module {
                      func.func private @xla.scaled_dot(%arg0: tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>, %arg1: tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>, %arg2: tensor<1x1xf8E8M0FNU>, %arg3: tensor<1x1xf8E8M0FNU>) -> tensor<1x1xf32> {
                        %c = stablehlo.constant dense<1> : tensor<i64>
                        %0 = stablehlo.get_dimension_size %arg0, dim = 1 : (tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>) -> tensor<i32>
                        %1 = stablehlo.convert %0 : (tensor<i32>) -> tensor<i64>
                        %2 = stablehlo.convert %arg0 : (tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>) -> tensor<1x?xbf16, #stablehlo.bounds<?, 64>>
                        %3 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<1x1xf8E8M0FNU>) -> tensor<1x1x64xf8E8M0FNU>
                        %4 = stablehlo.convert %1 : (tensor<i64>) -> tensor<i32>
                        %5 = stablehlo.set_dimension_size %3, %4, dim = 2 : (tensor<1x1x64xf8E8M0FNU>, tensor<i32>) -> tensor<1x1x?xf8E8M0FNU, #stablehlo.bounds<?, ?, 64>>
                        %6 = stablehlo.reshape %c : (tensor<i64>) -> tensor<1xi64>
                        %7 = stablehlo.reshape %1 : (tensor<i64>) -> tensor<1xi64>
                        %8 = stablehlo.concatenate %6, %7, dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
                        %9 = stablehlo.convert %8 : (tensor<2xi64>) -> tensor<2xi32>
                        %10 = stablehlo.dynamic_reshape %5, %9 : (tensor<1x1x?xf8E8M0FNU, #stablehlo.bounds<?, ?, 64>>, tensor<2xi32>) -> tensor<?x?xf8E8M0FNU, #stablehlo.bounds<1, 64>>
                        %cast = tensor.cast %10 : tensor<?x?xf8E8M0FNU, #stablehlo.bounds<1, 64>> to tensor<1x?xf8E8M0FNU, #stablehlo.bounds<?, 64>>
                        %11 = stablehlo.convert %cast : (tensor<1x?xf8E8M0FNU, #stablehlo.bounds<?, 64>>) -> tensor<1x?xbf16, #stablehlo.bounds<?, 64>>
                        %12 = stablehlo.convert %2 : (tensor<1x?xbf16, #stablehlo.bounds<?, 64>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %13 = stablehlo.convert %11 : (tensor<1x?xbf16, #stablehlo.bounds<?, 64>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %14 = stablehlo.get_dimension_size %12, dim = 1 : (tensor<1x?xf32, #stablehlo.bounds<?, 64>>) -> tensor<i32>
                        %15 = stablehlo.set_dimension_size %13, %14, dim = 1 : (tensor<1x?xf32, #stablehlo.bounds<?, 64>>, tensor<i32>) -> tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %16 = stablehlo.multiply %12, %15 : tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %17 = stablehlo.convert %16 : (tensor<1x?xf32, #stablehlo.bounds<?, 64>>) -> tensor<1x?xbf16, #stablehlo.bounds<?, 64>>
                        %c_0 = stablehlo.constant dense<1> : tensor<i64>
                        %18 = stablehlo.get_dimension_size %arg1, dim = 1 : (tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>) -> tensor<i32>
                        %19 = stablehlo.convert %18 : (tensor<i32>) -> tensor<i64>
                        %20 = stablehlo.convert %arg1 : (tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>) -> tensor<1x?xbf16, #stablehlo.bounds<?, 64>>
                        %21 = stablehlo.broadcast_in_dim %arg3, dims = [0, 1] : (tensor<1x1xf8E8M0FNU>) -> tensor<1x1x64xf8E8M0FNU>
                        %22 = stablehlo.convert %19 : (tensor<i64>) -> tensor<i32>
                        %23 = stablehlo.set_dimension_size %21, %22, dim = 2 : (tensor<1x1x64xf8E8M0FNU>, tensor<i32>) -> tensor<1x1x?xf8E8M0FNU, #stablehlo.bounds<?, ?, 64>>
                        %24 = stablehlo.reshape %c_0 : (tensor<i64>) -> tensor<1xi64>
                        %25 = stablehlo.reshape %19 : (tensor<i64>) -> tensor<1xi64>
                        %26 = stablehlo.concatenate %24, %25, dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
                        %27 = stablehlo.convert %26 : (tensor<2xi64>) -> tensor<2xi32>
                        %28 = stablehlo.dynamic_reshape %23, %27 : (tensor<1x1x?xf8E8M0FNU, #stablehlo.bounds<?, ?, 64>>, tensor<2xi32>) -> tensor<?x?xf8E8M0FNU, #stablehlo.bounds<1, 64>>
                        %cast_1 = tensor.cast %28 : tensor<?x?xf8E8M0FNU, #stablehlo.bounds<1, 64>> to tensor<1x?xf8E8M0FNU, #stablehlo.bounds<?, 64>>
                        %29 = stablehlo.convert %cast_1 : (tensor<1x?xf8E8M0FNU, #stablehlo.bounds<?, 64>>) -> tensor<1x?xbf16, #stablehlo.bounds<?, 64>>
                        %30 = stablehlo.convert %20 : (tensor<1x?xbf16, #stablehlo.bounds<?, 64>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %31 = stablehlo.convert %29 : (tensor<1x?xbf16, #stablehlo.bounds<?, 64>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %32 = stablehlo.get_dimension_size %30, dim = 1 : (tensor<1x?xf32, #stablehlo.bounds<?, 64>>) -> tensor<i32>
                        %33 = stablehlo.set_dimension_size %31, %32, dim = 1 : (tensor<1x?xf32, #stablehlo.bounds<?, 64>>, tensor<i32>) -> tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %34 = stablehlo.multiply %30, %33 : tensor<1x?xf32, #stablehlo.bounds<?, 64>>
                        %35 = stablehlo.convert %34 : (tensor<1x?xf32, #stablehlo.bounds<?, 64>>) -> tensor<1x?xbf16, #stablehlo.bounds<?, 64>>
                        %36 = stablehlo.dot_general %17, %35, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1x?xbf16, #stablehlo.bounds<?, 64>>, tensor<1x?xbf16, #stablehlo.bounds<?, 64>>) -> tensor<1x1xf32>
                        return %36 : tensor<1x1xf32>
                      }
                      func.func @main(%arg0: tensor<1x64xf8E4M3FN>, %arg1: tensor<1x64xf8E4M3FN>, %arg2: tensor<1x1xf8E8M0FNU>, %arg3: tensor<1x1xf8E8M0FNU>, %arg4: tensor<i32>, %arg5: tensor<i32>) -> tensor<1x1xf32> {
                        %0 = stablehlo.set_dimension_size %arg0, %arg4, dim = 1 : (tensor<1x64xf8E4M3FN>, tensor<i32>) -> tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>
                        %1 = stablehlo.set_dimension_size %arg1, %arg5, dim = 1 : (tensor<1x64xf8E4M3FN>, tensor<i32>) -> tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>
                        %2:4 = stablehlo.optimization_barrier %0, %1, %arg2, %arg3 : tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>, tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>, tensor<1x1xf8E8M0FNU>, tensor<1x1xf8E8M0FNU>
                        %3 = call @xla.scaled_dot(%2#0, %2#1, %2#2, %2#3) : (tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>, tensor<1x?xf8E4M3FN, #stablehlo.bounds<?, 64>>, tensor<1x1xf8E8M0FNU>, tensor<1x1xf8E8M0FNU>) -> tensor<1x1xf32>
                        return %3 : tensor<1x1xf32>
                      }
                    }
                "#},
            );
        }
        Ok(())
    }

    #[test]
    fn test_scaled_dot_operation_lower_emits_block_scaled_dot_custom_call_in_shared_call_callee() -> Result<(), Error> {
        // A block scaled dot custom call nested inside a shared `call` callee is emitted once, because the CUDA
        // target platform reaches the callee body, while both outer call sites reuse the same function.
        let element_type = ArrayType::new_static(DataType::F4E2M1FN, [2, 16]);
        let scale_type = ArrayType::new_static(DataType::F8E4M3FN, [2, 1]);
        let callee = Arc::new(scaled_dot_fixture_program()?);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let inputs = vec![
            builder.add_input(element_type.clone().into()),
            builder.add_input(element_type.into()),
            builder.add_input(scale_type.clone().into()),
            builder.add_input(scale_type.into()),
        ];
        let first = add_call(&mut builder, &callee, inputs.clone());
        let second = add_call(&mut builder, &callee, inputs);
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![first, second], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 4], vec![Placeholder])?;
        let module = program
            .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))?
            .into_stable_hlo();
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func private @callee_0(%arg0: tensor<2x16xf4E2M1FN>, %arg1: tensor<2x16xf4E2M1FN>, %arg2: \
                      tensor<2x1xf8E4M3FN>, %arg3: tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0:4 = stablehlo.optimization_barrier %arg0, %arg1, %arg2, %arg3 : tensor<2x16xf4E2M1FN>, \
                        tensor<2x16xf4E2M1FN>, tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f4E2M1FN>
                    %1 = stablehlo.pad %0#0, %cst, low = [0, 0], high = [0, 16], interior = [0, 0] : \
                        (tensor<2x16xf4E2M1FN>, tensor<f4E2M1FN>) -> tensor<2x32xf4E2M1FN>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f4E2M1FN>
                    %2 = stablehlo.pad %0#1, %cst_0, low = [0, 0], high = [0, 16], interior = [0, 0] : \
                        (tensor<2x16xf4E2M1FN>, tensor<f4E2M1FN>) -> tensor<2x32xf4E2M1FN>
                    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f8E4M3FN>
                    %3 = stablehlo.pad %0#2, %cst_1, low = [0, 0], high = [0, 1], interior = [0, 0] : \
                        (tensor<2x1xf8E4M3FN>, tensor<f8E4M3FN>) -> tensor<2x2xf8E4M3FN>
                    %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f8E4M3FN>
                    %4 = stablehlo.pad %0#3, %cst_2, low = [0, 0], high = [0, 1], interior = [0, 0] : \
                        (tensor<2x1xf8E4M3FN>, tensor<f8E4M3FN>) -> tensor<2x2xf8E4M3FN>
                    %5 = stablehlo.custom_call @__op$block_scaled_dot(%1, %2, %3, %4) {operand_layouts = \
                        [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : \
                        tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : \
                        tensor<2xindex>]} : (tensor<2x32xf4E2M1FN>, tensor<2x32xf4E2M1FN>, tensor<2x2xf8E4M3FN>, \
                        tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32>
                    return %5 : tensor<2x2xf32>
                  }
                  func.func @main(%arg0: tensor<2x16xf4E2M1FN>, %arg1: tensor<2x16xf4E2M1FN>, %arg2: \
                      tensor<2x1xf8E4M3FN>, %arg3: tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0 = call @callee_0(%arg0, %arg1, %arg2, %arg3) : (tensor<2x16xf4E2M1FN>, tensor<2x16xf4E2M1FN>, \
                        tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32>
                    %1 = call @callee_0(%arg0, %arg1, %arg2, %arg3) : (tensor<2x16xf4E2M1FN>, tensor<2x16xf4E2M1FN>, \
                        tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>) -> tensor<2x2xf32>
                    %2 = stablehlo.add %0, %1 : tensor<2x2xf32>
                    return %2 : tensor<2x2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_compile_block_scaled_dot_gradients_match_reference_backend() -> Result<(), Error> {
        // Compare both backward policies on values off the `NVFP4` grid. This checks the narrow conversions,
        // including the rounding to `bf16` of dequantized residuals, and the random draws of the NVIDIA recipe.
        let client = execution_client();
        let device = Device::from_pjrt(&client.addressable_devices()?[0])?;
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?, vec![device])?;
        let session = Session::builder().client(client).build()?;
        let placed = |data_type: DataType, shape: &[usize]| {
            ArrayType::new_static(data_type, shape.to_vec())
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), shape.len()))
        };
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let values = |rows: usize, columns: usize, phase: f64| {
            (0..rows * columns).map(|index| (index as f64 * 0.37 + phase).sin() as f32).collect::<Vec<_>>()
        };
        let (left, right, seed) = (values(32, 32, 0.1), values(16, 32, 0.7), values(32, 16, 1.3));
        let device = |data_type: DataType, shape: &[usize], bytes: Vec<u8>| -> Result<Array, Error> {
            Array::from_host_buffer(&session, placed(data_type, shape)?, mesh.clone(), None, bytes.as_slice())
        };
        for configuration in [
            BlockScaledDotConfiguration::nvfp4_training(dimensions.clone()),
            BlockScaledDotConfiguration::new(dimensions, BlockScaleFormat::nvfp4())
                .with_global_scaling(BlockScaledGlobalScaling::Current)
                .with_residual_policy(BlockScaledDotResidualPolicy::Quantized),
        ] {
            let stochastic = configuration.stochastic_gradient_rounding();
            let function = block_scaled_dot::<ProjectedContext<Session, ArrayType>>(configuration.clone())?;
            let compiled: CompiledFunction<
                (ArrayType, ArrayType, ArrayType, RandomState<ArrayType>),
                (ArrayType, ArrayType, ArrayType),
            > = compile(
                // The traced function cannot return errors, so it panics on the errors of the operations it stages.
                move |(left, right, seed, state)| {
                    let (output, pullback) = differentiate_at((left, right))
                        .with_captures(state)
                        .vjp(|(left, right), state| {
                            function.call(left, right, None, None, None, stochastic.then_some(state))
                        })
                        .unwrap();
                    let (left_cotangent, right_cotangent) = pullback.apply_materialized(seed).unwrap();
                    (output, left_cotangent, right_cotangent)
                },
                (
                    placed(DataType::F32, &[32, 32])?,
                    placed(DataType::F32, &[16, 32])?,
                    placed(DataType::F32, &[32, 16])?,
                    RandomState::new(placed(DataType::U64, &[2])?),
                ),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let outputs = compiled.executable().execute(
                &session,
                (
                    device(DataType::F32, &[32, 32], values_to_bytes(&left))?,
                    device(DataType::F32, &[16, 32], values_to_bytes(&right))?,
                    device(DataType::F32, &[32, 16], values_to_bytes(&seed))?,
                    RandomState::new(device(DataType::U64, &[2], values_to_bytes(&[7u64, 0]))?),
                ),
            )?;
            let read =
                |array: &Array| -> Result<Vec<f32>, Error> { Ok(values_from_bytes(&array.copy_to_host_bytes()?)) };

            let reference_function =
                block_scaled_dot::<EagerContext<CoreArray, ArrayOperation<CoreArray>>>(configuration)?;
            let host = |shape: [usize; 2], values: &[f32]| {
                CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, shape), values)
            };
            let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 7)?;
            let (reference_output, pullback) = differentiate_at((host([32, 32], &left)?, host([16, 32], &right)?))
                .with_captures(state)
                .vjp(|(left, right), state| {
                    reference_function.call(left, right, None, None, None, stochastic.then_some(state))
                })?;
            let (reference_left, reference_right) = pullback.apply_materialized(host([32, 16], &seed)?)?;
            for (actual, expected) in [
                (read(&outputs.0)?, reference_output),
                (read(&outputs.1)?, reference_left),
                (read(&outputs.2)?, reference_right),
            ] {
                let expected = expected.to_f64s();
                assert_eq!(actual.len(), expected.len());
                let magnitude = expected.iter().fold(0.0f64, |maximum, &value| maximum.max(f64::abs(value)));
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(
                        (f64::from(actual) - expected).abs() <= 1e-5 * magnitude,
                        "expected {expected} but got {actual}",
                    );
                }
            }
        }

        Ok(())
    }

    #[test]
    fn test_trace_scaled_dot_composition() -> Result<(), Error> {
        // The decomposition takes all four composite inputs and ignores the identity scale of the absent right scale.
        let operation = ScaledDotOperation::new(
            DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()),
            DataType::F32,
            true,
            false,
        );
        let input_types = [
            ArrayType::new_static(DataType::F8E4M3FN, [2, 32]),
            ArrayType::new_static(DataType::F8E4M3FN, [32, 3]),
            ArrayType::new_static(DataType::F8E8M0FNU, [2, 1]),
        ];
        assert_eq!(
            trace_scaled_dot_composition(&operation, &input_types)?.to_string(),
            indoc! {"
                lambda %0:f8e4m3fn[2, 32], %1:f8e4m3fn[32, 3], %2:f8e8m0fnu[2, 1], %3:f8e8m0fnu[1, 3] .
                let %4:dimension<2> = constant [value=2]
                    %5:dimension<32> = constant [value=32]
                    %6:bf16[2, 32] = convert_element_type [data_type=bf16] %0
                    %7:dimension<2> = constant [value=2]
                    %8:dimension<1> = constant [value=1]
                    %9:f8e8m0fnu[2, 1, 32] = broadcast [output_axes=[0, 1]] %2 %7 %8 %5
                    %10:f8e8m0fnu[2, 32] = reshape [requires_runtime_assertion=false] %9 %4 %5
                    %11:bf16[2, 32] = convert_element_type [data_type=bf16] %10
                    %12:bf16[2, 32] = mul %6 %11
                    %13:bf16[32, 3] = convert_element_type [data_type=bf16] %1
                    %14:f32[2, 3] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        accumulation_type=f32,
                    ] %12 %13
                in (%14)"},
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_composition_key() -> Result<(), Error> {
        // The key holds the four composite input types, including the identity scale type of the absent right scale.
        let operation = ScaledDotOperation::new(
            DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
            DataType::BF16,
            true,
            false,
        );
        let left_type = ArrayType::new_static(DataType::F8E4M3FN, [1, 2, 32]);
        let right_type = ArrayType::new_static(DataType::F8E4M3FN, [1, 32, 3]);
        let left_scale_type = ArrayType::new_static(DataType::F8E8M0FNU, [1, 2, 1]);
        let output_type = ArrayType::new_static(DataType::BF16, [1, 2, 3]);
        assert_eq!(
            scaled_dot_composition_key(
                &operation,
                &[left_type.clone(), right_type.clone(), left_scale_type.clone()],
                std::slice::from_ref(&output_type),
            )?,
            NamedCompositionKey::new(
                CompositeKey::new("xla.scaled_dot", 0)
                    .with_attribute("dimension_numbers", vec![vec![vec![2], vec![1]], vec![vec![0], vec![0]]])
                    .with_attribute("preferred_element_type", DataType::BF16),
                vec![left_type, right_type, left_scale_type, ArrayType::new_static(DataType::F8E8M0FNU, [1, 1, 3]),],
                vec![output_type],
            ),
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_output_sources() -> Result<(), Error> {
        // The output axes are the batching axes and the left free axes, which the left input defines, followed by the
        // right free axes, which the right input defines.
        let operation = ScaledDotOperation::new(
            DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
            DataType::F32,
            false,
            false,
        );
        let input_types = [
            ArrayType::new_static(DataType::F8E4M3FN, [1, 2, 32]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 32, 3]),
        ];
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[
            (input_types[0].lower(&context, location)?, location),
            (input_types[1].lower(&context, location)?, location),
        ]);
        let [left, right] = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        assert_eq!(
            scaled_dot_output_sources(&operation, &[left, right], &input_types),
            vec![(left, 0), (left, 1), (right, 2)],
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_composite_input_types() -> Result<(), Error> {
        // Present scales keep their types, and absent scales take identity scale types.
        let left_type = ArrayType::new_static(DataType::F4E2M1FN, [2, 32]);
        let right_type = ArrayType::new_static(DataType::F4E2M1FN, [32, 3]);
        let right_scale_type = ArrayType::new_static(DataType::F8E4M3FN, [2, 3]);
        let operation = ScaledDotOperation::new(
            DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()),
            DataType::F32,
            false,
            true,
        );
        assert_eq!(
            scaled_dot_composite_input_types(
                &operation,
                &[left_type.clone(), right_type.clone(), right_scale_type.clone()],
            )?,
            vec![left_type.clone(), right_type, ArrayType::new_static(DataType::F8E8M0FNU, [2, 1]), right_scale_type],
        );

        // The input count follows the present scales.
        assert!(matches!(
            scaled_dot_composite_input_types(&operation, &[left_type]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 3, actual: 1 }),
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_scaled_dot_dummy_scale_type() -> Result<(), Error> {
        // Contracting axes have extent one, and every other axis keeps its extent, including dynamic ones.
        let rows = Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(5))?));
        let elements = ArrayType::new(
            DataType::F8E4M3FN,
            Shape::new(vec![Dimension::Static(3), rows.clone(), Dimension::Static(32)]),
        );
        assert_eq!(
            scaled_dot_dummy_scale_type(&elements, &[2]),
            ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(3), rows, Dimension::Static(1)])),
        );
        Ok(())
    }

    #[test]
    fn test_scaled_dot_uses_cuda_physical_boundary() -> Result<(), Error> {
        // Only CUDA uses physical boundaries, and only when no contracting element or scale extent is dynamic.
        let dynamic = |name: &str, upper_bound: usize| -> Result<Dimension, Error> {
            Ok(Dimension::Dynamic(DimensionVariable::new(name, DimensionBounds::new(1, Some(upper_bound))?)))
        };
        let operation = ScaledDotOperation::new(
            DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
            DataType::F32,
            true,
            false,
        );
        let element_type = |columns: Dimension| -> Result<ArrayType, Error> {
            Ok(ArrayType::new(DataType::F8E4M3FN, Shape::new(vec![dynamic("rows", 5)?, columns])))
        };
        let scale_type =
            |columns: Dimension| ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(4), columns]));
        let static_types = [
            element_type(Dimension::Static(32))?,
            element_type(Dimension::Static(32))?,
            scale_type(Dimension::Static(1)),
        ];
        assert!(!scaled_dot_uses_cuda_physical_boundary(&operation, &static_types, None)?);
        assert!(!scaled_dot_uses_cuda_physical_boundary(&operation, &static_types, Some("cpu"))?);
        assert!(scaled_dot_uses_cuda_physical_boundary(&operation, &static_types, Some("cuda"))?);
        let dynamic_element_types = [
            element_type(Dimension::Static(32))?,
            element_type(dynamic("columns", 33)?)?,
            scale_type(Dimension::Static(1)),
        ];
        assert!(!scaled_dot_uses_cuda_physical_boundary(&operation, &dynamic_element_types, Some("cuda"))?);
        let dynamic_scale_types = [
            element_type(Dimension::Static(32))?,
            element_type(Dimension::Static(32))?,
            scale_type(dynamic("blocks", 2)?),
        ];
        assert!(!scaled_dot_uses_cuda_physical_boundary(&operation, &dynamic_scale_types, Some("cuda"))?);
        Ok(())
    }
}
