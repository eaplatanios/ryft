use ryft_core::{
    ArrayType, ComparisonDirection, ConstantOperation, DataType, Dimension, DimensionAddOperation,
    DimensionDivOperation, DimensionFromScalarOperation, DimensionMaxOperation, DimensionMinOperation,
    DimensionMulOperation, DimensionOperation, DimensionPowOperation, DimensionRemOperation, DimensionSizeOperation,
    DimensionSubOperation, DimensionToScalarOperation, DimensionType, DimensionValue, EffectClass,
    MAX_DIMENSION_EXTENT, Operation, ProgramError, SaturatingSubOperation, TypeError,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::values::DimensionValueLoweringExtension;
use crate::operations::assertions::{
    ASSERT_ACTOR_ATTRIBUTE, ASSERT_ADD_KIND, ASSERT_BOUNDS_KIND, ASSERT_DETAIL_ATTRIBUTE, ASSERT_DIV_KIND,
    ASSERT_KIND_ATTRIBUTE, ASSERT_LEFT_ATTRIBUTE, ASSERT_MUL_KIND, ASSERT_POW_KIND, ASSERT_REM_KIND,
    ASSERT_RIGHT_ATTRIBUTE, ASSERT_SUB_KIND, lower_assertion_custom_call, lower_deliberately_false_assertion_predicate,
};
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation, Type,
    ValueRefExtension, lower_index_constant,
};

impl LowerableOperation for SaturatingSubOperation<DimensionType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::SaturatingSub(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for ConstantOperation<DimensionValue> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        if !input_values.is_empty() {
            return Err(ProgramError::InvalidInputCount { expected: 0, actual: input_values.len() }.into());
        }
        Ok(vec![self.value().lower(&mut context.block(), context.location())?])
    }
}

impl LowerableOperation for DimensionAddOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Add(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionDivOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Div(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionFromScalarOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let effect_tokens = context.effect_tokens_mut();

        let [input] = input_values else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: input_values.len() }.into());
        };

        let [input_type] = input_types else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: input_types.len() }.into());
        };

        // StableHLO converts the `i1` carrier as a Boolean, while the set bit of a signed one-bit integer is `-1`.
        let data_type = <&ArrayType>::try_from(input_type)?.data_type();
        let input = if data_type == DataType::I1 { input.widen_i1_to_i8(block, location)? } else { *input };

        let i64_type = ArrayType::scalar(DataType::I64).lower(mlir_context, location)?;
        let converted = block.append_operation(stable_hlo::convert(input, i64_type, location)?)?.result(0)?.as_ref();
        let bounds = self.output_type().bounds();
        let lower = lower_index_constant(bounds.lower(), block, location)?;
        let at_least_lower =
            ComparisonDirection::GreaterThanOrEqual.lower_comparison(converted, lower, block, location)?;

        // Do not encode an exclusive upper bound, one past the maximum, in the signed runtime extent representation.
        let predicate = match bounds.upper().filter(|upper| *upper <= MAX_DIMENSION_EXTENT) {
            Some(upper) => {
                let upper = lower_index_constant(upper, block, location)?;
                let below_upper = ComparisonDirection::LessThan.lower_comparison(converted, upper, block, location)?;
                block.append_operation(stable_hlo::and(at_least_lower, below_upper, location)?)?.result(0)?.as_ref()
            }
            None => at_least_lower,
        };

        let backend_config = mlir_context.dictionary_attribute(&[
            mlir_context.named_attribute(
                mlir_context.identifier(ASSERT_ACTOR_ATTRIBUTE),
                mlir_context.string_attribute(self.name()),
            ),
            mlir_context.named_attribute(
                mlir_context.identifier(ASSERT_KIND_ATTRIBUTE),
                mlir_context.string_attribute(ASSERT_BOUNDS_KIND),
            ),
            mlir_context.named_attribute(
                mlir_context.identifier(ASSERT_LEFT_ATTRIBUTE),
                mlir_context.string_attribute(self.output_type().dimension().to_string().as_str()),
            ),
            mlir_context.named_attribute(
                mlir_context.identifier(ASSERT_DETAIL_ATTRIBUTE),
                mlir_context.string_attribute(bounds.to_string().as_str()),
            ),
        ]);

        // A `u64` scalar above the largest `i64` value wraps in the `i64` carrier, which the predicate rejects,
        // so the assertion observes the unsigned scalar itself to report its exact value.
        let observed = if data_type == DataType::U64 { input } else { converted };
        lower_assertion_custom_call(
            predicate,
            &[observed],
            backend_config,
            effect_tokens,
            block,
            mlir_context,
            location,
        )?;

        Ok(vec![converted])
    }
}

impl LowerableOperation for DimensionMaxOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Max(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionMinOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Min(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionMulOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Mul(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionPowOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Pow(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionRemOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Rem(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionSizeOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        let location = context.location();
        let block = &mut context.block();

        let [input] = input_values else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: input_values.len() }.into());
        };

        let [input_type] = input_types else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: input_types.len() }.into());
        };

        let input_type = <&ArrayType>::try_from(input_type)?;
        let dimension = input_type.shape().dimensions().get(self.axis()).ok_or_else(|| {
            TypeError::invalid(format!(
                "`{}` axis {} is out of bounds for input type `{}`",
                self.name(),
                self.axis(),
                input_type,
            ))
        })?;

        let extent = match dimension {
            Dimension::Static(extent) => lower_index_constant(*extent, block, location)?,
            Dimension::Dynamic(_) => input.widen_dimension_to_i64(self.axis(), block, location)?,
        };

        Ok(vec![extent])
    }
}

impl LowerableOperation for DimensionSubOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        lower_dimension_arithmetic(&DimensionOperation::Sub(self.clone()), context, input_values, input_types)
    }
}

impl LowerableOperation for DimensionToScalarOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (context, input_types, output_types);
        let [input] = input_values else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: input_values.len() }.into());
        };
        Ok(vec![*input])
    }
}

/// Lowers one first-class dimension arithmetic operation on scalar `i64` extents. Arithmetic that the input bounds
/// do not prove safe keeps the checked eager semantics through a runtime assertion on the ordered assertion chain.
fn lower_dimension_arithmetic<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &DimensionOperation<DimensionValue>,
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[DimensionType],
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let mlir_context = context.mlir_context();
    let location = context.location();
    let block = &mut context.block();
    let effect_tokens = context.effect_tokens_mut();

    let [left, right] = input_values else {
        return Err(ProgramError::InvalidInputCount { expected: 2, actual: input_values.len() }.into());
    };

    let [left_type, right_type] = input_types else {
        return Err(ProgramError::InvalidInputCount { expected: 2, actual: input_types.len() }.into());
    };

    // Arithmetic that the bounds prove safe lowers without assertion overhead. Otherwise, preserve the checked
    // eager semantics with one diagnostic runtime check on the ordered assertion chain.
    let requires_runtime_assertion = operation.effects().classes().contains(EffectClass::OrderedAssertion);
    if requires_runtime_assertion {
        let kind = match operation {
            DimensionOperation::Add(_) => Some(ASSERT_ADD_KIND),
            DimensionOperation::Sub(_) => Some(ASSERT_SUB_KIND),
            DimensionOperation::Mul(_) => Some(ASSERT_MUL_KIND),
            DimensionOperation::Div(_) => Some(ASSERT_DIV_KIND),
            DimensionOperation::Rem(_) => Some(ASSERT_REM_KIND),
            DimensionOperation::Pow(_) => Some(ASSERT_POW_KIND),
            _ => None,
        };

        if let Some(kind) = kind {
            let predicate = lower_deliberately_false_assertion_predicate(*left, block, location)?;
            let left_name = left_type.dimension().to_string();
            let right_name = right_type.dimension().to_string();
            let backend_config = mlir_context.dictionary_attribute(&[
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_ACTOR_ATTRIBUTE),
                    mlir_context.string_attribute(operation.name()),
                ),
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_KIND_ATTRIBUTE),
                    mlir_context.string_attribute(kind),
                ),
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_LEFT_ATTRIBUTE),
                    mlir_context.string_attribute(left_name.as_str()),
                ),
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_RIGHT_ATTRIBUTE),
                    mlir_context.string_attribute(right_name.as_str()),
                ),
            ]);

            lower_assertion_custom_call(
                predicate,
                &[*left, *right],
                backend_config,
                effect_tokens,
                block,
                mlir_context,
                location,
            )?;
        }
    }

    // A runtime assertion and the arithmetic operation do not have a StableHLO data dependency. Select a valid
    // divisor for the data operation so speculative or reordered execution cannot evaluate division by zero before
    // the host callback reports the original inputs.
    let safe_right =
        if requires_runtime_assertion && matches!(operation, DimensionOperation::Div(_) | DimensionOperation::Rem(_)) {
            let zero = lower_index_constant(0, block, location)?;
            let one = lower_index_constant(1, block, location)?;
            let positive = ComparisonDirection::GreaterThan.lower_comparison(*right, zero, block, location)?;
            block.append_operation(stable_hlo::select(positive, *right, one, location)?)?.result(0)?.as_ref()
        } else {
            *right
        };

    let result = match operation {
        DimensionOperation::Constant(_) => {
            unreachable!("dimension constants lower through their own `LowerableOperation` implementation")
        }
        DimensionOperation::Max(_) => block.append_operation(stable_hlo::maximum(*left, *right, location)?)?,
        DimensionOperation::Min(_) => block.append_operation(stable_hlo::minimum(*left, *right, location)?)?,
        DimensionOperation::Add(_) => block.append_operation(stable_hlo::add(*left, *right, location)?)?,
        DimensionOperation::Sub(_) => block.append_operation(stable_hlo::subtract(*left, *right, location)?)?,
        DimensionOperation::SaturatingSub(_) => {
            let difference = block.append_operation(stable_hlo::subtract(*left, *right, location)?)?;
            let difference = difference.result(0)?.as_ref();
            let zero = lower_index_constant(0, block, location)?;
            block.append_operation(stable_hlo::maximum(difference, zero, location)?)?
        }
        DimensionOperation::Mul(_) => block.append_operation(stable_hlo::multiply(*left, *right, location)?)?,
        DimensionOperation::Div(_) => block.append_operation(stable_hlo::divide(*left, safe_right, location)?)?,
        DimensionOperation::Rem(_) => block.append_operation(stable_hlo::remainder(*left, safe_right, location)?)?,
        DimensionOperation::Pow(_) => block.append_operation(stable_hlo::power(*left, *right, location)?)?,
    };

    // Because of the same missing data dependency, an unproven subtraction can hand a negative extent to consumers
    // such as `set_dimension_size`, and an unproven addition, multiplication, or power can hand them a wrapped
    // negative, failing inside XLA before the host callback reports the original inputs. Clamping the unproven
    // data path to zero keeps it well-defined, so that the assertion owns the diagnostic.
    let result = if requires_runtime_assertion
        && matches!(
            operation,
            DimensionOperation::Add(_)
                | DimensionOperation::Sub(_)
                | DimensionOperation::Mul(_)
                | DimensionOperation::Pow(_)
        ) {
        let zero = lower_index_constant(0, block, location)?;
        let raw = result.result(0)?.as_ref();
        block.append_operation(stable_hlo::maximum(raw, zero, location)?)?
    } else {
        result
    };

    Ok(vec![result.result(0)?.as_ref()])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, CompilationCacheDomain, DimensionBounds, DimensionFromScalar, DimensionVariable,
        Placeholder, ProgramBuilder, Shape, i1,
    };

    use crate::lowering::tests::{MixedValue, dynamic_dimension, execute_mixed_program};
    use crate::sessions::tests::{domain_mesh, read_first_shard, replicated_scalar_type};
    use crate::tests::{cpu_client, execution_client};
    use crate::{Array, Constant, Operation, Options, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    /// Lowers one binary dimension arithmetic operation over two dimension inputs, whose boundary values are `i64`
    /// scalars, to a rendered StableHLO module.
    fn lowered_binary_dimension_module(
        operation: impl Into<DimensionOperation<DimensionValue>>,
        left_type: DimensionType,
        right_type: DimensionType,
    ) -> Result<String, Error> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(left_type.into());
        let right = builder.add_input(right_type.into());
        let output = builder.add_instruction(operation.into(), Vec::new(), vec![left, right], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let boundary_type = ArrayType::scalar(DataType::I64);
        program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&[boundary_type.clone(), boundary_type.clone()])
                .with_output_types(&[boundary_type])
                .without_boundary_shardings(),
        )
    }

    #[test]
    fn test_lower_dimension_arithmetic() -> Result<(), Error> {
        // Unproven arithmetic keeps a diagnostic assertion on the ordered assertion chain. The assertion custom call
        // has no StableHLO data dependency on the arithmetic, so a subtraction clamps its data path at zero and a
        // division selects a positive divisor, which keeps both well defined until the host callback reports the
        // original inputs.
        let bounds = DimensionBounds::new(0, Some(10))?;
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionSubOperation::new(&left_type, &right_type)?,
                left_type.clone(),
                right_type.clone(),
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %0 = stablehlo.compare LT, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %arg1, %1) {api_version = 4 : i32, backend_config = {actor = "dimension_sub", kind = "sub", left = "left", right = "right"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %3 = stablehlo.subtract %arg0, %arg1 : tensor<i64>
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %4 = stablehlo.maximum %3, %c_0 : tensor<i64>
                    return %4 : tensor<i64>
                  }
                }
            "#},
        );
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionDivOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %0 = stablehlo.compare LT, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %arg1, %1) {api_version = 4 : i32, backend_config = {actor = "dimension_div", kind = "div", left = "left", right = "right"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %c_1 = stablehlo.constant dense<1> : tensor<i64>
                    %3 = stablehlo.compare GT, %arg1, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %4 = stablehlo.select %3, %arg1, %c_1 : tensor<i1>, tensor<i64>
                    %5 = stablehlo.divide %arg0, %4 : tensor<i64>
                    return %5 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_dimension_arithmetic_chains_assertions() -> Result<(), Error> {
        // The assertion of an unproven subtraction joins the ordered assertion chain after the bounds assertions of
        // the gateways that produce its inputs, so that the host reports the first failure in program order.
        let scalar_type = ArrayType::scalar(DataType::I64);
        let bounds = DimensionBounds::new(1, Some(9))?;
        let left_variable = DimensionVariable::new("left", bounds);
        let right_variable = DimensionVariable::new("right", bounds);
        let left_type = DimensionType::from(left_variable.clone());
        let right_type = DimensionType::from(right_variable.clone());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(scalar_type.clone().into());
        let right = builder.add_input(scalar_type.into());
        let left = builder.add_instruction(
            DimensionFromScalarOperation::new(left_variable.into()),
            Vec::new(),
            vec![left],
            None,
        )?[0];
        let right = builder.add_instruction(
            DimensionFromScalarOperation::new(right_variable.into()),
            Vec::new(),
            vec![right],
            None,
        )?[0];
        let difference = builder.add_instruction(
            DimensionOperation::Sub(DimensionSubOperation::new(&left_type, &right_type)?),
            Vec::new(),
            vec![left, right],
            None,
        )?[0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![difference], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.convert %arg0 : tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.compare GE, %0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_0 = stablehlo.constant dense<9> : tensor<i64>
                    %2 = stablehlo.compare LT, %0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.and %1, %2 : tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %0, %4) {api_version = 4 : i32, backend_config = {actor = "dimension_from_scalar", detail = "[1, 9)", kind = "bounds", left = "left"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %6 = stablehlo.convert %arg1 : tensor<i64>
                    %c_1 = stablehlo.constant dense<1> : tensor<i64>
                    %7 = stablehlo.compare GE, %6, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_2 = stablehlo.constant dense<9> : tensor<i64>
                    %8 = stablehlo.compare LT, %6, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %9 = stablehlo.and %7, %8 : tensor<i1>
                    %10 = stablehlo.custom_call @ryft.assert(%9, %6, %5) {api_version = 4 : i32, backend_config = {actor = "dimension_from_scalar", detail = "[1, 9)", kind = "bounds", left = "right"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %c_3 = stablehlo.constant dense<0> : tensor<i64>
                    %11 = stablehlo.compare LT, %0, %c_3, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %12 = stablehlo.custom_call @ryft.assert(%11, %0, %6, %10) {api_version = 4 : i32, backend_config = {actor = "dimension_sub", kind = "sub", left = "left", right = "right"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %13 = stablehlo.subtract %0, %6 : tensor<i64>
                    %c_4 = stablehlo.constant dense<0> : tensor<i64>
                    %14 = stablehlo.maximum %13, %c_4 : tensor<i64>
                    return %14 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_dimension_arithmetic_preserves_checked_diagnostics() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        let bounds = DimensionBounds::new(0, Some(10))?;
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);

        let check = |operation: DimensionOperation<DimensionValue>,
                     valid_inputs: (i64, i64),
                     expected_output: i64,
                     invalid_inputs: (i64, i64),
                     expected_error: &str|
         -> Result<(), Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let left_input = builder.add_input(input_type.clone().into());
            let right_input = builder.add_input(input_type.clone().into());
            let left_operation = DimensionFromScalarOperation::new(left_type.clone());
            let left = builder.add_instruction(left_operation, Vec::new(), vec![left_input], None)?[0];
            let right_operation = DimensionFromScalarOperation::new(right_type.clone());
            let right = builder.add_instruction(right_operation, Vec::new(), vec![right_input], None)?[0];
            let result = builder.add_instruction(operation, Vec::new(), vec![left, right], None)?[0];
            let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![result], None)?[0];
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )?;
            let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
            assert_eq!(lowered.stable_hlo().matches("@ryft.assert").count(), 3, "{}", lowered.stable_hlo());
            let compiled = session.compile_program(&lowered)?;
            let input = |value: i64| {
                Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    value.to_ne_bytes().as_slice(),
                )
            };

            let output = session.execute_program(&compiled, vec![input(valid_inputs.0)?, input(valid_inputs.1)?])?;
            assert_eq!(read_first_shard::<i64>(client, &output[0]), vec![expected_output]);
            assert!(matches!(
                session.execute_program(&compiled, vec![input(invalid_inputs.0)?, input(invalid_inputs.1)?]),
                Err(error) if error.to_string() == expected_error,
            ));
            Ok(())
        };

        check(
            DimensionOperation::Sub(DimensionSubOperation::new(&left_type, &right_type)?),
            (5, 2),
            3,
            (2, 5),
            "`dimension_sub` requires left >= right; got left=2, right=5",
        )?;
        check(
            DimensionOperation::Div(DimensionDivOperation::new(&left_type, &right_type)?),
            (7, 3),
            2,
            (7, 0),
            "`dimension_div` requires right > 0; got left=7, right=0",
        )?;
        check(
            DimensionOperation::Rem(DimensionRemOperation::new(&left_type, &right_type)?),
            (7, 3),
            1,
            (7, 0),
            "`dimension_rem` requires right > 0; got left=7, right=0",
        )?;
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::non_negative(None)?);
        let right_type = DimensionType::new("right", DimensionBounds::non_negative(None)?);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(left_type.into());
        let right = builder.add_input(right_type.into());
        let operation = SaturatingSubOperation::<DimensionType>::new();
        let output = builder.add_instruction(operation, Vec::new(), vec![left, right], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let boundary_type = ArrayType::scalar(DataType::I64);
        assert_eq!(
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .with_input_types(&[boundary_type.clone(), boundary_type.clone()])
                    .with_output_types(&[boundary_type]),
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.subtract %arg0, %arg1 : tensor<i64>
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %1 = stablehlo.maximum %0, %c : tensor<i64>
                    return %1 : tensor<i64>
                  }
                }
            "#},
        );

        // Saturating subtraction clamps at zero and keeps the largest extent.
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(2), MixedValue::Dimension(5)], &[], None)?,
            vec![MixedValue::Dimension(0)],
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[MixedValue::Dimension(i64::MAX), MixedValue::Dimension(0)],
                &[],
                None,
            )?,
            vec![MixedValue::Dimension(i64::MAX)],
        );
        Ok(())
    }

    #[test]
    fn test_constant_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let operation = DimensionOperation::from(ConstantOperation::new(DimensionValue::constant(0)?));
        let output = builder.add_instruction(operation, Vec::new(), Vec::new(), None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&Vec::<ArrayType>::new())
                    .with_output_types(&[ArrayType::scalar(DataType::I64)]),
            )?,
            indoc! {r#"
                module {
                  func.func @main() -> tensor<i64> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    return %c : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_add_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionAddOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_div_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionDivOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.divide %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_from_scalar_operation_lower() -> Result<(), Error> {
        // The input converts to the `i64` extent representation, and one assertion on the ordered assertion chain
        // checks it against the declared bounds.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let dimension =
            builder.add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![input], None)?
                [0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i32>) -> tensor<i64> {
                    %0 = stablehlo.convert %arg0 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.compare GE, %0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_0 = stablehlo.constant dense<9> : tensor<i64>
                    %2 = stablehlo.compare LT, %0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.and %1, %2 : tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %0, %4) {api_version = 4 : i32, backend_config = {actor = "dimension_from_scalar", detail = "[1, 9)", kind = "bounds", left = "extent"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_from_scalar_operation_lower_one_bit() -> Result<(), Error> {
        // The set bit of a signed one-bit integer is `-1`, which no extent admits, as in the reference `Array`.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I1);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(9))?);
        assert!(CoreArray::scalar(i1::new(-1)?)?.to_dimension(extent.clone()).is_err());

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension =
            builder.add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![input], None)?
                [0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let compiled = session.compile_program(&session.lower_program(&program, 0, &Options::new(mesh.clone()))?)?;
        let input =
            |byte: u8| Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, [byte].as_slice());
        let output = session.execute_program(&compiled, vec![input(0)?])?;
        assert_eq!(read_first_shard::<i64>(client, &output[0]), vec![0]);
        let expected =
            "`dimension_from_scalar` failed: input dimension `extent` = -1 is outside its declared bounds [0, 9)";
        assert!(matches!(
            session.execute_program(&compiled, vec![input(1)?]),
            Err(error) if error.to_string() == expected,
        ));
        Ok(())
    }

    #[test]
    fn test_dimension_from_scalar_operation_lower_reports_bounds_failures() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension =
            builder.add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![input], None)?
                [0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        assert_eq!(lowered.stable_hlo().matches("@ryft.assert").count(), 1, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered)?;
        assert!(compiled.invocation().boundary_mapping().requires_assertion_handler());

        // Some PJRT plugins do not serialize executables containing host callbacks. When serialization is available,
        // exercise the path of cache hits and prove that its metadata about runtime features survives restoration.
        // Bytes that serialization just produced must deserialize, so a missing program fails the test.
        let compiled = match session.serialize_program(&compiled)? {
            Some(bytes) => session.deserialize_program(&lowered, bytes.as_slice())?.unwrap(),
            None => compiled,
        };
        assert!(compiled.invocation().boundary_mapping().requires_assertion_handler());

        let valid =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 4i64.to_ne_bytes().as_slice())?;
        let valid = session.execute_program(&compiled, vec![valid])?;
        assert_eq!(read_first_shard::<i64>(client, &valid[0]), vec![4]);

        let invalid = Array::from_host_buffer(&session, input_type, mesh, None, 9i64.to_ne_bytes().as_slice())?;
        assert!(matches!(
            session.execute_program(&compiled, vec![invalid]),
            Err(error) if error.to_string()
                == "`dimension_from_scalar` failed: input dimension `extent` = 9 is outside its declared bounds [1, 9)",
        ));

        Ok(())
    }

    #[test]
    fn test_dimension_from_scalar_operation_lower_unsigned() -> Result<(), Error> {
        // An unsigned 64-bit scalar above the largest `i64` value is reported with its exact value, as in the
        // reference `Array`.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::U64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(5))?);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(extent.clone().into()),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let compiled = session.compile_program(&session.lower_program(&program, 0, &Options::new(mesh.clone()))?)?;
        let input = |value: u64| {
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, value.to_ne_bytes().as_slice())
        };
        let output = session.execute_program(&compiled, vec![input(4)?])?;
        assert_eq!(read_first_shard::<i64>(client, &output[0]), vec![4]);
        // The runtime diagnostic is the one that the reference reports for the same value.
        for value in [5, 1 << 63, u64::MAX] {
            let expected = CoreArray::scalar(value)?.to_dimension(extent.clone()).unwrap_err().to_string();
            assert_eq!(
                session
                    .execute_program(&compiled, vec![input(value)?])
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
                Err(expected),
                "{value}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_dimension_from_scalar_operation_lower_executes_on_multiple_devices() -> Result<(), Error> {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension =
            builder.add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![input], None)?
                [0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        let compiled = session.compile_program(&lowered)?;

        // The bounds assertion runs once, on the first device of the mesh, and reports its failure like on one device.
        let valid =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 4i64.to_ne_bytes().as_slice())?;
        let valid = session.execute_program(&compiled, vec![valid])?;
        assert_eq!(read_first_shard::<i64>(client, &valid[0]), vec![4]);

        let invalid = Array::from_host_buffer(&session, input_type, mesh, None, 9i64.to_ne_bytes().as_slice())?;

        // Several devices execute asynchronously, so the failure may only surface when the output is read.
        let failure = session
            .execute_program(&compiled, vec![invalid])
            .and_then(|outputs| outputs[0].copy_to_host().map(|_| ()));
        assert!(matches!(
            failure,
            Err(error) if error.to_string()
                == "`dimension_from_scalar` failed: input dimension `extent` = 9 is outside its declared bounds [1, 9)",
        ));
        Ok(())
    }

    #[test]
    fn test_dimension_max_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionMaxOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.maximum %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_min_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionMinOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.minimum %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_mul_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionMulOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_pow_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionPowOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.power %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_rem_operation_lower() -> Result<(), Error> {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionRemOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.remainder %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_size_operation_lower() -> Result<(), Error> {
        // Static extents lower to constants, and dynamic extents read the runtime size of their dimension.
        let input_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![
                Dimension::Static(3),
                Dimension::Dynamic(DimensionVariable::new("size", DimensionBounds::new(1, Some(5))?)),
            ]),
        );
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let static_size =
            builder.add_instruction(DimensionSizeOperation::new(&input_type, 0)?, Vec::new(), vec![input], None)?[0];
        let dynamic_size =
            builder.add_instruction(DimensionSizeOperation::new(&input_type, 1)?, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![static_size, dynamic_size],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let boundary_type = ArrayType::scalar(DataType::I64);
        assert_eq!(
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .with_input_types(&[input_type])
                    .with_output_types(&[boundary_type.clone(), boundary_type]),
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3x4xf32>, %arg1: tensor<i32>) -> (tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 1 : (tensor<3x4xf32>, tensor<i32>) -> tensor<3x?xf32, #stablehlo.bounds<?, 4>>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %1 = stablehlo.get_dimension_size %0, dim = 1 : (tensor<3x?xf32, #stablehlo.bounds<?, 4>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    return %c, %2 : tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_size_operation_lower_executes_dynamic_extents() -> Result<(), Error> {
        // A dynamic extent reads its runtime value, including zero, and a zero static extent lowers to a constant.
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(0), dynamic_dimension("size", Some(4))]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let static_size =
            builder.add_instruction(DimensionSizeOperation::new(&input_type, 0)?, Vec::new(), vec![input], None)?[0];
        let dynamic_size =
            builder.add_instruction(DimensionSizeOperation::new(&input_type, 1)?, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![static_size, dynamic_size],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let client = execution_client();
        for extent in [0, 2] {
            assert_eq!(
                execute_mixed_program(client, &program, &[MixedValue::Array(Vec::new(), vec![0, 3])], &[extent], None)?,
                vec![MixedValue::Dimension(0), MixedValue::Dimension(i64::from(extent))],
            );
        }
        Ok(())
    }

    #[test]
    fn test_dimension_sub_operation_lower() -> Result<(), Error> {
        // Bounds that prove the subtraction safe lower it without an assertion and without clamping its result.
        let left_type = DimensionType::new("left", DimensionBounds::new(5, Some(9))?);
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(3))?);
        assert_eq!(
            lowered_binary_dimension_module(
                DimensionSubOperation::new(&left_type, &right_type)?,
                left_type,
                right_type,
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.subtract %arg0, %arg1 : tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dimension_to_scalar_operation_lower() -> Result<(), Error> {
        // Dimensions already use the `i64` scalar representation of the output array.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(DimensionType::new("extent", DimensionBounds::non_negative(None)?).into());
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let boundary_type = ArrayType::scalar(DataType::I64);
        assert_eq!(
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .with_input_types(&[boundary_type.clone()])
                    .with_output_types(&[boundary_type]),
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> tensor<i64> {
                    return %arg0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }
}
