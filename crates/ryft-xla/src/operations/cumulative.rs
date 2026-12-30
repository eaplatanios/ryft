use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CUMULATIVE_OPERATION_NAME, CumulativeKind, CumulativeOperation, DataType, Dimension, ReductionKind,
};
use ryft_mlir::dialects::stable_hlo::Accuracy;
use ryft_mlir::dialects::{chlo, stable_hlo};
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Region, Value as MlirValue,
    ValueRef,
};

use crate::operations::complex::lower_select_wrapped_phase_if_out_of_range;
use crate::operations::exponential::lower_log_add_exp;
use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::{
    build_reduce_body_region, build_reduction_identity_constant, lower_product_combiner,
};
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError, ProgramLoweringOperation,
};

impl LowerableOperation for CumulativeOperation {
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

        let kind = self.kind();
        let axis = self.axis();
        let reverse = self.reverse();
        let input_value = input_values[0];
        let output_array_type = &output_types[0];
        let target_platform = context.target_platform();
        let block = &mut context.block();
        let mlir_context = context.mlir_context();
        let location = context.location();

        // The scanned extent is static by construction, because `ryft-core` type inference rejects a dynamic scanned
        // axis, so a dynamic extent here means the staged program bypassed that rule.
        let extent = match output_array_type.shape().dimensions().get(axis) {
            Some(Dimension::Static(extent)) => *extent,
            _ => {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: CUMULATIVE_OPERATION_NAME.to_string(),
                    reason: format!(
                        "`{CUMULATIVE_OPERATION_NAME}` with kind `{kind}` over dynamically sized axis {axis}",
                    ),
                }));
            }
        };

        // An empty scanned axis accumulates nothing, and a window with zero extent is not a valid `reduce_window`.
        if extent == 0 {
            return Ok(vec![input_value]);
        }

        let element_type = output_array_type.data_type();

        // A structural zero has no payload and both its prefix sums and products stay zero. In particular, its product
        // must not construct a multiplicative identity, which this element type cannot represent.
        if element_type == DataType::Zero {
            return Ok(vec![input_value]);
        }

        // JAX's GPU lowering uses `chlo.scan` for forward sums of statically shaped real arrays. The pinned XLA version
        // imports it as an associative scan and lowers it to a logarithmic tree of reductions. Reverse, complex, and
        // dynamically shaped sums use the window path below.
        if kind == CumulativeKind::Sum
            && !reverse
            && matches!(target_platform, Some("cuda" | "rocm"))
            && element_type.is_real()
            && let Some(shape) = output_array_type.static_shape()
        {
            let mut carry_dimensions = shape.dimensions().to_vec();
            carry_dimensions.remove(axis);
            let carry_tensor_type =
                ArrayType::new_static(element_type, carry_dimensions.clone()).lower(mlir_context, location)?;
            let identity = lower_sum_identity(element_type, block, mlir_context, location)?;
            let initial_value = match carry_dimensions.is_empty() {
                true => identity,
                false => block
                    .append_operation(stable_hlo::broadcast(identity, carry_tensor_type, &[], location)?)?
                    .result(0)?
                    .as_ref(),
            };

            // The body receives one slice of the input and the carry, and returns their sum both as the output slice
            // and as the next carry.
            let mut body_region = mlir_context.region();
            let mut body_block = body_region
                .append_block(mlir_context.block(&[(carry_tensor_type, location), (carry_tensor_type, location)]))?;
            let slice = body_block.argument(0)?.as_ref();
            let carry = body_block.argument(1)?.as_ref();

            let sum = if matches!(element_type, DataType::I1 | DataType::U1) {
                // Boolean addition on the predicate carrier is OR, while one-bit integer addition wraps modulo two.
                body_block.append_operation(stable_hlo::xor(slice, carry, location)?)?
            } else {
                body_block.append_operation(stable_hlo::add(slice, carry, location)?)?
            };
            let sum = sum.result(0)?.as_ref();

            body_block.append_operation(stable_hlo::r#return(&[sum, sum], location)?)?;
            let scan = block.append_operation(chlo::scan(
                &[input_value],
                &[initial_value],
                axis,
                None,
                false,
                Some(true),
                body_region,
                location,
            )?)?;

            return Ok(vec![scan.result(0)?.as_ref()]);
        }

        // Rounded pairwise identities stay neutral in any binary tree, independent of the window extent.
        if matches!(kind, CumulativeKind::LogSumExp)
            && matches!(element_type, DataType::F8E5M3FNU | DataType::F8E8M0FNU | DataType::F6E2M3FN)
        {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: CUMULATIVE_OPERATION_NAME.to_string(),
                reason: format!(
                    "`{CUMULATIVE_OPERATION_NAME}` with kind `{kind}` over `{element_type}`, whose lowest value is not \
                     a `log_add_exp` identity",
                ),
            }));
        }

        // A finite log-sum-exp identity is neutral only after rounding each pair. GPU float normalization can widen
        // the reducer and remove those conversions, so carry the narrow encodings as integers through the window.
        let carrier_type = match (kind, target_platform, element_type) {
            (CumulativeKind::LogSumExp, Some("cuda" | "rocm"), DataType::F4E2M1FN) => Some(DataType::U4),
            (
                CumulativeKind::LogSumExp,
                Some("cuda" | "rocm"),
                DataType::F8E4M3FN | DataType::F8E4M3FNUZ | DataType::F8E4M3B11FNUZ | DataType::F8E5M2FNUZ,
            ) => Some(DataType::U8),
            _ => None,
        };

        // Seed the window with the reducer identity so the padding does not change the prefix.
        let initial_value = match kind {
            CumulativeKind::Sum => lower_sum_identity(element_type, block, mlir_context, location),
            CumulativeKind::Product => ArrayType::scalar(element_type).lower_i64_splat(1, block, location),
            CumulativeKind::LogSumExp if element_type.is_complex() => {
                // Complex types pair negative infinity with a zero imaginary component, whose exponential is exactly
                // zero, rather than using their lowest value, whose imaginary component is infinite too.
                ArrayType::scalar(element_type).lower_f64_splat(f64::NEG_INFINITY, block, location)
            }
            CumulativeKind::LogSumExp => {
                // Real formats with infinity use negative infinity, while the supported formats without infinities use
                // their lowest value, which remains an identity after each rounded pairwise combination regardless of
                // prefix length.
                build_reduction_identity_constant(ReductionKind::Max, element_type, block, mlir_context, location)
            }
            CumulativeKind::Max => {
                build_reduction_identity_constant(ReductionKind::Max, element_type, block, mlir_context, location)
            }
            CumulativeKind::Min => {
                build_reduction_identity_constant(ReductionKind::Min, element_type, block, mlir_context, location)
            }
        }?;

        let (input_value, initial_value) = if let Some(carrier_type) = carrier_type {
            let input_type = output_array_type.clone().with_data_type(carrier_type).lower(mlir_context, location)?;
            let initial_type = ArrayType::scalar(carrier_type).lower(mlir_context, location)?;
            let input = block.append_operation(stable_hlo::bitcast_convert(input_value, input_type, location)?)?;
            let initial =
                block.append_operation(stable_hlo::bitcast_convert(initial_value, initial_type, location)?)?;
            (input.result(0)?.as_ref(), initial.result(0)?.as_ref())
        } else {
            (input_value, initial_value)
        };

        let reduction_kind = match kind {
            CumulativeKind::Sum => Some(ReductionKind::Sum),
            CumulativeKind::Product | CumulativeKind::LogSumExp => None,
            CumulativeKind::Max => Some(ReductionKind::Max),
            CumulativeKind::Min => Some(ReductionKind::Min),
        };

        let body_region = if let Some(reduction_kind) = reduction_kind
            && !matches!(element_type, DataType::I1 | DataType::U1)
        {
            build_reduce_body_region(
                reduction_kind,
                element_type,
                FloatExtremumForm::TotalOrder,
                mlir_context,
                location,
            )?
        } else {
            // Product, log-sum-exp, and one-bit integer combiners build their body over a pair of scalar block
            // arguments.
            let scalar_tensor_type = ArrayType::scalar(element_type).lower(mlir_context, location)?;
            let argument_type = if let Some(carrier_type) = carrier_type {
                ArrayType::scalar(carrier_type).lower(mlir_context, location)?
            } else {
                scalar_tensor_type
            };

            let mut region = mlir_context.region();
            let mut body_block =
                region.append_block(mlir_context.block(&[(argument_type, location), (argument_type, location)]))?;
            let left = body_block.argument(0)?.as_ref();
            let right = body_block.argument(1)?.as_ref();
            let (left, right) = if carrier_type.is_some() {
                let left =
                    body_block.append_operation(stable_hlo::bitcast_convert(left, scalar_tensor_type, location)?)?;
                let right =
                    body_block.append_operation(stable_hlo::bitcast_convert(right, scalar_tensor_type, location)?)?;
                (left.result(0)?.as_ref(), right.result(0)?.as_ref())
            } else {
                (left, right)
            };

            // One-bit integers use a predicate carrier. Addition wraps modulo two, which is XOR, and signed `I1`
            // extrema reverse the Boolean order because the set bit represents -1 rather than +1.
            let body_value = match kind {
                CumulativeKind::Sum if matches!(element_type, DataType::I1 | DataType::U1) => {
                    body_block.append_operation(stable_hlo::xor(left, right, location)?)?.result(0)?.as_ref()
                }
                CumulativeKind::Max | CumulativeKind::Min if matches!(element_type, DataType::I1 | DataType::U1) => {
                    let use_or = (kind == CumulativeKind::Min) == (element_type == DataType::I1);
                    let combined = if use_or {
                        body_block.append_operation(stable_hlo::or(left, right, location)?)?
                    } else {
                        body_block.append_operation(stable_hlo::and(left, right, location)?)?
                    };
                    combined.result(0)?.as_ref()
                }
                CumulativeKind::LogSumExp if element_type.is_complex() => {
                    // An operand whose real component is negative infinity has a zero exponential, so it leaves the
                    // other operand unchanged. The complex expansion cannot see this when both operands are such values
                    // (e.g., the `-∞ + 0i` initial values that pad every window), because its lexicographic difference
                    // is then NaN, so the body selects around it, just like the eager kernel does.
                    let scalar_type = ArrayType::scalar(element_type);
                    let combined =
                        lower_log_add_exp(left, right, &scalar_type, &mut body_block, mlir_context, location)?;
                    let part_type =
                        ArrayType::scalar(if element_type == DataType::C64 { DataType::F32 } else { DataType::F64 });
                    let negative_infinity = part_type.lower_f64_splat(f64::NEG_INFINITY, &mut body_block, location)?;
                    let mut negative_infinity_masks = Vec::with_capacity(2);
                    for operand in [left, right] {
                        let real =
                            body_block.append_operation(stable_hlo::real(operand, location)?)?.result(0)?.as_ref();
                        let mask = body_block.append_operation(stable_hlo::compare(
                            real,
                            negative_infinity,
                            stable_hlo::ComparisonDirection::Equal,
                            stable_hlo::ComparisonType::Float,
                            location,
                        )?)?;
                        negative_infinity_masks.push(mask.result(0)?.as_ref());
                    }
                    let (left_is_negative_infinity, right_is_negative_infinity) =
                        (negative_infinity_masks[0], negative_infinity_masks[1]);
                    let guarded = body_block
                        .append_operation(stable_hlo::select(left_is_negative_infinity, right, combined, location)?)?
                        .result(0)?
                        .as_ref();
                    body_block
                        .append_operation(stable_hlo::select(right_is_negative_infinity, left, guarded, location)?)?
                        .result(0)?
                        .as_ref()
                }
                CumulativeKind::LogSumExp => lower_log_add_exp(
                    left,
                    right,
                    &ArrayType::scalar(element_type),
                    &mut body_block,
                    mlir_context,
                    location,
                )?,
                _ => lower_product_combiner(left, right, element_type, &mut body_block, location)?,
            };

            let body_value = if carrier_type.is_some() {
                let bits =
                    body_block.append_operation(stable_hlo::bitcast_convert(body_value, argument_type, location)?)?;
                bits.result(0)?.as_ref()
            } else {
                body_value
            };

            body_block.append_operation(stable_hlo::r#return(&[body_value], location)?)?;
            region
        };

        let rank = output_array_type.rank();

        // Use JAX's full-width window, padding one end to cover prefixes or suffixes. The reducer's identity makes that
        // padding inert. XLA's `TryOptimizeAssociativeScan` recognizes both padding directions and rewrites the windows
        // into a logarithmic tree of strided reductions.
        let mut window_dimensions = vec![1; rank];
        window_dimensions[axis] = extent;
        let mut padding = vec![(0, 0); rank];
        padding[axis] = match reverse {
            true => (0, extent - 1),
            false => (extent - 1, 0),
        };

        let result = block.append_operation(stable_hlo::reduce_window(
            &[input_value],
            &[initial_value],
            &window_dimensions,
            None,
            None,
            None,
            Some(&padding),
            body_region,
            location,
        )?)?;

        let result = result.result(0)?.as_ref();

        if carrier_type.is_some() {
            let output_type = output_array_type.lower(mlir_context, location)?;
            let result = block.append_operation(stable_hlo::bitcast_convert(result, output_type, location)?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        let result = if kind == CumulativeKind::LogSumExp && element_type.is_complex() {
            // A window can return an input without combining it, so wrap its phase to match the principal logarithm
            // used for other prefixes. Sine and cosine handle large phases more accurately than taking a floating-point
            // remainder by 2π.
            let part_type = output_array_type.clone().with_data_type(if element_type == DataType::C64 {
                DataType::F32
            } else {
                DataType::F64
            });

            let real = block.append_operation(stable_hlo::real(result, location)?)?.result(0)?.as_ref();
            let imaginary = block.append_operation(stable_hlo::imag(result, location)?)?.result(0)?.as_ref();
            let sine = block
                .append_operation(stable_hlo::sine(imaginary, Accuracy::Default, location)?)?
                .result(0)?
                .as_ref();
            let cosine = block
                .append_operation(stable_hlo::cosine(imaginary, Accuracy::Default, location)?)?
                .result(0)?
                .as_ref();
            let wrapped_phase = block.append_operation(stable_hlo::atan2(sine, cosine, location)?)?.result(0)?.as_ref();
            let imaginary =
                lower_select_wrapped_phase_if_out_of_range(imaginary, wrapped_phase, &part_type, block, location)?;
            block.append_operation(stable_hlo::complex(real, imaginary, location)?)?.result(0)?.as_ref()
        } else {
            result
        };

        Ok(vec![result])
    }
}

/// Lowers the scalar identity that seeds every cumulative sum over `element_type`. Formats with signed zeros use `-0.0`
/// (paired with a `-0.0` imaginary component for complex types), because `-0.0 + x` is exactly `x` for both zeros,
/// whereas the `+0.0` that seeds a sum reduction would turn a prefix of negative zeros into `+0.0` and disagree
/// with a sequential scan. Integers and the floating-point formats without a negative zero use their ordinary zero.
fn lower_sum_identity<'b, 'c: 'b, 't: 'c>(
    element_type: DataType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if element_type.is_complex() {
        let part_type = ArrayType::scalar(if element_type == DataType::C64 { DataType::F32 } else { DataType::F64 });
        let negative_zero = part_type.lower_f64_splat(-0.0, block, location)?;
        return Ok(block
            .append_operation(stable_hlo::complex(negative_zero, negative_zero, location)?)?
            .result(0)?
            .as_ref());
    }

    if element_type.is_floating_point()
        && !matches!(
            element_type,
            DataType::F8E4M3FNUZ
                | DataType::F8E4M3B11FNUZ
                | DataType::F8E5M2FNUZ
                | DataType::F8E5M3FNU
                | DataType::F8E8M0FNU,
        )
    {
        return ArrayType::scalar(element_type).lower_f64_splat(-0.0, block, location);
    }

    build_reduction_identity_constant(ReductionKind::Sum, element_type, block, mlir_context, location)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayOperation, CompiledFunction as CoreCompiledFunction, Cumulative, DimensionBounds,
        DimensionVariable, Instruction, Maximum, Placeholder, Reduce, Shape, Sharding, associative_scan,
    };
    use ryft_mlir::{Context as MlirContext, Location};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, lowered_unary_module,
        unproject_plain_program,
    };
    use crate::sessions::tests::{domain_mesh, read_first_shard, replicated_vector_type};
    use crate::tests::{execution_client, replicated_array, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayConstant, CompilationOptions, CompiledFunction, LoweringOptions, ProgramLoweringExtension, Session,
        Type, Value, compile, stage,
    };

    use super::*;

    #[test]
    fn test_cumulative_operation_lower() -> Result<(), Error> {
        // A forward scan pads `(n - 1, 0)` on the scanned axis so that the window of full extent ending at output
        // position `i` covers input positions `0..=i`, with the padded positions made inert by the summation
        // identity that also seeds the window.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                DataType::F32,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[3, 0]]> : tensor<1x2xi64>, \
                      window_dimensions = array<i64: 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );

        // A reverse scan keeps the same window and flips the padding to `(0, n - 1)`, so the window starting at
        // output position `i` covers input positions `i..n`.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum).with_reverse(true)),
                DataType::F32,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[0, 3]]> : tensor<1x2xi64>, \
                      window_dimensions = array<i64: 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );

        // Every axis other than the scanned one keeps a unit window and no padding, so the scan runs independently
        // per row rather than mixing rows.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(1, CumulativeKind::Sum)),
                DataType::F32,
                vec![2, 3],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
                    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[0, 0], [2, 0]]> : tensor<2x2xi64>, \
                      window_dimensions = array<i64: 1, 3>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }) : (tensor<2x3xf32>, tensor<f32>) -> tensor<2x3xf32>
                    return %0 : tensor<2x3xf32>
                  }
                }
            "},
        );

        // An empty scanned axis accumulates nothing and would give `reduce_window` a degenerate window with zero
        // extent, so the lowering forwards the input instead of emitting any operation.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                DataType::F32,
                vec![0, 2],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<0x2xf32>) -> tensor<0x2xf32> {
                    return %arg0 : tensor<0x2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_other_kinds() -> Result<(), Error> {
        // A prefix product keeps the scan's window and padding shape and differs from the summation only in its
        // reducer body and in the multiplicative identity seeding every window.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Product)),
                DataType::F32,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[3, 0]]> : tensor<1x2xi64>, \
                      window_dimensions = array<i64: 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.multiply %arg1, %arg2 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );

        // The running maximum seeds its windows with negative infinity and reuses the portable total order reducer
        // body that `reduce` uses, so signed zeros order correctly and NaNs propagate on every backend.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Max)),
                DataType::F32,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[3, 0]]> : tensor<1x2xi64>, \
                      window_dimensions = array<i64: 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.compare GT, %arg1, %arg2, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f32>
                      %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f32>
                      %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f32>
                      stablehlo.return %6 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );

        // The running minimum is the mirrored construction, seeded with positive infinity, and its reverse direction
        // flips the padding exactly as the summation's does.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Min).with_reverse(true)),
                DataType::F32,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %cst = stablehlo.constant dense<0x7F800000> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[0, 3]]> : tensor<1x2xi64>, \
                      window_dimensions = array<i64: 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.compare LT, %arg1, %arg2, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f32>
                      %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f32>
                      %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f32>
                      stablehlo.return %6 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );

        // The running `log(sum(exp(x)))` inlines the whole guarded `log_add_exp` expansion into the reducer body and
        // seeds its windows with negative infinity, whose exponential is the inner sum's zero identity.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::LogSumExp)),
                DataType::F16,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %cst = stablehlo.constant dense<0xFC00> : tensor<f16>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[3, 0]]> : tensor<1x2xi64>, \
                      window_dimensions = array<i64: 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f16>, %arg2: tensor<f16>):
                      %1 = stablehlo.convert %arg1 : (tensor<f16>) -> tensor<f32>
                      %2 = stablehlo.convert %arg2 : (tensor<f16>) -> tensor<f32>
                      %3 = stablehlo.subtract %1, %2 : tensor<f32>
                      %4 = stablehlo.compare NE, %3, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %5 = stablehlo.add %1, %2 : tensor<f32>
                      %6 = stablehlo.abs %3 : tensor<f32>
                      %7 = stablehlo.negate %6 : tensor<f32>
                      %8 = stablehlo.exponential %7 : tensor<f32>
                      %9 = stablehlo.log_plus_one %8 : tensor<f32>
                      %10 = stablehlo.maximum %1, %2 : tensor<f32>
                      %11 = stablehlo.add %10, %9 : tensor<f32>
                      %12 = stablehlo.select %4, %5, %11 : tensor<i1>, tensor<f32>
                      %13 = stablehlo.convert %12 : (tensor<f32>) -> tensor<f16>
                      stablehlo.return %13 : tensor<f16>
                    }) : (tensor<4xf16>, tensor<f16>) -> tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_executes() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let increasing = replicated_array(
            &session,
            &mesh,
            DataType::F32,
            &[4],
            values_to_bytes(&[0.5f32, 1.25, 2.0, 3.75]).as_slice(),
        );
        let alternating = replicated_array(
            &session,
            &mesh,
            DataType::F32,
            &[4],
            values_to_bytes(&[4f32, 0.25, -1.5, 2.5]).as_slice(),
        );
        let read = |array: Array| -> Result<Vec<f32>, Error> { Ok(array.copy_to_host()?.elements::<f32>()?) };

        // Dyadic inputs keep every sum and product exact, whatever tree the scan combines them in.
        assert_eq!(read(increasing.cumulative_sum(0)?)?, vec![0.5, 1.75, 3.75, 7.5]);
        assert_eq!(read(increasing.reverse_cumulative_sum(0)?)?, vec![7.5, 7.0, 5.75, 3.75]);
        assert_eq!(read(increasing.cumulative_product(0)?)?, vec![0.5, 0.625, 1.25, 4.6875]);
        assert_eq!(read(increasing.reverse_cumulative_product(0)?)?, vec![4.6875, 9.375, 7.5, 3.75]);

        // A running maximum of an increasing input distinguishes a prefix from a global maximum, and the extrema of the
        // alternating input distinguish them from a pass-through input in both directions.
        assert_eq!(read(increasing.cumulative_max(0)?)?, vec![0.5, 1.25, 2.0, 3.75]);
        assert_eq!(read(alternating.reverse_cumulative_max(0)?)?, vec![4.0, 2.5, 2.5, 2.5]);
        assert_eq!(read(alternating.cumulative_min(0)?)?, vec![4.0, 0.25, -1.5, -1.5]);
        assert_eq!(read(alternating.reverse_cumulative_min(0)?)?, vec![-1.5, -1.5, -1.5, 2.5]);

        // The log-sum-exp body rounds its transcendental functions differently from the host.
        let log_sum_exp = read(increasing.cumulative_log_sum_exp(0)?)?;
        let expected = [
            0.5f64,
            (0.5f64.exp() + 1.25f64.exp()).ln(),
            (0.5f64.exp() + 1.25f64.exp() + 2f64.exp()).ln(),
            (0.5f64.exp() + 1.25f64.exp() + 2f64.exp() + 3.75f64.exp()).ln(),
        ];
        assert_eq!(log_sum_exp.len(), expected.len());
        for (actual, expected) in log_sum_exp.into_iter().zip(expected) {
            assert!((f64::from(actual) - expected).abs() < 1e-5, "{actual} vs {expected}");
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // Running real extrema propagate NaNs and order `-0.0` below `+0.0`, complex extrema compare their real
        // components first, and sums of negative zeros stay negative. Integer sums and products wrap, and the
        // remaining inputs keep every sum and product exact, so the compiled scans must agree with the reference
        // backend bit for bit in both directions. Complex extrema of NaNs are left out, because the lexicographic
        // selection is not associative for them, so their result depends on the unspecified combination order.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let arithmetic = [CumulativeKind::Sum, CumulativeKind::Product];
        let extrema = [CumulativeKind::Max, CumulativeKind::Min];
        let cases = [
            (DataType::F32, values_to_bytes(&[0.5f32, -1.25, 2.0, 3.0, -0.0]), arithmetic.as_slice()),
            (DataType::F32, values_to_bytes(&[-0.0f32, 0.0, -0.0, 1.0, f32::NAN, -2.0]), extrema.as_slice()),
            (DataType::I32, values_to_bytes(&[i32::MAX, 1, -3, 65536, 65536]), &[arithmetic, extrema].concat()),
            (
                DataType::C64,
                values_to_bytes(&[
                    Complex::new(1f32, 1.0),
                    Complex::new(2.0, -1.0),
                    Complex::new(0.5, 0.0),
                    Complex::new(-1.0, 2.0),
                ]),
                arithmetic.as_slice(),
            ),
            (
                DataType::C64,
                values_to_bytes(&[
                    Complex::new(1f32, 2.0),
                    Complex::new(1.0, 3.0),
                    Complex::new(0.0, 5.0),
                    Complex::new(-1.0, 7.0),
                    Complex::new(2.0, 0.0),
                ]),
                extrema.as_slice(),
            ),
        ];
        for (data_type, bytes, kinds) in cases {
            let length = bytes.len() / (data_type.bit_width() / 8);
            let input = replicated_array(&session, &mesh, data_type, &[length], &bytes);
            let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [length]), &bytes)?;
            for &kind in kinds {
                for reverse in [false, true] {
                    assert_eq!(
                        input.cumulative(0, kind, reverse)?.copy_to_host_bytes()?,
                        reference.cumulative(0, kind, reverse)?.logical_bytes(),
                        "{data_type} {kind} reverse={reverse}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_dynamically_sized_scanned_axis() -> Result<(), Error> {
        // The window extent of the emitted `reduce_window` is the scanned extent, so the scan has no lowering when
        // that extent is only known at runtime. `ryft-core` type inference already keeps the scanned axis static,
        // which is why reaching the lowering's own guard takes an unchecked instruction whose output type carries a
        // dynamic scanned dimension. The diagnostic names the scan the caller wrote, not the shared window helper.
        let scanned = DimensionVariable::new("scanned", DimensionBounds::new(1, Some(5))?);
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(scanned)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(dynamic_type.clone());
        let output = builder.add_variable(dynamic_type);
        builder.add_instruction_unchecked(Instruction::new(
            ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::LogSumExp)),
            vec![input],
            vec![output],
            Vec::new(),
        ));
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "`cumulative` with kind `log_sum_exp` over dynamically sized axis 0",
        ));
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_dynamic_unscanned_axis() -> Result<(), Error> {
        // A dynamic unscanned axis keeps the scanned extent static, so the window lowering applies, and the padded rows
        // of the allocation never reach the live rows of the result.
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("rows", Some(5)), Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let sum =
            builder.add_instruction(CumulativeOperation::new(1, CumulativeKind::Sum), Vec::new(), vec![input], None)?
                [0];
        let maximum = builder.add_instruction(
            CumulativeOperation::new(1, CumulativeKind::Max).with_reverse(true),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![sum, maximum],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let values = vec![1.0, 2.0, 3.0, 4.0, -5.0, 6.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0];
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &unproject_plain_program(program),
                &[MixedValue::Array(values, vec![4, 3])],
                &[2],
                None,
            )?,
            [
                MixedValue::Array(vec![1.0, 3.0, 6.0, 4.0, -1.0, 5.0], vec![2, 3]),
                MixedValue::Array(vec![3.0, 3.0, 3.0, 6.0, 6.0, 6.0], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_structural_zero() -> Result<(), Error> {
        for kind in [CumulativeKind::Sum, CumulativeKind::Product] {
            for reverse in [false, true] {
                assert_eq!(
                    lowered_unary_module(
                        ArrayOperation::Cumulative(CumulativeOperation::new(0, kind).with_reverse(reverse)),
                        DataType::Zero,
                        vec![3],
                    )?,
                    indoc! {"
                        module {
                          func.func @main() {
                            %c = stablehlo.constant dense<false> : tensor<i1>
                            %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<3xi1>
                            return
                          }
                        }
                    "}
                    .to_string(),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_sum_to_chlo_scan_on_gpu() -> Result<(), Error> {
        // GPU targets lower a forward cumulative sum to `chlo.scan`, whose body adds each slice to the running sum of
        // its row, seeded with the sum identity broadcast over the unscanned axes. A reverse scan keeps the
        // `reduce_window` form over the full prefix.
        let lower = |operation: CumulativeOperation, target_platform: &str| -> Result<String, Error> {
            let input_type = ArrayType::new_static(DataType::F32, [2, 4]);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output =
                builder.add_instruction(ArrayOperation::Cumulative(operation), Vec::new(), vec![input], None)?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let program = unproject_plain_program(program);
            Ok(program
                .to_mlir("main", &LoweringOptions::new().with_target_platform(Some(target_platform)))?
                .into_stable_hlo())
        };
        for target_platform in ["cuda", "rocm"] {
            assert_eq!(
                lower(CumulativeOperation::new(1, CumulativeKind::Sum), target_platform)?,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
                        %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
                        %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2xf32>
                        %1:2 = chlo.scan(%arg0) inits (%0) dimension=1  attributes {is_associative = true} {
                        ^bb0(%input: tensor<2xf32>, %carry: tensor<2xf32>):
                          %2 = stablehlo.add %input, %carry : tensor<2xf32>
                          stablehlo.return %2, %2 : tensor<2xf32>, tensor<2xf32>
                        } : (tensor<2x4xf32>, tensor<2xf32>) -> (tensor<2x4xf32>, tensor<2xf32>)
                        return %1#0 : tensor<2x4xf32>
                      }
                    }
                "},
            );
        }
        assert_eq!(
            lower(CumulativeOperation::new(1, CumulativeKind::Sum).with_reverse(true), "cuda")?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
                    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
                    %0 = \"stablehlo.reduce_window\"(%arg0, %cst) <{\
                      padding = dense<[[0, 0], [0, 3]]> : tensor<2x2xi64>, \
                      window_dimensions = array<i64: 1, 4>\
                    }> ({
                    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
                      %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
                    return %0 : tensor<2x4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_one_bit_sum_on_gpu() -> Result<(), Error> {
        for data_type in [DataType::I1, DataType::U1] {
            let input_type = ArrayType::new_static(data_type, [2, 4]);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                CumulativeOperation::new(1, CumulativeKind::Sum),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let program = unproject_plain_program(program);
            for target_platform in ["cuda", "rocm"] {
                assert_eq!(
                    program
                        .to_mlir("main", &LoweringOptions::new().with_target_platform(Some(target_platform)))?
                        .into_stable_hlo(),
                    indoc! {"
                        module {
                          func.func @main(%arg0: tensor<2x4xi1>) -> tensor<2x4xi1> {
                            %c = stablehlo.constant dense<false> : tensor<i1>
                            %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<2xi1>
                            %1:2 = chlo.scan(%arg0) inits (%0) dimension=1  attributes {is_associative = true} {
                            ^bb0(%input: tensor<2xi1>, %carry: tensor<2xi1>):
                              %2 = stablehlo.xor %input, %carry : tensor<2xi1>
                              stablehlo.return %2, %2 : tensor<2xi1>, tensor<2xi1>
                            } : (tensor<2x4xi1>, tensor<2xi1>) -> (tensor<2x4xi1>, tensor<2xi1>)
                            return %1#0 : tensor<2x4xi1>
                          }
                        }
                    "},
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_sum_matches_sequential_scan() -> Result<(), Error> {
        // Forward real sums lower to `chlo.scan` on GPU targets and to a `reduce_window` over the full prefix
        // elsewhere, while reverse sums keep the `reduce_window` form everywhere. Small integral values keep every
        // `f32` prefix sum exact, so every form must agree with a sequential scan bit for bit, including along a
        // scanned axis longer than one thousand elements, which spans several levels of the parallel scan.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (rows, columns) = (3, 1025);
        let values = (0..rows * columns).map(|index| (index % 7) as f32).collect::<Vec<_>>();
        let input =
            replicated_array(&session, &mesh, DataType::F32, &[rows, columns], values_to_bytes(&values).as_slice());
        let mut forward = values.clone();
        for row in forward.chunks_mut(columns) {
            (1..columns).for_each(|column| row[column] += row[column - 1]);
        }
        let mut reverse = values.clone();
        for row in reverse.chunks_mut(columns) {
            (0..columns - 1).rev().for_each(|column| row[column] += row[column + 1]);
        }
        assert_eq!(input.cumulative_sum(1)?.copy_to_host()?.elements::<f32>()?, forward);
        assert_eq!(input.reverse_cumulative_sum(1)?.copy_to_host()?.elements::<f32>()?, reverse);

        // Integer sums take the same path as real sums, here along the leading axis.
        let integers = replicated_array(
            &session,
            &mesh,
            DataType::I32,
            &[4, 2],
            &values_to_bytes(&[1i32, -2, 3, 4, -5, 6, 7, -8]),
        );
        assert_eq!(integers.cumulative_sum(0)?.copy_to_host()?.elements::<i32>()?, vec![1, -2, 4, 2, -1, 8, 6, 0]);
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_sum_executes_with_gradient() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;

        let input_type = replicated_vector_type(&mesh, 4);
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let source = || {
            Array::from_host_buffer(
                &engine,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
        };

        // The compiled `reduce_window` scan reproduces the exact prefix sums of the input, and its reverse
        // direction the exact suffix sums.
        // The traced closures of this test cannot return errors, so a failed operation panics the test.
        let forward: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.cumulative_sum(0).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let output = forward.executable().execute(&engine, source()?)?;
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.0, 3.0, 6.0, 10.0]);

        let reverse: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.reverse_cumulative_sum(0).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let output = reverse.executable().execute(&engine, source()?)?;
        assert_eq!(read_first_shard::<f32>(client, &output), vec![10.0, 9.0, 7.0, 4.0]);

        // Reverse mode differentiation through the compiled scan exercises the transposed direction end to end.
        // Summing every prefix weights element `i` by the number of prefixes that contain it, so the gradient is the
        // reverse scan of ones.
        let total: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.cumulative_sum(0).unwrap().reduce(&[0], ReductionKind::Sum).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let gradient: CompiledFunction<ArrayType, ArrayType> = total.gradient(&engine)?;
        let output = gradient.executable().execute(&engine, source()?)?;
        assert_eq!(read_first_shard::<f32>(client, &output), vec![4.0, 3.0, 2.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_non_linear_executes_with_gradient() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let input_type = replicated_vector_type(&mesh, 4);
        let values = [2.0f32, 1.0, 3.0, 4.0];

        // The gradient of the sum of the prefixes adds the derivatives of all prefixes that contain an element. The
        // derivative of `log(exp(x[0]) + ... + exp(x[j]))` with respect to `x[i]` is `exp(x[i] - prefix[j])`.
        let sums = values.iter().scan(0.0, |sum, value| {
            *sum += value.exp();
            Some(*sum)
        });
        let inverses = sums.map(|sum| 1.0 / sum).collect::<Vec<_>>();
        let log_sum_exp = (0..4).map(|index| values[index].exp() * inverses[index..].iter().sum::<f32>()).collect();
        for (kind, expected) in [
            (CumulativeKind::Product, vec![17.0, 32.0, 10.0, 6.0]),
            (CumulativeKind::Max, vec![2.0, 0.0, 1.0, 1.0]),
            (CumulativeKind::Min, vec![1.0, 3.0, 0.0, 0.0]),
            (CumulativeKind::LogSumExp, log_sum_exp),
        ] {
            // The traced closure cannot return errors, so a failed operation panics the test.
            let total: CompiledFunction<ArrayType, ArrayType> = compile(
                |x| x.cumulative(0, kind, false).unwrap().reduce(&[0], ReductionKind::Sum).unwrap(),
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )?;
            let gradient: CompiledFunction<ArrayType, ArrayType> = total.gradient(&session)?;
            let output = read_first_shard::<f32>(client, &gradient.executable().execute(&session, input)?);
            assert!(
                output
                    .iter()
                    .zip(&expected)
                    .all(|(output, expected): (&f32, &f32)| (output - expected).abs() < 1e-5),
                "{kind}: {output:?} instead of {expected:?}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_log_sum_exp_identities() -> Result<(), Error> {
        // Invalid unchecked programs still cannot seed a fold with a value that is not an identity.
        for element_type in [DataType::F6E2M3FN, DataType::F8E5M3FNU, DataType::F8E8M0FNU] {
            let array_type = ArrayType::new(element_type, Shape::new(vec![Dimension::Static(4)]));
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(array_type.clone());
            let output = builder.add_variable(array_type);
            builder.add_instruction_unchecked(Instruction::new(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::LogSumExp)),
                vec![input],
                vec![output],
                Vec::new(),
            ));
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let options = LoweringOptions::new().without_pruning();
            assert!(matches!(
                unproject_plain_program(program).to_rendered_mlir("main", &options),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                    if reason == format!(
                           "`cumulative` with kind `log_sum_exp` over `{element_type}`, whose lowest value is not a \
                            `log_add_exp` identity",
                       ),
            ));
        }

        // The lowest finite value seeds the windows of formats without infinities. Every rounded pairwise combination
        // of it with itself returns it again, so a scan of any length over it stays at it, including a scan longer
        // than the parallel scan's first levels.
        // The XLA CPU runtime cannot transfer `f6e3m2fn` buffers, so that format is only lowered.
        let module = lowered_unary_module(
            ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::LogSumExp)),
            DataType::F6E3M2FN,
            vec![3001],
        )?;
        assert_eq!(
            module,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<3001xf6E3M2FN>) -> tensor<3001xf6E3M2FN> {
                %cst = stablehlo.constant dense<-2.800000e+01> : tensor<f6E3M2FN>
                %0 = "stablehlo.reduce_window"(%arg0, %cst) <{padding = dense<[[3000, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 3001>}> ({
                ^bb0(%arg1: tensor<f6E3M2FN>, %arg2: tensor<f6E3M2FN>):
                  %1 = stablehlo.convert %arg1 : (tensor<f6E3M2FN>) -> tensor<f32>
                  %2 = stablehlo.convert %arg2 : (tensor<f6E3M2FN>) -> tensor<f32>
                  %3 = stablehlo.subtract %1, %2 : tensor<f32>
                  %4 = stablehlo.compare NE, %3, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %5 = stablehlo.add %1, %2 : tensor<f32>
                  %6 = stablehlo.abs %3 : tensor<f32>
                  %7 = stablehlo.negate %6 : tensor<f32>
                  %8 = stablehlo.exponential %7 : tensor<f32>
                  %9 = stablehlo.log_plus_one %8 : tensor<f32>
                  %10 = stablehlo.maximum %1, %2 : tensor<f32>
                  %11 = stablehlo.add %10, %9 : tensor<f32>
                  %12 = stablehlo.select %4, %5, %11 : tensor<i1>, tensor<f32>
                  %13 = stablehlo.convert %12 : (tensor<f32>) -> tensor<f6E3M2FN>
                  stablehlo.return %13 : tensor<f6E3M2FN>
                }) : (tensor<3001xf6E3M2FN>, tensor<f6E3M2FN>) -> tensor<3001xf6E3M2FN>
                return %0 : tensor<3001xf6E3M2FN>
              }
            }
            "#},
        );
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for (data_type, lowest) in [
            (DataType::F4E2M1FN, vec![0x0f]),
            (DataType::F8E4M3B11FNUZ, vec![0xff]),
            (DataType::F8E4M3FNUZ, vec![0xff]),
            (DataType::F8E5M2FNUZ, vec![0xff]),
            (DataType::F32, f32::MIN.to_ne_bytes().to_vec()),
        ] {
            let bytes = lowest.repeat(3001);
            let input = replicated_array(&session, &mesh, data_type, &[3001], &bytes);
            assert_eq!(input.cumulative_log_sum_exp(0)?.copy_to_host_bytes()?, bytes, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_log_sum_exp_executes() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;

        let input_type = replicated_vector_type(&mesh, 4);
        let source = |values: [f32; 4]| {
            Array::from_host_buffer(
                &engine,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
        };
        // Both lowerings are expansions over transcendental StableHLO operations, so the compiled results are
        // compared within a tolerance scaled to the magnitude of the expected `f32` value.
        let assert_close = |observed: &[f32], expected: &[f32]| {
            assert_eq!(observed.len(), expected.len());
            for (index, (observed, expected)) in observed.iter().zip(expected).enumerate() {
                let tolerance = 1e-6 * expected.abs().max(1.0);
                assert!(
                    (observed - expected).abs() <= tolerance,
                    "element {index}: compiled {observed} but expected {expected}",
                );
            }
        };

        // The compiled guarded expansion returns `log(4)` for four equal zeros, and the same value shifted by the
        // maximum for four equal thousands, where an unshifted `sum(exp(x))` would have overflowed `f32` outright.
        // The traced closures of this test cannot return errors, so a failed operation panics the test.
        let reduced: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.reduce_log_sum_exp(&[0]).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let output = reduced.executable().execute(&engine, source([0.0; 4])?)?;
        assert_close(&read_first_shard::<f32>(client, &output), &[4.0f32.ln()]);
        let output = reduced.executable().execute(&engine, source([1000.0; 4])?)?;
        assert_close(&read_first_shard::<f32>(client, &output), &[1000.0 + 4.0f32.ln()]);

        // The reverse prefix scan folds the pairwise stable `log_add_exp` over each suffix, so position `i` of an
        // input of zeros holds `log(4 - i)` and the final position holds `log(1) = 0`.
        let scanned: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.reverse_cumulative_log_sum_exp(0).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let output = scanned.executable().execute(&engine, source([0.0; 4])?)?;
        assert_close(&read_first_shard::<f32>(client, &output), &[4.0f32.ln(), 3.0f32.ln(), 2.0f32.ln(), 0.0]);
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_one_bit_integers_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bits = [1, 1, 0, 1];
        for data_type in [DataType::I1, DataType::U1] {
            let input = replicated_array(&session, &mesh, data_type, &[4], &bits);
            let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [4]), &bits)?;
            // Sum must wrap modulo two rather than behave like Boolean OR. Signed extrema reverse the predicate
            // carrier's order, while unsigned extrema and multiplication use its ordinary order.
            for kind in [CumulativeKind::Sum, CumulativeKind::Product, CumulativeKind::Max, CumulativeKind::Min] {
                for reverse in [false, true] {
                    let output = input.cumulative(0, kind, reverse)?;
                    assert_eq!(output.data_type(), data_type);
                    assert_eq!(
                        output.copy_to_host_bytes()?,
                        reference.cumulative(0, kind, reverse)?.logical_bytes(),
                        "{data_type} {kind} reverse={reverse}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_log_sum_exp_wraps_complex_phase() -> Result<(), Error> {
        // The phase reduces through the arc tangent of its sine and cosine, and the real component passes through.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let output_type = ArrayType::new_static(DataType::C64, [2]);
        let block = context.block(&[(output_type.lower(&context, location)?, location)]);
        let value = block.argument(0)?.as_ref();
        let mut lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let operation = CumulativeOperation::new(0, CumulativeKind::LogSumExp);
        let types = [output_type];
        let results = operation.lower(&mut lowering_context, &[value], &types, &types)?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(results, vec![operations[operations.len() - 1].result(0)?.as_ref()]);
        assert_eq!(
            operations
                .iter()
                .skip_while(|op| op.name().as_str() != Ok("stablehlo.reduce_window"))
                .skip(1)
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec![
                "%0 = stablehlo.real <<UNKNOWN SSA VALUE>> : (tensor<2xcomplex<f32>>) -> tensor<2xf32>",
                "%0 = stablehlo.imag <<UNKNOWN SSA VALUE>> : (tensor<2xcomplex<f32>>) -> tensor<2xf32>",
                "%0 = stablehlo.sine <<UNKNOWN SSA VALUE>> : tensor<2xf32>",
                "%0 = stablehlo.cosine <<UNKNOWN SSA VALUE>> : tensor<2xf32>",
                "%0 = stablehlo.atan2 <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<2xf32>",
                "%cst = stablehlo.constant dense<3.14159274> : tensor<f32>",
                "%0 = stablehlo.broadcast_in_dim <<UNKNOWN SSA VALUE>>, dims = [] : (tensor<f32>) -> tensor<2xf32>",
                "%0 = stablehlo.negate <<UNKNOWN SSA VALUE>> : tensor<2xf32>",
                "%0 = stablehlo.compare GE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.compare LE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.and <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<2xi1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<2xi1>, tensor<2xf32>",
                "%0 = stablehlo.complex <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<2xcomplex<f32>>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_log_sum_exp_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Every window is padded with `-∞ + 0i` initial values, and an operand whose real component is negative
        // infinity leaves the other operand unchanged. Pairs of such operands therefore never produce the NaN that
        // the unguarded complex `log_add_exp` expansion computes for them.
        let first = Complex::new(1f32, 2.0);
        let doubled = Complex::new(1.0 + std::f32::consts::LN_2, 2.0);
        let negative_infinity = Complex::new(f32::NEG_INFINITY, 0.0);
        let rotated_negative_infinity = Complex::new(f32::NEG_INFINITY, 3.0);
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[4],
            values_to_bytes(&[first, first, negative_infinity, rotated_negative_infinity]).as_slice(),
        );
        let forward = input.cumulative_log_sum_exp(0)?;
        let forward = values_from_bytes::<Complex<f32>>(&forward.copy_to_host_bytes()?);
        assert_eq!(forward.len(), 4);
        assert_eq!(forward[0], first);
        for prefix in &forward[1..] {
            assert!((prefix - doubled).norm() < 1e-5, "{prefix}");
        }
        let reverse = input.reverse_cumulative_log_sum_exp(0)?;
        let reverse = values_from_bytes::<Complex<f32>>(&reverse.copy_to_host_bytes()?);
        assert_eq!(reverse.len(), 4);
        assert!((reverse[0] - doubled).norm() < 1e-5, "{}", reverse[0]);
        assert_eq!(reverse[1], first);

        // Combining two operands with negative infinite real components returns one of them, and the order in which
        // a window combines its operands and initial values is unspecified.
        assert!([negative_infinity, rotated_negative_infinity].contains(&reverse[2]), "{}", reverse[2]);
        assert!([negative_infinity, rotated_negative_infinity].contains(&reverse[3]), "{}", reverse[3]);

        // A prefix that no combination produced is still brought onto the principal branch, and so is one whose phase
        // is huge.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[2],
            values_to_bytes(&[Complex::new(1f64, 4.0), Complex::new(f64::NEG_INFINITY, 0.0)]).as_slice(),
        );
        // XLA's sine, cosine, and arctangent may differ from the host's in the last bit of the reduced phase.
        let wrapped = 4f64.sin().atan2(4f64.cos());
        let prefixes = input.cumulative_log_sum_exp(0)?;
        let prefixes = values_from_bytes::<Complex<f64>>(&prefixes.copy_to_host_bytes()?);
        assert_eq!(prefixes.iter().map(|prefix| prefix.re).collect::<Vec<_>>(), vec![1f64, 1.0]);
        for prefix in &prefixes {
            assert!((prefix.im - wrapped).abs() <= 1e-13 * wrapped.abs(), "{} vs {wrapped}", prefix.im);
        }
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[1],
            values_to_bytes(&[Complex::new(1f64, 1e16)]).as_slice(),
        );
        let wrapped = 1e16f64.sin().atan2(1e16f64.cos());
        let prefixes = input.cumulative_log_sum_exp(0)?;
        let prefixes = values_from_bytes::<Complex<f64>>(&prefixes.copy_to_host_bytes()?);
        assert_eq!(prefixes.len(), 1);
        assert_eq!(prefixes[0].re, 1f64);
        assert!((prefixes[0].im - wrapped).abs() <= 1e-13 * wrapped.abs(), "{} vs {wrapped}", prefixes[0].im);
        Ok(())
    }

    #[test]
    fn test_cumulative_operation_lower_non_linear_jvp_over_dynamic_unscanned_axis() -> Result<(), Error> {
        // The forward mode of a non-linear cumulative kind differentiates through `associative_scan`, whose slices keep
        // a dynamic unscanned axis whole, so the whole derivative program lowers for every non-linear kind.
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(5))?);
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(4)]));
        for kind in [CumulativeKind::Product, CumulativeKind::Max, CumulativeKind::Min, CumulativeKind::LogSumExp] {
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                ArrayOperation::Cumulative(CumulativeOperation::new(1, kind)),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let jvp = program.jvp()?;
            assert!(
                unproject_plain_program(jvp)
                    .to_rendered_mlir("main", &LoweringOptions::new().without_pruning())
                    .is_ok(),
                "{kind}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_compiled_associative_scan_over_dynamic_unscanned_axis_matches_reference_backend() -> Result<(), Error> {
        // `associative_scan` keeps every unscanned axis whole, so a bounded dynamic row axis survives its slices, pads,
        // and interleaving, and one compiled program computes the prefix maxima of every row at each logical row
        // count, exactly like the reference backend's cumulative maximum.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(5))?);
        let dynamic_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows), Dimension::Static(5)]))
                .with_sharding(sharding.clone())?;

        // The traced closure cannot return errors, so a failed scan panics the test.
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| associative_scan(&input, 1, false, &|left, right| left.maximum(right)).unwrap(),
            dynamic_type,
            CompilationOptions::new(mesh.clone()),
        )?
        .into_inner();
        let compiled: CoreCompiledFunction<Session, Type, Type> = staged.lower(&session)?.compile(&session)?;
        for rows in [2usize, 4] {
            let values = (0..rows * 5).map(|value| ((value * 7) % 11) as f32).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [rows, 5]).with_sharding(sharding.clone())?,
                mesh.clone(),
                None,
                values_to_bytes(values.as_slice()).as_slice(),
            )?;
            let output = compiled.executable().execute(&session, Value::Array(input))?;
            let Value::Array(output) = output else {
                panic!("array-only compiled function returned a first-class dimension");
            };
            output.block_until_ready()?;
            assert_eq!(output.shape().as_slice(), &[rows, 5]);
            let expected = CoreArray::matrix(rows, 5, values)?.cumulative_max(1)?.elements::<f32>()?;
            assert_eq!(read_first_shard::<f32>(client, &output), expected);
        }
        Ok(())
    }

    #[test]
    fn test_lower_sum_identity() -> Result<(), Error> {
        // Formats with signed zeros seed sums with `-0.0`, including both components of complex types, while formats
        // without a negative zero and integers use their ordinary zero.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let mut block_ref = block.as_ref();
        let identities = [DataType::F32, DataType::C64, DataType::F8E4M3FNUZ, DataType::I32]
            .into_iter()
            .map(|data_type| lower_sum_identity(data_type, &mut block_ref, &context, location))
            .collect::<Result<Vec<_>, Error>>()?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            identities,
            [0, 2, 3, 4]
                .iter()
                .map(|index| Ok(operations[*index].result(0)?.as_ref()))
                .collect::<Result<Vec<_>, Error>>()?,
        );
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>",
                "%cst = stablehlo.constant dense<-0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.complex <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<complex<f32>>",
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f8E4M3FNUZ>",
                "%c = stablehlo.constant dense<0> : tensor<i32>",
            ],
        );
        Ok(())
    }
}
