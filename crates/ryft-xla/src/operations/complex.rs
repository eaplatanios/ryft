use ryft_core::macros::check_count;
use ryft_core::{ArrayType, ComplexOperation, ConjugateOperation, DataType, ImaginaryOperation, RealOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::Accuracy;
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::broadcast_scalar_like;
use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ComplexOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 2, ProgramError);
        let result = context.block().append_operation(stable_hlo::complex(
            input_values[0],
            input_values[1],
            context.location(),
        )?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for ConjugateOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // StableHLO has no conjugation operation, so `conjugate` lowers to the `complex(real(z), negate(imag(z)))`
        // composition, which is the same decomposition that JAX's `conj` lowering uses.
        let _ = (input_types, output_types);
        check_count!("input", input_values, 1, ProgramError);
        let real = context.block().append_operation(stable_hlo::real(input_values[0], context.location())?)?;
        let imaginary = context.block().append_operation(stable_hlo::imag(input_values[0], context.location())?)?;
        let negated = context
            .block()
            .append_operation(stable_hlo::negate(imaginary.result(0)?.as_ref(), context.location())?)?;
        let result = context.block().append_operation(stable_hlo::complex(
            real.result(0)?.as_ref(),
            negated.result(0)?.as_ref(),
            context.location(),
        )?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for RealOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 1, ProgramError);
        let result = context.block().append_operation(stable_hlo::real(input_values[0], context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for ImaginaryOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 1, ProgramError);
        let result = context.block().append_operation(stable_hlo::imag(input_values[0], context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

/// Brings the imaginary component of the complex `value` onto the principal branch `[-π, π]`, which is where the
/// prefixes of a complex log-sum-exp `cumulative` that are raw inputs must land to agree with its combined prefixes.
/// Phases that already lie on the branch are kept exactly as they are, and others are reduced through `atan2` of
/// their sine and cosine rather than through a floating-point remainder by `2π`, which cannot reduce huge arguments
/// accurately.
pub(crate) fn lower_principal_phase<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let part_type = output_type.clone().with_data_type(if output_type.data_type() == DataType::C64 {
        DataType::F32
    } else {
        DataType::F64
    });
    let real = block.append_operation(stable_hlo::real(value, location)?)?.result(0)?.as_ref();
    let imaginary = block.append_operation(stable_hlo::imag(value, location)?)?.result(0)?.as_ref();
    let sine = block
        .append_operation(stable_hlo::sine(imaginary, Accuracy::Default, location)?)?
        .result(0)?
        .as_ref();
    let cosine = block
        .append_operation(stable_hlo::cosine(imaginary, Accuracy::Default, location)?)?
        .result(0)?
        .as_ref();
    let reduced = block.append_operation(stable_hlo::atan2(sine, cosine, location)?)?.result(0)?.as_ref();
    let imaginary = lower_select_principal_phase(imaginary, reduced, &part_type, block, location)?;
    Ok(block.append_operation(stable_hlo::complex(real, imaginary, location)?)?.result(0)?.as_ref())
}

/// Selects the real `phase` where it already lies on the principal branch `[-π, π]`, and the `reduced` phase
/// elsewhere.
pub(crate) fn lower_select_principal_phase<'b, 'c: 'b, 't: 'c>(
    phase: ValueRef<'b, 'c, 't>,
    reduced: ValueRef<'b, 'c, 't>,
    part_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let pi = ArrayType::scalar(part_type.data_type()).lower_f64_splat(std::f64::consts::PI, block, location)?;
    let pi = broadcast_scalar_like(pi, phase, part_type, block, location)?;
    let negative_pi = block.append_operation(stable_hlo::negate(pi, location)?)?.result(0)?.as_ref();
    let above_lower = block
        .append_operation(stable_hlo::compare(
            phase,
            negative_pi,
            stable_hlo::ComparisonDirection::GreaterThanOrEqual,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?
        .result(0)?
        .as_ref();
    let below_upper = block
        .append_operation(stable_hlo::compare(
            phase,
            pi,
            stable_hlo::ComparisonDirection::LessThanOrEqual,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?
        .result(0)?
        .as_ref();
    let principal = block.append_operation(stable_hlo::and(above_lower, below_upper, location)?)?.result(0)?.as_ref();
    Ok(block
        .append_operation(stable_hlo::select(principal, phase, reduced, location)?)?
        .result(0)?
        .as_ref())
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayOperation, Conjugate, Real, differentiate_at};
    use ryft_mlir::{Context as MlirContext, Location};

    use crate::Session;
    use crate::lowering::tests::{lowered_binary_module, lowered_unary_module};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};

    use super::*;

    #[test]
    fn test_complex_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(ComplexOperation::new(), [(DataType::F32, &[2]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xcomplex<f32>> {
                    %0 = stablehlo.complex %arg0, %arg1 : tensor<2xcomplex<f32>>
                    return %0 : tensor<2xcomplex<f32>>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_conjugate_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Conjugate(ConjugateOperation::new()), DataType::C64, vec![2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>> {
                    %0 = stablehlo.real %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
                    %1 = stablehlo.imag %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
                    %2 = stablehlo.negate %1 : tensor<2xf32>
                    %3 = stablehlo.complex %0, %2 : tensor<2xcomplex<f32>>
                    return %3 : tensor<2xcomplex<f32>>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_conjugate_operation_lower_signed_zeros() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Negating the imaginary component flips the sign of a zero and leaves the real component untouched.
        let values = [Complex::new(1f32, 0.0), Complex::new(2.0, -3.0), Complex::new(-0.0, -0.0)];
        let input = replicated_array(&session, &mesh, DataType::C64, &[3], &values_to_bytes(&values));
        assert_eq!(
            input.conjugate()?.copy_to_host_bytes()?,
            values_to_bytes(&[Complex::new(1f32, -0.0), Complex::new(2.0, 3.0), Complex::new(-0.0, 0.0)]),
        );
        Ok(())
    }

    #[test]
    fn test_conjugate_operation_lower_differentiation() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let z = Complex::new(0.7f32, -0.3);
        let input = replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[z]));

        // The gradient of the real-valued |z|² = Re(z · conj(z)) is 2 · conj(z). Its pullback lowers `conjugate`
        // together with `real` and `complex`.
        let gradient = differentiate_at(input).gradient(|z| (z.clone() * z.conjugate()?).real())?;
        assert_eq!(gradient.copy_to_host()?.elements::<Complex<f32>>()?, [(z + z).conj()]);
        Ok(())
    }

    #[test]
    fn test_real_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Real(RealOperation::new()), DataType::C64, vec![2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xf32> {
                    %0 = stablehlo.real %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_imaginary_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Imaginary(ImaginaryOperation::new()), DataType::C64, vec![2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xf32> {
                    %0 = stablehlo.imag %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lower_principal_phase() -> Result<(), Error> {
        // The phase reduces through the arc tangent of its sine and cosine, and the real component passes through.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let output_type = ArrayType::new_static(DataType::C64, [2]);
        let block = context.block(&[(output_type.lower(&context, location)?, location)]);
        let mut block_ref = block.as_ref();
        let value = block.argument(0)?.as_ref();
        lower_principal_phase(value, &output_type, &mut block_ref, location.as_ref())?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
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
    fn test_lower_select_principal_phase() -> Result<(), Error> {
        // A phase within both closed bounds is kept, and any other phase takes the reduced value.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let part_type = ArrayType::new_static(DataType::F32, [2]);
        let part_tensor = part_type.lower(&context, location)?;
        let block = context.block(&[(part_tensor, location), (part_tensor, location)]);
        let mut block_ref = block.as_ref();
        let phase = block.argument(0)?.as_ref();
        let reduced = block.argument(1)?.as_ref();
        lower_select_principal_phase(phase, reduced, &part_type, &mut block_ref, location.as_ref())?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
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
            ],
        );
        Ok(())
    }
}
