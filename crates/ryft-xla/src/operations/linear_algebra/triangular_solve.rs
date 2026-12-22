use ryft_core::macros::check_count;
use ryft_core::{ArrayType, TriangleKind, TriangularSolveOperation, TriangularSolveSide, TriangularSolveTransposition};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for TriangularSolveOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 2, ProgramError);

        // StableHLO leaves the elements that the options exclude unspecified, and in unit mode it assumes that the
        // stored diagonal holds ones. The coefficients still pass through unchanged, because XLA masks those elements
        // on CPU and the solvers that it calls on CUDA do not read them.
        let options = self.options();
        let transposition = match options.transposition() {
            TriangularSolveTransposition::None => stable_hlo::TriangularSolveTransposeType::NoTranspose,
            TriangularSolveTransposition::Transpose => stable_hlo::TriangularSolveTransposeType::Transpose,
            TriangularSolveTransposition::Adjoint => stable_hlo::TriangularSolveTransposeType::Adjoint,
        };

        let solve = context.block().append_operation(stable_hlo::triangular_solve(
            input_values[0],
            input_values[1],
            options.side() == TriangularSolveSide::Left,
            options.triangle() == TriangleKind::Lower,
            options.unit_diagonal(),
            transposition,
            context.location(),
        )?)?;

        Ok(vec![solve.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ConvertElementType, DataType, Placeholder, TriangularSolve, TriangularSolveOptions, Typed,
    };

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, LoweringOptions, ProgramLoweringExtension, Session};

    use super::*;

    #[test]
    fn test_triangular_solve_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let coefficients = builder.add_input(ArrayType::new_static(DataType::F32, [4, 3, 3]));
        let right_hand_sides = builder.add_input(ArrayType::new_static(DataType::F32, [4, 2, 3]));
        let operations = [
            TriangularSolveOptions::new(TriangleKind::Lower).with_side(TriangularSolveSide::Right),
            TriangularSolveOptions::new(TriangleKind::Upper)
                .with_side(TriangularSolveSide::Right)
                .with_unit_diagonal(true)
                .with_transposition(TriangularSolveTransposition::Transpose),
            TriangularSolveOptions::new(TriangleKind::Upper)
                .with_side(TriangularSolveSide::Right)
                .with_transposition(TriangularSolveTransposition::Adjoint),
        ]
        .map(TriangularSolveOperation::new);
        let mut solution = right_hand_sides;
        for operation in operations {
            solution = builder.add_instruction(operation, Vec::new(), vec![coefficients, solution], None)?[0];
        }
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![solution],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x3x3xf32>, %arg1: tensor<4x2x3xf32>) -> tensor<4x2x3xf32> {
                    %0 = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = false, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<4x3x3xf32>, tensor<4x2x3xf32>) -> tensor<4x2x3xf32>
                    %1 = "stablehlo.triangular_solve"(%arg0, %0) <{left_side = false, lower = false, transpose_a = #stablehlo<transpose TRANSPOSE>, unit_diagonal = true}> : (tensor<4x3x3xf32>, tensor<4x2x3xf32>) -> tensor<4x2x3xf32>
                    %2 = "stablehlo.triangular_solve"(%arg0, %1) <{left_side = false, lower = false, transpose_a = #stablehlo<transpose ADJOINT>, unit_diagonal = false}> : (tensor<4x3x3xf32>, tensor<4x2x3xf32>) -> tensor<4x2x3xf32>
                    return %2 : tensor<4x2x3xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_triangular_solve_operation_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let to_device = |array: &CoreArray| {
            let r#type = array.r#type();
            let shape = r#type.static_shape().unwrap();
            replicated_array(&session, &mesh, r#type.data_type(), shape.dimensions(), &array.logical_bytes())
        };

        // Solves two systems of three unknowns with every combination of options. The coefficients that the options
        // exclude are `NaN`, so reading any of them would spoil the solution.
        let matrices_type = ArrayType::new_static(DataType::F64, [2, 3, 3]);
        let elements = [2.0, 3.0, -1.0, 1.0, 4.0, 5.0, -3.0, 6.0, 8.0, 4.0, -2.0, 1.0, 3.0, 2.0, 6.0, 5.0, 1.0, -8.0];
        let right_hand_sides =
            CoreArray::from_elements(matrices_type.clone(), &(-7..11).map(f64::from).collect::<Vec<_>>())?;
        for triangle in [TriangleKind::Lower, TriangleKind::Upper] {
            for unit_diagonal in [false, true] {
                let mut elements = elements;
                for (index, element) in elements.iter_mut().enumerate() {
                    let (row, column) = (index / 3 % 3, index % 3);
                    let is_read = match triangle {
                        _ if row == column => !unit_diagonal,
                        TriangleKind::Lower => row > column,
                        TriangleKind::Upper => row < column,
                    };
                    if !is_read {
                        *element = f64::NAN;
                    }
                }
                let coefficients = CoreArray::from_elements(matrices_type.clone(), &elements)?;

                for side in [TriangularSolveSide::Left, TriangularSolveSide::Right] {
                    for transposition in [
                        TriangularSolveTransposition::None,
                        TriangularSolveTransposition::Transpose,
                        TriangularSolveTransposition::Adjoint,
                    ] {
                        let options = TriangularSolveOptions::new(triangle)
                            .with_side(side)
                            .with_unit_diagonal(unit_diagonal)
                            .with_transposition(transposition);
                        let expected = coefficients.triangular_solve(&right_hand_sides, options)?.elements::<f64>()?;
                        for (data_type, tolerance) in [(DataType::F32, 1e-5), (DataType::F64, 1e-13)] {
                            let solution = to_device(&coefficients.convert_element_type(data_type)?).triangular_solve(
                                &to_device(&right_hand_sides.convert_element_type(data_type)?),
                                options,
                            )?;
                            assert_eq!(solution.data_type(), data_type);
                            let solution =
                                solution.copy_to_host()?.convert_element_type(DataType::F64)?.elements::<f64>()?;
                            assert_eq!(solution.len(), expected.len());
                            assert!(
                                solution.iter().zip(&expected).all(|(solution, expected)| {
                                    (solution - expected).abs() <= tolerance * expected.abs().max(1.0)
                                }),
                                "{options:?} at {data_type}: expected {expected:?} but got {solution:?}",
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_triangular_solve_operation_lower_empty() -> Result<(), Error> {
        // Systems without unknowns and systems without right-hand sides have empty solutions.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for (size, column_count) in [(0, 2), (2, 0)] {
            let coefficients = replicated_array(
                &session,
                &mesh,
                DataType::F64,
                &[size, size],
                &values_to_bytes(&vec![1.0; size * size]),
            );
            let right_hand_sides = replicated_array(&session, &mesh, DataType::F64, &[size, column_count], &[]);
            let options = TriangularSolveOptions::new(TriangleKind::Lower);
            let solution = coefficients.triangular_solve(&right_hand_sides, options)?;
            assert_eq!(solution.copy_to_host()?, CoreArray::matrix(size, column_count, Vec::<f64>::new())?);
        }
        Ok(())
    }
}
