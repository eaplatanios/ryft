use std::fmt::Display;

use ryft_macros::capability;

use crate::arrays::{
    Array, ArrayBatch, ArrayBatchingPolicy, ArrayExtentBatchingPolicy, ArrayIrType, ArrayType, DataType,
    RealFloatingPointArrayElement,
};
use crate::batching::{BatchableOperation, BatchingContext, BatchingDriver, BatchingError};
use crate::contexts::{Context, Domain};
use crate::differentiation::{DifferentiableType, DifferentiationDual};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{check_count, impl_differentiable_operation};
use crate::operations::Capability;
use crate::operations::arithmetic::{Add, Mul, Sub};
use crate::operations::comparisons::Compare;
use crate::operations::complex::Conjugate;
use crate::operations::constants::fill_like::FillLike;
use crate::operations::constants::iota_like::IotaLike;
use crate::operations::constants::one_like::OneLike;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::operations::dot::Dot;
use crate::operations::manipulation::transposition::Transpose;
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, ProgramError, RegionInterface, TypeError, Typed, Value,
    ValueDomainDispatch,
};

use super::triangle::{TriangleKind, triangle_mask};
use super::triangular_solve::{
    TriangularSolve, TriangularSolveOptions, TriangularSolveSide, TriangularSolveTransposition,
};
use super::{conjugate, hermitian_part, matrix_product, validate_square_matrix_type};

/// Canonical operation name for [`CholeskyOperation`].
pub const CHOLESKY_OPERATION_NAME: &str = "cholesky";

/// [`Operation`] that computes the Cholesky decomposition `A = L Lᴴ` of a symmetric or Hermitian positive definite
/// matrix `A`, where `L` is lower triangular and has a positive real diagonal. The last two axes of its input hold the
/// rows and columns of each matrix, and any axes before them are batch axes. The output has the shape of the input.
/// Its elements above the diagonal are zero, unlike in StableHLO's
/// [`cholesky`](https://openxla.org/stablehlo/spec#cholesky), which leaves them unspecified.
///
/// Only the lower triangle of `A` is read and the rest of `A` is assumed to mirror it, so the elements above the
/// diagonal never affect the result, even when they are `NaN`. [`Cholesky::cholesky`] averages its input with its
/// conjugate transpose before it binds this operation.
///
/// The decomposition fails when a matrix is not positive definite. That is not an error. The lower triangle of its
/// factor is filled with `NaN` and the other matrices of the batch are not affected. Rounding decides whether a
/// matrix that is singular to working precision fails.
///
/// The input must consist of square matrices with a data type of `f32` or `f64` and static extents. The matrix axes
/// must be replicated, while the batch axes may have any placement. Inputs with reduction state are rejected.
///
/// Forward mode differentiation computes `dL = L Φ(L⁻¹ dA L⁻ᴴ)`, where `Φ` keeps the lower triangle and halves the
/// diagonal, as derived in [Differentiation of the Cholesky decomposition](https://arxiv.org/abs/1602.07527).
/// The operation is not linear, so reverse mode differentiation transposes the solves and products of that rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CholeskyOperation;

impl Display for CholeskyOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for CholeskyOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        CHOLESKY_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        validate_square_matrix_type(CHOLESKY_OPERATION_NAME, &input_types[0])?;
        Ok(vec![input_types[0].clone().with_layout(None)])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, CHOLESKY_OPERATION_NAME).map(|_| ())
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for CholeskyOperation
where
    C::Value: Cholesky,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 1, ProgramError);
        Ok(vec![inputs[0].cholesky_from_lower_triangle()?])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<CholeskyOperation>>> PartiallyEvaluatableOperation<C>
    for CholeskyOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for CholeskyOperation
where
    C::Value: Cholesky + Transpose,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        _context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        check_count!("input", inputs, 1, ProgramError);
        self.infer_output_types(&[inputs[0].unbatched_type()], &[])?;

        // The mapped axis becomes the first batch axis, ahead of both matrix axes.
        let input = inputs[0].move_axis(0)?;
        let factor = input.value().cholesky_from_lower_triangle()?;
        Ok(vec![ArrayBatch::new(factor, input.batch_axis())?])
    }
}

impl_differentiable_operation! {
    CholeskyOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType>,
        C::Value: Cholesky
            + Compare
            + Conjugate
            + Dot
            + FillLike
            + IotaLike
            + Mul
            + OneLike
            + Select
            + Sub
            + Transpose
            + TriangularSolve
            + ZeroLike,
    {
        |_operation, context, _driver, inputs| {
            // Differentiating `A = L Lᴴ` gives `L⁻¹ dA L⁻ᴴ = L⁻¹ dL + (L⁻¹ dL)ᴴ`. The first term is lower triangular
            // with a real diagonal, so it is the lower triangle of the left-hand side with its diagonal halved.
            check_count!("input", inputs, 1, ProgramError);
            let factor = inputs[0].primal().cholesky_from_lower_triangle()?;
            let tangent_type = factor.r#type().tangent()?;
            let tangent = match inputs[0].tangent() {
                MaybeZero::Zero(_) => MaybeZero::Zero(tangent_type),
                MaybeZero::Value(tangent) => {
                    let factor = context.primal_to_tangent(factor.clone())?;
                    let lower = triangle_mask(&factor, TriangleKind::Lower, 0)?;
                    let upper = triangle_mask(&factor, TriangleKind::Upper, 0)?;

                    // The operation reads only the lower triangle of its input, so the tangent mirrors it as well.
                    let tangent = lower.select(tangent, &conjugate(&tangent.matrix_transpose()?)?)?;

                    let options = TriangularSolveOptions::new(TriangleKind::Lower);
                    let adjoint_options = options
                        .with_side(TriangularSolveSide::Right)
                        .with_transposition(TriangularSolveTransposition::Adjoint);
                    let tangent = factor.triangular_solve(&tangent, options)?;
                    let tangent = factor.triangular_solve(&tangent, adjoint_options)?;

                    let weights = upper.select(&factor.fill_like(0.5)?, &factor.one_like()?)?;
                    let weights = lower.select(&weights, &factor.zero_like()?)?;
                    MaybeZero::Value(matrix_product(&factor, false, &tangent.mul(&weights)?, false)?)
                }
            };

            Ok(vec![DifferentiationDual::new(factor, tangent)?])
        }
    },
    transpose = @non_linear,
}

/// Represents the ability to compute the Cholesky decomposition `A = L Lᴴ` of symmetric or Hermitian positive definite
/// matrices, where `L` is lower triangular and has a positive real diagonal. An upper triangular factor is the
/// conjugate transpose of `L`. Concrete [`Array`]s compute the factor immediately, while context-carrying values bind
/// a [`CholeskyOperation`]. Refer to the documentation of [`CholeskyOperation`] for the input requirements, the result
/// for matrices that are not positive definite and the transform rules.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// The following example solves `A X = B` through the factor of `A`, by solving `L Y = B` and then `Lᴴ X = Y`:
///
/// ```rust
/// # use ryft_core::{
/// #     Array, Cholesky, ProgramError, TriangleKind, TriangularSolve, TriangularSolveOptions,
/// #     TriangularSolveTransposition,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 2, vec![4.0, 2.0, 2.0, 10.0])?;
/// let factor = matrix.cholesky()?;
/// assert_eq!(factor, Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 3.0])?);
///
/// let options = TriangularSolveOptions::new(TriangleKind::Lower);
/// let solution = factor.triangular_solve(&Array::matrix(2, 1, vec![8.0, 22.0])?, options)?;
/// let options = options.with_transposition(TriangularSolveTransposition::Adjoint);
/// let solution = factor.triangular_solve(&solution, options)?;
/// assert_eq!(solution, Array::matrix(2, 1, vec![1.0, 2.0])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Cholesky<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the lower triangular factor `L` of each matrix, after averaging the matrix with its conjugate transpose.
    /// The averaging removes any asymmetry that rounding introduced and makes derivatives symmetric.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `self` violates the requirements documented on [`CholeskyOperation`], or if the
    /// context of `self` fails to bind the decomposition. A matrix that is not positive definite is not an error.
    fn cholesky(&self) -> Result<Self, ProgramError>;

    /// Returns the lower triangular factor `L` of each matrix, reading only its lower triangle. This avoids the work
    /// of [`Self::cholesky`] when the matrices are known to be Hermitian, and supports matrices that store only that
    /// triangle. It is JAX's `cholesky` with `symmetrize_input=False`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::cholesky`].
    fn cholesky_from_lower_triangle(&self) -> Result<Self, ProgramError>;
}

impl Cholesky for Array {
    #[inline]
    fn cholesky(&self) -> Result<Self, ProgramError> {
        hermitian_part(CHOLESKY_OPERATION_NAME, self)?.cholesky_from_lower_triangle()
    }

    fn cholesky_from_lower_triangle(&self) -> Result<Self, ProgramError> {
        let input_type = self.r#type().into_owned();
        let output_type = CholeskyOperation.infer_output_types(&[input_type], &[])?.remove(0);

        // Type inference accepts only these two data types.
        match output_type.data_type() {
            DataType::F32 => self.cholesky_elements::<f32>(output_type),
            _ => self.cholesky_elements::<f64>(output_type),
        }
    }
}

impl<
    V: Value<Type = ArrayType, Dispatch = ValueDomainDispatch, Domain: Context<Operation: From<CholeskyOperation>>>
        + Add
        + Conjugate
        + FillLike
        + Mul
        + Transpose,
> Cholesky<ArrayType> for V
{
    #[inline]
    fn cholesky(&self) -> Result<Self, ProgramError> {
        hermitian_part(CHOLESKY_OPERATION_NAME, self)?.cholesky_from_lower_triangle()
    }

    fn cholesky_from_lower_triangle(&self) -> Result<Self, ProgramError> {
        let mut outputs = self.domain().bind(CholeskyOperation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl Array {
    /// Computes the Cholesky factor of each matrix of this array one column at a time. This array must have the element
    /// type `T` and must be a valid input of a [`CholeskyOperation`], whose output type is `output_type`.
    fn cholesky_elements<T: RealFloatingPointArrayElement + PartialOrd>(
        &self,
        output_type: ArrayType,
    ) -> Result<Self, ProgramError> {
        let shape = output_type.static_shape().unwrap();
        let [batch_dimensions @ .., order, _] = shape.dimensions() else { unreachable!() };
        let order = *order;
        let (zero, not_a_number) = (T::zero()?, T::from_real(f64::NAN)?);
        let mut elements = self.elements::<T>()?;

        for batch in 0..batch_dimensions.iter().product() {
            let matrix = &mut elements[(batch * order * order)..((batch + 1) * order * order)];
            let mut is_positive_definite = true;
            for column in 0..order {
                for row in column..order {
                    // Subtract the contributions of the columns that are already determined. Elements are real,
                    // so no factor needs to be conjugated.
                    let mut element = matrix[row * order + column];
                    for solved in 0..column {
                        let contribution = matrix[row * order + solved].mul(matrix[column * order + solved])?;
                        element = element.sub(contribution)?;
                    }

                    matrix[row * order + column] = if row == column {
                        // This comparison also fails when the element is `NaN`.
                        is_positive_definite &= element > zero;
                        element.sqrt()?
                    } else {
                        element.div(matrix[column * order + column])?
                    };
                }
            }

            for (index, element) in matrix.iter_mut().enumerate() {
                if index % order > index / order {
                    *element = zero;
                } else if !is_positive_definite {
                    *element = not_a_number;
                }
            }
        }

        Self::from_elements(output_type, &elements)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        ArrayIrOperation, ArrayIrValue, ArrayOperation, LogicalMesh, MeshAxis, MeshAxisType, Sharding,
        ShardingDimension,
    };
    use crate::axes::NamedAxis;
    use crate::contexts::EagerContext;
    use crate::differentiation::{differentiate_at, rematerialize};
    use crate::macros::{
        check_gradient, check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_type_inference,
    };
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::operations::reductions::Reduce;
    use crate::tracing::{DomainTracingContext, Trace, Tracer, TracingContext};

    use super::*;

    #[test]
    fn test_cholesky() {
        assert_eq!(CholeskyOperation.name(), CHOLESKY_OPERATION_NAME);
        assert_eq!(CholeskyOperation.to_string(), "cholesky");

        // Only `cholesky` averages the matrix with its transpose before the decomposition.
        let input_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let (_, program) =
            EagerContext::<Array, ArrayOperation<Array>>::trace(|input| input.cholesky(), input_type.clone()).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = transpose [permutation=[1, 0]] %0
                    %2:f64[2, 2] = add %0 %1
                    %3:f64[] = constant [value=0.5]
                    %4:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %3
                    %5:f64[2, 2] = mul %2 %4
                    %6:f64[2, 2] = cholesky %5
                in (%6)"
            },
        );

        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| input.cholesky_from_lower_triangle(),
            input_type,
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = cholesky %0
                in (%1)"
            },
        );
    }

    #[test]
    fn test_cholesky_type_inference() {
        check_operation_type_inference!(
            operation = CholeskyOperation,
            cases = [
                {
                    type = ArrayType,
                    input_types = [ArrayType::new_static(DataType::F64, [3, 3])],
                    output_types = [ArrayType::new_static(DataType::F64, [3, 3])],
                },
                {
                    input_types = [ArrayType::new_static(DataType::F32, [4, 0, 2, 2])],
                    output_types = [ArrayType::new_static(DataType::F32, [4, 0, 2, 2])],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [ArrayType::new_static(DataType::C64, [3, 3])],
                    error = "`cholesky` supports only `f32` and `f64` inputs but got `c64`",
                },
                {
                    input_types = [ArrayType::new_static(DataType::F64, [3, 2])],
                    error = "`cholesky` inputs must be square matrices but got an input of type `f64[3, 2]`",
                },
            ],
        );
    }

    #[test]
    fn test_cholesky_type_inference_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |axis: usize| {
            let mut dimensions = vec![ShardingDimension::Replicated; 3];
            dimensions[axis] = ShardingDimension::sharded(["x"]);
            ArrayType::new_static(DataType::F64, [2, 2, 2])
                .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                .unwrap()
        };
        let row_sharded = sharded(1);
        let error = format!("`cholesky` requires replicated matrix axes but got an input of type `{row_sharded}`");
        check_operation_type_inference!(
            operation = CholeskyOperation,
            cases = [
                {
                    input_types = [sharded(0)],
                    output_types = [sharded(0)],
                },
                {
                    input_types = [row_sharded],
                    error = error.as_str(),
                },
            ],
        );
    }

    #[test]
    fn test_cholesky_interpretation() {
        // The two factors are `[[2, 0, 0], [1, 3, 0], [-1, 2, 2]]` and `[[1, 0, 0], [2, 1, 0], [0, -3, 4]]`.
        let matrices = |elements: [[f64; 9]; 2]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, [2, 3, 3]), &elements.concat()).unwrap()
        };
        let factors =
            matrices([[2.0, 0.0, 0.0, 1.0, 3.0, 0.0, -1.0, 2.0, 2.0], [1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, -3.0, 4.0]]);
        let products = matrices([
            [4.0, 2.0, -2.0, 2.0, 10.0, 5.0, -2.0, 5.0, 9.0],
            [1.0, 2.0, 0.0, 2.0, 5.0, -3.0, 0.0, -3.0, 25.0],
        ]);
        for data_type in [DataType::F32, DataType::F64] {
            let products = products.convert_element_type(data_type).unwrap();
            assert_eq!(products.cholesky(), Ok(factors.convert_element_type(data_type).unwrap()));
        }

        // The elements above the diagonal either take part in the average or are not read at all.
        let matrix = |elements: [f64; 4]| Array::matrix(2, 2, elements.to_vec()).unwrap();
        let factor = matrix([2.0, 0.0, 1.0, 3.0]);
        assert_eq!(matrix([4.0, 3.0, 1.0, 10.0]).cholesky(), Ok(factor.clone()));
        assert_eq!(matrix([4.0, f64::NAN, 2.0, 10.0]).cholesky_from_lower_triangle(), Ok(factor));

        // Both functions validate their input, and errors refer to the decomposition instead of the average.
        for result in [
            Array::matrix(1, 2, vec![1.0, 2.0]).unwrap().cholesky(),
            Array::matrix(1, 2, vec![1.0, 2.0]).unwrap().cholesky_from_lower_triangle(),
        ] {
            assert_eq!(
                result,
                Err(TypeError::invalid(
                    "`cholesky` inputs must be square matrices but got an input of type `f64[1, 2]`",
                )
                .into()),
            );
        }
    }

    #[test]
    fn test_cholesky_interpretation_not_positive_definite() {
        // Each of these matrices fails without affecting the valid matrix that follows it. They are indefinite,
        // negative definite, singular and not finite.
        for invalid in [[1.0, 2.0, 2.0, 1.0], [-1.0, 0.0, 0.0, -1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, f64::NAN]] {
            let matrices = Array::from_elements(
                ArrayType::new_static(DataType::F64, [2, 2, 2]),
                &[invalid, [4.0, 2.0, 2.0, 10.0]].concat(),
            )
            .unwrap();
            let factors = matrices.cholesky().unwrap().elements::<f64>().unwrap();
            assert!([0, 2, 3].iter().all(|index| factors[*index].is_nan()));
            assert_eq!(factors[1], 0.0);
            assert_eq!(factors[4..], [2.0, 0.0, 1.0, 3.0]);
        }
    }

    #[test]
    fn test_cholesky_interpretation_ill_conditioned() {
        // The condition number of this Hilbert matrix is about 1.5e10, but the product of its factor with its
        // transpose must still match it to rounding error.
        let order = 8;
        let elements = (0..(order * order)).map(|index| 1.0 / (index / order + index % order + 1) as f64);
        let matrix = Array::matrix(order, order, elements.collect::<Vec<_>>()).unwrap();
        let factor = matrix.cholesky().unwrap();
        let product = matrix_product(&factor, false, &factor, true).unwrap();
        let residual = product.sub(&matrix).unwrap().elements::<f64>().unwrap();
        assert!(residual.iter().all(|element| element.abs() <= 1e-15), "{residual:?}");
        assert!(factor.elements::<f64>().unwrap().iter().step_by(order + 1).all(|element| *element > 0.0));
    }

    #[test]
    fn test_cholesky_interpretation_empty() {
        for shape in [[1, 0, 0], [0, 2, 2]] {
            let matrices = Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, shape), &[]).unwrap();
            assert_eq!(matrices.cholesky(), Ok(matrices));
        }
    }

    #[test]
    fn test_cholesky_manual_variation() {
        // The constants of the average and of the tangent vary like the input, so no transition is inserted.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = ArrayType::new_static(DataType::F64, [2, 2])
            .with_sharding(Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let axis = NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: true };
        let (output_type, program) =
            DomainTracingContext::<EagerContext<Array, ArrayOperation<Array>>>::trace_with_named_axes(
                |input| {
                    let tangent = input.clone();
                    let (_, tangent) = differentiate_at(input).jvp(tangent, |input| input.cholesky())?;
                    Ok(tangent)
                },
                varying_type.clone(),
                vec![("x".to_string(), axis)],
            )
            .unwrap();
        assert_eq!(output_type, varying_type);
        assert!(program.instructions().iter().all(|instruction| instruction.operation().name() != "parallel_vary"));
    }

    #[test]
    fn test_cholesky_partial_evaluation() {
        let matrix = Array::matrix(2, 2, vec![4.0, 2.0, 2.0, 10.0]).unwrap();
        let factor = Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 3.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = CholeskyOperation,
            cases = [
                {
                    inputs = [(@known, matrix.clone())],
                    outputs = [(@known, factor.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = matrix.r#type().into_owned(), replay = matrix.clone()))],
                    outputs = [(@residual, factor)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_cholesky_batching() {
        // Mapping the last axis interleaves the two matrices `[[4, 2], [2, 10]]` and `[[1, 3], [3, 25]]`.
        let array = |shape: &[usize], elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), elements).unwrap()
        };
        check_operation_batching!(
            @exact,
            operation = CholeskyOperation,
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 2), array(&[2, 2, 2], &[4.0, 1.0, 2.0, 3.0, 2.0, 3.0, 10.0, 25.0]))],
                    outputs = [(@mapped(axis = 0), array(&[2, 2, 2], &[2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 3.0, 4.0]))],
                },
                {
                    inputs = [(@replicated, array(&[2, 2], &[4.0, 2.0, 2.0, 10.0]))],
                    outputs = [(@replicated, array(&[2, 2], &[2.0, 0.0, 1.0, 3.0]))],
                },
            ],
        );
    }

    #[test]
    fn test_cholesky_differentiation() {
        // The elements above the diagonal of the input and of its tangent are not read. For the factor
        // `[[2, 0], [1, 3]]`, a tangent whose lower triangle holds ones changes the lower triangle of the product by
        // `2 · 2 · 1 = 4`, `2 · 1 + 1 · 1 = 3` and `2 · 1 · 1 + 2 · 3 · 1 = 8`.
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = CholeskyOperation,
            cases = [{
                primals = [Array::matrix(2, 2, vec![4.0, 7.0, 2.0, 10.0]).unwrap()],
                tangents = [Array::matrix(2, 2, vec![4.0, 9.0, 3.0, 8.0]).unwrap()],
                primal_outputs = [Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 3.0]).unwrap()],
                tangent_outputs = [Array::matrix(2, 2, vec![1.0, 0.0, 1.0, 1.0]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[2, 2], %1:f64[2, 2] .
                    let %2:f64[2, 2] = cholesky %0
                        %3:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %4:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %5:bool[2, 2] = compare [direction=LessThanOrEqual] %4 %3
                        %6:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %7:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %8:bool[2, 2] = compare [direction=GreaterThanOrEqual] %7 %6
                        %9:f64[2, 2] = transpose [permutation=[1, 0]] %1
                        %10:f64[2, 2] = select %5 %1 %9
                        %11:f64[2, 2] = triangular_solve [triangle=lower] %2 %10
                        %12:f64[2, 2] = triangular_solve [side=right, triangle=lower, transposition=adjoint] %2 %11
                        %13:f64[] = constant [value=0.5]
                        %14:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %13
                        %15:f64[2, 2] = one_like %2
                        %16:f64[2, 2] = select %8 %14 %15
                        %17:f64[2, 2] = zero [type=f64[2, 2]]
                        %18:f64[2, 2] = select %5 %16 %17
                        %19:f64[2, 2] = mul %12 %18
                        %20:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %19
                    in (%2, %20)
                "},
            }],
        );
    }

    #[test]
    fn test_cholesky_differentiation_sharding() {
        // The tangent keeps the placement of the batch axis of the factor.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        for batch_sharding in [ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained] {
            let dimensions = vec![batch_sharding, ShardingDimension::Replicated, ShardingDimension::Replicated];
            let input_type = ArrayType::new_static(DataType::F64, [2, 3, 3])
                .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                .unwrap();
            let (output_types, _) = EagerContext::<Array, ArrayOperation<Array>>::trace(
                |input| {
                    let tangent = input.clone();
                    Ok(differentiate_at(input).jvp(tangent, |input| input.cholesky())?)
                },
                input_type.clone(),
            )
            .unwrap();
            assert_eq!(output_types, (input_type.clone(), input_type));
        }
    }

    #[test]
    fn test_cholesky_differentiation_reverse_mode() {
        // The sum of the cubes makes the gradient depend on every element of the factor. The sum of the squares would
        // only be the trace of the input.
        let matrices = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 3, 3]),
            &[[4.0, 1.5, -2.0, 2.5, 10.0, 5.0, -2.0, 5.0, 9.0], [2.0, 0.5, 0.0, 0.5, 3.0, -1.0, 0.25, -1.0, 4.0]]
                .concat(),
        )
        .unwrap();
        check_gradient!(
            |input| {
                let factor = input.cholesky()?;
                factor.mul(&factor)?.mul(&factor)?.reduce_sum(&[0, 1, 2], None)
            },
            at = matrices.clone(),
            step = 1e-4,
            tolerance = 1e-5,
        );
        check_gradient!(
            |input| {
                let factor = input.cholesky_from_lower_triangle()?;
                factor.mul(&factor)?.mul(&factor)?.reduce_sum(&[0, 1, 2], None)
            },
            at = matrices,
            step = 1e-4,
            tolerance = 1e-5,
        );
    }

    #[test]
    fn test_cholesky_differentiation_rematerialization() {
        // A rematerialized body must compute its primal outputs from primal work alone.
        let function = rematerialize(|input: Tracer<TracingContext<Array, ArrayOperation<Array>>>| {
            input.cholesky()?.reduce_sum(&[0, 1], None)
        });
        check_gradient!(
            |input| function.call(input),
            at = Array::matrix(2, 2, vec![4.0, 2.0, 2.0, 10.0]).unwrap(),
            step = 1e-4,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_cholesky_array_ir() {
        // Array IR values are factored through their array members, both when traced and when concrete.
        let matrix = ArrayIrValue::Array(Array::matrix(2, 2, vec![4.0, 2.0, 2.0, 10.0]).unwrap());
        let factor = ArrayIrValue::Array(Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 3.0]).unwrap());
        assert_eq!(matrix.cholesky(), Ok(factor.clone()));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |matrix| matrix.cholesky(),
            matrix.r#type().into_owned(),
        )
        .unwrap();
        assert_eq!(program.interpret(matrix), Ok(factor));
    }
}
