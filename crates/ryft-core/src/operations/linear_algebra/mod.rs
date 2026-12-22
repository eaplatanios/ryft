//! Linear algebra on matrices and batches of matrices. The last two axes of an input hold the rows and columns of each
//! matrix, and any axes before them are batch axes. Every capability applies to eager arrays and traced values alike,
//! so the same code executes immediately or records into a program depending on the value it runs on:
//!
//!   - **Triangles:** [`Triangle`] keeps the lower or upper triangle of each matrix and sets other elements to zero.
//!   - **Triangular Solves:** [`TriangularSolve`] solves linear systems whose coefficients are triangular matrices.
//!   - **Cholesky Decomposition:** [`Cholesky`] factors symmetric or Hermitian positive definite matrices into a lower
//!     triangular matrix and its conjugate transpose.
//!   - **QR Decomposition:** [`Qr`] factors matrices of any shape into a matrix with orthonormal columns and an upper
//!     triangular matrix.
//!   - **Hermitian Eigendecomposition:** [`HermitianEigendecomposition`] computes the eigenvalues and, optionally,
//!     the eigenvectors of symmetric or Hermitian matrices.
//!   - **Singular Value Decomposition:** [`SingularValueDecomposition`] computes the singular values and, optionally,
//!     the singular vectors of matrices of any shape.
//!   - **Matrix Norms:** [`MatrixNorm`] computes the Frobenius, induced 1, induced infinity, spectral and nuclear
//!     norms of matrices of any shape.
//!
//! Matrix products are contractions, and are supported via [`Dot`] and [`Einsum`](crate::Einsum).
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, ProgramError, Triangle, TriangleKind, TriangularSolve, TriangularSolveOptions};
//! # fn main() -> Result<(), ProgramError> {
//! let matrix = Array::matrix(2, 2, vec![2.0, 7.0, 1.0, 4.0])?;
//! let lower = matrix.triangle(TriangleKind::Lower, 0)?;
//! assert_eq!(lower, Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0])?);
//!
//! let right_hand_side = Array::matrix(2, 1, vec![6.0, 11.0])?;
//! let solution = lower.triangular_solve(&right_hand_side, TriangularSolveOptions::new(TriangleKind::Lower))?;
//! assert_eq!(solution, Array::matrix(2, 1, vec![3.0, 2.0])?);
//! # Ok(())
//! # }
//! ```

use crate::arrays::{ArrayType, DataType, Dimension, NumericArrayElement, Shape, ShardingDimension};
use crate::operations::Capability;
use crate::operations::arithmetic::{Add, Mul};
use crate::operations::complex::Conjugate;
use crate::operations::constants::fill_like::FillLike;
use crate::operations::dot::{Dot, DotDimensionNumbers};
use crate::operations::manipulation::transposition::Transpose;
use crate::programs::{ProgramError, TypeError, Value};

pub mod cholesky;
pub mod hermitian_eigendecomposition;
pub mod matrix_norm;
pub mod qr;
pub mod singular_value_decomposition;
pub mod triangle;
pub mod triangular_solve;

pub use cholesky::{CHOLESKY_OPERATION_NAME, Cholesky, CholeskyOperation};
pub use hermitian_eigendecomposition::{
    HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME, HermitianEigendecomposition, HermitianEigendecompositionOperation,
};
pub use matrix_norm::{MatrixNorm, MatrixNormKind};
pub use qr::{FactorKind, QR_OPERATION_NAME, Qr, QrOperation};
pub use singular_value_decomposition::{
    SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME, SingularValueDecomposition, SingularValueDecompositionOperation,
};
pub use triangle::{Triangle, TriangleKind};
pub use triangular_solve::{
    TRIANGULAR_SOLVE_OPERATION_NAME, TriangularSolve, TriangularSolveOperation, TriangularSolveOptions,
    TriangularSolveSide, TriangularSolveTransposition,
};

/// Group of the linear algebra capabilities [`Triangle`], [`TriangularSolve`], [`Cholesky`], [`Qr`],
/// [`HermitianEigendecomposition`], [`SingularValueDecomposition`] and [`MatrixNorm`]. It is implemented automatically
/// for every type that implements all of its members.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this bundle for [`ArrayType`] and array IR values implement it for
/// [`ArrayIrType`](crate::ArrayIrType).
pub trait LinearAlgebraOperations<T = <Self as Capability>::Universe>:
    Capability
    + Triangle<T>
    + TriangularSolve<T>
    + Cholesky<T>
    + Qr<T>
    + HermitianEigendecomposition<T>
    + SingularValueDecomposition<T>
    + MatrixNorm<T>
{
}

impl<
    T,
    V: Triangle<T>
        + TriangularSolve<T>
        + Cholesky<T>
        + Qr<T>
        + HermitianEigendecomposition<T>
        + SingularValueDecomposition<T>
        + MatrixNorm<T>,
> LinearAlgebraOperations<T> for V
{
}

/// Validates that `type` describes matrices with `f32` or `f64` elements and static extents, and returns their numbers
/// of rows and columns. Diagnostics refer to the linear algebra operation `operation_name`.
fn validate_matrix_extents(operation_name: &str, r#type: &ArrayType) -> Result<(usize, usize), TypeError> {
    let data_type = r#type.data_type();
    if !matches!(data_type, DataType::F32 | DataType::F64) {
        return Err(TypeError::invalid(format!(
            "`{operation_name}` supports only `f32` and `f64` inputs but got `{data_type}`",
        )));
    }

    let Some(shape) = r#type.static_shape() else {
        return Err(TypeError::invalid(format!(
            "`{operation_name}` does not support dynamic extents but got an input of type `{type}`",
        )));
    };

    let [.., rows, columns] = shape.dimensions() else {
        return Err(TypeError::invalid(format!(
            "`{operation_name}` inputs must have at least 2 dimensions but got an input of type `{type}`",
        )));
    };

    Ok((*rows, *columns))
}

/// Validates that `type` describes matrices that the linear algebra operation `operation_name` supports, and returns
/// their numbers of rows and columns. In addition to the requirements of [`validate_matrix_extents`], both matrix axes
/// must be replicated, because the elements of a matrix depend on each other across both axes, while batch axes may
/// have any placement. Inputs with reduction state are rejected.
fn validate_matrix_type(operation_name: &str, r#type: &ArrayType) -> Result<(usize, usize), TypeError> {
    let (rows, columns) = validate_matrix_extents(operation_name, r#type)?;
    if let Some(sharding) = r#type.sharding() {
        let matrix_dimensions = &sharding.dimensions()[(r#type.rank() - 2)..];
        if matrix_dimensions.iter().any(|dimension| *dimension != ShardingDimension::Replicated) {
            return Err(TypeError::invalid(format!(
                "`{operation_name}` requires replicated matrix axes but got an input of type `{type}`",
            )));
        }

        if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
            return Err(TypeError::invalid(format!(
                "`{operation_name}` does not support unreduced or reduced inputs but got an input of type `{type}`",
            )));
        }
    }

    Ok((rows, columns))
}

/// Validates that `type` describes square matrices that the linear algebra operation `operation_name` supports,
/// and returns their number of rows. Refer to [`validate_matrix_type`] for the other requirements.
fn validate_square_matrix_type(operation_name: &str, r#type: &ArrayType) -> Result<usize, TypeError> {
    let (rows, columns) = validate_matrix_type(operation_name, r#type)?;
    if rows != columns {
        return Err(TypeError::invalid(format!(
            "`{operation_name}` inputs must be square matrices but got an input of type `{type}`",
        )));
    }
    Ok(rows)
}

/// Returns the type of matrices with the provided numbers of `rows` and `columns` that have the data type, batch axes
/// and placement of the matrices that `type` describes. `type` must satisfy the requirements of
/// [`validate_matrix_type`].
fn matrix_type_with_extents(r#type: &ArrayType, rows: usize, columns: usize) -> ArrayType {
    // Only the extents of the matrix axes change, and those axes are replicated, so the sharding stays valid.
    let mut dimensions = r#type.shape().dimensions().to_vec();
    dimensions.truncate(r#type.rank() - 2);
    dimensions.extend([Dimension::Static(rows), Dimension::Static(columns)]);
    r#type.clone().with_shape(Shape::new(dimensions)).with_layout(None)
}

/// Returns the product of two batches of matrices with equal batch axes. `transposes_lhs` and `transposes_rhs` select
/// the transpose of the corresponding matrices, without conjugating them.
fn matrix_product<V: Value<Type = ArrayType> + Dot>(
    lhs: &V,
    transposes_lhs: bool,
    rhs: &V,
    transposes_rhs: bool,
) -> Result<V, ProgramError> {
    let batch_axes = (0..(lhs.r#type().rank() - 2)).collect::<Vec<_>>();
    let row_axis = batch_axes.len();
    let column_axis = row_axis + 1;
    let lhs_contracting_axis = if transposes_lhs { row_axis } else { column_axis };
    let rhs_contracting_axis = if transposes_rhs { column_axis } else { row_axis };
    lhs.dot(
        rhs,
        &DotDimensionNumbers::new(
            vec![lhs_contracting_axis],
            vec![rhs_contracting_axis],
            batch_axes.clone(),
            batch_axes,
        ),
    )
}

/// Returns the elementwise complex conjugate of `value`, which is `value` itself when its elements are real.
fn conjugate<V: Value<Type = ArrayType> + Conjugate>(value: &V) -> Result<V, ProgramError> {
    if value.r#type().data_type().is_complex() { value.conjugate() } else { Ok(value.clone()) }
}

/// Returns the average of each matrix in `value` and its conjugate transpose, which is the matrix itself when it is
/// already Hermitian. `value` must be a valid input of the linear algebra operation `operation_name`, which is
/// validated first so that errors refer to that operation.
fn hermitian_part<V: Value<Type = ArrayType> + Add + Conjugate + FillLike + Mul + Transpose>(
    operation_name: &str,
    value: &V,
) -> Result<V, ProgramError> {
    validate_square_matrix_type(operation_name, &value.r#type())?;
    let sum = value.add(&conjugate(&value.matrix_transpose()?)?)?;
    sum.mul(&value.fill_like(0.5)?)
}

/// Returns the largest magnitude of `elements`, ignoring `NaN` elements, or zero when there are none.
fn largest_magnitude<T: NumericArrayElement<Magnitude = T> + PartialOrd>(elements: &[T]) -> Result<T, ProgramError> {
    let mut largest = T::zero()?;
    for element in elements {
        let magnitude = element.abs()?;
        if magnitude > largest {
            largest = magnitude;
        }
    }
    Ok(largest)
}

/// Divides `elements` by their largest magnitude, which keeps the intermediate results of a decomposition from
/// overflowing, and returns that magnitude, or one when all elements are zero. Returns [`None`] and leaves `elements`
/// unchanged when any of them is not finite.
fn scale_to_unit_magnitude<T: NumericArrayElement<Magnitude = T> + PartialOrd>(
    elements: &mut [T],
) -> Result<Option<T>, ProgramError> {
    // Only finite elements have a difference of zero with themselves.
    let zero = T::zero()?;
    for element in elements.iter() {
        if element.sub(*element)? != zero {
            return Ok(None);
        }
    }

    let largest = largest_magnitude(elements)?;
    if largest == zero {
        return Ok(Some(T::one()?));
    }

    for element in elements {
        *element = element.div(largest)?;
    }

    Ok(Some(largest))
}

#[cfg(test)]
pub(crate) mod tests {
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, Dimension, DimensionBounds, DimensionVariable, LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding,
    };
    use crate::operations::arithmetic::Sub;
    use crate::operations::constants::one_like::OneLike;
    use crate::operations::manipulation::conversions::ConvertElementType;

    use super::*;

    /// Asserts that the elements of `actual` and `expected` differ by at most `tolerance`.
    pub(crate) fn assert_close(actual: &Array, expected: &Array, tolerance: f64) {
        let differences = actual.sub(expected).unwrap().convert_element_type(DataType::F64).unwrap();
        assert!(
            differences.elements::<f64>().unwrap().iter().all(|difference| difference.abs() <= tolerance),
            "expected {expected:?} but got {actual:?}",
        );
    }

    /// Asserts that the columns of each matrix in `matrices` are orthonormal up to `tolerance`.
    pub(crate) fn assert_orthonormal_columns(matrices: &Array, tolerance: f64) {
        let product = matrix_product(matrices, true, matrices, false).unwrap();
        let ones = product.one_like().unwrap();
        let identity = ones.triangle(TriangleKind::Lower, 0).unwrap().triangle(TriangleKind::Upper, 0).unwrap();
        assert_close(&product, &identity, tolerance);
    }

    #[test]
    fn test_validate_matrix_type() {
        assert_eq!(validate_matrix_type("test", &ArrayType::new_static(DataType::F32, [2, 3])), Ok((2, 3)));
        assert_eq!(validate_matrix_type("test", &ArrayType::new_static(DataType::F64, [4, 5, 0, 3])), Ok((0, 3)));

        for data_type in [DataType::F16, DataType::I32, DataType::C64] {
            assert_eq!(
                validate_matrix_type("test", &ArrayType::new_static(data_type, [2, 3])),
                Err(TypeError::invalid(format!("`test` supports only `f32` and `f64` inputs but got `{data_type}`",))),
            );
        }

        let dynamic = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        assert_eq!(
            validate_matrix_type(
                "test",
                &ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3), dynamic])),
            ),
            Err(TypeError::invalid("`test` does not support dynamic extents but got an input of type `f64[3, n]`")),
        );
        assert_eq!(
            validate_matrix_type("test", &ArrayType::new_static(DataType::F64, [3])),
            Err(TypeError::invalid("`test` inputs must have at least 2 dimensions but got an input of type `f64[3]`",)),
        );
    }

    #[test]
    fn test_validate_matrix_type_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let matrices_type = ArrayType::new_static(DataType::F64, [2, 2, 4]);
        let with_placement = |axis: usize, placement: ShardingDimension| {
            let mut dimensions = vec![ShardingDimension::Replicated; 3];
            dimensions[axis] = placement;
            matrices_type.clone().with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap()).unwrap()
        };

        // Batch axes may have any placement, while both matrix axes must be replicated.
        for placement in [ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained] {
            assert_eq!(validate_matrix_type("test", &with_placement(0, placement.clone())), Ok((2, 4)));
            for axis in [1, 2] {
                let r#type = with_placement(axis, placement.clone());
                assert_eq!(
                    validate_matrix_type("test", &r#type),
                    Err(TypeError::invalid(format!(
                        "`test` requires replicated matrix axes but got an input of type `{type}`",
                    ))),
                );
            }
        }

        let replicated = Sharding::replicated(mesh.clone(), 3);
        for sharding in
            [replicated.clone().with_unreduced_axes(["y"]).unwrap(), replicated.with_reduced_axes(["y"]).unwrap()]
        {
            let r#type = matrices_type.clone().with_sharding(sharding).unwrap();
            assert_eq!(
                validate_matrix_type("test", &r#type),
                Err(TypeError::invalid(format!(
                    "`test` does not support unreduced or reduced inputs but got an input of type `{type}`",
                ))),
            );
        }
    }

    #[test]
    fn test_validate_square_matrix_type() {
        assert_eq!(validate_square_matrix_type("test", &ArrayType::new_static(DataType::F32, [4, 3, 3])), Ok(3));
        assert_eq!(
            validate_square_matrix_type("test", &ArrayType::new_static(DataType::F32, [3, 2])),
            Err(TypeError::invalid("`test` inputs must be square matrices but got an input of type `f32[3, 2]`")),
        );
        assert_eq!(
            validate_square_matrix_type("test", &ArrayType::new_static(DataType::I32, [3, 3])),
            Err(TypeError::invalid("`test` supports only `f32` and `f64` inputs but got `i32`")),
        );
    }

    #[test]
    fn test_matrix_type_with_extents() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |shape: [usize; 3]| {
            let mut dimensions = vec![ShardingDimension::Replicated; 3];
            dimensions[0] = ShardingDimension::sharded(["x"]);
            ArrayType::new_static(DataType::F32, shape)
                .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                .unwrap()
        };
        assert_eq!(matrix_type_with_extents(&sharded([2, 3, 4]), 5, 0), sharded([2, 5, 0]));
    }

    #[test]
    fn test_matrix_product() {
        // The two products are `[[1, 2, 3], [4, 5, 6]] [1, 0, 2]ᵀ = [7, 16]ᵀ` and
        // `[[1, 0, 0], [0, 1, 1]] [2, 3, 4]ᵀ = [2, 7]ᵀ`. Storing the transpose of an input and selecting its transpose
        // must leave them unchanged.
        let matrices = |rows: usize, columns: usize, elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, [2, rows, columns]), elements).unwrap()
        };
        let lhs = matrices(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        let transposed_lhs = matrices(3, 2, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        let rhs = matrices(3, 1, &[1.0, 0.0, 2.0, 2.0, 3.0, 4.0]);
        let transposed_rhs = matrices(1, 3, &[1.0, 0.0, 2.0, 2.0, 3.0, 4.0]);
        let product = matrices(2, 1, &[7.0, 16.0, 2.0, 7.0]);
        assert_eq!(matrix_product(&lhs, false, &rhs, false), Ok(product.clone()));
        assert_eq!(matrix_product(&transposed_lhs, true, &rhs, false), Ok(product.clone()));
        assert_eq!(matrix_product(&lhs, false, &transposed_rhs, true), Ok(product.clone()));
        assert_eq!(matrix_product(&transposed_lhs, true, &transposed_rhs, true), Ok(product));

        // Selecting a transpose does not conjugate complex elements.
        let lhs = Array::matrix(1, 1, vec![Complex::new(1.0, 2.0)]).unwrap();
        let rhs = Array::matrix(1, 1, vec![Complex::new(3.0, -1.0)]).unwrap();
        assert_eq!(
            matrix_product(&lhs, true, &rhs, true),
            Ok(Array::matrix(1, 1, vec![Complex::new(5.0, 5.0)]).unwrap()),
        );
    }

    #[test]
    fn test_conjugate() {
        let real = Array::vector(vec![1.0, -2.0]).unwrap();
        assert_eq!(conjugate(&real), Ok(real));
        assert_eq!(
            conjugate(&Array::vector(vec![Complex::new(1.0, 2.0), Complex::new(-3.0, -4.0)]).unwrap()),
            Ok(Array::vector(vec![Complex::new(1.0, -2.0), Complex::new(-3.0, 4.0)]).unwrap()),
        );
    }

    #[test]
    fn test_hermitian_part() {
        // Every matrix of a batch is averaged with its own transpose, and a symmetric matrix is unchanged.
        let matrices =
            |elements: &[f64]| Array::from_elements(ArrayType::new_static(DataType::F64, [2, 2, 2]), elements).unwrap();
        assert_eq!(
            hermitian_part("test", &matrices(&[1.0, 2.0, 4.0, 3.0, 0.1, 0.2, 0.2, 0.3])),
            Ok(matrices(&[1.0, 3.0, 3.0, 3.0, 0.1, 0.2, 0.2, 0.3])),
        );

        // The operation that requested the average reports invalid inputs.
        assert_eq!(
            hermitian_part("test", &Array::matrix(1, 2, vec![1.0, 2.0]).unwrap()),
            Err(TypeError::invalid("`test` inputs must be square matrices but got an input of type `f64[1, 2]`",)
                .into()),
        );
    }

    #[test]
    fn test_largest_magnitude() {
        assert_eq!(largest_magnitude(&[1.0, -3.0, f64::NAN, 2.0]), Ok(3.0));
        assert_eq!(largest_magnitude(&[f32::NEG_INFINITY, 1.0]), Ok(f32::INFINITY));
        assert_eq!(largest_magnitude::<f64>(&[]), Ok(0.0));
    }

    #[test]
    fn test_scale_to_unit_magnitude() {
        for (elements, scaled, magnitude) in [
            ([1.0, -4.0], [0.25, -1.0], Some(4.0)),
            ([0.0, 0.0], [0.0, 0.0], Some(1.0)),
            ([1.0, f64::INFINITY], [1.0, f64::INFINITY], None),
        ] {
            let mut actual = elements;
            assert_eq!(scale_to_unit_magnitude(&mut actual), Ok(magnitude));
            assert_eq!(actual, scaled);
        }
        assert_eq!(scale_to_unit_magnitude(&mut [0.0, f64::NAN]), Ok(None));
    }
}
