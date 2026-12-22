use ryft_macros::capability;

use crate::arrays::{ArrayIrType, ArrayType};
use crate::operations::Capability;
use crate::operations::arithmetic::{Abs, Mul, Sqrt};
use crate::operations::reductions::Reduce;
use crate::programs::{ProgramError, Value};

use super::singular_value_decomposition::SingularValueDecomposition;
use super::validate_matrix_extents;

/// Norm of a matrix that [`MatrixNorm::matrix_norm`] computes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MatrixNormKind {
    /// Square root of the sum of the squared magnitudes of all elements.
    Frobenius,

    /// Largest sum of the magnitudes of the elements in one column. This is the norm that the 1-norm of vectors
    /// induces.
    One,

    /// Largest sum of the magnitudes of the elements in one row. This is the norm that the infinity norm of vectors
    /// induces.
    Infinity,

    /// Largest singular value. This is the norm that the Euclidean norm of vectors induces.
    Spectral,

    /// Sum of the singular values.
    Nuclear,
}

/// Represents the ability to compute the norm of each matrix in a value. The last two axes hold the rows and columns
/// of each matrix, which need not be square, and any axes before them are batch axes. The result has the shape of the
/// batch axes and the data type of the value.
///
/// [`MatrixNorm`] is not a primitive operation. [`Self::matrix_norm`] composes the Frobenius, induced 1 and induced
/// infinity norms from reductions, and it reduces the singular values that
/// [`SingularValueDecomposition::singular_values`] returns for the spectral and nuclear norms. Every program transform
/// therefore supports it through the rules of the operations that it uses. All norms of an empty matrix are zero.
///
/// # Numerical Limits
///
/// The Frobenius norm squares the elements, so it overflows to infinity or underflows to zero when their squares do.
/// The spectral and nuclear norms do not have this limitation, but they need a singular value decomposition, which
/// takes much more work and results in `NaN` for matrices with elements that are not finite.
///
/// # Differentiation
///
/// Norms are not differentiable everywhere. The derivative of the Frobenius norm of a zero matrix is `NaN`. When
/// several rows, columns or singular values attain the maximum that defines an induced norm, its derivative is the
/// average of the derivatives of those whose computed values are exactly equal. Rounding generally separates repeated
/// singular values, in which case the derivative depends on the arbitrary choice of one pair of singular vectors.
/// The derivative of the nuclear norm at a matrix with singular values of zero also depends on such a choice.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, MatrixNorm, MatrixNormKind, ProgramError};
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 2, vec![3.0, 0.0, 0.0, -4.0])?;
/// assert_eq!(matrix.matrix_norm(MatrixNormKind::Frobenius)?, Array::scalar(5.0)?);
/// assert_eq!(matrix.matrix_norm(MatrixNormKind::Spectral)?, Array::scalar(4.0)?);
/// assert_eq!(matrix.matrix_norm(MatrixNormKind::Nuclear)?, Array::scalar(7.0)?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait MatrixNorm<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the norm of each matrix in `self` that `kind` selects. Refer to the documentation of this trait for more
    /// information.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when `self` has fewer than 2 dimensions, dynamic extents or a data type other
    /// than `f32` and `f64`, when it is unreduced over a mesh axis, when `kind` is [`MatrixNormKind::Spectral`] or
    /// [`MatrixNormKind::Nuclear`] and the matrix axes are not replicated, or when executing or staging the composition
    /// fails.
    fn matrix_norm(&self, kind: MatrixNormKind) -> Result<Self, ProgramError>;
}

impl<V: Value<Type = ArrayType> + Abs + Mul + Reduce + SingularValueDecomposition + Sqrt> MatrixNorm<ArrayType> for V {
    fn matrix_norm(&self, kind: MatrixNormKind) -> Result<Self, ProgramError> {
        let (rows, columns) = validate_matrix_extents("matrix_norm", &self.r#type())?;
        let row_axis = self.r#type().rank() - 2;
        let column_axis = row_axis + 1;

        // The maximum of no elements is negative infinity, while the norms of an empty matrix are zero.
        if rows == 0 || columns == 0 {
            return self.abs()?.sum(&[row_axis, column_axis]);
        }

        // Reducing one matrix axis leaves the other one at `row_axis`, which is also the axis of the singular values.
        match kind {
            MatrixNormKind::Frobenius => self.mul(self)?.sum(&[row_axis, column_axis])?.sqrt(),
            MatrixNormKind::One => self.abs()?.sum(&[row_axis])?.max(&[row_axis]),
            MatrixNormKind::Infinity => self.abs()?.sum(&[column_axis])?.max(&[row_axis]),
            MatrixNormKind::Spectral => self.singular_values()?.max(&[row_axis]),
            MatrixNormKind::Nuclear => self.singular_values()?.sum(&[row_axis]),
        }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, DataType, Dimension, DimensionBounds, DimensionValue,
        DimensionVariable, LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding,
    };
    use crate::batching::{BatchAxis, batch};
    use crate::contexts::EagerContext;
    use crate::differentiation::{differentiate_at, rematerialize};
    use crate::macros::check_gradient;
    use crate::operations::linear_algebra::tests::assert_close;
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::programs::{TypeError, Typed};
    use crate::tracing::{Trace, Tracer, TracingContext};

    use super::*;

    /// All kinds of norms.
    const KINDS: [MatrixNormKind; 5] = [
        MatrixNormKind::Frobenius,
        MatrixNormKind::One,
        MatrixNormKind::Infinity,
        MatrixNormKind::Spectral,
        MatrixNormKind::Nuclear,
    ];

    #[test]
    fn test_matrix_norm() {
        // Without its column of zeros, the first matrix is `A = [[3, 0], [-4, 5]]`. The eigenvalues of
        // `Aᵀ A = [[25, -20], [-20, 25]]` are 45 and 5, so its singular values are `3 √5` and `√5`. Those of the second
        // matrix are 2 and 1.
        let matrices = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 3]),
            &[3.0, 0.0, 0.0, -4.0, 5.0, 0.0, 0.0, 0.0, -2.0, 1.0, 0.0, 0.0],
        )
        .unwrap();
        let transposed = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 3, 2]),
            &[3.0, -4.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -2.0, 0.0],
        )
        .unwrap();
        let root = 5f64.sqrt();
        for (kind, expected, expected_transposed) in [
            (MatrixNormKind::Frobenius, [50f64.sqrt(), root], [50f64.sqrt(), root]),
            (MatrixNormKind::One, [7.0, 2.0], [9.0, 2.0]),
            (MatrixNormKind::Infinity, [9.0, 2.0], [7.0, 2.0]),
            (MatrixNormKind::Spectral, [3.0 * root, 2.0], [3.0 * root, 2.0]),
            (MatrixNormKind::Nuclear, [4.0 * root, 3.0], [4.0 * root, 3.0]),
        ] {
            for (matrices, expected) in [(&matrices, expected), (&transposed, expected_transposed)] {
                let expected = Array::vector(expected.to_vec()).unwrap();
                assert_close(&matrices.matrix_norm(kind).unwrap(), &expected, 1e-14);

                let norms = matrices.convert_element_type(DataType::F32).unwrap().matrix_norm(kind).unwrap();
                assert_eq!(norms.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2]));
                assert_close(&norms.convert_element_type(DataType::F64).unwrap(), &expected, 2e-6);
            }
        }
    }

    #[test]
    fn test_matrix_norm_not_finite() {
        // The solver rejects matrices with infinite elements, while the other norms are infinite.
        let infinite = Array::matrix(2, 2, vec![1.0, f64::INFINITY, 0.0, 2.0]).unwrap();
        for kind in [MatrixNormKind::Frobenius, MatrixNormKind::One, MatrixNormKind::Infinity] {
            assert_eq!(infinite.matrix_norm(kind), Ok(Array::scalar(f64::INFINITY).unwrap()));
        }
        for kind in [MatrixNormKind::Spectral, MatrixNormKind::Nuclear] {
            assert!(infinite.matrix_norm(kind).unwrap().elements::<f64>().unwrap()[0].is_nan());
        }

        let undefined = Array::matrix(2, 2, vec![1.0, f64::NAN, 0.0, 2.0]).unwrap();
        for kind in KINDS {
            assert!(undefined.matrix_norm(kind).unwrap().elements::<f64>().unwrap()[0].is_nan());
        }
    }

    #[test]
    fn test_matrix_norm_empty() {
        for shape in [[2, 0, 3], [2, 3, 0], [2, 0, 0]] {
            let matrices = Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, shape), &[]).unwrap();
            for kind in KINDS {
                let zeros = Array::vector(vec![0.0, 0.0]).unwrap();
                assert_eq!(
                    differentiate_at(matrices.clone()).jvp(matrices.clone(), |input| input.matrix_norm(kind)),
                    Ok((zeros.clone(), zeros)),
                );
            }
        }
        let empty = Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, [0, 2, 3]), &[]).unwrap();
        for kind in KINDS {
            assert_eq!(empty.matrix_norm(kind), Ok(Array::vector(Vec::<f64>::new()).unwrap()));
        }
    }

    #[test]
    fn test_matrix_norm_invalid_inputs() {
        for kind in KINDS {
            assert_eq!(
                Array::vector(vec![1.0, 2.0]).unwrap().matrix_norm(kind),
                Err(TypeError::invalid(
                    "`matrix_norm` inputs must have at least 2 dimensions but got an input of type `f64[2]`",
                )
                .into()),
            );
            assert_eq!(
                Array::matrix(1, 2, vec![1i32, 2]).unwrap().matrix_norm(kind),
                Err(TypeError::invalid("`matrix_norm` supports only `f32` and `f64` inputs but got `i32`").into()),
            );
        }
    }

    #[test]
    fn test_matrix_norm_staging() {
        let trace = |kind| {
            let input_type = ArrayType::new_static(DataType::F32, [4, 2, 3]);
            EagerContext::<Array, ArrayOperation<Array>>::trace(|input| input.matrix_norm(kind), input_type)
                .unwrap()
                .1
                .to_string()
        };
        assert_eq!(
            trace(MatrixNormKind::Frobenius),
            indoc! {"
                lambda %0:f32[4, 2, 3] .
                let %1:f32[4, 2, 3] = mul %0 %0
                    %2:f32[4] = reduce [kind=sum, axes=[1, 2]] %1
                    %3:f32[4] = sqrt %2
                in (%3)"
            },
        );
        assert_eq!(
            trace(MatrixNormKind::Infinity),
            indoc! {"
                lambda %0:f32[4, 2, 3] .
                let %1:f32[4, 2, 3] = abs %0
                    %2:f32[4, 2] = reduce [kind=sum, axes=[2]] %1
                    %3:f32[4] = reduce [kind=max, axes=[1]] %2
                in (%3)"
            },
        );
        assert_eq!(
            trace(MatrixNormKind::Spectral),
            indoc! {"
                lambda %0:f32[4, 2, 3] .
                let %1:f32[4, 2] = singular_value_decomposition [factors=none] %0
                    %2:f32[4] = reduce [kind=max, axes=[1]] %1
                in (%2)"
            },
        );
    }

    #[test]
    fn test_matrix_norm_sharding() {
        // Reductions combine the elements of sharded matrices, while a decomposition needs whole matrices.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |axis: usize, shape: &[usize]| {
            ArrayType::new_static(DataType::F64, shape.to_vec())
                .with_sharding(Sharding::along(mesh.clone(), "x", Some(axis), shape.len()).unwrap())
                .unwrap()
        };
        let trace = |kind, input_type: ArrayType| {
            EagerContext::<Array, ArrayOperation<Array>>::trace(|input| input.matrix_norm(kind), input_type)
                .map(|(output_type, _)| output_type)
        };
        for kind in KINDS {
            assert_eq!(trace(kind, sharded(0, &[2, 4, 4])), Ok(sharded(0, &[2])));
        }
        for kind in [MatrixNormKind::Frobenius, MatrixNormKind::One, MatrixNormKind::Infinity] {
            for axis in [0, 1] {
                assert_eq!(
                    trace(kind, sharded(axis, &[4, 4])),
                    Ok(ArrayType::scalar(DataType::F64).with_sharding(Sharding::replicated(mesh.clone(), 0)).unwrap()),
                );
            }
        }
        for kind in [MatrixNormKind::Spectral, MatrixNormKind::Nuclear] {
            assert!(matches!(trace(kind, sharded(0, &[4, 4])), Err(ProgramError::Type(_))));
        }
    }

    #[test]
    fn test_matrix_norm_batching() {
        // Mapping the last axis makes the two batch items `[[3, 0], [0, 4]]` and `[[1, 0], [0, 2]]`.
        let items = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 4.0, 2.0],
        )
        .unwrap();
        for (kind, expected) in [
            (MatrixNormKind::Frobenius, [5.0, 5f64.sqrt()]),
            (MatrixNormKind::One, [4.0, 2.0]),
            (MatrixNormKind::Infinity, [4.0, 2.0]),
            (MatrixNormKind::Spectral, [4.0, 2.0]),
            (MatrixNormKind::Nuclear, [7.0, 3.0]),
        ] {
            assert_eq!(
                batch(|item| item.matrix_norm(kind), items.clone(), BatchAxis::new(2), BatchAxis::new(0), None),
                Ok(Array::vector(expected.to_vec()).unwrap()),
            );
        }
    }

    #[test]
    fn test_matrix_norm_differentiation() {
        // No two rows, columns or singular values of this matrix attain the same maximum. A rematerialized body must
        // compute its primal outputs from primal work alone.
        let matrix = Array::matrix(3, 2, vec![3.0, 1.0, -2.0, 4.0, 0.5, 2.0]).unwrap();
        for kind in KINDS {
            check_gradient!(|input| input.matrix_norm(kind), at = matrix.clone(), step = 1e-5, tolerance = 1e-8);

            let function = rematerialize(move |input: Tracer<TracingContext<Array, ArrayOperation<Array>>>| {
                input.matrix_norm(kind)?.mul(&input.matrix_norm(kind)?)
            });
            check_gradient!(|input| function.call(input), at = matrix.clone(), step = 1e-5, tolerance = 1e-7);
        }
    }

    #[test]
    fn test_matrix_norm_differentiation_ties() {
        // Every computed singular value of the identity matrix is exactly one, and any orthonormal basis provides its
        // singular vectors. The average over them is a third of the trace of the tangent for every such basis.
        let identity = Array::matrix(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        let tangent = Array::matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 12.0]).unwrap();
        let (norm, derivative) = differentiate_at(identity)
            .jvp(tangent, |input| input.matrix_norm(MatrixNormKind::Spectral))
            .unwrap();
        assert_close(&norm, &Array::scalar(1.0).unwrap(), 1e-15);
        assert_close(&derivative, &Array::scalar(6.0).unwrap(), 1e-14);
    }

    #[test]
    fn test_matrix_norm_array_ir() {
        let input = ArrayIrValue::Array(Array::matrix(2, 2, vec![3.0, 0.0, 0.0, 4.0]).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |input| input.matrix_norm(MatrixNormKind::Nuclear),
            input.r#type().into_owned(),
        )
        .unwrap();
        assert_eq!(program.interpret(input), Ok(ArrayIrValue::Array(Array::scalar(7.0).unwrap())));

        // Dynamic extents and first-class dimension members are rejected.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        let dynamic_type = ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(2)]));
        assert!(matches!(
            TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
                |input| input.matrix_norm(MatrixNormKind::Frobenius),
                ArrayIrType::from(dynamic_type),
            ),
            Err(ProgramError::Type(_)),
        ));
        let dimension = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap());
        assert!(matches!(dimension.matrix_norm(MatrixNormKind::One), Err(ProgramError::Type(_))));
    }
}
