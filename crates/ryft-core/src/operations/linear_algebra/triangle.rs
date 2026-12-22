use std::fmt::Display;

use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::{ArrayIrType, ArrayType, DataType};
use crate::operations::Capability;
use crate::operations::arithmetic::Sub;
use crate::operations::comparisons::{Compare, ComparisonDirection};
use crate::operations::constants::fill_like::FillLike;
use crate::operations::constants::iota_like::IotaLike;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::programs::{ProgramError, TypeError, Value};

/// Triangle of a matrix, including its diagonal.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriangleKind {
    /// Elements on and below the diagonal.
    Lower,

    /// Elements on and above the diagonal.
    Upper,
}

impl Display for TriangleKind {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lower => formatter.write_str("lower"),
            Self::Upper => formatter.write_str("upper"),
        }
    }
}

/// Represents the ability to keep one triangle of each matrix and set every other element to zero. The last two axes
/// hold the rows and columns of each matrix, which need not be square, and any axes before them are batch axes.
/// An offset moves the diagonal that bounds the triangle. This is NumPy's
/// [`tril`](https://numpy.org/doc/stable/reference/generated/numpy.tril.html) for [`TriangleKind::Lower`] and
/// [`triu`](https://numpy.org/doc/stable/reference/generated/numpy.triu.html) for [`TriangleKind::Upper`].
///
/// [`Triangle`] is not a primitive operation. [`Self::triangle`] compares the row and column indices of every
/// element and selects between the value and zero, so every program transform supports it through the rules of
/// [`SelectOperation`](crate::SelectOperation), and the elements that it keeps are copied exactly. The indices
/// are read from the shape of the value, so its extents may be dynamic.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ProgramError, Triangle, TriangleKind};
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// assert_eq!(matrix.triangle(TriangleKind::Lower, 0)?, Array::matrix(2, 3, vec![1.0, 0.0, 0.0, 4.0, 5.0, 0.0])?);
/// assert_eq!(matrix.triangle(TriangleKind::Upper, 1)?, Array::matrix(2, 3, vec![0.0, 2.0, 3.0, 0.0, 0.0, 6.0])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Triangle<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns `self` with every element outside the selected triangle of each matrix set to zero. Refer to the
    /// documentation of this trait for more information.
    ///
    /// # Parameters
    ///
    ///   - `kind`: [`TriangleKind`] to keep.
    ///   - `offset`: Offset of the diagonal that bounds the triangle from the main diagonal. A positive offset selects
    ///     a diagonal with larger column indices, and a negative offset selects one with larger row indices. The
    ///     bounding diagonal belongs to both triangles.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when `self` has fewer than 2 dimensions, when its data type cannot represent zero,
    /// when it is unreduced over a mesh axis, or when executing or staging the composition fails.
    fn triangle(&self, kind: TriangleKind, offset: isize) -> Result<Self, ProgramError>;
}

impl<V: Value<Type = ArrayType> + IotaLike + FillLike + ZeroLike + Sub + Compare + Select> Triangle<ArrayType> for V {
    fn triangle(&self, kind: TriangleKind, offset: isize) -> Result<Self, ProgramError> {
        let r#type = self.r#type();
        if r#type.rank() < 2 {
            return Err(TypeError::invalid(format!(
                "cannot take a triangle of a value of type `{type}`, which must have at least 2 dimensions",
            ))
            .into());
        }
        triangle_mask(self, kind, offset)?.select(self, &self.zero_like()?)
    }
}

/// Returns a Boolean mask with the shape of `value` that selects the elements that [`Triangle::triangle`] keeps. The
/// mask depends on the shape of `value` and not on its elements. Rules that mask a tangent build the mask from the
/// matching primal value, because the condition of a selection must not depend on the tangent for its transpose to
/// exist. `value` must have at least 2 dimensions.
pub(super) fn triangle_mask<V: Value<Type = ArrayType> + IotaLike + FillLike + Sub + Compare>(
    value: &V,
    kind: TriangleKind,
    offset: isize,
) -> Result<V, ProgramError> {
    // An element lies on the diagonal whose offset is the difference between its column and row indices.
    // Comparing the two indices directly gives the same mask for the main diagonal.
    let rank = value.r#type().rank();
    let rows = value.iota_like(rank - 2, DataType::I64)?;
    let columns = value.iota_like(rank - 1, DataType::I64)?;
    let direction = match kind {
        TriangleKind::Lower => ComparisonDirection::LessThanOrEqual,
        TriangleKind::Upper => ComparisonDirection::GreaterThanOrEqual,
    };
    if offset == 0 {
        columns.compare(&rows, direction)
    } else {
        columns.sub(&rows)?.compare(&rows.fill_like(offset as i64)?, direction)
    }
}

/// Returns a Boolean mask with the shape of `value` that selects the main diagonal of each matrix.
/// Refer to [`triangle_mask`] for more information.
pub(super) fn diagonal_mask<V: Value<Type = ArrayType> + IotaLike + Compare>(value: &V) -> Result<V, ProgramError> {
    let rank = value.r#type().rank();
    let rows = value.iota_like(rank - 2, DataType::I64)?;
    let columns = value.iota_like(rank - 1, DataType::I64)?;
    columns.compare(&rows, ComparisonDirection::Equal)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, Dimension, DimensionBounds, DimensionValue,
        DimensionVariable, LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding,
    };
    use crate::batching::{BatchAxis, batch};
    use crate::contexts::EagerContext;
    use crate::differentiation::differentiate_at;
    use crate::macros::check_gradient;
    use crate::operations::arithmetic::Mul;
    use crate::operations::reductions::Reduce;
    use crate::programs::Operation;
    use crate::tracing::{Trace, TracingContext};

    use super::*;

    #[test]
    fn test_triangle_kind() {
        assert_eq!(TriangleKind::Lower.to_string(), "lower");
        assert_eq!(TriangleKind::Upper.to_string(), "upper");
    }

    #[test]
    fn test_triangle_kind_serialization() {
        for (kind, tag) in [(TriangleKind::Lower, "Lower"), (TriangleKind::Upper, "Upper")] {
            let encoded = serde_json::to_value(kind).unwrap();
            assert_eq!(encoded, serde_json::json!(tag));
            assert_eq!(serde_json::from_value::<TriangleKind>(encoded).unwrap(), kind);
        }
        assert!(serde_json::from_str::<TriangleKind>(r#""Unknown""#).is_err());
    }

    #[test]
    fn test_triangle() {
        // The bounding diagonal belongs to both triangles, and an offset past the last diagonal keeps either every
        // element or none.
        let matrix = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        for (kind, offset, expected) in [
            (TriangleKind::Lower, 0, [1.0, 0.0, 0.0, 4.0, 5.0, 0.0]),
            (TriangleKind::Lower, 1, [1.0, 2.0, 0.0, 4.0, 5.0, 6.0]),
            (TriangleKind::Lower, -1, [0.0, 0.0, 0.0, 4.0, 0.0, 0.0]),
            (TriangleKind::Lower, isize::MAX, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            (TriangleKind::Lower, isize::MIN, [0.0; 6]),
            (TriangleKind::Upper, 0, [1.0, 2.0, 3.0, 0.0, 5.0, 6.0]),
            (TriangleKind::Upper, 1, [0.0, 2.0, 3.0, 0.0, 0.0, 6.0]),
            (TriangleKind::Upper, -1, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            (TriangleKind::Upper, isize::MAX, [0.0; 6]),
            (TriangleKind::Upper, isize::MIN, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ] {
            assert_eq!(matrix.triangle(kind, offset), Ok(Array::matrix(2, 3, expected.to_vec()).unwrap()));
        }

        // Every matrix of a batch keeps its own triangle, for elements of any data type that can represent zero.
        let batch_type = ArrayType::new_static(DataType::I32, [2, 2, 2]);
        let matrices = Array::from_elements(batch_type.clone(), &[1i32, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(
            matrices.triangle(TriangleKind::Upper, 0),
            Ok(Array::from_elements(batch_type, &[1i32, 2, 0, 4, 5, 6, 0, 8]).unwrap()),
        );

        // Dropped `NaN`s leave exact zeros, and an empty matrix stays empty.
        let matrix = Array::matrix(2, 2, vec![1.0, f64::NAN, 2.0, 3.0]).unwrap();
        assert_eq!(matrix.triangle(TriangleKind::Lower, 0), Ok(Array::matrix(2, 2, vec![1.0, 0.0, 2.0, 3.0]).unwrap()));
        let empty = Array::matrix(0, 3, Vec::<f64>::new()).unwrap();
        assert_eq!(empty.triangle(TriangleKind::Lower, 1), Ok(empty));

        assert_eq!(
            Array::vector(vec![1.0, 2.0]).unwrap().triangle(TriangleKind::Lower, 0),
            Err(TypeError::invalid(
                "cannot take a triangle of a value of type `f64[2]`, which must have at least 2 dimensions",
            )
            .into()),
        );
    }

    #[test]
    fn test_triangle_staging() {
        // The main diagonal compares the indices directly, and other diagonals compare their difference.
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |value| value.triangle(TriangleKind::Lower, 0),
            input_type.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2, 3] .
                let %1:i64[2, 3] = iota [type=i64[2, 3], dimension=0]
                    %2:i64[2, 3] = iota [type=i64[2, 3], dimension=1]
                    %3:bool[2, 3] = compare [direction=LessThanOrEqual] %2 %1
                    %4:f32[2, 3] = zero [type=f32[2, 3]]
                    %5:f32[2, 3] = select %3 %0 %4
                in (%5)"
            },
        );

        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |value| value.triangle(TriangleKind::Upper, 1),
            input_type,
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2, 3] .
                let %1:i64[2, 3] = iota [type=i64[2, 3], dimension=0]
                    %2:i64[2, 3] = iota [type=i64[2, 3], dimension=1]
                    %3:i64[2, 3] = sub %2 %1
                    %4:i64[] = constant [value=1]
                    %5:i64[2, 3] = broadcast [output_type=i64[2, 3], output_axes=[]] %4
                    %6:bool[2, 3] = compare [direction=GreaterThanOrEqual] %3 %5
                    %7:f32[2, 3] = zero [type=f32[2, 3]]
                    %8:f32[2, 3] = select %6 %0 %7
                in (%8)"
            },
        );
    }

    #[test]
    fn test_triangle_manual_variation() {
        // The staged indices and zeros vary over the same manual axes as the value, so no transition is inserted.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = ArrayType::new_static(DataType::F64, [2, 2])
            .with_sharding(Sharding::replicated(mesh, 2).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let varying = Array::from_elements(varying_type.clone(), &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(
            varying.triangle(TriangleKind::Lower, 0),
            Ok(Array::from_elements(varying_type.clone(), &[1.0, 0.0, 3.0, 4.0]).unwrap()),
        );
        let (output_type, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |value| value.triangle(TriangleKind::Lower, 1),
            varying_type.clone(),
        )
        .unwrap();
        assert_eq!(output_type, varying_type);
        assert!(program.instructions().iter().all(|instruction| instruction.operation().name() != "parallel_vary"));
    }

    #[test]
    fn test_triangle_batching() {
        // Mapping the last axis makes the two batch items `[[1, 3], [5, 7]]` and `[[2, 4], [6, 8]]`.
        let items = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
        assert_eq!(
            batch(|item| item.triangle(TriangleKind::Lower, 0), items, BatchAxis::new(2), BatchAxis::new(0), None),
            Ok(Array::from_elements(
                ArrayType::new_static(DataType::F64, [2, 2, 2]),
                &[1.0, 0.0, 5.0, 7.0, 2.0, 0.0, 6.0, 8.0],
            )
            .unwrap()),
        );
    }

    #[test]
    fn test_triangle_differentiation() {
        // A triangle is linear, so its tangent is the triangle of the input tangent.
        let primal = Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let tangent = Array::matrix(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        assert_eq!(
            differentiate_at(primal.clone()).jvp(tangent, |input| input.triangle(TriangleKind::Upper, 0)),
            Ok((
                Array::matrix(2, 2, vec![1.0, 2.0, 0.0, 4.0]).unwrap(),
                Array::matrix(2, 2, vec![5.0, 6.0, 0.0, 8.0]).unwrap(),
            )),
        );

        // Dropped elements receive zero gradients.
        check_gradient!(
            |input| input.triangle(TriangleKind::Upper, 0)?.mul(&input)?.reduce_sum(&[0, 1], None),
            at = primal,
            step = 1e-4,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_triangle_array_ir() {
        // The indices read dynamic extents from the value, so one staged triangle serves every extent.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        let r#type = ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(2)]));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |value| value.triangle(TriangleKind::Lower, 0),
            ArrayIrType::from(r#type),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 2] .
                let %1:i64[n, 2] = iota_like [dimension=0, data_type=i64] %0
                    %2:i64[n, 2] = iota_like [dimension=1, data_type=i64] %0
                    %3:bool[n, 2] = compare [direction=LessThanOrEqual] %2 %1
                    %4:f64[n, 2] = zero_like %0
                    %5:f64[n, 2] = select %3 %0 %4
                in (%5)"
            },
        );
        assert_eq!(
            program.interpret(ArrayIrValue::Array(Array::matrix(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),)),
            Ok(ArrayIrValue::Array(Array::matrix(3, 2, vec![1.0, 0.0, 3.0, 4.0, 5.0, 6.0]).unwrap())),
        );

        // First-class dimension members are rejected.
        let dimension = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap());
        assert!(matches!(dimension.triangle(TriangleKind::Lower, 0), Err(ProgramError::Type(_))));
    }
}
