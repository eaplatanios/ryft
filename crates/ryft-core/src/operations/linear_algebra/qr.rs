use std::fmt::Display;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::{
    Array, ArrayBatch, ArrayBatchingPolicy, ArrayExtentBatchingPolicy, ArrayIrType, ArrayType, DataType, Dimension,
    NumericArrayElement, RealFloatingPointArrayElement, Shape,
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
use crate::operations::manipulation::slicing::Slice;
use crate::operations::manipulation::transposition::Transpose;
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, ProgramError, RegionInterface, TypeError, Typed, Value,
    ValueDomainDispatch,
};

use super::triangle::{TriangleKind, triangle_mask};
use super::triangular_solve::{TriangularSolve, TriangularSolveOptions, TriangularSolveSide};
use super::{conjugate, matrix_product, validate_matrix_type};

/// Selects how many basis vectors the factors of a matrix hold. A matrix with `m` rows and `n` columns needs only
/// `min(m, n)` of them to be reconstructed.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FactorKind {
    /// Factors that hold only the `min(m, n)` basis vectors that reconstruct the matrix.
    Reduced,

    /// Factors whose basis vectors span the whole space, which makes the matrices that hold them square. The additional
    /// vectors are an arbitrary orthonormal basis of the directions that the others do not cover.
    Full,
}

impl Display for FactorKind {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reduced => formatter.write_str("reduced"),
            Self::Full => formatter.write_str("full"),
        }
    }
}

/// Canonical operation name for [`QrOperation`].
pub const QR_OPERATION_NAME: &str = "qr";

/// [`Operation`] that computes the QR decomposition `A = Q R` of a matrix `A`, where `Q` has orthonormal columns and
/// `R` is upper triangular. The last two axes of its input hold the `m` rows and `n` columns of each matrix, and any
/// axes before them are batch axes. The outputs are `Q` and `R`, in that order. Their shapes are `[..., m, k]` and
/// `[..., k, n]`, where `k` is `min(m, n)` for [`FactorKind::Reduced`] and `m` for [`FactorKind::Full`].
///
/// `Q` is a product of Householder reflections with the signs that LAPACK uses, so diagonal elements of `R` can be
/// negative. Every finite matrix has a decomposition, including those without full rank, for which `R` has zeros or
/// rounding errors on its diagonal. A matrix with elements that are not finite has factors with such elements, and the
/// other matrices of the batch are not affected.
///
/// The input must have a data type of `f32` or `f64` and static extents. The matrix axes must be replicated, while the
/// batch axes may have any placement. Inputs with reduction state are rejected.
///
/// Forward mode differentiation computes `dQ = X - Q U` and `dR = U R + Qᴴ (dA - X R)`. Here, `X = dA₁ R₁⁻¹` uses the
/// first `min(m, n)` columns of `dA` and `R`, and `U` is the upper triangle of `Qᴴ X + (Qᴴ X)ᴴ` with its diagonal
/// halved. The second term of `dR` is zero unless `n > m`. The rule takes the signs of the factors as constant, and
/// it requires the first `min(m, n)` columns of `A` to be linearly independent, because it solves with `R₁`. The
/// tangents are otherwise generally infinite or `NaN`. The additional columns of a full `Q` are arbitrary, so matrices
/// with `m > n` are differentiable only with [`FactorKind::Reduced`]. The operation is not linear, so reverse mode
/// differentiation transposes the solve and products of this rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QrOperation {
    /// Kind of the factors to compute.
    factors: FactorKind,
}

impl QrOperation {
    /// Creates a new [`QrOperation`] that computes the provided kind of `factors`.
    #[inline]
    pub fn new(factors: FactorKind) -> Self {
        Self { factors }
    }

    /// Returns the [`FactorKind`] that this [`QrOperation`] computes.
    #[inline]
    pub fn factors(&self) -> FactorKind {
        self.factors
    }
}

impl Display for QrOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for QrOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        QR_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        let input_type = &input_types[0];
        let (rows, columns) = validate_matrix_type(QR_OPERATION_NAME, input_type)?;
        let order = match self.factors {
            FactorKind::Reduced => rows.min(columns),
            FactorKind::Full => rows,
        };

        // Only the extents of matrix axes change, and those axes are replicated, so the sharding stays valid.
        let factor_type = |rows: usize, columns: usize| {
            let mut dimensions = input_type.shape().dimensions().to_vec();
            dimensions.truncate(input_type.rank() - 2);
            dimensions.extend([Dimension::Static(rows), Dimension::Static(columns)]);
            input_type.clone().with_shape(Shape::new(dimensions)).with_layout(None)
        };

        Ok(vec![factor_type(rows, order), factor_type(order, columns)])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, QR_OPERATION_NAME)?
            .bracketed(|operation| operation.field("factors", self.factors))
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for QrOperation
where
    C::Value: Qr,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 1, ProgramError);
        let (q, r) = inputs[0].qr(self.factors)?;
        Ok(vec![q, r])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<QrOperation>>> PartiallyEvaluatableOperation<C> for QrOperation {}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for QrOperation
where
    C::Value: Qr + Transpose,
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
        let (q, r) = input.value().qr(self.factors)?;
        Ok(vec![ArrayBatch::new(q, input.batch_axis())?, ArrayBatch::new(r, input.batch_axis())?])
    }
}

impl_differentiable_operation! {
    QrOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType>,
        C::Value: Add
            + Compare
            + Conjugate
            + Dot
            + FillLike
            + IotaLike
            + Mul
            + OneLike
            + Qr
            + Select
            + Slice
            + Sub
            + Transpose
            + TriangularSolve
            + ZeroLike,
    {
        |operation, context, _driver, inputs| {
            check_count!("input", inputs, 1, ProgramError);
            let (q, r) = inputs[0].primal().qr(operation.factors)?;
            let (q_type, r_type) = (q.r#type().tangent()?, r.r#type().tangent()?);
            let MaybeZero::Value(tangent) = inputs[0].tangent() else {
                return Ok(vec![
                    DifferentiationDual::new(q, MaybeZero::Zero(q_type))?,
                    DifferentiationDual::new(r, MaybeZero::Zero(r_type))?,
                ]);
            };

            // Type inference accepts only static extents.
            let dimensions = r_type.static_dimensions().unwrap();
            let [.., order, columns] = dimensions.as_slice() else { unreachable!() };
            let (order, columns) = (*order, *columns);
            if order > columns {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{QR_OPERATION_NAME}` with full factors is not differentiable for matrices with more rows \
                         than columns",
                    ),
                }
                .into());
            }

            // The first `order` columns determine `Q`. They form the whole matrix unless it is wide.
            let q_primal = context.primal_to_tangent(q.clone())?;
            let r_primal = context.primal_to_tangent(r.clone())?;
            let is_wide = columns > order;
            let (leading_r, leading_tangent) = if is_wide {
                (r_primal.slice_axis(-1, 0, order, 1)?, tangent.slice_axis(-1, 0, order, 1)?)
            } else {
                (r_primal.clone(), tangent.clone())
            };

            // Differentiating `A = Q R` gives `Qᴴ dA R⁻¹ = Qᴴ dQ + dR R⁻¹`. The first term is skew-Hermitian because
            // `Qᴴ Q` is constant, and the second is upper triangular with a real diagonal. Adding the conjugate
            // transpose of both sides eliminates the first term and so determines the second.
            let options = TriangularSolveOptions::new(TriangleKind::Upper).with_side(TriangularSolveSide::Right);
            let solution = leading_r.triangular_solve(&leading_tangent, options)?;
            let q_adjoint = conjugate(&q_primal)?;
            let projection = matrix_product(&q_adjoint, true, &solution, false)?;
            let lower = triangle_mask(&leading_r, TriangleKind::Lower, 0)?;
            let upper = triangle_mask(&leading_r, TriangleKind::Upper, 0)?;
            let weights = lower.select(&leading_r.fill_like(0.5)?, &leading_r.one_like()?)?;
            let weights = upper.select(&weights, &leading_r.zero_like()?)?;
            let correction = projection.add(&conjugate(&projection.matrix_transpose()?)?)?.mul(&weights)?;
            let q_tangent = solution.sub(&matrix_product(&q_primal, false, &correction, false)?)?;
            let mut r_tangent = matrix_product(&correction, false, &r_primal, false)?;

            // The other columns of a wide matrix also change `R` directly. Their contribution is zero for the first
            // columns, where the mask removes the rounding errors that it leaves below the diagonal.
            if is_wide {
                let direct = matrix_product(&q_adjoint, true, tangent, false)?;
                let direct = direct.sub(&matrix_product(&projection, false, &r_primal, false)?)?;
                let upper = triangle_mask(&r_primal, TriangleKind::Upper, 0)?;
                r_tangent = upper.select(&r_tangent.add(&direct)?, &r_primal.zero_like()?)?;
            }

            Ok(vec![
                DifferentiationDual::new(q, MaybeZero::Value(q_tangent))?,
                DifferentiationDual::new(r, MaybeZero::Value(r_tangent))?,
            ])
        }
    },
    transpose = @non_linear,
}

/// Represents the ability to compute the QR decomposition `A = Q R` of matrices with any shape, where `Q` has
/// orthonormal columns and `R` is upper triangular. Concrete [`Array`]s compute the factors immediately, while
/// context-carrying values bind a [`QrOperation`]. Refer to the documentation of [`QrOperation`] for the input
/// requirements, the signs of the factors and the transform rules.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// The following example solves the least squares problem `min ‖A X - B‖` through the factors of `A`, by solving
/// `R X = Qᵀ B`:
///
/// ```rust
/// # use ryft_core::{
/// #     Array, Dot, DotDimensionNumbers, FactorKind, ProgramError, Qr, Transpose, TriangleKind, TriangularSolve,
/// #     TriangularSolveOptions,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(3, 2, vec![0.0, 3.0, 2.0, 4.0, 0.0, 0.0])?;
/// let (q, r) = matrix.qr(FactorKind::Reduced)?;
/// assert_eq!(q, Array::matrix(3, 2, vec![0.0, -1.0, -1.0, 0.0, 0.0, 0.0])?);
/// assert_eq!(r, Array::matrix(2, 2, vec![-2.0, -4.0, 0.0, -3.0])?);
///
/// let right_hand_side = Array::matrix(3, 1, vec![3.0, 6.0, 5.0])?;
/// let projection = q.matrix_transpose()?.dot(&right_hand_side, &DotDimensionNumbers::matmul())?;
/// let solution = r.triangular_solve(&projection, TriangularSolveOptions::new(TriangleKind::Upper))?;
/// assert_eq!(solution, Array::matrix(2, 1, vec![1.0, 1.0])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Qr<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the factors `Q` and `R` of each matrix, in that order. Refer to the documentation of this trait for more
    /// information.
    ///
    /// # Parameters
    ///
    ///   - `factors`: [`FactorKind`] that determines the shapes of `Q` and `R`. The two kinds differ only for matrices
    ///     with more rows than columns.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `self` violates the requirements documented on [`QrOperation`], or if the context
    /// of `self` fails to bind the decomposition.
    fn qr(&self, factors: FactorKind) -> Result<(Self, Self), ProgramError>;
}

impl Qr for Array {
    fn qr(&self, factors: FactorKind) -> Result<(Self, Self), ProgramError> {
        let input_type = self.r#type().into_owned();
        let mut output_types = QrOperation::new(factors).infer_output_types(&[input_type], &[])?;
        let r_type = output_types.remove(1);
        let q_type = output_types.remove(0);

        // Type inference accepts only these two data types.
        match q_type.data_type() {
            DataType::F32 => self.qr_elements::<f32>(q_type, r_type),
            _ => self.qr_elements::<f64>(q_type, r_type),
        }
    }
}

impl<V: Value<Type = ArrayType, Dispatch = ValueDomainDispatch, Domain: Context<Operation: From<QrOperation>>>>
    Qr<ArrayType> for V
{
    fn qr(&self, factors: FactorKind) -> Result<(Self, Self), ProgramError> {
        let mut outputs = self.domain().bind(QrOperation::new(factors), Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 2, ProgramError);
        let r = outputs.remove(1);
        let q = outputs.remove(0);
        Ok((q, r))
    }
}

impl Array {
    /// Computes the QR decomposition of each matrix of this array with Householder reflections. This array must have
    /// the element type `T` and must be a valid input of a [`QrOperation`], whose output types are `q_type` and
    /// `r_type`.
    fn qr_elements<T: RealFloatingPointArrayElement + NumericArrayElement<Magnitude = T> + PartialOrd>(
        &self,
        q_type: ArrayType,
        r_type: ArrayType,
    ) -> Result<(Self, Self), ProgramError> {
        let input_shape = self.r#type().static_shape().unwrap();
        let [batch_dimensions @ .., rows, columns] = input_shape.dimensions() else { unreachable!() };
        let (rows, columns) = (*rows, *columns);
        let order = r_type.static_dimensions().unwrap()[batch_dimensions.len()];
        let batch_size = batch_dimensions.iter().product::<usize>();
        let (zero, one) = (T::zero()?, T::one()?);
        let elements = self.elements::<T>()?;
        let mut q_elements = Vec::with_capacity(batch_size * rows * order);
        let mut r_elements = Vec::with_capacity(batch_size * order * columns);

        for batch in 0..batch_size {
            let mut r = elements[(batch * rows * columns)..((batch + 1) * rows * columns)].to_vec();
            let mut reflections = Vec::with_capacity(rows.min(columns));
            for column in 0..rows.min(columns) {
                let vector = (column..rows).map(|row| r[row * columns + column]).collect::<Vec<_>>();
                let (reflection, diagonal) = Reflection::new(vector)?;
                reflection.apply(&mut r, columns, (column + 1)..columns)?;
                r[column * columns + column] = diagonal;
                for row in (column + 1)..rows {
                    r[row * columns + column] = zero;
                }
                reflections.push(reflection);
            }

            // The product of the reflections is `Q`. Applying them to the identity from last to first leaves the
            // columns before each reflection unchanged.
            let mut q = vec![zero; rows * order];
            for diagonal in 0..order {
                q[diagonal * order + diagonal] = one;
            }
            for (column, reflection) in reflections.iter().enumerate().rev() {
                reflection.apply(&mut q, order, column..order)?;
            }

            q_elements.extend(q);
            r_elements.extend_from_slice(&r[..(order * columns)]);
        }

        Ok((Self::from_elements(q_type, &q_elements)?, Self::from_elements(r_type, &r_elements)?))
    }
}

/// Householder reflection `I - τ v vᵀ`, which acts on the last rows of a matrix.
struct Reflection<T> {
    /// Vector `v`, whose first element is one. It has one element for each row that the reflection acts on.
    vector: Vec<T>,

    /// Coefficient `τ`, which is zero when the reflection is the identity.
    coefficient: T,
}

impl<T: RealFloatingPointArrayElement + NumericArrayElement<Magnitude = T> + PartialOrd> Reflection<T> {
    /// Creates the [`Reflection`] that maps the non-empty `vector` to a multiple of the first unit vector, and returns
    /// it together with that multiple. The multiple has the opposite sign of the first element, which avoids
    /// cancellation. As in LAPACK, the reflection is the identity when `vector` already is such a multiple.
    fn new(mut vector: Vec<T>) -> Result<(Self, T), ProgramError> {
        let (zero, one) = (T::zero()?, T::one()?);
        if vector[1..].iter().all(|element| *element == zero) {
            let first = std::mem::replace(&mut vector[0], one);
            return Ok((Self { vector, coefficient: zero }, first));
        }

        // The reflection does not depend on the scale of the vector. Dividing the vector by its largest magnitude keeps
        // the intermediate results from overflowing or underflowing.
        let mut largest = zero;
        for element in &vector {
            let magnitude = element.abs()?;
            if magnitude > largest {
                largest = magnitude;
            }
        }

        let mut sum = zero;
        for element in &mut vector {
            *element = element.div(largest)?;
            sum = sum.add(element.mul(*element)?)?;
        }

        let norm = sum.sqrt()?;
        let first = std::mem::replace(&mut vector[0], one);
        let multiple = if first < zero { norm } else { zero.sub(norm)? };
        let divisor = first.sub(multiple)?;
        for element in &mut vector[1..] {
            *element = element.div(divisor)?;
        }

        Ok((Self { vector, coefficient: multiple.sub(first)?.div(multiple)? }, multiple.mul(largest)?))
    }

    /// Applies this [`Reflection`] to the last rows of the selected `columns` of `matrix`, which stores its rows
    /// contiguously and has `column_count` columns.
    fn apply(&self, matrix: &mut [T], column_count: usize, columns: Range<usize>) -> Result<(), ProgramError> {
        let first_row = matrix.len() / column_count - self.vector.len();
        for column in columns {
            let index = |offset: usize| (first_row + offset) * column_count + column;
            let mut projection = T::zero()?;
            for (offset, element) in self.vector.iter().enumerate() {
                projection = projection.add(element.mul(matrix[index(offset)])?)?;
            }

            let projection = projection.mul(self.coefficient)?;
            for (offset, element) in self.vector.iter().enumerate() {
                matrix[index(offset)] = matrix[index(offset)].sub(element.mul(projection)?)?;
            }
        }

        Ok(())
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
    use crate::differentiation::{DifferentiationError, differentiate_at, rematerialize};
    use crate::macros::{
        check_gradient, check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_type_inference,
    };
    use crate::operations::linear_algebra::Triangle;
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::operations::reductions::Reduce;
    use crate::tracing::{DomainTracingContext, Trace, Tracer, TracingContext};

    use super::*;

    /// Returns two `f64` matrices with linearly independent leading columns, whose elements have no structure.
    fn test_matrices(rows: usize, columns: usize) -> Array {
        let elements = (1..=(2 * rows * columns)).map(|index| ((index * index) as f64).sin()).collect::<Vec<_>>();
        Array::from_elements(ArrayType::new_static(DataType::F64, [2, rows, columns]), &elements).unwrap()
    }

    /// Asserts that the elements of `actual` and `expected` differ by at most `tolerance`.
    fn assert_close(actual: &Array, expected: &Array, tolerance: f64) {
        let differences = actual.sub(expected).unwrap().convert_element_type(DataType::F64).unwrap();
        assert!(
            differences.elements::<f64>().unwrap().iter().all(|difference| difference.abs() <= tolerance),
            "expected {expected:?} but got {actual:?}",
        );
    }

    /// Returns the factors of `matrix`, after asserting that `R` is upper triangular, that `Q` has orthonormal columns
    /// up to `tolerance`, and that their product is `matrix` up to `tolerance` times `scale`.
    fn check_factors(matrix: &Array, factors: FactorKind, scale: f64, tolerance: f64) -> (Array, Array) {
        let (q, r) = matrix.qr(factors).unwrap();
        assert_close(&matrix_product(&q, false, &r, false).unwrap(), matrix, tolerance * scale);
        assert_eq!(r.triangle(TriangleKind::Upper, 0), Ok(r.clone()));

        let product = matrix_product(&q, true, &q, false).unwrap();
        let ones = product.one_like().unwrap();
        let identity = ones.triangle(TriangleKind::Lower, 0).unwrap().triangle(TriangleKind::Upper, 0).unwrap();
        assert_close(&product, &identity, tolerance);
        (q, r)
    }

    #[test]
    fn test_factor_kind() {
        assert_eq!(FactorKind::Reduced.to_string(), "reduced");
        assert_eq!(FactorKind::Full.to_string(), "full");
    }

    #[test]
    fn test_factor_kind_serialization() {
        for (kind, tag) in [(FactorKind::Reduced, "Reduced"), (FactorKind::Full, "Full")] {
            let encoded = serde_json::to_value(kind).unwrap();
            assert_eq!(encoded, serde_json::json!(tag));
            assert_eq!(serde_json::from_value::<FactorKind>(encoded).unwrap(), kind);
        }
        assert!(serde_json::from_str::<FactorKind>(r#""Unknown""#).is_err());
    }

    #[test]
    fn test_qr() {
        let operation = QrOperation::new(FactorKind::Full);
        assert_eq!(operation.name(), QR_OPERATION_NAME);
        assert_eq!(operation.factors(), FactorKind::Full);
        assert_eq!(operation.to_string(), "qr [factors=full]");

        // Both factors come from one instruction.
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| input.qr(FactorKind::Reduced),
            ArrayType::new_static(DataType::F64, [3, 2]),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3, 2] .
                let %1:f64[3, 2], %2:f64[2, 2] = qr [factors=reduced] %0
                in (%1, %2)"
            },
        );
    }

    #[test]
    fn test_qr_operation_serialization() {
        for factors in [FactorKind::Reduced, FactorKind::Full] {
            let operation = QrOperation::new(factors);
            let encoded = serde_json::to_value(operation).unwrap();
            assert_eq!(serde_json::from_value::<QrOperation>(encoded).unwrap(), operation);
        }
        assert!(serde_json::from_str::<QrOperation>(r#"{"factors":"Full","extra":0}"#).is_err());
    }

    #[test]
    fn test_qr_type_inference() {
        let array_type = |shape: &[usize]| ArrayType::new_static(DataType::F64, shape.to_vec());
        check_operation_type_inference!(
            operation = QrOperation::new(FactorKind::Reduced),
            cases = [
                {
                    type = ArrayType,
                    input_types = [array_type(&[4, 5, 3])],
                    output_types = [array_type(&[4, 5, 3]), array_type(&[4, 3, 3])],
                },
                {
                    input_types = [array_type(&[3, 5])],
                    output_types = [array_type(&[3, 3]), array_type(&[3, 5])],
                },
                {
                    input_types = [array_type(&[5, 0])],
                    output_types = [array_type(&[5, 0]), array_type(&[0, 0])],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [ArrayType::new_static(DataType::C64, [3, 3])],
                    error = "`qr` supports only `f32` and `f64` inputs but got `c64`",
                },
            ],
        );
        check_operation_type_inference!(
            operation = QrOperation::new(FactorKind::Full),
            cases = [
                {
                    type = ArrayType,
                    input_types = [array_type(&[4, 5, 3])],
                    output_types = [array_type(&[4, 5, 5]), array_type(&[4, 5, 3])],
                },
                {
                    input_types = [array_type(&[3, 5])],
                    output_types = [array_type(&[3, 3]), array_type(&[3, 5])],
                },
                {
                    input_types = [array_type(&[5, 0])],
                    output_types = [array_type(&[5, 5]), array_type(&[5, 0])],
                },
            ],
        );
    }

    #[test]
    fn test_qr_type_inference_sharding() {
        // Both factors keep the placement of the batch axes, and only their matrix axes change.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |axis: usize, shape: [usize; 3]| {
            let mut dimensions = vec![ShardingDimension::Replicated; 3];
            dimensions[axis] = ShardingDimension::sharded(["x"]);
            ArrayType::new_static(DataType::F64, shape)
                .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                .unwrap()
        };
        let row_sharded = sharded(1, [2, 4, 3]);
        let error = format!("`qr` requires replicated matrix axes but got an input of type `{row_sharded}`");
        check_operation_type_inference!(
            operation = QrOperation::new(FactorKind::Reduced),
            cases = [
                {
                    input_types = [sharded(0, [2, 4, 3])],
                    output_types = [sharded(0, [2, 4, 3]), sharded(0, [2, 3, 3])],
                },
                {
                    input_types = [row_sharded],
                    error = error.as_str(),
                },
            ],
        );
    }

    #[test]
    fn test_qr_interpretation() {
        // Both reflections of the first matrix exchange its rows, and the second matrix needs none.
        let matrices = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[0.0, 3.0, 2.0, 4.0, 5.0, 6.0, 0.0, -7.0],
        )
        .unwrap();
        let q = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[0.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let r = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[-2.0, -4.0, 0.0, -3.0, 5.0, 6.0, 0.0, -7.0],
        )
        .unwrap();
        for data_type in [DataType::F32, DataType::F64] {
            let convert = |array: &Array| array.convert_element_type(data_type).unwrap();
            assert_eq!(convert(&matrices).qr(FactorKind::Reduced), Ok((convert(&q), convert(&r))));
        }

        // Errors refer to the decomposition.
        assert_eq!(
            Array::vector(vec![1.0, 2.0]).unwrap().qr(FactorKind::Reduced),
            Err(TypeError::invalid("`qr` inputs must have at least 2 dimensions but got an input of type `f64[2]`")
                .into()),
        );
    }

    #[test]
    fn test_qr_interpretation_shapes() {
        for (rows, columns) in [(5, 3), (3, 5), (4, 4), (1, 4), (4, 1)] {
            let matrices = test_matrices(rows, columns);
            let (reduced_q, reduced_r) = check_factors(&matrices, FactorKind::Reduced, 1.0, 1e-14);
            let (full_q, full_r) = check_factors(&matrices, FactorKind::Full, 1.0, 1e-14);

            // Full factors extend the reduced ones with basis vectors that do not contribute to the product.
            let order = rows.min(columns);
            assert_eq!(full_q.slice_axis(-1, 0, order, 1), Ok(reduced_q));
            assert_eq!(full_r.slice_axis(-2, 0, order, 1), Ok(reduced_r));

            let matrices = matrices.convert_element_type(DataType::F32).unwrap();
            check_factors(&matrices, FactorKind::Reduced, 1.0, 1e-6);
        }
    }

    #[test]
    fn test_qr_interpretation_rank_deficient() {
        // The matrices have ranks 0, 1 and 2, and each of them has factors with orthonormal columns.
        for elements in [
            [0.0; 12],
            [1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0, 4.0, 8.0, 12.0],
            [1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 3.0, 3.0, 5.0, 4.0, 4.0, 2.0],
        ] {
            let matrix = Array::matrix(4, 3, elements.to_vec()).unwrap();
            for factors in [FactorKind::Reduced, FactorKind::Full] {
                check_factors(&matrix, factors, 12.0, 1e-14);
            }
        }
    }

    #[test]
    fn test_qr_interpretation_extreme_magnitudes() {
        // The squares of these elements overflow or underflow.
        let matrix = Array::matrix(3, 2, vec![1.0, 2.0, -3.0, 4.0, 5.0, -6.0]).unwrap();
        for scale in [1e-300, 1e300] {
            let scaled = matrix.mul(&matrix.fill_like(scale).unwrap()).unwrap();
            check_factors(&scaled, FactorKind::Reduced, scale, 1e-14);
        }

        // The norms of these columns are close to the largest and smallest magnitudes that `f64` represents.
        for element in [1.2e308, 5e-324] {
            check_factors(&Array::matrix(2, 1, vec![element; 2]).unwrap(), FactorKind::Reduced, element, 1e-14);
        }
    }

    #[test]
    fn test_qr_interpretation_not_finite() {
        // The factors of the first matrix contain `NaN`, including when it is the only element below the diagonal that
        // is not zero. The other matrix is not affected.
        for element in [f64::NAN, f64::INFINITY] {
            let matrices = Array::from_elements(
                ArrayType::new_static(DataType::F64, [2, 2, 2]),
                &[0.0, 3.0, element, 4.0, 0.0, 3.0, 2.0, 4.0],
            )
            .unwrap();
            let (q, r) = matrices.qr(FactorKind::Reduced).unwrap();
            let (q, r) = (q.elements::<f64>().unwrap(), r.elements::<f64>().unwrap());
            assert!(q[..4].iter().any(|element| element.is_nan()));
            assert!(r[..4].iter().any(|element| element.is_nan()));
            assert_eq!(q[4..], [0.0, -1.0, -1.0, 0.0]);
            assert_eq!(r[4..], [-2.0, -4.0, 0.0, -3.0]);
        }
    }

    #[test]
    fn test_qr_interpretation_empty() {
        // A matrix without columns still has a full basis, which is the identity.
        let empty = |rows: usize, columns: usize| Array::matrix(rows, columns, Vec::<f64>::new()).unwrap();
        assert_eq!(empty(2, 0).qr(FactorKind::Reduced), Ok((empty(2, 0), empty(0, 0))));
        let identity = Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(empty(2, 0).qr(FactorKind::Full), Ok((identity, empty(2, 0))));
        for factors in [FactorKind::Reduced, FactorKind::Full] {
            assert_eq!(empty(0, 2).qr(factors), Ok((empty(0, 0), empty(0, 2))));
        }
    }

    #[test]
    fn test_qr_manual_variation() {
        // The constants of the tangents vary like the input, so no transition is inserted.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = ArrayType::new_static(DataType::F64, [2, 2])
            .with_sharding(Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let axis = NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: true };
        let (output_types, program) =
            DomainTracingContext::<EagerContext<Array, ArrayOperation<Array>>>::trace_with_named_axes(
                |input| {
                    let tangent = input.clone();
                    let (_, tangents) = differentiate_at(input).jvp(tangent, |input| input.qr(FactorKind::Reduced))?;
                    Ok(tangents)
                },
                varying_type.clone(),
                vec![("x".to_string(), axis)],
            )
            .unwrap();
        assert_eq!(output_types, (varying_type.clone(), varying_type));
        assert!(program.instructions().iter().all(|instruction| instruction.operation().name() != "parallel_vary"));
    }

    #[test]
    fn test_qr_partial_evaluation() {
        let matrix = Array::matrix(2, 2, vec![0.0, 3.0, 2.0, 4.0]).unwrap();
        let q = Array::matrix(2, 2, vec![0.0, -1.0, -1.0, 0.0]).unwrap();
        let r = Array::matrix(2, 2, vec![-2.0, -4.0, 0.0, -3.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = QrOperation::new(FactorKind::Reduced),
            cases = [
                {
                    inputs = [(@known, matrix.clone())],
                    outputs = [(@known, q.clone()), (@known, r.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = matrix.r#type().into_owned(), replay = matrix.clone()))],
                    outputs = [(@residual, q), (@residual, r)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_qr_batching() {
        // Mapping the last axis interleaves the matrices `[[0, 3], [2, 4]]` and `[[5, 6], [0, -7]]`.
        let array = |shape: &[usize], elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), elements).unwrap()
        };
        check_operation_batching!(
            @exact,
            operation = QrOperation::new(FactorKind::Reduced),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 2), array(&[2, 2, 2], &[0.0, 5.0, 3.0, 6.0, 2.0, 0.0, 4.0, -7.0]))],
                    outputs = [
                        (@mapped(axis = 0), array(&[2, 2, 2], &[0.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 1.0])),
                        (@mapped(axis = 0), array(&[2, 2, 2], &[-2.0, -4.0, 0.0, -3.0, 5.0, 6.0, 0.0, -7.0])),
                    ],
                },
                {
                    inputs = [(@replicated, array(&[2, 2], &[0.0, 3.0, 2.0, 4.0]))],
                    outputs = [
                        (@replicated, array(&[2, 2], &[0.0, -1.0, -1.0, 0.0])),
                        (@replicated, array(&[2, 2], &[-2.0, -4.0, 0.0, -3.0])),
                    ],
                },
            ],
        );
    }

    #[test]
    fn test_qr_differentiation() {
        // The tangent has a component outside the column space of the matrix, which only changes `Q`.
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = QrOperation::new(FactorKind::Reduced),
            cases = [{
                primals = [Array::matrix(3, 2, vec![3.0, -5.4, 4.0, -2.2, 0.0, 4.0]).unwrap()],
                tangents = [Array::matrix(3, 2, vec![-10.6, 17.2, 14.2, -0.4, -19.0, 23.0]).unwrap()],
                primal_outputs = [
                    Array::matrix(3, 2, vec![-0.6, 0.48, -0.8, -0.36, 0.0, -0.8]).unwrap(),
                    Array::matrix(2, 2, vec![-5.0, 5.0, 0.0, -5.0]).unwrap(),
                ],
                tangent_outputs = [
                    Array::matrix(3, 2, vec![2.72, -0.6, -2.04, -0.8, 3.8, 0.0]).unwrap(),
                    Array::matrix(2, 2, vec![-5.0, -5.0, 0.0, -5.0]).unwrap(),
                ],
                jvp = indoc! {"
                    lambda %0:f64[3, 2], %1:f64[3, 2] .
                    let %2:f64[3, 2], %3:f64[2, 2] = qr [factors=reduced] %0
                        %4:f64[3, 2] = triangular_solve [side=right, triangle=upper] %3 %1
                        %5:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %4
                        %6:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %7:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %8:bool[2, 2] = compare [direction=LessThanOrEqual] %7 %6
                        %9:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %10:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %11:bool[2, 2] = compare [direction=GreaterThanOrEqual] %10 %9
                        %12:f64[] = constant [value=0.5]
                        %13:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %12
                        %14:f64[2, 2] = one_like %3
                        %15:f64[2, 2] = select %8 %13 %14
                        %16:f64[2, 2] = zero [type=f64[2, 2]]
                        %17:f64[2, 2] = select %11 %15 %16
                        %18:f64[2, 2] = transpose [permutation=[1, 0]] %5
                        %19:f64[2, 2] = add %5 %18
                        %20:f64[2, 2] = mul %19 %17
                        %21:f64[3, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %20
                        %22:f64[3, 2] = sub %4 %21
                        %23:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %20 %3
                    in (%2, %3, %22, %23)"
                },
            }],
        );
    }

    #[test]
    fn test_qr_differentiation_wide() {
        // The last column does not affect `Q`, so its tangent only changes `R`.
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = QrOperation::new(FactorKind::Full),
            cases = [{
                primals = [Array::matrix(2, 3, vec![3.0, -7.0, -2.0, 4.0, -1.0, -11.0]).unwrap()],
                tangents = [Array::matrix(2, 3, vec![-4.6, -3.4, 5.2, 2.2, -6.2, -1.4]).unwrap()],
                primal_outputs = [
                    Array::matrix(2, 2, vec![-0.6, -0.8, -0.8, 0.6]).unwrap(),
                    Array::matrix(2, 3, vec![-5.0, 5.0, 10.0, 0.0, 5.0, -5.0]).unwrap(),
                ],
                tangent_outputs = [
                    Array::matrix(2, 2, vec![0.8, -0.6, -0.6, -0.8]).unwrap(),
                    Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 0.0, 4.0, 5.0]).unwrap(),
                ],
                jvp = indoc! {"
                    lambda %0:f64[2, 3], %1:f64[2, 3] .
                    let %2:f64[2, 2], %3:f64[2, 3] = qr [factors=full] %0
                        %4:f64[2, 2] = slice [start_indices=[0, 0], limits=[2, 2]] %3
                        %5:f64[2, 2] = slice [start_indices=[0, 0], limits=[2, 2]] %1
                        %6:f64[2, 2] = triangular_solve [side=right, triangle=upper] %4 %5
                        %7:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %6
                        %8:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %9:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %10:bool[2, 2] = compare [direction=LessThanOrEqual] %9 %8
                        %11:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %12:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %13:bool[2, 2] = compare [direction=GreaterThanOrEqual] %12 %11
                        %14:f64[] = constant [value=0.5]
                        %15:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %14
                        %16:f64[2, 2] = one_like %4
                        %17:f64[2, 2] = select %10 %15 %16
                        %18:f64[2, 2] = zero [type=f64[2, 2]]
                        %19:f64[2, 2] = select %13 %17 %18
                        %20:f64[2, 2] = transpose [permutation=[1, 0]] %7
                        %21:f64[2, 2] = add %7 %20
                        %22:f64[2, 2] = mul %21 %19
                        %23:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %22
                        %24:f64[2, 2] = sub %6 %23
                        %25:f64[2, 3] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %22 %3
                        %26:f64[2, 3] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %1
                        %27:f64[2, 3] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %7 %3
                        %28:f64[2, 3] = sub %26 %27
                        %29:i64[2, 3] = iota [type=i64[2, 3], dimension=0]
                        %30:i64[2, 3] = iota [type=i64[2, 3], dimension=1]
                        %31:bool[2, 3] = compare [direction=GreaterThanOrEqual] %30 %29
                        %32:f64[2, 3] = add %25 %28
                        %33:f64[2, 3] = zero [type=f64[2, 3]]
                        %34:f64[2, 3] = select %31 %32 %33
                    in (%2, %3, %24, %34)"
                },
            }],
        );
    }

    #[test]
    fn test_qr_differentiation_full() {
        // The last basis vector of a full `Q` is arbitrary for a tall matrix, so it has no derivative.
        let matrix = Array::matrix(3, 2, vec![0.0, 3.0, 2.0, 4.0, 0.0, 0.0]).unwrap();
        assert!(matches!(
            differentiate_at(matrix.clone()).jvp(matrix, |input| input.qr(FactorKind::Full)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`qr` with full factors is not differentiable for matrices with more rows than columns",
        ));
    }

    #[test]
    fn test_qr_differentiation_sharding() {
        // The tangents keep the placement of the batch axis of the factors.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        for batch_sharding in [ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained] {
            let dimensions = vec![batch_sharding, ShardingDimension::Replicated, ShardingDimension::Replicated];
            let sharded = |shape: [usize; 3]| {
                ArrayType::new_static(DataType::F64, shape)
                    .with_sharding(Sharding::new(mesh.clone(), dimensions.clone()).unwrap())
                    .unwrap()
            };
            let (output_types, _) = EagerContext::<Array, ArrayOperation<Array>>::trace(
                |input| {
                    let tangent = input.clone();
                    Ok(differentiate_at(input).jvp(tangent, |input| input.qr(FactorKind::Reduced))?)
                },
                sharded([2, 2, 3]),
            )
            .unwrap();
            let factor_types = (sharded([2, 2, 2]), sharded([2, 2, 3]));
            assert_eq!(output_types, (factor_types.clone(), factor_types));
        }
    }

    #[test]
    fn test_qr_differentiation_reverse_mode() {
        // The sums of the cubes make the gradient depend on every element of both factors.
        for (rows, columns) in [(4, 2), (3, 3), (2, 4)] {
            check_gradient!(
                |input| {
                    let (q, r) = input.qr(FactorKind::Reduced)?;
                    let q = q.mul(&q)?.mul(&q)?.reduce_sum(&[0, 1, 2], None)?;
                    let r = r.mul(&r)?.mul(&r)?.reduce_sum(&[0, 1, 2], None)?;
                    q.add(&r)
                },
                at = test_matrices(rows, columns),
                step = 1e-5,
                tolerance = 1e-5,
            );
        }
    }

    #[test]
    fn test_qr_differentiation_rematerialization() {
        // A rematerialized body must compute its primal outputs from primal work alone.
        let function = rematerialize(|input: Tracer<TracingContext<Array, ArrayOperation<Array>>>| {
            let (q, r) = input.qr(FactorKind::Reduced)?;
            matrix_product(&q, false, &r.mul(&r)?, false)?.reduce_sum(&[0, 1], None)
        });
        check_gradient!(
            |input| function.call(input),
            at = Array::matrix(3, 2, vec![1.0, 3.0, 2.0, 4.0, -1.0, 2.0]).unwrap(),
            step = 1e-5,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_qr_array_ir() {
        // Array IR values are factored through their array members, both when traced and when concrete.
        let matrix = ArrayIrValue::Array(Array::matrix(2, 2, vec![0.0, 3.0, 2.0, 4.0]).unwrap());
        let q = ArrayIrValue::Array(Array::matrix(2, 2, vec![0.0, -1.0, -1.0, 0.0]).unwrap());
        let r = ArrayIrValue::Array(Array::matrix(2, 2, vec![-2.0, -4.0, 0.0, -3.0]).unwrap());
        assert_eq!(matrix.qr(FactorKind::Reduced), Ok((q.clone(), r.clone())));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |matrix| matrix.qr(FactorKind::Reduced),
            matrix.r#type().into_owned(),
        )
        .unwrap();
        assert_eq!(program.interpret(matrix), Ok((q, r)));
    }
}
