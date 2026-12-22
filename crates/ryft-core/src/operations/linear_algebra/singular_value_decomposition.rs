use std::cmp::Ordering;
use std::fmt::Display;

use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::{
    Array, ArrayBatch, ArrayBatchingPolicy, ArrayExtentBatchingPolicy, ArrayIrType, ArrayType, DataType,
    NumericArrayElement, RealFloatingPointArrayElement,
};
use crate::batching::{BatchableOperation, BatchingContext, BatchingDriver, BatchingError};
use crate::contexts::{Context, Domain};
use crate::differentiation::{DifferentiableType, DifferentiationDual};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{check_count, impl_differentiable_operation};
use crate::operations::Capability;
use crate::operations::arithmetic::{Add, Div, Mul, Sub};
use crate::operations::comparisons::Compare;
use crate::operations::complex::Conjugate;
use crate::operations::constants::fill_like::FillLike;
use crate::operations::constants::iota_like::IotaLike;
use crate::operations::constants::one_like::OneLike;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::operations::dot::Dot;
use crate::operations::manipulation::broadcasting::Broadcast;
use crate::operations::manipulation::transposition::Transpose;
use crate::operations::reductions::Reduce;
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, ProgramError, RegionInterface, TypeError, Typed, Value,
    ValueDomainDispatch,
};

use super::hermitian_eigendecomposition::Rotation;
use super::qr::{FactorKind, householder_factors};
use super::triangle::diagonal_mask;
use super::{conjugate, matrix_product, matrix_type_with_extents, scale_to_unit_magnitude, validate_matrix_type};

/// Canonical operation name for [`SingularValueDecompositionOperation`].
pub const SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME: &str = "singular_value_decomposition";

/// [`Operation`] that computes the singular value decomposition `A = U diag(s) Vᴴ` of a matrix `A`, where `s` holds the
/// non-negative singular values in descending order, and `U` and `V` have orthonormal columns. The last two axes of its
/// input hold the `m` rows and `n` columns of each matrix, and any axes before them are batch axes. The outputs are
/// `U`, `s` and `Vᴴ`, in that order. With `k = min(m, n)`, the shape of `s` is `[..., k]`, and the shapes of `U` and
/// `Vᴴ` are `[..., m, k]` and `[..., k, n]` for [`FactorKind::Reduced`], and `[..., m, m]` and `[..., n, n]` for
/// [`FactorKind::Full`]. An operation without factors outputs only `s`.
///
/// The columns of `U` and `V` are unique only up to a common sign for each singular value. Those of equal singular
/// values can be any matching orthonormal bases of the spaces that they span, and those that belong to a singular value
/// of zero or only complete a full factor are arbitrary. Different backends can return different ones. The errors of
/// the singular values are relative to the largest one, so much smaller ones can lose all of their accuracy.
///
/// The decomposition fails when a matrix has elements that are not finite, or when the iterations of the backend do not
/// converge. That is not an error. The outputs for that matrix are filled with `NaN` and the other matrices of the
/// batch are not affected.
///
/// The input must have a data type of `f32` or `f64` and static extents. The matrix axes must be replicated, while the
/// batch axes may have any placement. Inputs with reduction state are rejected.
///
/// Forward mode differentiation uses `C = Uᴴ dA V`. It computes `ds = diag(C)`, `dU = U (X + Y) + (dA V - U C) / s`
/// and `dVᴴ = (Y - X) Vᴴ + (Uᴴ dA - C Vᴴ) / s`. For `i ≠ j`, the elements of `X` and `Y` in row `i` and column `j` are
/// those of `(C + Cᴴ) / 2` and `(C - Cᴴ) / 2` divided by `sⱼ - sᵢ` and `sⱼ + sᵢ`, respectively. Their diagonals are
/// zero. The last term of `dU` is zero unless `m > n`, and that of `dVᴴ` is zero unless `n > m`. The rule takes the
/// signs of the factors as constant, and it has the following limits:
///
///   - The factors have no derivative when singular values are equal, so their tangents are then generally infinite or
///     `NaN`. The tangents of the singular values remain finite, but those of equal ones depend on the choice of the
///     factors, and only functions that treat equal singular values alike (e.g., their sum) have a meaningful
///     derivative.
///   - A singular value of zero has no derivative, because singular values are never negative. Its tangent is finite
///     but depends on the arbitrary choice of the factors. When `m ≠ n`, the last terms of `dU` and `dVᴴ` divide by
///     zero, so the tangent of the corresponding factor is then generally infinite or `NaN`.
///   - The additional columns of full factors are arbitrary, so matrices with `m ≠ n` are differentiable only with
///     [`FactorKind::Reduced`] or without factors.
///
/// The operation is not linear, so reverse mode differentiation transposes the products of this rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SingularValueDecompositionOperation {
    /// Kind of the factors to compute, or [`None`] to compute only the singular values.
    factors: Option<FactorKind>,
}

impl SingularValueDecompositionOperation {
    /// Creates a new [`SingularValueDecompositionOperation`] that computes the singular values and the provided kind of
    /// `factors`, or only the singular values when `factors` is [`None`].
    #[inline]
    pub fn new(factors: Option<FactorKind>) -> Self {
        Self { factors }
    }

    /// Returns the [`FactorKind`] that this [`SingularValueDecompositionOperation`] computes, or [`None`] if it
    /// computes only the singular values.
    #[inline]
    pub fn factors(&self) -> Option<FactorKind> {
        self.factors
    }

    /// Returns the outputs of this operation for `input`, computed through its capability.
    fn decompose<V: SingularValueDecomposition>(&self, input: &V) -> Result<Vec<V>, ProgramError> {
        match self.factors {
            Some(factors) => {
                let (left, singular_values, right) = input.singular_value_decomposition(factors)?;
                Ok(vec![left, singular_values, right])
            }
            None => Ok(vec![input.singular_values()?]),
        }
    }
}

impl Display for SingularValueDecompositionOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for SingularValueDecompositionOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        let input_type = &input_types[0];
        let (rows, columns) = validate_matrix_type(SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME, input_type)?;
        let order = rows.min(columns);
        let square_type = matrix_type_with_extents(input_type, order, order);
        let (singular_values_type, _) = square_type.without_dimension(square_type.rank() - 1)?;
        let (left_order, right_order) = match self.factors {
            None => return Ok(vec![singular_values_type]),
            Some(FactorKind::Reduced) => (order, order),
            Some(FactorKind::Full) => (rows, columns),
        };
        Ok(vec![
            matrix_type_with_extents(input_type, rows, left_order),
            singular_values_type,
            matrix_type_with_extents(input_type, right_order, columns),
        ])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME)?.bracketed(
            |operation| match self.factors {
                Some(factors) => operation.field("factors", factors),
                None => operation.field("factors", "none"),
            },
        )
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for SingularValueDecompositionOperation
where
    C::Value: SingularValueDecomposition,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 1, ProgramError);
        self.decompose(&inputs[0])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<SingularValueDecompositionOperation>>>
    PartiallyEvaluatableOperation<C> for SingularValueDecompositionOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for SingularValueDecompositionOperation
where
    C::Value: SingularValueDecomposition + Transpose,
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
        let outputs = self.decompose(input.value())?;
        outputs.into_iter().map(|output| Ok(ArrayBatch::new(output, input.batch_axis())?)).collect()
    }
}

impl_differentiable_operation! {
    SingularValueDecompositionOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType>,
        C::Value: Add
            + Broadcast
            + Compare
            + Conjugate
            + Div
            + Dot
            + FillLike
            + IotaLike
            + Mul
            + OneLike
            + Reduce
            + Select
            + SingularValueDecomposition
            + Sub
            + Transpose
            + ZeroLike,
    {
        |operation, context, _driver, inputs| {
            check_count!("input", inputs, 1, ProgramError);
            let MaybeZero::Value(tangent) = inputs[0].tangent() else {
                let outputs = operation.decompose(inputs[0].primal())?;
                return outputs
                    .into_iter()
                    .map(|output| {
                        let tangent_type = output.r#type().tangent()?;
                        Ok(DifferentiationDual::new(output, MaybeZero::Zero(tangent_type))?)
                    })
                    .collect();
            };

            // Type inference accepts only static extents.
            let dimensions = inputs[0].primal().r#type().static_dimensions().unwrap();
            let [.., rows, columns] = dimensions.as_slice() else { unreachable!() };
            let (rows, columns) = (*rows, *columns);
            if operation.factors == Some(FactorKind::Full) && rows != columns {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME}` with full factors is not differentiable for \
                         matrices that are not square",
                    ),
                }
                .into());
            }

            // The tangents of the singular values depend on the factors, so a single decomposition computes all of
            // them. Full factors of square matrices are the same as reduced ones.
            let (left, singular_values, right) =
                inputs[0].primal().singular_value_decomposition(FactorKind::Reduced)?;
            let left_primal = context.primal_to_tangent(left.clone())?;
            let right_primal = context.primal_to_tangent(right.clone())?;
            let row_axis = dimensions.len() - 2;
            let column_axis = row_axis + 1;

            // Differentiating `A = U diag(s) Vᴴ` and multiplying by `Uᴴ` and `V` gives `C = diag(ds) + P diag(s) -
            // diag(s) Q`, where `C = Uᴴ dA V`, `P = Uᴴ dU` and `Q = Vᴴ dV`. The latter two are skew-Hermitian because
            // the columns of the factors remain orthonormal, so their diagonals are zero and that of `C` is `ds`.
            let left_adjoint = conjugate(&left_primal)?;
            let right_product = matrix_product(tangent, false, &conjugate(&right_primal)?, true)?;
            let singular_values_tangent = left_adjoint.mul(&right_product)?.reduce_sum(&[row_axis], None)?;
            if operation.factors.is_none() {
                return Ok(vec![DifferentiationDual::new(
                    singular_values,
                    MaybeZero::Value(singular_values_tangent),
                )?]);
            }

            // The other elements of `C + Cᴴ` and `C - Cᴴ` are those of `P + Q` and `P - Q` multiplied by the
            // differences and the sums of singular values. Replacing the diagonals of the divisors before the division
            // keeps higher-order derivatives finite.
            let projection = matrix_product(&left_adjoint, true, &right_product, false)?;
            let projection_type = projection.r#type().into_owned();
            let output_axes = (0..row_axis).chain([column_axis]).collect::<Vec<_>>();
            let singular_values_primal = context.primal_to_tangent(singular_values.clone())?;
            let column_values = singular_values_primal.broadcast(projection_type, &output_axes)?;
            let row_values = column_values.matrix_transpose()?;
            let diagonal = diagonal_mask(&column_values)?;
            let one = column_values.one_like()?;
            let half = column_values.fill_like(0.5)?;
            let difference_weights = half.div(&diagonal.select(&one, &column_values.sub(&row_values)?)?)?;
            let difference_weights = diagonal.select(&column_values.zero_like()?, &difference_weights)?;
            let sum_weights = half.div(&diagonal.select(&one, &column_values.add(&row_values)?)?)?;
            let projection_adjoint = conjugate(&projection.matrix_transpose()?)?;
            let symmetric = projection.add(&projection_adjoint)?.mul(&difference_weights)?;
            let skew_symmetric = projection.sub(&projection_adjoint)?.mul(&sum_weights)?;
            let mut left_tangent = matrix_product(&left_primal, false, &symmetric.add(&skew_symmetric)?, false)?;
            let mut right_tangent = matrix_product(&skew_symmetric.sub(&symmetric)?, false, &right_primal, false)?;

            // The longer factor of a rectangular matrix also changes in directions that its columns do not span.
            if rows > columns {
                let direct = right_product.sub(&matrix_product(&left_primal, false, &projection, false)?)?;
                let divisors = singular_values_primal.broadcast(direct.r#type().into_owned(), &output_axes)?;
                left_tangent = left_tangent.add(&direct.div(&divisors)?)?;
            } else if rows < columns {
                let direct = matrix_product(&left_adjoint, true, tangent, false)?;
                let direct = direct.sub(&matrix_product(&projection, false, &right_primal, false)?)?;
                let output_axes = (0..=row_axis).collect::<Vec<_>>();
                let divisors = singular_values_primal.broadcast(direct.r#type().into_owned(), &output_axes)?;
                right_tangent = right_tangent.add(&direct.div(&divisors)?)?;
            }

            Ok(vec![
                DifferentiationDual::new(left, MaybeZero::Value(left_tangent))?,
                DifferentiationDual::new(singular_values, MaybeZero::Value(singular_values_tangent))?,
                DifferentiationDual::new(right, MaybeZero::Value(right_tangent))?,
            ])
        }
    },
    transpose = @non_linear,
}

/// Represents the ability to compute the singular value decomposition `A = U diag(s) Vᴴ` of matrices with any shape,
/// where `s` holds the non-negative singular values in descending order, and `U` and `V` have orthonormal columns. JAX
/// and NumPy call these functions [`svd`](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.svd.html) and
/// [`svdvals`](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.svdvals.html). Concrete [`Array`]s compute
/// the decomposition immediately, while context-carrying values bind a [`SingularValueDecompositionOperation`]. Refer
/// to the documentation of [`SingularValueDecompositionOperation`] for the input requirements, the result for matrices
/// whose decomposition fails, the choice of the factors and the transform rules.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{
/// #     Array, Broadcast, Dot, DotDimensionNumbers, FactorKind, Mul, ProgramError, SingularValueDecomposition,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(3, 2, vec![0.0, 2.0, 3.0, 0.0, 0.0, 0.0])?;
/// let (u, s, vh) = matrix.singular_value_decomposition(FactorKind::Reduced)?;
/// assert_eq!(s, Array::vector(vec![3.0, 2.0])?);
/// assert_eq!(matrix.singular_values()?, s);
///
/// // Scaling the columns of `U` by the singular values and multiplying by `Vᴴ` reconstructs the matrix.
/// let product = u.mul(&s.broadcast_to([3, 2])?)?.dot(&vh, &DotDimensionNumbers::matmul())?;
/// assert_eq!(product, matrix);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait SingularValueDecomposition<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the factor `U`, the singular values and the factor `Vᴴ` of each matrix, in that order. The last factor
    /// is the conjugate transpose of `V`, so its rows are the right singular vectors.
    ///
    /// # Parameters
    ///
    ///   - `factors`: [`FactorKind`] that determines the shapes of `U` and `Vᴴ`. The two kinds differ only for matrices
    ///     that are not square.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `self` violates the requirements documented on
    /// [`SingularValueDecompositionOperation`], or if the context of `self` fails to bind the decomposition.
    /// A matrix whose decomposition fails is not an error.
    fn singular_value_decomposition(&self, factors: FactorKind) -> Result<(Self, Self, Self), ProgramError>;

    /// Returns the singular values that [`Self::singular_value_decomposition`] returns, without the factors, which
    /// takes less work.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::singular_value_decomposition`].
    fn singular_values(&self) -> Result<Self, ProgramError>;
}

impl SingularValueDecomposition for Array {
    fn singular_value_decomposition(&self, factors: FactorKind) -> Result<(Self, Self, Self), ProgramError> {
        let mut outputs = self.singular_value_decomposition_outputs(Some(factors))?;
        let right = outputs.remove(2);
        let singular_values = outputs.remove(1);
        let left = outputs.remove(0);
        Ok((left, singular_values, right))
    }

    #[inline]
    fn singular_values(&self) -> Result<Self, ProgramError> {
        Ok(self.singular_value_decomposition_outputs(None)?.remove(0))
    }
}

impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Operation: From<SingularValueDecompositionOperation>>,
        >,
> SingularValueDecomposition<ArrayType> for V
{
    fn singular_value_decomposition(&self, factors: FactorKind) -> Result<(Self, Self, Self), ProgramError> {
        let operation = SingularValueDecompositionOperation::new(Some(factors));
        let mut outputs = self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 3, ProgramError);
        let right = outputs.remove(2);
        let singular_values = outputs.remove(1);
        let left = outputs.remove(0);
        Ok((left, singular_values, right))
    }

    fn singular_values(&self) -> Result<Self, ProgramError> {
        let operation = SingularValueDecompositionOperation::new(None);
        let mut outputs = self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl Array {
    /// Returns the outputs of a [`SingularValueDecompositionOperation`] with the provided kind of `factors` for this
    /// array, after validating that this array is a valid input.
    fn singular_value_decomposition_outputs(&self, factors: Option<FactorKind>) -> Result<Vec<Self>, ProgramError> {
        let input_type = self.r#type().into_owned();
        let output_types = SingularValueDecompositionOperation::new(factors).infer_output_types(&[input_type], &[])?;

        // Type inference accepts only these two data types.
        match output_types[0].data_type() {
            DataType::F32 => self.singular_value_decomposition_elements(factors, output_types, f32::EPSILON),
            _ => self.singular_value_decomposition_elements(factors, output_types, f64::EPSILON),
        }
    }

    /// Computes the singular value decomposition of each matrix of this array with one-sided Jacobi rotations. This
    /// array must have the element type `T`, whose machine epsilon is `epsilon`, and must be a valid input of a
    /// [`SingularValueDecompositionOperation`] with the provided kind of `factors`, whose output types are
    /// `output_types`.
    fn singular_value_decomposition_elements<
        T: RealFloatingPointArrayElement + NumericArrayElement<Magnitude = T> + PartialOrd,
    >(
        &self,
        factors: Option<FactorKind>,
        output_types: Vec<ArrayType>,
        epsilon: T,
    ) -> Result<Vec<Self>, ProgramError> {
        let input_shape = self.r#type().static_shape().unwrap();
        let [batch_dimensions @ .., rows, columns] = input_shape.dimensions() else { unreachable!() };
        let (rows, columns) = (*rows, *columns);
        let (zero, one, not_a_number) = (T::zero()?, T::one()?, T::from_real(f64::NAN)?);
        let elements = self.elements::<T>()?;

        // Matrices whose decomposition fails keep these elements.
        let mut outputs = output_types
            .iter()
            .map(|output_type| Ok(vec![not_a_number; Self::element_count(output_type)?]))
            .collect::<Result<Vec<_>, ProgramError>>()?;

        // The rotations act on the columns of the tall matrix `B`, which is `A` itself or, when `A` is wide, its
        // transpose. The factors of `B` are the transposes of those of its transpose, in the opposite order.
        let is_wide = columns > rows;
        let (length, order) = (rows.max(columns), rows.min(columns));
        let width = if factors.is_some() { length + order } else { length };

        for batch in 0..batch_dimensions.iter().product() {
            let mut matrix = elements[(batch * rows * columns)..((batch + 1) * rows * columns)].to_vec();
            let Some(scale) = scale_to_unit_magnitude(&mut matrix)? else { continue };
            let matrix = if is_wide { matrix } else { transpose(&matrix, columns) };

            // Each vector holds a column of `B`, followed by the same column of an identity matrix when the factors are
            // needed. The rotations then turn the identity matrix into the right factor of `B`.
            let mut vectors = Vec::with_capacity(order * width);
            for (index, column) in matrix.chunks_exact(length.max(1)).enumerate() {
                vectors.extend_from_slice(column);
                vectors.extend((length..width).map(|offset| if offset - length == index { one } else { zero }));
            }
            if !orthogonalize(&mut vectors, width, length, epsilon)? {
                continue;
            }

            // The norms are finite here, so every pair of them is comparable.
            let mut triplets = Vec::with_capacity(order);
            for vector in vectors.chunks_exact(width.max(1)) {
                let (column, right) = vector.split_at(length);
                triplets.push((inner_product(column, column)?.sqrt()?, column, right));
            }
            triplets.sort_by(|lhs, rhs| rhs.0.partial_cmp(&lhs.0).unwrap_or(Ordering::Equal));
            let singular_values = triplets.iter().map(|(norm, _, _)| norm.mul(scale)).collect::<Result<Vec<_>, _>>()?;

            let matrix_outputs = match factors {
                None => vec![singular_values],
                Some(factors) => {
                    // Columns with a negligible norm were not rotated and need not be orthogonal to the others.
                    // They become zero here, and the QR decomposition replaces them with columns that are.
                    let largest_norm = triplets.first().map_or(zero, |(norm, _, _)| *norm);
                    let negligible_norm = largest_norm.mul(epsilon)?;
                    let mut normalized = Vec::with_capacity(order * length);
                    for (norm, column, _) in &triplets {
                        for element in *column {
                            normalized.push(if *norm > negligible_norm { element.div(*norm)? } else { zero });
                        }
                    }

                    // The QR decomposition also adds the columns that a full factor needs. It leaves the other columns
                    // unchanged up to their signs, which are those of the diagonal of its second factor.
                    let left_order = if factors == FactorKind::Full { length } else { order };
                    let (mut left, signs) =
                        householder_factors(transpose(&normalized, length), length, order, left_order)?;
                    for row in left.chunks_exact_mut(left_order.max(1)) {
                        for (column, element) in row[..order].iter_mut().enumerate() {
                            if signs[column * (order + 1)] < zero {
                                *element = zero.sub(*element)?;
                            }
                        }
                    }

                    let right = triplets.iter().flat_map(|(_, _, right)| right.iter().copied()).collect::<Vec<_>>();
                    if is_wide {
                        vec![transpose(&right, order), singular_values, transpose(&left, left_order)]
                    } else {
                        vec![left, singular_values, right]
                    }
                }
            };
            for (output, elements) in outputs.iter_mut().zip(matrix_outputs) {
                output[(batch * elements.len())..((batch + 1) * elements.len())].copy_from_slice(&elements);
            }
        }

        output_types
            .into_iter()
            .zip(outputs)
            .map(|(output_type, elements)| Self::from_elements(output_type, &elements))
            .collect()
    }
}

/// Makes vectors orthogonal to each other with one-sided Jacobi rotations and returns whether they converged. Each
/// rotation replaces two vectors with orthogonal linear combinations of them. This works on the vectors themselves,
/// because forming the matrix of their inner products would square its condition number and lose the accuracy of small
/// singular values.
///
/// # Parameters
///
///   - `vectors`: Rows that start with the vectors, whose elements must be finite and whose largest magnitude
///     must be one or zero. The rotations also act on any elements after the vectors.
///   - `width`: Number of elements of each row, which is at least `length`.
///   - `length`: Number of elements of each vector.
///   - `epsilon`: Machine epsilon of `T`.
fn orthogonalize<T: RealFloatingPointArrayElement + PartialOrd>(
    vectors: &mut [T],
    width: usize,
    length: usize,
    epsilon: T,
) -> Result<bool, ProgramError> {
    /// Maximum number of times that every pair of vectors is rotated. Matrices with hundreds of columns usually need 10
    /// to 20, and up to about 55 when their singular values spread evenly over many orders of magnitude.
    const MAXIMUM_SWEEP_COUNT: usize = 200;

    // The rounding error of the cosine of the angle between two vectors grows with their length. Vectors whose norm
    // is below the rounding error of the largest one are negligible and are never rotated.
    let count = vectors.len() / width.max(1);
    let tolerance = T::from_real(length as f64)?.sqrt()?.mul(epsilon)?;
    let mut negligible_square = T::zero()?;
    for vector in vectors.chunks_exact(width.max(1)) {
        let square = inner_product(&vector[..length], &vector[..length])?.mul(epsilon.mul(epsilon)?)?;
        if square > negligible_square {
            negligible_square = square;
        }
    }

    for _ in 0..MAXIMUM_SWEEP_COUNT {
        let mut has_converged = true;
        for first in 0..count {
            for second in (first + 1)..count {
                let first_vector = &vectors[(first * width)..(first * width + length)];
                let second_vector = &vectors[(second * width)..(second * width + length)];
                let first_square = inner_product(first_vector, first_vector)?;
                let second_square = inner_product(second_vector, second_vector)?;
                let product = inner_product(first_vector, second_vector)?;
                let bound = first_square.sqrt()?.mul(second_square.sqrt()?)?.mul(tolerance)?;
                let is_orthogonal = product <= bound && T::zero()?.sub(product)? <= bound;
                if is_orthogonal || first_square <= negligible_square || second_square <= negligible_square {
                    continue;
                }

                // The rotation diagonalizes the matrix of the inner products of the two vectors.
                has_converged = false;
                let (rotation, _) = Rotation::new(first_square, second_square, product)?;
                rotation.apply(vectors, (0..width).map(|index| (first * width + index, second * width + index)))?;
            }
        }

        if has_converged {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Returns the inner product of two real vectors with the same length.
fn inner_product<T: NumericArrayElement>(lhs: &[T], rhs: &[T]) -> Result<T, ProgramError> {
    let mut sum = T::zero()?;
    for (lhs, rhs) in lhs.iter().zip(rhs) {
        sum = sum.add(lhs.mul(*rhs)?)?;
    }
    Ok(sum)
}

/// Returns the rows of the transpose of the matrix with the provided number of `columns` whose rows are `elements`.
fn transpose<T: Copy>(elements: &[T], columns: usize) -> Vec<T> {
    (0..columns).flat_map(|column| elements.iter().skip(column).step_by(columns).copied()).collect()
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
    use crate::operations::linear_algebra::tests::{assert_close, assert_orthonormal_columns};
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::operations::manipulation::slicing::Slice;
    use crate::tracing::{DomainTracingContext, Trace, Tracer, TracingContext};

    use super::*;

    /// Returns two `f64` matrices whose elements have no structure.
    fn test_matrices(rows: usize, columns: usize) -> Array {
        let elements = (1..=(2 * rows * columns)).map(|index| ((index * index) as f64).sin()).collect::<Vec<_>>();
        Array::from_elements(ArrayType::new_static(DataType::F64, [2, rows, columns]), &elements).unwrap()
    }

    /// Returns the matrix `U diag(s) Vᴴ`, which uses only the columns of `left` and the rows of `right` that belong to
    /// singular values.
    fn reconstruct(left: &Array, singular_values: &Array, right: &Array) -> Array {
        let rank = left.r#type().rank();
        let order = singular_values.r#type().static_dimensions().unwrap().pop().unwrap();
        let left = left.slice_axis(-1, 0, order, 1).unwrap();
        let right = right.slice_axis(-2, 0, order, 1).unwrap();
        let output_axes = (0..(rank - 2)).chain([rank - 1]).collect::<Vec<_>>();
        let columns = singular_values.broadcast(left.r#type().into_owned(), &output_axes).unwrap();
        matrix_product(&left.mul(&columns).unwrap(), false, &right, false).unwrap()
    }

    /// Returns the singular values of `matrix`, after asserting that they are descending, non-negative and equal up to
    /// `tolerance` times `scale` for every kind of factors, that the factors are orthonormal up to `tolerance`, and
    /// that they reconstruct `matrix` up to `tolerance` times `scale`.
    fn check_decomposition(matrix: &Array, scale: f64, tolerance: f64) -> Array {
        let singular_values = matrix.singular_values().unwrap();
        let order = singular_values.r#type().static_dimensions().unwrap().pop().unwrap();
        let elements = singular_values.convert_element_type(DataType::F64).unwrap().elements::<f64>().unwrap();
        assert!(elements.iter().all(|element| *element >= 0.0), "{singular_values:?}");
        assert!(elements.chunks_exact(order).all(|values| values.is_sorted_by(|lhs, rhs| lhs >= rhs)));

        for factors in [FactorKind::Reduced, FactorKind::Full] {
            let (left, values, right) = matrix.singular_value_decomposition(factors).unwrap();
            assert_close(&values, &singular_values, tolerance * scale);
            assert_close(&reconstruct(&left, &values, &right), matrix, tolerance * scale);
            assert_orthonormal_columns(&left, tolerance);
            assert_orthonormal_columns(&right.matrix_transpose().unwrap(), tolerance);
        }
        singular_values
    }

    #[test]
    fn test_singular_value_decomposition() {
        let operation = SingularValueDecompositionOperation::new(Some(FactorKind::Full));
        assert_eq!(operation.name(), SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME);
        assert_eq!(operation.factors(), Some(FactorKind::Full));
        assert_eq!(operation.to_string(), "singular_value_decomposition [factors=full]");

        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| {
                let (left, _, right) = input.singular_value_decomposition(FactorKind::Reduced)?;
                Ok((left, input.singular_values()?, right))
            },
            ArrayType::new_static(DataType::F64, [3, 2]),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3, 2] .
                let %1:f64[3, 2], %2:f64[2], %3:f64[2, 2] = singular_value_decomposition [factors=reduced] %0
                    %4:f64[2] = singular_value_decomposition [factors=none] %0
                in (%1, %4, %3)"
            },
        );
    }

    #[test]
    fn test_singular_value_decomposition_operation_serialization() {
        for factors in [None, Some(FactorKind::Reduced), Some(FactorKind::Full)] {
            let operation = SingularValueDecompositionOperation::new(factors);
            let encoded = serde_json::to_value(operation).unwrap();
            assert_eq!(serde_json::from_value::<SingularValueDecompositionOperation>(encoded).unwrap(), operation);
        }
        assert!(
            serde_json::from_str::<SingularValueDecompositionOperation>(r#"{"factors":"Full","extra":0}"#).is_err(),
        );
    }

    #[test]
    fn test_singular_value_decomposition_type_inference() {
        let array_type = |shape: &[usize]| ArrayType::new_static(DataType::F64, shape.to_vec());
        check_operation_type_inference!(
            operation = SingularValueDecompositionOperation::new(Some(FactorKind::Reduced)),
            cases = [
                {
                    type = ArrayType,
                    input_types = [array_type(&[4, 3, 2])],
                    output_types = [array_type(&[4, 3, 2]), array_type(&[4, 2]), array_type(&[4, 2, 2])],
                },
                {
                    input_types = [array_type(&[2, 3])],
                    output_types = [array_type(&[2, 2]), array_type(&[2]), array_type(&[2, 3])],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [ArrayType::new_static(DataType::C64, [3, 2])],
                    error = "`singular_value_decomposition` supports only `f32` and `f64` inputs but got `c64`",
                },
            ],
        );
        check_operation_type_inference!(
            operation = SingularValueDecompositionOperation::new(Some(FactorKind::Full)),
            cases = [
                {
                    type = ArrayType,
                    input_types = [array_type(&[4, 3, 2])],
                    output_types = [array_type(&[4, 3, 3]), array_type(&[4, 2]), array_type(&[4, 2, 2])],
                },
                {
                    input_types = [array_type(&[2, 3])],
                    output_types = [array_type(&[2, 2]), array_type(&[2]), array_type(&[3, 3])],
                },
                {
                    input_types = [array_type(&[2, 0])],
                    output_types = [array_type(&[2, 2]), array_type(&[0]), array_type(&[0, 0])],
                },
            ],
        );
        check_operation_type_inference!(
            operation = SingularValueDecompositionOperation::new(None),
            cases = [{
                type = ArrayType,
                input_types = [ArrayType::new_static(DataType::F32, [4, 2, 3])],
                output_types = [ArrayType::new_static(DataType::F32, [4, 2])],
            }],
        );
    }

    #[test]
    fn test_singular_value_decomposition_type_inference_sharding() {
        // Every output keeps the placement of the batch axes.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |axis: usize, shape: &[usize]| {
            let mut dimensions = vec![ShardingDimension::Replicated; shape.len()];
            dimensions[axis] = ShardingDimension::sharded(["x"]);
            ArrayType::new_static(DataType::F64, shape.to_vec())
                .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                .unwrap()
        };
        let row_sharded = sharded(1, &[2, 4, 3]);
        let error = format!(
            "`singular_value_decomposition` requires replicated matrix axes but got an input of type `{row_sharded}`",
        );
        check_operation_type_inference!(
            operation = SingularValueDecompositionOperation::new(Some(FactorKind::Reduced)),
            cases = [
                {
                    input_types = [sharded(0, &[2, 4, 3])],
                    output_types = [sharded(0, &[2, 4, 3]), sharded(0, &[2, 3]), sharded(0, &[2, 3, 3])],
                },
                {
                    input_types = [row_sharded],
                    error = error.as_str(),
                },
            ],
        );
    }

    #[test]
    fn test_singular_value_decomposition_interpretation() {
        // The singular values are the square roots of the eigenvalues 25 and 9 of `A Aᵀ = [[17, 8], [8, 17]]`.
        let matrix = Array::matrix(2, 3, vec![3.0, 2.0, 2.0, 2.0, 3.0, -2.0]).unwrap();
        for matrix in [matrix.matrix_transpose().unwrap(), matrix] {
            for (data_type, tolerance) in [(DataType::F32, 2e-6), (DataType::F64, 1e-14)] {
                let convert = |array: &Array| array.convert_element_type(data_type).unwrap();
                let singular_values = check_decomposition(&convert(&matrix), 1.0, tolerance);
                assert_close(&singular_values, &convert(&Array::vector(vec![5.0, 3.0]).unwrap()), tolerance);
            }
        }

        for (rows, columns) in [(1, 1), (5, 1), (1, 5), (6, 3), (3, 6), (4, 4), (30, 24)] {
            let matrices = test_matrices(rows, columns);
            check_decomposition(&matrices, 1.0, 1e-13);
            check_decomposition(&matrices.convert_element_type(DataType::F32).unwrap(), 1.0, 2e-5);
        }
    }

    #[test]
    fn test_singular_value_decomposition_interpretation_rank_deficient() {
        // The factors of the zero matrix consist of columns of the identity.
        let zeros = Array::matrix(3, 2, vec![0.0; 6]).unwrap();
        assert_eq!(
            zeros.singular_value_decomposition(FactorKind::Reduced),
            Ok((
                Array::matrix(3, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
                Array::vector(vec![0.0, 0.0]).unwrap(),
                Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
            )),
        );

        // The product of matrices with an inner extent of 3 has rank 3.
        for (rows, columns) in [(7, 5), (5, 7)] {
            let matrices = matrix_product(&test_matrices(rows, 3), false, &test_matrices(3, columns), false).unwrap();
            let singular_values = check_decomposition(&matrices, 1.0, 1e-13).elements::<f64>().unwrap();
            for singular_values in singular_values.chunks_exact(5) {
                assert!(singular_values[2] > 1e-3 && singular_values[3] < 1e-14, "{singular_values:?}");
            }
        }
    }

    #[test]
    fn test_singular_value_decomposition_interpretation_clustered_singular_values() {
        // The singular values are one up to a perturbation of `1e-9` relative to the identity.
        let order = 20;
        let perturbation = test_matrices(order, order).slice_axis(0, 0, 1, 1).unwrap().elements::<f64>().unwrap();
        let elements = perturbation.iter().enumerate().map(|(index, element)| {
            let diagonal = if index % (order + 1) == 0 { 1.0 } else { 0.0 };
            diagonal + 1e-9 * element
        });
        let matrix = Array::matrix(order, order, elements.collect::<Vec<_>>()).unwrap();
        let singular_values = check_decomposition(&matrix, 1.0, 1e-13);
        assert_close(&singular_values, &singular_values.one_like().unwrap(), 1e-7);
    }

    #[test]
    fn test_singular_value_decomposition_interpretation_varying_magnitudes() {
        // The rotations preserve the accuracy of small singular values when only the scales of the columns differ, as
        // long as no column is negligible. The product of the singular values is the magnitude `4e-12` of the
        // determinant, and the largest one is 5.
        let matrix = Array::matrix(2, 2, vec![3.0, 1e-12, 4.0, 0.0]).unwrap();
        let singular_values = check_decomposition(&matrix, 5.0, 1e-14).elements::<f64>().unwrap();
        assert!((singular_values[1] / 8e-13 - 1.0).abs() < 1e-14, "{singular_values:?}");

        // The magnitudes of these elements span about 300 orders of magnitude, in no particular order.
        let (rows, columns) = (60, 50);
        let scale = |index: usize| 10f64.powf(-150.0 * ((index * index + 1) as f64).sin().abs());
        let elements = (0..(rows * columns))
            .map(|index| ((index * index + 1) as f64).sin() * scale(index / columns) * scale(index % columns))
            .collect::<Vec<_>>();
        check_decomposition(&Array::matrix(rows, columns, elements).unwrap(), 1.0, 1e-13);
    }

    #[test]
    fn test_singular_value_decomposition_interpretation_extreme_magnitudes() {
        // The squares of these elements overflow or underflow.
        let matrix = Array::matrix(2, 3, vec![3.0, 2.0, 2.0, 2.0, 3.0, -2.0]).unwrap();
        for scale in [1e-300, 1e300] {
            let scaled = matrix.mul(&matrix.fill_like(scale).unwrap()).unwrap();
            let singular_values = check_decomposition(&scaled, scale, 1e-14);
            assert_close(&singular_values, &Array::vector(vec![5.0 * scale, 3.0 * scale]).unwrap(), 1e-14 * scale);
        }

        // The smallest magnitude that `f64` represents has no reciprocal.
        check_decomposition(&Array::matrix(2, 2, vec![5e-324; 4]).unwrap(), 5e-324, 1.0);
    }

    #[test]
    fn test_singular_value_decomposition_interpretation_not_finite() {
        // Every output for the first matrix is `NaN`, while the other matrix is not affected.
        for element in [f64::NAN, f64::INFINITY] {
            let matrices = Array::from_elements(
                ArrayType::new_static(DataType::F64, [2, 3, 2]),
                &[1.0, 0.0, 0.0, element, 0.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            )
            .unwrap();
            for factors in [FactorKind::Reduced, FactorKind::Full] {
                let (left, singular_values, right) = matrices.singular_value_decomposition(factors).unwrap();
                assert_eq!(singular_values.slice_axis(0, 1, 2, 1).unwrap().elements::<f64>(), Ok(vec![3.0, 2.0]));
                for output in [&left, &singular_values, &right] {
                    let elements = output.elements::<f64>().unwrap();
                    let (failed, succeeded) = elements.split_at(elements.len() / 2);
                    assert!(failed.iter().all(|element| element.is_nan()));
                    assert!(succeeded.iter().all(|element| element.is_finite()));
                }
            }
        }
    }

    #[test]
    fn test_singular_value_decomposition_interpretation_empty() {
        let array = |shape: &[usize], elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), elements).unwrap()
        };
        assert_eq!(array(&[2, 0], &[]).singular_values(), Ok(array(&[0], &[])));
        assert_eq!(
            array(&[2, 0], &[]).singular_value_decomposition(FactorKind::Reduced),
            Ok((array(&[2, 0], &[]), array(&[0], &[]), array(&[0, 0], &[]))),
        );

        // Full factors of matrices without elements are identities.
        let identity = array(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            array(&[2, 0], &[]).singular_value_decomposition(FactorKind::Full),
            Ok((identity.clone(), array(&[0], &[]), array(&[0, 0], &[]))),
        );
        assert_eq!(
            array(&[0, 2], &[]).singular_value_decomposition(FactorKind::Full),
            Ok((array(&[0, 0], &[]), array(&[0], &[]), identity)),
        );
        assert_eq!(
            array(&[0, 2, 1], &[]).singular_value_decomposition(FactorKind::Full),
            Ok((array(&[0, 2, 2], &[]), array(&[0, 1], &[]), array(&[0, 1, 1], &[]))),
        );
    }

    #[test]
    fn test_singular_value_decomposition_manual_variation() {
        // The constants of the tangents vary like the input, so no transition is inserted.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = |shape: &[usize]| {
            ArrayType::new_static(DataType::F64, shape.to_vec())
                .with_sharding(Sharding::replicated(mesh.clone(), shape.len()).with_varying_manual_axes(["x"]).unwrap())
                .unwrap()
        };
        let axis = NamedAxis::Mesh { mesh: mesh.clone(), axis: 0, size: 2, checks_manual_variation: true };
        let (output_types, program) =
            DomainTracingContext::<EagerContext<Array, ArrayOperation<Array>>>::trace_with_named_axes(
                |input| {
                    let tangent = input.clone();
                    let (_, tangents) = differentiate_at(input)
                        .jvp(tangent, |input| input.singular_value_decomposition(FactorKind::Reduced))?;
                    Ok(tangents)
                },
                varying_type(&[3, 2]),
                vec![("x".to_string(), axis)],
            )
            .unwrap();
        assert_eq!(output_types, (varying_type(&[3, 2]), varying_type(&[2]), varying_type(&[2, 2])));
        assert!(program.instructions().iter().all(|instruction| instruction.operation().name() != "parallel_vary"));
    }

    #[test]
    fn test_singular_value_decomposition_partial_evaluation() {
        let matrix = Array::matrix(2, 2, vec![0.0, 2.0, 3.0, 0.0]).unwrap();
        let swap = Array::matrix(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        let singular_values = Array::vector(vec![3.0, 2.0]).unwrap();
        let identity = Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = SingularValueDecompositionOperation::new(Some(FactorKind::Reduced)),
            cases = [
                {
                    inputs = [(@known, matrix.clone())],
                    outputs = [
                        (@known, swap.clone()),
                        (@known, singular_values.clone()),
                        (@known, identity.clone()),
                    ],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = matrix.r#type().into_owned(), replay = matrix.clone()))],
                    outputs = [(@residual, swap), (@residual, singular_values), (@residual, identity)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_singular_value_decomposition_batching() {
        // Mapping the last axis interleaves the matrices `[[0, 2], [3, 0]]` and `[[4, 0], [0, 1]]`.
        let array = |shape: &[usize], elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), elements).unwrap()
        };
        let matrices = array(&[2, 2, 2], &[0.0, 4.0, 2.0, 0.0, 3.0, 0.0, 0.0, 1.0]);
        let singular_values = array(&[2, 2], &[3.0, 2.0, 4.0, 1.0]);
        check_operation_batching!(
            @exact,
            operation = SingularValueDecompositionOperation::new(Some(FactorKind::Reduced)),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 2), matrices.clone())],
                    outputs = [
                        (@mapped(axis = 0), array(&[2, 2, 2], &[0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])),
                        (@mapped(axis = 0), singular_values.clone()),
                        (@mapped(axis = 0), array(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])),
                    ],
                },
                {
                    inputs = [(@replicated, array(&[2, 2], &[0.0, 2.0, 3.0, 0.0]))],
                    outputs = [
                        (@replicated, array(&[2, 2], &[0.0, 1.0, 1.0, 0.0])),
                        (@replicated, array(&[2], &[3.0, 2.0])),
                        (@replicated, array(&[2, 2], &[1.0, 0.0, 0.0, 1.0])),
                    ],
                },
            ],
        );
        check_operation_batching!(
            @exact,
            operation = SingularValueDecompositionOperation::new(None),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 2), matrices)],
                outputs = [(@mapped(axis = 0), singular_values)],
            }],
        );
    }

    #[test]
    fn test_singular_value_decomposition_differentiation() {
        // The factors of the matrix consist of unit vectors, with `Uᴴ dA V = [[1, 3], [5, 4]]`. The elements outside
        // its diagonal determine the rotations `Uᴴ dU` and `Vᴴ dV`, and the last row of `dA` divided by the singular
        // values is the last row of `dU`.
        let matrix = Array::matrix(3, 2, vec![0.0, 1.0, 3.0, 0.0, 0.0, 0.0]).unwrap();
        let tangent = Array::matrix(3, 2, vec![5.0, 4.0, 1.0, 3.0, 6.0, 7.0]).unwrap();
        check_operation_differentiation!(
            @approx(step = 1e-5, epsilon = 1e-6),
            operation = SingularValueDecompositionOperation::new(Some(FactorKind::Reduced)),
            cases = [{
                primals = [matrix.clone()],
                tangents = [tangent.clone()],
                primal_outputs = [
                    Array::matrix(3, 2, vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
                    Array::vector(vec![3.0, 1.0]).unwrap(),
                    Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
                ],
                tangent_outputs = [
                    Array::matrix(3, 2, vec![2.25, 0.0, 0.0, -2.25, 2.0, 7.0]).unwrap(),
                    Array::vector(vec![1.0, 4.0]).unwrap(),
                    Array::matrix(2, 2, vec![0.0, 1.75, -1.75, 0.0]).unwrap(),
                ],
                jvp = indoc! {"
                    lambda %0:f64[3, 2], %1:f64[3, 2] .
                    let %2:f64[3, 2], %3:f64[2], %4:f64[2, 2] = singular_value_decomposition [factors=reduced] %0
                        %5:f64[3, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                        ] %1 %4
                        %6:f64[3, 2] = mul %2 %5
                        %7:f64[2] = reduce [kind=sum, axes=[0]] %6
                        %8:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %5
                        %9:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[1]] %3
                        %10:f64[2, 2] = transpose [permutation=[1, 0]] %9
                        %11:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %12:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %13:bool[2, 2] = compare [direction=Equal] %12 %11
                        %14:f64[2, 2] = one_like %9
                        %15:f64[] = constant [value=0.5]
                        %16:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %15
                        %17:f64[2, 2] = sub %9 %10
                        %18:f64[2, 2] = select %13 %14 %17
                        %19:f64[2, 2] = div %16 %18
                        %20:f64[2, 2] = zero [type=f64[2, 2]]
                        %21:f64[2, 2] = select %13 %20 %19
                        %22:f64[2, 2] = add %9 %10
                        %23:f64[2, 2] = select %13 %14 %22
                        %24:f64[2, 2] = div %16 %23
                        %25:f64[2, 2] = transpose [permutation=[1, 0]] %8
                        %26:f64[2, 2] = add %8 %25
                        %27:f64[2, 2] = mul %26 %21
                        %28:f64[2, 2] = sub %8 %25
                        %29:f64[2, 2] = mul %28 %24
                        %30:f64[2, 2] = add %27 %29
                        %31:f64[3, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %30
                        %32:f64[2, 2] = sub %29 %27
                        %33:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %32 %4
                        %34:f64[3, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %8
                        %35:f64[3, 2] = sub %5 %34
                        %36:f64[3, 2] = broadcast [output_type=f64[3, 2], output_axes=[1]] %3
                        %37:f64[3, 2] = div %35 %36
                        %38:f64[3, 2] = add %31 %37
                    in (%2, %3, %4, %38, %7, %33)"
                },
            }],
        );

        // The tangent of the singular values needs the factors, so the primal singular values come from the same
        // instruction.
        check_operation_differentiation!(
            @approx(step = 1e-5, epsilon = 1e-6),
            operation = SingularValueDecompositionOperation::new(None),
            cases = [{
                primals = [matrix],
                tangents = [tangent],
                primal_outputs = [Array::vector(vec![3.0, 1.0]).unwrap()],
                tangent_outputs = [Array::vector(vec![1.0, 4.0]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[3, 2], %1:f64[3, 2] .
                    let %2:f64[3, 2], %3:f64[2], %4:f64[2, 2] = singular_value_decomposition [factors=reduced] %0
                        %5:f64[3, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                        ] %1 %4
                        %6:f64[3, 2] = mul %2 %5
                        %7:f64[2] = reduce [kind=sum, axes=[0]] %6
                    in (%3, %7)"
                },
            }],
        );
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_shapes() {
        // The products of the tangents with the factors do not depend on the signs of the factors, and neither does the
        // tangent of the reconstructed matrix, which must be the tangent of the input.
        for (rows, columns) in [(3, 3), (5, 3), (3, 5)] {
            let matrices = test_matrices(rows, columns);
            let tangent = matrices.mul(&matrices).unwrap();
            let (_, tangent_output) = differentiate_at(matrices)
                .jvp(tangent.clone(), |input| {
                    let (left, singular_values, right) = input.singular_value_decomposition(FactorKind::Reduced)?;
                    let columns = singular_values.broadcast(left.r#type().into_owned(), &[0, 2])?;
                    matrix_product(&left.mul(&columns)?, false, &right, false)
                })
                .unwrap();
            assert_close(&tangent_output, &tangent, 1e-13);
        }
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_full_factors() {
        // Both kinds of factors of a square matrix are the same, including their tangents.
        let jvp = |matrices: Array, factors: FactorKind| {
            let tangent = matrices.mul(&matrices).unwrap();
            differentiate_at(matrices).jvp(tangent, |input| input.singular_value_decomposition(factors))
        };
        assert_eq!(jvp(test_matrices(3, 3), FactorKind::Full), jvp(test_matrices(3, 3), FactorKind::Reduced));

        for (rows, columns) in [(3, 2), (2, 3)] {
            assert_eq!(
                jvp(test_matrices(rows, columns), FactorKind::Full),
                Err(DifferentiationError::from(ProgramError::UnsupportedOperation {
                    message: "`singular_value_decomposition` with full factors is not differentiable for matrices \
                              that are not square"
                        .to_string(),
                })),
            );
        }
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_repeated_singular_values() {
        let matrix = Array::matrix(2, 2, vec![2.0, 0.0, 0.0, 2.0]).unwrap();
        let tangent = Array::matrix(2, 2, vec![1.0, 3.0, 5.0, -4.0]).unwrap();
        let (_, (left, singular_values, right)) = differentiate_at(matrix.clone())
            .jvp(tangent.clone(), |input| input.singular_value_decomposition(FactorKind::Reduced))
            .unwrap();
        assert!(singular_values.elements::<f64>().unwrap().iter().all(|element| element.is_finite()));
        for factor in [left, right] {
            assert!(factor.elements::<f64>().unwrap().iter().any(|element| !element.is_finite()));
        }

        // The sum of the squared singular values treats equal singular values alike, so its derivative `2 tr(Aᵀ dA)` is
        // correct.
        let (_, tangent) = differentiate_at(matrix)
            .jvp(tangent, |input| {
                let singular_values = input.singular_values()?;
                singular_values.mul(&singular_values)?.reduce_sum(&[0], None)
            })
            .unwrap();
        assert_eq!(tangent, Array::scalar(-12.0).unwrap());
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_zero_singular_values() {
        // The factors of a square matrix have finite tangents when a single singular value is zero.
        let square = Array::matrix(2, 2, vec![2.0, 0.0, 0.0, 0.0]).unwrap();
        let tangent = Array::matrix(2, 2, vec![1.0, 4.0, 6.0, -3.0]).unwrap();
        let (_, (left, singular_values, right)) = differentiate_at(square)
            .jvp(tangent, |input| input.singular_value_decomposition(FactorKind::Reduced))
            .unwrap();
        assert_eq!(left, Array::matrix(2, 2, vec![0.0, -3.0, 3.0, 0.0]).unwrap());
        assert_eq!(singular_values, Array::vector(vec![1.0, -3.0]).unwrap());
        assert_eq!(right, Array::matrix(2, 2, vec![0.0, 2.0, -2.0, 0.0]).unwrap());

        // The left factor of a tall matrix divides by the singular values, while the other tangents remain finite.
        let tall = Array::matrix(3, 2, vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let tangent = Array::matrix(3, 2, vec![1.0, 4.0, 6.0, -3.0, 5.0, 2.0]).unwrap();
        let (_, (left, singular_values, right)) = differentiate_at(tall)
            .jvp(tangent, |input| input.singular_value_decomposition(FactorKind::Reduced))
            .unwrap();
        assert!(left.elements::<f64>().unwrap().iter().any(|element| !element.is_finite()));
        for tangent in [singular_values, right] {
            assert!(tangent.elements::<f64>().unwrap().iter().all(|element| element.is_finite()));
        }
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_sharding() {
        // The tangents keep the placement of the batch axis of the outputs.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        for batch_sharding in [ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained] {
            for (rows, columns) in [(4, 3), (3, 4)] {
                let sharded = |shape: &[usize]| {
                    let mut dimensions = vec![ShardingDimension::Replicated; shape.len()];
                    dimensions[0] = batch_sharding.clone();
                    ArrayType::new_static(DataType::F64, shape.to_vec())
                        .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                        .unwrap()
                };
                let (types, _) = EagerContext::<Array, ArrayOperation<Array>>::trace(
                    |input| {
                        let tangent = input.clone();
                        Ok(differentiate_at(input)
                            .jvp(tangent, |input| input.singular_value_decomposition(FactorKind::Reduced))?)
                    },
                    sharded(&[2, rows, columns]),
                )
                .unwrap();
                let output_types = (sharded(&[2, rows, 3]), sharded(&[2, 3]), sharded(&[2, 3, columns]));
                assert_eq!(types, (output_types.clone(), output_types));
            }
        }
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_reverse_mode() {
        // The even powers make the gradient depend on every element of the factors but not on their signs.
        for (rows, columns) in [(4, 4), (5, 3), (3, 5)] {
            check_gradient!(
                |input| {
                    let (left, singular_values, right) = input.singular_value_decomposition(FactorKind::Reduced)?;
                    let (left, right) = (left.mul(&left)?, right.mul(&right)?);
                    let left = left.mul(&left)?.reduce_sum(&[0, 1, 2], None)?;
                    let right = right.mul(&right)?.reduce_sum(&[0, 1, 2], None)?;
                    left.add(&right)?.add(&singular_values.mul(&singular_values)?.reduce_sum(&[0, 1], None)?)
                },
                at = test_matrices(rows, columns),
                step = 1e-5,
                tolerance = 1e-5,
            );
            check_gradient!(
                |input| input.singular_values()?.reduce_sum(&[0, 1], None),
                at = test_matrices(rows, columns),
                step = 1e-5,
                tolerance = 1e-5,
            );
        }
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_higher_order() {
        // Differentiating the tangents must not divide by the differences on the diagonal, which are zero.
        check_gradient!(
            |input| {
                let tangent = input.mul(&input)?;
                let (_, (left, singular_values, right)) = differentiate_at(input)
                    .jvp(tangent, |input| input.singular_value_decomposition(FactorKind::Reduced))?;
                let left = left.mul(&left)?.reduce_sum(&[0, 1, 2], None)?;
                let right = right.mul(&right)?.reduce_sum(&[0, 1, 2], None)?;
                left.add(&right)?.add(&singular_values.mul(&singular_values)?.reduce_sum(&[0, 1], None)?)
            },
            at = test_matrices(3, 2),
            step = 1e-5,
            tolerance = 1e-4,
        );
    }

    #[test]
    fn test_singular_value_decomposition_differentiation_rematerialization() {
        // A rematerialized body must compute its primal outputs from primal work alone.
        let function = rematerialize(|input: Tracer<TracingContext<Array, ArrayOperation<Array>>>| {
            let (left, singular_values, right) = input.singular_value_decomposition(FactorKind::Reduced)?;
            let left = matrix_product(&left.mul(&left)?, true, &input, false)?;
            let product = matrix_product(&left, false, &right.mul(&right)?, true)?;
            let singular_values = singular_values.mul(&input.singular_values()?)?.reduce_sum(&[0], None)?;
            product.mul(&product)?.reduce_sum(&[0, 1], None)?.add(&singular_values)
        });
        check_gradient!(
            |input| function.call(input),
            at = Array::matrix(3, 2, vec![3.0, 1.0, -2.0, 4.0, 0.5, 2.0]).unwrap(),
            step = 1e-4,
            tolerance = 1e-5,
        );
    }

    #[test]
    fn test_singular_value_decomposition_array_ir() {
        // Array IR values are decomposed through their array members, both when traced and when concrete.
        let matrix = ArrayIrValue::Array(Array::matrix(2, 2, vec![0.0, 2.0, 3.0, 0.0]).unwrap());
        let left = ArrayIrValue::Array(Array::matrix(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap());
        let singular_values = ArrayIrValue::Array(Array::vector(vec![3.0, 2.0]).unwrap());
        let right = ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap());
        let outputs = (left, singular_values.clone(), right);
        assert_eq!(matrix.singular_value_decomposition(FactorKind::Reduced), Ok(outputs.clone()));
        assert_eq!(matrix.singular_values(), Ok(singular_values));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |matrix| matrix.singular_value_decomposition(FactorKind::Reduced),
            matrix.r#type().into_owned(),
        )
        .unwrap();
        assert_eq!(program.interpret(matrix), Ok(outputs));
    }
}
