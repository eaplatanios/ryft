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
use crate::operations::comparisons::{Compare, ComparisonDirection};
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

use super::triangle::{TriangleKind, triangle_mask};
use super::{conjugate, hermitian_part, largest_magnitude, matrix_product, validate_square_matrix_type};

/// Canonical operation name for [`HermitianEigendecompositionOperation`].
pub const HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME: &str = "hermitian_eigendecomposition";

/// [`Operation`] that computes the eigendecomposition `A = V diag(w) Vᴴ` of a symmetric or Hermitian matrix `A`,
/// where `w` holds the real eigenvalues in ascending order and the columns of `V` are the corresponding orthonormal
/// eigenvectors. The last two axes of its input hold the `n` rows and `n` columns of each matrix, and any axes before
/// them are batch axes. The outputs are `w`, of shape `[..., n]`, and `V`, which has the shape of the input. The second
/// output exists only when the operation computes eigenvectors.
///
/// Only the lower triangle of `A` is read and the rest of `A` is assumed to mirror it, so the elements above the
/// diagonal never affect the result, even when they are `NaN`. The functions of [`HermitianEigendecomposition`] whose
/// names do not mention the lower triangle average their input with its conjugate transpose before they bind this
/// operation.
///
/// Eigenvectors are unique only up to their signs, and those of equal eigenvalues can be any orthonormal basis of the
/// space that they span. Different backends can return different ones. The errors of the eigenvalues are relative to
/// the eigenvalue with the largest magnitude, so much smaller ones can lose all of their accuracy.
///
/// The decomposition fails when a matrix has elements that are not finite, or when the iterations of the backend do not
/// converge. That is not an error. The outputs for that matrix are filled with `NaN` and the other matrices of the
/// batch are not affected.
///
/// The input must consist of square matrices with a data type of `f32` or `f64` and static extents. The matrix axes
/// must be replicated, while the batch axes may have any placement. Inputs with reduction state are rejected.
///
/// Forward mode differentiation computes `dw = diag(C)` and `dV = V (F ∘ C)`, where `C = Vᴴ dA V`, and `F` has the
/// elements `1 / (wⱼ - wᵢ)` in row `i` and column `j ≠ i` and zeros on its diagonal. It takes the signs of the
/// eigenvectors as constant. Eigenvectors have no derivative when eigenvalues are equal, so their tangents are then
/// generally infinite or `NaN`. The tangents of the eigenvalues remain finite, but those of equal eigenvalues depend
/// on the choice of `V`, and only functions that treat equal eigenvalues alike (e.g., their sum) have a meaningful
/// derivative. The operation is not linear, so reverse mode differentiation transposes the products of this rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HermitianEigendecompositionOperation {
    /// Whether the operation has the eigenvectors as its second output.
    computes_eigenvectors: bool,
}

impl HermitianEigendecompositionOperation {
    /// Creates a new [`HermitianEigendecompositionOperation`]. `computes_eigenvectors` determines whether it outputs
    /// the eigenvectors in addition to the eigenvalues.
    #[inline]
    pub fn new(computes_eigenvectors: bool) -> Self {
        Self { computes_eigenvectors }
    }

    /// Returns whether this [`HermitianEigendecompositionOperation`] outputs the eigenvectors in addition to the
    /// eigenvalues.
    #[inline]
    pub fn computes_eigenvectors(&self) -> bool {
        self.computes_eigenvectors
    }

    /// Returns the outputs of this operation for `input`, computed through its capability.
    fn decompose<V: HermitianEigendecomposition>(&self, input: &V) -> Result<Vec<V>, ProgramError> {
        if self.computes_eigenvectors {
            let (eigenvalues, eigenvectors) = input.hermitian_eigendecomposition_from_lower_triangle()?;
            Ok(vec![eigenvalues, eigenvectors])
        } else {
            Ok(vec![input.hermitian_eigenvalues_from_lower_triangle()?])
        }
    }
}

impl Display for HermitianEigendecompositionOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for HermitianEigendecompositionOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        let input_type = &input_types[0];
        validate_square_matrix_type(HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME, input_type)?;
        let (eigenvalues_type, _) = input_type.without_dimension(input_type.rank() - 1)?;
        let mut output_types = vec![eigenvalues_type];
        if self.computes_eigenvectors {
            output_types.push(input_type.clone().with_layout(None));
        }
        Ok(output_types)
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME)?
            .bracketed(|operation| operation.field("computes_eigenvectors", self.computes_eigenvectors))
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for HermitianEigendecompositionOperation
where
    C::Value: HermitianEigendecomposition,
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

impl<C: Context<Type = ArrayType, Operation: From<HermitianEigendecompositionOperation>>>
    PartiallyEvaluatableOperation<C> for HermitianEigendecompositionOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for HermitianEigendecompositionOperation
where
    C::Value: HermitianEigendecomposition + Transpose,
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
    HermitianEigendecompositionOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType>,
        C::Value: Broadcast
            + Compare
            + Conjugate
            + Div
            + Dot
            + FillLike
            + HermitianEigendecomposition
            + IotaLike
            + Mul
            + OneLike
            + Reduce
            + Select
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

            // The tangents of the eigenvalues depend on the eigenvectors, so a single decomposition computes both.
            let (eigenvalues, eigenvectors) = inputs[0].primal().hermitian_eigendecomposition_from_lower_triangle()?;
            let vectors = context.primal_to_tangent(eigenvectors.clone())?;
            let vectors_type = vectors.r#type().into_owned();
            let row_axis = vectors_type.rank() - 2;
            let column_axis = row_axis + 1;

            // The operation reads only the lower triangle of its input, so the tangent mirrors it as well.
            let lower = triangle_mask(&vectors, TriangleKind::Lower, 0)?;
            let tangent = lower.select(tangent, &conjugate(&tangent.matrix_transpose()?)?)?;

            // Differentiating `A V = V diag(w)` and multiplying by `Vᴴ` gives `C = diag(dw) + P diag(w) - diag(w) P`,
            // where `C = Vᴴ dA V` and `P = Vᴴ dV`. The diagonal of the last two terms cancels, so it determines `dw`,
            // while the other elements determine `P`. The diagonal of `P` is zero because the columns of `V` have a
            // constant norm.
            let product = matrix_product(&tangent, false, &vectors, false)?;
            let conjugate_vectors = conjugate(&vectors)?;
            let eigenvalues_tangent = conjugate_vectors.mul(&product)?.reduce_sum(&[row_axis], None)?;
            let mut outputs = vec![DifferentiationDual::new(
                eigenvalues.clone(),
                MaybeZero::Value(eigenvalues_tangent),
            )?];

            if operation.computes_eigenvectors {
                let output_axes = (0..row_axis).chain([column_axis]).collect::<Vec<_>>();
                let columns = context.primal_to_tangent(eigenvalues)?.broadcast(vectors_type, &output_axes)?;
                let gaps = columns.sub(&columns.matrix_transpose()?)?;

                // Replacing the zeros on the diagonal before the division keeps higher-order derivatives finite.
                let row_indices = vectors.iota_like(row_axis, DataType::I64)?;
                let column_indices = vectors.iota_like(column_axis, DataType::I64)?;
                let diagonal = column_indices.compare(&row_indices, ComparisonDirection::Equal)?;
                let one = vectors.one_like()?;
                let weights = one.div(&diagonal.select(&one, &gaps)?)?;
                let weights = diagonal.select(&vectors.zero_like()?, &weights)?;

                let projection = matrix_product(&conjugate_vectors, true, &product, false)?;
                let eigenvectors_tangent = matrix_product(&vectors, false, &projection.mul(&weights)?, false)?;
                outputs.push(DifferentiationDual::new(eigenvectors, MaybeZero::Value(eigenvectors_tangent))?);
            }

            Ok(outputs)
        }
    },
    transpose = @non_linear,
}

/// Represents the ability to compute the eigendecomposition `A = V diag(w) Vᴴ` of symmetric or Hermitian matrices,
/// where `w` holds the real eigenvalues in ascending order and the columns of `V` are orthonormal eigenvectors. JAX
/// and NumPy call these functions [`eigh`](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.eigh.html)
/// and [`eigvalsh`](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.eigvalsh.html). Concrete [`Array`]s
/// compute the decomposition immediately, while context-carrying values bind a
/// [`HermitianEigendecompositionOperation`]. Refer to the documentation of [`HermitianEigendecompositionOperation`]
/// for the input requirements, the result for matrices whose decomposition fails, the choice of the eigenvectors and
/// the transform rules.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, Broadcast, Dot, DotDimensionNumbers, HermitianEigendecomposition, Mul, ProgramError};
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 2, vec![2.0, 1.0, 1.0, 2.0])?;
/// let (eigenvalues, eigenvectors) = matrix.hermitian_eigendecomposition()?;
/// assert_eq!(eigenvalues, Array::vector(vec![1.0, 3.0])?);
/// assert_eq!(matrix.hermitian_eigenvalues()?, eigenvalues);
///
/// // Multiplying the matrix by an eigenvector scales the eigenvector by its eigenvalue.
/// let product = matrix.dot(&eigenvectors, &DotDimensionNumbers::matmul())?;
/// assert_eq!(product, eigenvectors.mul(&eigenvalues.broadcast_to([2, 2])?)?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait HermitianEigendecomposition<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the eigenvalues and eigenvectors of each matrix, in that order, after averaging the matrix with its
    /// conjugate transpose. The averaging removes any asymmetry that rounding introduced and makes derivatives
    /// symmetric.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `self` violates the requirements documented on
    /// [`HermitianEigendecompositionOperation`], or if the context of `self` fails to bind the decomposition.
    /// A matrix whose decomposition fails is not an error.
    fn hermitian_eigendecomposition(&self) -> Result<(Self, Self), ProgramError>;

    /// Returns the eigenvalues and eigenvectors of each matrix, in that order, reading only its lower triangle.
    /// This avoids the work of averaging in [`Self::hermitian_eigendecomposition`] when the matrices are known
    /// to be Hermitian, and supports matrices that store only that triangle.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::hermitian_eigendecomposition`].
    fn hermitian_eigendecomposition_from_lower_triangle(&self) -> Result<(Self, Self), ProgramError>;

    /// Returns the eigenvalues that [`Self::hermitian_eigendecomposition`] returns, without the eigenvectors.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::hermitian_eigendecomposition`].
    fn hermitian_eigenvalues(&self) -> Result<Self, ProgramError>;

    /// Returns the eigenvalues that [`Self::hermitian_eigendecomposition_from_lower_triangle`] returns, without the
    /// eigenvectors.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::hermitian_eigendecomposition`].
    fn hermitian_eigenvalues_from_lower_triangle(&self) -> Result<Self, ProgramError>;
}

impl HermitianEigendecomposition for Array {
    #[inline]
    fn hermitian_eigendecomposition(&self) -> Result<(Self, Self), ProgramError> {
        hermitian_part(HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME, self)?
            .hermitian_eigendecomposition_from_lower_triangle()
    }

    fn hermitian_eigendecomposition_from_lower_triangle(&self) -> Result<(Self, Self), ProgramError> {
        let mut outputs = self.hermitian_eigendecomposition_outputs(true)?;
        let eigenvectors = outputs.remove(1);
        let eigenvalues = outputs.remove(0);
        Ok((eigenvalues, eigenvectors))
    }

    #[inline]
    fn hermitian_eigenvalues(&self) -> Result<Self, ProgramError> {
        hermitian_part(HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME, self)?.hermitian_eigenvalues_from_lower_triangle()
    }

    #[inline]
    fn hermitian_eigenvalues_from_lower_triangle(&self) -> Result<Self, ProgramError> {
        Ok(self.hermitian_eigendecomposition_outputs(false)?.remove(0))
    }
}

impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Operation: From<HermitianEigendecompositionOperation>>,
        > + Add
        + Conjugate
        + FillLike
        + Mul
        + Transpose,
> HermitianEigendecomposition<ArrayType> for V
{
    #[inline]
    fn hermitian_eigendecomposition(&self) -> Result<(Self, Self), ProgramError> {
        hermitian_part(HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME, self)?
            .hermitian_eigendecomposition_from_lower_triangle()
    }

    fn hermitian_eigendecomposition_from_lower_triangle(&self) -> Result<(Self, Self), ProgramError> {
        let operation = HermitianEigendecompositionOperation::new(true);
        let mut outputs = self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 2, ProgramError);
        let eigenvectors = outputs.remove(1);
        let eigenvalues = outputs.remove(0);
        Ok((eigenvalues, eigenvectors))
    }

    #[inline]
    fn hermitian_eigenvalues(&self) -> Result<Self, ProgramError> {
        hermitian_part(HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME, self)?.hermitian_eigenvalues_from_lower_triangle()
    }

    fn hermitian_eigenvalues_from_lower_triangle(&self) -> Result<Self, ProgramError> {
        let operation = HermitianEigendecompositionOperation::new(false);
        let mut outputs = self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl Array {
    /// Returns the outputs of a [`HermitianEigendecompositionOperation`] for this array, after validating that this
    /// array is a valid input. `computes_eigenvectors` determines whether they include the eigenvectors.
    fn hermitian_eigendecomposition_outputs(&self, computes_eigenvectors: bool) -> Result<Vec<Self>, ProgramError> {
        let operation = HermitianEigendecompositionOperation::new(computes_eigenvectors);
        let output_types = operation.infer_output_types(&[self.r#type().into_owned()], &[])?;

        // Type inference accepts only these two data types.
        match output_types[0].data_type() {
            DataType::F32 => self.hermitian_eigendecomposition_elements::<f32>(output_types),
            _ => self.hermitian_eigendecomposition_elements::<f64>(output_types),
        }
    }

    /// Computes the eigendecomposition of each matrix of this array with Jacobi rotations. This array must have the
    /// element type `T` and must be a valid input of a [`HermitianEigendecompositionOperation`], whose output types
    /// are `output_types`.
    fn hermitian_eigendecomposition_elements<
        T: RealFloatingPointArrayElement + NumericArrayElement<Magnitude = T> + PartialOrd,
    >(
        &self,
        output_types: Vec<ArrayType>,
    ) -> Result<Vec<Self>, ProgramError> {
        let input_shape = self.r#type().static_shape().unwrap();
        let [batch_dimensions @ .., order, _] = input_shape.dimensions() else { unreachable!() };
        let order = *order;
        let batch_size = batch_dimensions.iter().product::<usize>();
        let computes_eigenvectors = output_types.len() > 1;
        let (zero, one, not_a_number) = (T::zero()?, T::one()?, T::from_real(f64::NAN)?);
        let elements = self.elements::<T>()?;
        let mut eigenvalues = Vec::with_capacity(batch_size * order);
        let mut eigenvectors = Vec::with_capacity(if computes_eigenvectors { elements.len() } else { 0 });

        for batch in 0..batch_size {
            // Elements are real, so no mirrored element needs to be conjugated.
            let element =
                |row: usize, column: usize| elements[(batch * order + row.max(column)) * order + row.min(column)];
            let mut matrix =
                (0..(order * order)).map(|index| element(index / order, index % order)).collect::<Vec<_>>();
            let mut vectors = vec![zero; if computes_eigenvectors { order * order } else { 0 }];
            for diagonal in vectors.iter_mut().step_by(order + 1) {
                *diagonal = one;
            }

            // Only finite elements have a difference of zero with themselves.
            let mut is_finite = true;
            for element in &matrix {
                is_finite &= element.sub(*element)? == zero;
            }

            // Dividing the matrix by its largest magnitude keeps the intermediate results from overflowing.
            let largest = largest_magnitude(&matrix)?;
            let scale = if largest == zero { one } else { largest };
            for element in &mut matrix {
                *element = element.div(scale)?;
            }

            if !is_finite || !diagonalize(&mut matrix, &mut vectors, order)? {
                eigenvalues.extend(std::iter::repeat_n(not_a_number, order));
                eigenvectors.extend(std::iter::repeat_n(not_a_number, vectors.len()));
                continue;
            }

            // The eigenvalues are finite here, so every pair of them is comparable.
            let mut columns = (0..order).collect::<Vec<_>>();
            columns.sort_by(|lhs, rhs| {
                matrix[lhs * (order + 1)].partial_cmp(&matrix[rhs * (order + 1)]).unwrap_or(Ordering::Equal)
            });
            for column in &columns {
                eigenvalues.push(matrix[column * (order + 1)].mul(scale)?);
            }
            for row in vectors.chunks_exact(order.max(1)) {
                eigenvectors.extend(columns.iter().map(|column| row[*column]));
            }
        }

        output_types
            .into_iter()
            .zip([eigenvalues, eigenvectors])
            .map(|(output_type, elements)| Self::from_elements(output_type, &elements))
            .collect()
    }
}

/// Diagonalizes the symmetric `matrix` with Jacobi rotations and returns whether they converged. The diagonal of
/// `matrix` then holds its eigenvalues, in no particular order.
///
/// # Parameters
///
///   - `matrix`: Rows of the matrix, whose elements must be finite and whose largest magnitude must be one or zero.
///   - `vectors`: Rows of a matrix whose columns every rotation also acts on, or an empty slice. An identity matrix
///     becomes the matrix whose columns are the eigenvectors.
///   - `order`: Number of rows and columns of both matrices.
fn diagonalize<T: RealFloatingPointArrayElement + PartialOrd>(
    matrix: &mut [T],
    vectors: &mut [T],
    order: usize,
) -> Result<bool, ProgramError> {
    /// Maximum number of times that every element is eliminated. Matrices with hundreds of rows usually need about ten.
    const MAXIMUM_SWEEP_COUNT: usize = 50;

    // Each sweep eliminates every element above the diagonal once, together with its mirrored element. Later rotations
    // make eliminated elements non-zero again, but much smaller.
    let (zero, one) = (T::zero()?, T::one()?);
    for _ in 0..MAXIMUM_SWEEP_COUNT {
        let mut has_converged = true;
        for first in 0..order {
            for second in (first + 1)..order {
                // An element is negligible when it is below the rounding error of the largest input magnitude, one.
                // Comparing it to the diagonal elements of its row and column instead would preserve more digits of
                // small eigenvalues, but converges slowly when the magnitudes of the elements vary widely.
                let element = matrix[first * order + second];
                if one.add(element)? == one {
                    continue;
                }

                has_converged = false;
                let first_diagonal = matrix[first * order + first];
                let second_diagonal = matrix[second * order + second];
                let (rotation, change) = Rotation::new(first_diagonal, second_diagonal, element)?;
                let rows = (0..order).map(|index| (first * order + index, second * order + index));
                let columns = (0..order).map(|index| (index * order + first, index * order + second));
                rotation.apply(matrix, rows)?;
                rotation.apply(matrix, columns.clone())?;
                if !vectors.is_empty() {
                    rotation.apply(vectors, columns)?;
                }

                // These elements are known more accurately than the products above compute them.
                matrix[first * order + first] = first_diagonal.sub(change)?;
                matrix[second * order + second] = second_diagonal.add(change)?;
                matrix[first * order + second] = zero;
                matrix[second * order + first] = zero;
            }
        }

        if has_converged {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Jacobi rotation `[[c, -s], [s, c]]`, which acts on two rows or two columns of a matrix.
struct Rotation<T> {
    /// Cosine `c` of the rotation angle.
    cosine: T,

    /// Sine `s` of the rotation angle.
    sine: T,
}

impl<T: RealFloatingPointArrayElement + PartialOrd> Rotation<T> {
    /// Creates the [`Rotation`] whose application to the rows and columns of the symmetric matrix `[[a, b], [b, d]]`
    /// eliminates its non-zero element `b`, and returns it together with the change `δ` of the diagonal, which becomes
    /// `(a - δ, d + δ)`. The rotation has the smallest angle that achieves this, which makes repeated rotations
    /// converge.
    fn new(a: T, d: T, b: T) -> Result<(Self, T), ProgramError> {
        // The tangent `t` of the angle is the root of `t² + 2 θ t - 1` with the smaller magnitude. It rounds to zero
        // when `θ²` overflows, which leaves out only a negligible rotation.
        let (zero, one) = (T::zero()?, T::one()?);
        let theta = d.sub(a)?.div(b.add(b)?)?;
        let root = theta.mul(theta)?.add(one)?.sqrt()?;
        let tangent = one.div(if theta < zero { theta.sub(root)? } else { theta.add(root)? })?;
        let cosine = one.div(tangent.mul(tangent)?.add(one)?.sqrt()?)?;
        Ok((Self { cosine, sine: tangent.mul(cosine)? }, tangent.mul(b)?))
    }

    /// Replaces the elements `x` and `y` of `matrix` at each pair of `indices` with `c x - s y` and `s x + c y`.
    fn apply(&self, matrix: &mut [T], indices: impl Iterator<Item = (usize, usize)>) -> Result<(), ProgramError> {
        for (first, second) in indices {
            let (x, y) = (matrix[first], matrix[second]);
            matrix[first] = self.cosine.mul(x)?.sub(self.sine.mul(y)?)?;
            matrix[second] = self.sine.mul(x)?.add(self.cosine.mul(y)?)?;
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
    use crate::differentiation::{differentiate_at, rematerialize};
    use crate::macros::{
        check_gradient, check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_type_inference,
    };
    use crate::operations::linear_algebra::tests::{assert_close, assert_orthonormal_columns};
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::operations::manipulation::slicing::Slice;
    use crate::tracing::{DomainTracingContext, Trace, Tracer, TracingContext};

    use super::*;

    /// Returns two `f64` matrices that are not symmetric, whose elements have no structure.
    fn test_matrices(order: usize) -> Array {
        let elements = (1..=(2 * order * order)).map(|index| ((index * index) as f64).sin()).collect::<Vec<_>>();
        Array::from_elements(ArrayType::new_static(DataType::F64, [2, order, order]), &elements).unwrap()
    }

    /// Returns the eigenvalues and eigenvectors of the symmetric `matrix`, after asserting that the eigenvalues are
    /// ascending and do not depend on whether eigenvectors are computed, that the eigenvectors are orthonormal up to
    /// `tolerance`, and that `matrix` scales them by the eigenvalues up to `tolerance` times `scale`.
    fn check_decomposition(matrix: &Array, scale: f64, tolerance: f64) -> (Array, Array) {
        let (eigenvalues, eigenvectors) = matrix.hermitian_eigendecomposition().unwrap();
        assert_eq!(matrix.hermitian_eigenvalues(), Ok(eigenvalues.clone()));
        let order = eigenvalues.r#type().static_dimensions().unwrap().pop().unwrap();
        let elements = eigenvalues.convert_element_type(DataType::F64).unwrap().elements::<f64>().unwrap();
        assert!(elements.chunks_exact(order).all(|eigenvalues| eigenvalues.is_sorted()), "{eigenvalues:?}");

        let matrix_type = matrix.r#type();
        let output_axes = (0..(matrix_type.rank() - 2)).chain([matrix_type.rank() - 1]).collect::<Vec<_>>();
        let columns = eigenvalues.broadcast(matrix_type.into_owned(), &output_axes).unwrap();
        let product = matrix_product(matrix, false, &eigenvectors, false).unwrap();
        assert_close(&product, &eigenvectors.mul(&columns).unwrap(), tolerance * scale);

        assert_orthonormal_columns(&eigenvectors, tolerance);
        (eigenvalues, eigenvectors)
    }

    #[test]
    fn test_hermitian_eigendecomposition() {
        let operation = HermitianEigendecompositionOperation::new(true);
        assert_eq!(operation.name(), HERMITIAN_EIGENDECOMPOSITION_OPERATION_NAME);
        assert!(operation.computes_eigenvectors());
        assert_eq!(operation.to_string(), "hermitian_eigendecomposition [computes_eigenvectors=true]");

        // The matrix is averaged with its transpose unless only its lower triangle is read.
        let input_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| input.hermitian_eigendecomposition(),
            input_type.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = transpose [permutation=[1, 0]] %0
                    %2:f64[2, 2] = add %0 %1
                    %3:f64[] = constant [value=0.5]
                    %4:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %3
                    %5:f64[2, 2] = mul %2 %4
                    %6:f64[2], %7:f64[2, 2] = hermitian_eigendecomposition [computes_eigenvectors=true] %5
                in (%6, %7)"
            },
        );

        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| input.hermitian_eigenvalues(),
            input_type.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = transpose [permutation=[1, 0]] %0
                    %2:f64[2, 2] = add %0 %1
                    %3:f64[] = constant [value=0.5]
                    %4:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[]] %3
                    %5:f64[2, 2] = mul %2 %4
                    %6:f64[2] = hermitian_eigendecomposition [computes_eigenvectors=false] %5
                in (%6)"
            },
        );

        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| {
                let (_, eigenvectors) = input.hermitian_eigendecomposition_from_lower_triangle()?;
                Ok((input.hermitian_eigenvalues_from_lower_triangle()?, eigenvectors))
            },
            input_type,
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2], %2:f64[2, 2] = hermitian_eigendecomposition [computes_eigenvectors=true] %0
                    %3:f64[2] = hermitian_eigendecomposition [computes_eigenvectors=false] %0
                in (%3, %2)"
            },
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_serialization() {
        for computes_eigenvectors in [false, true] {
            let operation = HermitianEigendecompositionOperation::new(computes_eigenvectors);
            let encoded = serde_json::to_value(operation).unwrap();
            assert_eq!(serde_json::from_value::<HermitianEigendecompositionOperation>(encoded).unwrap(), operation,);
        }
        assert!(
            serde_json::from_str::<HermitianEigendecompositionOperation>(r#"{"computes_eigenvectors":true,"extra":0}"#)
                .is_err(),
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_type_inference() {
        let array_type = |shape: &[usize]| ArrayType::new_static(DataType::F64, shape.to_vec());
        check_operation_type_inference!(
            operation = HermitianEigendecompositionOperation::new(true),
            cases = [
                {
                    type = ArrayType,
                    input_types = [array_type(&[4, 3, 3])],
                    output_types = [array_type(&[4, 3]), array_type(&[4, 3, 3])],
                },
                {
                    input_types = [array_type(&[0, 0])],
                    output_types = [array_type(&[0]), array_type(&[0, 0])],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [ArrayType::new_static(DataType::C64, [3, 3])],
                    error = "`hermitian_eigendecomposition` supports only `f32` and `f64` inputs but got `c64`",
                },
                {
                    input_types = [array_type(&[3, 2])],
                    error = "`hermitian_eigendecomposition` inputs must be square matrices but got an input of type \
                             `f64[3, 2]`",
                },
            ],
        );
        check_operation_type_inference!(
            operation = HermitianEigendecompositionOperation::new(false),
            cases = [{
                type = ArrayType,
                input_types = [ArrayType::new_static(DataType::F32, [4, 3, 3])],
                output_types = [ArrayType::new_static(DataType::F32, [4, 3])],
            }],
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_type_inference_sharding() {
        // Both outputs keep the placement of the batch axes.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |axis: usize, shape: &[usize]| {
            let mut dimensions = vec![ShardingDimension::Replicated; shape.len()];
            dimensions[axis] = ShardingDimension::sharded(["x"]);
            ArrayType::new_static(DataType::F64, shape.to_vec())
                .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                .unwrap()
        };
        let row_sharded = sharded(1, &[2, 4, 4]);
        let error = format!(
            "`hermitian_eigendecomposition` requires replicated matrix axes but got an input of type `{row_sharded}`",
        );
        check_operation_type_inference!(
            operation = HermitianEigendecompositionOperation::new(true),
            cases = [
                {
                    input_types = [sharded(0, &[2, 4, 4])],
                    output_types = [sharded(0, &[2, 4]), sharded(0, &[2, 4, 4])],
                },
                {
                    input_types = [row_sharded],
                    error = error.as_str(),
                },
            ],
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_interpretation() {
        // The eigenvalues of this matrix are `2 - √2`, `2` and `2 + √2`.
        let matrix = Array::matrix(3, 3, vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0]).unwrap();
        let root = std::f64::consts::SQRT_2;
        let expected = Array::vector(vec![2.0 - root, 2.0, 2.0 + root]).unwrap();
        for (data_type, tolerance) in [(DataType::F32, 1e-6), (DataType::F64, 1e-14)] {
            let convert = |array: &Array| array.convert_element_type(data_type).unwrap();
            let (eigenvalues, _) = check_decomposition(&convert(&matrix), 1.0, tolerance);
            assert_close(&eigenvalues, &convert(&expected), tolerance);
        }

        for order in [1, 2, 5, 24] {
            let matrices = hermitian_part("test", &test_matrices(order)).unwrap();
            check_decomposition(&matrices, 1.0, 1e-13);
            check_decomposition(&matrices.convert_element_type(DataType::F32).unwrap(), 1.0, 2e-5);
        }

        // The elements above the diagonal either take part in the average or are not read at all.
        let matrix = |elements: [f64; 4]| Array::matrix(2, 2, elements.to_vec()).unwrap();
        let outputs = matrix([2.0, 1.0, 1.0, 2.0]).hermitian_eigendecomposition().unwrap();
        assert_eq!(outputs.0, Array::vector(vec![1.0, 3.0]).unwrap());
        let (averaged, lower) = (matrix([2.0, 1.5, 0.5, 2.0]), matrix([2.0, f64::NAN, 1.0, 2.0]));
        assert_eq!(averaged.hermitian_eigendecomposition(), Ok(outputs.clone()));
        assert_eq!(averaged.hermitian_eigenvalues(), Ok(outputs.0.clone()));
        assert_eq!(lower.hermitian_eigendecomposition_from_lower_triangle(), Ok(outputs.clone()));
        assert_eq!(lower.hermitian_eigenvalues_from_lower_triangle(), Ok(outputs.0));

        // All functions validate their input, and errors refer to the decomposition instead of the average.
        let invalid = Array::matrix(1, 2, vec![1.0, 2.0]).unwrap();
        for result in [
            invalid.hermitian_eigendecomposition().map(|_| ()),
            invalid.hermitian_eigendecomposition_from_lower_triangle().map(|_| ()),
            invalid.hermitian_eigenvalues().map(|_| ()),
            invalid.hermitian_eigenvalues_from_lower_triangle().map(|_| ()),
        ] {
            assert_eq!(
                result,
                Err(TypeError::invalid(
                    "`hermitian_eigendecomposition` inputs must be square matrices but got an input of type \
                     `f64[1, 2]`",
                )
                .into()),
            );
        }
    }

    #[test]
    fn test_hermitian_eigendecomposition_interpretation_repeated_eigenvalues() {
        // Diagonal matrices need no rotations, so their eigenvectors are exact.
        let identity = Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        for eigenvalue in [0.0, -3.0] {
            let matrix = identity.mul(&identity.fill_like(eigenvalue).unwrap()).unwrap();
            assert_eq!(
                matrix.hermitian_eigendecomposition(),
                Ok((Array::vector(vec![eigenvalue; 2]).unwrap(), identity.clone())),
            );
        }

        // The eigenvalues of this matrix are 1, 1 and 4. The basis of the eigenvectors of the first two is arbitrary,
        // but the projector `V Vᴴ` onto the space that they span is unique.
        let matrix = Array::matrix(3, 3, vec![2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0]).unwrap();
        let (eigenvalues, eigenvectors) = check_decomposition(&matrix, 4.0, 1e-14);
        assert_close(&eigenvalues, &Array::vector(vec![1.0, 1.0, 4.0]).unwrap(), 1e-14);
        let basis = eigenvectors.slice_axis(-1, 0, 2, 1).unwrap();
        let projector = [2.0, -1.0, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0, 2.0].map(|element| element / 3.0);
        assert_close(
            &matrix_product(&basis, false, &basis, true).unwrap(),
            &Array::matrix(3, 3, projector.to_vec()).unwrap(),
            1e-14,
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_interpretation_varying_magnitudes() {
        // The magnitudes of the elements span about 300 orders of magnitude, in no particular order.
        let order = 100;
        let scale = |index: usize| 10f64.powf(-150.0 * ((index * index + 1) as f64).sin().abs());
        let element = |row: usize, column: usize| {
            let index = row.max(column) * order + row.min(column) + 1;
            ((index * index) as f64).sin() * scale(row) * scale(column)
        };
        let elements = (0..(order * order)).map(|index| element(index / order, index % order)).collect::<Vec<_>>();
        check_decomposition(&Array::matrix(order, order, elements).unwrap(), 1.0, 1e-13);
    }

    #[test]
    fn test_hermitian_eigendecomposition_interpretation_extreme_magnitudes() {
        // The squares of these elements overflow or underflow.
        let matrix = Array::matrix(2, 2, vec![10.0, 12.0, 12.0, 17.0]).unwrap();
        for scale in [1e-300, 1e300] {
            let scaled = matrix.mul(&matrix.fill_like(scale).unwrap()).unwrap();
            let (eigenvalues, _) = check_decomposition(&scaled, 26.0 * scale, 1e-14);
            assert_close(&eigenvalues, &Array::vector(vec![scale, 26.0 * scale]).unwrap(), 1e-13 * scale);
        }

        // The smallest magnitude that `f64` represents has no reciprocal.
        check_decomposition(&Array::matrix(2, 2, vec![5e-324; 4]).unwrap(), 5e-324, 1.0);
    }

    #[test]
    fn test_hermitian_eigendecomposition_interpretation_not_finite() {
        // Every output for the first matrix is `NaN`, while the other matrix is not affected.
        for element in [f64::NAN, f64::INFINITY] {
            let matrices = Array::from_elements(
                ArrayType::new_static(DataType::F64, [2, 2, 2]),
                &[1.0, 0.0, 0.0, element, 3.0, 0.0, 0.0, -2.0],
            )
            .unwrap();
            let (eigenvalues, eigenvectors) = matrices.hermitian_eigendecomposition().unwrap();
            let (eigenvalues, eigenvectors) =
                (eigenvalues.elements::<f64>().unwrap(), eigenvectors.elements::<f64>().unwrap());
            assert!(eigenvalues[..2].iter().chain(&eigenvectors[..4]).all(|element| element.is_nan()));
            assert_eq!(eigenvalues[2..], [-2.0, 3.0]);
            assert_eq!(eigenvectors[4..], [0.0, 1.0, 1.0, 0.0]);
        }
    }

    #[test]
    fn test_hermitian_eigendecomposition_interpretation_empty() {
        for shape in [[1, 0, 0], [0, 2, 2]] {
            let empty = |shape: &[usize]| {
                Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, shape), &[]).unwrap()
            };
            let matrices = empty(&shape);
            assert_eq!(matrices.hermitian_eigendecomposition(), Ok((empty(&shape[..2]), matrices)));
        }
    }

    #[test]
    fn test_hermitian_eigendecomposition_manual_variation() {
        // The constants of the average and of the tangents vary like the input, so no transition is inserted.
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
                    let (_, tangents) =
                        differentiate_at(input).jvp(tangent, |input| input.hermitian_eigendecomposition())?;
                    Ok(tangents)
                },
                varying_type(&[2, 2]),
                vec![("x".to_string(), axis)],
            )
            .unwrap();
        assert_eq!(output_types, (varying_type(&[2]), varying_type(&[2, 2])));
        assert!(program.instructions().iter().all(|instruction| instruction.operation().name() != "parallel_vary"));
    }

    #[test]
    fn test_hermitian_eigendecomposition_partial_evaluation() {
        let matrix = Array::matrix(2, 2, vec![3.0, 0.0, 0.0, -2.0]).unwrap();
        let eigenvalues = Array::vector(vec![-2.0, 3.0]).unwrap();
        let eigenvectors = Array::matrix(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = HermitianEigendecompositionOperation::new(true),
            cases = [
                {
                    inputs = [(@known, matrix.clone())],
                    outputs = [(@known, eigenvalues.clone()), (@known, eigenvectors.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = matrix.r#type().into_owned(), replay = matrix.clone()))],
                    outputs = [(@residual, eigenvalues), (@residual, eigenvectors)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_batching() {
        // Mapping the last axis interleaves the matrices `[[3, 0], [0, -2]]` and `[[1, 0], [0, 4]]`.
        let array = |shape: &[usize], elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), elements).unwrap()
        };
        let matrices = array(&[2, 2, 2], &[3.0, 1.0, 0.0, 0.0, 0.0, 0.0, -2.0, 4.0]);
        let eigenvalues = array(&[2, 2], &[-2.0, 3.0, 1.0, 4.0]);
        check_operation_batching!(
            @exact,
            operation = HermitianEigendecompositionOperation::new(true),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 2), matrices.clone())],
                    outputs = [
                        (@mapped(axis = 0), eigenvalues.clone()),
                        (@mapped(axis = 0), array(&[2, 2, 2], &[0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])),
                    ],
                },
                {
                    inputs = [(@replicated, array(&[2, 2], &[3.0, 0.0, 0.0, -2.0]))],
                    outputs = [
                        (@replicated, array(&[2], &[-2.0, 3.0])),
                        (@replicated, array(&[2, 2], &[0.0, 1.0, 1.0, 0.0])),
                    ],
                },
            ],
        );
        check_operation_batching!(
            @exact,
            operation = HermitianEigendecompositionOperation::new(false),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 2), matrices)],
                outputs = [(@mapped(axis = 0), eigenvalues)],
            }],
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_differentiation() {
        // The elements above the diagonal of the input and of its tangent are not read. The eigenvectors `V` below
        // satisfy `Vᴴ dA V = [[2, 25], [25, -3]]`, and the difference between the eigenvalues is 25, so the tangent of
        // `V` is `V [[0, 1], [-1, 0]]`.
        let matrix = Array::matrix(2, 2, vec![10.0, 7.0, 12.0, 17.0]).unwrap();
        let tangent = Array::matrix(2, 2, vec![24.2, 9.0, 4.6, -25.2]).unwrap();
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = HermitianEigendecompositionOperation::new(true),
            cases = [{
                primals = [matrix.clone()],
                tangents = [tangent.clone()],
                primal_outputs = [
                    Array::vector(vec![1.0, 26.0]).unwrap(),
                    Array::matrix(2, 2, vec![0.8, 0.6, -0.6, 0.8]).unwrap(),
                ],
                tangent_outputs = [
                    Array::vector(vec![2.0, -3.0]).unwrap(),
                    Array::matrix(2, 2, vec![-0.6, 0.8, -0.8, -0.6]).unwrap(),
                ],
                jvp = indoc! {"
                    lambda %0:f64[2, 2], %1:f64[2, 2] .
                    let %2:f64[2], %3:f64[2, 2] = hermitian_eigendecomposition [computes_eigenvectors=true] %0
                        %4:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %5:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %6:bool[2, 2] = compare [direction=LessThanOrEqual] %5 %4
                        %7:f64[2, 2] = transpose [permutation=[1, 0]] %1
                        %8:f64[2, 2] = select %6 %1 %7
                        %9:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %8 %3
                        %10:f64[2, 2] = mul %3 %9
                        %11:f64[2] = reduce [kind=sum, axes=[0]] %10
                        %12:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[1]] %2
                        %13:f64[2, 2] = transpose [permutation=[1, 0]] %12
                        %14:f64[2, 2] = sub %12 %13
                        %15:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %16:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %17:bool[2, 2] = compare [direction=Equal] %16 %15
                        %18:f64[2, 2] = one_like %3
                        %19:f64[2, 2] = select %17 %18 %14
                        %20:f64[2, 2] = div %18 %19
                        %21:f64[2, 2] = zero [type=f64[2, 2]]
                        %22:f64[2, 2] = select %17 %21 %20
                        %23:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %3 %9
                        %24:f64[2, 2] = mul %23 %22
                        %25:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %3 %24
                    in (%2, %3, %11, %25)"
                },
            }],
        );

        // The tangent of the eigenvalues needs the eigenvectors, so the primal eigenvalues come from the same
        // instruction.
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = HermitianEigendecompositionOperation::new(false),
            cases = [{
                primals = [matrix],
                tangents = [tangent],
                primal_outputs = [Array::vector(vec![1.0, 26.0]).unwrap()],
                tangent_outputs = [Array::vector(vec![2.0, -3.0]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[2, 2], %1:f64[2, 2] .
                    let %2:f64[2], %3:f64[2, 2] = hermitian_eigendecomposition [computes_eigenvectors=true] %0
                        %4:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %5:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %6:bool[2, 2] = compare [direction=LessThanOrEqual] %5 %4
                        %7:f64[2, 2] = transpose [permutation=[1, 0]] %1
                        %8:f64[2, 2] = select %6 %1 %7
                        %9:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %8 %3
                        %10:f64[2, 2] = mul %3 %9
                        %11:f64[2] = reduce [kind=sum, axes=[0]] %10
                    in (%2, %11)"
                },
            }],
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_differentiation_repeated_eigenvalues() {
        let matrix = Array::matrix(2, 2, vec![2.0, 0.0, 0.0, 2.0]).unwrap();
        let tangent = Array::matrix(2, 2, vec![1.0, 3.0, 3.0, -4.0]).unwrap();
        let (_, (eigenvalues, eigenvectors)) = differentiate_at(matrix.clone())
            .jvp(tangent.clone(), |input| input.hermitian_eigendecomposition())
            .unwrap();
        assert!(eigenvalues.elements::<f64>().unwrap().iter().all(|element| element.is_finite()));
        assert!(eigenvectors.elements::<f64>().unwrap().iter().all(|element| !element.is_finite()));

        // The sum of the squared eigenvalues treats equal eigenvalues alike, so its derivative `2 tr(A dA)` is correct.
        let (_, tangent) = differentiate_at(matrix)
            .jvp(tangent, |input| {
                let eigenvalues = input.hermitian_eigenvalues()?;
                eigenvalues.mul(&eigenvalues)?.reduce_sum(&[0], None)
            })
            .unwrap();
        assert_eq!(tangent, Array::scalar(-12.0).unwrap());
    }

    #[test]
    fn test_hermitian_eigendecomposition_differentiation_sharding() {
        // The tangents keep the placement of the batch axis of the outputs.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        for batch_sharding in [ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained] {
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
                    Ok(differentiate_at(input).jvp(tangent, |input| input.hermitian_eigendecomposition())?)
                },
                sharded(&[2, 3, 3]),
            )
            .unwrap();
            let output_types = (sharded(&[2, 3]), sharded(&[2, 3, 3]));
            assert_eq!(types, (output_types.clone(), output_types));
        }
    }

    #[test]
    fn test_hermitian_eigendecomposition_differentiation_reverse_mode() {
        // The even powers make the gradient depend on every element of the eigenvectors but not on their signs.
        check_gradient!(
            |input| {
                let (eigenvalues, eigenvectors) = input.hermitian_eigendecomposition()?;
                let eigenvalues = eigenvalues.mul(&eigenvalues)?.mul(&eigenvalues)?.reduce_sum(&[0, 1], None)?;
                let squares = eigenvectors.mul(&eigenvectors)?;
                eigenvalues.add(&squares.mul(&squares)?.reduce_sum(&[0, 1, 2], None)?)
            },
            at = test_matrices(4),
            step = 1e-5,
            tolerance = 1e-5,
        );
        check_gradient!(
            |input| {
                let eigenvalues = input.hermitian_eigenvalues_from_lower_triangle()?;
                eigenvalues.mul(&eigenvalues)?.mul(&eigenvalues)?.reduce_sum(&[0, 1], None)
            },
            at = test_matrices(4),
            step = 1e-5,
            tolerance = 1e-5,
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_differentiation_higher_order() {
        // Differentiating the tangents must not divide by the differences on the diagonal, which are zero.
        check_gradient!(
            |input| {
                let tangent = input.mul(&input)?;
                let (_, (eigenvalues, eigenvectors)) =
                    differentiate_at(input).jvp(tangent, |input| input.hermitian_eigendecomposition())?;
                let eigenvalues = eigenvalues.mul(&eigenvalues)?.reduce_sum(&[0, 1], None)?;
                eigenvalues.add(&eigenvectors.mul(&eigenvectors)?.reduce_sum(&[0, 1, 2], None)?)
            },
            at = test_matrices(3),
            step = 1e-5,
            tolerance = 1e-4,
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_differentiation_rematerialization() {
        // A rematerialized body must compute its primal outputs from primal work alone.
        let function = rematerialize(|input: Tracer<TracingContext<Array, ArrayOperation<Array>>>| {
            let (eigenvalues, eigenvectors) = input.hermitian_eigendecomposition()?;
            let squares = matrix_product(&eigenvectors.mul(&eigenvectors)?, true, &input, false)?;
            let eigenvalues = eigenvalues.mul(&input.hermitian_eigenvalues()?)?.reduce_sum(&[0], None)?;
            squares.mul(&squares)?.reduce_sum(&[0, 1], None)?.add(&eigenvalues)
        });
        check_gradient!(
            |input| function.call(input),
            at = Array::matrix(2, 2, vec![10.0, 12.0, 12.0, 17.0]).unwrap(),
            step = 1e-4,
            tolerance = 1e-5,
        );
    }

    #[test]
    fn test_hermitian_eigendecomposition_array_ir() {
        // Array IR values are decomposed through their array members, both when traced and when concrete.
        let matrix = ArrayIrValue::Array(Array::matrix(2, 2, vec![3.0, 0.0, 0.0, -2.0]).unwrap());
        let eigenvalues = ArrayIrValue::Array(Array::vector(vec![-2.0, 3.0]).unwrap());
        let eigenvectors = ArrayIrValue::Array(Array::matrix(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap());
        assert_eq!(matrix.hermitian_eigendecomposition(), Ok((eigenvalues.clone(), eigenvectors.clone())));
        assert_eq!(matrix.hermitian_eigenvalues(), Ok(eigenvalues.clone()));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |matrix| matrix.hermitian_eigendecomposition(),
            matrix.r#type().into_owned(),
        )
        .unwrap();
        assert_eq!(program.interpret(matrix), Ok((eigenvalues, eigenvectors)));
    }
}
