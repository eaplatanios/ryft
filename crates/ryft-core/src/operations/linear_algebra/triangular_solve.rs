use std::fmt::Display;

use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::{
    Array, ArrayBatch, ArrayBatchingPolicy, ArrayExtentBatchingPolicy, ArrayIrType, ArrayType, Broadcastable, DataType,
    Dimension, NumericArrayElement, Shape, ShardingDimension,
};
use crate::batching::{BatchableOperation, BatchingContext, BatchingDriver, BatchingError};
use crate::contexts::{Context, Domain};
use crate::differentiation::{DifferentiableType, DifferentiationDual, ElementwiseDerivativeAlignment};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{check_count, impl_differentiable_operation};
use crate::operations::Capability;
use crate::operations::arithmetic::{Neg, Sub};
use crate::operations::collectives::parallel_vary::ManualVariationAlignment;
use crate::operations::comparisons::Compare;
use crate::operations::complex::Conjugate;
use crate::operations::constants::fill_like::FillLike;
use crate::operations::constants::iota_like::IotaLike;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::operations::dot::Dot;
use crate::operations::manipulation::broadcasting::Broadcast;
use crate::operations::manipulation::reshaping::Reshape;
use crate::operations::manipulation::transposition::Transpose;
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, ProgramError, RegionInterface, TypeError, Typed, Value,
    ValueDomainDispatch,
};
use crate::tracing::{Tracer, TracingContext};

use super::triangle::{TriangleKind, triangle_mask};
use super::{conjugate, matrix_product, validate_matrix_type};

/// Side of the unknowns `X` on which the coefficients `A` of a [`TriangularSolveOperation`] appear.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriangularSolveSide {
    /// Solves `A X = B`, where each column of `B` is one right-hand side.
    #[default]
    Left,

    /// Solves `X A = B`, where each row of `B` is one right-hand side.
    Right,
}

impl Display for TriangularSolveSide {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Left => formatter.write_str("left"),
            Self::Right => formatter.write_str("right"),
        }
    }
}

/// Function `op` that a [`TriangularSolveOperation`] applies to its coefficients `A`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriangularSolveTransposition {
    /// Uses `A` itself.
    #[default]
    None,

    /// Uses the transpose of `A`, without conjugating it.
    Transpose,

    /// Uses the conjugate transpose of `A`, which is its transpose when its elements are real.
    Adjoint,
}

impl Display for TriangularSolveTransposition {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => formatter.write_str("none"),
            Self::Transpose => formatter.write_str("transpose"),
            Self::Adjoint => formatter.write_str("adjoint"),
        }
    }
}

/// Options of a [`TriangularSolve`]. By default, a solve has its coefficients on the left, reads their diagonal and
/// does not transpose them.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TriangularSolveOptions {
    /// Side of the unknowns on which the coefficients appear.
    side: TriangularSolveSide,

    /// Triangle of the stored coefficients that the solve reads, before any transposition.
    triangle: TriangleKind,

    /// Whether the diagonal of the coefficients is taken to be one instead of being read.
    unit_diagonal: bool,

    /// Transposition that is applied to the coefficients.
    transposition: TriangularSolveTransposition,
}

impl TriangularSolveOptions {
    /// Creates new [`TriangularSolveOptions`] for coefficients that are stored in the provided `triangle`, with the
    /// default value for every other option.
    #[inline]
    pub fn new(triangle: TriangleKind) -> Self {
        Self {
            side: TriangularSolveSide::default(),
            triangle,
            unit_diagonal: false,
            transposition: TriangularSolveTransposition::default(),
        }
    }

    /// Returns these [`TriangularSolveOptions`] with the provided [`TriangularSolveSide`].
    #[inline]
    pub fn with_side(mut self, side: TriangularSolveSide) -> Self {
        self.side = side;
        self
    }

    /// Returns these [`TriangularSolveOptions`] with the provided choice of whether the diagonal of the coefficients
    /// is taken to be one instead of being read.
    #[inline]
    pub fn with_unit_diagonal(mut self, unit_diagonal: bool) -> Self {
        self.unit_diagonal = unit_diagonal;
        self
    }

    /// Returns these [`TriangularSolveOptions`] with the provided [`TriangularSolveTransposition`].
    #[inline]
    pub fn with_transposition(mut self, transposition: TriangularSolveTransposition) -> Self {
        self.transposition = transposition;
        self
    }

    /// Returns the side of the unknowns on which the coefficients appear.
    #[inline]
    pub fn side(&self) -> TriangularSolveSide {
        self.side
    }

    /// Returns the triangle of the stored coefficients that the solve reads, before any transposition.
    #[inline]
    pub fn triangle(&self) -> TriangleKind {
        self.triangle
    }

    /// Returns whether the diagonal of the coefficients is taken to be one instead of being read.
    #[inline]
    pub fn unit_diagonal(&self) -> bool {
        self.unit_diagonal
    }

    /// Returns the transposition that is applied to the coefficients.
    #[inline]
    pub fn transposition(&self) -> TriangularSolveTransposition {
        self.transposition
    }
}

/// Canonical operation name for [`TriangularSolveOperation`].
pub const TRIANGULAR_SOLVE_OPERATION_NAME: &str = "triangular_solve";

/// [`Operation`] that solves `op(A) X = B` or `X op(A) = B` for `X`, where its inputs are the triangular coefficients
/// `A` and the right-hand sides `B`, in that order. Here, `op(A)` is `A`, its transpose or its adjoint, as selected by
/// [`TriangularSolveOptions::transposition`], while [`TriangularSolveOptions::side`] selects the equation. The last two
/// axes of each input hold the rows and columns of each matrix, and any axes before them are batch axes whose extents
/// must be equal. The output has the shape of `B`. This is StableHLO's
/// [`triangular_solve`](https://openxla.org/stablehlo/spec#triangular_solve).
///
/// Only the selected triangle of `A` is read, and its diagonal is read only without
/// [`TriangularSolveOptions::unit_diagonal`], so the other elements never affect the result, even when they are `NaN`.
/// A zero on a diagonal that is read makes the system singular. That is not an error, but its solution generally
/// contains infinite or `NaN` elements.
///
/// Inputs must have the same data type, which must be `f32` or `f64`, and static extents. The matrix axes must be
/// replicated, while the placements of the batch axes combine like those of an elementwise operation. Inputs with
/// reduction state are rejected, and inputs must have matching manual variation.
///
/// Differentiating `op(A) X = B` gives `op(A) dX = dB - op(dA) X`, so forward mode differentiation solves one more
/// system with the same coefficients. Transposition is linear in `B` only, and solves with the transpose of `op(A)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TriangularSolveOperation {
    /// Options of the solve.
    options: TriangularSolveOptions,
}

impl TriangularSolveOperation {
    /// Creates a new [`TriangularSolveOperation`] with the provided `options`.
    #[inline]
    pub fn new(options: TriangularSolveOptions) -> Self {
        Self { options }
    }

    /// Returns the [`TriangularSolveOptions`] of this [`TriangularSolveOperation`].
    #[inline]
    pub fn options(&self) -> TriangularSolveOptions {
        self.options
    }
}

impl Display for TriangularSolveOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for TriangularSolveOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        TRIANGULAR_SOLVE_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 2, TypeError);
        let [coefficients, right_hand_sides] = input_types else { unreachable!() };
        let (order, coefficient_columns) = validate_matrix_type(TRIANGULAR_SOLVE_OPERATION_NAME, coefficients)?;
        let (rows, columns) = validate_matrix_type(TRIANGULAR_SOLVE_OPERATION_NAME, right_hand_sides)?;

        if coefficients.data_type() != right_hand_sides.data_type() {
            return Err(TypeError::invalid(format!(
                "`{}` inputs must have the same data type but got `{}` and `{}`",
                TRIANGULAR_SOLVE_OPERATION_NAME,
                coefficients.data_type(),
                right_hand_sides.data_type(),
            )));
        }

        if order != coefficient_columns {
            return Err(TypeError::invalid(format!(
                "`{TRIANGULAR_SOLVE_OPERATION_NAME}` coefficients must be square matrices but have type \
                 `{coefficients}`",
            )));
        }

        let batch_rank = right_hand_sides.rank() - 2;
        let coefficient_dimensions = coefficients.shape().dimensions();
        let right_hand_side_dimensions = right_hand_sides.shape().dimensions();
        let solved_extent = match self.options.side {
            TriangularSolveSide::Left => rows,
            TriangularSolveSide::Right => columns,
        };
        if coefficients.rank() != right_hand_sides.rank()
            || coefficient_dimensions[..batch_rank] != right_hand_side_dimensions[..batch_rank]
            || order != solved_extent
        {
            return Err(TypeError::invalid(format!(
                "`{}` with coefficients on the {} cannot solve for right-hand sides of shape {} with coefficients of \
                 shape {}",
                TRIANGULAR_SOLVE_OPERATION_NAME,
                self.options.side,
                right_hand_sides.shape(),
                coefficients.shape(),
            )));
        }

        ArrayType::check_matching_manual_variation(TRIANGULAR_SOLVE_OPERATION_NAME, &[coefficients, right_hand_sides])?;

        // Both matrix axes are replicated, so viewing the coefficients at the shape of the right-hand sides lets the
        // elementwise broadcasting rule combine the memory spaces and the placements of the batch axes.
        let coefficients = coefficients.clone().with_shape(right_hand_sides.shape().clone()).with_layout(None);
        let output_type = ArrayType::broadcasted(&[&coefficients, right_hand_sides]).map_err(|error| {
            TypeError::invalid(format!(
                "`{TRIANGULAR_SOLVE_OPERATION_NAME}` inputs have incompatible placements; {error}",
            ))
        })?;

        Ok(vec![output_type])
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // Only the triangle is always rendered. The other options appear when they differ from their defaults.
        OperationFormatter::new(formatter, indentation, TRIANGULAR_SOLVE_OPERATION_NAME)?.bracketed(|operation| {
            if self.options.side != TriangularSolveSide::default() {
                operation.field("side", self.options.side)?;
            }
            operation.field("triangle", self.options.triangle)?;
            if self.options.unit_diagonal {
                operation.field("unit_diagonal", self.options.unit_diagonal)?;
            }
            if self.options.transposition != TriangularSolveTransposition::default() {
                operation.field("transposition", self.options.transposition)?;
            }
            Ok(())
        })
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for TriangularSolveOperation
where
    C::Value: TriangularSolve,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 2, ProgramError);
        Ok(vec![inputs[0].triangular_solve(&inputs[1], self.options)?])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<TriangularSolveOperation>>> PartiallyEvaluatableOperation<C>
    for TriangularSolveOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for TriangularSolveOperation
where
    C::Value: TriangularSolve + Broadcast + Reshape + Transpose,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        _context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        check_count!("input", inputs, 2, ProgramError);
        let (coefficients, right_hand_sides) = (&inputs[0], &inputs[1]);
        let right_hand_sides_type = right_hand_sides.unbatched_type();
        self.infer_output_types(&[coefficients.unbatched_type(), right_hand_sides_type.clone()], &[])?;

        let Some(axis_size) = ArrayBatch::common_batch_size(inputs)? else {
            let solution = coefficients.value().triangular_solve(right_hand_sides.value(), self.options)?;
            return Ok(vec![ArrayBatch::replicated(solution)]);
        };

        // Right-hand sides that share their coefficients are independent, so their mapped axis merges into the axis
        // that already enumerates right-hand sides and the coefficients are not copied. That axis must be replicated,
        // so a mapped axis with any other placement stays a batch axis instead.
        let axis_sharding = ArrayBatch::sharding_for_inputs(inputs)?;
        if coefficients.batch_axis().is_replicated() && axis_sharding == ShardingDimension::Replicated {
            let batch_axis = match self.options.side {
                TriangularSolveSide::Left => right_hand_sides_type.rank() - 1,
                TriangularSolveSide::Right => right_hand_sides_type.rank() - 2,
            };
            let right_hand_sides = right_hand_sides.move_axis(batch_axis)?.into_value();
            let batched_shape = right_hand_sides.r#type().shape().clone();

            let mut merged_dimensions = batched_shape.dimensions().to_vec();
            let right_hand_side_count = right_hand_sides_type.static_shape().unwrap().dimensions()[batch_axis];
            merged_dimensions.remove(batch_axis);
            merged_dimensions[batch_axis] = Dimension::Static(axis_size * right_hand_side_count);

            let right_hand_sides = right_hand_sides.reshape(Shape::new(merged_dimensions))?;
            let solution = coefficients.value().triangular_solve(&right_hand_sides, self.options)?;
            return Ok(vec![ArrayBatch::new(solution.reshape(batched_shape)?, batch_axis)?]);
        }

        let coefficients = coefficients.match_axis(0, axis_size, axis_sharding.clone())?;
        let right_hand_sides = right_hand_sides.match_axis(0, axis_size, axis_sharding)?;
        let solution = coefficients.value().triangular_solve(right_hand_sides.value(), self.options)?;
        Ok(vec![ArrayBatch::new(solution, 0)?])
    }
}

impl_differentiable_operation! {
    TriangularSolveOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType>,
        C::Value: Compare
            + Conjugate
            + Dot
            + ElementwiseDerivativeAlignment<ArrayType>
            + FillLike
            + IotaLike
            + Neg
            + Select
            + Sub
            + TriangularSolve
            + ZeroLike,
        C::Operation: From<TriangularSolveOperation>,
    {
        |operation, context, _driver, inputs| {
            // Differentiating `op(A) X = B` gives `op(A) dX = dB - op(dA) X`, and `X op(A) = B` gives
            // `dX op(A) = dB - X op(dA)`. Both tangents share one solve, which stays separate from the primal solve
            // so that the primal output depends on primal work alone. Two structural-zero tangents need no solve.
            check_count!("input", inputs, 2, ProgramError);
            let options = operation.options();
            let (coefficients, right_hand_sides) = (&inputs[0], &inputs[1]);
            let solution = coefficients.primal().triangular_solve(right_hand_sides.primal(), options)?;
            let tangent_coefficients = context.primal_to_tangent(coefficients.primal().clone())?;

            let product = match coefficients.tangent() {
                MaybeZero::Zero(_) => None,
                MaybeZero::Value(tangent) => {
                    // The solve ignores the other triangle, and it also ignores the diagonal in unit mode,
                    // so changes in those elements must not reach the solution.
                    let offset = match (options.unit_diagonal(), options.triangle()) {
                        (false, _) => 0,
                        (true, TriangleKind::Lower) => -1,
                        (true, TriangleKind::Upper) => 1,
                    };
                    let mask = triangle_mask(&tangent_coefficients, options.triangle(), offset)?;
                    let mut tangent = mask.select(tangent, &tangent.zero_like()?)?;
                    if options.transposition() == TriangularSolveTransposition::Adjoint {
                        tangent = conjugate(&tangent)?;
                    }

                    let is_transposed = options.transposition() != TriangularSolveTransposition::None;
                    let solution = context.primal_to_tangent(solution.clone())?;
                    Some(match options.side() {
                        TriangularSolveSide::Left => matrix_product(&tangent, is_transposed, &solution, false)?,
                        TriangularSolveSide::Right => matrix_product(&solution, false, &tangent, is_transposed)?,
                    })
                }
            };

            let tangent_right_hand_sides = match (right_hand_sides.tangent().as_value(), product) {
                (Some(tangent), Some(product)) => Some(tangent.sub(&product)?),
                (Some(tangent), None) => Some(tangent.clone()),
                (None, Some(product)) => Some(product.neg()?),
                (None, None) => None,
            };
            let tangent_type = solution.r#type().tangent()?;
            let tangent = match tangent_right_hand_sides {
                Some(tangent_right_hand_sides) => {
                    // A product can place its batch axes differently from the solution.
                    let tangent = tangent_coefficients.triangular_solve(&tangent_right_hand_sides, options)?;
                    MaybeZero::Value(tangent.align_tangent(&tangent_type, &tangent)?)
                }
                None => MaybeZero::Zero(tangent_type),
            };

            Ok(vec![DifferentiationDual::new(solution, tangent)?])
        }
    },
    transpose<V, O>
    where
        V: Value<Type = ArrayType>,
        O: Operation<Type = ArrayType> + From<TriangularSolveOperation>,
        Tracer<TracingContext<V, O>>: Conjugate + ElementwiseDerivativeAlignment<ArrayType> + TriangularSolve,
    {
        |operation, context, _driver, inputs, outputs, accumulators| {
            // For known coefficients, the solve applies the inverse of `op(A)` to its right-hand sides, so its
            // transpose applies the inverse of the transpose of `op(A)` to the output cotangent. Cotangents are paired
            // without conjugation, so the transpose of an adjoint solve uses the conjugate of `A` without transposing
            // it, which no transposition mode expresses.
            check_count!("input", inputs, 2, ProgramError);
            check_count!("output", outputs, 1, ProgramError);
            check_count!("accumulator", accumulators, 2, DifferentiationError);
            let coefficients = inputs[0].as_known().ok_or_else(|| ProgramError::InvalidArgument {
                message: format!(
                    "`{TRIANGULAR_SOLVE_OPERATION_NAME}` is not linear in its coefficients and requires known \
                     coefficients",
                ),
            })?;

            let MaybeZero::Value(cotangent) = &outputs[0] else {
                return Ok(());
            };

            if !accumulators[1].is_needed() {
                return Ok(());
            }

            let options = operation.options();
            let (coefficients, transposition) = match options.transposition() {
                TriangularSolveTransposition::None => (coefficients.clone(), TriangularSolveTransposition::Transpose),
                TriangularSolveTransposition::Transpose => (coefficients.clone(), TriangularSolveTransposition::None),
                TriangularSolveTransposition::Adjoint => {
                    (conjugate(coefficients)?, TriangularSolveTransposition::None)
                }
            };
            let contribution = coefficients.triangular_solve(cotangent, options.with_transposition(transposition))?;
            let contribution = contribution.unalign_cotangent(&inputs[1].r#type().cotangent()?)?;

            accumulators[1].accumulate(context, MaybeZero::Value(contribution))
        }
    },
}

/// Represents the ability to solve linear systems whose coefficients are triangular matrices. The receiver holds the
/// coefficients `A`, and the solution `X` of `op(A) X = B` or `X op(A) = B` has the shape of the right-hand sides `B`,
/// where `op(A)` is `A`, its transpose or its adjoint, as selected by [`TriangularSolveTransposition`]. Concrete
/// [`Array`]s solve immediately by substitution, while context-carrying values align their manual variation and bind a
/// [`TriangularSolveOperation`]. Refer to the documentation of [`TriangularSolveOperation`] for the input requirements,
/// the elements that a solve reads and the transform rules.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// The following example solves `A X = B` for two right-hand sides, and then `X Aᵀ = B` for one:
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ProgramError, TriangleKind, TriangularSolve, TriangularSolveOptions, TriangularSolveSide,
/// #     TriangularSolveTransposition,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let coefficients = Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0])?;
/// let options = TriangularSolveOptions::new(TriangleKind::Lower);
/// let right_hand_sides = Array::matrix(2, 2, vec![6.0, 2.0, 11.0, 9.0])?;
/// let solution = coefficients.triangular_solve(&right_hand_sides, options)?;
/// assert_eq!(solution, Array::matrix(2, 2, vec![3.0, 1.0, 2.0, 2.0])?);
///
/// let options = options
///     .with_side(TriangularSolveSide::Right)
///     .with_transposition(TriangularSolveTransposition::Transpose);
/// let solution = coefficients.triangular_solve(&Array::matrix(1, 2, vec![6.0, 11.0])?, options)?;
/// assert_eq!(solution, Array::matrix(1, 2, vec![3.0, 2.0])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait TriangularSolve<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the solution of the triangular systems whose coefficients are `self`. Refer to the documentation of this
    /// trait for more information.
    ///
    /// # Parameters
    ///
    ///   - `right_hand_sides`: Right-hand sides `B` of the systems. They are the columns of each matrix when the
    ///     coefficients are on the left, and its rows when the coefficients are on the right.
    ///   - `options`: [`TriangularSolveOptions`] of the solve.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the inputs violate the requirements documented on [`TriangularSolveOperation`],
    /// or if the context of `self` fails to bind the solve.
    fn triangular_solve(&self, right_hand_sides: &Self, options: TriangularSolveOptions) -> Result<Self, ProgramError>;
}

impl TriangularSolve for Array {
    fn triangular_solve(&self, right_hand_sides: &Self, options: TriangularSolveOptions) -> Result<Self, ProgramError> {
        let input_types = [self.r#type().into_owned(), right_hand_sides.r#type().into_owned()];
        let output_type = TriangularSolveOperation::new(options).infer_output_types(&input_types, &[])?.remove(0);

        // Type inference accepts only these two data types.
        match output_type.data_type() {
            DataType::F32 => self.triangular_solve_elements::<f32>(right_hand_sides, options, output_type),
            _ => self.triangular_solve_elements::<f64>(right_hand_sides, options, output_type),
        }
    }
}

impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Operation: From<TriangularSolveOperation>>,
        > + ManualVariationAlignment<ArrayType>,
> TriangularSolve<ArrayType> for V
{
    fn triangular_solve(&self, right_hand_sides: &Self, options: TriangularSolveOptions) -> Result<Self, ProgramError> {
        let inputs = ManualVariationAlignment::align_manual_variation(&[self.clone(), right_hand_sides.clone()])?;
        let mut outputs = self.domain().bind(TriangularSolveOperation::new(options), Vec::new(), &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl Array {
    /// Solves the triangular systems whose coefficients are this array by substitution. The inputs must have the
    /// element type `T` and must be valid inputs of a [`TriangularSolveOperation`] with the provided `options`,
    /// whose output type is `output_type`.
    fn triangular_solve_elements<T: NumericArrayElement>(
        &self,
        right_hand_sides: &Self,
        options: TriangularSolveOptions,
        output_type: ArrayType,
    ) -> Result<Self, ProgramError> {
        let shape = output_type.static_shape().unwrap();
        let [batch_dimensions @ .., rows, columns] = shape.dimensions() else { unreachable!() };
        let (rows, columns) = (*rows, *columns);
        let coefficients = self.elements::<T>()?;
        let mut solution = right_hand_sides.elements::<T>()?;

        // Transposing both sides of `X op(A) = B` puts its coefficients on the left, so every solve is a left solve
        // with either `A` or its transpose. Transposing `A` also exchanges its triangles. Elements are real, so an
        // adjoint is a transpose.
        let is_left = options.side() == TriangularSolveSide::Left;
        let is_transposed = (options.transposition() != TriangularSolveTransposition::None) == is_left;
        let is_lower = (options.triangle() == TriangleKind::Lower) != is_transposed;

        // The element of unknown `i` for right-hand side `k` is at `i * unknown_stride + k * right_hand_side_stride`.
        let (order, unknown_stride, right_hand_side_count, right_hand_side_stride) =
            if is_left { (rows, columns, columns, 1) } else { (columns, 1, rows, columns) };

        for batch in 0..batch_dimensions.iter().product() {
            let coefficients = &coefficients[(batch * order * order)..((batch + 1) * order * order)];
            let coefficient = |row: usize, column: usize| {
                if is_transposed { coefficients[column * order + row] } else { coefficients[row * order + column] }
            };
            let solution = &mut solution[(batch * rows * columns)..((batch + 1) * rows * columns)];

            // Lower triangular systems determine their unknowns from first to last, and upper ones from last to first.
            let unknown_at = |step: usize| if is_lower { step } else { order - 1 - step };
            for step in 0..order {
                let unknown = unknown_at(step);

                // Subtract the contributions of the unknowns that are already determined.
                for solved in (0..step).map(unknown_at) {
                    let factor = coefficient(unknown, solved);
                    for right_hand_side in 0..right_hand_side_count {
                        let offset = right_hand_side * right_hand_side_stride;
                        let contribution = factor.mul(solution[solved * unknown_stride + offset])?;
                        let index = unknown * unknown_stride + offset;
                        solution[index] = solution[index].sub(contribution)?;
                    }
                }

                if !options.unit_diagonal() {
                    let divisor = coefficient(unknown, unknown);
                    for right_hand_side in 0..right_hand_side_count {
                        let index = unknown * unknown_stride + right_hand_side * right_hand_side_stride;
                        solution[index] = solution[index].div(divisor)?;
                    }
                }
            }
        }

        Self::from_elements(output_type, &solution)
    }
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        ArrayIrOperation, ArrayIrValue, ArrayOperation, LogicalMesh, MeshAxis, MeshAxisType, Sharding,
    };
    use crate::axes::NamedAxis;
    use crate::batching::{BatchAxis, batch};
    use crate::contexts::{EagerContext, StagingContext};
    use crate::differentiation::{
        DifferentiationError, TransposableOperation, TranspositionContext, differentiate_at, rematerialize,
    };
    use crate::macros::{
        check_gradient, check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_transposition, check_operation_type_inference,
    };
    use crate::operations::arithmetic::{Add, Mul};
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::operations::reductions::Reduce;
    use crate::operations::sharding::reshard::RESHARD_OPERATION_NAME;
    use crate::parameters::Placeholder;
    use crate::partial::PartialValue;
    use crate::programs::{EmptyRegionDriver, ProgramBuilder};
    use crate::tracing::{DomainTracingContext, Trace};

    use super::*;

    /// Returns every combination of [`TriangularSolveOptions`].
    fn all_options() -> Vec<TriangularSolveOptions> {
        let mut all_options = Vec::new();
        for side in [TriangularSolveSide::Left, TriangularSolveSide::Right] {
            for triangle in [TriangleKind::Lower, TriangleKind::Upper] {
                for unit_diagonal in [false, true] {
                    for transposition in [
                        TriangularSolveTransposition::None,
                        TriangularSolveTransposition::Transpose,
                        TriangularSolveTransposition::Adjoint,
                    ] {
                        all_options.push(
                            TriangularSolveOptions::new(triangle)
                                .with_side(side)
                                .with_unit_diagonal(unit_diagonal)
                                .with_transposition(transposition),
                        );
                    }
                }
            }
        }
        all_options
    }

    #[test]
    fn test_triangular_solve_side() {
        assert_eq!(TriangularSolveSide::default(), TriangularSolveSide::Left);
        assert_eq!(TriangularSolveSide::Left.to_string(), "left");
        assert_eq!(TriangularSolveSide::Right.to_string(), "right");
    }

    #[test]
    fn test_triangular_solve_transposition_mode() {
        assert_eq!(TriangularSolveTransposition::default(), TriangularSolveTransposition::None);
        assert_eq!(TriangularSolveTransposition::None.to_string(), "none");
        assert_eq!(TriangularSolveTransposition::Transpose.to_string(), "transpose");
        assert_eq!(TriangularSolveTransposition::Adjoint.to_string(), "adjoint");
    }

    #[test]
    fn test_triangular_solve_options() {
        let options = TriangularSolveOptions::new(TriangleKind::Upper);
        assert_eq!(options.side(), TriangularSolveSide::Left);
        assert_eq!(options.triangle(), TriangleKind::Upper);
        assert!(!options.unit_diagonal());
        assert_eq!(options.transposition(), TriangularSolveTransposition::None);

        let options = options
            .with_side(TriangularSolveSide::Right)
            .with_unit_diagonal(true)
            .with_transposition(TriangularSolveTransposition::Adjoint);
        assert_eq!(options.side(), TriangularSolveSide::Right);
        assert_eq!(options.triangle(), TriangleKind::Upper);
        assert!(options.unit_diagonal());
        assert_eq!(options.transposition(), TriangularSolveTransposition::Adjoint);
    }

    #[test]
    fn test_triangular_solve() {
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let operation = TriangularSolveOperation::new(options);
        assert_eq!(operation.name(), TRIANGULAR_SOLVE_OPERATION_NAME);
        assert_eq!(operation.options(), options);
        assert_eq!(operation.to_string(), "triangular_solve [triangle=lower]");

        // A solve stages as one instruction, which renders the options that differ from their defaults.
        let options = TriangularSolveOptions::new(TriangleKind::Upper)
            .with_side(TriangularSolveSide::Right)
            .with_unit_diagonal(true)
            .with_transposition(TriangularSolveTransposition::Transpose);
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let coefficients = builder.add_input(ArrayType::new_static(DataType::F64, [2, 2]));
        let right_hand_sides = builder.add_input(ArrayType::new_static(DataType::F64, [3, 2]));
        let outputs = builder
            .add_instruction(
                TriangularSolveOperation::new(options),
                Vec::new(),
                vec![coefficients, right_hand_sides],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2], %1:f64[3, 2] .
                let %2:f64[3, 2] = \
                        triangular_solve [side=right, triangle=upper, unit_diagonal=true, transposition=transpose] %0 %1
                in (%2)"
            },
        );
    }

    #[test]
    fn test_triangular_solve_operation_serialization() {
        for operation in all_options().into_iter().map(TriangularSolveOperation::new) {
            let encoded = serde_json::to_value(operation).unwrap();
            assert_eq!(serde_json::from_value::<TriangularSolveOperation>(encoded).unwrap(), operation);
        }

        let options = TriangularSolveOptions::new(TriangleKind::Upper)
            .with_side(TriangularSolveSide::Right)
            .with_unit_diagonal(true)
            .with_transposition(TriangularSolveTransposition::Adjoint);
        let mut encoded = serde_json::to_value(TriangularSolveOperation::new(options)).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({
                "options": {
                    "side": "Right",
                    "triangle": "Upper",
                    "unit_diagonal": true,
                    "transposition": "Adjoint",
                },
            }),
        );

        // Unknown fields are rejected during deserialization.
        encoded["options"]["extra"] = serde_json::json!(true);
        assert!(serde_json::from_value::<TriangularSolveOperation>(encoded).is_err());
    }

    #[test]
    fn test_triangular_solve_type_inference() {
        let matrix = |rows, columns| ArrayType::new_static(DataType::F64, [rows, columns]);
        check_operation_type_inference!(
            operation = TriangularSolveOperation::new(TriangularSolveOptions::new(TriangleKind::Lower)),
            cases = [
                {
                    type = ArrayType,
                    input_types = [matrix(3, 3), matrix(3, 2)],
                    output_types = [matrix(3, 2)],
                },
                {
                    input_types = [matrix(0, 0), matrix(0, 2)],
                    output_types = [matrix(0, 2)],
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::F32, [4, 5, 3, 3]),
                        ArrayType::new_static(DataType::F32, [4, 5, 3, 1]),
                    ],
                    output_types = [ArrayType::new_static(DataType::F32, [4, 5, 3, 1])],
                },
                {
                    input_types = [matrix(3, 3)],
                    error = "expected 2 inputs but got 1",
                },
                // Both inputs must be supported matrices.
                {
                    input_types = [
                        ArrayType::new_static(DataType::F16, [3, 3]),
                        ArrayType::new_static(DataType::F16, [3, 2]),
                    ],
                    error = "`triangular_solve` supports only `f32` and `f64` inputs but got `f16`",
                },
                {
                    input_types = [matrix(3, 3), ArrayType::new_static(DataType::F64, [3])],
                    error = "`triangular_solve` inputs must have at least 2 dimensions but got an input of type \
                             `f64[3]`",
                },
                {
                    input_types = [matrix(3, 3), ArrayType::new_static(DataType::F32, [3, 2])],
                    error = "`triangular_solve` inputs must have the same data type but got `f64` and `f32`",
                },
                {
                    input_types = [matrix(3, 2), matrix(3, 2)],
                    error = "`triangular_solve` coefficients must be square matrices but have type `f64[3, 2]`",
                },
                {
                    input_types = [matrix(3, 3), matrix(2, 3)],
                    error = "`triangular_solve` with coefficients on the left cannot solve for right-hand sides of \
                             shape [2, 3] with coefficients of shape [3, 3]",
                },
                {
                    input_types = [matrix(3, 3), ArrayType::new_static(DataType::F64, [4, 3, 2])],
                    error = "`triangular_solve` with coefficients on the left cannot solve for right-hand sides of \
                             shape [4, 3, 2] with coefficients of shape [3, 3]",
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::F64, [1, 3, 3]),
                        ArrayType::new_static(DataType::F64, [4, 3, 2]),
                    ],
                    error = "`triangular_solve` with coefficients on the left cannot solve for right-hand sides of \
                             shape [4, 3, 2] with coefficients of shape [1, 3, 3]",
                },
            ],
        );
        check_operation_type_inference!(
            operation = TriangularSolveOperation::new(
                TriangularSolveOptions::new(TriangleKind::Lower).with_side(TriangularSolveSide::Right),
            ),
            cases = [
                {
                    input_types = [matrix(3, 3), matrix(2, 3)],
                    output_types = [matrix(2, 3)],
                },
                {
                    input_types = [matrix(3, 3), matrix(3, 2)],
                    error = "`triangular_solve` with coefficients on the right cannot solve for right-hand sides of \
                             shape [3, 2] with coefficients of shape [3, 3]",
                },
            ],
        );
    }

    #[test]
    fn test_triangular_solve_type_inference_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("z", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let coefficients = ArrayType::new_static(DataType::F64, [2, 2, 2]);
        let right_hand_sides = ArrayType::new_static(DataType::F64, [2, 2, 4]);
        let sharded = |r#type: &ArrayType, axis: usize, name: &str| {
            let mut dimensions = vec![ShardingDimension::Replicated; 3];
            dimensions[axis] = ShardingDimension::sharded([name]);
            r#type.clone().with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap()).unwrap()
        };
        let varying = Sharding::replicated(mesh.clone(), 3).with_varying_manual_axes(["z"]).unwrap();
        let operation = TriangularSolveOperation::new(TriangularSolveOptions::new(TriangleKind::Lower));
        check_operation_type_inference!(
            operation = operation,
            cases = [
                // The batch axis of the output is sharded when that of either input is.
                {
                    input_types = [sharded(&coefficients, 0, "x"), right_hand_sides.clone()],
                    output_types = [sharded(&right_hand_sides, 0, "x")],
                },
                {
                    input_types = [coefficients.clone(), sharded(&right_hand_sides, 0, "x")],
                    output_types = [sharded(&right_hand_sides, 0, "x")],
                },
                {
                    input_types = [coefficients.clone().with_sharding(varying).unwrap(), right_hand_sides.clone()],
                    error = "`triangular_solve` inputs must have matching varying manual axes; insert `parallel_vary` \
                             on the inputs that lack an axis, as `align_manual_variation` does",
                },
            ],
        );
        assert!(matches!(
            operation.infer_output_types(&[sharded(&coefficients, 0, "x"), sharded(&right_hand_sides, 0, "y")], &[]),
            Err(TypeError::Invalid { message, .. })
                if message.starts_with("`triangular_solve` inputs have incompatible placements"),
        ));
    }

    #[test]
    fn test_triangular_solve_interpretation() {
        // Every solve must recover the unknowns that produced its right-hand sides, which are products with the
        // matrix that the options describe. The elements that the options exclude are `NaN` in the coefficients of the
        // solve, so reading any of them would spoil the solution. All values are exactly representable.
        let elements = [2.0, 3.0, -1.0, 1.0, 4.0, 5.0, -3.0, 6.0, 8.0];
        for options in all_options() {
            let is_active = |row: usize, column: usize| match options.triangle() {
                TriangleKind::Lower => row > column,
                TriangleKind::Upper => row < column,
            };
            let mut stored = elements;
            let mut effective = elements;
            for (index, (stored, effective)) in stored.iter_mut().zip(effective.iter_mut()).enumerate() {
                let (row, column) = (index / 3, index % 3);
                if row == column && options.unit_diagonal() {
                    (*stored, *effective) = (f64::NAN, 1.0);
                } else if row != column && !is_active(row, column) {
                    (*stored, *effective) = (f64::NAN, 0.0);
                }
            }
            let coefficients = Array::matrix(3, 3, stored.to_vec()).unwrap();
            let effective = Array::matrix(3, 3, effective.to_vec()).unwrap();

            let is_transposed = options.transposition() != TriangularSolveTransposition::None;
            let unknowns = [1.0, -2.0, 3.0, 5.0, 0.0, -4.0].to_vec();
            let (solution, right_hand_sides) = match options.side() {
                TriangularSolveSide::Left => {
                    let solution = Array::matrix(3, 2, unknowns).unwrap();
                    let right_hand_sides = matrix_product(&effective, is_transposed, &solution, false).unwrap();
                    (solution, right_hand_sides)
                }
                TriangularSolveSide::Right => {
                    let solution = Array::matrix(2, 3, unknowns).unwrap();
                    let right_hand_sides = matrix_product(&solution, false, &effective, is_transposed).unwrap();
                    (solution, right_hand_sides)
                }
            };

            for data_type in [DataType::F32, DataType::F64] {
                let coefficients = coefficients.convert_element_type(data_type).unwrap();
                let right_hand_sides = right_hand_sides.convert_element_type(data_type).unwrap();
                assert_eq!(
                    coefficients.triangular_solve(&right_hand_sides, options),
                    Ok(solution.convert_element_type(data_type).unwrap()),
                    "{options:?} at {data_type}",
                );
            }
        }

        // The eager implementation validates its inputs through type inference.
        let matrix = Array::matrix(1, 1, vec![1.0]).unwrap();
        assert_eq!(
            matrix.triangular_solve(
                &Array::vector(vec![1.0]).unwrap(),
                TriangularSolveOptions::new(TriangleKind::Lower),
            ),
            Err(TypeError::invalid(
                "`triangular_solve` inputs must have at least 2 dimensions but got an input of type `f64[1]`",
            )
            .into()),
        );
    }

    #[test]
    fn test_triangular_solve_interpretation_batches() {
        // Every matrix of a batch is solved independently. The two systems are `2 x = 6, x + 4 y = 11` and
        // `x = 5, 3 x + 5 y = 5`.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let matrices = |rows: usize, columns: usize, elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, [2, rows, columns]), elements).unwrap()
        };
        assert_eq!(
            matrices(2, 2, &[2.0, 0.0, 1.0, 4.0, 1.0, 0.0, 3.0, 5.0])
                .triangular_solve(&matrices(2, 1, &[6.0, 11.0, 5.0, 5.0]), options),
            Ok(matrices(2, 1, &[3.0, 2.0, 5.0, -2.0])),
        );
    }

    #[test]
    fn test_triangular_solve_interpretation_empty() {
        // A system without unknowns, right-hand sides or batch items has an empty solution of the expected shape.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        for (coefficients_shape, right_hand_sides_shape) in
            [([1, 0, 0], [1, 0, 2]), ([1, 2, 2], [1, 2, 0]), ([0, 2, 2], [0, 2, 3])]
        {
            let coefficients =
                Array::from_fn_elements(ArrayType::new_static(DataType::F64, coefficients_shape), |_| Ok(1.0f64))
                    .unwrap();
            let right_hand_sides =
                Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, right_hand_sides_shape), &[]).unwrap();
            assert_eq!(coefficients.triangular_solve(&right_hand_sides, options), Ok(right_hand_sides));
        }
    }

    #[test]
    fn test_triangular_solve_interpretation_singular() {
        // A zero on the diagonal divides by zero instead of returning an error, unless the diagonal is not read.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let coefficients = Array::matrix(2, 2, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
        let right_hand_sides = Array::matrix(2, 1, vec![1.0, 1.0]).unwrap();
        assert_eq!(
            coefficients.triangular_solve(&right_hand_sides, options),
            Ok(Array::matrix(2, 1, vec![f64::INFINITY, f64::NEG_INFINITY]).unwrap()),
        );
        assert_eq!(
            coefficients.triangular_solve(&right_hand_sides, options.with_unit_diagonal(true)),
            Ok(Array::matrix(2, 1, vec![1.0, 0.0]).unwrap()),
        );
    }

    #[test]
    fn test_triangular_solve_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let invariant_type = ArrayType::new_static(DataType::F64, [2, 2])
            .with_sharding(Sharding::replicated(mesh.clone(), 2))
            .unwrap();
        let varying_type = ArrayType::new_static(DataType::F64, [2, 2])
            .with_sharding(Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let trace = |function: fn(
            Vec<Tracer<TracingContext<Array, ArrayOperation<Array>>>>,
            TriangularSolveOptions,
        )
            -> Result<Tracer<TracingContext<Array, ArrayOperation<Array>>>, ProgramError>,
                     input_types: Vec<ArrayType>| {
            let axis = NamedAxis::Mesh { mesh: mesh.clone(), axis: 0, size: 2, checks_manual_variation: true };
            let (output_type, program) =
                DomainTracingContext::<EagerContext<Array, ArrayOperation<Array>>>::trace_with_named_axes(
                    |inputs| function(inputs, options),
                    input_types,
                    vec![("x".to_string(), axis)],
                )
                .unwrap();
            let names = program.instructions().iter().map(|instruction| instruction.operation().name());
            (output_type, names.collect::<Vec<_>>())
        };

        // Traced values align their manual variation before binding the solve.
        assert_eq!(
            trace(
                |inputs, options| inputs[0].triangular_solve(&inputs[1], options),
                vec![varying_type.clone(), invariant_type.clone()],
            ),
            (varying_type.clone(), vec!["parallel_vary", "triangular_solve"]),
        );

        // The constants that mask the coefficient tangent vary like the coefficients.
        let (output_type, names) = trace(
            |inputs, options| {
                let [coefficients, tangent] = inputs.try_into().unwrap();
                let (_, tangent) = differentiate_at(coefficients)
                    .jvp(tangent, |coefficients| coefficients.triangular_solve(&coefficients, options))?;
                Ok(tangent)
            },
            vec![varying_type.clone(), varying_type.clone()],
        );
        assert_eq!(output_type, varying_type);
        assert!(!names.contains(&"parallel_vary"));
    }

    #[test]
    fn test_triangular_solve_partial_evaluation() {
        let coefficients = Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0]).unwrap();
        let right_hand_sides = Array::matrix(2, 1, vec![6.0, 11.0]).unwrap();
        let solution = Array::matrix(2, 1, vec![3.0, 2.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = TriangularSolveOperation::new(TriangularSolveOptions::new(TriangleKind::Lower)),
            cases = [
                {
                    inputs = [(@known, coefficients.clone()), (@known, right_hand_sides.clone())],
                    outputs = [(@known, solution.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [
                        (@known, coefficients),
                        (@unknown(
                            type = right_hand_sides.r#type().into_owned(),
                            replay = right_hand_sides.clone(),
                        )),
                    ],
                    outputs = [(@residual, solution)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_triangular_solve_batching() {
        // The first system is `2 x = b₀, x + 4 y = b₁` and the second one is `x = b₀, 3 x + 5 y = b₁`.
        let coefficients = Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0]).unwrap();
        let array = |shape: &[usize], elements: &[f64]| {
            Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), elements).unwrap()
        };
        let mapped_coefficients = array(&[2, 2, 2], &[2.0, 0.0, 1.0, 4.0, 1.0, 0.0, 3.0, 5.0]);
        let right_hand_sides = array(&[2, 1], &[6.0, 11.0]);
        check_operation_batching!(
            @exact,
            operation = TriangularSolveOperation::new(TriangularSolveOptions::new(TriangleKind::Lower)),
            axis_size = 2,
            cases = [
                {
                    inputs = [
                        (@mapped(axis = 0), mapped_coefficients.clone()),
                        (@mapped(axis = 2), array(&[2, 1, 2], &[6.0, 5.0, 11.0, 5.0])),
                    ],
                    outputs = [(@mapped(axis = 0), array(&[2, 2, 1], &[3.0, 2.0, 5.0, -2.0]))],
                },
                {
                    inputs = [(@mapped(axis = 0), mapped_coefficients), (@replicated, right_hand_sides.clone())],
                    outputs = [(@mapped(axis = 0), array(&[2, 2, 1], &[3.0, 2.0, 6.0, -1.4]))],
                },
                // Shared coefficients solve for the columns of every batch item at once. The columns of the two batch
                // items are `[6, 11], [2, 9]` and `[4, 6], [0, 8]`.
                {
                    inputs = [
                        (@replicated, coefficients.clone()),
                        (@mapped(axis = 0), array(&[2, 2, 2], &[6.0, 2.0, 11.0, 9.0, 4.0, 0.0, 6.0, 8.0])),
                    ],
                    outputs = [(@mapped(axis = 1), array(&[2, 2, 2], &[3.0, 1.0, 2.0, 0.0, 2.0, 2.0, 1.0, 2.0]))],
                },
                {
                    inputs = [(@replicated, coefficients.clone()), (@replicated, right_hand_sides)],
                    outputs = [(@replicated, array(&[2, 1], &[3.0, 2.0]))],
                },
            ],
        );

        // Shared coefficients on the right solve for the rows of every batch item at once, so with the coefficients
        // transposed, the rows below solve the same systems as the columns above.
        check_operation_batching!(
            @exact,
            operation = TriangularSolveOperation::new(
                TriangularSolveOptions::new(TriangleKind::Lower)
                    .with_side(TriangularSolveSide::Right)
                    .with_transposition(TriangularSolveTransposition::Transpose),
            ),
            axis_size = 2,
            cases = [{
                inputs = [
                    (@replicated, coefficients),
                    (@mapped(axis = 1), array(&[2, 2, 2], &[6.0, 11.0, 4.0, 6.0, 2.0, 9.0, 0.0, 8.0])),
                ],
                outputs = [(@mapped(axis = 0), array(&[2, 2, 2], &[3.0, 2.0, 1.0, 2.0, 2.0, 1.0, 0.0, 2.0]))],
            }],
        );
    }

    #[test]
    fn test_triangular_solve_batching_shared_coefficients() {
        // The mapped axis merges into the columns of the right-hand sides, after any existing batch axes, so the
        // coefficients are not broadcast.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let batch_solve = |sharding: Option<Sharding>| {
            let mut right_hand_sides_type = ArrayType::new_static(DataType::F64, [4, 3, 2, 5]);
            if let Some(sharding) = sharding {
                right_hand_sides_type = right_hand_sides_type.with_sharding(sharding).unwrap();
            }
            let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
                |inputs: Vec<_>| {
                    let [coefficients, right_hand_sides]: [_; 2] = inputs.try_into().unwrap();
                    Ok(batch(
                        |(coefficients, right_hand_sides): (_, _)| {
                            TriangularSolve::triangular_solve(&coefficients, &right_hand_sides, options)
                        },
                        (coefficients, right_hand_sides),
                        (BatchAxis::replicated(), BatchAxis::new(0)),
                        BatchAxis::new(0),
                        None,
                    )
                    .unwrap())
                },
                vec![ArrayType::new_static(DataType::F64, [3, 2, 2]), right_hand_sides_type],
            )
            .unwrap();
            program.to_string()
        };
        assert_eq!(
            batch_solve(None),
            indoc! {"
                lambda %0:f64[3, 2, 2], %1:f64[4, 3, 2, 5] .
                let %2:f64[3, 2, 4, 5] = transpose [permutation=[1, 2, 0, 3]] %1
                    %3:f64[3, 2, 20] = reshape [shape=[3, 2, 20]] %2
                    %4:f64[3, 2, 20] = triangular_solve [triangle=lower] %0 %3
                    %5:f64[3, 2, 4, 5] = reshape [shape=[3, 2, 4, 5]] %4
                    %6:f64[4, 3, 2, 5] = transpose [permutation=[2, 0, 1, 3]] %5
                in (%6)"
            },
        );

        // A mapped axis with any other placement cannot merge into the columns, because matrix axes must be replicated,
        // so it stays a batch axis and the coefficients are broadcast.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        for axis_sharding in [ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained] {
            let mut dimensions = vec![ShardingDimension::Replicated; 4];
            dimensions[0] = axis_sharding;
            let sharding = Sharding::new(mesh.clone(), dimensions).unwrap();
            assert_eq!(
                batch_solve(Some(sharding.clone())),
                formatdoc! {"
                    lambda %0:f64[3, 2, 2], %1:f64[4, 3, 2, 5][sharding={sharding}] .
                    let %2:f64[4, 3, 2, 2] = broadcast [output_type=f64[4, 3, 2, 2], output_axes=[1, 2, 3]] %0
                        %3:f64[4, 3, 2, 5][sharding={sharding}] = triangular_solve [triangle=lower] %2 %1
                    in (%3)"
                },
            );
        }
    }

    #[test]
    fn test_triangular_solve_differentiation() {
        // The tangent solves `A dX = dB - dA X`, where `dA` keeps only the triangle that the solve reads. Here
        // `X = [3, 2]`, so `dB - dA X = [1 - 3, 0 - (6 - 2)] = [-2, -4]`.
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = TriangularSolveOperation::new(TriangularSolveOptions::new(TriangleKind::Lower)),
            cases = [{
                primals = [
                    Array::matrix(2, 2, vec![2.0, 7.0, 1.0, 4.0]).unwrap(),
                    Array::matrix(2, 1, vec![6.0, 11.0]).unwrap(),
                ],
                tangents = [
                    Array::matrix(2, 2, vec![1.0, 9.0, 2.0, -1.0]).unwrap(),
                    Array::matrix(2, 1, vec![1.0, 0.0]).unwrap(),
                ],
                primal_outputs = [Array::matrix(2, 1, vec![3.0, 2.0]).unwrap()],
                tangent_outputs = [Array::matrix(2, 1, vec![-1.0, -0.75]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[2, 2], %1:f64[2, 1], %2:f64[2, 2], %3:f64[2, 1] .
                    let %4:f64[2, 1] = triangular_solve [triangle=lower] %0 %1
                        %5:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %6:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %7:bool[2, 2] = compare [direction=LessThanOrEqual] %6 %5
                        %8:f64[2, 2] = zero [type=f64[2, 2]]
                        %9:f64[2, 2] = select %7 %2 %8
                        %10:f64[2, 1] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %9 %4
                        %11:f64[2, 1] = sub %3 %10
                        %12:f64[2, 1] = triangular_solve [triangle=lower] %0 %11
                    in (%4, %12)
                "},
            }],
        );

        // Coefficients on the right multiply the solution on the right, the product contracts the other axis of a
        // transposed tangent, and the diagonal of the tangent is dropped when the diagonal is not read. Here
        // `X = [3, 1]`, so `dB - X dAᵀ = [0 - 10, 1 - 0]`.
        check_operation_differentiation!(
            @approx(step = 1e-4, epsilon = 1e-6),
            operation = TriangularSolveOperation::new(
                TriangularSolveOptions::new(TriangleKind::Upper)
                    .with_side(TriangularSolveSide::Right)
                    .with_unit_diagonal(true)
                    .with_transposition(TriangularSolveTransposition::Transpose),
            ),
            cases = [{
                primals = [
                    Array::matrix(2, 2, vec![5.0, 2.0, 7.0, 3.0]).unwrap(),
                    Array::matrix(1, 2, vec![5.0, 1.0]).unwrap(),
                ],
                tangents = [
                    Array::matrix(2, 2, vec![1.0, 10.0, 1.0, 1.0]).unwrap(),
                    Array::matrix(1, 2, vec![0.0, 1.0]).unwrap(),
                ],
                primal_outputs = [Array::matrix(1, 2, vec![3.0, 1.0]).unwrap()],
                tangent_outputs = [Array::matrix(1, 2, vec![-12.0, 1.0]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[2, 2], %1:f64[1, 2], %2:f64[2, 2], %3:f64[1, 2] .
                    let %4:f64[1, 2] = \
                            triangular_solve [side=right, triangle=upper, unit_diagonal=true, transposition=transpose] \
                            %0 %1
                        %5:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                        %6:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                        %7:i64[2, 2] = sub %6 %5
                        %8:i64[] = constant [value=1]
                        %9:i64[2, 2] = broadcast [output_type=i64[2, 2], output_axes=[]] %8
                        %10:bool[2, 2] = compare [direction=GreaterThanOrEqual] %7 %9
                        %11:f64[2, 2] = zero [type=f64[2, 2]]
                        %12:f64[2, 2] = select %10 %2 %11
                        %13:f64[1, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                        ] %4 %12
                        %14:f64[1, 2] = sub %3 %13
                        %15:f64[1, 2] = \
                            triangular_solve [side=right, triangle=upper, unit_diagonal=true, transposition=transpose] \
                            %0 %14
                    in (%4, %15)
                "},
            }],
        );
    }

    #[test]
    fn test_triangular_solve_differentiation_structural_zeros() {
        // Constant coefficients need no product, and constant right-hand sides negate the product instead of
        // subtracting it from zeros.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let matrix_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let constant = Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0]).unwrap();
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| {
                let tangent = input.clone();
                let (_, tangent) = differentiate_at(input)
                    .jvp(tangent, |input| input.domain().lift(constant.clone())?.triangular_solve(&input, options))?;
                Ok(tangent)
            },
            matrix_type.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = const [[2.0, 0.0], [1.0, 4.0]]
                    %2:f64[2, 2] = triangular_solve [triangle=lower] %1 %0
                    %3:f64[2, 2] = triangular_solve [triangle=lower] %1 %0
                in (%3)"
            },
        );
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input| {
                let tangent = input.clone();
                let (_, tangent) = differentiate_at(input)
                    .jvp(tangent, |input| input.triangular_solve(&input.domain().lift(constant.clone())?, options))?;
                Ok(tangent)
            },
            matrix_type,
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = const [[2.0, 0.0], [1.0, 4.0]]
                    %2:f64[2, 2] = triangular_solve [triangle=lower] %0 %1
                    %3:i64[2, 2] = iota [type=i64[2, 2], dimension=0]
                    %4:i64[2, 2] = iota [type=i64[2, 2], dimension=1]
                    %5:bool[2, 2] = compare [direction=LessThanOrEqual] %4 %3
                    %6:f64[2, 2] = zero [type=f64[2, 2]]
                    %7:f64[2, 2] = select %5 %0 %6
                    %8:f64[2, 2] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %7 %2
                    %9:f64[2, 2] = neg %8
                    %10:f64[2, 2] = triangular_solve [triangle=lower] %0 %9
                in (%10)"
            },
        );
    }

    #[test]
    fn test_triangular_solve_differentiation_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_types = |coefficients: ShardingDimension, right_hand_sides: ShardingDimension| {
            [([2, 2, 2], coefficients), ([2, 2, 1], right_hand_sides)]
                .into_iter()
                .map(|(shape, batch_sharding)| {
                    let dimensions = vec![batch_sharding, ShardingDimension::Replicated, ShardingDimension::Replicated];
                    ArrayType::new_static(DataType::F64, shape)
                        .with_sharding(Sharding::new(mesh.clone(), dimensions).unwrap())
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let options = TriangularSolveOptions::new(TriangleKind::Lower);

        // The product places its batch axis like the coefficients here, so the tangent is resharded to match the
        // unconstrained solution.
        let types = input_types(ShardingDimension::Replicated, ShardingDimension::Unconstrained);
        let (tangent_type, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<_>| {
                let [coefficients, right_hand_sides]: [_; 2] = inputs.try_into().unwrap();
                let (_, tangent) = differentiate_at(coefficients.clone()).with_captures(right_hand_sides).jvp(
                    coefficients,
                    |coefficients, right_hand_sides| {
                        TriangularSolve::triangular_solve(&coefficients, &right_hand_sides, options)
                    },
                )?;
                Ok(tangent)
            },
            types.clone(),
        )
        .unwrap();
        assert_eq!(tangent_type, types[1]);
        assert_eq!(program.instructions().last().unwrap().operation().name(), RESHARD_OPERATION_NAME);

        // Sharded coefficients shard the solution, so the cotangent is resharded to the replicated right-hand sides.
        let types = input_types(ShardingDimension::sharded(["x"]), ShardingDimension::Replicated);
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<_>| {
                let [coefficients, right_hand_sides]: [_; 2] = inputs.try_into().unwrap();
                let (solution, pullback) = differentiate_at(right_hand_sides).with_captures(coefficients).vjp(
                    |right_hand_sides, coefficients| {
                        TriangularSolve::triangular_solve(&coefficients, &right_hand_sides, options)
                    },
                )?;
                Ok(pullback.apply_materialized(solution)?)
            },
            types.clone(),
        )
        .unwrap();
        let [sharded, replicated] = [&types[0], &types[1]].map(|r#type| r#type.sharding().unwrap());
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:f64[2, 2, 2][sharding={sharded}], %1:f64[2, 2, 1][sharding={replicated}] .
                let %2:f64[2, 2, 1][sharding={sharded}] = triangular_solve [triangle=lower] %0 %1
                    %3:f64[2, 2, 1][sharding={sharded}] = \
                        triangular_solve [triangle=lower, transposition=transpose] %0 %2
                    %4:f64[2, 2, 1][sharding={replicated}] = reshard [sharding={replicated}] %3
                in (%4)"
            },
        );
    }

    #[test]
    fn test_triangular_solve_differentiation_reverse_mode() {
        // Each input is both the coefficients and, once scaled, the right-hand sides of the solve, so its gradient
        // combines the cotangents of both inputs. Elements that the solve ignores contribute through the right-hand
        // sides alone.
        for options in all_options() {
            check_gradient!(
                |input| {
                    let solution = input.triangular_solve(&input.mul(&input)?, options)?;
                    solution.mul(&solution)?.reduce_sum(&[0, 1, 2], None)
                },
                at = Array::from_elements(
                    ArrayType::new_static(DataType::F64, [2, 2, 2]),
                    &[2.0, 0.5, -1.0, 1.5, 1.0, -0.5, 0.25, 2.0],
                )
                .unwrap(),
                step = 1e-4,
                tolerance = 1e-5,
            );
        }
    }

    #[test]
    fn test_triangular_solve_differentiation_rematerialization() {
        // A rematerialized body must compute its primal outputs from primal work alone, so the primal solve must not
        // share an instruction with the tangent solve.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let function = rematerialize(move |input: Tracer<TracingContext<Array, ArrayOperation<Array>>>| {
            input.triangular_solve(&input.add(&input)?, options)?.reduce_sum(&[0, 1], None)
        });
        check_gradient!(
            |input| function.call(input),
            at = Array::matrix(2, 2, vec![2.0, 0.5, -1.0, 1.5]).unwrap(),
            step = 1e-4,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_triangular_solve_transposition() {
        // The transpose of the solve with `A` is the solve with `Aᵀ`, so the cotangent solves `Aᵀ B̄ = X̄`, which is
        // `2 x + y = 5, 4 y = 4` for the lower triangular coefficients below.
        let coefficients = Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0]).unwrap();
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        check_operation_transposition!(
            @exact,
            operation = TriangularSolveOperation::new(options),
            cases = [{
                inputs = [
                    (@known, coefficients.clone()),
                    (@linear(type = ArrayType::new_static(DataType::F64, [2, 1]))),
                ],
                output_cotangents = [Array::matrix(2, 1, vec![5.0, 4.0]).unwrap()],
                input_cotangents = [Array::matrix(2, 1, vec![2.0, 1.0]).unwrap()],
                pullback = indoc! {"
                    lambda %0:f64[2, 1], %1:f64[2, 2] .
                    let %2:f64[2, 1] = triangular_solve [triangle=lower, transposition=transpose] %1 %0
                    in (%2)
                "},
            }],
        );

        // Transposing a transposed or an adjoint solve removes its transposition and keeps every other option.
        for transposition in [TriangularSolveTransposition::Transpose, TriangularSolveTransposition::Adjoint] {
            check_operation_transposition!(
                @exact,
                operation = TriangularSolveOperation::new(
                    options.with_side(TriangularSolveSide::Right).with_transposition(transposition),
                ),
                cases = [{
                    inputs = [
                        (@known, coefficients.clone()),
                        (@linear(type = ArrayType::new_static(DataType::F64, [1, 2]))),
                    ],
                    output_cotangents = [Array::matrix(1, 2, vec![5.0, 4.0]).unwrap()],
                    input_cotangents = [Array::matrix(1, 2, vec![2.0, 1.0]).unwrap()],
                    pullback = indoc! {"
                        lambda %0:f64[1, 2], %1:f64[2, 2] .
                        let %2:f64[1, 2] = triangular_solve [side=right, triangle=lower] %1 %0
                        in (%2)
                    "},
                }],
            );
        }

        // The solve is not linear in its coefficients, and a structural-zero cotangent stages nothing.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let input_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let operation = TriangularSolveOperation::new(options);
        let inputs = [PartialValue::Unknown(input_type.clone()), PartialValue::Unknown(input_type.clone())];
        let mut rule_context = TranspositionContext::new(context.clone());
        let accumulators = rule_context.cotangent_accumulators(&inputs, &[]).unwrap();
        let cotangents = [MaybeZero::Zero(input_type.cotangent().unwrap())];
        assert!(matches!(
            operation.transpose(&mut rule_context, &EmptyRegionDriver, &inputs, &cotangents, &accumulators),
            Err(DifferentiationError::Program(ProgramError::InvalidArgument { message }))
                if message == "`triangular_solve` is not linear in its coefficients and requires known coefficients",
        ));
        let inputs = [PartialValue::Known(context.input(input_type.clone())), PartialValue::Unknown(input_type)];
        let accumulators = rule_context.cotangent_accumulators(&inputs, &[]).unwrap();
        operation
            .transpose(&mut rule_context, &EmptyRegionDriver, &inputs, &cotangents, &accumulators)
            .unwrap();
        assert!(rule_context.take_cotangents(&accumulators).unwrap().iter().all(MaybeZero::is_zero));
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_triangular_solve_array_ir() {
        // Array IR values solve through their array members, both when traced and when concrete.
        let options = TriangularSolveOptions::new(TriangleKind::Lower);
        let coefficients = ArrayIrValue::Array(Array::matrix(2, 2, vec![2.0, 0.0, 1.0, 4.0]).unwrap());
        let right_hand_sides = ArrayIrValue::Array(Array::matrix(2, 1, vec![6.0, 11.0]).unwrap());
        let solution = ArrayIrValue::Array(Array::matrix(2, 1, vec![3.0, 2.0]).unwrap());
        assert_eq!(coefficients.triangular_solve(&right_hand_sides, options), Ok(solution.clone()));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(coefficients, right_hand_sides): (_, _)| {
                TriangularSolve::triangular_solve(&coefficients, &right_hand_sides, options)
            },
            (coefficients.r#type().into_owned(), right_hand_sides.r#type().into_owned()),
        )
        .unwrap();
        assert_eq!(program.interpret((coefficients, right_hand_sides)), Ok(solution));
    }
}
