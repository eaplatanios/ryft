//! Operations over _first-class dimensions_ (i.e., array extents that are ordinary program values rather than static
//! type metadata). A [`DimensionValue`](crate::DimensionValue) carries one extent together with its [`DimensionType`],
//! whose [`DimensionBounds`] record what is known about the extent statically, so shape arithmetic can be traced,
//! batched, and differentiated through like any other computation while type inference keeps track of the resulting
//! bounds.
//!
//! The operations fall into three groups:
//!
//!   - **Arithmetic:** Addition, subtraction, multiplication, division, and remainder use the ordinary
//!     [`Add`](crate::Add), [`Sub`](crate::Sub), [`SaturatingSub`](crate::SaturatingSub), [`Mul`](crate::Mul),
//!     [`Div`](crate::Div), and [`Rem`](crate::Rem) capabilities, and [`DimensionPow`], [`DimensionMaximum`], and
//!     [`DimensionMinimum`] have their own capabilities. Each operation infers its result bounds from its input bounds,
//!     folds identities such as adding zero, and reports a checked runtime assertion effect only when the input bounds
//!     leave an overflow or a division by zero possible.
//!   - **Bridges Between Arrays and Dimensions:** [`DimensionSize`] reads an axis extent of an array as a dimension,
//!     [`DimensionToScalar`] turns a dimension into a scalar integer array, and [`DimensionFromScalar`] turns a scalar
//!     integer array back into a dimension with declared bounds, which is checked at run time.
//!   - **Comparisons:** Represented using the ordinary [`Compare`](crate::Compare) capability, producing Boolean
//!     arrays that can feed [`Assert`](crate::Assert) for runtime shape requirements.
//!
//! # Examples
//!
//! Dimension arithmetic runs eagerly on [`DimensionValue`](crate::DimensionValue)s and tracks bounds:
//!
//! ```rust
//! # use ryft_core::{Add, Array, Assert, Compare, DimensionPow, DimensionValue, Mul, ProgramError};
//! # fn main() -> Result<(), ProgramError> {
//! let rows = DimensionValue::constant(4)?;
//! let columns = DimensionValue::constant(3)?;
//! let elements = rows.mul(&columns)?;
//! assert_eq!(elements.extent(), 12);
//! assert_eq!(rows.dimension_pow(&DimensionValue::constant(2)?)?.extent(), 16);
//! let fits: Array = elements.less_than_or_equal(&DimensionValue::constant(16)?)?;
//! fits.assert("the elements fit", &[])?;
//! # Ok(())
//! # }
//! ```
//!
//! The bridges connect array shapes and scalar data in the mixed value family:
//!
//! ```rust
//! # use ryft_core::{Array, ArrayIrValue, DimensionSize, DimensionToScalar, ProgramError};
//! # fn main() -> Result<(), ProgramError> {
//! let matrix = ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?);
//! let columns = matrix.dimension_size(1)?;
//! assert!(matches!(&columns, ArrayIrValue::Dimension(columns) if columns.extent() == 3));
//! assert_eq!(columns.to_scalar()?, ArrayIrValue::Array(Array::scalar(3i64)?));
//! # Ok(())
//! # }
//! ```
//!
//! Traced dimension arithmetic records a program whose output types carry the bounds inferred from the inputs, so a
//! consumer of `(rows + columns) * columns` knows its extent lies in `[3, 49)` without ever seeing a concrete value:
//!
//! ```rust
//! # use indoc::indoc;
//! # use ryft_core::{
//! #     Add, DimensionBounds, DimensionOperation, DimensionType, DimensionValue, Mul, ProgramError, TracingContext,
//! # };
//! # fn main() -> Result<(), ProgramError> {
//! let (_, program) = TracingContext::<DimensionValue, DimensionOperation<DimensionValue>>::trace(
//!     |(rows, columns)| rows.add(&columns)?.mul(&columns),
//!     (
//!         DimensionType::new("rows", DimensionBounds::new(2, Some(9))?),
//!         DimensionType::new("columns", DimensionBounds::new(1, Some(5))?),
//!     ),
//! )?;
//! assert_eq!(
//!     program.to_string(),
//!     indoc! {"
//!         lambda %0:dimension<rows ∈ [2, 9)>, %1:dimension<columns ∈ [1, 5)> .
//!         let %2:dimension<rows + columns ∈ [3, 13)> = dimension_add %0 %1
//!             %3:dimension<rows + columns * columns ∈ [3, 49)> = dimension_mul %2 %1
//!         in (%3)
//!     "}
//!     .trim_end(),
//! );
//! assert_eq!(program.interpret((DimensionValue::constant(4)?, DimensionValue::constant(3)?))?.extent(), 21);
//! # Ok(())
//! # }
//! ```

use serde::Serialize;

use crate::arrays::{
    Dimension, DimensionBounds, DimensionError, DimensionType, DimensionVariable, SerializedDimension,
};
use crate::macros::check_count;
use crate::parameters::Parameter;
use crate::programs::serialization::{SerializationDecoder, SerializationEncoder, SerializationError};
use crate::programs::{
    EffectClass, Operation, OperationFoldOutput, SemanticKeyEncoder, Type, TypeError, TypeIdentityRenaming,
};

pub mod dimension_add;
pub mod dimension_div;
pub mod dimension_from_scalar;
pub mod dimension_maximum;
pub mod dimension_minimum;
pub mod dimension_mul;
pub mod dimension_pow;
pub mod dimension_rem;
pub mod dimension_size;
pub mod dimension_sub;
pub mod dimension_to_scalar;

pub use dimension_add::{DIMENSION_ADD_OPERATION_NAME, DimensionAddOperation};
pub use dimension_div::{DIMENSION_DIV_OPERATION_NAME, DimensionDivOperation};
pub use dimension_from_scalar::{
    DIMENSION_FROM_SCALAR_OPERATION_NAME, DimensionFromScalar, DimensionFromScalarOperation,
};
pub use dimension_maximum::{DIMENSION_MAX_OPERATION_NAME, DimensionMaxOperation, DimensionMaximum};
pub use dimension_minimum::{DIMENSION_MIN_OPERATION_NAME, DimensionMinOperation, DimensionMinimum};
pub use dimension_mul::{DIMENSION_MUL_OPERATION_NAME, DimensionMulOperation};
pub use dimension_pow::{DIMENSION_POW_OPERATION_NAME, DimensionPow, DimensionPowOperation};
pub use dimension_rem::{DIMENSION_REM_OPERATION_NAME, DimensionRemOperation};
pub use dimension_size::{DIMENSION_SIZE_OPERATION_NAME, DimensionSize, DimensionSizeOperation};
pub use dimension_sub::{DIMENSION_SUB_OPERATION_NAME, DimensionSubOperation};
pub use dimension_to_scalar::{
    DIMENSION_DATA_TYPE, DIMENSION_TO_SCALAR_OPERATION_NAME, DimensionToScalar, DimensionToScalarOperation,
};

/// Shared contract implemented by binary arithmetic [`Operation`]s over [`DimensionValue`](crate::DimensionValue)s.
/// Each nominal operation owns its [`DimensionBounds`] formula and is paired with a value capability. This trait
/// centralizes the common two-input [`DimensionType`] validation and fresh-output contract without imposing a concrete
/// backend value representation.
pub trait ArithmeticDimensionOperation: Operation<Type = DimensionType> {
    /// Returns the declared left input [`DimensionType`] of this [`ArithmeticDimensionOperation`].
    fn left_type(&self) -> &DimensionType;

    /// Returns the declared right input [`DimensionType`] of this [`ArithmeticDimensionOperation`].
    fn right_type(&self) -> &DimensionType;

    /// Returns the diagnostic name used for a freshly inferred output variable for this
    /// [`ArithmeticDimensionOperation`].
    fn output_name(&self) -> &str;

    /// Returns the output [`DimensionBounds`] computed from the declared input [`DimensionType`]s when this
    /// [`ArithmeticDimensionOperation`] was constructed.
    fn output_bounds(&self) -> DimensionBounds;

    /// Infers output [`DimensionBounds`] from the actual input [`DimensionType`]s, which may refine the declared
    /// output [`DimensionBounds`] (i.e., the bounds returned by [`Self::output_bounds`]).
    fn infer_output_bounds(
        &self,
        left: &DimensionType,
        right: &DimensionType,
    ) -> Result<DimensionBounds, DimensionError>;

    /// Infers this operation's output [`DimensionType`]s after validating the provided input [`DimensionType`]s.
    /// Proven input folds preserve the selected input's bounds while still allocating a fresh output identity, and
    /// bounds that admit a single extent (e.g., for static inputs) describe a static output, which defines no identity
    /// just like a static array axis.
    fn infer_output_types(&self, input_types: &[DimensionType]) -> Result<Vec<DimensionType>, TypeError> {
        check_count!("input", input_types, 2, TypeError);
        input_types.iter().zip([self.left_type(), self.right_type()]).enumerate().try_for_each(
            |(index, (actual, expected))| {
                if expected.is_refined_by(actual) {
                    Ok(())
                } else {
                    Err(TypeError::invalid(format!(
                        "`{}` input {} has type `{}` but the operation was constructed for type `{}`",
                        self.name(),
                        index,
                        actual,
                        expected,
                    )))
                }
            },
        )?;

        // Reusing an operation with narrower inputs must recompute its bounds formula. Its stored effect metadata
        // remains conservative as refinement never removes an assertion from the original operation.
        let mut bounds = self.infer_output_bounds(&input_types[0], &input_types[1])?;

        // A proven input replacement preserves its bounds, including an implicit backend-width limit represented
        // by an unbounded upper endpoint, while a singleton replacement must already follow from exact inferred
        // bounds. Fresh output identity allocation remains independent of folding.
        if let Some(outputs) = self.fold(input_types, &[])? {
            check_count!("fold output", outputs, 1, TypeError);
            match outputs[0] {
                OperationFoldOutput::Input(index) => {
                    let input = input_types.get(index).ok_or_else(|| {
                        TypeError::invalid(format!("`{}` fold references missing input {}", self.name(), index))
                    })?;
                    bounds = input.bounds();
                }
                OperationFoldOutput::Singleton if bounds.lower().checked_add(1) != bounds.upper() => {
                    return Err(TypeError::invalid(format!(
                        "`{}` fold declares a singleton output but its inferred bounds `{}` admit more than one extent",
                        self.name(),
                        bounds,
                    )));
                }
                OperationFoldOutput::Singleton => {}
            }
        }

        Ok(vec![match bounds.extent() {
            Some(extent) => DimensionType::from(Dimension::Static(extent)),
            None => DimensionType::new(self.output_name(), bounds),
        }])
    }
}

/// Semantic key record of a binary [`ArithmeticDimensionOperation`] whose cached output bounds or assertion effects
/// differ from canonical reconstruction of the input [`DimensionType`]s, and which therefore has no wire record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DimensionArithmeticKey {
    /// Canonical name of the operation.
    operation: &'static str,

    /// Serialized left-hand side input dimension.
    left: SerializedDimension,

    /// Serialized right-hand side input dimension.
    right: SerializedDimension,

    /// Inclusive lower bound of the declared output.
    output_lower: usize,

    /// Exclusive upper bound of the declared output, or [`None`] when unbounded.
    output_upper: Option<usize>,

    /// Effect classes of the operation in canonical bit order.
    effects: Vec<EffectClass>,
}

/// Shared type-identity inference and effect metadata for stateful binary dimension arithmetic operations.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameter)]
pub(crate) struct ArithmeticDimensionOperationMetadata {
    /// Expected left input [`DimensionType`].
    left: DimensionType,

    /// Expected right input [`DimensionType`].
    right: DimensionType,

    /// Diagnostic name assigned to the output variable when output inference creates it.
    output_name: String,

    /// Output [`DimensionBounds`] computed at construction time. Type inference recomputes them when actual input
    /// bounds are narrower.
    output_bounds: DimensionBounds,

    /// Whether the admitted input bounds leave a checked runtime arithmetic failure possible.
    requires_runtime_assertion: bool,
}

impl ArithmeticDimensionOperationMetadata {
    /// Constructs a new [`ArithmeticDimensionOperationMetadata`] instance that is used to infer one fresh output
    /// variable and classify its effects.
    pub(crate) fn new(
        left: &DimensionType,
        right: &DimensionType,
        output_name: String,
        output_bounds: DimensionBounds,
        requires_runtime_assertion: bool,
    ) -> Self {
        Self { left: left.clone(), right: right.clone(), output_name, output_bounds, requires_runtime_assertion }
    }

    /// Returns the expected left input [`DimensionType`].
    pub(crate) fn left_type(&self) -> &DimensionType {
        &self.left
    }

    /// Returns the expected right input [`DimensionType`].
    pub(crate) fn right_type(&self) -> &DimensionType {
        &self.right
    }

    /// Returns the diagnostic name used for a freshly inferred output variable.
    pub(crate) fn output_name(&self) -> &str {
        &self.output_name
    }

    /// Returns the output [`DimensionBounds`] computed from the declared input [`DimensionType`]s when this operation
    /// was constructed.
    pub(crate) fn output_bounds(&self) -> DimensionBounds {
        self.output_bounds
    }

    /// Returns whether the admitted input bounds leave a checked runtime arithmetic failure possible.
    pub(crate) fn requires_runtime_assertion(&self) -> bool {
        self.requires_runtime_assertion
    }

    /// Applies one simultaneous [`TypeIdentityRenaming`] to both input [`DimensionType`]s and returns a new
    /// [`ArithmeticDimensionOperationMetadata`] instance with the renamed types.
    pub(crate) fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<DimensionVariable>,
    ) -> Result<Self, TypeError> {
        Ok(Self {
            left: self.left.rename_identities(renaming)?,
            right: self.right.rename_identities(renaming)?,
            output_name: self.output_name.clone(),
            output_bounds: self.output_bounds,
            requires_runtime_assertion: self.requires_runtime_assertion,
        })
    }
}

/// Encodes the [`DimensionArithmeticKey`] of one binary [`ArithmeticDimensionOperation`] using `encoder`, or returns
/// [`None`] when `reconstructed` preserves `operation`, in which case the wire record of the operation is its semantic
/// key record. Refer to the documentation of [`encode_dimension_arithmetic`] for `reconstructed`.
pub(crate) fn encode_dimension_arithmetic_key<O: ArithmeticDimensionOperation>(
    operation: &O,
    reconstructed: Result<O, DimensionError>,
    encoder: &mut SemanticKeyEncoder,
) -> Result<Option<DimensionArithmeticKey>, SerializationError> {
    if is_canonical_dimension_arithmetic(operation, reconstructed) {
        return Ok(None);
    }
    let bounds = operation.output_bounds();
    Ok(Some(DimensionArithmeticKey {
        operation: operation.name(),
        left: operation.left_type().encode(encoder.encoder())?,
        right: operation.right_type().encode(encoder.encoder())?,
        output_lower: bounds.lower(),
        output_upper: bounds.upper(),
        effects: operation.effects().classes().into_iter().collect(),
    }))
}

/// Encodes the left and right input dimensions of one binary [`ArithmeticDimensionOperation`] using `encoder`,
/// which are the whole wire record of the operation. The operation does not derive [`Serialize`] and
/// [`Deserialize`](trait@serde::Deserialize) because its [`DimensionType`] inputs resolve symbolic
/// [`DimensionVariable`]s through the identity table shared by [`SerializationEncoder`] and [`SerializationDecoder`].
/// The record compares only the semantic fields `(left_type, right_type, output_bounds, effects)` and ignores the
/// diagnostic `output_name`. `reconstructed` is `operation` rebuilt from its input [`DimensionType`]s alone, which is
/// what decoding produces. An operation that it does not preserve (i.e., one whose refined bounds or retained effects
/// differ) has no wire record, and its semantic key uses a [`DimensionArithmeticKey`] instead.
pub(crate) fn encode_dimension_arithmetic<O: ArithmeticDimensionOperation>(
    operation: &O,
    reconstructed: Result<O, DimensionError>,
    encoder: &mut SerializationEncoder,
) -> Result<(SerializedDimension, SerializedDimension), SerializationError> {
    if !is_canonical_dimension_arithmetic(operation, reconstructed) {
        return Err(SerializationError::unsupported(format!("`{}` cached inference metadata", operation.name())));
    }
    Ok((operation.left_type().encode(encoder)?, operation.right_type().encode(encoder)?))
}

/// Reconstructs and validates a binary [`ArithmeticDimensionOperation`] from its serialized `left` and `right` input
/// dimensions using `decoder` and the constructor `build`.
pub(crate) fn decode_dimension_arithmetic<O>(
    left: SerializedDimension,
    right: SerializedDimension,
    decoder: &SerializationDecoder,
    build: fn(&DimensionType, &DimensionType) -> Result<O, DimensionError>,
) -> Result<O, SerializationError> {
    let left = DimensionType::decode(left, decoder)?;
    let right = DimensionType::decode(right, decoder)?;
    Ok(build(&left, &right).map_err(TypeError::from)?)
}

/// Returns whether `reconstructed`, which is `operation` rebuilt from its input [`DimensionType`]s alone, preserves
/// `operation`. Only the semantic fields (i.e., `left_type`, `right_type`, `output_bounds`, and `effects`) are compared
/// rather than the diagnostic `output_name`, because identity renaming keeps the previous name while refinement may
/// retain wider bounds or assertion effects.
fn is_canonical_dimension_arithmetic<O: ArithmeticDimensionOperation>(
    operation: &O,
    reconstructed: Result<O, DimensionError>,
) -> bool {
    reconstructed.is_ok_and(|reconstructed| {
        reconstructed.left_type() == operation.left_type()
            && reconstructed.right_type() == operation.right_type()
            && reconstructed.output_bounds() == operation.output_bounds()
            && reconstructed.effects() == operation.effects()
    })
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, DimensionValue, SerializedDimensionVariable,
    };
    use crate::operations::arithmetic::{Add, Div, Mul, Pow, Rem, SaturatingSub, Sub};
    use crate::operations::extrema::{Maximum, Minimum};
    use crate::programs::ProgramError;
    use crate::tracing::{Tracer, TracingContext};

    use super::*;

    /// Returns a [`DimensionSubOperation`] whose minuend was renamed to a narrower variable after construction, so
    /// that it retains wider cached output bounds and an assertion effect that canonical reconstruction from its input
    /// types does not reproduce.
    fn refined_dimension_sub() -> DimensionSubOperation {
        let left = DimensionType::new("minuend", DimensionBounds::new(1, Some(9)).unwrap());
        let right = DimensionType::new("subtrahend", DimensionBounds::new(1, Some(5)).unwrap());
        let sub = DimensionSubOperation::new(&left, &right).unwrap();
        let narrowed_left = DimensionType::new("minuend", DimensionBounds::new(5, Some(9)).unwrap());
        let mut narrowing = TypeIdentityRenaming::new();
        narrowing
            .insert(left.variable().unwrap().clone(), narrowed_left.variable().unwrap().clone())
            .unwrap();
        sub.rename_type_identities(&narrowing).unwrap()
    }

    #[test]
    fn test_array_ir_dimension_arithmetic() {
        type ArrayIrContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

        // Array IR tracers stage the dimension operation of every arithmetic capability for two first-class
        // dimensions.
        let (_, program) = ArrayIrContext::trace(
            |(rows, columns): (Tracer<ArrayIrContext>, Tracer<ArrayIrContext>)| {
                Ok(vec![
                    rows.add(&columns)?,
                    rows.sub(&columns)?,
                    rows.saturating_sub(&columns)?,
                    rows.mul(&columns)?,
                    rows.div(&columns)?,
                    rows.rem(&columns)?,
                    rows.pow(&columns)?,
                    rows.minimum(&columns)?,
                    rows.maximum(&columns)?,
                ])
            },
            (
                ArrayIrType::Dimension(DimensionType::new("rows", DimensionBounds::new(2, Some(9)).unwrap())),
                ArrayIrType::Dimension(DimensionType::new("columns", DimensionBounds::new(1, Some(5)).unwrap())),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<rows ∈ [2, 9)>, %1:dimension<columns ∈ [1, 5)> .
                let %2:dimension<rows + columns ∈ [3, 13)> = dimension_add %0 %1
                    %3:dimension<rows - columns ∈ [0, 8)> = dimension_sub [requires_runtime_assertion=true] %0 %1
                    %4:dimension<max(0, rows - columns) ∈ [0, 8)> = saturating_sub %0 %1
                    %5:dimension<rows * columns ∈ [2, 33)> = dimension_mul %0 %1
                    %6:dimension<rows / columns ∈ [0, 9)> = dimension_div %0 %1
                    %7:dimension<rows % columns ∈ [0, 4)> = dimension_rem %0 %1
                    %8:dimension<rows ^ columns ∈ [2, 4097)> = dimension_pow %0 %1
                    %9:dimension<min(rows, columns) ∈ [1, 5)> = dimension_min %0 %1
                    %10:dimension<max(rows, columns) ∈ [2, 9)> = dimension_max %0 %1
                in (%2, %3, %4, %5, %6, %7, %8, %9, %10)"
            },
        );

        // Concrete array IR values use the capabilities of their dimension members.
        let (left, right) = (DimensionValue::constant(7).unwrap(), DimensionValue::constant(3).unwrap());
        let ir_left = ArrayIrValue::<Array>::Dimension(left.clone());
        let ir_right = ArrayIrValue::<Array>::Dimension(right.clone());
        assert_eq!(ir_left.add(&ir_right), left.add(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.sub(&ir_right), left.sub(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.saturating_sub(&ir_right), left.saturating_sub(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.mul(&ir_right), left.mul(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.div(&ir_right), left.div(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.rem(&ir_right), left.rem(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.pow(&ir_right), left.dimension_pow(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.minimum(&ir_right), left.dimension_minimum(&right).map(ArrayIrValue::Dimension));
        assert_eq!(ir_left.maximum(&ir_right), left.dimension_maximum(&right).map(ArrayIrValue::Dimension));
        assert!(matches!(ir_left.mul(&ir_right), Ok(ArrayIrValue::Dimension(product)) if product.extent() == 21));

        // A dimension that is paired with an array is projected onto the array members, which rejects it.
        let array = ArrayIrValue::Array(Array::scalar(2.0f32).unwrap());
        let error = ProgramError::Type(TypeError::invalid("expected array type but got dimension type"));
        assert_eq!(ir_left.mul(&array), Err(error.clone()));
        assert_eq!(array.mul(&ir_left), Err(error));
    }

    #[test]
    fn test_arithmetic_dimension_operation_infer_output_types() {
        let left = DimensionType::new("left", DimensionBounds::new(2, Some(9)).unwrap());
        let right = DimensionType::new("right", DimensionBounds::new(1, Some(5)).unwrap());
        let operation = DimensionAddOperation::new(&left, &right).unwrap();
        let output =
            ArithmeticDimensionOperation::infer_output_types(&operation, &[left.clone(), right.clone()]).unwrap();
        assert_eq!(output[0].bounds(), operation.output_bounds());
        assert_ne!(output[0].variable(), left.variable());
        assert_ne!(output[0].variable(), right.variable());

        // Actual input types refine the output bounds. Every inference creates a fresh output identity, unless
        // the refined bounds admit a single extent, which describes a static output without an identity.
        let inputs = [
            DimensionType::new("left", DimensionBounds::new(3, Some(7)).unwrap()),
            DimensionType::new("right", DimensionBounds::new(2, Some(3)).unwrap()),
        ];
        let output = ArithmeticDimensionOperation::infer_output_types(&operation, &inputs).unwrap();
        let repeated = ArithmeticDimensionOperation::infer_output_types(&operation, &inputs).unwrap();
        assert_eq!(output[0].bounds(), DimensionBounds::new(5, Some(9)).unwrap());
        assert_ne!(output[0].variable(), repeated[0].variable());
        let exact_inputs = [
            DimensionType::new("left", DimensionBounds::new(6, Some(7)).unwrap()),
            DimensionType::new("right", DimensionBounds::new(2, Some(3)).unwrap()),
        ];
        let output = ArithmeticDimensionOperation::infer_output_types(&operation, &exact_inputs).unwrap();
        assert_eq!(output, vec![DimensionType::from(Dimension::Static(8))]);

        assert_eq!(
            ArithmeticDimensionOperation::infer_output_types(&operation, std::slice::from_ref(&left)),
            Err(TypeError::invalid("expected 2 inputs but got 1")),
        );
        let unexpected = DimensionType::new("unexpected", DimensionBounds::new(0, Some(6)).unwrap());
        assert_eq!(
            ArithmeticDimensionOperation::infer_output_types(&operation, &[unexpected.clone(), right.clone()]),
            Err(TypeError::invalid(format!(
                "`dimension_add` input 0 has type `{unexpected}` but the operation was constructed for type `{left}`",
            ))),
        );
        assert_eq!(
            ArithmeticDimensionOperation::infer_output_types(&operation, &[left, unexpected.clone()]),
            Err(TypeError::invalid(format!(
                "`dimension_add` input 1 has type `{unexpected}` but the operation was constructed for type `{right}`",
            ))),
        );
    }

    #[test]
    fn test_arithmetic_dimension_operation_metadata_rename_type_identities() {
        let left = DimensionType::new("left", DimensionBounds::new(2, Some(9)).unwrap());
        let right = DimensionType::new("right", DimensionBounds::new(1, Some(5)).unwrap());
        let metadata = ArithmeticDimensionOperationMetadata::new(
            &left,
            &right,
            "sum".to_string(),
            DimensionBounds::new(3, Some(13)).unwrap(),
            true,
        );
        let renamed_left = DimensionType::new("renamed_left", left.bounds());
        let renamed_right = DimensionType::new("renamed_right", right.bounds());
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(left.variable().unwrap().clone(), renamed_left.variable().unwrap().clone()).unwrap();
        renaming
            .insert(right.variable().unwrap().clone(), renamed_right.variable().unwrap().clone())
            .unwrap();
        let renamed = metadata.rename_type_identities(&renaming).unwrap();
        assert_eq!(renamed.left_type(), &renamed_left);
        assert_eq!(renamed.right_type(), &renamed_right);
        assert_eq!(renamed.output_name(), metadata.output_name());
        assert_eq!(renamed.output_bounds(), metadata.output_bounds());
        assert_eq!(renamed.requires_runtime_assertion(), metadata.requires_runtime_assertion());
    }

    #[test]
    fn test_encode_dimension_arithmetic_key() {
        // A canonical operation has no key record of its own, because its wire record is its key record.
        let left = DimensionType::new("left", DimensionBounds::new(2, Some(9)).unwrap());
        let right = DimensionType::new("right", DimensionBounds::new(1, Some(5)).unwrap());
        let add = DimensionAddOperation::new(&left, &right).unwrap();
        assert_eq!(
            encode_dimension_arithmetic_key(
                &add,
                DimensionAddOperation::new(add.left_type(), add.right_type()),
                &mut SemanticKeyEncoder::new(),
            ),
            Ok(None),
        );

        // An operation that canonical reconstruction does not preserve records its cached output bounds and effects.
        let refined_sub = refined_dimension_sub();
        let key = encode_dimension_arithmetic_key(
            &refined_sub,
            DimensionSubOperation::new(refined_sub.left_type(), refined_sub.right_type()),
            &mut SemanticKeyEncoder::new(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            key,
            DimensionArithmeticKey {
                operation: DIMENSION_SUB_OPERATION_NAME,
                left: SerializedDimension::Dynamic(0),
                right: SerializedDimension::Dynamic(1),
                output_lower: 0,
                output_upper: Some(8),
                effects: vec![EffectClass::OrderedAssertion],
            },
        );
        assert_eq!(
            serde_json::to_value(&key).unwrap(),
            serde_json::json!({
                "operation": "dimension_sub",
                "left": { "Dynamic": 0 },
                "right": { "Dynamic": 1 },
                "output_lower": 0,
                "output_upper": 8,
                "effects": ["OrderedAssertion"],
            }),
        );
    }

    #[test]
    fn test_encode_dimension_arithmetic() {
        let left = DimensionType::new("left", DimensionBounds::new(2, Some(9)).unwrap());
        let right = DimensionType::new("right", DimensionBounds::new(1, Some(5)).unwrap());
        let add = DimensionAddOperation::new(&left, &right).unwrap();

        // A canonical binary dimension arithmetic operation encodes its two input dimensions.
        let mut encoder = SerializationEncoder::new();
        assert_eq!(
            encode_dimension_arithmetic(
                &add,
                DimensionAddOperation::new(add.left_type(), add.right_type()),
                &mut encoder,
            ),
            Ok((SerializedDimension::Dynamic(0), SerializedDimension::Dynamic(1))),
        );

        // Identity renaming retains the original diagnostic `output_name`, yet remains portable because semantic fields
        // match canonical reconstruction.
        let renamed_left = DimensionType::new("renamed_left", left.bounds());
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(left.variable().unwrap().clone(), renamed_left.variable().unwrap().clone()).unwrap();
        let renamed_add = add.rename_type_identities(&renaming).unwrap();
        assert_ne!(renamed_add, DimensionAddOperation::new(renamed_add.left_type(), renamed_add.right_type()).unwrap());
        assert_eq!(
            encode_dimension_arithmetic(
                &renamed_add,
                DimensionAddOperation::new(renamed_add.left_type(), renamed_add.right_type()),
                &mut SerializationEncoder::new(),
            ),
            Ok((SerializedDimension::Dynamic(0), SerializedDimension::Dynamic(1))),
        );

        // Renaming to a narrower variable leaves wider cached bounds and assertion effects on the operation, which has
        // no wire record.
        let refined_sub = refined_dimension_sub();
        assert_eq!(
            encode_dimension_arithmetic(
                &refined_sub,
                DimensionSubOperation::new(refined_sub.left_type(), refined_sub.right_type()),
                &mut SerializationEncoder::new(),
            ),
            Err(SerializationError::unsupported("`dimension_sub` cached inference metadata")),
        );
    }

    #[test]
    fn test_decode_dimension_arithmetic() {
        // Decoding rebuilds the operation from its two input dimensions through the constructor.
        let decoder = SerializationDecoder::from_variables(vec![
            SerializedDimensionVariable::new("left", 2, Some(9)),
            SerializedDimensionVariable::new("right", 1, Some(5)),
        ])
        .unwrap();
        let left = DimensionType::from(decoder.variable(0).unwrap());
        let right = DimensionType::from(decoder.variable(1).unwrap());
        assert_eq!(
            decode_dimension_arithmetic(
                SerializedDimension::Dynamic(0),
                SerializedDimension::Dynamic(1),
                &decoder,
                DimensionAddOperation::new,
            ),
            Ok(DimensionAddOperation::new(&left, &right).unwrap()),
        );

        // Impossible static bounds are rejected during decoding through the constructor.
        assert_eq!(
            decode_dimension_arithmetic(
                SerializedDimension::Static(1),
                SerializedDimension::Static(3),
                &SerializationDecoder::new(Vec::new()),
                DimensionSubOperation::new,
            ),
            Err(SerializationError::Type(
                DimensionError::RequirementViolation {
                    message: "1 >= 3 is impossible from declared bounds".to_string(),
                }
                .into(),
            )),
        );
    }
}
