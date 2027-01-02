//! Lowers the static subset of [`ArrayOperation`] to scalar operations on flat buffers.
//!
//! This is the baseline for portable array operations that no native matrix instruction or product schedule implements.
//! An array is a flat buffer of elements in row-major order. An operation lowers to scalar code that computes the
//! output element at one flat index.
//!
//! Planning validates each operation without creating any MLIR. The compiler checks the output type against canonical
//! type inference and verifies that the scalar implementation supports the element types, precision and metadata.
//! Emission then evaluates the expression in one of two ways, which planning selects for each value.
//!
//! ```text
//!   Materialized output of n elements, 128 computation threads
//!
//!   thread 0     elements   0, 128, 256, … ──┐
//!   thread 1     elements   1, 129, 257, … ──┼──▶ shared memory ──▶ block barrier ──▶ readers
//!     ⋮                                      │
//!   thread 127   elements 127, 255, 383, … ──┘
//!
//!   Deferred output
//!
//!   consuming thread requests element i ──▶ evaluate the expression at i ──▶ register
//! ```
//!
//! A _materialized_ output owns a buffer, normally in shared memory. Each computation thread computes the elements that
//! it owns at a stride of one block (or of 128 threads when separate warps issue copies and matrix instructions), and a
//! block barrier publishes them. When nothing else runs between the commit and the wait of a tensor memory product, the
//! block barrier of that wait publishes them instead. A _deferred_ output has no buffer. The consuming thread computes
//! only the requested element, which avoids a shared allocation and a barrier for the intermediate result.
//!
//! # Supported Operations
//!
//!   | Family         | Operations                                        | Scalar Lowering                          |
//!   | -------------- | ------------------------------------------------- | ---------------------------------------- |
//!   | Literals       | Zero, one, fill, constant                         | Exact bit pattern of each element        |
//!   | Indices        | Iota                                              | Output coordinate as the element type    |
//!   | Pointwise      | Arithmetic, extrema, logic, compare, select       | Few operations on the broadcast inputs   |
//!   | Functions      | Powers, logarithms, trigonometry, error, rounding | One call, or a quotient for the logistic |
//!   | Bits           | Shifts, leading zeros                             | One operation, with a guard for shifts   |
//!   | Rearrangement  | Transpose, reshape, broadcast, slice, concatenate | Load from the matching input index       |
//!   | Reduction      | Sum, product, extrema, mean, log-sum-exp          | Loop over one slice in row-major order   |
//!   | Warp reduction | Extrema of 32, 64, 96 or 128 `U32` elements       | Registers, then one warp instruction     |
//!   | Argmax         | `F32` input with `I32` indices                    | Loop over the axis in increasing order   |
//!   | Dot product    | Batched contraction of two inputs                 | Loop over the contraction from zero      |
//!
//! Functions, bit operations, element type conversions and gradient stops are pointwise as well. A concatenation
//! branches to the input that holds the requested element. Each thread normally reduces a slice or computes a dot
//! product by itself in a fixed order. The warp reduction is the exception. Every complete warp reduces the same short
//! vector of unsigned integers, so all threads obtain the common minimum or maximum without a shared result.
//!
//! _Bit-preserving_ operations (i.e., zeros, constants, fills, selections, rearrangements and gradient stops) produce
//! or move elements without interpreting them, so they can handle storage formats that have no scalar arithmetic.
//!
//!   | Element Types                    | Admitted Operations                                                        |
//!   | -------------------------------- | -------------------------------------------------------------------------- |
//!   | Boolean, 32-bit and 64-bit types | Every supported operation that accepts the type                            |
//!   | `F16`, `BF16`                    | Bit-preserving and conversions, plus `BF16` dot products in `F32`          |
//!   | `I8`                             | Bit-preserving, plus conversions from floating point and to `F32`          |
//!   | `U8`                             | Bit-preserving, conversion from floating point and rank-0 index arithmetic |
//!   | `F8E4M3FN`                       | Bit-preserving, plus conversion from `F32`                                 |
//!   | `F8E5M2`                         | Bit-preserving                                                             |
//!   | `F8E5M3FNU`, `F8E8M0FNU`         | Bit-preserving                                                             |
//!
//! The conversion to `F8E4M3FN` requires a tensor memory target and an input clamped to `[-448, 448]`, because the
//! native instruction saturates where an ordinary conversion produces NaN.
//!
//! # Numerical Behavior
//!
//!   - **Order:** A reduction folds its slice in row-major order of the input, whatever the order of the reduced axes.
//!     A dot product accumulates from zero and finishes before any addition that consumes it. Neither is reassociated,
//!     because that would change the rounding of floating-point results. The warp reduction applies only to integer
//!     extrema, whose result does not depend on the order.
//!   - **Precision:** A dot product with `BF16` inputs widens both elements to `F32` before multiplying and accumulates
//!     in `F32`. A power promotes floating-point inputs to their common type and rounds an integer exponent to the
//!     base type before evaluation. Literals keep their exact encoding, including NaN payloads and signed zeros.
//!   - **Extrema:** Floating-point minima and maxima propagate NaNs and order negative zero below positive zero.
//!     A clamp applies its lower bound first.
//!   - **Signs and Rounding:** The sign of a zero or NaN is that value itself. Rounding to an integer is exact and
//!     keeps the sign of zero.
//!   - **Integer Conversions:** Floating-point inputs truncate toward zero and saturate at the destination bounds.
//!     NaNs convert to zero.
//!   - **Integers:** Arithmetic wraps, so the absolute value of the signed minimum is the minimum. A shift by a
//!     negative amount or by at least the bit width returns zero, or copies of the most significant bit for an
//!     arithmetic shift to the right. The leading zero count of zero is the bit width.
//!   - **Division:** Integer quotients round toward zero. A zero divisor returns a quotient with all bits set and the
//!     dividend as the remainder, and the signed minimum divided by -1 wraps to itself. Remainders have the sign of the
//!     dividend. Those of floating-point elements are exact. An `F32` quotient can differ from the correctly rounded
//!     result by two units in the last place, because XLA selects the full-range division of the device for its whole
//!     process. An `F64` quotient is correctly rounded.
//!   - **Accuracy:** Other functions use the native library and can differ from the host interpreter in the last bits.
//!     Those with an accuracy setting accept default and highest accuracy. An explicit tolerance is rejected because
//!     the compiler cannot guarantee it.
//!     [`Options::with_exponential`](crate::kernels::gpu::Options::with_exponential) selects how to lower
//!     default-accuracy `F32` exponentials.

use std::rc::Rc;

use ryft_core::{
    Accuracy, Array, ArrayAddressing, ArrayIrOperation, ArrayMemberType, ArrayOperation, ArrayType,
    ComparisonDirection, DataType, Operation, ReduceOperation, ReductionKind, ReferenceAccessMode, RoundingMethod,
    ShiftKind, Typed,
};
use ryft_kernels::{KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, math, scf, vector};
use ryft_mlir::{
    Attribute, Block, DetachedBlock, Module, Operation as MlirOperation, OperationResultRef, Type, TypeRef,
    UnknownLocationRef, Value,
};

use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::{
    Buffer, KernelValue, Lowering, Participants, ScalarView, Storage, append, element_count, shape,
};
use crate::kernels::gpu::{Error, Exponential};

/// Returns the inputs whose elements the scalar lowering reads. An exemplar contributes only its shape, which the
/// output type already carries. Its element type and storage are immaterial to the operation.
pub(super) fn value_inputs<'a, T>(operation: &ArrayOperation<Array>, inputs: &'a [T]) -> &'a [T] {
    match operation {
        ArrayOperation::FillLike(_) | ArrayOperation::IotaLike(_) => &inputs[..0],
        ArrayOperation::BroadcastLike(_) => &inputs[..inputs.len().min(1)],
        _ => inputs,
    }
}

/// Checks that the scalar lowering implements `operation` exactly for these input and output types.
///
/// Planning calls this function before any native operation is constructed. [`Lowering::array`] calls it again before
/// it emits a materialized output. It checks, in order, that every loop extent fits the signed native index range, that
/// each element type has an implementation for this operation, that `output` equals the canonically inferred type and
/// that the input types agree where required. The last step checks the metadata of the individual operation.
///
/// A conversion to `F8E4M3FN` also needs a target with a saturating conversion and a bounded input. This depends on
/// more than the types, so the planner checks it separately.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] with the reason when the baseline cannot implement the operation, and the inference
/// error when the operation does not accept its inputs.
pub(super) fn validate(
    operation: &ArrayOperation<Array>,
    inputs: &[ArrayType],
    output: &ArrayType,
) -> Result<(), Error> {
    let value_inputs = value_inputs(operation, inputs);
    for input in inputs {
        checked_count(operation, &shape(input)?)?;
    }
    let output_count = checked_count(operation, &shape(output)?)?;

    // The encoding of zero has no set bits in any type that can represent it. The encoding of one depends on the type.
    let bit_preserving = matches!(
        operation,
        ArrayOperation::Zero(_)
            | ArrayOperation::ZeroLike(_)
            | ArrayOperation::Constant(_)
            | ArrayOperation::FillLike(_)
            | ArrayOperation::Select(_)
            | ArrayOperation::Transpose(_)
            | ArrayOperation::Reshape(_)
            | ArrayOperation::Broadcast(_)
            | ArrayOperation::BroadcastLike(_)
            | ArrayOperation::Concatenate(_)
            | ArrayOperation::Slice(_)
            | ArrayOperation::StopGradient(_),
    );

    // A scalar dot can consume `BF16` storage by widening both inputs before multiplying. Other arithmetic on half
    // precision storage needs its own accumulation and rounding rules.
    let widened_dot = matches!(operation, ArrayOperation::Dot(dot) if dot.accumulation_type() == Some(DataType::F32))
        && matches!(inputs, [left, right] if left.data_type() == DataType::BF16 && right.data_type() == DataType::BF16);

    let numeric_cast = matches!(operation, ArrayOperation::ConvertElementType(conversion) if !conversion.bitcast());
    let float_to_integer =
        numeric_cast && matches!(inputs, [input] if is_float(input.data_type())) && output.data_type().is_integer();

    // The planner checks that the target supports a saturating conversion and that every input is bounded.
    let e4m3_cast = numeric_cast
        && matches!(inputs, [input] if input.data_type() == DataType::F32)
        && output.data_type() == DataType::F8E4M3FN;

    // A tile table can store a scalar index in one byte. Keep arithmetic on packed arrays and scales unsupported.
    let byte_index = output.rank() == 0
        && output.data_type().is_integer()
        && value_inputs.iter().all(|input| input.data_type().is_integer())
        && matches!(operation, ArrayOperation::Add(_) | ArrayOperation::Mul(_) | ArrayOperation::ConvertElementType(_));
    for r#type in value_inputs.iter().chain(std::iter::once(output)) {
        match r#type.data_type() {
            DataType::Boolean | DataType::I32 | DataType::I64 | DataType::U32 | DataType::U64 => {}
            DataType::I8 | DataType::U8 if float_to_integer => {}
            DataType::I8 => {
                if !(bit_preserving || numeric_cast && output.data_type() == DataType::F32) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "`I8` inputs support only bit-preserving operations and conversion to `F32`".to_owned(),
                    });
                }
            }
            DataType::U8 if byte_index => {}
            DataType::F8E4M3FN if e4m3_cast => {}
            DataType::U8 | DataType::F8E4M3FN | DataType::F8E5M2 | DataType::F8E5M3FNU | DataType::F8E8M0FNU => {
                if !bit_preserving {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "packed data and scales support only bit-preserving array operations".to_owned(),
                    });
                }
            }
            DataType::BF16 | DataType::F16 => {
                if !bit_preserving && !widened_dot && !matches!(operation, ArrayOperation::ConvertElementType(_)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "half-precision storage supports only bit-preserving operations, numeric \
                                 conversion, and `BF16` dots with `F32` accumulation"
                            .to_owned(),
                    });
                }
            }
            DataType::F32 | DataType::F64 => {}
            _ => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "element type has no baseline scalar implementation".to_owned(),
                });
            }
        }
    }

    let expected = operation.infer_output_types(inputs, &[])?;
    if expected != std::slice::from_ref(output) {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "output type differs from canonical array inference".to_owned(),
        });
    }

    let data_inputs = if matches!(operation, ArrayOperation::Select(_)) { &inputs[1..] } else { value_inputs };
    if !matches!(operation, ArrayOperation::Pow(_))
        && data_inputs.windows(2).any(|pair| pair[0].data_type() != pair[1].data_type())
    {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "arithmetic inputs must have the same element type".to_owned(),
        });
    }

    match operation {
        ArrayOperation::Zero(_)
        | ArrayOperation::ZeroLike(_)
        | ArrayOperation::One(_)
        | ArrayOperation::OneLike(_)
        | ArrayOperation::Constant(_)
        | ArrayOperation::Iota(_)
        | ArrayOperation::FillLike(_)
        | ArrayOperation::IotaLike(_)
        | ArrayOperation::Min(_)
        | ArrayOperation::Max(_)
        | ArrayOperation::Clamp(_)
        | ArrayOperation::Sign(_)
        | ArrayOperation::Neg(_)
        | ArrayOperation::Abs(_)
        | ArrayOperation::Add(_)
        | ArrayOperation::Sub(_)
        | ArrayOperation::SaturatingSub(_)
        | ArrayOperation::Mul(_)
        | ArrayOperation::Div(_)
        | ArrayOperation::Rem(_)
        | ArrayOperation::Pow(_) => Ok(()),
        ArrayOperation::Sqrt(sqrt) => validate_accuracy(operation, sqrt.accuracy()),
        ArrayOperation::Rsqrt(rsqrt) => validate_accuracy(operation, rsqrt.accuracy()),
        ArrayOperation::Sin(sine) => validate_accuracy(operation, sine.accuracy()),
        ArrayOperation::Cos(cosine) => validate_accuracy(operation, cosine.accuracy()),
        ArrayOperation::Tan(tangent) => validate_accuracy(operation, tangent.accuracy()),
        ArrayOperation::Tanh(tangent) => validate_accuracy(operation, tangent.accuracy()),
        ArrayOperation::Exp(exponential) => validate_accuracy(operation, exponential.accuracy()),
        ArrayOperation::ExpM1(exponential) => validate_accuracy(operation, exponential.accuracy()),
        ArrayOperation::Log(logarithm) => validate_accuracy(operation, logarithm.accuracy()),
        ArrayOperation::Ln1p(logarithm) => validate_accuracy(operation, logarithm.accuracy()),
        ArrayOperation::Logistic(logistic) => validate_accuracy(operation, logistic.accuracy()),
        ArrayOperation::Atan2(_)
        | ArrayOperation::Erf(_)
        | ArrayOperation::Floor(_)
        | ArrayOperation::Ceil(_)
        | ArrayOperation::Round(_)
        | ArrayOperation::Not(_)
        | ArrayOperation::And(_)
        | ArrayOperation::Or(_)
        | ArrayOperation::Xor(_)
        | ArrayOperation::Shift(_)
        | ArrayOperation::CountLeadingZeros(_) => Ok(()),
        ArrayOperation::Reduce(reduction) if reduction.output_sharding().is_none() => {
            // A zero output extent eliminates all slices. A zero reduced extent still produces a value per slice.
            if output_count == 0 {
                return Ok(());
            }

            let input_shape = shape(&inputs[0])?;
            let extents = reduction.axes().iter().map(|&axis| input_shape[axis]).collect::<Vec<_>>();
            let count = checked_count(operation, &extents)?;

            // The interpreter wraps the count to the element type. A zero divisor always fails and a signed divisor
            // of -1 can overflow. Only 32-bit divisors can wrap within the signed native loop bounds.
            if reduction.kind() == ReductionKind::Mean
                && match output.data_type() {
                    DataType::I32 => matches!(count.max(1) as i32, 0 | -1),
                    DataType::U32 => count.max(1) as u32 == 0,
                    _ => false,
                }
            {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "the wrapped element count can make integer mean division invalid".to_owned(),
                });
            }

            Ok(())
        }
        ArrayOperation::Reduce(_) => Err(Error::Unsupported {
            operation: operation.name(),
            reason: "explicit reduction output sharding is unsupported".to_owned(),
        }),
        ArrayOperation::ArgMax(_) if inputs[0].data_type() == DataType::F32 && output.data_type() == DataType::I32 => {
            Ok(())
        }
        ArrayOperation::Dot(dot)
            if dot.precision().is_default()
                && (widened_dot || dot.accumulation_type().is_none())
                && dot.output_sharding().is_none()
                && output.data_type() != DataType::Boolean =>
        {
            if output_count == 0 {
                return Ok(());
            }

            let input_shape = shape(&inputs[0])?;
            checked_count(
                operation,
                &dot.dimensions()
                    .lhs_contracting_dimensions()
                    .iter()
                    .map(|&axis| input_shape[axis])
                    .collect::<Vec<_>>(),
            )?;

            Ok(())
        }
        ArrayOperation::Compare(_) | ArrayOperation::Select(_) | ArrayOperation::Transpose(_) => Ok(()),
        ArrayOperation::Reshape(reshape) if reshape.output_sharding().is_none() => Ok(()),
        ArrayOperation::Broadcast(_)
        | ArrayOperation::BroadcastLike(_)
        | ArrayOperation::Concatenate(_)
        | ArrayOperation::Slice(_) => Ok(()),
        ArrayOperation::ConvertElementType(conversion) => {
            let source = inputs[0].data_type();
            let target = output.data_type();

            if conversion.bitcast() {
                if source.bit_width() != target.bit_width() {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "bitcasts require equal element widths".to_owned(),
                    });
                }
            } else if !(e4m3_cast
                || float_to_integer
                || is_float(source) && is_float(target)
                || source.is_integer() && target.is_integer()
                || (source.is_integer() || source == DataType::Boolean)
                    && matches!(target, DataType::F32 | DataType::F64))
            {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "numeric conversion has no baseline scalar implementation".to_owned(),
                });
            }

            Ok(())
        }
        ArrayOperation::StopGradient(_) => Ok(()),
        _ => Err(Error::Unsupported {
            operation: operation.name(),
            reason: "operation or its metadata has no baseline scalar implementation".to_owned(),
        }),
    }
}

/// Returns the number of elements in `input` if every warp can compute `reduction` in registers with
/// [`Lowering::warp_extremum`], or [`None`] if the reduction needs its ordinary lowering.
///
/// The block must consist of complete warps, and the reduction must take the minimum or maximum of a whole rank-1
/// `U32` array of 32, 64, 96 or 128 elements. The upper limit bounds the unrolled work to four elements per thread.
/// Floating-point reductions never qualify because they keep their original order. Planning and emission both call this
/// function with the number of threads per block, so they agree on which results are uniform and need no storage.
pub(super) fn warp_extremum_width(threads: u32, input: &ArrayType, reduction: &ReduceOperation) -> Option<usize> {
    if !threads.is_multiple_of(32)
        || input.data_type() != DataType::U32
        || reduction.axes() != [0]
        || !matches!(reduction.kind(), ReductionKind::Min | ReductionKind::Max)
    {
        return None;
    }

    let shape = input.static_dimensions()?;
    let &[count] = shape.as_slice() else { return None };
    ((32..=128).contains(&count) && count.is_multiple_of(32)).then_some(count)
}

/// Returns whether each output element depends on one element of each input, selected by ordinary broadcasting, to
/// which [`Lowering::scalar`] applies the operation. [`validate`] checks the element types and metadata separately.
pub(super) fn is_pointwise(operation: &ArrayOperation<Array>) -> bool {
    matches!(
        operation,
        ArrayOperation::Min(_)
            | ArrayOperation::Max(_)
            | ArrayOperation::Clamp(_)
            | ArrayOperation::Sign(_)
            | ArrayOperation::Neg(_)
            | ArrayOperation::Abs(_)
            | ArrayOperation::Add(_)
            | ArrayOperation::Sub(_)
            | ArrayOperation::SaturatingSub(_)
            | ArrayOperation::Mul(_)
            | ArrayOperation::Div(_)
            | ArrayOperation::Rem(_)
            | ArrayOperation::Pow(_)
            | ArrayOperation::Sqrt(_)
            | ArrayOperation::Rsqrt(_)
            | ArrayOperation::Sin(_)
            | ArrayOperation::Cos(_)
            | ArrayOperation::Tan(_)
            | ArrayOperation::Tanh(_)
            | ArrayOperation::Atan2(_)
            | ArrayOperation::Exp(_)
            | ArrayOperation::ExpM1(_)
            | ArrayOperation::Log(_)
            | ArrayOperation::Ln1p(_)
            | ArrayOperation::Logistic(_)
            | ArrayOperation::Erf(_)
            | ArrayOperation::Floor(_)
            | ArrayOperation::Ceil(_)
            | ArrayOperation::Round(_)
            | ArrayOperation::Not(_)
            | ArrayOperation::And(_)
            | ArrayOperation::Or(_)
            | ArrayOperation::Xor(_)
            | ArrayOperation::Shift(_)
            | ArrayOperation::CountLeadingZeros(_)
            | ArrayOperation::Compare(_)
            | ArrayOperation::Select(_)
            | ArrayOperation::ConvertElementType(_)
            | ArrayOperation::StopGradient(_),
    )
}

/// Returns the MLIR integer predicate for a comparison. MLIR integers carry no signedness, so the predicate supplies
/// it. Boolean elements and dimension extents use unsigned ordering.
pub(super) fn integer_predicate(direction: ComparisonDirection, signed: bool) -> IntegerComparisonPredicate {
    match (direction, signed) {
        (ComparisonDirection::Equal, _) => IntegerComparisonPredicate::Equal,
        (ComparisonDirection::NotEqual, _) => IntegerComparisonPredicate::NotEqual,
        (ComparisonDirection::LessThan, true) => IntegerComparisonPredicate::SignedLessThan,
        (ComparisonDirection::LessThan, false) => IntegerComparisonPredicate::UnsignedLessThan,
        (ComparisonDirection::LessThanOrEqual, true) => IntegerComparisonPredicate::SignedLessThanOrEqual,
        (ComparisonDirection::LessThanOrEqual, false) => IntegerComparisonPredicate::UnsignedLessThanOrEqual,
        (ComparisonDirection::GreaterThan, true) => IntegerComparisonPredicate::SignedGreaterThan,
        (ComparisonDirection::GreaterThan, false) => IntegerComparisonPredicate::UnsignedGreaterThan,
        (ComparisonDirection::GreaterThanOrEqual, true) => IntegerComparisonPredicate::SignedGreaterThanOrEqual,
        (ComparisonDirection::GreaterThanOrEqual, false) => IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Validates `operation` and emits the code that writes its complete result to the physical storage of `output`.
    ///
    /// Each computation thread owns a disjoint set of output elements, which [`Self::distributed_groups`] assigns, or
    /// [`Self::distributed`] for a constant with equal elements. A constant with differing elements is the one
    /// exception, which the first thread writes alone. Nothing is emitted for an empty output. This function emits no
    /// barrier, so the caller must synchronize the threads before any of them consumes another thread's elements.
    ///
    /// Every operation except a constant goes through [`Self::view_element`], which also evaluates deferred outputs and
    /// individual elements assigned to selected warps.
    pub(super) fn array(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Buffer<'c, 't>],
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        validate(operation, &inputs.iter().map(|input| input.r#type.clone()).collect::<Vec<_>>(), &output.r#type)?;
        let output_shape = shape(&output.r#type)?;
        let data_type = output.r#type.data_type();
        let count = element_count(&output_shape);
        if count == 0 {
            return Ok(());
        }

        if let ArrayOperation::Constant(constant) = operation {
            if let Some(bits) = splat(constant.value()) {
                let value = self.literal(block, data_type, bits)?;
                self.distributed(block, count, |lowering, body, index| lowering.store(body, output, index, value))?;
            } else {
                // Admission guarantees dense row-major storage. One thread initializes each element once because
                // searching the literal for each output index would perform quadratic work.
                let bytes = constant.value().storage_bytes();
                let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
                self.with_participants(block, Participants::FirstThread, |lowering, body| {
                    for (index, element) in bytes.chunks_exact(width).enumerate() {
                        let position = lowering.index(body, index)?;
                        let value = lowering.literal(body, data_type, element_bits(element))?;
                        lowering.store(body, output, position, value)?;
                    }
                    Ok(())
                })?;
            }

            return Ok(());
        }

        let view = ScalarView::Array { operation: operation.clone(), inputs: inputs.to_vec() };
        let source =
            Buffer { owner: output.owner, storage: Storage::View(Rc::new(view)), r#type: output.r#type.clone() };

        self.distributed_groups(
            block,
            count,
            &source,
            |lowering, body, index| lowering.load(body, &source, index),
            |lowering, body, index, result| lowering.store(body, output, index, result),
        )
    }

    /// Computes the element at flat row-major `index` of a validated array expression and returns it in a register.
    ///
    /// [`Self::load`] calls this function for the elements that a thread owns in [`Self::array`] and for a deferred
    /// output (i.e., [`ScalarView::Array`]), so a consumer may load the element directly when all of its sources remain
    /// available. That avoids a shared allocation and a barrier for the entire result. Inputs can themselves be
    /// deferred, in which case their loads recurse. `index` must lie within `output`.
    pub(super) fn view_element(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Buffer<'c, 't>],
        output: &ArrayType,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let data_type = output.data_type();
        match operation {
            ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_) => self.literal(block, data_type, 0),
            ArrayOperation::One(_) | ArrayOperation::OneLike(_) => self.literal(block, data_type, one_bits(data_type)),
            ArrayOperation::Iota(iota) => {
                let coordinate = self.coordinates(block, index, &shape(output)?)?[iota.dimension()];
                self.iota(block, coordinate, data_type)
            }
            ArrayOperation::FillLike(fill) => {
                // The literal is a rank-0 array of the output data type, so its logical bytes encode one element.
                self.literal(block, data_type, element_bits(&fill.value().logical_bytes()))
            }
            ArrayOperation::IotaLike(iota) => {
                let coordinate = self.coordinates(block, index, &shape(output)?)?[iota.dimension()];
                self.iota(block, coordinate, data_type)
            }
            ArrayOperation::ArgMax(argmax) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.argmax(block, &inputs[0], &shape(&inputs[0].r#type)?, coordinates, argmax.axis())
            }
            ArrayOperation::Reduce(reduction) if reduction.axes().is_empty() => self.load(block, &inputs[0], index),
            ArrayOperation::Reduce(reduction) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.reduce(block, &inputs[0], &coordinates, reduction)
            }
            ArrayOperation::Dot(dot) => {
                // Finish the contraction from zero before a consuming addition. Seeding it with the other input to the
                // addition would change rounding at each step.
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                let input_shapes = [shape(&inputs[0].r#type)?, shape(&inputs[1].r#type)?];
                let dimensions = dot.dimensions();
                let left_contracting = dimensions.lhs_contracting_dimensions();
                let right_contracting = dimensions.rhs_contracting_dimensions();
                let left_batching = dimensions.lhs_batching_dimensions();
                let right_batching = dimensions.rhs_batching_dimensions();
                let contraction_shape = left_contracting.iter().map(|&axis| input_shapes[0][axis]).collect::<Vec<_>>();

                self.accumulate(
                    block,
                    element_count(&contraction_shape),
                    data_type,
                    0,
                    |body, contraction_index, accumulator| {
                        let contraction_coordinates = self.coordinates(body, contraction_index, &contraction_shape)?;
                        let mut left = vec![index; input_shapes[0].len()];
                        let mut right = vec![index; input_shapes[1].len()];

                        for (position, (&left_axis, &right_axis)) in
                            left_batching.iter().zip(right_batching).enumerate()
                        {
                            left[left_axis] = coordinates[position];
                            right[right_axis] = coordinates[position];
                        }

                        for (position, (&left_axis, &right_axis)) in
                            left_contracting.iter().zip(right_contracting).enumerate()
                        {
                            left[left_axis] = contraction_coordinates[position];
                            right[right_axis] = contraction_coordinates[position];
                        }

                        // Free axes follow the batch coordinates, left-hand side first.
                        let mut output_axis = left_batching.len();

                        for (axis, coordinate) in left.iter_mut().enumerate() {
                            if !left_batching.contains(&axis) && !left_contracting.contains(&axis) {
                                *coordinate = coordinates[output_axis];
                                output_axis += 1;
                            }
                        }

                        for (axis, coordinate) in right.iter_mut().enumerate() {
                            if !right_batching.contains(&axis) && !right_contracting.contains(&axis) {
                                *coordinate = coordinates[output_axis];
                                output_axis += 1;
                            }
                        }

                        let left_index = self.flat_index(body, &left, &input_shapes[0])?;
                        let right_index = self.flat_index(body, &right, &input_shapes[1])?;
                        let left = self.load(body, &inputs[0], left_index)?;
                        let right = self.load(body, &inputs[1], right_index)?;
                        let (left, right) = if inputs[0].r#type.data_type() == DataType::BF16 {
                            let wide = self.mlir_context.float32_type();
                            let left = append(body, arith::extf(left, wide, self.location)?)?;
                            let right = append(body, arith::extf(right, wide, self.location)?)?;
                            (left, right)
                        } else {
                            (left, right)
                        };

                        let product = self.multiply(body, data_type, left, right)?;
                        self.add(body, data_type, accumulator, product)
                    },
                )
            }
            ArrayOperation::Transpose(transpose) => {
                let input_shape = shape(&inputs[0].r#type)?;
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                let mut source_coordinates = coordinates.clone();
                for (axis, source_axis) in transpose.permutation().normalize(input_shape.len())?.into_iter().enumerate()
                {
                    source_coordinates[source_axis] = coordinates[axis];
                }

                let source = self.flat_index(block, &source_coordinates, &input_shape)?;
                self.load(block, &inputs[0], source)
            }
            ArrayOperation::Reshape(_) => self.load(block, &inputs[0], index),
            ArrayOperation::Broadcast(broadcast) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.broadcast(block, &inputs[0], broadcast.output_axes().iter().copied(), &coordinates)
            }
            ArrayOperation::BroadcastLike(broadcast) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.broadcast(block, &inputs[0], broadcast.output_axes().iter().copied(), &coordinates)
            }
            ArrayOperation::Concatenate(concatenate) => {
                let coordinates = self.coordinates(block, index, &shape(output)?)?;
                self.concatenate(block, inputs, concatenate.axis(), coordinates)
            }
            ArrayOperation::Slice(slice) => {
                let mut coordinates = self.coordinates(block, index, &shape(output)?)?;
                for ((coordinate, &start), &stride) in
                    coordinates.iter_mut().zip(slice.start_indices()).zip(slice.strides())
                {
                    let start = self.index(block, start)?;
                    let stride = self.index(block, stride)?;
                    let offset = append(block, arith::muli(*coordinate, stride, self.location)?)?;
                    *coordinate = append(block, arith::addi(offset, start, self.location)?)?;
                }

                let source = self.flat_index(block, &coordinates, &shape(&inputs[0].r#type)?)?;
                self.load(block, &inputs[0], source)
            }
            _ => self.pointwise(block, operation, inputs, output, index),
        }
    }

    /// Splits a flat row-major `index` into one coordinate per dimension. For example, index 7 of shape `[2, 5]` has
    /// the coordinates `[1, 2]`. [`Self::flat_index`] is the inverse.
    ///
    /// Empty dimensions occur only inside loops whose trip count is zero. Their divisor is one so that the unreachable
    /// arithmetic stays defined.
    pub(super) fn coordinates(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        mut index: KernelValue<'c, 't>,
        dimensions: &[usize],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let mut coordinates = Vec::with_capacity(dimensions.len());
        for &extent in dimensions.iter().rev() {
            let divisor = self.index(block, extent.max(1))?;
            coordinates.push(append(block, arith::remui(index, divisor, self.location)?)?);
            index = append(block, arith::divui(index, divisor, self.location)?)?;
        }
        coordinates.reverse();
        Ok(coordinates)
    }

    /// Combines logical coordinates into the flat element index of a dense row-major buffer. Without coordinates
    /// (i.e., for a rank-0 array) the index is zero.
    pub(super) fn flat_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        coordinates: &[KernelValue<'c, 't>],
        dimensions: &[usize],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let mut index = self.index(block, 0)?;
        for (&coordinate, &extent) in coordinates.iter().zip(dimensions) {
            let scale = self.index(block, extent)?;
            let scaled = append(block, arith::muli(index, scale, self.location)?)?;
            index = append(block, arith::addi(scaled, coordinate, self.location)?)?;
        }
        Ok(index)
    }

    /// Emits a scalar constant of type `data_type` from its exact encoding in the low bits of `bits`, including NaN
    /// payloads and signed zeros. Floating-point constants are built as integers and then reinterpreted. Packed formats
    /// such as `F8E4M3FN` stay integers because that is their storage type.
    pub(super) fn literal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        bits: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        // Predicates occupy a byte in a host array but use `i1` in the kernel.
        let width = if data_type == DataType::Boolean { 1 } else { data_type.bit_width() };
        let integer = self.integer(block, width, bits)?;
        if is_float(data_type) {
            append(block, arith::bitcast(integer, element_type(self.mlir_context, data_type)?, self.location)?)
        } else {
            Ok(integer)
        }
    }

    /// Adds two values of the admitted scalar type `data_type`. Integers wrap on overflow.
    pub(super) fn add(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if is_float(data_type) {
            append(block, arith::addf(left, right, self.location)?)
        } else {
            append(block, arith::addi(left, right, self.location)?)
        }
    }

    /// Converts the output coordinate along the varying axis of an iota to the output element type. A 32-bit integer
    /// keeps the low bits of the coordinate.
    pub(super) fn iota(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        coordinate: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer_type = self.mlir_context.signless_integer_type(64);
        let value = append(block, arith::index_cast(coordinate, integer_type, self.location)?)?;
        Ok(match data_type {
            DataType::F32 | DataType::F64 => {
                append(block, arith::sitofp(value, element_type(self.mlir_context, data_type)?, self.location)?)?
            }
            DataType::I64 | DataType::U64 => value,
            DataType::I32 | DataType::U32 => {
                append(block, arith::trunci(value, element_type(self.mlir_context, data_type)?, self.location)?)?
            }
            _ => unreachable!("validated iota elements are 32-bit or 64-bit numbers"),
        })
    }

    /// Loads the input element that a broadcast copies to the output element at `coordinates`. `output_axes` names the
    /// output axis of each input axis in order. Unit input axes always read their only element, so they stretch to any
    /// output extent.
    pub(super) fn broadcast(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        output_axes: impl Iterator<Item = usize>,
        coordinates: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let input_shape = shape(&input.r#type)?;
        let source_coordinates = output_axes
            .enumerate()
            .map(
                |(axis, output_axis)| {
                    if input_shape[axis] == 1 { self.index(block, 0) } else { Ok(coordinates[output_axis]) }
                },
            )
            .collect::<Result<Vec<_>, _>>()?;
        let source = self.flat_index(block, &source_coordinates, &input_shape)?;
        self.load(block, input, source)
    }

    /// Loads the element at `coordinates` of the concatenation of `inputs` along `axis`.
    ///
    /// Nested branches test the inputs in order. Only the branch of the input that holds the element loads it, so no
    /// thread reads outside an input.
    fn concatenate(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        axis: usize,
        mut coordinates: Vec<KernelValue<'c, 't>>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let (input, remaining) = inputs.split_first().unwrap();
        let input_shape = shape(&input.r#type)?;
        if remaining.is_empty() {
            let source = self.flat_index(block, &coordinates, &input_shape)?;
            return self.load(block, input, source);
        }

        let extent = self.index(block, input_shape[axis])?;
        let less = IntegerComparisonPredicate::UnsignedLessThan;
        let inside = append(block, arith::cmpi(coordinates[axis], extent, less, self.location)?)?;

        let mut current = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let element = self.concatenate(&mut current, &inputs[..1], axis, coordinates.clone())?;
        current.append_operation(scf::r#yield(&[element], self.location)?)?;

        let mut next = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        coordinates[axis] = append(&mut next, arith::subi(coordinates[axis], extent, self.location)?)?;
        let other = self.concatenate(&mut next, remaining, axis, coordinates)?;
        next.append_operation(scf::r#yield(&[other], self.location)?)?;

        let types = [element.r#type()?];
        append(block, scf::r#if(inside, &types, current.try_into()?, Some(next.try_into()?), self.location)?)
    }

    /// Computes the minimum or maximum of a `U32` vector in every warp and returns it as a uniform scalar.
    ///
    /// Each thread first reduces the elements at its own index modulo 32, then `redux.sync` combines the 32 threads
    /// of its warp. For 128 elements this is:
    ///
    /// ```text
    ///   warp thread 0    elements  0, 32, 64,  96 ──▶ register ──┐
    ///   warp thread 1    elements  1, 33, 65,  97 ──▶ register ──┼──▶ `redux.sync` ──▶ result
    ///     ⋮                                                      │                 in every thread
    ///   warp thread 31   elements 31, 63, 95, 127 ──▶ register ──┘
    /// ```
    ///
    /// All warps repeat the whole computation, so the result needs no shared memory. Every thread of the block
    /// must reach this code because the native instruction names all 32 threads of the warp. `count` must come from
    /// [`warp_extremum_width`]. The caller emits a block barrier afterwards when a later write could overwrite `input`
    /// while another thread still reads it. In the body, `lane` is the index of the thread within its warp.
    pub(super) fn warp_extremum(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        kind: ReductionKind,
        count: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let width = self.index(block, 32)?;
        let lane = append(block, arith::remui(self.thread, width, self.location)?)?;
        let mut result = self.load(block, input, lane)?;
        for start in (32..count).step_by(32) {
            let offset = self.index(block, start)?;
            let index = append(block, arith::addi(lane, offset, self.location)?)?;
            let value = self.load(block, input, index)?;
            result = self.combine(block, kind, DataType::U32, None, result, value)?;
        }
        let name = match kind {
            ReductionKind::Min => "llvm.nvvm.redux.sync.umin",
            ReductionKind::Max => "llvm.nvvm.redux.sync.umax",
            _ => unreachable!(),
        };
        let mask = self.integer(block, 32, u64::from(u32::MAX))?;
        self.integer_intrinsic(block, name, &[result, mask], 32)
    }

    /// Emits a loop over the indices `0..count` that carries one scalar and returns the final carry.
    ///
    /// Reductions and dot products use it to visit their elements in a fixed order. The loop runs entirely in the
    /// calling thread. If `count` is zero, the result is the identity and no loop is emitted.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the loop.
    ///   - `count`: Static number of iterations.
    ///   - `data_type`: Element type of the carried scalar.
    ///   - `identity`: Exact encoding of the initial carry (see [`reduction_identity`]).
    ///   - `function`: Emits the loop body from the iteration index and the current carry, and returns the next carry.
    pub(super) fn accumulate(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        count: usize,
        data_type: DataType,
        identity: u64,
        function: impl FnOnce(
            &mut DetachedBlock<'c, 't>,
            KernelValue<'c, 't>,
            KernelValue<'c, 't>,
        ) -> Result<KernelValue<'c, 't>, Error>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let identity = self.literal(block, data_type, identity)?;
        if count == 0 {
            return Ok(identity);
        }

        let lower = self.index(block, 0)?;
        let upper = self.index(block, count)?;
        let step = self.index(block, 1)?;
        let mut body = self.mlir_context.block(&[
            (self.mlir_context.index_type().as_ref(), self.location),
            (element_type(self.mlir_context, data_type)?, self.location),
        ]);
        let index = body.argument(0)?.as_ref();
        let accumulator = body.argument(1)?.as_ref();
        let result = function(&mut body, index, accumulator)?;

        body.append_operation(scf::r#yield(&[result], self.location)?)?;

        append(block, scf::r#for(lower, upper, step, &[identity], false, body.try_into()?, self.location)?)
    }

    /// Reduces the input slice that belongs to the output element at `coordinates` and returns the reduced scalar.
    ///
    /// The slice is folded in the interpreter's row-major order, independently of the order in which the operation
    /// lists its axes. A log-sum-exp reduction passes over the slice twice, first for its maximum and then for the sum
    /// of the shifted exponentials.
    fn reduce(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        coordinates: &[KernelValue<'c, 't>],
        reduction: &ReduceOperation,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let data_type = input.r#type.data_type();
        let input_shape = shape(&input.r#type)?;

        let mut axes = reduction.axes().to_vec();
        axes.sort_unstable();
        let extents = axes.iter().map(|&axis| input_shape[axis]).collect::<Vec<_>>();
        let count = element_count(&extents);

        let load = |body: &mut DetachedBlock<'c, 't>, index| {
            let mut source = Vec::with_capacity(input_shape.len());
            source.extend_from_slice(coordinates);
            for (&axis, coordinate) in axes.iter().zip(self.coordinates(body, index, &extents)?) {
                source.insert(axis, coordinate);
            }
            let offset = self.flat_index(body, &source, &input_shape)?;
            self.load(body, input, offset)
        };

        // Shifting by a finite maximum avoids overflow. An infinite shift would turn equal infinities into NaNs,
        // so leave these slices unshifted. NaNs in the input still propagate through the exponential sum.
        let kind = reduction.kind();
        let shift = if kind == ReductionKind::LogSumExp {
            let initial = reduction_identity(ReductionKind::Max, data_type);
            let maximum = self.accumulate(block, count, data_type, initial, |body, index, maximum| {
                let value = load(body, index)?;
                self.maximum(body, data_type, maximum, value)
            })?;
            Some(self.reduction_shift(block, data_type, maximum)?)
        } else {
            None
        };

        // Adjacent threads reduce different rows. A four-word load spreads their accesses across four shared memory
        // banks even when the row stride is a multiple of 32 words. Fold the elements in order to preserve rounding.
        let initial = reduction_identity(kind, data_type);
        let result = if matches!(input.storage, Storage::Shared(_))
            && data_type == DataType::F32
            && axes == [input_shape.len() - 1]
            && count >= 4
            && count.is_multiple_of(4)
        {
            let row = self.flat_index(block, coordinates, &input_shape[..coordinates.len()])?;
            let columns = self.index(block, count)?;
            let start = append(block, arith::muli(row, columns, location)?)?;
            let width = self.index(block, 4)?;
            let element = self.mlir_context.float32_type();
            let vector = self.mlir_context.vector_type(element, &[VectorTypeDimension::Fixed(4)], location)?;
            let alignment = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(64), 16);
            self.accumulate(block, count / 4, data_type, initial, |body, index, mut accumulator| {
                let column = append(body, arith::muli(index, width, location)?)?;
                let offset = append(body, arith::addi(start, column, location)?)?;
                self.record_access(input, ReferenceAccessMode::Read);
                let values = append(
                    body,
                    vector::load(
                        vector::LoadArguments {
                            base: input.memref(),
                            indices: vec![offset],
                            result_type: vector.as_ref(),
                            non_temporal: None,
                            alignment: Some(alignment),
                        },
                        location,
                    )?,
                )?;
                for position in 0..4 {
                    let position = self.integer(body, 32, position)?;
                    let value = append(body, llvm::extract_element(values, position, element.as_ref(), location)?)?;
                    accumulator = self.combine(body, kind, data_type, shift, accumulator, value)?;
                }
                Ok(accumulator)
            })?
        } else {
            self.accumulate(block, count, data_type, initial, |body, index, accumulator| {
                let value = load(body, index)?;
                self.combine(body, kind, data_type, shift, accumulator, value)
            })?
        };

        self.reduction_result(block, kind, data_type, count, shift, result)
    }

    /// Returns the value to subtract from each element of a log-sum-exp reduction before its exponential, which is
    /// `maximum` if it is finite and zero otherwise. Only a finite maximum can be subtracted safely, because equal
    /// infinities would turn into NaNs. [`Self::reduction_result`] adds the shift back.
    pub(super) fn reduction_shift(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        maximum: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let finite = append(block, math::is_finite(maximum, self.location)?)?;
        let zero = self.literal(block, data_type, 0)?;
        append(block, arith::select(finite, maximum, zero, self.location)?)
    }

    /// Folds one element into the running result of a reduction and returns the new accumulator.
    ///
    /// The caller supplies the elements in order, which preserves the rounding of the scalar calculation. `shift` is
    /// present only for a log-sum-exp reduction, where each element contributes `exp(value - shift)`. Boolean `Any` and
    /// `All` reductions are the maximum and the minimum.
    pub(super) fn combine(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: ReductionKind,
        data_type: DataType,
        shift: Option<KernelValue<'c, 't>>,
        accumulator: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let value = if let Some(shift) = shift {
            let shifted = append(block, arith::subf(value, shift, self.location)?)?;
            append(block, math::exp(shifted, self.location)?)?
        } else {
            value
        };

        match kind {
            ReductionKind::Sum | ReductionKind::Mean | ReductionKind::LogSumExp => {
                self.add(block, data_type, accumulator, value)
            }
            ReductionKind::Product => self.multiply(block, data_type, accumulator, value),
            ReductionKind::Max | ReductionKind::Any => self.maximum(block, data_type, accumulator, value),
            ReductionKind::Min | ReductionKind::All => self.minimum(block, data_type, accumulator, value),
        }
    }

    /// Turns the accumulator of a complete slice of `count` elements into the result of the reduction. With a `shift`,
    /// this is `log(result) + shift`. A mean divides by `count`. Every other kind returns the accumulator unchanged.
    pub(super) fn reduction_result(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: ReductionKind,
        data_type: DataType,
        count: usize,
        shift: Option<KernelValue<'c, 't>>,
        result: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        if let Some(shift) = shift {
            let logarithm = append(block, math::log(result, location)?)?;
            return append(block, arith::addf(logarithm, shift, location)?);
        }

        if kind != ReductionKind::Mean {
            return Ok(result);
        }

        // Empty floating-point means produce NaN from 0 / 0. Empty integer means retain their zero sum.
        let divisor = match data_type {
            DataType::F32 => u64::from((count as f32).to_bits()),
            DataType::F64 => (count as f64).to_bits(),
            _ => count.max(1) as u64,
        };

        let divisor = self.literal(block, data_type, divisor)?;

        self.divide(block, data_type, false, result, divisor)
    }

    /// Returns the `I32` index of the largest `F32` element along `axis`. The first NaN wins if there is one, and
    /// otherwise the first of several equal maxima.
    ///
    /// The loop scans exactly the logical extent of the reduced axis in increasing index order. Carrying both the
    /// largest element and its index avoids rereading the winning element. `coordinates` holds the output coordinates,
    /// which are those of the input without `axis`. Type inference has established a non-empty axis whose last index
    /// fits the result.
    fn argmax(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        input_shape: &[usize],
        mut coordinates: Vec<KernelValue<'c, 't>>,
        axis: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let lower = self.index(block, 0)?;
        let upper = self.index(block, input_shape[axis])?;
        let step = self.index(block, 1)?;
        let initial = self.literal(block, DataType::F32, u64::from(f32::NEG_INFINITY.to_bits()))?;

        let index_type = self.mlir_context.index_type().as_ref();
        let mut body = self.mlir_context.block(&[
            (index_type, location),
            (self.mlir_context.float32_type().as_ref(), location),
            (index_type, location),
        ]);
        let index = body.argument(0)?.as_ref();
        let maximum = body.argument(1)?.as_ref();
        let position = body.argument(2)?.as_ref();

        coordinates.insert(axis, index);
        let source = self.flat_index(&mut body, &coordinates, input_shape)?;
        let candidate = self.load(&mut body, input, source)?;

        // A NaN wins against every number and then remains selected. Strict comparison preserves the first of equal
        // maxima, including opposite signed zeros and rows containing only negative infinity.
        let ordered =
            append(&mut body, arith::cmpf(maximum, maximum, FloatingPointComparisonPredicate::Ordered, location)?)?;
        let greater = append(
            &mut body,
            arith::cmpf(candidate, maximum, FloatingPointComparisonPredicate::UnorderedOrGreaterThan, location)?,
        )?;
        let replace = append(&mut body, arith::andi(ordered, greater, location)?)?;
        let value = append(&mut body, arith::select(replace, candidate, maximum, location)?)?;
        let selected = append(&mut body, arith::select(replace, index, position, location)?)?;
        body.append_operation(scf::r#yield(&[value, selected], location)?)?;

        let result = block.append_operation(scf::r#for(
            lower,
            upper,
            step,
            &[initial, lower],
            false,
            body.try_into()?,
            location,
        )?)?;

        append(
            block,
            arith::index_cast(result.result(1)?.as_ref(), self.mlir_context.signless_integer_type(32), location)?,
        )
    }

    /// Multiplies two values with the same rounding or wrapping behavior in dots, products and pointwise arithmetic.
    fn multiply(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if is_float(data_type) {
            append(block, arith::mulf(left, right, self.location)?)
        } else {
            append(block, arith::muli(left, right, self.location)?)
        }
    }

    /// Computes the quotient or, if `remainder` is set, the remainder of two values in means and pointwise arithmetic.
    ///
    /// The native integer instructions are undefined for a zero divisor and for the signed minimum divided by -1.
    /// Unless a literal divisor excludes both cases, a guard replaces the divisor by one when either occurs. Dividing
    /// the signed minimum by one gives the wrapped results for -1. A zero divisor then selects a quotient with all bits
    /// set or the dividend as the remainder.
    ///
    /// A floating-point remainder calls the function that [`declare_remainder_functions`] declares.
    fn divide(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        remainder: bool,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        if remainder && let Some(function) = remainder_function(data_type) {
            let function = self.mlir_context.flat_symbol_ref_attribute(function).as_ref();
            let (inputs, output) = ([left, right], left.r#type()?);
            return append(
                block,
                llvm::call(&inputs, &[], output, None, Some(function), None, None, None, None, None, None, location)?,
            );
        } else if is_float(data_type) {
            return append(block, arith::divf(left, right, location)?);
        }

        let signed = data_type.is_signed();
        let divide = |block: &mut DetachedBlock<'c, 't>, divisor| match (remainder, signed) {
            (false, true) => append(block, arith::divsi(left, divisor, location)?),
            (false, false) => append(block, arith::divui(left, divisor, location)?),
            (true, true) => append(block, arith::remsi(left, divisor, location)?),
            (true, false) => append(block, arith::remui(left, divisor, location)?),
        };

        let producer = right.cast::<OperationResultRef>().and_then(|result| result.operation().ok());
        let literal = producer
            .filter(|operation| operation.name().as_str() == Ok("arith.constant"))
            .and_then(|operation| operation.integer_attribute(arith::CONSTANT_VALUE_ATTRIBUTE).ok())
            .map(|value| value.signless_value());
        if literal.is_some_and(|value| value != 0 && (value != -1 || !signed)) {
            return divide(block, right);
        }

        let equal = IntegerComparisonPredicate::Equal;
        let zero = self.literal(block, data_type, 0)?;
        let one = self.literal(block, data_type, 1)?;
        let ones = self.literal(block, data_type, u64::MAX)?;
        let zero_divisor = append(block, arith::cmpi(right, zero, equal, location)?)?;
        let undefined = if signed {
            let minimum = self.literal(block, data_type, reduction_identity(ReductionKind::Max, data_type))?;
            let left_minimum = append(block, arith::cmpi(left, minimum, equal, location)?)?;
            let right_minus_one = append(block, arith::cmpi(right, ones, equal, location)?)?;
            let overflow = append(block, arith::andi(left_minimum, right_minus_one, location)?)?;
            append(block, arith::ori(zero_divisor, overflow, location)?)?
        } else {
            zero_divisor
        };

        let divisor = append(block, arith::select(undefined, one, right, location)?)?;
        let result = divide(block, divisor)?;
        append(block, arith::select(zero_divisor, if remainder { left } else { ones }, result, location)?)
    }

    /// Returns the greater element, propagating NaNs and ordering negative zero below positive zero. For Boolean
    /// elements this is the logical disjunction.
    fn maximum(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        match data_type {
            DataType::Boolean => append(block, arith::ori(left, right, self.location)?),
            DataType::I32 | DataType::I64 => {
                let [left, right] = [self.flip_sign(block, data_type, left)?, self.flip_sign(block, data_type, right)?];
                let maximum = append(block, arith::maxui(left, right, self.location)?)?;
                self.flip_sign(block, data_type, maximum)
            }
            DataType::U32 | DataType::U64 => append(block, arith::maxui(left, right, self.location)?),
            _ => append(block, arith::maximumf(left, right, self.location)?),
        }
    }

    /// Returns the lesser element under the same ordering as [`Self::maximum`], also propagating NaNs. For Boolean
    /// elements this is the logical conjunction.
    fn minimum(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        match data_type {
            DataType::Boolean => append(block, arith::andi(left, right, self.location)?),
            DataType::I32 | DataType::I64 => {
                let [left, right] = [self.flip_sign(block, data_type, left)?, self.flip_sign(block, data_type, right)?];
                let minimum = append(block, arith::minui(left, right, self.location)?)?;
                self.flip_sign(block, data_type, minimum)
            }
            DataType::U32 | DataType::U64 => append(block, arith::minui(left, right, self.location)?),
            _ => append(block, arith::minimumf(left, right, self.location)?),
        }
    }

    /// Flips the sign bit of a signed integer, so that an unsigned comparison of two flipped values orders them like a
    /// signed comparison of the original ones. [`Self::maximum`] and [`Self::minimum`] use this to avoid the signed
    /// 32-bit instructions.
    ///
    /// Versions 12.8 through 13.2 of `ptxas` merge two nested `max.s32` or `min.s32` instructions and can drop the
    /// negation of an input. For example, `max(max(x, -x), y)` returns `y` for `x = -999` and `y = -923`. LLVM also
    /// uses these instructions for the extrema of `I64` values that it can prove to fit into 32 bits.
    fn flip_sign(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let sign = self.literal(block, data_type, 1 << (data_type.bit_width() - 1))?;
        append(block, arith::xori(value, sign, self.location)?)
    }

    /// Computes the element at row-major `index` of a pointwise operation. Loads the matching element of each input,
    /// broadcasting it to the output shape with trailing axes aligned, and applies [`Self::scalar`].
    fn pointwise(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Buffer<'c, 't>],
        output: &ArrayType,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        // A matching shape uses the same flat index, even when comparisons or conversions change element types.
        // Only broadcasting an input of positive rank requires the output coordinates.
        let mut coordinates = Vec::new();
        let mut values = Vec::with_capacity(inputs.len());
        for input in inputs {
            let value = if input.r#type.shape() == output.shape() {
                self.load(block, input, index)?
            } else if input.r#type.rank() == 0 {
                let zero = self.index(block, 0)?;
                self.load(block, input, zero)?
            } else {
                if coordinates.is_empty() {
                    coordinates = self.coordinates(block, index, &shape(output)?)?;
                }
                let offset = output.rank() - input.r#type.rank();
                self.broadcast(block, input, offset..output.rank(), &coordinates)?
            };
            values.push(value);
        }

        self.scalar(block, operation, inputs.last().unwrap().r#type.data_type(), output.data_type(), &values)
    }

    /// Applies a pointwise operation to scalars that the caller has already loaded, and returns the output scalar.
    ///
    /// Product pipelines call this function directly for elements that they keep in registers. An exponential uses the
    /// hardware approximation `ex2.approx.ftz` only if the option is enabled, the element type is `F32` and the
    /// operation requests default accuracy. A conversion to `F8E4M3FN` saturates, so planning must have bounded its
    /// input.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the scalar operations.
    ///   - `operation`: Operation for which [`is_pointwise`] returns `true`.
    ///   - `source`: Element type of the last input. This determines the signedness of an exponent, a conversion
    ///     input or the two inputs to a comparison.
    ///   - `data_type`: Element type of the output.
    ///   - `values`: One scalar per input, in input order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the operation is not pointwise.
    pub(super) fn scalar(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        source: DataType,
        data_type: DataType,
        values: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        Ok(match operation {
            ArrayOperation::Min(_) => self.minimum(block, data_type, values[0], values[1])?,
            ArrayOperation::Max(_) => self.maximum(block, data_type, values[0], values[1])?,
            ArrayOperation::Clamp(_) => {
                let bounded = self.maximum(block, data_type, values[1], values[0])?;
                self.minimum(block, data_type, bounded, values[2])?
            }
            ArrayOperation::Sign(_) if is_float(data_type) => {
                // Signed zeros and NaNs are their own signs.
                let zero = self.literal(block, data_type, 0)?;
                let one = self.literal(block, data_type, one_bits(data_type))?;
                let ordered = FloatingPointComparisonPredicate::NotUnorderedOrEqual;
                let signed = append(block, arith::cmpf(values[0], zero, ordered, location)?)?;
                let unit = append(block, math::copysign(one, values[0], location)?)?;
                append(block, arith::select(signed, unit, values[0], location)?)?
            }
            ArrayOperation::Sign(_) => {
                let one = self.literal(block, data_type, 1)?;
                let bounded = self.minimum(block, data_type, values[0], one)?;
                if data_type.is_signed() {
                    let negative = self.literal(block, data_type, u64::MAX)?;
                    self.maximum(block, data_type, bounded, negative)?
                } else {
                    bounded
                }
            }
            ArrayOperation::Neg(_) if is_float(data_type) => append(block, arith::negf(values[0], location)?)?,
            ArrayOperation::Neg(_) if data_type == DataType::I32 => {
                // LLVM turns a comparison and a selection into `max.s32` or `min.s32`, where `ptxas` can drop the
                // negation of `neg.s32`, as [`Self::flip_sign`] describes. It also turns equivalent operations back
                // into `neg.s32`, so this needs explicit instructions.
                let assembly = "not.b32 $0, $1;\nadd.s32 $0, $0, 1;";
                self.inline_assembly(block, assembly, "=&r,r", &values[..1], values[0].r#type()?)?
            }
            ArrayOperation::Neg(_) => {
                let zero = self.literal(block, data_type, 0)?;
                append(block, arith::subi(zero, values[0], location)?)?
            }
            ArrayOperation::Abs(_) if is_float(data_type) => append(block, math::absf(values[0], location)?)?,
            ArrayOperation::Abs(_) => {
                // The signed minimum wraps to itself.
                append(block, math::absi(values[0], location)?)?
            }
            ArrayOperation::Add(_) => self.add(block, data_type, values[0], values[1])?,
            ArrayOperation::Sub(_) if is_float(data_type) => {
                append(block, arith::subf(values[0], values[1], location)?)?
            }
            ArrayOperation::Sub(_) => append(block, arith::subi(values[0], values[1], location)?)?,
            ArrayOperation::SaturatingSub(_) if data_type.is_signed() => {
                append(block, llvm::intr_ssub_sat(values[0], values[1], values[0].r#type()?, location)?)?
            }
            ArrayOperation::SaturatingSub(_) => {
                append(block, llvm::intr_usub_sat(values[0], values[1], values[0].r#type()?, location)?)?
            }
            ArrayOperation::Mul(_) => self.multiply(block, data_type, values[0], values[1])?,
            ArrayOperation::Div(_) => self.divide(block, data_type, false, values[0], values[1])?,
            ArrayOperation::Rem(_) => self.divide(block, data_type, true, values[0], values[1])?,
            ArrayOperation::Pow(_) => {
                // A large odd exponent can round to an even one. Convert before evaluating the power, even for
                // a negative base whose sign would be different with an exact integer exponent.
                let target = element_type(self.mlir_context, data_type)?;
                let base = if values[0].r#type()? == target {
                    values[0]
                } else {
                    append(block, arith::extf(values[0], target, location)?)?
                };
                let exponent = if source.is_integer() {
                    self.integer_to_float(block, values[1], source, target)?
                } else if source == data_type {
                    values[1]
                } else {
                    append(block, arith::extf(values[1], target, location)?)?
                };
                append(block, math::powf(base, exponent, location)?)?
            }
            ArrayOperation::Sqrt(_) => append(block, math::sqrt(values[0], location)?)?,
            ArrayOperation::Rsqrt(_) => append(block, math::rsqrt(values[0], location)?)?,
            ArrayOperation::Sin(_) => append(block, math::sin(values[0], location)?)?,
            ArrayOperation::Cos(_) => append(block, math::cos(values[0], location)?)?,
            ArrayOperation::Tan(_) => append(block, math::tan(values[0], location)?)?,
            ArrayOperation::Tanh(_) => append(block, math::tanh(values[0], location)?)?,
            ArrayOperation::Atan2(_) => append(block, math::atan2(values[0], values[1], location)?)?,
            ArrayOperation::Exp(exp)
                if self.exponential != Exponential::Default
                    && data_type == DataType::F32
                    && exp.accuracy() == Accuracy::Default =>
            {
                let scale = self.literal(block, data_type, u64::from(std::f32::consts::LOG2_E.to_bits()))?;
                let exponent = append(block, arith::mulf(values[0], scale, location)?)?;
                self.intrinsic(block, "llvm.nvvm.ex2.approx.ftz", &[exponent], exponent.r#type()?)?
            }
            ArrayOperation::Exp(_) => append(block, math::exp(values[0], location)?)?,
            ArrayOperation::ExpM1(_) => append(block, math::expm1(values[0], location)?)?,
            ArrayOperation::Log(_) => append(block, math::log(values[0], location)?)?,
            ArrayOperation::Ln1p(_) => append(block, math::log1p(values[0], location)?)?,
            ArrayOperation::Logistic(_) => {
                // Compute `1 / (1 + e)` for non-negative inputs and `e / (1 + e)` for the others, where `e` is the
                // exponential of the negated magnitude and thus cannot overflow.
                let zero = self.literal(block, data_type, 0)?;
                let one = self.literal(block, data_type, one_bits(data_type))?;
                let magnitude = append(block, math::absf(values[0], location)?)?;
                let exponent = append(block, arith::negf(magnitude, location)?)?;
                let exponential = append(block, math::exp(exponent, location)?)?;

                let predicate = FloatingPointComparisonPredicate::GreaterThanOrEqual;
                let positive = append(block, arith::cmpf(values[0], zero, predicate, location)?)?;
                let numerator = append(block, arith::select(positive, one, exponential, location)?)?;
                let denominator = append(block, arith::addf(one, exponential, location)?)?;
                append(block, arith::divf(numerator, denominator, location)?)?
            }
            ArrayOperation::Erf(_) => append(block, math::erf(values[0], location)?)?,
            ArrayOperation::Floor(_) => append(block, math::floor(values[0], location)?)?,
            ArrayOperation::Ceil(_) => append(block, math::ceil(values[0], location)?)?,
            ArrayOperation::Round(round) => match round.rounding_method() {
                RoundingMethod::ToNearestEven => append(block, math::round_even(values[0], location)?)?,
                RoundingMethod::AwayFromZero => append(block, math::round(values[0], location)?)?,
            },
            ArrayOperation::Not(_) => {
                let ones = self.literal(block, data_type, u64::MAX)?;
                append(block, arith::xori(values[0], ones, location)?)?
            }
            ArrayOperation::And(_) => append(block, arith::andi(values[0], values[1], location)?)?,
            ArrayOperation::Or(_) => append(block, arith::ori(values[0], values[1], location)?)?,
            ArrayOperation::Xor(_) => append(block, arith::xori(values[0], values[1], location)?)?,
            // The native shifts are undefined for amounts of at least the bit width, including negative ones.
            ArrayOperation::Shift(shift) => match shift.kind() {
                kind @ (ShiftKind::Left | ShiftKind::RightLogical) => {
                    let width = self.literal(block, data_type, data_type.bit_width() as u64)?;
                    let less = IntegerComparisonPredicate::UnsignedLessThan;
                    let inside = append(block, arith::cmpi(values[1], width, less, location)?)?;
                    let shifted = if kind == ShiftKind::Left {
                        append(block, arith::shli(values[0], values[1], location)?)?
                    } else {
                        append(block, arith::shrui(values[0], values[1], location)?)?
                    };
                    let zero = self.literal(block, data_type, 0)?;
                    append(block, arith::select(inside, shifted, zero, location)?)?
                }
                ShiftKind::RightArithmetic => {
                    let last = self.literal(block, data_type, data_type.bit_width() as u64 - 1)?;
                    let amount = append(block, arith::minui(values[1], last, location)?)?;
                    append(block, arith::shrsi(values[0], amount, location)?)?
                }
            },
            ArrayOperation::CountLeadingZeros(_) => append(block, math::count_leading_zeros(values[0], location)?)?,
            ArrayOperation::Compare(compare) => {
                let direction = compare.direction();
                if is_float(source) {
                    let predicate = match direction {
                        ComparisonDirection::Equal => FloatingPointComparisonPredicate::Equal,
                        ComparisonDirection::NotEqual => FloatingPointComparisonPredicate::NotEqual,
                        ComparisonDirection::LessThan => FloatingPointComparisonPredicate::LessThan,
                        ComparisonDirection::LessThanOrEqual => FloatingPointComparisonPredicate::LessThanOrEqual,
                        ComparisonDirection::GreaterThan => FloatingPointComparisonPredicate::GreaterThan,
                        ComparisonDirection::GreaterThanOrEqual => FloatingPointComparisonPredicate::GreaterThanOrEqual,
                    };
                    append(block, arith::cmpf(values[0], values[1], predicate, location)?)?
                } else {
                    let predicate = integer_predicate(direction, source.is_signed());
                    append(block, arith::cmpi(values[0], values[1], predicate, location)?)?
                }
            }
            ArrayOperation::Select(_) => append(block, arith::select(values[0], values[1], values[2], location)?)?,
            ArrayOperation::ConvertElementType(conversion) => {
                let source_width = source.bit_width();
                let target_width = data_type.bit_width();
                let target_type = element_type(self.mlir_context, data_type)?;
                if values[0].r#type()? == target_type {
                    values[0]
                } else if conversion.bitcast() {
                    append(block, arith::bitcast(values[0], target_type, location)?)?
                } else if data_type == DataType::F8E4M3FN {
                    let pair = self.e4m3_pair(block, values[0], values[0])?;
                    append(block, arith::trunci(pair, target_type, location)?)?
                } else if (source.is_integer() || source == DataType::Boolean) && is_float(data_type) {
                    self.integer_to_float(block, values[0], source, target_type)?
                } else if source.is_integer() {
                    // Integer narrowing keeps the low bits. Widening follows the source's signedness, including when
                    // an index changes signedness on its way from a loop counter to an unsigned tile coordinate.
                    if source_width > target_width {
                        append(block, arith::trunci(values[0], target_type, location)?)?
                    } else if source.is_signed() {
                        append(block, arith::extsi(values[0], target_type, location)?)?
                    } else {
                        append(block, arith::extui(values[0], target_type, location)?)?
                    }
                } else if data_type.is_integer() {
                    // Ordinary floating-point casts produce poison on NaNs and overflow. The saturating intrinsics
                    // also define those cases. Widen half-precision inputs exactly to a native conversion input.
                    let value = if source_width < 32 {
                        append(block, arith::extf(values[0], self.mlir_context.float32_type(), location)?)?
                    } else {
                        values[0]
                    };
                    let name = if data_type.is_signed() { "llvm.fptosi.sat" } else { "llvm.fptoui.sat" };
                    self.intrinsic(block, name, &[value], target_type)?
                } else if source_width < target_width {
                    append(block, arith::extf(values[0], target_type, location)?)?
                } else if source_width > target_width {
                    append(block, arith::truncf(values[0], target_type, location)?)?
                } else {
                    // `F16` and `BF16` share a storage width but have different exponent and significand ranges.
                    let widened = append(block, arith::extf(values[0], self.mlir_context.float32_type(), location)?)?;
                    append(block, arith::truncf(widened, target_type, location)?)?
                }
            }
            ArrayOperation::StopGradient(_) => values[0],
            _ => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "operation has no baseline scalar implementation".to_owned(),
                });
            }
        })
    }

    /// Converts an integer or Boolean element to a floating-point type. The array type supplies the signedness because
    /// the native integer type is signless. A Boolean is unsigned, so `true` becomes 1.
    fn integer_to_float(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        source: DataType,
        target: TypeRef<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if source.is_signed() {
            append(block, arith::sitofp(value, target, self.location)?)
        } else {
            append(block, arith::uitofp(value, target, self.location)?)
        }
    }
}

/// Returns the device library function that computes remainders of `data_type`, or `None` for any other type.
fn remainder_function(data_type: DataType) -> Option<&'static str> {
    match data_type {
        DataType::F32 => Some("__nv_fmodf"),
        DataType::F64 => Some("__nv_fmod"),
        _ => None,
    }
}

/// Declares the device library functions that the floating-point remainders in `kernel` call.
///
/// The native pipeline would call the same functions for `arith.remf`, but it first converts that operation to
/// `llvm.frem`, which its conversion to NVVM then rejects. Kernel outlining copies the declarations into the device
/// module, where the pipeline links the library as it does for other functions.
pub(super) fn declare_remainder_functions<Extension: KernelExtension>(
    module: &Module<'_, '_>,
    kernel: &VerifiedKernel<'_, Extension>,
) -> Result<(), Error> {
    let mlir_context = module.context();
    let body = kernel.definition().body();
    let mut data_types = Vec::new();
    for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
        let operation = instruction.operation();
        if !matches!(operation, KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Rem(_)))) {
            continue;
        }

        let output = instruction.outputs()[0].index();
        let data_type = body.region(id.region())?.atoms()[output].r#type().as_array_type()?.data_type();
        let Some(function) = remainder_function(data_type).filter(|_| !data_types.contains(&data_type)) else {
            continue;
        };

        data_types.push(data_type);
        let element = element_type(mlir_context, data_type)?;
        let r#type = mlir_context.llvm_function_type(element, &[element, element], false)?;
        module.body()?.append_operation(llvm::func(
            mlir_context.string_attribute(function).as_ref(),
            Some(mlir_context.string_attribute("private").as_ref()),
            mlir_context.type_attribute(r#type).as_ref(),
            None,
            mlir_context.region(),
            mlir_context.unknown_location(),
        )?)?;
    }

    Ok(())
}

/// Returns the product of `dimensions` after checking that it can serve as a native loop bound. The product and each
/// individual extent, including the extents of empty arrays, must fit a signed 64-bit integer. `operation` only names
/// the source of the error.
fn checked_count(operation: &ArrayOperation<Array>, dimensions: &[usize]) -> Result<usize, Error> {
    // A zero extent eliminates all iterations even when a prefix product would overflow. Still check each extent.
    let initial = if dimensions.contains(&0) { 0usize } else { 1 };
    dimensions.iter().try_fold(initial, |count, &extent| {
        (extent <= i64::MAX as usize)
            .then_some(count)
            .and_then(|count| count.checked_mul(extent))
            .filter(|&count| count <= i64::MAX as usize)
            .ok_or_else(|| Error::Unsupported {
                operation: operation.name(),
                reason: "array loop extent exceeds signed native index bounds".to_owned(),
            })
    })
}

/// Accepts default and highest accuracy for a transcendental operation and rejects an explicit tolerance, because the
/// compiler cannot guarantee an error bound. Highest accuracy always selects the ordinary implementation. Default
/// accuracy selects it as well unless the options enable the approximate `F32` exponential.
fn validate_accuracy(operation: &ArrayOperation<Array>, accuracy: Accuracy) -> Result<(), Error> {
    match accuracy {
        Accuracy::Default | Accuracy::Highest => Ok(()),
        Accuracy::Tolerance(_) => Err(Error::Unsupported {
            operation: operation.name(),
            reason: "cannot guarantee the requested error tolerance".to_owned(),
        }),
    }
}

/// Returns whether `data_type` is stored as an MLIR floating-point type. The 8-bit formats are stored as integers, so
/// they return `false`.
fn is_float(data_type: DataType) -> bool {
    matches!(data_type, DataType::F16 | DataType::BF16 | DataType::F32 | DataType::F64)
}

/// Returns the encoding shared by all elements of a literal, or [`None`] if the elements differ or the literal is
/// empty. Comparing bytes preserves signed zeros and NaN payloads.
pub(super) fn splat(value: &Array) -> Option<u64> {
    let bytes = value.storage_bytes();
    let width = ArrayAddressing::element_byte_width_for_data_type(value.r#type().data_type());
    let first = bytes.get(..width)?;
    bytes[width..].chunks_exact(width).all(|element| element == first).then(|| element_bits(first))
}

/// Zero-extends the little-endian logical bytes of one element, which every admitted data type keeps within 8 bytes.
pub(super) fn element_bits(bytes: &[u8]) -> u64 {
    let mut encoding = [0u8; 8];
    encoding[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(encoding)
}

/// Returns the exact encoding of one for an admitted arithmetic type (i.e., `F32`, `F64`, an integer or a Boolean).
pub(super) fn one_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::F32 => 1.0f32.to_bits().into(),
        DataType::F64 => 1.0f64.to_bits(),
        _ => 1,
    }
}

/// Returns the exact encoding of the initial accumulator, which is also the accumulated result of an empty slice. Means
/// and log-sum-exp reductions both start their sums at zero. Extrema start at the opposite end of the range of the
/// type, which is an infinity for floating-point types.
pub(super) fn reduction_identity(kind: ReductionKind, data_type: DataType) -> u64 {
    match kind {
        ReductionKind::Sum | ReductionKind::Mean | ReductionKind::LogSumExp | ReductionKind::Any => 0,
        ReductionKind::Product | ReductionKind::All => one_bits(data_type),
        ReductionKind::Max => match data_type {
            DataType::F32 => u64::from(f32::NEG_INFINITY.to_bits()),
            DataType::F64 => f64::NEG_INFINITY.to_bits(),
            DataType::I32 | DataType::I64 => 1 << (data_type.bit_width() - 1),
            _ => 0,
        },
        ReductionKind::Min => match data_type {
            DataType::Boolean => 1,
            DataType::F32 => u64::from(f32::INFINITY.to_bits()),
            DataType::F64 => f64::INFINITY.to_bits(),
            DataType::I32 | DataType::I64 => (1 << (data_type.bit_width() - 1)) - 1,
            DataType::U32 => u64::from(u32::MAX),
            _ => u64::MAX,
        },
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AbsOperation, AddOperation, AndOperation, ArgMaxOperation, Atan2Operation, BroadcastLikeOperation,
        BroadcastOperation, CeilOperation, ClampOperation, CompareOperation, ConcatenateOperation, ConstantOperation,
        Context, ConvertElementTypeOperation, CosOperation, CountLeadingZerosOperation, DivOperation,
        DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotOperation, ErfOperation, ExpM1Operation,
        ExpOperation, FillLikeOperation, FloorOperation, IotaLikeOperation, IotaOperation, Ln1pOperation, LogOperation,
        LogicalMesh, LogisticOperation, MaxOperation, MeshAxis, MeshAxisType, MinOperation, MulOperation, NegOperation,
        NotOperation, OneLikeOperation, OneOperation, OrOperation, PowOperation, ReferenceRead, ReferenceWrite,
        RemOperation, ReshapeOperation, RoundOperation, RsqrtOperation, SaturatingSubOperation, SelectOperation,
        Sharding, ShiftOperation, SignOperation, SinOperation, SliceOperation, SqrtOperation, StopGradientOperation,
        SubOperation, TanOperation, TanhOperation, Tolerance, TransposeOperation, XorOperation, ZeroLikeOperation,
        ZeroOperation, f16,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration,
        KernelDefinition, KernelParameter, KernelParameterAccess, KernelSchedule,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context as MlirContext, Region, ValueRef};

    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, integer_constant, lower_module, producer, rejection, unflipped,
    };
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Exponential, Launch, Mma, Options, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::GpuOperation;
    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel_outputs};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Traces an array operation that consumes only the first `used` inputs. Reading all inputs keeps the kernel
    /// parameters and reads identical when comparing operations with different numbers of inputs. Mutable inputs
    /// keep the snapshots materialized so the tests can inspect each scalar operation independently of its store.
    fn definition(operation: ArrayOperation<Array>, input_types: Vec<ArrayType>, used: usize) -> KernelDefinition {
        let output_type = operation.infer_output_types(&input_types[..used], &[]).unwrap().remove(0);
        let mut parameters = input_types
            .into_iter()
            .map(|r#type| KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap())
            .collect::<Vec<_>>();
        parameters.push(KernelParameter::whole_array(output_type, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let (output, inputs) = references.split_last().unwrap();
            let values = inputs.iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let result = output.context().bind(ArrayIrOperation::Array(operation), vec![], &values[..used])?;
            output.write(&result[0])
        })
        .unwrap()
    }

    /// Returns the operation's output after the unchanged inputs of [`definition`].
    fn operation_output(definition: &KernelDefinition, inputs: Vec<Array>) -> Array {
        definition.interpret(inputs, 1).unwrap().pop().unwrap()
    }

    /// Traces an integer `operation` that replaces a scalar with its quotient or remainder by a constant.
    fn division_definition(operation: ArrayOperation<Array>, divisor: Array) -> KernelDefinition {
        let r#type = divisor.r#type().into_owned();
        let parameter = KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            let constant = ArrayIrOperation::Array(ArrayOperation::Constant(ConstantOperation::new(divisor)));
            let divisor = value.context().bind(constant, vec![], &[])?.remove(0);
            let result = value.context().bind(ArrayIrOperation::Array(operation), vec![], &[value.clone(), divisor])?;
            references[0].write(&result[0])
        })
        .unwrap()
    }

    /// Verifies the source before inspecting the lowered operations.
    fn verified_module<'c, 't>(mlir_context: &'c MlirContext<'t>, definition: &KernelDefinition) -> Module<'c, 't> {
        let module = lower_module(mlir_context, definition);
        assert_eq!(module.verify(), Ok(true));
        module
    }

    /// Returns the operation names in walk order, the integer literals reinterpreted by `arith.bitcast`, and the values
    /// of all 8-bit integer literals, which hold byte elements without a bitcast.
    fn lowered(operation: ArrayOperation<Array>, input_types: Vec<ArrayType>) -> (Vec<String>, Vec<i64>, Vec<i64>) {
        let mlir_context = MlirContext::new();
        let used = input_types.len();
        let module = lower_module(&mlir_context, &definition(operation, input_types, used));

        let mut names = Vec::new();
        let mut bitcasts = Vec::new();
        let mut bytes = Vec::new();
        for operation in operations(&module) {
            let name = operation.name().to_string();
            if name == "arith.constant"
                && operation.result(0).unwrap().r#type().unwrap() == mlir_context.signless_integer_type(8).as_ref()
            {
                bytes.push(operation.integer_attribute("value").unwrap().signless_value());
            } else if name == "arith.bitcast" {
                let input = producer(operation.operand_value(0).unwrap());
                if input.name().as_str() == Ok("arith.constant") {
                    bitcasts.push(input.integer_attribute("value").unwrap().signless_value());
                }
            }
            names.push(name);
        }

        assert_serializes(&module);
        (names, bitcasts, bytes)
    }

    /// Records scalar arithmetic and conversions in the lowered GPU module.
    fn lowered_arithmetic(operation: ArrayOperation<Array>, input_types: Vec<ArrayType>) -> Vec<String> {
        lowered(operation, input_types)
            .0
            .into_iter()
            .filter(|name| {
                name.starts_with("math.")
                    || matches!(
                        name.as_str(),
                        "arith.addf"
                            | "arith.subf"
                            | "arith.mulf"
                            | "arith.divf"
                            | "arith.maximumf"
                            | "arith.minimumf"
                            | "arith.extf"
                            | "arith.truncf"
                            | "arith.extsi"
                            | "arith.extui"
                            | "arith.trunci"
                            | "arith.sitofp"
                            | "arith.uitofp",
                    )
            })
            .collect()
    }

    #[test]
    fn test_validate() {
        let operation =
            ArrayOperation::Dot(DotOperation::new(DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0])));
        let inputs = [ArrayType::new_static(DataType::F32, [2, 3, 4]), ArrayType::new_static(DataType::F32, [2, 4, 5])];
        assert!(matches!(validate(&operation, &inputs, &ArrayType::new_static(DataType::F32, [2, 3, 5])), Ok(())));

        let reduction = ArrayOperation::Reduce(ReduceOperation::new(vec![0, 2], ReductionKind::Sum));
        assert!(matches!(validate(&reduction, &inputs[..1], &ArrayType::new_static(DataType::F32, [3])), Ok(())));
    }

    #[test]
    fn test_validate_element_types() {
        let operation = ArrayOperation::Add(AddOperation::new());
        for (data_type, expected) in [
            (DataType::I8, "`I8` inputs support only bit-preserving operations and conversion to `F32`"),
            (DataType::U8, "packed data and scales support only bit-preserving array operations"),
            (DataType::I16, "element type has no baseline scalar implementation"),
        ] {
            let vector = ArrayType::new_static(data_type, [2]);
            assert!(matches!(
                validate(&operation, &[vector.clone(), vector.clone()], &vector),
                Err(Error::Unsupported { operation: "add", reason }) if reason == expected,
            ));
        }
    }

    #[test]
    fn test_validate_like_operations_ignore_exemplar_element_types() {
        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        let iota = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::I64).unwrap());
        assert!(matches!(
            validate(&iota, std::slice::from_ref(&exemplar), &ArrayType::new_static(DataType::I64, [2, 3])),
            Ok(()),
        ));

        let broadcast = ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1]));
        let inputs = [ArrayType::new_static(DataType::I32, [3]), exemplar];
        assert!(matches!(validate(&broadcast, &inputs, &ArrayType::new_static(DataType::I32, [2, 3])), Ok(())));

        let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(7u8).unwrap()).unwrap());
        let r#type = ArrayType::new_static(DataType::U8, [2, 3]);
        assert!(matches!(validate(&fill, std::slice::from_ref(&r#type), &r#type), Ok(())));
    }

    #[test]
    fn test_validate_iota_like_half_precision() {
        // Iota values are converted numerically, so half-precision outputs are rejected even though the exemplar's
        // element type does not matter.
        let operation = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::F16).unwrap());
        assert!(matches!(
            validate(
                &operation,
                &[ArrayType::new_static(DataType::F32, [2, 3])],
                &ArrayType::new_static(DataType::F16, [2, 3]),
            ),
            Err(Error::Unsupported { operation: "iota_like", reason })
                if reason == "half-precision storage supports only bit-preserving operations, numeric conversion, \
                              and `BF16` dots with `F32` accumulation",
        ));
    }

    #[test]
    fn test_validate_zero_and_one_storage_types() {
        // Zero has the same bits in every storage type. The encoding of one is known only for arithmetic types.
        let half = "half-precision storage supports only bit-preserving operations, numeric conversion, and `BF16` \
                    dots with `F32` accumulation";
        let packed = "packed data and scales support only bit-preserving array operations";
        for (data_type, expected) in [
            (DataType::BF16, half),
            (DataType::F16, half),
            (DataType::I8, "`I8` inputs support only bit-preserving operations and conversion to `F32`"),
            (DataType::U8, packed),
            (DataType::F8E4M3FN, packed),
            (DataType::F8E5M2, packed),
            (DataType::F8E5M3FNU, packed),
        ] {
            let r#type = ArrayType::new_static(data_type, [2, 3]);
            let exemplar = std::slice::from_ref(&r#type);

            let zero = ArrayOperation::Zero(ZeroOperation::new(r#type.clone()));
            let zero_like = ArrayOperation::ZeroLike(ZeroLikeOperation::new());
            assert!(matches!(validate(&zero, &[], &r#type), Ok(())));
            assert!(matches!(validate(&zero_like, exemplar, &r#type), Ok(())));

            let one = ArrayOperation::One(OneOperation::new(r#type.clone()));
            let one_like = ArrayOperation::OneLike(OneLikeOperation::new());
            assert!(matches!(
                validate(&one, &[], &r#type),
                Err(Error::Unsupported { operation: "one", reason }) if reason == expected,
            ));
            assert!(matches!(
                validate(&one_like, exemplar, &r#type),
                Err(Error::Unsupported { operation: "one_like", reason }) if reason == expected,
            ));
        }
    }

    #[test]
    fn test_validate_inconsistent_result() {
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum));
        assert!(matches!(
            validate(
                &operation,
                &[ArrayType::new_static(DataType::F32, [2])],
                &ArrayType::new_static(DataType::F32, [1]),
            ),
            Err(Error::Unsupported { operation: "reduce", reason })
                if reason == "output type differs from canonical array inference",
        ));
    }

    #[test]
    fn test_validate_invalid_axis() {
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum));
        let error =
            validate(&operation, &[ArrayType::new_static(DataType::F32, [2])], &ArrayType::scalar(DataType::F32))
                .unwrap_err();
        assert!(matches!(error, Error::Type(_)));
        assert_eq!(error.to_string(), "`reduce` axis 1 is out of bounds for rank 1");
    }

    #[test]
    fn test_validate_mixed_element_types() {
        let operation = ArrayOperation::Add(AddOperation::new());
        assert!(matches!(
            validate(
                &operation,
                &[ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F64)],
                &ArrayType::scalar(DataType::F64),
            ),
            Err(Error::Unsupported { operation: "add", reason })
                if reason == "arithmetic inputs must have the same element type",
        ));
    }

    #[test]
    fn test_validate_byte_division() {
        for (operation, name) in
            [(ArrayOperation::Div(DivOperation::new()), "div"), (ArrayOperation::Rem(RemOperation::new()), "rem")]
        {
            // A table index in a byte supports only addition, multiplication and conversion.
            let scalar = ArrayType::scalar(DataType::U8);
            assert_eq!(
                rejection(&definition(operation, vec![scalar; 2], 2)),
                (name, "packed data and scales support only bit-preserving array operations".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_tolerance() {
        let accuracy = Accuracy::Tolerance(Tolerance::new(0.0, 1e-8, 0).unwrap());
        for operation in [
            ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Sin(SinOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Cos(CosOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Tan(TanOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Tanh(TanhOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Exp(ExpOperation::new().with_accuracy(accuracy)),
            ArrayOperation::ExpM1(ExpM1Operation::new().with_accuracy(accuracy)),
            ArrayOperation::Log(LogOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Ln1p(Ln1pOperation::new().with_accuracy(accuracy)),
            ArrayOperation::Logistic(LogisticOperation::new().with_accuracy(accuracy)),
        ] {
            let name = operation.name();
            let definition = definition(operation, vec![ArrayType::scalar(DataType::F32)], 1);
            let kernel = definition.verify().unwrap();
            assert!(matches!(
                Compiler.admit(&kernel, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
                Err(KernelCompilationError::Unsupported { operation, requested, location: Some(location), .. })
                    if operation == name && requested == "cannot guarantee the requested error tolerance"
                        && location.instruction().index() == 1,
            ));
        }
    }

    #[test]
    fn test_validate_reduction_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let operation = ArrayOperation::Reduce(
            ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh, 0))
                .unwrap(),
        );
        let inputs = [input];
        let output = operation.infer_output_types(&inputs, &[]).unwrap().remove(0);
        assert!(matches!(
            validate(&operation, &inputs, &output),
            Err(Error::Unsupported { operation: "reduce", reason })
                if reason == "explicit reduction output sharding is unsupported",
        ));
    }

    #[test]
    fn test_validate_mean_wrapped_divisor() {
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Mean));
        for (data_type, count) in [(DataType::I32, u32::MAX as usize), (DataType::U32, 1 << 32)] {
            let input = ArrayType::new_static(data_type, [count]);
            assert!(matches!(
                validate(&operation, &[input], &ArrayType::scalar(data_type)),
                Err(Error::Unsupported { operation: "reduce", reason })
                    if reason == "the wrapped element count can make integer mean division invalid",
            ));
        }
    }

    #[test]
    fn test_validate_argmax() {
        let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(1, DataType::I32));
        for (rows, columns) in [(0, 3), (2, 3), (1, 1)] {
            let input = ArrayType::new_static(DataType::F32, [rows, columns]);
            assert!(matches!(validate(&operation, &[input], &ArrayType::new_static(DataType::I32, [rows])), Ok(())));
        }

        for (shape, message) in [
            (vec![3], "`argmax` axis 1 is out of bounds for rank 1"),
            (vec![2, 0], "`argmax` requires a non-empty axis but axis 1 has extent `0`"),
            (
                vec![1, i32::MAX as usize + 2],
                "`argmax` index data type `i32` cannot represent index 2147483648 of axis 1",
            ),
        ] {
            let input = ArrayType::new_static(DataType::F32, shape);
            let error = validate(&operation, &[input], &ArrayType::new_static(DataType::I32, [2])).unwrap_err();
            assert!(matches!(error, Error::Type(_)));
            assert_eq!(error.to_string(), message);
        }

        for (input, result) in [(DataType::I32, DataType::I32), (DataType::F32, DataType::I64)] {
            let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(0, result));
            assert!(matches!(
                validate(&operation, &[ArrayType::new_static(input, [3])], &ArrayType::scalar(result)),
                Err(Error::Unsupported { operation: "argmax", reason })
                    if reason == "operation or its metadata has no baseline scalar implementation",
            ));
        }
    }

    #[test]
    fn test_validate_dot_precision() {
        // Keep the ordinary `F32` path restricted to its established default precision and implicit accumulation.
        let inputs = [ArrayType::new_static(DataType::F32, [2, 2]), ArrayType::new_static(DataType::F32, [2, 2])];
        let output = ArrayType::new_static(DataType::F32, [2, 2]);
        assert!(matches!(validate(&ArrayOperation::Dot(DotOperation::matmul()), &inputs, &output), Ok(())));
        for operation in [
            DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32),
            DotOperation::matmul().with_precision(DotAlgorithmPreset::F32_F32_F32),
            DotOperation::matmul().with_precision(DotInputPrecision::Highest),
            DotOperation::matmul().with_accumulation_type(DataType::F32),
        ] {
            assert!(matches!(
                validate(&ArrayOperation::Dot(operation), &inputs, &output),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "operation or its metadata has no baseline scalar implementation",
            ));
        }
    }

    #[test]
    fn test_validate_bf16_dot() {
        let inputs =
            [ArrayType::new_static(DataType::BF16, [4, 128]), ArrayType::new_static(DataType::BF16, [128, 16])];
        let output = ArrayType::new_static(DataType::F32, [4, 16]);
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        assert!(matches!(validate(&ArrayOperation::Dot(dot.clone()), &inputs, &output), Ok(())));
        assert!(matches!(
            validate(&ArrayOperation::Dot(dot.with_precision(DotInputPrecision::Highest)), &inputs, &output),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "operation or its metadata has no baseline scalar implementation",
        ));

        let narrow = ArrayType::new_static(DataType::BF16, [4, 16]);
        assert!(matches!(
            validate(&ArrayOperation::Dot(DotOperation::matmul()), &inputs, &narrow),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "half-precision storage supports only bit-preserving operations, numeric conversion, \
                              and `BF16` dots with `F32` accumulation",
        ));
    }

    #[test]
    fn test_validate_convert_element_type() {
        // Only the signed widening to `F32` is available for signed byte inputs.
        let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F16, false));
        assert!(matches!(
            validate(&operation, &[ArrayType::scalar(DataType::I8)], &ArrayType::scalar(DataType::F16)),
            Err(Error::Unsupported { operation: "convert_element_type", reason })
                if reason == "`I8` inputs support only bit-preserving operations and conversion to `F32`",
        ));

        let input = ArrayType::scalar(DataType::F64);
        let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I32, true));
        assert!(matches!(
            validate(&operation, std::slice::from_ref(&input), &ArrayType::new_static(DataType::I32, [2])),
            Err(Error::Unsupported { operation: "convert_element_type", reason })
                if reason == "bitcasts require equal element widths",
        ));

        let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false));
        assert!(matches!(
            validate(&operation, &[input], &ArrayType::scalar(DataType::Boolean)),
            Err(Error::Unsupported { operation: "convert_element_type", reason })
                if reason == "numeric conversion has no baseline scalar implementation",
        ));

        // Booleans convert to the same floating-point types as integers.
        let predicate = [ArrayType::scalar(DataType::Boolean)];
        let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F64, false));
        assert!(matches!(validate(&operation, &predicate, &ArrayType::scalar(DataType::F64)), Ok(())));

        for data_type in [DataType::BF16, DataType::I32] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(data_type, false));
            assert!(matches!(
                validate(&operation, &predicate, &ArrayType::scalar(data_type)),
                Err(Error::Unsupported { operation: "convert_element_type", reason })
                    if reason == "numeric conversion has no baseline scalar implementation",
            ));
        }
    }

    #[test]
    fn test_integer_predicate() {
        for (direction, signed, unsigned) in [
            (ComparisonDirection::Equal, IntegerComparisonPredicate::Equal, IntegerComparisonPredicate::Equal),
            (ComparisonDirection::NotEqual, IntegerComparisonPredicate::NotEqual, IntegerComparisonPredicate::NotEqual),
            (
                ComparisonDirection::LessThan,
                IntegerComparisonPredicate::SignedLessThan,
                IntegerComparisonPredicate::UnsignedLessThan,
            ),
            (
                ComparisonDirection::LessThanOrEqual,
                IntegerComparisonPredicate::SignedLessThanOrEqual,
                IntegerComparisonPredicate::UnsignedLessThanOrEqual,
            ),
            (
                ComparisonDirection::GreaterThan,
                IntegerComparisonPredicate::SignedGreaterThan,
                IntegerComparisonPredicate::UnsignedGreaterThan,
            ),
            (
                ComparisonDirection::GreaterThanOrEqual,
                IntegerComparisonPredicate::SignedGreaterThanOrEqual,
                IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
            ),
        ] {
            assert_eq!(integer_predicate(direction, true), signed);
            assert_eq!(integer_predicate(direction, false), unsigned);
        }
    }

    #[test]
    fn test_lowering_array() {
        let mlir_context = MlirContext::new();
        let operation = ArrayOperation::Add(AddOperation::new());
        let left = ArrayType::new_static(DataType::F32, [2, 1]);
        let right = ArrayType::new_static(DataType::F32, [1, 3]);
        let module = verified_module(&mlir_context, &definition(operation, vec![left, right], 2));

        // Each source has one unit axis. The other axis selects the row or column of the result.
        let [sum] = named_operations(&module, "arith.addf");
        let [[row, left_column], [right_row, column]] = [0, 1].map(|position| {
            let load = producer(sum.operand_value(position).unwrap());
            let index = producer(load.operand_value(1).unwrap());
            let scaled = producer(index.operand_value(0).unwrap());
            [producer(scaled.operand_value(0).unwrap()).operand_value(1).unwrap(), index.operand_value(1).unwrap()]
        });
        assert_eq!([integer_constant(left_column), integer_constant(right_row)], [0, 0]);
        assert_eq!([row, column].map(|value| integer_constant(producer(value).operand_value(1).unwrap())), [2, 3]);
        let quotient = producer(producer(row).operand_value(0).unwrap());
        assert_eq!(quotient.name().as_str(), Ok("arith.divui"));
        assert_eq!(quotient.operand_value(0).unwrap(), producer(column).operand_value(0).unwrap());
        assert_eq!(integer_constant(quotient.operand_value(1).unwrap()), 3);
    }

    #[test]
    fn test_lowering_array_empty_result() {
        // An empty result evaluates no slices, even when the integer divisor would wrap to zero.
        let mean = ArrayOperation::Reduce(ReduceOperation::new(vec![1, 2], ReductionKind::Mean));
        let input = ArrayType::new_static(DataType::U32, [0, 65536, 65536]);
        let sum = ArrayOperation::Reduce(ReduceOperation::new(vec![1, 2], ReductionKind::Sum));
        let mlir_context = MlirContext::new();
        assert_eq!(
            verified_module(&mlir_context, &definition(mean, vec![input.clone()], 1)).to_string(),
            verified_module(&mlir_context, &definition(sum, vec![input], 1)).to_string(),
        );

        // A zero batch likewise eliminates a contraction whose extent product exceeds the native index range.
        let dimensions = DotDimensionNumbers::new(vec![1, 2, 3], vec![1, 2, 3], vec![0], vec![0]);
        let dot = ArrayOperation::Dot(DotOperation::new(dimensions));
        let input = ArrayType::new_static(DataType::F32, [0, 1 << 21, 1 << 21, 1 << 21]);
        assert_eq!(lowered_arithmetic(dot, vec![input.clone(), input]), Vec::<String>::new());
    }

    #[test]
    fn test_lowering_array_zero_and_one() {
        let scalar = ArrayType::scalar(DataType::F32);
        for (operation, expected) in [
            (ArrayOperation::Zero(ZeroOperation::new(scalar.clone())), 0),
            (ArrayOperation::One(OneOperation::new(scalar.clone())), i64::from(1f32.to_bits())),
        ] {
            assert_eq!(lowered(operation, vec![]).1, [expected]);
        }

        // The first literal is the fallback value of the exemplar's read.
        for (operation, expected) in [
            (ArrayOperation::ZeroLike(ZeroLikeOperation::new()), 0),
            (ArrayOperation::OneLike(OneLikeOperation::new()), i64::from(1f32.to_bits())),
        ] {
            assert_eq!(lowered(operation, vec![scalar.clone()]).1, [0, expected]);
        }

        // Half-precision elements need a bitcast. Packed elements are stored as integers.
        let half = ArrayOperation::Zero(ZeroOperation::new(ArrayType::new_static(DataType::BF16, [2, 3])));
        assert_eq!(lowered(half, vec![]).1, [0]);
        let packed = ArrayOperation::Zero(ZeroOperation::new(ArrayType::new_static(DataType::F8E4M3FN, [2, 3])));
        assert_eq!(lowered(packed, vec![]).2, [0]);
    }

    #[test]
    fn test_lowering_array_constant() {
        // Repeated NaNs need only one literal. Comparing floating-point values would miss this case.
        let repeated = Array::vector(vec![f32::from_bits(0x7fc0_0001); 128]).unwrap();
        let (_, bits, _) = lowered(ArrayOperation::Constant(ConstantOperation::new(repeated)), vec![]);
        assert_eq!(bits, [0x7fc0_0001]);

        // Opposite signed zeros must remain separate. Every non-uniform element is stored once without a search.
        let zeros = Array::vector(vec![0.0f32, -0.0]).unwrap();
        let (names, bits, _) = lowered(ArrayOperation::Constant(ConstantOperation::new(zeros)), vec![]);
        assert_eq!(bits, [0, i64::from(i32::MIN)]);
        assert_eq!(names.iter().filter(|name| *name == "arith.select").count(), 0);

        let halves = Array::vector(vec![f16::ONE, f16::from_f32(-2.0)]).unwrap();
        let (_, bits, _) = lowered(ArrayOperation::Constant(ConstantOperation::new(halves)), vec![]);
        assert_eq!(bits, [0x3c00, i64::from(0xc000u16 as i16)]);

        let values = Array::vector(vec![7u8, 200, 3]).unwrap();
        let (_, _, bytes) = lowered(ArrayOperation::Constant(ConstantOperation::new(values)), vec![]);
        assert_eq!(bytes, [7, i64::from(200u8 as i8), 3]);
    }

    #[test]
    fn test_lowering_array_iota_like() {
        let mlir_context = MlirContext::new();
        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        for (data_type, conversion) in
            [(DataType::I32, "arith.trunci"), (DataType::U64, "arith.index_cast"), (DataType::F32, "arith.sitofp")]
        {
            let output = ArrayType::new_static(data_type, [2, 3]);
            let iota = ArrayOperation::Iota(IotaOperation::new(output, 1).unwrap());
            let like = ArrayOperation::IotaLike(IotaLikeOperation::new(1, data_type).unwrap());
            let module = verified_module(&mlir_context, &definition(iota, vec![exemplar.clone()], 0));
            assert_eq!(
                verified_module(&mlir_context, &definition(like, vec![exemplar.clone()], 1)).to_string(),
                module.to_string(),
            );

            let [convert] = named_operations(&module, conversion);
            let axis = if data_type == DataType::U64 { convert } else { producer(convert.operand_value(0).unwrap()) };
            assert_eq!(axis.name().as_str(), Ok("arith.index_cast"));
            let coordinate = producer(axis.operand_value(0).unwrap());
            assert_eq!(coordinate.name().as_str(), Ok("arith.remui"));
            assert_eq!(integer_constant(coordinate.operand_value(1).unwrap()), 3);
        }
    }

    #[test]
    fn test_lowering_array_fill_like() {
        // The first literal is the fallback value of the exemplar's read. The second preserves signs and NaN payloads.
        for (value, bits) in [
            (Array::scalar(2.5f32).unwrap(), i64::from(2.5f32.to_bits() as i32)),
            (Array::scalar(f32::from_bits(0xffc0_0001)).unwrap(), i64::from(0xffc0_0001u32 as i32)),
            (Array::scalar(-2.5f64).unwrap(), (-2.5f64).to_bits() as i64),
        ] {
            let input = ArrayType::new_static(value.r#type().data_type(), [2, 3]);
            let fill = ArrayOperation::FillLike(FillLikeOperation::new(value).unwrap());
            assert_eq!(lowered(fill, vec![input]).1, [0, bits]);
        }
    }

    #[test]
    fn test_lowering_array_extrema() {
        // Check NaN propagation in both input orders without assuming a particular payload. Opposite signed zeros
        // compare equal numerically, so check their signs explicitly.
        let first = f32::from_bits(0x7fc0_0001);
        let second = f32::from_bits(0xffc0_0002);
        let left = Array::vector(vec![first, 1.0, first, second, -0.0, 0.0]).unwrap();
        let right = Array::vector(vec![1.0, first, second, first, 0.0, -0.0]).unwrap();
        let rows = Array::matrix(2, 6, [left.elements::<f32>().unwrap(), right.elements().unwrap()].concat()).unwrap();
        for (operation, kind, name, zero) in [
            (ArrayOperation::Min(MinOperation::new()), ReductionKind::Min, "arith.minimumf", -0.0f32),
            (ArrayOperation::Max(MaxOperation::new()), ReductionKind::Max, "arith.maximumf", 0.0f32),
        ] {
            let reduction = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
            for (operation, inputs) in [(operation, vec![left.clone(), right.clone()]), (reduction, vec![rows.clone()])]
            {
                let types = inputs.iter().map(|value| value.r#type().into_owned()).collect();
                let definition = definition(operation, types, inputs.len());
                let result = operation_output(&definition, inputs).elements::<f32>().unwrap();
                assert!(result[..4].iter().all(|value| value.is_nan()));
                assert_eq!([result[4].to_bits(), result[5].to_bits()], [zero.to_bits(); 2]);

                let mlir_context = MlirContext::new();
                let module = lower_module(&mlir_context, &definition);
                let [_] = named_operations(&module, name);
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_array_extrema_signed() {
        // Signed 32-bit extrema can lose the negation of an input in the device compiler, so these must be unsigned.
        let mlir_context = MlirContext::new();
        for (data_type, sign) in [(DataType::I32, i64::from(i32::MIN)), (DataType::I64, i64::MIN)] {
            for (operation, name) in [
                (ArrayOperation::Min(MinOperation::new()), "arith.minui"),
                (ArrayOperation::Max(MaxOperation::new()), "arith.maxui"),
            ] {
                let definition = definition(operation, vec![ArrayType::scalar(data_type); 2], 2);
                let module = verified_module(&mlir_context, &definition);
                let [extremum] = named_operations(&module, name);
                let flips = named_operations::<3>(&module, "arith.xori");
                assert_eq!(flips.map(|flip| integer_constant(flip.operand_value(1).unwrap())), [sign; 3]);
                let [left, right, result] = flips;
                let [first, second, output, _] = named_operations(&module, "memref.store");
                for (position, (flip, store)) in [(left, first), (right, second)].into_iter().enumerate() {
                    assert_eq!(producer(extremum.operand_value(position).unwrap()), flip);
                    let load = producer(flip.operand_value(0).unwrap());
                    assert_eq!(load.operand_value(0).unwrap(), store.operand_value(1).unwrap());
                }
                assert_eq!(producer(result.operand_value(0).unwrap()), extremum);
                assert_eq!(producer(output.operand_value(0).unwrap()), result);
                assert_serializes(&module);
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_array_extrema_signed_gpu() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn extrema(
            #[input(data_type = I32, rank = 1)] x: &Array,
            #[input(data_type = I32, rank = 1)] y: &Array,
            #[output(data_type = I32, shape = [64])] first: &mut Array,
            #[output(data_type = I32, shape = [64])] second: &mut Array,
            #[output(data_type = I32, shape = [64])] third: &mut Array,
            #[output(data_type = I32, shape = [64])] fourth: &mut Array,
            #[output(data_type = I32, shape = [64])] fifth: &mut Array,
        ) {
            let left = x.load();
            let right = y.load();
            first.store(left.abs().maximum(right));
            second.store(left.maximum(0 - right).maximum(right));
            third.store(left.minimum(right * -1).minimum(right));
            fourth.store((left as i64).maximum((0 - right) as i64).maximum(right as i64) as i32);
            // A `let` for the inner selection would store it in shared memory, which hides the defect.
            fifth.store(select(
                select(left > -right, left, -right) > right,
                select(left > -right, left, -right),
                right,
            ));
        }

        // Each output takes an extremum of three values, of which one is the negation of another.
        let x = Array::vector((0..64).map(|index| 37 * index - 999).collect::<Vec<i32>>()).unwrap();
        let y = Array::vector((0..64).map(|index| 29 * index - 923).collect::<Vec<i32>>()).unwrap();
        let definition = extrema::definition(&x.r#type(), &y.r#type()).unwrap();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap(),
            Options::default(),
            KernelSchedule::new(),
            MosaicGpuCustomCallAdapter,
            1,
        )
        .unwrap();
        let expected = definition.interpret(vec![x.clone(), y.clone()], 1).unwrap();
        let expected = expected.iter().map(|output| output.logical_bytes()).collect::<Vec<_>>();
        assert_eq!(run_gpu_kernel_outputs(&gpu_session(), &definition, binding, &[x, y]), expected);
    }

    #[test]
    fn test_lowering_array_clamp() {
        // The lower bound applies first, so an upper bound below it determines the result.
        let mlir_context = MlirContext::new();
        let clamp = ArrayOperation::Clamp(ClampOperation::new());
        for (data_type, maximum, minimum) in [
            (DataType::F32, "arith.maximumf", "arith.minimumf"),
            (DataType::I32, "arith.maxui", "arith.minui"),
            (DataType::U32, "arith.maxui", "arith.minui"),
        ] {
            let inputs = vec![ArrayType::scalar(data_type); 3];
            let module = verified_module(&mlir_context, &definition(clamp.clone(), inputs, 3));
            let [bounded] = named_operations(&module, maximum);
            let [result] = named_operations(&module, minimum);
            let [lower, input, upper, output, _] = named_operations(&module, "memref.store");
            for (value, store) in [
                (bounded.operand_value(0).unwrap(), input),
                (bounded.operand_value(1).unwrap(), lower),
                (result.operand_value(1).unwrap(), upper),
            ] {
                assert_eq!(producer(unflipped(value)).operand_value(0).unwrap(), store.operand_value(1).unwrap());
            }
            assert_eq!(unflipped(result.operand_value(0).unwrap()), bounded.result(0).unwrap().as_ref());
            assert_eq!(unflipped(output.operand_value(0).unwrap()), result.result(0).unwrap().as_ref());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_sign() {
        // An unordered or zero input fails the comparison and is its own sign.
        let mlir_context = MlirContext::new();
        let sign = ArrayOperation::Sign(SignOperation::new());
        let module =
            verified_module(&mlir_context, &definition(sign.clone(), vec![ArrayType::scalar(DataType::F32)], 1));
        let [select] = named_operations(&module, "arith.select");
        let [comparison, unit] = [0, 1].map(|position| producer(select.operand_value(position).unwrap()));
        let input = select.operand_value(2).unwrap();
        assert_eq!(producer(input).name().as_str(), Ok("memref.load"));
        assert_eq!(comparison.name().as_str(), Ok("arith.cmpf"));
        assert_eq!(comparison.operand_value(0).unwrap(), input);
        assert_eq!(
            comparison.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap().signless_value(),
            FloatingPointComparisonPredicate::NotUnorderedOrEqual as i64,
        );
        assert_eq!(unit.name().as_str(), Ok("math.copysign"));
        assert_eq!(unit.operand_value(1).unwrap(), input);
        let [zero, one] = [comparison.operand_value(1), unit.operand_value(0)]
            .map(|value| integer_constant(producer(value.unwrap()).operand_value(0).unwrap()));
        assert_eq!([zero, one], [0, i64::from(1f32.to_bits())]);
        assert_serializes(&module);

        // Integers saturate to the unit interval of their type.
        let module =
            verified_module(&mlir_context, &definition(sign.clone(), vec![ArrayType::scalar(DataType::I32)], 1));
        let [bounded] = named_operations(&module, "arith.minui");
        let [result] = named_operations(&module, "arith.maxui");
        assert_eq!(integer_constant(unflipped(bounded.operand_value(1).unwrap())), 1);
        assert_eq!(unflipped(result.operand_value(0).unwrap()), bounded.result(0).unwrap().as_ref());
        assert_eq!(integer_constant(unflipped(result.operand_value(1).unwrap())), -1);
        assert_serializes(&module);

        let module = verified_module(&mlir_context, &definition(sign, vec![ArrayType::scalar(DataType::U32)], 1));
        let [result] = named_operations(&module, "arith.minui");
        assert_eq!(integer_constant(result.operand_value(1).unwrap()), 1);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_array_neg() {
        let mlir_context = MlirContext::new();
        let negate = ArrayOperation::Neg(NegOperation::new());
        let module =
            verified_module(&mlir_context, &definition(negate.clone(), vec![ArrayType::scalar(DataType::I64)], 1));
        let [difference] = named_operations(&module, "arith.subi");
        assert_eq!(integer_constant(difference.operand_value(0).unwrap()), 0);
        assert_eq!(producer(difference.operand_value(1).unwrap()).name().as_str(), Ok("memref.load"));

        // The device compiler can drop the negation of `neg.s32` in a maximum that the kernel writes as a selection.
        let module =
            verified_module(&mlir_context, &definition(negate.clone(), vec![ArrayType::scalar(DataType::I32)], 1));
        assert!(named_operations::<0>(&module, "arith.subi").is_empty());
        let [negative] = named_operations(&module, "llvm.inline_asm");
        assert_eq!(producer(negative.operand_value(0).unwrap()).name().as_str(), Ok("memref.load"));

        let module = verified_module(&mlir_context, &definition(negate, vec![ArrayType::scalar(DataType::F32)], 1));
        let [negative] = named_operations(&module, "arith.negf");
        assert_eq!(producer(negative.operand_value(0).unwrap()).name().as_str(), Ok("memref.load"));
    }

    #[test]
    fn test_lowering_array_abs() {
        let mlir_context = MlirContext::new();
        let absolute = ArrayOperation::Abs(AbsOperation::new());
        let module = verified_module(&mlir_context, &definition(absolute, vec![ArrayType::scalar(DataType::I64)], 1));
        let [absolute] = named_operations(&module, "math.absi");
        assert_eq!(producer(absolute.operand_value(0).unwrap()).name().as_str(), Ok("memref.load"));
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_array_arithmetic() {
        let mlir_context = MlirContext::new();
        for (operation, data_type, name) in [
            (ArrayOperation::Sub(SubOperation::new()), DataType::I32, "arith.subi"),
            (ArrayOperation::Sub(SubOperation::new()), DataType::F32, "arith.subf"),
            (ArrayOperation::SaturatingSub(SaturatingSubOperation::new()), DataType::I32, "llvm.intr.ssub.sat"),
            (ArrayOperation::SaturatingSub(SaturatingSubOperation::new()), DataType::U64, "llvm.intr.usub.sat"),
            (ArrayOperation::Div(DivOperation::new()), DataType::F32, "arith.divf"),
            (ArrayOperation::Pow(PowOperation::new()), DataType::F32, "math.powf"),
            (ArrayOperation::Atan2(Atan2Operation::new()), DataType::F64, "math.atan2"),
            (ArrayOperation::And(AndOperation::new()), DataType::I32, "arith.andi"),
            (ArrayOperation::Or(OrOperation::new()), DataType::I32, "arith.ori"),
            (ArrayOperation::Xor(XorOperation::new()), DataType::I32, "arith.xori"),
        ] {
            let module =
                verified_module(&mlir_context, &definition(operation, vec![ArrayType::scalar(data_type); 2], 2));
            let [result] = named_operations(&module, name);
            let [left, right, output, _] = named_operations(&module, "memref.store");
            for (position, store) in [left, right].into_iter().enumerate() {
                let load = producer(result.operand_value(position).unwrap());
                assert_eq!(load.operand_value(0).unwrap(), store.operand_value(1).unwrap());
            }
            assert_eq!(output.operand_value(0).unwrap(), result.result(0).unwrap().as_ref());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_pow_promotion() {
        let context = MlirContext::new();
        for (base, exponent, position, cast) in [
            (DataType::F32, DataType::I64, 1, "arith.sitofp"),
            (DataType::F64, DataType::U32, 1, "arith.uitofp"),
            (DataType::F32, DataType::F64, 0, "arith.extf"),
            (DataType::F64, DataType::F32, 1, "arith.extf"),
        ] {
            let inputs = vec![ArrayType::new_static(base, [2, 1]), ArrayType::new_static(exponent, [1, 3])];
            let definition = definition(ArrayOperation::Pow(PowOperation::new()), inputs, 2);
            let module = verified_module(&context, &definition);
            let [power] = named_operations(&module, "math.powf");
            let [conversion] = named_operations(&module, cast);
            assert_eq!(power.operand_value(position).unwrap(), conversion.result(0).unwrap().as_ref());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_integer_division() {
        /// Returns the bits of an emitted integer when the memrefs in `sources` hold the bits in `inputs`. Panics if
        /// the native instruction is undefined, even when a selection discards its result.
        fn evaluate<'o, 'c, 't>(
            value: ValueRef<'o, 'c, 't>,
            width: usize,
            sources: [ValueRef<'o, 'c, 't>; 2],
            inputs: [u64; 2],
        ) -> u64 {
            let operation = producer(value);
            let input = |position| evaluate(operation.operand_value(position).unwrap(), width, sources, inputs);
            let mask = u64::MAX >> (64 - width);
            let signed = |bits: u64| (bits << (64 - width)) as i64 >> (64 - width);
            match operation.name().as_str().unwrap() {
                "memref.load" => {
                    let source = operation.operand_value(0).unwrap();
                    inputs[sources.iter().position(|&candidate| candidate == source).unwrap()]
                }
                "arith.constant" => integer_constant(value) as u64 & mask,
                "arith.cmpi" => {
                    let predicate =
                        operation.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap().signless_value();
                    assert_eq!(predicate, IntegerComparisonPredicate::Equal as i64);
                    u64::from(input(0) == input(1))
                }
                "arith.andi" => input(0) & input(1),
                "arith.ori" => input(0) | input(1),
                "arith.select" => {
                    let [condition, left, right] = [0, 1, 2].map(input);
                    if condition != 0 { left } else { right }
                }
                "arith.divui" => input(0).checked_div(input(1)).unwrap(),
                "arith.remui" => input(0).checked_rem(input(1)).unwrap(),
                name @ ("arith.divsi" | "arith.remsi") => {
                    let [left, right] = [0, 1].map(|position| signed(input(position)));
                    let quotient = left.checked_div(right).unwrap();
                    assert_eq!(signed(quotient as u64), quotient);
                    (if name == "arith.divsi" { quotient } else { left % right }) as u64 & mask
                }
                name => panic!("unexpected integer operation `{name}`"),
            }
        }

        let mlir_context = MlirContext::new();
        let div = ArrayOperation::Div(DivOperation::new());
        let rem = ArrayOperation::Rem(RemOperation::new());

        // A literal divisor for which the native instruction is always defined needs no guard.
        for (operation, divisor, name, value) in [
            (div.clone(), Array::scalar(3i32).unwrap(), "arith.divsi", 3),
            (div.clone(), Array::scalar(3u32).unwrap(), "arith.divui", 3),
            (div.clone(), Array::scalar(u32::MAX).unwrap(), "arith.divui", -1),
            (rem.clone(), Array::scalar(3i64).unwrap(), "arith.remsi", 3),
            (rem.clone(), Array::scalar(-8i64).unwrap(), "arith.remsi", -8),
            (rem.clone(), Array::scalar(3u32).unwrap(), "arith.remui", 3),
        ] {
            let module = verified_module(&mlir_context, &division_definition(operation, divisor));
            let [result] = named_operations(&module, name);
            let [] = named_operations(&module, "arith.select");
            assert_eq!(producer(result.operand_value(0).unwrap()).name().as_str(), Ok("memref.load"));
            assert_eq!(integer_constant(result.operand_value(1).unwrap()), value);
            assert_serializes(&module);
        }

        for divisor in [Array::scalar(0i32).unwrap(), Array::scalar(-1i32).unwrap(), Array::scalar(0u32).unwrap()] {
            let module = verified_module(&mlir_context, &division_definition(div.clone(), divisor));
            let [_, _] = named_operations(&module, "arith.select");
        }

        // Any other divisor must match the interpreter without ever reaching an undefined instruction.
        let words = [0, 1, -1, 7, -8, i32::MIN, i32::MAX];
        let longs = [0, 1, -1, 7, -8, i64::MIN, i64::MAX];
        for values in [
            words.map(|value| Array::scalar(value).unwrap()),
            words.map(|value| Array::scalar(value as u32).unwrap()),
            longs.map(|value| Array::scalar(value).unwrap()),
            longs.map(|value| Array::scalar(value as u64).unwrap()),
        ] {
            let data_type = values[0].r#type().data_type();
            for operation in [&div, &rem] {
                let scalars = definition(operation.clone(), vec![ArrayType::scalar(data_type); 2], 2);
                let types = [vec![2, 3], vec![3]].map(|shape| ArrayType::new_static(data_type, shape));
                let arrays = definition(operation.clone(), types.to_vec(), 2);
                for definition in [&scalars, &arrays] {
                    let module = verified_module(&mlir_context, definition);
                    let [left, right, output, _] = named_operations(&module, "memref.store");
                    let sources = [left, right].map(|store| store.operand_value(1).unwrap());
                    let result = output.operand_value(0).unwrap();
                    for left in &values {
                        for right in &values {
                            let inputs = [left, right].map(|value| element_bits(value.storage_bytes()));
                            let expected = operation_output(&scalars, vec![left.clone(), right.clone()]);
                            assert_eq!(
                                evaluate(result, data_type.bit_width(), sources, inputs),
                                element_bits(expected.storage_bytes()),
                                "{operation:?} of {inputs:?} as {data_type}",
                            );
                        }
                    }
                    assert_serializes(&module);
                }
            }
        }
    }

    #[test]
    fn test_lowering_array_floating_point_remainder() {
        let mlir_context = MlirContext::new();
        for (data_type, name) in [(DataType::F32, "__nv_fmodf"), (DataType::F64, "__nv_fmod")] {
            // Two remainders share one declaration.
            let parameter =
                KernelParameter::whole_array(ArrayType::new_static(data_type, [3]), KernelParameterAccess::ReadWrite)
                    .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter.clone(), parameter]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let (value, divisor) = (references[0].read()?, references[1].read()?);
                let rem = ArrayIrOperation::Array(ArrayOperation::Rem(RemOperation::new()));
                let first = value.context().bind(rem.clone(), vec![], &[value.clone(), divisor.clone()])?.remove(0);
                let second = value.context().bind(rem, vec![], &[first, divisor])?.remove(0);
                references[0].write(&second)
            })
            .unwrap();

            let module = verified_module(&mlir_context, &definition);
            let [function] = named_operations(&module, "llvm.func");
            assert_eq!(function.string_attribute("sym_name").unwrap().string().as_str(), Ok(name));
            let calls: [_; 2] = named_operations(&module, "llvm.call");
            for call in calls {
                let callee = call.attribute("callee").unwrap().unwrap();
                assert_eq!(callee, mlir_context.flat_symbol_ref_attribute(name).as_ref());
                assert_eq!(call.operand_values().count(), 2);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_byte_index() {
        /// Compute a window index in a byte before widening it for addressing.
        #[kernel(crate = "ryft_kernels")]
        fn window(
            #[input(data_type = U32, rank = 0)] head: &Array,
            #[output(data_type = U32, shape = [])] index: &mut Array,
        ) {
            let column = (head.load() as u8) * 4u8 + 3u8;
            index.store(column as u32);
        }

        let mlir_context = MlirContext::new();
        let definition = window::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        let module = verified_module(&mlir_context, &definition);
        let [extension] = named_operations(&module, "arith.extui");
        let [truncation] = named_operations(&module, "arith.trunci");
        let byte = mlir_context.signless_integer_type(8).as_ref();
        assert_eq!(truncation.result(0).unwrap().r#type().unwrap(), byte);
        assert_eq!(extension.operand_value(0).unwrap().r#type().unwrap(), byte);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_array_functions() {
        let accuracy = Accuracy::Highest;
        let away = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero);
        for (operation, data_type, name) in [
            (ArrayOperation::Abs(AbsOperation::new()), DataType::F32, "math.absf"),
            (ArrayOperation::Sqrt(SqrtOperation::new()), DataType::F32, "math.sqrt"),
            (ArrayOperation::Rsqrt(RsqrtOperation::new()), DataType::F32, "math.rsqrt"),
            (ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(accuracy)), DataType::F64, "math.rsqrt"),
            (ArrayOperation::Sin(SinOperation::new()), DataType::F32, "math.sin"),
            (ArrayOperation::Cos(CosOperation::new()), DataType::F64, "math.cos"),
            (ArrayOperation::Tan(TanOperation::new()), DataType::F32, "math.tan"),
            (ArrayOperation::Tanh(TanhOperation::new()), DataType::F32, "math.tanh"),
            (ArrayOperation::Exp(ExpOperation::new()), DataType::F32, "math.exp"),
            (ArrayOperation::Exp(ExpOperation::new().with_accuracy(accuracy)), DataType::F64, "math.exp"),
            (ArrayOperation::ExpM1(ExpM1Operation::new()), DataType::F32, "math.expm1"),
            (ArrayOperation::Log(LogOperation::new()), DataType::F32, "math.log"),
            (ArrayOperation::Log(LogOperation::new().with_accuracy(accuracy)), DataType::F64, "math.log"),
            (ArrayOperation::Ln1p(Ln1pOperation::new()), DataType::F32, "math.log1p"),
            (ArrayOperation::Erf(ErfOperation::new()), DataType::F32, "math.erf"),
            (ArrayOperation::Floor(FloorOperation::new()), DataType::F32, "math.floor"),
            (ArrayOperation::Ceil(CeilOperation::new()), DataType::F32, "math.ceil"),
            (ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new()), DataType::I32, "math.ctlz"),
            (ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new()), DataType::U64, "math.ctlz"),
            (ArrayOperation::Round(RoundOperation::new()), DataType::F32, "math.roundeven"),
            (ArrayOperation::Round(away), DataType::F32, "math.round"),
        ] {
            assert_eq!(lowered_arithmetic(operation, vec![ArrayType::new_static(data_type, [2, 3])]), [name]);
        }
    }

    #[test]
    fn test_lowering_array_exp_approximate() {
        let context = MlirContext::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_exponential(Exponential::Approximate);
        let schedule = KernelSchedule::default();
        for (data_type, accuracy) in
            [(DataType::F32, Accuracy::Default), (DataType::F32, Accuracy::Highest), (DataType::F64, Accuracy::Default)]
        {
            let operation = ArrayOperation::Exp(ExpOperation::new().with_accuracy(accuracy));
            let definition = definition(operation, vec![ArrayType::scalar(data_type)], 1);
            let kernel = definition.verify().unwrap();
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let alternative = options.clone().with_exponential(Exponential::FusedDifferences);
            let ignored = Compiler.report(&kernel, &target, &alternative, &schedule);
            assert!(ignored.require_applied("fused_differences").is_err());
            assert_eq!(
                Compiler.code_generation_key(&target, &options, &report).unwrap(),
                Compiler.code_generation_key(&target, &alternative, &ignored).unwrap(),
            );
            if data_type == DataType::F32 && accuracy == Accuracy::Default {
                report.require_applied("approximate_exp").unwrap();
                let [exp] = named_operations(&module, "llvm.call_intrinsic");
                assert_eq!(exp.string_attribute("intrin").unwrap().string().as_str(), Ok("llvm.nvvm.ex2.approx.ftz"));
                let scale = producer(exp.operand_value(0).unwrap());
                assert_eq!(scale.name().as_str(), Ok("arith.mulf"));
                let factor = producer(scale.operand_value(1).unwrap());
                assert_eq!(
                    integer_constant(factor.operand_value(0).unwrap()),
                    i64::from(std::f32::consts::LOG2_E.to_bits())
                );
            } else {
                assert!(report.require_applied("approximate_exp").is_err());
                let [_] = named_operations(&module, "math.exp");
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_logistic() {
        // The exponential of the negated magnitude cannot overflow. It is the numerator only for negative inputs.
        let mlir_context = MlirContext::new();
        let logistic = ArrayOperation::Logistic(LogisticOperation::new());
        let module = verified_module(&mlir_context, &definition(logistic, vec![ArrayType::scalar(DataType::F32)], 1));
        let [quotient] = named_operations(&module, "arith.divf");
        let [numerator, denominator] = [0, 1].map(|position| producer(quotient.operand_value(position).unwrap()));
        assert_eq!(numerator.name().as_str(), Ok("arith.select"));
        assert_eq!(denominator.name().as_str(), Ok("arith.addf"));
        assert_eq!(numerator.operand_value(1).unwrap(), denominator.operand_value(0).unwrap());
        assert_eq!(numerator.operand_value(2).unwrap(), denominator.operand_value(1).unwrap());

        let one = producer(numerator.operand_value(1).unwrap());
        assert_eq!(integer_constant(one.operand_value(0).unwrap()), i64::from(1f32.to_bits()));
        let positive = producer(numerator.operand_value(0).unwrap());
        assert_eq!(
            positive.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap().signless_value(),
            FloatingPointComparisonPredicate::GreaterThanOrEqual as i64,
        );

        let mut value = numerator.operand_value(2).unwrap();
        for name in ["math.exp", "arith.negf", "math.absf"] {
            assert_eq!(producer(value).name().as_str(), Ok(name));
            value = producer(value).operand_value(0).unwrap();
        }
        assert_eq!(value, positive.operand_value(0).unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_array_not() {
        let mlir_context = MlirContext::new();
        for data_type in [DataType::Boolean, DataType::I32] {
            let operation = ArrayOperation::Not(NotOperation::new());
            let module = verified_module(&mlir_context, &definition(operation, vec![ArrayType::scalar(data_type)], 1));
            let [complement] = named_operations(&module, "arith.xori");
            assert_eq!(integer_constant(complement.operand_value(1).unwrap()), -1);
        }
    }

    #[test]
    fn test_lowering_array_shift() {
        let mlir_context = MlirContext::new();
        for (kind, data_type, name) in [
            (ShiftKind::Left, DataType::I32, "arith.shli"),
            (ShiftKind::RightLogical, DataType::I32, "arith.shrui"),
            (ShiftKind::RightLogical, DataType::U64, "arith.shrui"),
        ] {
            let shift = ArrayOperation::Shift(ShiftOperation::new(kind));
            let module = verified_module(&mlir_context, &definition(shift, vec![ArrayType::scalar(data_type); 2], 2));
            let [shifted] = named_operations(&module, name);
            let [select] = named_operations(&module, "arith.select");
            assert_eq!(select.operand_value(1).unwrap(), shifted.result(0).unwrap().as_ref());
            assert_eq!(integer_constant(select.operand_value(2).unwrap()), 0);

            // An unsigned comparison also excludes negative amounts.
            let inside = producer(select.operand_value(0).unwrap());
            assert_eq!(inside.operand_value(0).unwrap(), shifted.operand_value(1).unwrap());
            assert_eq!(integer_constant(inside.operand_value(1).unwrap()), data_type.bit_width() as i64);
            assert_eq!(
                inside.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap().signless_value(),
                IntegerComparisonPredicate::UnsignedLessThan as i64,
            );
            assert_serializes(&module);
        }

        // Shifting by one less than the bit width already copies the most significant bit everywhere.
        for data_type in [DataType::I32, DataType::U64] {
            let shift = ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightArithmetic));
            let module = verified_module(&mlir_context, &definition(shift, vec![ArrayType::scalar(data_type); 2], 2));
            let [shifted] = named_operations(&module, "arith.shrsi");
            let amount = producer(shifted.operand_value(1).unwrap());
            assert_eq!(amount.name().as_str(), Ok("arith.minui"));
            assert_eq!(integer_constant(amount.operand_value(1).unwrap()), data_type.bit_width() as i64 - 1);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_reduce() {
        for (kind, expected) in [
            (ReductionKind::Sum, &["arith.addf"][..]),
            (ReductionKind::Product, &["arith.mulf"]),
            (ReductionKind::Mean, &["arith.addf", "arith.divf"]),
            (ReductionKind::Max, &["arith.maximumf"]),
            (ReductionKind::Min, &["arith.minimumf"]),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![2, 0], kind));
            let input = ArrayType::new_static(DataType::F64, [2, 3, 4]);
            assert_eq!(lowered_arithmetic(operation, vec![input]), expected);
        }
    }

    #[test]
    fn test_lowering_array_reduce_rows() {
        let context = MlirContext::new();
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum));
        let input = ArrayType::new_static(DataType::F32, [32, 8]);
        let module = verified_module(&context, &definition(operation.clone(), vec![input], 1));
        let [load] = named_operations(&module, "vector.load");
        assert_eq!(load.integer_attribute("alignment").unwrap().signless_value(), 16);
        let reduction = load.parent_operation().unwrap().unwrap();
        assert_eq!(integer_constant(reduction.operand_value(1).unwrap()), 2);

        // Reassociating [2^24, 1, -2^24, 1] can change the sum from one to two. Trace every use of the carry.
        let body = reduction.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let mut accumulator = body.argument(1).unwrap().as_ref();
        for (position, addition) in named_operations::<4>(&module, "arith.addf").into_iter().enumerate() {
            assert_eq!(addition.operand_value(0).unwrap(), accumulator);
            let element = producer(addition.operand_value(1).unwrap());
            assert_eq!(element.name().as_str(), Ok("llvm.extractelement"));
            assert_eq!(element.operand_value(0).unwrap(), load.result(0).unwrap().as_ref());
            assert_eq!(integer_constant(element.operand_value(1).unwrap()), position as i64);
            accumulator = addition.result(0).unwrap().as_ref();
        }
        assert_eq!(body.terminator().unwrap().unwrap().operand_value(0).unwrap(), accumulator);
        assert_serializes(&module);

        let input = ArrayType::new_static(DataType::F32, [32, 7]);
        assert_eq!(lowered_arithmetic(operation, vec![input]), ["arith.addf"]);
    }

    #[test]
    fn test_lowering_array_reduce_integer_and_boolean() {
        let mlir_context = MlirContext::new();
        for (kind, data_type, identity, operation_name) in [
            (ReductionKind::Mean, DataType::I32, 0, "arith.addi"),
            (ReductionKind::Max, DataType::I64, i64::MIN, "arith.maxui"),
            (ReductionKind::Min, DataType::U32, -1, "arith.minui"),
            (ReductionKind::Any, DataType::Boolean, 0, "arith.ori"),
            (ReductionKind::All, DataType::Boolean, -1, "arith.andi"),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
            let input = ArrayType::new_static(data_type, [3]);
            let module = verified_module(&mlir_context, &definition(operation, vec![input], 1));

            // The outer loop distributes output elements. Its inner loop carries the reduction.
            let [_, _, reduction, _] = named_operations(&module, "scf.for");
            let body = reduction.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let update = body.terminator().unwrap().unwrap();
            assert_eq!(integer_constant(reduction.operand_value(3).unwrap()), identity);
            let combiner = producer(unflipped(update.operand_value(0).unwrap()));
            assert_eq!(combiner.name().as_str(), Ok(operation_name));
            assert_eq!(unflipped(combiner.operand_value(0).unwrap()), body.argument(1).unwrap().as_ref());
            assert_eq!(producer(unflipped(combiner.operand_value(1).unwrap())).name().as_str(), Ok("memref.load"));

            if kind == ReductionKind::Mean {
                let [division] = named_operations(&module, "arith.divsi");
                assert_eq!(division.operand_value(0).unwrap(), reduction.result(0).unwrap().as_ref());
                assert_eq!(integer_constant(division.operand_value(1).unwrap()), 3);
            }
        }
    }

    #[test]
    fn test_lowering_warp_extremum() {
        let context = MlirContext::new();
        for (kind, count, threads, expected) in [
            (ReductionKind::Max, 128, 64, Some("llvm.nvvm.redux.sync.umax")),
            (ReductionKind::Min, 32, 32, Some("llvm.nvvm.redux.sync.umin")),
            (ReductionKind::Max, 127, 64, None),
            (ReductionKind::Max, 128, 63, None),
        ] {
            let target = Target::new(9, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(threads).unwrap());
            let reduction = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
            let definition = definition(reduction, vec![ArrayType::new_static(DataType::U32, [count])], 1);
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
            if let Some(expected) = expected {
                let [operation] = named_operations(&module, "llvm.call_intrinsic");
                assert_eq!(operation.string_attribute("intrin").unwrap().string().as_str(), Ok(expected));
                let block = operation.parent_block().unwrap().unwrap();
                let next = block.operations_after(&operation).unwrap().next().unwrap().unwrap();
                assert_eq!(next.name().as_str(), Ok("gpu.barrier"));
            } else {
                let [] = named_operations(&module, "llvm.call_intrinsic");
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_reduce_log_sum_exp() {
        let mlir_context = MlirContext::new();
        let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::LogSumExp));
        let input = ArrayType::new_static(DataType::F64, [2]);
        let module = verified_module(&mlir_context, &definition(operation, vec![input], 1));

        let [shift] = named_operations(&module, "arith.select");
        let [finite] = named_operations(&module, "math.isfinite");
        let [maximum] = named_operations(&module, "arith.maximumf");
        let reduction = maximum.parent_operation().unwrap().unwrap();
        assert_eq!(finite.operand_value(0).unwrap(), reduction.result(0).unwrap().as_ref());
        assert_eq!(shift.operand_value(0).unwrap(), finite.result(0).unwrap().as_ref());
        assert_eq!(shift.operand_value(1).unwrap(), finite.operand_value(0).unwrap());
        let zero = producer(shift.operand_value(2).unwrap());
        assert_eq!(integer_constant(zero.operand_value(0).unwrap()), 0);

        // Each element contributes exp(value - shift). Add the same shift back after taking the logarithm.
        let [exponential] = named_operations(&module, "math.exp");
        let difference = producer(exponential.operand_value(0).unwrap());
        assert_eq!(difference.name().as_str(), Ok("arith.subf"));
        assert_eq!(producer(difference.operand_value(0).unwrap()).name().as_str(), Ok("memref.load"));
        assert_eq!(difference.operand_value(1).unwrap(), shift.result(0).unwrap().as_ref());
        let [sum, result] = named_operations(&module, "arith.addf");
        assert_eq!(sum.operand_value(1).unwrap(), exponential.result(0).unwrap().as_ref());
        let logarithm = producer(result.operand_value(0).unwrap());
        assert_eq!(logarithm.name().as_str(), Ok("math.log"));
        let reduction = sum.parent_operation().unwrap().unwrap();
        assert_eq!(logarithm.operand_value(0).unwrap(), reduction.result(0).unwrap().as_ref());
        assert_eq!(result.operand_value(1).unwrap(), shift.result(0).unwrap().as_ref());
    }

    #[test]
    fn test_lowering_array_reduce_empty_axes() {
        // An empty axis list copies bits. Adding zero would change negative zeros and signaling NaNs.
        for kind in [ReductionKind::Sum, ReductionKind::Mean, ReductionKind::LogSumExp] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![], kind));
            let input = ArrayType::new_static(DataType::F32, [2]);
            assert_eq!(lowered_arithmetic(operation, vec![input]), Vec::<String>::new());
        }
    }

    #[test]
    fn test_lowering_array_dot() {
        assert_eq!(
            lowered_arithmetic(
                ArrayOperation::Dot(DotOperation::new(DotDimensionNumbers::new(vec![2], vec![0], vec![1], vec![2]))),
                vec![ArrayType::new_static(DataType::F32, [3, 2, 4]), ArrayType::new_static(DataType::F32, [4, 5, 2])],
            ),
            ["arith.mulf", "arith.addf"],
        );
    }

    #[test]
    fn test_lowering_array_dot_bf16_inputs() {
        let mlir_context = MlirContext::new();
        let left = ArrayType::new_static(DataType::BF16, [2, 3]);
        let right = ArrayType::new_static(DataType::BF16, [3, 5]);
        let operation = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
        let module = verified_module(&mlir_context, &definition(operation, vec![left, right], 2));

        // Distinct extents identify the row, contraction and column coordinates. Check the row-major address of each
        // widened load, including which coordinate varies fastest and the stride of the other coordinate.
        let conversions: [_; 2] = named_operations(&module, "arith.extf");
        let addresses = conversions.map(|operation| {
            assert_eq!(operation.result(0).unwrap().r#type().unwrap(), mlir_context.float32_type().as_ref());
            let load = producer(operation.operand_value(0).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            let index = producer(load.operand_value(1).unwrap());
            let scaled = producer(index.operand_value(0).unwrap());
            let row = producer(scaled.operand_value(0).unwrap()).operand_value(1).unwrap();
            let column = index.operand_value(1).unwrap();
            let stride = integer_constant(scaled.operand_value(1).unwrap());
            let extents = [row, column].map(|coordinate| {
                let remainder = producer(coordinate);
                assert_eq!(remainder.name().as_str(), Ok("arith.remui"));
                integer_constant(remainder.operand_value(1).unwrap())
            });
            (extents, stride)
        });
        assert_eq!(addresses, [([2, 3], 3), ([3, 5], 5)]);
    }

    #[test]
    fn test_lowering_array_dot_add() {
        /// Accumulate a separately rounded contraction into an existing matrix.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] result: &mut Array,
        ) {
            let total = result.load();
            result.store(total + left.load().dot::<f32>(right.load()));
        }

        let mlir_context = MlirContext::new();
        let matrix = ArrayType::new_static(DataType::BF16, [4, 4]);
        let total = ArrayType::new_static(DataType::F32, [4, 4]);
        let definition = product::definition(&matrix, &matrix, &total).unwrap();
        let module = verified_module(&mlir_context, &definition);

        // Only the contraction has a loop-carried scalar. The final add consumes its result directly.
        let [step, result] = named_operations(&module, "arith.addf");
        assert_eq!(producer(step.operand_value(1).unwrap()).name().as_str(), Ok("arith.mulf"));
        let contraction = producer(result.operand_value(1).unwrap());
        assert_eq!(contraction.name().as_str(), Ok("scf.for"));
        let seed = producer(contraction.operand_value(3).unwrap());
        assert_eq!(integer_constant(seed.operand_value(0).unwrap()), 0);
    }

    #[test]
    fn test_lowering_array_compare() {
        let mlir_context = MlirContext::new();

        // Only inequality is true for unordered floating inputs.
        for (direction, expected) in [
            (ComparisonDirection::Equal, FloatingPointComparisonPredicate::Equal),
            (ComparisonDirection::NotEqual, FloatingPointComparisonPredicate::NotEqual),
            (ComparisonDirection::LessThan, FloatingPointComparisonPredicate::LessThan),
            (ComparisonDirection::LessThanOrEqual, FloatingPointComparisonPredicate::LessThanOrEqual),
            (ComparisonDirection::GreaterThan, FloatingPointComparisonPredicate::GreaterThan),
            (ComparisonDirection::GreaterThanOrEqual, FloatingPointComparisonPredicate::GreaterThanOrEqual),
        ] {
            let operation = ArrayOperation::Compare(CompareOperation::new(direction));
            let module =
                verified_module(&mlir_context, &definition(operation, vec![ArrayType::scalar(DataType::F32); 2], 2));
            let [comparison] = named_operations(&module, "arith.cmpf");
            let predicate = comparison.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap();
            assert_eq!(predicate.signless_value(), expected as i64);
        }

        // Boolean comparisons use unsigned ordering so that false precedes true.
        for (data_type, expected) in [
            (DataType::Boolean, IntegerComparisonPredicate::UnsignedLessThan),
            (DataType::I32, IntegerComparisonPredicate::SignedLessThan),
            (DataType::U32, IntegerComparisonPredicate::UnsignedLessThan),
        ] {
            let operation = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
            let module =
                verified_module(&mlir_context, &definition(operation, vec![ArrayType::scalar(data_type); 2], 2));
            let [comparison] = named_operations(&module, "arith.cmpi");
            let predicate = comparison.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap();
            assert_eq!(predicate.signless_value(), expected as i64);
        }
    }

    #[test]
    fn test_lowering_array_select_bf16() {
        // The padding scalar is broadcast across the masked page without converting its `BF16` representation.
        let mask = ArrayType::new_static(DataType::Boolean, [16, 128]);
        let page = ArrayType::new_static(DataType::BF16, [16, 128]);
        let scalar = ArrayType::scalar(DataType::BF16);
        let mlir_context = MlirContext::new();
        let operation = ArrayOperation::Select(SelectOperation::new());
        let module = verified_module(&mlir_context, &definition(operation, vec![mask, page, scalar], 3));
        let [select, ..] = named_operations::<16>(&module, "arith.select");
        let index = select.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();

        // Both full pages use the same flat index. The scalar load is always at zero.
        let loads = [0, 1, 2].map(|position| producer(select.operand_value(position).unwrap()));
        for load in loads {
            assert_eq!(load.name().as_str(), Ok("memref.load"));
        }
        assert_eq!(loads[0].operand_value(1).unwrap(), index);
        assert_eq!(loads[1].operand_value(1).unwrap(), index);
        assert_eq!(integer_constant(loads[2].operand_value(1).unwrap()), 0);
        let [] = named_operations(&module, "arith.extf");
        let [] = named_operations(&module, "arith.truncf");
    }

    #[test]
    fn test_lowering_array_reshape_and_stop_gradient() {
        let mlir_context = MlirContext::new();
        for operation in [
            ArrayOperation::Reshape(ReshapeOperation::new([2, 3], [3, 2])),
            ArrayOperation::StopGradient(StopGradientOperation::new()),
        ] {
            let input = ArrayType::new_static(DataType::F32, [2, 3]);
            let module = verified_module(&mlir_context, &definition(operation, vec![input], 1));
            let [_, copy, _] = named_operations(&module, "memref.store");
            let load = producer(copy.operand_value(0).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            assert_eq!(load.operand_value(1).unwrap(), copy.operand_value(2).unwrap());
        }
    }

    #[test]
    fn test_lowering_array_broadcast_like() {
        // Neither broadcast consumes the exemplar's values even when stretching a unit axis.
        let mlir_context = MlirContext::new();
        for (value, exemplar, output_axes) in [
            (ArrayType::new_static(DataType::F32, [3]), ArrayType::new_static(DataType::F32, [2, 3]), vec![1]),
            (ArrayType::new_static(DataType::I32, [1, 3]), ArrayType::new_static(DataType::F16, [2, 3]), vec![0, 1]),
            (ArrayType::new_static(DataType::I8, [2, 1]), ArrayType::new_static(DataType::BF16, [2, 3]), vec![0, 1]),
        ] {
            let output = ArrayType::new_static(value.data_type(), [2, 3]);
            let inputs = vec![value, exemplar];
            let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(output, output_axes.clone()));
            let like = ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(output_axes));
            assert_eq!(
                verified_module(&mlir_context, &definition(like, inputs.clone(), 2)).to_string(),
                verified_module(&mlir_context, &definition(broadcast, inputs, 1)).to_string(),
            );
        }
    }

    #[test]
    fn test_lowering_array_convert_element_type() {
        for (source, target, expected) in [
            (DataType::F32, DataType::F16, &["arith.truncf"][..]),
            (DataType::F64, DataType::BF16, &["arith.truncf"]),
            (DataType::BF16, DataType::F32, &["arith.extf"]),
            (DataType::F16, DataType::BF16, &["arith.extf", "arith.truncf"]),
            (DataType::I64, DataType::U32, &["arith.trunci"]),
            (DataType::U64, DataType::I32, &["arith.trunci"]),
            (DataType::I32, DataType::U64, &["arith.extsi"]),
            (DataType::U32, DataType::I64, &["arith.extui"]),
            (DataType::I32, DataType::U32, &[]),
            (DataType::I8, DataType::F32, &["arith.sitofp"]),
            (DataType::I64, DataType::F32, &["arith.sitofp"]),
            (DataType::U32, DataType::F64, &["arith.uitofp"]),
            (DataType::Boolean, DataType::F32, &["arith.uitofp"]),
        ] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
            let input = ArrayType::new_static(source, [2, 3]);
            assert_eq!(lowered_arithmetic(operation, vec![input]), expected);
        }
    }

    #[test]
    fn test_lowering_array_convert_element_type_integer() {
        let context = MlirContext::new();
        for (source, target, input, name) in [
            (DataType::F64, DataType::I32, DataType::F64, "llvm.fptosi.sat"),
            (DataType::F64, DataType::U64, DataType::F64, "llvm.fptoui.sat"),
            (DataType::F32, DataType::I64, DataType::F32, "llvm.fptosi.sat"),
            (DataType::F32, DataType::U32, DataType::F32, "llvm.fptoui.sat"),
            (DataType::BF16, DataType::I8, DataType::F32, "llvm.fptosi.sat"),
            (DataType::F16, DataType::U8, DataType::F32, "llvm.fptoui.sat"),
        ] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
            let definition = definition(operation, vec![ArrayType::new_static(source, [2, 3])], 1);
            let module = verified_module(&context, &definition);
            let [cast] = named_operations(&module, "llvm.call_intrinsic");
            assert_eq!(cast.string_attribute("intrin").unwrap().string().as_str(), Ok(name));
            assert_eq!(cast.operand_value(0).unwrap().r#type().unwrap(), element_type(&context, input).unwrap());
            assert_eq!(cast.result(0).unwrap().r#type().unwrap(), element_type(&context, target).unwrap());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_array_convert_element_type_bitcast() {
        let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, true));
        let mlir_context = MlirContext::new();
        let input = ArrayType::new_static(DataType::U32, [2, 3]);
        let module = verified_module(&mlir_context, &definition(operation, vec![input], 1));
        let [bitcast] = named_operations(&module, "arith.bitcast");
        let load = producer(bitcast.operand_value(0).unwrap());
        assert_eq!(load.name().as_str(), Ok("memref.load"));
        assert_eq!(bitcast.result(0).unwrap().r#type().unwrap(), mlir_context.float32_type().as_ref());
        assert_eq!(
            load.operand_value(1).unwrap(),
            bitcast.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref(),
        );
    }

    #[test]
    fn test_lowering_view_element() {
        // Transpose maps each output axis to its source. A broadcast with the inverse mapping must emit exactly the
        // same loads, including all three coordinates of this non-self-inverse permutation.
        let mlir_context = MlirContext::new();
        let input = ArrayType::new_static(DataType::BF16, [2, 3, 4]);
        let output = ArrayType::new_static(DataType::BF16, [4, 2, 3]);
        let transpose = ArrayOperation::Transpose(TransposeOperation::new([2, 0, 1]));
        let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(output, vec![1, 2, 0]));
        assert_eq!(
            verified_module(&mlir_context, &definition(transpose, vec![input.clone()], 1)).to_string(),
            verified_module(&mlir_context, &definition(broadcast, vec![input], 1)).to_string(),
        );
    }

    #[test]
    fn test_lowering_view_element_index() {
        /// Evaluates an index or predicate of the element at flat output index `index`.
        fn evaluate(value: ValueRef<'_, '_, '_>, index: i64) -> i64 {
            let Some(result) = value.cast::<OperationResultRef>() else { return index };
            let operation = result.operation().unwrap();
            let input = |position| evaluate(operation.operand_value(position).unwrap(), index);
            match operation.name().as_str().unwrap() {
                "arith.constant" => integer_constant(value),
                "arith.addi" => input(0) + input(1),
                "arith.subi" => input(0) - input(1),
                "arith.muli" => input(0) * input(1),
                "arith.divui" => input(0) / input(1),
                "arith.remui" => input(0) % input(1),
                "arith.cmpi" => i64::from(input(0) < input(1)),
                name => panic!("unexpected index operation `{name}`"),
            }
        }

        let slice = SliceOperation::new(vec![1, 0, 2], vec![4usize, 3, 7]).with_strides(vec![2, 1, 3]).unwrap();
        let unit = SliceOperation::new(vec![2, 0], vec![3usize, 4]);
        for (operation, shapes) in [
            (ArrayOperation::Slice(slice), vec![vec![4, 3, 8]]),
            (ArrayOperation::Slice(unit), vec![vec![5, 4]]),
            (ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(0, 1).unwrap()), vec![vec![3]]),
            (
                ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(1, 3).unwrap()),
                vec![vec![2, 1, 3], vec![2, 0, 3], vec![2, 4, 3], vec![2, 2, 3]],
            ),
        ] {
            // Each input element holds its flat index and the position of its input.
            let inputs = (0..)
                .zip(&shapes)
                .map(|(position, shape)| {
                    let count = shape.iter().product::<usize>() as u32;
                    let elements = (0..count).map(|index| 1000 * position + index).collect::<Vec<_>>();
                    Array::from_elements(ArrayType::new_static(DataType::U32, shape.clone()), &elements).unwrap()
                })
                .collect::<Vec<_>>();
            let types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
            let definition = definition(operation, types, inputs.len());
            let expected = operation_output(&definition, inputs).elements::<u32>().unwrap();

            let mlir_context = MlirContext::new();
            let module = verified_module(&mlir_context, &definition);

            // The first store to each buffer belongs to the element at the loop index.
            let mut stores = operations(&module);
            stores.retain(|operation| operation.name().as_str() == Ok("memref.store"));
            stores.dedup_by_key(|store| store.operand_value(1).unwrap());
            let result = stores[shapes.len()];
            for (index, expected) in expected.into_iter().enumerate() {
                let index = index as i64;
                let mut element = producer(result.operand_value(0).unwrap());
                while element.name().as_str() == Ok("scf.if") {
                    let branch = usize::from(evaluate(element.operand_value(0).unwrap(), index) == 0);
                    let block = element.region(branch).unwrap().blocks().unwrap().next().unwrap().unwrap();
                    element = producer(block.terminator().unwrap().unwrap().operand_value(0).unwrap());
                }

                assert_eq!(element.name().as_str(), Ok("memref.load"));
                let source = element.operand_value(0).unwrap();
                let position = stores.iter().position(|store| store.operand_value(1).unwrap() == source).unwrap();
                let offset = evaluate(element.operand_value(1).unwrap(), index);
                assert_eq!(1000 * position as i64 + offset, i64::from(expected));
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_view_element_tiles() {
        /// Adds pairs of adjacent tiles that are joined along their columns.
        #[kernel(crate = "ryft_kernels")]
        fn join(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [4, 16])] output: &mut Array,
        ) {
            let tiles = input.tiles([4, 8]).pad(0.0);
            let mut total = zeros::<f32>([4, 16]);
            for index in 0..2 {
                total += concatenate([tiles.load([index, 0]), tiles.load([index + 1, 0])], 1);
            }
            output.store(total);
        }

        // The sum evaluates the join in place. Each branch reads one tile behind the guard of its padding.
        let mlir_context = MlirContext::new();
        let definition = join::definition(&ArrayType::new_static(DataType::F32, [12, 8])).unwrap();
        let module = verified_module(&mlir_context, &definition);
        let [sum, _] = named_operations(&module, "arith.addf");
        let element = producer(sum.operand_value(1).unwrap());
        assert_eq!(element.name().as_str(), Ok("scf.if"));
        for branch in [0, 1] {
            let block = element.region(branch).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let tile = producer(block.terminator().unwrap().unwrap().operand_value(0).unwrap());
            assert_eq!(tile.name().as_str(), Ok("scf.if"));
        }
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_view_element_between_tensor_memory_products() {
        /// Normalizes the first product before multiplying by a second matrix.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] bias: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let input = left.load();
            let tiles = right.tiles([32, 32]).pad(0.0);
            let offset = bias.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..2 {
                let matrix = tiles.load([index, 0]);
                let scores = input.dot::<f32>(matrix.transpose([1, 0]));
                let weights = (scores - offset).exp() / offset.exp();
                total += (weights as bf16).dot::<f32>(matrix);
            }
            output.store(total);
        }

        let definition = normalize::definition(
            &ArrayType::new_static(DataType::BF16, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [64, 32]),
            &ArrayType::new_static(DataType::F32, [1, 32]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let context = MlirContext::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // The conversion consumes the full matrix expression directly. The denominator is shared across 128 rows.
        let [conversion, ..] = named_operations::<16>(&module, "arith.truncf");
        let division = producer(conversion.operand_value(0).unwrap());
        assert_eq!(division.name().as_str(), Ok("arith.divf"));
        let numerator = producer(division.operand_value(0).unwrap());
        assert_eq!(numerator.name().as_str(), Ok("math.exp"));
        assert_eq!(producer(numerator.operand_value(0).unwrap()).name().as_str(), Ok("arith.subf"));
        assert_eq!(producer(division.operand_value(1).unwrap()).name().as_str(), Ok("memref.load"));
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_accumulate_empty_contraction() {
        // The reduced extent is zero even though the prefix product does not fit in a native index.
        let input = ArrayType::new_static(DataType::F32, [1 << 22, 1 << 22, 1 << 22, 0]);
        for (kind, identity) in [
            (ReductionKind::Sum, 0f32),
            (ReductionKind::Product, 1f32),
            (ReductionKind::Max, f32::NEG_INFINITY),
            (ReductionKind::Min, f32::INFINITY),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0, 1, 2, 3], kind));
            let (names, bits, _) = lowered(operation, vec![input.clone()]);
            assert_eq!(bits.last().copied(), Some(i64::from(identity.to_bits() as i32)));
            assert!(!names.iter().any(|name| matches!(
                name.as_str(),
                "arith.addf" | "arith.mulf" | "arith.maximumf" | "arith.minimumf",
            )));
        }

        // A zero-length slice still divides its zero sum by zero or takes its logarithm.
        let mean = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Mean));
        let empty = ArrayType::new_static(DataType::F32, [0]);
        let (names, bits, _) = lowered(mean, vec![empty.clone()]);
        assert!(bits.ends_with(&[0, 0]));
        assert!(names.iter().any(|name| name == "arith.divf"));

        let mlir_context = MlirContext::new();
        let mean = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Mean));
        let module =
            verified_module(&mlir_context, &definition(mean, vec![ArrayType::new_static(DataType::I32, [0])], 1));
        let [quotient] = named_operations(&module, "arith.divsi");
        let operands = [0, 1].map(|position| integer_constant(quotient.operand_value(position).unwrap()));
        assert_eq!(operands, [0, 1]);

        let log_sum_exp = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::LogSumExp));
        assert_eq!(lowered_arithmetic(log_sum_exp, vec![empty]), ["math.isfinite", "math.log", "arith.addf"]);

        let dimensions = DotDimensionNumbers::new(vec![2], vec![0], vec![1], vec![2]);
        let dot = ArrayOperation::Dot(DotOperation::new(dimensions).with_accumulation_type(DataType::F32));
        let inputs =
            vec![ArrayType::new_static(DataType::BF16, [3, 2, 0]), ArrayType::new_static(DataType::BF16, [0, 5, 2])];
        let (names, bits, _) = lowered(dot, inputs);
        assert_eq!(bits.last().copied(), Some(0));
        assert!(!names.iter().any(|name| matches!(name.as_str(), "arith.mulf" | "arith.addf")));
    }

    #[test]
    fn test_lowering_argmax() {
        let mlir_context = MlirContext::new();
        for (shape, axis) in [([2, 3], 1), ([1, 2], 0), ([3, 2], 0)] {
            let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(axis, DataType::I32));
            let module = verified_module(
                &mlir_context,
                &definition(operation, vec![ArrayType::new_static(DataType::F32, shape)], 1),
            );

            // Start with index zero so an axis of only negative infinities selects its first element.
            let [value, index] = named_operations(&module, "arith.select");
            let scan = value.parent_operation().unwrap().unwrap();
            assert_eq!(scan.name().as_str(), Ok("scf.for"));
            let bounds = [0, 1, 2, 4].map(|position| integer_constant(scan.operand_value(position).unwrap()));
            assert_eq!(bounds, [0, shape[axis] as i64, 1, 0]);

            // Only an ordered incumbent can lose, and only to a NaN or a strict improvement.
            let [ordered, greater] = named_operations(&module, "arith.cmpf");
            let body = value.parent_block().unwrap().unwrap();
            let maximum = body.argument(1).unwrap().as_ref();
            let candidate = greater.operand_value(0).unwrap();
            assert_eq!(producer(candidate).name().as_str(), Ok("memref.load"));
            assert_eq!(ordered.operand_value(0).unwrap(), maximum);
            assert_eq!(ordered.operand_value(1).unwrap(), maximum);
            assert_eq!(greater.operand_value(1).unwrap(), maximum);
            assert_eq!(
                [ordered, greater]
                    .map(|test| test.integer_attribute(arith::CMP_PREDICATE_ATTRIBUTE).unwrap().signless_value()),
                [
                    FloatingPointComparisonPredicate::Ordered as i64,
                    FloatingPointComparisonPredicate::UnorderedOrGreaterThan as i64,
                ],
            );

            // The selected value and index must come from the same iteration, including at a tie.
            let replace = producer(value.operand_value(0).unwrap());
            assert_eq!(replace.name().as_str(), Ok("arith.andi"));
            assert_eq!(replace.operand_value(0).unwrap(), ordered.result(0).unwrap().as_ref());
            assert_eq!(replace.operand_value(1).unwrap(), greater.result(0).unwrap().as_ref());
            assert_eq!(value.operand_value(1).unwrap(), candidate);
            assert_eq!(value.operand_value(2).unwrap(), maximum);
            assert_eq!(index.operand_value(0).unwrap(), value.operand_value(0).unwrap());
            assert_eq!(index.operand_value(1).unwrap(), body.argument(0).unwrap().as_ref());
            assert_eq!(index.operand_value(2).unwrap(), body.argument(2).unwrap().as_ref());
        }
    }

    #[test]
    fn test_lowering_pointwise() {
        let mlir_context = MlirContext::new();
        let operation = ArrayOperation::Mul(MulOperation::new());
        let input = ArrayType::new_static(DataType::F32, [2, 3, 4]);
        let module = verified_module(&mlir_context, &definition(operation.clone(), vec![input.clone(); 2], 2));

        // Matching shapes load both inputs directly at the loop's flat index.
        let [product] = named_operations(&module, "arith.mulf");
        let index = product.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();
        for position in [0, 1] {
            let load = producer(product.operand_value(position).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            assert_eq!(load.operand_value(1).unwrap(), index);
        }

        // Only the shorter input needs its index projected onto the trailing axis.
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let module = verified_module(&mlir_context, &definition(operation, vec![input, vector], 2));
        let [product] = named_operations(&module, "arith.mulf");
        let index = product.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();
        let left = producer(product.operand_value(0).unwrap());
        assert_eq!(left.operand_value(1).unwrap(), index);
        let right = producer(product.operand_value(1).unwrap());
        let offset = producer(right.operand_value(1).unwrap());
        let column = producer(offset.operand_value(1).unwrap());
        assert_eq!(column.name().as_str(), Ok("arith.remui"));
        assert_eq!(column.operand_value(0).unwrap(), index);
        assert_eq!(integer_constant(column.operand_value(1).unwrap()), 4);
    }

    #[test]
    fn test_checked_count() {
        let operation = ArrayOperation::Dot(DotOperation::matmul());
        assert_eq!(checked_count(&operation, &[]).unwrap(), 1);
        assert_eq!(checked_count(&operation, &[2, 3]).unwrap(), 6);
        assert_eq!(checked_count(&operation, &[0, 1 << 22, 1 << 22, 1 << 22]).unwrap(), 0);
        assert_eq!(checked_count(&operation, &[1 << 22, 1 << 22, 1 << 22, 0]).unwrap(), 0);

        // Check both an unrepresentable product and an unrepresentable extent in an otherwise empty array.
        for dimensions in [[i64::MAX as usize, 2], [0, usize::MAX]] {
            assert!(matches!(
                checked_count(&operation, &dimensions),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "array loop extent exceeds signed native index bounds",
            ));
        }
    }

    #[test]
    fn test_one_bits() {
        assert_eq!(one_bits(DataType::F32), u64::from(1.0f32.to_bits()));
        assert_eq!(one_bits(DataType::F64), 1.0f64.to_bits());
        assert_eq!(one_bits(DataType::I64), 1);
        assert_eq!(one_bits(DataType::Boolean), 1);
    }
}
