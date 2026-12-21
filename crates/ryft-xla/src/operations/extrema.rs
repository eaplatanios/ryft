use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ClampOperation, ComparisonDirection, ConvertElementTypeOperation, DataType, MaxOperation, MinOperation,
    Operation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::arithmetic::{fp6_arithmetic_carrier_data_type, lower_integer_splat_like};
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::{lower_promoted_inputs, normalize_binary_elementwise_inputs, normalize_elementwise_inputs};
use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for MinOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        lower_binary_extremum(context, false, input_values, input_types, output_types)
    }
}

impl LowerableOperation for MaxOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        lower_binary_extremum(context, true, input_values, input_types, output_types)
    }
}

impl LowerableOperation for ClampOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 3, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        let output_type = &output_types[0];
        let carrier = fp6_arithmetic_carrier_data_type(output_type.data_type());
        let carrier_type = output_type.clone().with_data_type(carrier);
        let inputs = [input_values[0], input_values[1], input_values[2]];
        let inputs = lower_promoted_inputs(context, inputs, input_types, output_type.data_type())?;
        let [lower, input, upper] = normalize_elementwise_inputs(
            self.name(),
            inputs,
            input_types,
            [&carrier_type; 3],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        // Every data type composes `min(max(input, lower), upper)` from the extremum lowerings below, in the carrier
        // of the output type, instead of using `stablehlo.clamp`. XLA's native clamp does not propagate NaN inputs on
        // every backend (e.g., the CPU backend returns the lower bound for a NaN input), StableHLO leaves the ordering
        // of complex values unspecified, the predicate carrier of signed one-bit integers orders their set bit above
        // zero, and the inferred result type of the native operation drops the bounds of dynamic dimensions. The
        // composition propagates the NaNs of the input and of both bounds, orders the signed zeros, orders complex
        // values lexicographically like the reference backend, and returns the upper bound when the bounds cross.
        let clamped_below = lower_elementwise_extremum(context, true, &carrier_type, input, lower)?;
        let clamped = lower_elementwise_extremum(context, false, &carrier_type, clamped_below, upper)?;
        lower_extremum_output(context, clamped, &carrier_type, output_type)
    }
}

/// Form in which [`lower_extremum`] lowers a floating-point minimum or maximum. Every form propagates NaNs and orders
/// negative zero below positive zero. They differ in which XLA backends evaluate them with those semantics and in which
/// programs each backend can compile them.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FloatExtremumForm {
    /// Explicit `TOTALORDER` comparison and selection, which orders the signed zeros on every XLA backend. XLA's
    /// dynamic padder rejects such comparisons over bounded dynamic arrays, and the Triton code generation of its GPU
    /// compiler fails on them, so this is the form of scalar combiner bodies (e.g., of reductions) that are not lowered
    /// for CUDA. XLA can only distribute a reduction whose combiner is a single operation, so
    /// [`ReductionKindLoweringExtension::lower`](crate::operations::reductions::ReductionKindLoweringExtension::lower)
    /// lowers the extrema of this form as reductions of integer keys that have the same order, for the floating-point
    /// types that have such keys.
    TotalOrder,

    /// Ordinary `FLOAT` comparison and selection, with a tie between two zeros resolved by arithmetic that orders the
    /// signed zeros. It supports bounded dynamic arrays, so it is the form of elementwise operations that are not
    /// lowered for CUDA. Its arithmetic is exact on backends that evaluate floating-point arithmetic strictly (e.g.,
    /// XLA's CPU backend), but not under the simplifications of XLA's GPU compiler, which ignore the sign of zero.
    Arithmetic,

    /// Native `stablehlo.maximum` or `stablehlo.minimum`, which orders the signed zeros on CUDA but not on every
    /// other XLA backend (e.g., XLA's CPU backend returns its left-hand side input for a tie between them). It is
    /// the form of every lowering for CUDA.
    Native,
}

impl FloatExtremumForm {
    /// Returns the [`FloatExtremumForm`] of scalar combiner bodies (e.g., of reductions) that are lowered for the
    /// PJRT platform named `target_platform`. CUDA uses [`FloatExtremumForm::Native`], because XLA's GPU compiler
    /// fuses reductions and the elementwise operations around them into Triton kernels (e.g., a maximum reduction
    /// that is followed by the rest of a softmax), and its Triton code generation fails on the total order
    /// comparisons of [`FloatExtremumForm::TotalOrder`], which makes every such program fail to compile. Every other
    /// target, and the absence of a target, uses [`FloatExtremumForm::TotalOrder`]. The native form is not a combiner
    /// that XLA can distribute, so the lowering of a reduction whose dimensions can be sharded prefers the integer
    /// keys of [`FloatExtremumForm::TotalOrder`] for every target, which XLA's GPU compiler compiles as well.
    #[inline]
    pub(crate) fn for_combiner(target_platform: Option<&str>) -> Self {
        if target_platform == Some("cuda") { Self::Native } else { Self::TotalOrder }
    }

    /// Returns the [`FloatExtremumForm`] of elementwise operations that are lowered for the PJRT platform named
    /// `target_platform`. CUDA uses [`FloatExtremumForm::Native`] for the reason that [`Self::for_combiner`]
    /// describes. Every other target, and the absence of a target, uses [`FloatExtremumForm::Arithmetic`],
    /// because the inputs of elementwise operations may have bounded dynamic shapes.
    #[inline]
    pub(crate) fn for_elementwise(target_platform: Option<&str>) -> Self {
        if target_platform == Some("cuda") { Self::Native } else { Self::Arithmetic }
    }
}

/// Lowers the elementwise minimum or maximum of two inputs after promoting and broadcasting them to the output type.
fn lower_binary_extremum<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    maximum: bool,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("input", input_values, 2, ProgramError);
    check_count!("output", output_types, 1, ProgramError);
    let output_type = &output_types[0];
    let carrier = fp6_arithmetic_carrier_data_type(output_type.data_type());
    let carrier_type = output_type.clone().with_data_type(carrier);
    let inputs = [input_values[0], input_values[1]];
    let inputs = lower_promoted_inputs(context, inputs, input_types, output_type.data_type())?;
    let [left, right] = normalize_binary_elementwise_inputs(
        &inputs,
        input_types,
        std::slice::from_ref(&carrier_type),
        &mut context.block(),
        context.mlir_context(),
        context.location(),
    )?;

    let extremum = lower_elementwise_extremum(context, maximum, &carrier_type, left, right)?;
    lower_extremum_output(context, extremum, &carrier_type, output_type)
}

/// Selects the minimum or maximum of two inputs already broadcast to the same carrier type.
fn lower_elementwise_extremum<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &LoweringContext<'b, 'c, 't, O>,
    maximum: bool,
    carrier_type: &ArrayType,
    left: ValueRef<'b, 'c, 't>,
    right: ValueRef<'b, 'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let block = &mut context.block();
    let location = context.location();
    if carrier_type.data_type() != DataType::F8E8M0FNU {
        // The native operation can drop a NaN or the sign of zero, depending on the target.
        let form = FloatExtremumForm::for_elementwise(context.target_platform());
        return lower_extremum(maximum, carrier_type.data_type(), left, right, form, block, location);
    }

    // XLA can flush the smallest exponent-only value (2^-127) to zero in F32 and encode that zero as NaN.
    // The unsigned bytes order all finite values exactly. The only NaN, 0xff, wins a maximum and must also
    // propagate through a minimum.
    let bits_type = carrier_type.clone().with_data_type(DataType::U8);
    let bits_tensor = bits_type.lower(context.mlir_context(), location)?;
    let left_bits = block
        .append_operation(stable_hlo::bitcast_convert(left, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let right_bits = block
        .append_operation(stable_hlo::bitcast_convert(right, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let larger = block.append_operation(stable_hlo::maximum(left_bits, right_bits, location)?)?.result(0)?.as_ref();
    let result = if maximum {
        larger
    } else {
        let nan = lower_integer_splat_like(0xff, larger, &bits_type, block, location)?;
        let either_nan = ComparisonDirection::Equal.lower_comparison(larger, nan, block, location)?;
        let smaller =
            block.append_operation(stable_hlo::minimum(left_bits, right_bits, location)?)?.result(0)?.as_ref();
        block
            .append_operation(stable_hlo::select(either_nan, larger, smaller, location)?)?
            .result(0)?
            .as_ref()
    };

    Ok(block
        .append_operation(stable_hlo::bitcast_convert(result, left.r#type()?, location)?)?
        .result(0)?
        .as_ref())
}

/// Returns an extremum that was evaluated in `carrier_type` in its declared `output_type`, which represents every
/// value of the carrier that an extremum of its inputs can take.
fn lower_extremum_output<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    extremum: ValueRef<'b, 'c, 't>,
    carrier_type: &ArrayType,
    output_type: &ArrayType,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    if carrier_type.data_type() == output_type.data_type() {
        return Ok(vec![extremum]);
    }
    ConvertElementTypeOperation::new(output_type.data_type(), false).lower(
        context,
        &[extremum],
        std::slice::from_ref(carrier_type),
        std::slice::from_ref(output_type),
    )
}

/// Lowers one minimum or maximum that is compatible with JAX. For [`DataType::I1`], a set bit represents `-1`, so
/// maximum uses `AND` and minimum uses `OR`. Other integer and Boolean values use the corresponding StableHLO extremum.
/// Floating-point values use the provided [`FloatExtremumForm`] and explicit NaN propagation, so that every XLA backend
/// preserves the IEEE semantics of signed zeros and NaNs. Complex values use JAX's lexicographic `(real, imaginary)`
/// compare/select sequence.
pub(crate) fn lower_extremum<'b, 'c: 'b, 't: 'c>(
    maximum: bool,
    element_type: DataType,
    left: ValueRef<'b, 'c, 't>,
    right: ValueRef<'b, 'c, 't>,
    form: FloatExtremumForm,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if !element_type.is_complex() && !element_type.is_floating_point() {
        let result = match (element_type, maximum) {
            (DataType::I1, true) => block.append_operation(stable_hlo::and(left, right, location)?)?,
            (DataType::I1, false) => block.append_operation(stable_hlo::or(left, right, location)?)?,
            (_, true) => block.append_operation(stable_hlo::maximum(left, right, location)?)?,
            (_, false) => block.append_operation(stable_hlo::minimum(left, right, location)?)?,
        };
        return Ok(result.result(0)?.as_ref());
    }

    if element_type.is_floating_point() {
        let direction = if maximum {
            stable_hlo::ComparisonDirection::GreaterThan
        } else {
            stable_hlo::ComparisonDirection::LessThan
        };

        let result = match form {
            FloatExtremumForm::TotalOrder | FloatExtremumForm::Arithmetic => {
                let comparison_type = if form == FloatExtremumForm::TotalOrder {
                    stable_hlo::ComparisonType::TotalOrder
                } else {
                    stable_hlo::ComparisonType::Float
                };
                let ordered =
                    block.append_operation(stable_hlo::compare(left, right, direction, comparison_type, location)?)?;
                let ordered = ordered.result(0)?.as_ref();
                block.append_operation(stable_hlo::select(ordered, left, right, location)?)?
            }
            FloatExtremumForm::Native if maximum => {
                block.append_operation(stable_hlo::maximum(left, right, location)?)?
            }
            FloatExtremumForm::Native => block.append_operation(stable_hlo::minimum(left, right, location)?)?,
        };

        let mut result = result.result(0)?.as_ref();

        if form == FloatExtremumForm::Arithmetic {
            // The ordinary comparison treats the signed zeros as equal, so a tie between two zeros is resolved by
            // arithmetic that orders negative zero below positive zero. A value is a zero exactly when it equals its
            // own negation, and two equal values of which one is a zero are both zeros. Their sum is negative zero
            // only when both are, which is their maximum, and the negated difference `-((-left) - right)` is positive
            // zero only when both are, which is their minimum.
            let negated_left = block.append_operation(stable_hlo::negate(left, location)?)?;
            let negated_left = negated_left.result(0)?.as_ref();
            let equal = block.append_operation(stable_hlo::compare(
                left,
                right,
                stable_hlo::ComparisonDirection::Equal,
                stable_hlo::ComparisonType::Float,
                location,
            )?)?;
            let equal = equal.result(0)?.as_ref();
            let left_is_zero = block.append_operation(stable_hlo::compare(
                left,
                negated_left,
                stable_hlo::ComparisonDirection::Equal,
                stable_hlo::ComparisonType::Float,
                location,
            )?)?;
            let left_is_zero = left_is_zero.result(0)?.as_ref();
            let both_zero = block.append_operation(stable_hlo::and(equal, left_is_zero, location)?)?;
            let both_zero = both_zero.result(0)?.as_ref();
            let zero = if maximum {
                block.append_operation(stable_hlo::add(left, right, location)?)?
            } else {
                let difference = block.append_operation(stable_hlo::subtract(negated_left, right, location)?)?;
                let difference = difference.result(0)?.as_ref();
                block.append_operation(stable_hlo::negate(difference, location)?)?
            };
            let zero = zero.result(0)?.as_ref();
            let selected = block.append_operation(stable_hlo::select(both_zero, zero, result, location)?)?;
            result = selected.result(0)?.as_ref();
        }

        // Some XLA backends implement native min/max using instructions that drop NaNs or do not distinguish signed
        // zeros. StableHLO and JAX require IEEE maximum/minimum, so make both behaviors explicit. The form above
        // orders the signed zeros, and the selections below propagate a NaN of either input in every form.
        let left_is_nan = block.append_operation(stable_hlo::compare(
            left,
            left,
            stable_hlo::ComparisonDirection::NotEqual,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        let left_is_nan = left_is_nan.result(0)?.as_ref();
        let right_is_nan = block.append_operation(stable_hlo::compare(
            right,
            right,
            stable_hlo::ComparisonDirection::NotEqual,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        let right_is_nan = right_is_nan.result(0)?.as_ref();
        let right_or_result = block.append_operation(stable_hlo::select(right_is_nan, right, result, location)?)?;
        let right_or_result = right_or_result.result(0)?.as_ref();
        let result = block.append_operation(stable_hlo::select(left_is_nan, left, right_or_result, location)?)?;
        return Ok(result.result(0)?.as_ref());
    }

    let left_real = block.append_operation(stable_hlo::real(left, location)?)?;
    let left_real = left_real.result(0)?.as_ref();
    let right_real = block.append_operation(stable_hlo::real(right, location)?)?;
    let right_real = right_real.result(0)?.as_ref();
    let left_imaginary = block.append_operation(stable_hlo::imag(left, location)?)?;
    let left_imaginary = left_imaginary.result(0)?.as_ref();
    let right_imaginary = block.append_operation(stable_hlo::imag(right, location)?)?;
    let right_imaginary = right_imaginary.result(0)?.as_ref();
    let real_equal = block.append_operation(stable_hlo::compare(
        left_real,
        right_real,
        stable_hlo::ComparisonDirection::Equal,
        stable_hlo::ComparisonType::Float,
        location,
    )?)?;
    let real_equal = real_equal.result(0)?.as_ref();
    let direction =
        if maximum { stable_hlo::ComparisonDirection::GreaterThan } else { stable_hlo::ComparisonDirection::LessThan };
    let real_ordered = block.append_operation(stable_hlo::compare(
        left_real,
        right_real,
        direction,
        stable_hlo::ComparisonType::Float,
        location,
    )?)?;
    let real_ordered = real_ordered.result(0)?.as_ref();
    let imaginary_ordered = block.append_operation(stable_hlo::compare(
        left_imaginary,
        right_imaginary,
        direction,
        stable_hlo::ComparisonType::Float,
        location,
    )?)?;
    let imaginary_ordered = imaginary_ordered.result(0)?.as_ref();
    let ordered = block.append_operation(stable_hlo::select(real_equal, imaginary_ordered, real_ordered, location)?)?;
    let ordered = ordered.result(0)?.as_ref();
    let result = block.append_operation(stable_hlo::select(ordered, left, right, location)?)?;
    Ok(result.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Clamp, Device, DeviceMesh, LogicalMesh, Maximum, MeshAxis, MeshAxisType, Minimum, Placeholder, ProgramBuilder,
        ProgramError, ScanOptions, Shape, Sharding, Typed, UnreducedKind, ValueProjection, scan,
    };
    use ryft_mlir::{Context as MlirContext, Location};
    use ryft_pjrt::BufferType;

    use crate::lowering::tests::{MixedValue, dynamic_dimension, execute_mixed_program, test_vector_type};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{cpu_client, execution_client, replicated_array, values_to_bytes};
    use crate::{
        Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, Constant, FromPjrt, Operation, Session,
        compile,
    };

    use super::*;

    /// Uploads complex inputs whose lexicographic order is decided by the real components, by the imaginary
    /// components, by signed zeros that compare equal, and by NaN payloads in either component.
    fn complex_inputs(session: &Session, mesh: &DeviceMesh) -> ([Complex<f32>; 5], [Complex<f32>; 5], Array, Array) {
        let left = [
            Complex::new(1f32, 100.0),
            Complex::new(1.0, 2.0),
            Complex::new(-0.0, 0.0),
            Complex::new(f32::from_bits(0x7fc0_1234), 1.0),
            Complex::new(1.0, f32::from_bits(0x7fc0_5678)),
        ];
        let right = [
            Complex::new(2f32, 0.0),
            Complex::new(1.0, 3.0),
            Complex::new(0.0, -0.0),
            Complex::new(2.0, 3.0),
            Complex::new(1.0, 4.0),
        ];
        let left_array = replicated_array(session, mesh, DataType::C64, &[5], &values_to_bytes(&left));
        let right_array = replicated_array(session, mesh, DataType::C64, &[5], &values_to_bytes(&right));
        (left, right, left_array, right_array)
    }

    /// Uploads `f32` inputs whose order is decided by their values, by signed zeros that compare equal in both input
    /// orders and with equal signs, by a NaN payload in the left input, in the right input, and in both, and by equal
    /// infinities.
    fn real_inputs(session: &Session, mesh: &DeviceMesh) -> (Array, Array) {
        let left = [
            1f32,
            3.0,
            -0.0,
            0.0,
            -0.0,
            0.0,
            f32::from_bits(0x7fc0_1234),
            2.0,
            f32::from_bits(0x7fc0_1234),
            f32::NEG_INFINITY,
        ];
        let right = [
            2f32,
            1.0,
            0.0,
            -0.0,
            -0.0,
            0.0,
            7.0,
            f32::from_bits(0x7fc0_5678),
            f32::from_bits(0x7fc0_5678),
            f32::NEG_INFINITY,
        ];
        let left = replicated_array(session, mesh, DataType::F32, &[10], &values_to_bytes(&left));
        let right = replicated_array(session, mesh, DataType::F32, &[10], &values_to_bytes(&right));
        (left, right)
    }

    #[test]
    fn test_min_operation_lower() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Boolean minima are conjunctions.
        let booleans = replicated_array(&session, &mesh, DataType::Boolean, &[2], &[0, 1]);
        let truth = replicated_array(&session, &mesh, DataType::Boolean, &[], &[1]);
        assert_eq!(booleans.minimum(&truth)?.copy_to_host_bytes()?, values_to_bytes(&[false, true]));

        // Floating-point minima order negative zero below positive zero in both input orders, keep the sign of
        // equal zeros, and propagate a NaN of either input with its payload, preferring the left one.
        let (left, right) = real_inputs(&session, &mesh);
        assert_eq!(
            left.minimum(&right)?.copy_to_host_bytes()?,
            values_to_bytes(&[
                1f32,
                1.0,
                -0.0,
                -0.0,
                -0.0,
                0.0,
                f32::from_bits(0x7fc0_1234),
                f32::from_bits(0x7fc0_5678),
                f32::from_bits(0x7fc0_1234),
                f32::NEG_INFINITY,
            ]),
        );
        Ok(())
    }

    #[test]
    fn test_min_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complete inputs compare lexicographically, and ties and unordered comparisons select the right input.
        // Exact byte comparisons also check signed zeros and NaN payloads in both input orders.
        let (left, right, left_array, right_array) = complex_inputs(&session, &mesh);
        assert_eq!(
            left_array.minimum(&right_array)?.copy_to_host_bytes()?,
            values_to_bytes(&[left[0], left[1], right[2], right[3], right[4]]),
        );
        assert_eq!(
            right_array.minimum(&left_array)?.copy_to_host_bytes()?,
            values_to_bytes(&[left[0], left[1], left[2], left[3], left[4]]),
        );

        // A real rank-0 input broadcasts into a complex vector after promotion to complex double precision.
        let complex = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[2],
            &values_to_bytes(&[Complex::new(1f64, 2.0), Complex::new(3.0, 4.0)]),
        );
        let real = replicated_array(&session, &mesh, DataType::F64, &[], &values_to_bytes(&[2f64]));
        let output = complex.minimum(&real)?;
        assert_eq!(output.data_type(), DataType::C128);
        assert_eq!(output.shape().dimensions(), &[2]);
        assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&[Complex::new(1f64, 2.0), Complex::new(2.0, 0.0)]));
        Ok(())
    }

    #[test]
    fn test_min_operation_lower_one_bit() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A set bit is -1 for `I1` and +1 for `U1` and Boolean, which order it on opposite sides of zero.
        for (data_type, expected) in
            [(DataType::I1, [0, 1, 1, 1]), (DataType::U1, [0, 0, 0, 1]), (DataType::Boolean, [0, 0, 0, 1])]
        {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            assert_eq!(left.minimum(&right)?.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_max_operation_lower() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Boolean maxima are disjunctions.
        let booleans = replicated_array(&session, &mesh, DataType::Boolean, &[2], &[0, 1]);
        let truth = replicated_array(&session, &mesh, DataType::Boolean, &[], &[1]);
        assert_eq!(booleans.maximum(&truth)?.copy_to_host_bytes()?, values_to_bytes(&[true, true]));

        // Floating-point maxima order negative zero below positive zero in both input orders, keep the sign of
        // equal zeros, and propagate a NaN of either input with its payload, preferring the left one. Exact byte
        // comparisons check the signs of the zeros and the payloads.
        let (left, right) = real_inputs(&session, &mesh);
        assert_eq!(
            left.maximum(&right)?.copy_to_host_bytes()?,
            values_to_bytes(&[
                2f32,
                3.0,
                0.0,
                0.0,
                -0.0,
                0.0,
                f32::from_bits(0x7fc0_1234),
                f32::from_bits(0x7fc0_5678),
                f32::from_bits(0x7fc0_1234),
                f32::NEG_INFINITY,
            ]),
        );
        Ok(())
    }

    #[test]
    fn test_max_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complete inputs compare lexicographically, and ties and unordered comparisons select the right input.
        // Exact byte comparisons also check signed zeros and NaN payloads in both input orders.
        let (left, right, left_array, right_array) = complex_inputs(&session, &mesh);
        assert_eq!(
            left_array.maximum(&right_array)?.copy_to_host_bytes()?,
            values_to_bytes(&[right[0], right[1], right[2], right[3], right[4]]),
        );
        assert_eq!(
            right_array.maximum(&left_array)?.copy_to_host_bytes()?,
            values_to_bytes(&[right[0], right[1], left[2], left[3], left[4]]),
        );

        // A real rank-0 input broadcasts into a complex vector after promotion to complex double precision.
        let complex = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[2],
            &values_to_bytes(&[Complex::new(1f64, 2.0), Complex::new(3.0, 4.0)]),
        );
        let real = replicated_array(&session, &mesh, DataType::F64, &[], &values_to_bytes(&[2f64]));
        let output = complex.maximum(&real)?;
        assert_eq!(output.data_type(), DataType::C128);
        assert_eq!(output.shape().dimensions(), &[2]);
        assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&[Complex::new(2f64, 0.0), Complex::new(3.0, 4.0)]));
        Ok(())
    }

    #[test]
    fn test_max_operation_lower_one_bit() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A set bit is -1 for `I1` and +1 for `U1` and Boolean, which order it on opposite sides of zero.
        for (data_type, expected) in
            [(DataType::I1, [0, 0, 0, 1]), (DataType::U1, [0, 1, 1, 1]), (DataType::Boolean, [0, 1, 1, 1])]
        {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            assert_eq!(left.maximum(&right)?.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_clamp_operation_lower() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Floating-point values below, inside, and above the interval keep their exact bytes, NaN inputs propagate,
        // and crossed bounds produce the upper bound.
        let input =
            replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[-2.5f32, 0.5, 2.5, f32::NAN]));
        let lower = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[-1f32]));
        let upper = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[1f32]));
        assert_eq!(input.clamp(&lower, &upper)?.copy_to_host_bytes()?, values_to_bytes(&[-1f32, 0.5, 1.0, f32::NAN]));
        assert_eq!(input.clamp(&upper, &lower)?.copy_to_host_bytes()?, values_to_bytes(&[-1f32, -1.0, -1.0, f32::NAN]));

        // Array bounds apply elementwise.
        let bounds = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[0f32, 1.0, 2.0, 3.0]));
        assert_eq!(input.clamp(&lower, &bounds)?.copy_to_host_bytes()?, values_to_bytes(&[-1f32, 0.5, 2.0, f32::NAN]));
        Ok(())
    }

    #[test]
    fn test_clamp_operation_lower_nan_and_zero_bounds() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A NaN bound propagates like a NaN input, and a zero bound of the other sign orders against a zero input.
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[0.5f32, -0.0]));
        let lower = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[-1f32]));
        let upper = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[1f32]));
        let nan = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[f32::NAN]));
        let zero = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[0f32]));
        assert_eq!(input.clamp(&nan, &upper)?.copy_to_host_bytes()?, values_to_bytes(&[f32::NAN, f32::NAN]));
        assert_eq!(input.clamp(&lower, &nan)?.copy_to_host_bytes()?, values_to_bytes(&[f32::NAN, f32::NAN]));
        assert_eq!(input.clamp(&zero, &upper)?.copy_to_host_bytes()?, values_to_bytes(&[0.5f32, 0.0]));
        Ok(())
    }

    #[test]
    fn test_clamp_operation_lower_integers() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Signed inputs clamp against rank-0 bounds.
        let input = replicated_array(&session, &mesh, DataType::I32, &[3], &values_to_bytes(&[-5i32, 2, 9]));
        let lower = replicated_array(&session, &mesh, DataType::I32, &[], &values_to_bytes(&[0i32]));
        let upper = replicated_array(&session, &mesh, DataType::I32, &[], &values_to_bytes(&[5i32]));
        assert_eq!(input.clamp(&lower, &upper)?.copy_to_host()?.elements::<i32>()?, [0, 2, 5]);

        // The largest unsigned value has the encoding of a negative signed one and still clamps from above.
        let input = replicated_array(&session, &mesh, DataType::U32, &[2], &values_to_bytes(&[0u32, u32::MAX]));
        let lower = replicated_array(&session, &mesh, DataType::U32, &[], &values_to_bytes(&[1u32]));
        let upper = replicated_array(&session, &mesh, DataType::U32, &[], &values_to_bytes(&[2u32]));
        assert_eq!(input.clamp(&lower, &upper)?.copy_to_host()?.elements::<u32>()?, [1, 2]);

        // Boolean values order false below true.
        let input = replicated_array(&session, &mesh, DataType::Boolean, &[2], &[0, 1]);
        let falsehood = replicated_array(&session, &mesh, DataType::Boolean, &[], &[0]);
        let truth = replicated_array(&session, &mesh, DataType::Boolean, &[], &[1]);
        assert_eq!(input.clamp(&falsehood, &truth)?.copy_to_host_bytes()?, [0, 1]);
        assert_eq!(input.clamp(&truth, &truth)?.copy_to_host_bytes()?, [1, 1]);

        // A set signed bit is -1, so the interval from -1 to 0 keeps both values and the one from 0 to 0 raises -1.
        let input = replicated_array(&session, &mesh, DataType::I1, &[2], &[0, 1]);
        let negative = replicated_array(&session, &mesh, DataType::I1, &[], &[1]);
        let zero = replicated_array(&session, &mesh, DataType::I1, &[], &[0]);
        assert_eq!(input.clamp(&negative, &zero)?.copy_to_host_bytes()?, [0, 1]);
        assert_eq!(input.clamp(&zero, &zero)?.copy_to_host_bytes()?, [0, 0]);
        Ok(())
    }

    #[test]
    fn test_clamp_operation_lower_promotion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // All three inputs take part in promotion before selection, preserving integers that would round in `f32`.
        let input = replicated_array(&session, &mesh, DataType::I64, &[], &values_to_bytes(&[16777217i64]));
        let lower = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[0f32]));
        let upper = replicated_array(&session, &mesh, DataType::F64, &[], &values_to_bytes(&[2e7f64]));
        let output = input.clamp(&lower, &upper)?;
        assert_eq!(output.data_type(), DataType::F64);
        assert_eq!(output.copy_to_host()?.elements::<f64>()?, [16777217.0]);
        Ok(())
    }

    #[test]
    fn test_clamp_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complex inputs compose the lexicographic extrema, so the imaginary part decides between equal real parts.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[3],
            &values_to_bytes(&[Complex::new(1f32, -1.0), Complex::new(1.0, 1.0), Complex::new(1.0, 3.0)]),
        );
        let lower = replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(1f32, 0.0)]));
        let upper = replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(1f32, 2.0)]));
        assert_eq!(
            input.clamp(&lower, &upper)?.copy_to_host_bytes()?,
            values_to_bytes(&[Complex::new(1f32, 0.0), Complex::new(1.0, 1.0), Complex::new(1.0, 2.0)]),
        );
        Ok(())
    }

    #[test]
    fn test_clamp_operation_lower_dynamic_shape() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("size", Some(5))]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let lower = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let input = builder.add_input(input_type.into());
        let upper = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let clamped = builder.add_instruction(ClampOperation::new(), Vec::new(), vec![lower, input, upper], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![clamped], vec![Placeholder; 3], vec![Placeholder])?;

        // The rank-0 bounds broadcast to the three live elements of the allocation, whose last element is padding.
        let inputs = [
            MixedValue::Array(vec![-1.0], Vec::new()),
            MixedValue::Array(vec![-2.0, 0.5, 2.0, 0.0], vec![4]),
            MixedValue::Array(vec![1.0], Vec::new()),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[3], None)?,
            [MixedValue::Array(vec![-1.0, 0.5, 1.0], vec![3]), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_float_extremum_form_for_combiner() {
        // Only CUDA uses the native form. Elsewhere, and without a target, scalar combiner bodies use the total order
        // form.
        assert_eq!(FloatExtremumForm::for_combiner(Some("cuda")), FloatExtremumForm::Native);
        assert_eq!(FloatExtremumForm::for_combiner(Some("cpu")), FloatExtremumForm::TotalOrder);
        assert_eq!(FloatExtremumForm::for_combiner(None), FloatExtremumForm::TotalOrder);
    }

    #[test]
    fn test_float_extremum_form_for_elementwise() {
        // Only CUDA uses the native form. Elsewhere, and without a target, elementwise operations use the arithmetic
        // form, which supports bounded dynamic shapes.
        assert_eq!(FloatExtremumForm::for_elementwise(Some("cuda")), FloatExtremumForm::Native);
        assert_eq!(FloatExtremumForm::for_elementwise(Some("cpu")), FloatExtremumForm::Arithmetic);
        assert_eq!(FloatExtremumForm::for_elementwise(None), FloatExtremumForm::Arithmetic);
    }

    #[test]
    fn test_lower_binary_extremum() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A set signed one-bit input is -1 after promotion to a wider integer, on either side of the extremum.
        let bits = replicated_array(&session, &mesh, DataType::I1, &[2], &[1, 0]);
        let zero = replicated_array(&session, &mesh, DataType::I8, &[], &[0]);
        assert_eq!(bits.maximum(&zero)?.copy_to_host()?.elements::<i8>()?, [0, 0]);
        assert_eq!(zero.minimum(&bits)?.copy_to_host()?.elements::<i8>()?, [-1, 0]);

        // An integer rounds once to the promoted `BF16` type, where this one lies just above a rounding midpoint.
        let integer = (1u64 << 60) + (1u64 << 52) + 1;
        let integer = replicated_array(&session, &mesh, DataType::U64, &[1], &values_to_bytes(&[integer]));
        let smaller = replicated_array(&session, &mesh, DataType::BF16, &[1], &values_to_bytes(&[0x5d80u16]));
        assert_eq!(integer.maximum(&smaller)?.copy_to_host_bytes()?, values_to_bytes(&[0x5d81u16]));
        Ok(())
    }

    #[test]
    fn test_lower_binary_extremum_narrow_floats() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The six-bit formats evaluate in `F32` and order their values and signed zeros like the wider types. The
        // inputs are 0.5 and -0 against 1 and +0.
        let left = replicated_array(&session, &mesh, DataType::F6E2M3FN, &[2], &[0x04, 0x20]);
        let right = replicated_array(&session, &mesh, DataType::F6E2M3FN, &[2], &[0x08, 0x00]);
        assert_eq!(left.maximum(&right)?.copy_to_host_bytes()?, [0x08, 0x00]);
        assert_eq!(left.minimum(&right)?.copy_to_host_bytes()?, [0x04, 0x20]);
        assert_eq!(left.clamp(&left, &right)?.copy_to_host_bytes()?, [0x04, 0x20]);

        // The four-bit format orders signed zeros directly.
        let left = replicated_array(&session, &mesh, DataType::F4E2M1FN, &[2], &[0x01, 0x08]);
        let right = replicated_array(&session, &mesh, DataType::F4E2M1FN, &[2], &[0x02, 0x00]);
        assert_eq!(left.maximum(&right)?.copy_to_host_bytes()?, [0x02, 0x00]);
        assert_eq!(left.minimum(&right)?.copy_to_host_bytes()?, [0x01, 0x08]);

        // Encoding zero is the smallest finite value of the exponent-only format.
        let left = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[2], &[0, 128]);
        let right = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[2], &[127, 127]);
        assert_eq!(left.maximum(&right)?.copy_to_host_bytes()?, [127, 128]);
        assert_eq!(left.minimum(&right)?.copy_to_host_bytes()?, [0, 127]);
        Ok(())
    }

    #[test]
    fn test_lower_binary_extremum_dynamic_differentiation() -> Result<(), Error> {
        let client = execution_client();
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("size", Some(5))]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(input_type.clone().into());
        let right = builder.add_input(input_type.into());
        let minimum = builder.add_instruction(MinOperation::new(), Vec::new(), vec![left, right], None)?[0];
        let maximum = builder.add_instruction(MaxOperation::new(), Vec::new(), vec![left, right], None)?[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![minimum, maximum], vec![Placeholder; 2], vec![Placeholder; 2])?
            .jvp()?;

        // The fourth element is padding. Both selection and tie weights must preserve the runtime extent.
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[
                    MixedValue::Array(vec![1.0, 3.0, 2.0, 0.0], vec![4]),
                    MixedValue::Array(vec![2.0, 1.0, 2.0, 0.0], vec![4]),
                    MixedValue::Array(vec![2.0, 4.0, 6.0, 0.0], vec![4]),
                    MixedValue::Array(vec![8.0, 10.0, 12.0, 0.0], vec![4]),
                ],
                &[3, 3, 3, 3],
                None,
            )?,
            vec![
                MixedValue::Array(vec![1.0, 1.0, 2.0], vec![3]),
                MixedValue::Array(vec![2.0, 3.0, 2.0], vec![3]),
                MixedValue::Array(vec![2.0, 10.0, 9.0], vec![3]),
                MixedValue::Array(vec![8.0, 4.0, 9.0], vec![3]),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_binary_extremum_unreduced_values() -> Result<(), Error> {
        // Lowers the extremum of two vectors of type `type` for `mesh`.
        fn module(session: &Session, mesh: &DeviceMesh, maximum: bool, r#type: &ArrayType) -> Result<String, Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let left = builder.add_input(r#type.clone().into());
            let right = builder.add_input(r#type.clone().into());
            let output = if maximum {
                builder.add_instruction(MaxOperation::new(), Vec::new(), vec![left, right], None)?[0]
            } else {
                builder.add_instruction(MinOperation::new(), Vec::new(), vec![left, right], None)?[0]
            };
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))?;
            Ok(lowered.stable_hlo().to_string())
        }

        // Returns the extremum of `left` and `right` through the operation of the kind `kind`.
        fn extremum<V: Maximum + Minimum>(kind: UnreducedKind, left: &V, right: &V) -> Result<V, ProgramError> {
            if kind == UnreducedKind::Max { left.maximum(right) } else { left.minimum(right) }
        }

        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let pjrt_devices = client.addressable_devices()?;
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let devices = pjrt_devices.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices)?;
        let single_device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit)?])?,
            vec![mesh.devices()[0]],
        )?;
        let r#type = |kind: UnreducedKind| -> Result<ArrayType, Error> {
            let sharding = Sharding::replicated(logical_mesh.clone(), 1).with_unreduced_axes(["x"])?;
            let sharding = sharding.with_unreduced_kind(kind)?;
            Ok(ArrayType::new_static(DataType::F32, [10]).with_sharding(sharding)?)
        };

        // Each device holds the inputs of `real_inputs`, in both orders, so that executions check the signed zeros
        // and the NaN payloads of the extremum of every device against those of the same operation on values without
        // reduction state, at the top level of a compiled function, in the body of a `scan`, and in a called function.
        let (left, right) = real_inputs(&session, &single_device_mesh);
        let (left, right) = (left.copy_to_host_bytes()?, right.copy_to_host_bytes()?);
        let contributions = [[left.clone(), right.clone()], [right, left]];
        let mut outcomes = Vec::new();
        let mut expected_outcomes = Vec::new();
        for kind in [UnreducedKind::Max, UnreducedKind::Min] {
            let r#type = r#type(kind)?;
            let upload = |input: usize| -> Result<Array, Error> {
                let buffers = pjrt_devices
                    .iter()
                    .zip(&contributions)
                    .map(|(device, contributions)| {
                        let bytes = contributions[input].as_slice();
                        client.buffer(bytes, BufferType::F32, [10], None, device.clone(), None)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Array::from_addressable_buffers(&session, r#type.clone(), mesh.clone(), None, buffers)
            };
            let (left, right) = (upload(0)?, upload(1)?);
            let expected_shards = contributions
                .iter()
                .map(|[left, right]| {
                    let upload =
                        |bytes: &[u8]| replicated_array(&session, &single_device_mesh, DataType::F32, &[10], bytes);
                    extremum(kind, &upload(left), &upload(right))?.copy_to_host_bytes()
                })
                .collect::<Result<Vec<_>, Error>>()?;

            // The closures that `compile` traces return their output values, so their failures can only panic.
            let types = (r#type.clone(), r#type.clone());
            let top_level: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
                |(left, right): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    extremum(kind, &left, &right).unwrap()
                },
                types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let scanned: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
                |(left, right): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    let ((output, _), ()) = scan(
                        |_, (left, right), ()| {
                            let left = ValueProjection::<ArrayType>::into_projected(left)?;
                            let right = ValueProjection::<ArrayType>::into_projected(right)?;
                            Ok(((extremum(kind, &left, &right)?.into_value(), right.into_value()), ()))
                        },
                        (left.into_value(), right.into_value()),
                        (),
                        ScanOptions::new().with_iteration_count(1usize),
                    )
                    .unwrap();
                    ValueProjection::<ArrayType>::into_projected(output).unwrap()
                },
                types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let called: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
                |inputs| top_level.call(inputs).unwrap(),
                types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            for (context, function) in
                [("top level", &top_level), ("scan body", &scanned), ("called function", &called)]
            {
                let output = function.executable().execute(&session, (left.clone(), right.clone()))?;
                let shards =
                    output.shards().iter().map(|shard| shard.copy_to_host_bytes()).collect::<Result<Vec<_>, _>>()?;
                outcomes.push(format!("{kind}, {context}: {} {shards:?}", output.r#type()));
                expected_outcomes.push(format!("{kind}, {context}: {type} {expected_shards:?}"));
            }
        }
        assert_eq!(outcomes.join("\n"), expected_outcomes.join("\n"));

        // The intermediate values of an extremum of unreduced values are unreduced along the same axes, because each
        // device computes the extremum of its own contributions, which commutes with the reduction that completes them.
        // Without their constraints, Shardy rejects the comparisons, which drop the unreduced axes of their inputs.
        assert_eq!(
            module(&session, &mesh, true, &r#type(UnreducedKind::Max)?)?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}, %arg1: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}) -> (tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}) {
                    %0 = stablehlo.compare GT, %arg0, %arg1, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xi1>
                    %2 = stablehlo.select %1, %arg0, %arg1 : tensor<10xi1>, tensor<10xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xf32>
                    %4 = stablehlo.negate %arg0 : tensor<10xf32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xf32>
                    %6 = stablehlo.compare EQ, %arg0, %arg1, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %7 = sdy.sharding_constraint %6 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xi1>
                    %8 = stablehlo.compare EQ, %arg0, %5, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %9 = sdy.sharding_constraint %8 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xi1>
                    %10 = stablehlo.and %7, %9 : tensor<10xi1>
                    %11 = sdy.sharding_constraint %10 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xi1>
                    %12 = stablehlo.add %arg0, %arg1 : tensor<10xf32>
                    %13 = sdy.sharding_constraint %12 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xf32>
                    %14 = stablehlo.select %11, %13, %3 : tensor<10xi1>, tensor<10xf32>
                    %15 = sdy.sharding_constraint %14 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xf32>
                    %16 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %17 = sdy.sharding_constraint %16 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xi1>
                    %18 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %19 = sdy.sharding_constraint %18 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xi1>
                    %20 = stablehlo.select %19, %arg1, %15 : tensor<10xi1>, tensor<10xf32>
                    %21 = sdy.sharding_constraint %20 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xf32>
                    %22 = stablehlo.select %17, %arg0, %21 : tensor<10xi1>, tensor<10xf32>
                    %23 = sdy.sharding_constraint %22 <@mesh, [{}], unreduced=max{"x"}> : tensor<10xf32>
                    return %23 : tensor<10xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            module(&session, &mesh, false, &r#type(UnreducedKind::Min)?)?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=min{"x"}>}, %arg1: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=min{"x"}>}) -> (tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=min{"x"}>}) {
                    %0 = stablehlo.compare LT, %arg0, %arg1, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xi1>
                    %2 = stablehlo.select %1, %arg0, %arg1 : tensor<10xi1>, tensor<10xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    %4 = stablehlo.negate %arg0 : tensor<10xf32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    %6 = stablehlo.compare EQ, %arg0, %arg1, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %7 = sdy.sharding_constraint %6 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xi1>
                    %8 = stablehlo.compare EQ, %arg0, %5, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %9 = sdy.sharding_constraint %8 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xi1>
                    %10 = stablehlo.and %7, %9 : tensor<10xi1>
                    %11 = sdy.sharding_constraint %10 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xi1>
                    %12 = stablehlo.subtract %5, %arg1 : tensor<10xf32>
                    %13 = sdy.sharding_constraint %12 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    %14 = stablehlo.negate %13 : tensor<10xf32>
                    %15 = sdy.sharding_constraint %14 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    %16 = stablehlo.select %11, %15, %3 : tensor<10xi1>, tensor<10xf32>
                    %17 = sdy.sharding_constraint %16 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    %18 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %19 = sdy.sharding_constraint %18 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xi1>
                    %20 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<10xf32>, tensor<10xf32>) -> tensor<10xi1>
                    %21 = sdy.sharding_constraint %20 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xi1>
                    %22 = stablehlo.select %21, %arg1, %17 : tensor<10xi1>, tensor<10xf32>
                    %23 = sdy.sharding_constraint %22 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    %24 = stablehlo.select %19, %arg0, %23 : tensor<10xi1>, tensor<10xf32>
                    %25 = sdy.sharding_constraint %24 <@mesh, [{}], unreduced=min{"x"}> : tensor<10xf32>
                    return %25 : tensor<10xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_elementwise_extremum_exponent_only() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Select the smallest value from either side, keep equal inputs and propagate a NaN from either side.
        let left = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[6], &[0, 1, 0, 254, 255, 0]);
        let right = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[6], &[1, 0, 0, 254, 0, 255]);
        assert_eq!(left.minimum(&right)?.copy_to_host_bytes()?, [0, 0, 0, 254, 255, 255]);
        assert_eq!(left.maximum(&right)?.copy_to_host_bytes()?, [1, 1, 0, 254, 255, 255]);

        // A scalar input clamps to the upper bound when the bounds cross. NaNs in either bound survive both steps.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[], &[0]);
        assert_eq!(input.clamp(&left, &right)?.copy_to_host_bytes()?, [0, 0, 0, 254, 255, 255]);
        Ok(())
    }

    #[test]
    fn test_lower_extremum() -> Result<(), Error> {
        // The total order form selects by one total order comparison and then propagates a NaN of either input.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor = test_vector_type(2).lower(&context, location)?;
        let block = context.block(&[(tensor, location), (tensor, location)]);
        let mut block_ref = block.as_ref();
        let left = block.argument(0)?.as_ref();
        let right = block.argument(1)?.as_ref();
        let form = FloatExtremumForm::TotalOrder;
        lower_extremum(true, DataType::F32, left, right, form, &mut block_ref, location.as_ref())?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%0 = stablehlo.compare GT, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, TOTALORDER : \
                 (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<2xi1>, tensor<2xf32>",
                "%0 = stablehlo.compare NE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.compare NE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<2xi1>, tensor<2xf32>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<2xi1>, tensor<2xf32>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_extremum_native() -> Result<(), Error> {
        // The native form uses the StableHLO extremum and still propagates a NaN of either input explicitly.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor = test_vector_type(2).lower(&context, location)?;
        let block = context.block(&[(tensor, location), (tensor, location)]);
        let mut block_ref = block.as_ref();
        let left = block.argument(0)?.as_ref();
        let right = block.argument(1)?.as_ref();
        let form = FloatExtremumForm::Native;
        lower_extremum(false, DataType::F32, left, right, form, &mut block_ref, location.as_ref())?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%0 = stablehlo.minimum <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<2xf32>",
                "%0 = stablehlo.compare NE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.compare NE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<2xi1>, tensor<2xf32>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<2xi1>, tensor<2xf32>",
            ],
        );
        Ok(())
    }
}
