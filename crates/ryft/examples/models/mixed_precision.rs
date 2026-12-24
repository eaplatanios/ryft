//! Trace the down projection of a feed-forward layer with a custom reverse rule. The projection and the gradient
//! passed to preceding layers use `BF16` operands. The weight gradient uses `FP8` operands and returns an `F32`
//! array for the optimizer. This keeps rounding in that product from changing earlier gradients in the same
//! backward pass. It can still change later optimizer steps. Check the loss over training before adopting the rule.
//!
//! Run the example on the host. Tracing uses only shapes and data types. Look for two `BF16` products followed by
//! the conversions to `f8e4m3fn` and a third product with `F32` accumulation.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --features xla --example models_mixed_precision
//! ```

use std::error::Error;

use ryft::xla::{ArrayTracer, trace_with_context};
use ryft::{
    ArrayMemberType, ArrayOperations, ArrayType, ConvertElementType, DataType, Div, Dot, DotDimensionNumbers, Mul,
    ProgramError, composite, differentiate_in_parent_at,
};

fn main() -> Result<(), Box<dyn Error>> {
    // Save the same operands for the reverse rule that the forward product sees.
    let forward = |(input, weights): (ArrayTracer, ArrayTracer)| {
        let axes = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
        let weights = weights.convert_element_type(DataType::BF16)?;
        let output = input.dot(&weights, &axes)?;
        Ok((output, (input, weights)))
    };
    let projection = composite(move |inputs| Ok(forward(inputs)?.0)).with_vjp(
        forward,
        |(input, weights), cotangent: ArrayTracer| {
            Ok((cotangent.dot(&weights, &DotDimensionNumbers::matmul())?, weight_gradient(&input, &cotangent)?))
        },
    );

    // Each token occupies one row of the input. Each output feature occupies one row of the weight matrix.
    let input = ArrayType::new_static(DataType::BF16, [60_032, 21_504]);
    let weights = ArrayType::new_static(DataType::F32, [5_376, 21_504]);
    let cotangent = ArrayType::new_static(DataType::BF16, [60_032, 5_376]);
    let program = trace_with_context(
        |_, (input, weights, cotangent)| {
            let (output, pullback) =
                differentiate_in_parent_at((input, weights)).vjp(|operands| projection.call(operands))?;
            Ok((output, pullback.apply_materialized(cotangent)?))
        },
        (input, weights, cotangent),
    )?;
    println!("{}", program.into_flat_program());
    Ok(())
}

/// Scale each feature independently across tokens. Limit the gain for zero and very small columns so that both
/// the gain and its reciprocal stay finite.
fn encode<V: ArrayOperations>(input: &V) -> Result<(V, V), ProgramError> {
    let input = input.convert_element_type(DataType::F32)?;
    let maximum = input.abs()?.reduce_max(&[0])?;
    let maximum = maximum.maximum(&maximum.fill_like(2.0f32.powi(-100))?)?;
    let gain = Div::div(&maximum.fill_like(256.0f32)?, &maximum)?;

    // Keep only the exponent of each positive gain. Rounding down to a power of two keeps the largest magnitude
    // at or below 256 and lets us undo the scaling without rounding the significand again.
    let gain = gain
        .bitcast_element_type(DataType::U32)?
        .and(&gain.fill_like(f32::INFINITY)?.bitcast_element_type(DataType::U32)?)?
        .bitcast_element_type(DataType::F32)?;
    let encoded = Mul::mul(&input, &gain)?.convert_element_type(DataType::F8E4M3FN)?;
    Ok((encoded, gain))
}

/// Contract over tokens, leaving one scale per axis of the weight gradient.
fn weight_gradient<V: ArrayOperations>(input: &V, cotangent: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    // Exclude rows with zero cotangent from the gains. A large activation on a padding row could otherwise
    // round away a contribution from another row.
    let peak = cotangent.abs()?.reduce_max(&[1])?;
    let inactive = peak.equal(&peak.zero_like()?)?.expand_dimensions(1usize)?;
    let input = inactive.select(&input.zero_like()?, input)?;

    let (left, row_gains) = encode(cotangent)?;
    let (right, column_gains) = encode(&input)?;
    let axes = DotDimensionNumbers::new(vec![0], vec![0], vec![], vec![]);
    let product = left.dot_with_accumulation_type(&right, &axes, DataType::F32)?;

    // Undo the larger gain first. Dividing by a small gain first can overflow even when the result is finite.
    let row_gains = row_gains.expand_dimensions(1usize)?;
    let product = Div::div(&product, &row_gains.maximum(&column_gains)?)?;
    Div::div(&product, &row_gains.minimum(&column_gains)?)
}

#[cfg(test)]
mod tests {
    use ryft::Array;

    use super::*;

    #[test]
    fn test_weight_gradient() -> Result<(), ProgramError> {
        // The first input rounds to one in `E4M3`. The last row has no cotangent and must not affect the gain.
        let small = 2.0f32.powi(-24);
        let input = Array::matrix(3, 3, vec![1.0625, small, 0.0, 0.5, -small, 0.0, 0.0, 1.0, 0.0])?
            .convert_element_type(DataType::BF16)?;
        let cotangent =
            Array::matrix(3, 2, vec![2.0, small, -1.0, small, 0.0, 0.0])?.convert_element_type(DataType::BF16)?;
        let gradient = weight_gradient(&input, &cotangent)?;
        let expected = [1.5, 3.0 * small, 0.0, 1.5 * small, 0.0, 0.0];
        assert_eq!(gradient.elements::<f32>()?, expected);

        // The unscaled product fits in `F32`, but undoing the cotangent gain first would overflow.
        let input = Array::matrix(1, 1, vec![2.0f32.powi(-100)])?.convert_element_type(DataType::BF16)?;
        let cotangent = Array::matrix(1, 1, vec![2.0f32.powi(120)])?.convert_element_type(DataType::BF16)?;
        assert_eq!(weight_gradient(&input, &cotangent)?.elements::<f32>()?, [2.0f32.powi(20)]);
        Ok(())
    }
}
