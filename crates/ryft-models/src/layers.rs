//! Numerical building blocks that model definitions share.
//!
//! The functions of this module are written once over the [`ArrayOperations`] capability bundle of `ryft-core`, so they
//! run eagerly on host arrays, under the program transformations of `ryft-core` (e.g., reverse mode differentiation),
//! and inside programs that a backend compiles. They hold no parameters themselves. A model passes its parameters in,
//! which keeps the ownership of every parameter with the parameterized structure of the model.
//!
//! Precision is explicit throughout. Every function states the data type that it computes in and the data type of its
//! result, because the models built from these functions pin where values are rounded to a narrower type.

use ryft_core::{
    Add, ArrayMemberType, ArrayOperations, BlockScaledDotResiduals, DataType, Div, Domain, DomainTracer,
    DotDimensionNumbers, Maximum, Mul, ProgramError, ReductionKind, Sub, SymbolicZeroVjp,
};

// TODO(eaplatanios): Review this module.

/// Maximum number of queries in one image attention score matrix.
const IMAGE_QUERY_BLOCK_SIZE: usize = 256;

/// Returns the extents of the dimensions of `value`, which must have a static shape.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `value` is not an array or if one of its extents is not statically known.
pub fn static_shape<V: ArrayOperations>(value: &V) -> Result<Vec<usize>, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let r#type = value.r#type();
    let array_type = r#type.as_array_type()?;
    array_type.static_dimensions().ok_or_else(|| ProgramError::InvalidArgument {
        message: format!("expected a value with a static shape but got one of type `{array_type}`"),
    })
}

/// Multiplies every element of `value` by the constant `factor`, keeping the data type of `value`.
pub fn scale<V: ArrayOperations>(value: &V, factor: f64) -> Result<V, ProgramError> {
    Mul::mul(value, &value.fill_like(factor)?)
}

/// Applies the projection `weight` to the trailing axis of `input` (i.e., computes `input · weightᵀ`), with both
/// operands converted to `compute_type` and the result accumulated at `accumulation_type`.
///
/// # Parameters
///
///   - `input`: Array of shape `[..., input_size]`.
///   - `weight`: Array of shape `[output_size, input_size]`.
///   - `compute_type`: Data type that both operands are converted to before the contraction.
///   - `accumulation_type`: Data type of the accumulator and of the result, which has shape `[..., output_size]`.
pub fn linear<V: ArrayOperations>(
    input: &V,
    weight: &V,
    compute_type: DataType,
    accumulation_type: DataType,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let rank = input.r#type().as_array_type()?.rank();
    if rank == 0 || weight.r#type().as_array_type()?.rank() != 2 {
        return Err(ProgramError::InvalidArgument {
            message: "a linear projection requires a trailing input dimension and a weight matrix".to_string(),
        });
    }
    let dimensions = DotDimensionNumbers::new(vec![rank - 1], vec![1], Vec::new(), Vec::new());
    input.convert_element_type(compute_type)?.dot_with_accumulation_type(
        &weight.convert_element_type(compute_type)?,
        &dimensions,
        accumulation_type,
    )
}

/// Returns the [`linear`] projection of `input` by `weight`, accumulated in `F32` and rounded to `compute_type`.
pub(crate) fn project<V: ArrayOperations>(input: &V, weight: &V, compute_type: DataType) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    linear(input, weight, compute_type, DataType::F32)?.convert_element_type(compute_type)
}

/// Tracers of the inputs of a block-scaled projection, namely the activations, the weights, and the optional global
/// scales and random generator state of [`ryft_core::BlockScaledDot::call`].
pub(crate) type ProjectionInputs<C> = (DomainTracer<C>, DomainTracer<C>, [Vec<DomainTracer<C>>; 4]);

/// Differentiation rule of a block-scaled projection. Its residuals include the forward values and scales.
pub(crate) type ProjectionVjp<C> = SymbolicZeroVjp<
    <C as Domain>::Constant,
    <C as Domain>::Operation,
    ProjectionInputs<C>,
    DomainTracer<C>,
    BlockScaledDotResiduals<DomainTracer<C>>,
>;

/// Normalizes the trailing axis of `input` by its root mean square, computing in `f32` and returning an `f32` array.
/// For an input `x` with `n` trailing elements, the result is `x / sqrt(mean(x²) + epsilon)`, multiplied elementwise by
/// `weight` when one is provided.
///
/// # Parameters
///
///   - `input`: Array of shape `[..., n]` with any real floating-point data type.
///   - `weight`: Optional gain of shape `[n]`, which is converted to `f32`.
///   - `epsilon`: Stabilizer that is added to the mean of the squares.
pub fn rms_norm<V: ArrayOperations>(input: &V, weight: Option<&V>, epsilon: f64) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let input = input.convert_element_type(DataType::F32)?;
    let mut shape = static_shape(&input)?;
    let axis = vector_axis(&shape)?;
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(ProgramError::InvalidArgument {
            message: "normalization epsilon must be finite and non-negative".to_string(),
        });
    }
    if let Some(weight) = weight
        && static_shape(weight)? != [shape[axis]]
    {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected normalization gain of shape `[{}]`", shape[axis]),
        });
    }

    shape[axis] = 1;
    let mean_square = Mul::mul(&input, &input)?.reduce_mean(&[axis])?.reshape(shape)?;
    let normalized = Mul::mul(&input, &Add::add(&mean_square, &mean_square.fill_like(epsilon)?)?.rsqrt()?)?;
    match weight {
        Some(weight) => Mul::mul(&normalized, &weight.convert_element_type(DataType::F32)?),
        None => Ok(normalized),
    }
}

/// Centers each vector on its trailing axis before normalizing it by its root mean square. Applies a gain and bias of
/// shape `[width]` and returns the result in `f32`. A positive `epsilon` stabilizes constant vectors.
pub fn layer_norm<V: ArrayOperations>(input: &V, weight: &V, bias: &V, epsilon: f64) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let input = input.convert_element_type(DataType::F32)?;
    let mut shape = static_shape(&input)?;
    let axis = vector_axis(&shape)?;
    if static_shape(bias)? != [shape[axis]] {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected layer normalization bias of shape `[{}]`", shape[axis]),
        });
    }

    shape[axis] = 1;
    let mean = input.reduce_mean(&[axis])?.reshape(shape)?;
    let normalized = rms_norm(&Sub::sub(&input, &mean)?, Some(weight), epsilon)?;
    Add::add(&normalized, &bias.convert_element_type(DataType::F32)?)
}

/// Applies the Gaussian error linear unit at the input precision. With `approximate` enabled, uses the cubic
/// approximation based on the hyperbolic tangent. Otherwise evaluates the normal cumulative distribution via `erf`.
pub fn gelu<V: ArrayOperations>(input: &V, approximate: bool) -> Result<V, ProgramError> {
    let factor = if approximate {
        let cube = Mul::mul(&Mul::mul(input, input)?, input)?;
        scale(&Add::add(input, &scale(&cube, 0.044715)?)?, std::f64::consts::FRAC_2_PI.sqrt())?.tanh()?
    } else {
        scale(input, std::f64::consts::FRAC_1_SQRT_2)?.erf()?
    };
    Mul::mul(&scale(input, 0.5)?, &Add::add(&factor, &factor.fill_like(1f32)?)?)
}

/// Applies the sigmoid linear unit `x · logistic(x)`, computing in `f32` and returning an `f32` array.
pub fn silu<V: ArrayOperations>(input: &V) -> Result<V, ProgramError> {
    let input = input.convert_element_type(DataType::F32)?;
    Mul::mul(&input, &input.logistic()?)
}

/// Soft caps `input` to the interval `[-cap, cap]` by computing `cap · tanh(input / cap)` at the data type of `input`.
/// The function is close to the identity for magnitudes well below `cap`.
pub fn softcap<V: ArrayOperations>(input: &V, cap: f64) -> Result<V, ProgramError> {
    if !cap.is_finite() || cap <= 0.0 {
        return Err(ProgramError::InvalidArgument { message: "soft cap must be finite and positive".to_string() });
    }
    scale(&scale(input, 1.0 / cap)?.tanh()?, cap)
}

/// Shortens the vectors along the trailing axis of `input` whose L2 length exceeds `threshold` to that length,
/// computing in `f32` and returning an `f32` array. A vector `x` becomes `x / max((‖x‖ + 1e-6) / threshold, 1)`, so
/// vectors within the threshold are unchanged. When `gain` is provided, `x` is first multiplied elementwise by it. A
/// zero vector stays zero and receives a zero gradient through its length, whose derivative is otherwise undefined
/// there, so padding positions do not turn gradients into NaN values.
///
/// # Parameters
///
///   - `input`: Array of shape `[..., n]` with any real floating-point data type.
///   - `gain`: Optional array that broadcasts against `input` and is converted to `f32`.
///   - `threshold`: Largest L2 length of the resulting vectors.
pub fn clip_norm<V: ArrayOperations>(input: &V, gain: Option<&V>, threshold: f64) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let input = input.convert_element_type(DataType::F32)?;
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(ProgramError::InvalidArgument {
            message: "clipping threshold must be finite and positive".to_string(),
        });
    }

    // A gain could broadcast a rank-0 input into vectors, so check the input before applying it.
    vector_axis(&static_shape(&input)?)?;
    let input = match gain {
        Some(gain) => Mul::mul(&input, &gain.convert_element_type(DataType::F32)?)?,
        None => input,
    };
    let mut shape = static_shape(&input)?;
    let axis = vector_axis(&shape)?;
    shape[axis] = 1;

    // The square root has an infinite derivative at zero, which would multiply the zero cotangent of a zero vector into
    // a NaN value. Selecting a positive placeholder before the square root keeps both the value and the gradient of
    // that case at zero.
    let squares = Mul::mul(&input, &input)?.reduce(&[axis], ReductionKind::Sum)?.reshape(shape)?;
    let positive = squares.greater_than(&squares.zero_like()?)?;
    let norm =
        positive.select(&positive.select(&squares, &squares.fill_like(1.0f64)?)?.sqrt()?, &squares.zero_like()?)?;
    let denominator = scale(&Add::add(&norm, &norm.fill_like(1e-6f64)?)?, 1.0 / threshold)?;
    Div::div(&input, &Maximum::maximum(&denominator, &denominator.fill_like(1.0f64)?)?)
}

/// Reads a learned mixture of `sources`, which is how layers of a model with attention residuals read the states of
/// earlier blocks. Every source is first normalized by its root mean square over the trailing axis (without a gain).
/// The weight of a source is the softmax over sources of `⟨normalized source, query⟩ / sqrt(n)`, computed separately
/// for every leading position, where `n` is the trailing extent. The result is the weighted sum of the normalized
/// sources. The computation runs in `f32` and returns an `f32` array.
///
/// # Parameters
///
///   - `sources`: Arrays of one shared shape `[..., n]` with any real floating-point data types. At least one source
///     is required.
///   - `query`: Array of shape `[n]`, which is converted to `f32`.
///   - `epsilon`: Stabilizer of the root mean square normalization of the sources.
pub fn residual_read<V: ArrayOperations>(sources: &[&V], query: &V, epsilon: f64) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let keys = sources.iter().map(|source| rms_norm(*source, None, epsilon)).collect::<Result<Vec<_>, _>>()?;
    residual_mixture(&keys, query)
}

/// Reads a mixture of precomputed normalized keys, which also serve as the mixed values.
pub(crate) fn residual_mixture<V: ArrayOperations>(keys: &[V], query: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let Some(first) = keys.first() else {
        return Err(ProgramError::InvalidArgument { message: "a residual read needs at least one source".to_string() });
    };
    let shape = static_shape(first)?;
    let axis = vector_axis(&shape)?;
    let size = shape[axis];
    if static_shape(query)? != [size] {
        return Err(ProgramError::InvalidArgument { message: format!("expected residual query of shape `[{size}]`") });
    }
    for key in &keys[1..] {
        if static_shape(key)? != shape {
            return Err(ProgramError::InvalidArgument {
                message: "residual sources must have identical shapes".to_string(),
            });
        }
    }

    let mut logit_shape = shape.clone();
    logit_shape[axis] = 1;

    let query = query.convert_element_type(DataType::F32)?;
    let logits = keys
        .iter()
        .map(|key| {
            let logits = Mul::mul(key, &query)?.reduce(&[axis], ReductionKind::Sum)?.reshape(logit_shape.clone())?;
            scale(&logits, 1.0 / (size as f64).sqrt())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let weights = V::concatenate(logits.iter(), axis)?.softmax(axis as i64)?;

    let mut output = None;
    for (index, key) in keys.iter().enumerate() {
        let term = Mul::mul(key, &weights.slice_axis(axis, index, index + 1, 1)?)?;
        output = Some(match output {
            Some(output) => Add::add(&output, &term)?,
            None => term,
        });
    }
    Ok(output.unwrap())
}

/// Delays `input` by `lag` positions along axis 1, which is the sequence axis of arrays of shape
/// `[batch, sequence, ...]`. Position `t` of the result holds position `t − lag` of `input`, and the first `lag`
/// positions hold zeros, so a sum of delayed copies is a causal convolution. A lag of at least the sequence length
/// gives an array of zeros.
pub fn delay<V: ArrayOperations>(input: &V, lag: usize) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(input)?;
    let Some(&length) = shape.get(1) else {
        return Err(ProgramError::InvalidArgument {
            message: "a delay requires a sequence axis at index 1".to_string(),
        });
    };
    if lag == 0 {
        return Ok(input.clone());
    }
    if lag >= length {
        return input.zero_like();
    }
    let zeros = input.slice_axis(1, 0, lag, 1)?.zero_like()?;
    zeros.concatenate_with([&input.slice_axis(1, 0, length - lag, 1)?], 1)
}

/// Returns the cosines and sines of rotary phases, each of shape `[batch, length, 1, half]` in `compute_type`, for the
/// `i32` `positions` of shape `[batch, length]`. The phases are computed in `F32`. Pair `i` rotates with frequency
/// `base^(-i / half)` if `i < active` and with frequency zero otherwise, which leaves the remaining pairs unchanged.
pub(crate) fn rotary_phases<V: ArrayOperations>(
    positions: &V,
    half: usize,
    active: usize,
    base: f64,
    compute_type: DataType,
) -> Result<(V, V), ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(positions)?;
    let indices = positions
        .slice_axis(0, 0, 1, 1)?
        .slice_axis(1, 0, 1, 1)?
        .reshape([1])?
        .broadcast_to([half])?
        .iota_like(0, DataType::F32)?;
    let base = indices.fill_like(base)?;
    let frequency = Div::div(&indices.one_like()?, &base.pow(&scale(&indices, 1.0 / half as f64)?)?)?;
    let frequency =
        indices.less_than(&indices.fill_like(active as f32)?)?.select(&frequency, &frequency.zero_like()?)?;
    let angles =
        Mul::mul(&positions.convert_element_type(DataType::F32)?.reshape([shape[0], shape[1], 1, 1])?, &frequency)?;
    let cosine = angles.cos()?.convert_element_type(compute_type)?;
    let sine = angles.sin()?.convert_element_type(compute_type)?;
    Ok((cosine, sine))
}

/// Rotates pairs of coordinates drawn from opposite halves of each head of `input`, of shape
/// `[batch, length, heads, 2 · half]`, by the phases that [`rotary_phases`] returns. With first half `x` and second
/// half `y`, the result is the concatenation of `x · cosine - y · sine` and `y · cosine + x · sine`. `input` must have
/// the data type of `cosine` and `sine`, which is also the data type of the result.
pub(crate) fn rotate_halves<V: ArrayOperations>(input: &V, cosine: &V, sine: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let half = static_shape(cosine)?[3];
    let first = input.slice_axis(3, 0, half, 1)?;
    let second = input.slice_axis(3, half, half * 2, 1)?;
    let left = Sub::sub(&Mul::mul(&first, cosine)?, &Mul::mul(&second, sine)?)?;
    let right = Add::add(&Mul::mul(&second, cosine)?, &Mul::mul(&first, sine)?)?;
    left.concatenate_with([&right], 3)
}

/// Computes full image attention on arrays of shape `[tokens, heads, channels]`. Each block of queries sees every key.
/// The scores are rounded to `compute_type` and multiplied by `factor`, and the probabilities are computed in `f32` and
/// rounded to `compute_type`. The contractions keep the input data types, so a model can contract in `f32` while
/// rounding scores to a narrower compute type.
pub(crate) fn image_attention<V: ArrayOperations>(
    query: &V,
    key: &V,
    value: &V,
    compute_type: DataType,
    factor: f64,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(query)?;
    let [length, _, _] = shape[..] else {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected image queries of shape `[tokens, heads, channels]` but got `{shape:?}`"),
        });
    };

    // Bound the size of each score matrix without splitting the softmax reduction across blocks.
    let value_type = value.r#type().as_array_type()?.data_type();
    let mut outputs = Vec::new();
    for start in (0..length).step_by(IMAGE_QUERY_BLOCK_SIZE) {
        let queries = query.slice_axis(0, start, (start + IMAGE_QUERY_BLOCK_SIZE).min(length), 1)?;
        let scores = V::einsum("thd,shd->hts", [&queries, key])?.convert_element_type(compute_type)?;
        let scores = if factor == 1.0 { scores } else { scale(&scores, factor)? };
        let weights = scores
            .convert_element_type(DataType::F32)?
            .softmax(2)?
            .convert_element_type(compute_type)?
            .convert_element_type(value_type)?;
        outputs.push(V::einsum("hts,shd->thd", [&weights, value])?);
    }
    V::concatenate(outputs.iter(), 0)
}

/// Identifies the final axis when each leading position holds a non-empty vector.
fn vector_axis(shape: &[usize]) -> Result<usize, ProgramError> {
    if shape.last().is_none_or(|&size| size == 0) {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected a non-empty trailing dimension but got shape `{shape:?}`"),
        });
    }
    Ok(shape.len() - 1)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, ConvertElementType, Reduce, Typed, bf16, differentiate_at};

    use super::*;

    /// Returns an `f32` array of the provided shape.
    fn array(shape: &[usize], elements: &[f32]) -> Array {
        Array::from_elements(ArrayType::new_static(DataType::F32, shape.to_vec()), elements).unwrap()
    }

    /// Asserts that the `f32` elements of `actual` are close to `expected` as [`crate::tests::assert_close`] defines.
    fn assert_close(actual: &Array, expected: &[f32], tolerance: f32) {
        crate::tests::assert_close(&actual.elements::<f32>().unwrap(), expected, tolerance);
    }

    #[test]
    fn test_static_shape() {
        assert_eq!(static_shape(&array(&[2, 3], &[0.0; 6])), Ok(vec![2, 3]));
        assert_eq!(static_shape(&Array::scalar(1.0f32).unwrap()), Ok(Vec::new()));
    }

    #[test]
    fn test_scale() {
        assert_eq!(scale(&array(&[2], &[1.0, -3.0]), 0.5), Ok(array(&[2], &[0.5, -1.5])));
    }

    #[test]
    fn test_linear() {
        // The weight has shape `[output_size, input_size]`, so each output is the dot product with one weight row.
        let input = array(&[1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let weight = array(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            linear(&input, &weight, DataType::F32, DataType::F32),
            Ok(array(&[1, 2, 3], &[1.0, 2.0, 3.0, 3.0, 4.0, 7.0])),
        );

        // Operands are rounded to the compute type before the contraction, and the result has the accumulation type.
        let input = array(&[1, 1], &[1.0 + 1.0 / 1024.0]);
        let weight = array(&[1, 1], &[3.0]);
        let output = linear(&input, &weight, DataType::BF16, DataType::F32).unwrap();
        assert_eq!(output, array(&[1, 1], &[3.0]));
        let output = linear(&input, &weight, DataType::BF16, DataType::BF16).unwrap();
        assert_eq!(output.elements::<bf16>().unwrap(), vec![bf16::from_f32(3.0)]);

        // A rank-0 input has no axis to contract.
        assert!(matches!(
            linear(&Array::scalar(1f32).unwrap(), &weight, DataType::F32, DataType::F32),
            Err(ProgramError::InvalidArgument { message })
                if message == "a linear projection requires a trailing input dimension and a weight matrix",
        ));
    }

    #[test]
    fn test_project() {
        // The sum is exact in `f32` and representable in `bf16`. Rounding each partial sum of `256 + 1 + 1` to `bf16`
        // would instead give `256` twice.
        let input = array(&[1, 3], &[256.0, 1.0, 1.0]);
        let weight = array(&[1, 3], &[1.0, 1.0, 1.0]);
        let output = project(&input, &weight, DataType::BF16).unwrap();
        assert_eq!(output.elements::<bf16>().unwrap(), vec![bf16::from_f32(258.0)]);
    }

    #[test]
    fn test_rms_norm() {
        // The root mean square of `[3, 4]` is `sqrt(12.5)`.
        let input = array(&[1, 2], &[3.0, 4.0]);
        let root_mean_square = 12.5f32.sqrt();
        assert_close(&rms_norm(&input, None, 0.0).unwrap(), &[3.0 / root_mean_square, 4.0 / root_mean_square], 1e-6);
        assert_close(
            &rms_norm(&input, Some(&array(&[2], &[2.0, -1.0])), 0.0).unwrap(),
            &[6.0 / root_mean_square, -4.0 / root_mean_square],
            1e-6,
        );

        // The stabilizer keeps an all-zero vector at zero, and narrow inputs are normalized in `f32`.
        assert_close(&rms_norm(&array(&[1, 2], &[0.0, 0.0]), None, 1e-6).unwrap(), &[0.0, 0.0], 0.0);
        let narrow = input.convert_element_type(DataType::BF16).unwrap();
        let output = rms_norm(&narrow, None, 0.0).unwrap();
        assert_eq!(output.r#type().data_type(), DataType::F32);
        assert_close(&output, &[3.0 / root_mean_square, 4.0 / root_mean_square], 1e-6);
    }

    #[test]
    fn test_rms_norm_invalid_arguments() {
        let input = array(&[1, 2], &[3., 4.]);
        assert!(matches!(
            rms_norm(&input, Some(&input), 0.),
            Err(ProgramError::InvalidArgument { message }) if message == "expected normalization gain of shape `[2]`",
        ));
        assert!(matches!(
            rms_norm(&array(&[], &[1.]), None, 0.),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a non-empty trailing dimension but got shape `[]`",
        ));
        assert!(matches!(
            rms_norm(&input, None, -1.),
            Err(ProgramError::InvalidArgument { message })
                if message == "normalization epsilon must be finite and non-negative",
        ));
    }

    #[test]
    fn test_layer_norm() {
        let input = array(&[2, 2], &[3., 5., 4., 4.]);
        let gain = array(&[2], &[2., 3.]);
        let bias = array(&[2], &[1., -1.]);
        let output = layer_norm(&input, &gain, &bias, 3.).unwrap();
        assert_close(&output, &[0., 0.5, 1., -1.], 1e-6);

        // The bias must match the trailing extent.
        assert!(matches!(
            layer_norm(&input, &gain, &array(&[1], &[0.]), 3.),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected layer normalization bias of shape `[2]`",
        ));
    }

    #[test]
    fn test_gelu() {
        let input = array(&[3], &[-1., 0., 1.]);
        assert_close(&gelu(&input, false).unwrap(), &[-0.15865526, 0., 0.8413447], 1e-6);
        assert_close(&gelu(&input, true).unwrap(), &[-0.158808, 0., 0.841192], 1e-6);
    }

    #[test]
    fn test_silu() {
        let input = array(&[3], &[-1., 0., 2.]);
        assert_close(&silu(&input).unwrap(), &[-0.26894142, 0., 1.7615942], 1e-6);

        // Narrow inputs are computed in `f32`.
        let output = silu(&input.convert_element_type(DataType::BF16).unwrap()).unwrap();
        assert_eq!(output.r#type().data_type(), DataType::F32);
        assert_close(&output, &[-0.26894142, 0., 1.7615942], 1e-6);
    }

    #[test]
    fn test_softcap() {
        assert_close(
            &softcap(&array(&[3], &[0.0, 30.0, -1e6]), 30.0).unwrap(),
            &[0.0, 30.0 * 1.0f32.tanh(), -30.0],
            1e-5,
        );
        assert!(matches!(
            softcap(&array(&[1], &[1.0]), 0.0),
            Err(ProgramError::InvalidArgument { message }) if message == "soft cap must be finite and positive",
        ));
    }

    #[test]
    fn test_clip_norm() {
        // The first vector has length 5 and is shortened to length 2.5, and the second one is within the threshold.
        let input = array(&[2, 2], &[3.0, 4.0, 0.3, 0.4]);
        assert_close(&clip_norm(&input, None, 2.5).unwrap(), &[1.5, 2.0, 0.3, 0.4], 1e-5);

        // A gain is applied before the length is measured.
        assert_close(&clip_norm(&input, Some(&array(&[2], &[2.0, 0.0])), 2.5).unwrap(), &[2.5, 0.0, 0.6, 0.0], 1e-5);

        // The threshold must be positive, and a gain cannot turn a rank-0 input into vectors.
        assert!(matches!(
            clip_norm(&input, None, 0.0),
            Err(ProgramError::InvalidArgument { message })
                if message == "clipping threshold must be finite and positive",
        ));
        assert!(matches!(
            clip_norm(&Array::scalar(1f32).unwrap(), Some(&array(&[2], &[2.0, 0.0])), 2.5),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a non-empty trailing dimension but got shape `[]`",
        ));
    }

    #[test]
    fn test_clip_norm_differentiation_at_zero() {
        // The derivative of the guarded length at zero is zero, leaving the identity derivative of the input.
        let input = array(&[2, 2], &[0.0, 0.0, 0.3, 0.4]);
        let gradient = differentiate_at(input)
            .gradient(|input| clip_norm(&input, None, 2.5)?.reduce(&[0, 1], ReductionKind::Sum))
            .unwrap();
        assert_close(&gradient, &[1.0, 1.0, 1.0, 1.0], 1e-6);
    }

    #[test]
    fn test_residual_read() {
        // RMS normalization gives both vectors length `sqrt(2)`. The scaled logits are 4 and 0.
        let first = array(&[1, 2], &[2.0, 0.0]);
        let second = array(&[1, 2], &[0.0, 3.0]);
        let query = array(&[2], &[4.0, 0.0]);
        let first_weight = 1.0 / (1.0 + (-(4.0f32 * 2.0f32.sqrt()) / 2.0f32.sqrt()).exp());
        let root_two = 2.0f32.sqrt();
        assert_close(
            &residual_read(&[&first, &second], &query, 0.0).unwrap(),
            &[first_weight * root_two, (1.0 - first_weight) * root_two],
            1e-5,
        );

        // A single source has weight one, and no source is an error.
        assert_close(&residual_read(&[&first], &query, 0.0).unwrap(), &[root_two, 0.0], 1e-6);
        assert!(matches!(
            residual_read::<Array>(&[], &query, 0.0),
            Err(ProgramError::InvalidArgument { message }) if message == "a residual read needs at least one source",
        ));
    }

    #[test]
    fn test_delay() {
        let input = array(&[1, 3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(delay(&input, 0), Ok(input.clone()));
        assert_eq!(delay(&input, 1), Ok(array(&[1, 3, 2], &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0])));
        assert_eq!(delay(&input, 2), Ok(array(&[1, 3, 2], &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0])));
        assert_eq!(delay(&input, 3), Ok(array(&[1, 3, 2], &[0.0; 6])));
        assert_eq!(delay(&input, 7), Ok(array(&[1, 3, 2], &[0.0; 6])));
        assert!(matches!(
            delay(&array(&[2], &[1.0, 2.0]), 1),
            Err(ProgramError::InvalidArgument { message }) if message == "a delay requires a sequence axis at index 1",
        ));
    }

    #[test]
    fn test_rotary_phases() {
        // Use a wide head with a long position to check the exponent and the transition to the unrotated tail.
        let positions = Array::matrix(1, 1, vec![8192i32]).unwrap();
        let (cosine, sine) = rotary_phases(&positions, 256, 64, 1_000_000.0, DataType::F32).unwrap();
        assert_eq!(static_shape(&cosine).unwrap(), [1, 1, 1, 256]);
        let cosine = cosine.elements::<f32>().unwrap();
        let sine = sine.elements::<f32>().unwrap();
        let angles = [0, 32, 63].map(|index| 8192.0 / 1_000_000f32.powf(index as f32 / 256.0));
        crate::tests::assert_close(&[cosine[0], cosine[32], cosine[63]], &angles.map(f32::cos), 1e-4);
        crate::tests::assert_close(&[sine[0], sine[32], sine[63]], &angles.map(f32::sin), 1e-4);
        assert_eq!(&cosine[64..], &[1.0; 192]);
        assert_eq!(&sine[64..], &[0.0; 192]);
    }

    #[test]
    fn test_rotate_halves() {
        // A quarter turn maps `(x, y)` to `(-y, x)` and a zero phase leaves the second pair unchanged.
        let input = array(&[1, 1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let cosine = array(&[1, 1, 1, 2], &[0.0, 1.0]);
        let sine = array(&[1, 1, 1, 2], &[1.0, 0.0]);
        assert_eq!(rotate_halves(&input, &cosine, &sine), Ok(array(&[1, 1, 1, 4], &[-3.0, 2.0, 1.0, 4.0])));
    }

    #[test]
    fn test_image_attention() {
        // Only the last query lies in the second block. It still attends to both keys.
        let mut queries = [0f32; 257];
        queries[256] = 2.0;
        let query = array(&[257, 1, 1], &queries);
        let key = array(&[2, 1, 1], &[0., 1.]);
        let value = array(&[2, 1, 1], &[0., 2.]);
        let result = image_attention(&query, &key, &value, DataType::F32, 0.5).unwrap();
        let mut expected = [1f32; 257];
        expected[256] = 2.0 / (1.0 + (-1f32).exp());
        assert_close(&result, &expected, 1e-6);

        // The queries need a token axis, a head axis and a channel axis.
        assert!(matches!(
            image_attention(&array(&[2], &[0., 1.]), &key, &value, DataType::F32, 0.5),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected image queries of shape `[tokens, heads, channels]` but got `[2]`",
        ));
    }
}
