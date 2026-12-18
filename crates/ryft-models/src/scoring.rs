//! Project normalized decoder states onto the usable vocabulary or score specific next tokens.
//!
//! [`select_rows`] runs before the vocabulary projection. A prefill chunk that only updates state needs no
//! predictions. Use [`scores`] to compute model log probabilities without materializing every logit together.
//! Sampling policies and their normalizers belong to the caller.

use ryft_core::{
    Add, ArrayMemberType, ArrayOperations, DataType, Div, GatherMode, Mul, Neg, ProgramError, ReductionKind, Sub,
};

use crate::Targets;
use crate::layers::{linear, softcap, static_shape};
use crate::sequences::{validate_array, validate_indices};

/// Gathers rows of `[batch, sequence, width]` hidden states by flat `i32` indices in row-major order. The result
/// has shape `[rows, width]` and preserves request order, including repeated indices. An empty vector is valid.
pub fn select_rows<V: ArrayOperations>(hidden: &V, rows: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(hidden)?;
    let indices = static_shape(rows)?;
    if shape.len() != 3 || indices.len() != 1 || shape[0].checked_mul(shape[1]).is_none() {
        return Err(ProgramError::InvalidArgument {
            message: format!(
                "expected rank-3 hidden states and rank-1 row indices but got `{shape:?}` and `{indices:?}`",
            ),
        });
    }
    validate_array(rows, "row indices", DataType::I32, &indices)?;
    let count = shape[0] * shape[1];
    let hidden = hidden.reshape([count, shape[2]])?;
    if indices[0] == 0 {
        return hidden.slice_axis(0, 0, 0, 1);
    }

    validate_indices(rows, count, "prediction row outside the input batch")?;
    hidden.gather_axis(rows, 0, GatherMode::Clip)
}

/// Projects the last dimension of `hidden` against the first `vocabulary_size` rows of `weight`, rounding both
/// inputs to `compute_type`, accumulating in `f32` and soft capping the result in `f32`.
pub fn logits<V: ArrayOperations>(
    hidden: &V,
    weight: &V,
    vocabulary_size: usize,
    compute_type: DataType,
    cap: f64,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    validate_vocabulary(weight, vocabulary_size)?;
    let rows = weight.slice_axis(0, 0, vocabulary_size, 1)?;
    softcap(&linear(hidden, &rows, compute_type, DataType::F32)?, cap)
}

/// Returns the `f32` log probability of each requested token under the distribution of [`logits`]. The `i32`
/// `labels` array has the leading dimensions of `hidden`. Each projection covers at most `tile_size` classes.
/// Reverse mode differentiation may retain intermediate projections for the backward pass.
///
/// # Errors
///
/// Returns a [`ProgramError`] for an empty tile, invalid vocabulary, incompatible arrays or out-of-range labels.
pub fn scores<V: ArrayOperations>(
    hidden: &V,
    weight: &V,
    labels: &V,
    vocabulary_size: usize,
    compute_type: DataType,
    cap: f64,
    tile_size: usize,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let width = validate_vocabulary(weight, vocabulary_size)?;
    let mut shape = static_shape(hidden)?;
    if tile_size == 0 || shape.pop() != Some(width) {
        return Err(ProgramError::InvalidArgument {
            message: "scoring requires a positive tile size and matching hidden and projection widths".to_string(),
        });
    }
    validate_array(labels, "labels", DataType::I32, &shape)?;

    // A prefill chunk can have no prediction requests. Skip the projection and normalization.
    if shape.contains(&0) {
        return labels.convert_element_type(DataType::F32);
    }
    validate_indices(labels, vocabulary_size, "label outside the vocabulary")?;

    let axis = shape.len();
    if tile_size >= vocabulary_size {
        let values = logits(hidden, weight, vocabulary_size, compute_type, cap)?;
        return Neg::neg(&values.softmax_cross_entropy_with_integer_labels(labels, axis)?);
    }

    shape.push(1);
    let labels = labels.reshape(shape)?;
    let mut selected: Option<V> = None;
    let mut others: Option<V> = None;
    for start in (0..vocabulary_size).step_by(tile_size) {
        let end = start.saturating_add(tile_size).min(vocabulary_size);
        let tile = weight.slice_axis(0, start, end, 1)?;
        let values = softcap(&linear(hidden, &tile, compute_type, DataType::F32)?, cap)?;

        // Keep the target separate. Subtracting the log normalizer from a dominant logit would round
        // its log probability to zero, losing both the small tail probability and its gradient.
        let local = Sub::sub(&labels, &labels.fill_like(start as i32)?)?;
        let target = values.iota_like(axis, DataType::I32)?.equal(&local)?;
        let logit = target.select(&values, &values.zero_like()?)?.reduce(&[axis], ReductionKind::Sum)?;
        let rest = target.select(&values.fill_like(f32::NEG_INFINITY)?, &values)?.reduce_log_sum_exp(&[axis])?;
        selected = Some(match selected {
            Some(previous) => Add::add(&previous, &logit)?,
            None => logit,
        });
        others = Some(match others {
            Some(previous) => previous.log_add_exp(&rest)?,
            None => rest,
        });
    }

    let difference = Sub::sub(&others.unwrap(), &selected.unwrap())?;
    Neg::neg(&difference.log_add_exp(&difference.zero_like()?)?)
}

/// Returns the weighted sum of cross entropies and sum of weights, both `f32` scalars. Sum these across
/// microbatches or data replicas before dividing. If the combined weight is zero, skip the optimizer update.
pub fn loss_totals<V: ArrayOperations>(logits: &V, targets: &Targets<V>) -> Result<(V, V), ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(logits)?;
    let [batch, length, vocabulary_size] = shape[..] else {
        return Err(ProgramError::InvalidArgument {
            message: format!("expected logits of shape `[batch, sequence, vocabulary]` but got `{shape:?}`"),
        });
    };
    validate_array(logits, "logits", DataType::F32, &shape)?;
    let labels = targets.safe_labels(batch, length, vocabulary_size)?;
    totals(logits, &labels, targets.weights())
}

/// Returns the weighted mean cross entropy of [`loss_totals`], or zero when there are no supervised tokens.
pub fn loss<V: ArrayOperations>(logits: &V, targets: &Targets<V>) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    mean(loss_totals(logits, targets)?)
}

/// Computes the loss after a decoder has checked the targets against its inputs, including padding.
pub(crate) fn decoder_loss<V: ArrayOperations>(logits: &V, labels: &V, weights: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    mean(totals(logits, labels, weights)?)
}

/// Accumulates the numerator and denominator without averaging individual sequences.
fn totals<V: ArrayOperations>(logits: &V, labels: &V, weights: &V) -> Result<(V, V), ProgramError>
where
    V::Type: ArrayMemberType,
{
    // Exclude ignored rows before normalization. Multiplying an infinite loss by zero would still give NaN.
    let shape = static_shape(logits)?;
    let supervised = weights.greater_than(&weights.zero_like()?)?.reshape([shape[0], shape[1], 1])?;
    let losses =
        logits.masked_softmax_cross_entropy_with_integer_labels(labels, &supervised.broadcast_to(shape)?, 2)?;
    let total = Mul::mul(&losses, weights)?.reduce(&[0, 1], ReductionKind::Sum)?;
    let count = weights.reduce(&[0, 1], ReductionKind::Sum)?;
    Ok((total, count))
}

/// Avoids a division by zero while preserving fractional denominators.
fn mean<V: ArrayOperations>((total, count): (V, V)) -> Result<V, ProgramError> {
    let denominator = count.greater_than(&count.zero_like()?)?.select(&count, &count.fill_like(1f32)?)?;
    Div::div(&total, &denominator)
}

/// Checks that the classes form a non-empty prefix and returns the input width of the projection.
fn validate_vocabulary<V: ArrayOperations>(weight: &V, vocabulary_size: usize) -> Result<usize, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let shape = static_shape(weight)?;
    if shape.len() != 2 || vocabulary_size == 0 || vocabulary_size > shape[0] || vocabulary_size > i32::MAX as usize {
        return Err(ProgramError::InvalidArgument {
            message: format!("invalid vocabulary size `{vocabulary_size}` for projection shape `{shape:?}`"),
        });
    }
    Ok(shape[1])
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, AssertionError, Reduce, Reshape, Softmax, differentiate_at};

    use super::*;

    #[test]
    fn test_select_rows() {
        let hidden = Array::vector(vec![1f32, 2., 3., 4.]).unwrap().reshape([2, 2, 1]).unwrap();
        let rows = Array::vector(vec![3i32, 0, 3]).unwrap();
        assert_eq!(select_rows(&hidden, &rows), Ok(Array::matrix(3, 1, vec![4f32, 1., 4.]).unwrap()));
        let empty = select_rows(&hidden, &Array::vector(Vec::<i32>::new()).unwrap()).unwrap();
        assert_eq!(static_shape(&empty), Ok(vec![0, 1]));

        let error = select_rows(&hidden, &Array::vector(vec![4i32]).unwrap()).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "prediction row outside the input batch",
        ));
    }

    #[test]
    fn test_logits() {
        let hidden = Array::matrix(1, 1, vec![2f32]).unwrap();
        let weight = Array::matrix(3, 1, vec![1f32, -1., 100.]).unwrap();
        let expected = 2.0 * 1f32.tanh();
        let projected = logits(&hidden, &weight, 2, DataType::F32, 2.).unwrap();
        assert_eq!(projected, Array::matrix(1, 2, vec![expected, -expected]).unwrap());
        assert!(matches!(
            logits(&hidden, &weight, 4, DataType::F32, 2.),
            Err(ProgramError::InvalidArgument { message })
                if message == "invalid vocabulary size `4` for projection shape `[3, 1]`",
        ));
    }

    #[test]
    fn test_scores() {
        // The last real class occupies its own tile. The fourth projection row is vocabulary padding.
        let hidden = Array::matrix(2, 1, vec![1f32, -2.]).unwrap();
        let weight = Array::matrix(4, 1, vec![1f32, 2., 3., 100.]).unwrap();
        let labels = Array::vector(vec![2i32, 0]).unwrap();
        let projected = logits(&hidden, &weight, 3, DataType::F32, 5.).unwrap();
        let expected = projected.softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap();
        let actual = scores(&hidden, &weight, &labels, 3, DataType::F32, 5., 2).unwrap();
        for (score, loss) in actual.elements::<f32>().unwrap().iter().zip(expected.elements::<f32>().unwrap()) {
            assert!((score + loss).abs() < 1e-6);
        }

        let gradients = |tiled| {
            differentiate_at((hidden.clone(), weight.clone()))
                .with_captures(labels.clone())
                .gradient(|(hidden, weight), labels| {
                    if tiled {
                        scores(&hidden, &weight, &labels, 3, DataType::F32, 5., 2)?.reduce(&[0], ReductionKind::Sum)
                    } else {
                        let projected = logits(&hidden, &weight, 3, DataType::F32, 5.)?;
                        let losses = projected.softmax_cross_entropy_with_integer_labels(&labels, 1)?;
                        losses.reduce(&[0], ReductionKind::Sum)
                    }
                })
                .unwrap()
        };
        let (input, projection) = gradients(true);
        let (dense_input, dense_projection) = gradients(false);
        for (actual, expected) in [(input, dense_input), (projection, dense_projection)] {
            for (score, loss) in actual.elements::<f32>().unwrap().iter().zip(expected.elements::<f32>().unwrap()) {
                assert!((score + loss).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_scores_dominant_class() {
        let hidden = Array::vector(vec![1f32]).unwrap();
        let weight = Array::matrix(2, 1, vec![10f32, -10.]).unwrap();
        let labels = Array::scalar(0i32).unwrap();
        let capped = (10f64 / 30.).tanh();
        let tail = (-60. * capped).exp();
        let expected = tail / (1. + tail) * (1. - capped * capped);
        for tile_size in [1, 2] {
            let (score, gradient) = differentiate_at(weight.clone())
                .with_captures((hidden.clone(), labels.clone()))
                .value_and_gradient(|weight, (hidden, labels)| {
                    scores(&hidden, &weight, &labels, 2, DataType::F32, 30., tile_size)
                })
                .unwrap();
            assert!((score.elements::<f32>().unwrap()[0] as f64 / -tail.ln_1p() - 1.).abs() < 1e-5);
            for (actual, expected) in gradient.elements::<f32>().unwrap().iter().zip([expected, -expected]) {
                assert!((*actual as f64 / expected - 1.).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_scores_empty_selection() {
        let hidden = Array::matrix(0, 1, Vec::<f32>::new()).unwrap();
        let weight = Array::matrix(2, 1, vec![1f32, -1.]).unwrap();
        let labels = Array::vector(Vec::<i32>::new()).unwrap();
        let result = scores(&hidden, &weight, &labels, 2, DataType::F32, 5., 1).unwrap();
        assert_eq!(result, Array::vector(Vec::<f32>::new()).unwrap());
    }

    #[test]
    fn test_loss_totals() {
        let logits = Array::vector(vec![0f32; 4]).unwrap().reshape([1, 2, 2]).unwrap();
        let labels = Array::matrix(1, 2, vec![0i32, 1]).unwrap();
        let weights = Array::matrix(1, 2, vec![0.5f32, 1.5]).unwrap();
        let (total, count) = loss_totals(&logits, &Targets::new(labels, weights)).unwrap();
        assert_eq!(count, Array::scalar(2f32).unwrap());
        assert!((total.elements::<f32>().unwrap()[0] - 2. * std::f32::consts::LN_2).abs() < 1e-6);
    }

    #[test]
    fn test_loss_ignored_nonfinite_logits() {
        let logits = Array::vector(vec![0f32, 0., f32::NEG_INFINITY, 0., f32::NAN, f32::INFINITY])
            .unwrap()
            .reshape([1, 3, 2])
            .unwrap();
        let labels = Array::matrix(1, 3, vec![0i32, -100, -100]).unwrap();
        let weights = Array::matrix(1, 3, vec![1f32, 0., 0.]).unwrap();
        let (value, gradient) = differentiate_at(logits)
            .with_captures(Targets::new(labels, weights))
            .value_and_gradient(|logits, targets| loss(&logits, &targets))
            .unwrap();
        assert_eq!(value, Array::scalar(std::f32::consts::LN_2).unwrap());
        assert_eq!(gradient.elements::<f32>().unwrap(), vec![-0.5, 0.5, 0., 0., 0., 0.]);
    }

    #[test]
    fn test_loss() {
        let logits = Array::vector(vec![0f32; 4]).unwrap().reshape([1, 2, 2]).unwrap();
        let labels = Array::matrix(1, 2, vec![1i32, -100]).unwrap();
        let targets = |weight: f32| Targets::new(labels.clone(), Array::matrix(1, 2, vec![weight, 0.]).unwrap());

        // Even a total weight below one normalizes the loss. Ignored labels never enter cross entropy.
        let value = loss(&logits, &targets(0.25)).unwrap();
        assert!((value.elements::<f32>().unwrap()[0] - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(loss(&logits, &targets(0.)), Ok(Array::scalar(0f32).unwrap()));
        let gradient = differentiate_at(logits.clone())
            .with_captures(targets(0.))
            .gradient(|logits, targets| loss(&logits, &targets))
            .unwrap();
        assert_eq!(gradient, logits);

        // Broadcasting weights would repeat the numerator without counting those same examples in the denominator.
        let weights = Array::matrix(1, 1, vec![1f32]).unwrap();
        let broadcast = Targets::new(Array::matrix(1, 2, vec![1i32, 0]).unwrap(), weights);
        assert!(matches!(loss(&logits, &broadcast), Err(ProgramError::InvalidArgument { .. })));

        for weight in [f32::NAN, f32::INFINITY, -1.] {
            let error = loss(&logits, &targets(weight)).unwrap_err();
            assert!(matches!(
                error.downcast_custom::<AssertionError>(),
                Some(AssertionError::Failed { message, .. })
                    if message == "supervision weights must be finite and nonnegative",
            ));
        }
    }
}
