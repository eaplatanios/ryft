//! Grouped-query attention shared by the text decoders. Construct pairwise distances and visibility
//! only for the queries being evaluated.

use std::ops::Range;

use ryft_core::{Add, And, ArrayMemberType, ArrayOperations, DataType, Or, ProgramError, Rem, Sub};

use crate::DecoderInputs;
use crate::layers::static_shape;

/// Maximum number of queries in a score matrix. Each query still normalizes over all of its eligible keys.
const QUERY_BLOCK_SIZE: usize = 128;

/// Position metadata for one attention layout. Negative positions denote padding or unwritten cache slots.
pub(crate) struct AttentionMask<V> {
    /// Absolute positions within each document, of shape `[batch, queries]`.
    queries: V,

    /// Positions of the keys in storage order, of shape `[batch, keys]`.
    keys: V,

    /// Document identifiers for packed sequences. Each cached row holds only one document.
    segments: Option<V>,

    /// Positive identifiers admit later keys from the same visual group.
    groups: Option<V>,

    /// Offset of the current chunk in the keys. Updated caches can start at a different slot in every row.
    offset: Option<usize>,
}

impl<V: ArrayOperations> AttentionMask<V>
where
    V::Type: ArrayMemberType,
{
    /// The validated positions of a packed input are contiguous within each document.
    pub(crate) fn packed(inputs: &DecoderInputs<V>, groups: Option<&V>) -> Result<Self, ProgramError> {
        let positions = inputs.valid().select(inputs.positions(), &inputs.positions().fill_like(-1i32)?)?;
        Ok(Self {
            queries: positions.clone(),
            keys: positions,
            segments: Some(inputs.segments().clone()),
            groups: groups.cloned(),
            offset: Some(0),
        })
    }

    /// Reads an updated cache in which the slot index is the absolute position.
    pub(crate) fn prefix(positions: &V, valid: &V, capacity: usize) -> Result<Self, ProgramError> {
        let batch = static_shape(positions)?[0];
        let queries = valid.select(positions, &positions.fill_like(-1i32)?)?;
        let keys = queries.slice_axis(1, 0, 1, 1)?.broadcast_to([batch, capacity])?.iota_like(1, DataType::I32)?;
        Ok(Self { queries, keys, segments: None, groups: None, offset: None })
    }

    /// Reads a circular cache. A single query can read the updated ring. Longer chunks read the original
    /// ring followed by the chunk, since the final write can evict keys needed by earlier queries.
    pub(crate) fn ring(
        positions: &V,
        valid: &V,
        lengths: &V,
        capacity: usize,
        groups: Option<&V>,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(positions)?;
        let (batch, length) = (shape[0], shape[1]);
        let queries = valid.select(positions, &positions.fill_like(-1i32)?)?;
        let last = if length == 1 { queries.clone() } else { Sub::sub(lengths, &lengths.one_like()?)? };

        // Work modulo the capacity before subtracting slots to avoid overflow near the position limit.
        let width = last.fill_like(capacity as i32)?;
        let slots = last.broadcast_to([batch, capacity])?.iota_like(1, DataType::I32)?;
        let distance = Sub::sub(&Rem::rem(&last, &width)?, &slots)?;
        let zero = distance.zero_like()?;
        let wrap = distance.less_than(&zero)?.select(&slots.fill_like(capacity as i32)?, &zero)?;
        let distance = Add::add(&distance, &wrap)?;
        let keys = Sub::sub(&last, &distance)?;
        let keys = keys.max(&keys.fill_like(-1i32)?)?;
        if length == 1 {
            return Ok(Self { queries, keys, segments: None, groups: None, offset: None });
        }

        let groups = groups.map(|groups| keys.zero_like()?.concatenate_with([groups], 1)).transpose()?;
        let keys = keys.concatenate_with([&queries], 1)?;
        Ok(Self { queries, keys, segments: None, groups, offset: Some(capacity) })
    }

    /// Computes distances and visibility for one rectangle of the attention matrix.
    fn block(&self, rows: Range<usize>, columns: Range<usize>, window: Option<usize>) -> Result<(V, V), ProgramError> {
        let batch = static_shape(&self.queries)?[0];
        let query = |array: &V| array.slice_axis(1, rows.start, rows.end, 1)?.reshape([batch, rows.len(), 1]);
        let key = |array: &V| array.slice_axis(1, columns.start, columns.end, 1)?.reshape([batch, 1, columns.len()]);
        let positions = query(&self.queries)?;
        let keys = key(&self.keys)?;
        let distance = Sub::sub(&positions, &keys)?;
        let mut visible = distance.greater_than_or_equal(&distance.zero_like()?)?;
        if let (Some(groups), Some(offset)) = (&self.groups, self.offset) {
            let group =
                groups.slice_axis(1, offset + rows.start, offset + rows.end, 1)?.reshape([batch, rows.len(), 1])?;
            let visual = And::and(&group.greater_than(&group.zero_like()?)?, &group.equal(&key(groups)?)?)?;
            visible = Or::or(&visible, &visual)?;
        }
        if let Some(window) = window {
            visible = And::and(&visible, &distance.less_than(&distance.fill_like(window as i32)?)?)?;
        }
        if let Some(segments) = &self.segments {
            visible = And::and(&visible, &query(segments)?.equal(&key(segments)?)?)?;
        }
        let valid = And::and(
            &positions.greater_than_or_equal(&positions.zero_like()?)?,
            &keys.greater_than_or_equal(&keys.zero_like()?)?,
        )?;
        Ok((distance, And::and(&visible, &valid)?))
    }

    /// Contracts grouped queries `[batch, queries, heads, group, size]` with keys and values of shape
    /// `[batch, keys, heads, size]`. The model supplies its score adjustments, softmax and rounding.
    /// The callback receives the query range, `f32` scores, signed query-to-key distances and visibility.
    pub(crate) fn attend(
        &self,
        query: &V,
        key: &V,
        value: &V,
        window: Option<usize>,
        weights: impl Fn(Range<usize>, V, V, V) -> Result<V, ProgramError>,
    ) -> Result<V, ProgramError> {
        let shape = static_shape(query)?;
        let (batch, length, heads, group) = (shape[0], shape[1], shape[2], shape[3]);
        let count = static_shape(key)?[1];

        // Read the cache directly when decoding a single token.
        let slice = |array: &V, range: &Range<usize>, extent: usize| {
            if range.len() == extent { Ok(array.clone()) } else { array.slice_axis(1, range.start, range.end, 1) }
        };

        let mut outputs = Vec::new();
        for start in (0..length).step_by(QUERY_BLOCK_SIZE) {
            let rows = start..(start + QUERY_BLOCK_SIZE).min(length);
            let mut columns = 0..count;
            if let Some(offset) = self.offset {
                // Keep the entire ring until the window lies inside the new chunk. Visual groups can
                // straddle a query block boundary, so they cannot use the causal upper bound.
                if let Some(window) = window
                    && start + 1 >= window
                {
                    columns.start = offset + start + 1 - window;
                }
                if self.groups.is_none() {
                    columns.end = offset + rows.end;
                }
            }

            let (distance, visible) = self.block(rows.clone(), columns.clone(), window)?;
            let shape = [batch, heads, group, rows.len(), columns.len()];
            let visible = visible.reshape([batch, 1, 1, rows.len(), columns.len()])?.broadcast_to(shape)?;

            let queries = slice(query, &rows, length)?;
            let keys = slice(key, &columns, count)?;
            let values = slice(value, &columns, count)?;
            let scores = V::einsum("btkgd,bskd->bkgts", [&queries, &keys])?.convert_element_type(DataType::F32)?;
            let weights = weights(rows, scores, distance, visible)?;
            let output = V::einsum("bkgts,bskd->btkgd", [&weights, &values])?;
            if length <= QUERY_BLOCK_SIZE {
                return Ok(output);
            }
            outputs.push(output);
        }
        V::concatenate(outputs.iter(), 1)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, Einsum, OneLike, Softmax, Typed, differentiate_at};

    use crate::RenderedConversation;

    use super::*;

    #[test]
    fn test_attention_mask_ring() {
        // The old ring holds positions [4, 5, 2, 3]. A visual group spans the block boundary.
        let length = QUERY_BLOCK_SIZE + 2;
        let positions = Array::matrix(1, length, (6..6 + length as i32).collect()).unwrap();
        let mut valid = vec![true; length];
        valid[length - 1] = false;
        let valid = Array::matrix(1, length, valid).unwrap();
        let mut groups = vec![0i32; length];
        groups[QUERY_BLOCK_SIZE - 1..].fill(1);
        let groups = Array::matrix(1, length, groups).unwrap();
        let lengths = Array::matrix(1, 1, vec![6i32]).unwrap();
        let mask = AttentionMask::ring(&positions, &valid, &lengths, 4, Some(&groups)).unwrap();

        // Zero logits average the visible positions. The final slot is padding even though it shares the group.
        let query =
            Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 1, 1]), |_| Ok(0f32)).unwrap();
        let key = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length + 4, 1, 1]), |i| {
            Ok(if i < 4 { [4., 5., 2., 3.][i] } else { (i + 2) as f32 })
        })
        .unwrap();
        let output = mask
            .attend(&query, &key, &key, Some(4), |_, scores, _, visible| scores.masked_softmax(&visible, 4))
            .unwrap();
        let output = output.elements::<f32>().unwrap();
        assert_eq!(output[0], 4.5);
        assert!((output[QUERY_BLOCK_SIZE - 1] - (QUERY_BLOCK_SIZE + 4) as f32).abs() < 1e-4);
        assert_eq!(output[QUERY_BLOCK_SIZE], QUERY_BLOCK_SIZE as f32 + 4.5);
        assert_eq!(output[length - 1], 0.);
    }

    #[test]
    fn test_attention_mask_attend() {
        // The second block has a short tail, a packed document boundary and a padding position.
        let length = QUERY_BLOCK_SIZE + 4;
        let first = RenderedConversation::new(vec![1; length - 3], vec![false; length - 3], vec![]).unwrap();
        let second = RenderedConversation::new(vec![2, 3], vec![false; 2], vec![]).unwrap();
        let (inputs, _) = DecoderInputs::pack(&[first, second], length).unwrap();

        let query = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 2, 1]), |i| {
            Ok((i % 7) as f32 / 7.)
        })
        .unwrap();
        let key = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 1]), |i| {
            Ok((i % 11) as f32 / 11.)
        })
        .unwrap();
        let value = Array::from_fn_elements(key.r#type().as_ref().clone(), |i| Ok((i % 5) as f32)).unwrap();

        // Compare both contractions and their gradients with a single dense softmax. A key shared by
        // different blocks must receive the sum of its contributions.
        for window in [None, Some(4)] {
            let visible =
                Array::from_fn_elements(ArrayType::new_static(DataType::Boolean, [1, 1, 2, length, length]), |i| {
                    let (row, column) = (i / length % length, i % length);
                    let same = (row < length - 3) == (column < length - 3);
                    Ok(same && row < length - 1 && column <= row && row - column < window.unwrap_or(length))
                })
                .unwrap();

            let evaluate = |tiled| {
                let (output, pullback) = differentiate_at((query.clone(), key.clone(), value.clone()))
                    .with_captures((inputs.clone(), visible.clone()))
                    .vjp(|(query, key, value), (inputs, visible)| {
                        if tiled {
                            let mask = AttentionMask::packed(&inputs, None)?;
                            mask.attend(&query, &key, &value, window, |rows, scores, _, visible| {
                                let columns = static_shape(&scores)?[4];
                                assert!(rows.len() <= QUERY_BLOCK_SIZE);
                                assert_eq!(columns, rows.end.min(rows.len() + window.unwrap_or(length) - 1));
                                scores.masked_softmax(&visible, 4)
                            })
                        } else {
                            let scores = Einsum::einsum("btkgd,bskd->bkgts", [&query, &key])?;
                            let weights = scores.masked_softmax(&visible, 4)?;
                            Einsum::einsum("bkgts,bskd->btkgd", [&weights, &value])
                        }
                    })
                    .unwrap();
                let (queries, keys, values) = pullback.apply_materialized(output.one_like().unwrap()).unwrap();
                [output, queries, keys, values]
            };

            for (actual, expected) in evaluate(true).into_iter().zip(evaluate(false)) {
                assert_eq!(actual.r#type(), expected.r#type());
                for (a, b) in actual.elements::<f32>().unwrap().iter().zip(expected.elements::<f32>().unwrap()) {
                    assert!((a - b).abs() < 1e-5, "{a} vs {b}");
                }
            }
        }
    }
}
