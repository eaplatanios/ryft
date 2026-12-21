//! Key and value histories for incremental decoding. Each history belongs to one layer that produces its own keys and
//! values. A windowed history retains a ring of the most recent positions and an unwindowed history retains the whole
//! prefix. Layers that reuse keys and values read their producer's history without allocating their own.
//!
//! A configuration describes its histories by implementing [`KeyValueCacheLayout`], and [`KeyValueCache::zeros`]
//! allocates them.

use ryft_core::{
    Add, And, Array, ArrayMemberType, ArrayOperation, ArrayOperations, ArrayType, DataType, EagerContext, Or,
    Parameter, ProgramError, ReductionKind, Rem, ScatterDimensionNumbers, ScatterMode, ScatterOptions,
    ScatterReductionKind, Sub, Zero,
};
use ryft_macros::Parameterized;

use crate::DecoderInputs;
use crate::attention::AttentionMask;
use crate::layers::static_shape;

/// Data type and shapes of the key and value histories of a decoder, one history per layer that produces its own keys
/// and values. Histories are identified by their index in `0..history_count()`. At least one history must be
/// unwindowed, because the cache capacity is the extent of the first unwindowed history.
pub trait KeyValueCacheLayout {
    /// Returns the data type of cached keys and values.
    fn compute_type(&self) -> DataType;

    /// Returns the largest cache capacity in tokens.
    fn maximum_sequence_length(&self) -> usize;

    /// Returns the number of key and value histories.
    fn history_count(&self) -> usize;

    /// Returns the number of most recent positions, including the current position, that the history at `index`
    /// retains in a ring, or [`None`] if it retains the whole prefix.
    fn history_window(&self, index: usize) -> Option<usize>;

    /// Returns the number of key and value heads of the history at `index`.
    fn history_head_count(&self, index: usize) -> usize;

    /// Returns the width of each key and value head of the history at `index`.
    fn history_head_size(&self, index: usize) -> usize;
}

/// Keys and values for one document per row, in the compute type of their [`KeyValueCacheLayout`]. Lengths are
/// absolute counts even after a windowed history has wrapped around. Use [`Self::zeros`] to start new histories. Keep
/// the same weights for the lifetime of each history.
///
/// The cache is a [parameterized structure](ryft_core::Parameterized). A compiled call can consume it and return its
/// replacement without moving lengths or attention data to the host.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct KeyValueCache<P: Parameter> {
    /// Number of tokens already processed per row.
    lengths: P,

    /// Key and value pair of each history, in layout order.
    histories: Vec<(P, P)>,
}

impl KeyValueCache<Array> {
    /// Allocates empty histories for `batch` documents, each of which can hold up to `capacity` tokens. A windowed
    /// history holds the smaller of `capacity` and its window.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty batch, a capacity outside the configured context, a layout without an
    /// unwindowed history or an allocation error.
    pub fn zeros(
        configuration: &impl KeyValueCacheLayout,
        batch: usize,
        capacity: usize,
    ) -> Result<Self, ProgramError> {
        let maximum = configuration.maximum_sequence_length();
        if batch == 0 || capacity == 0 || capacity > maximum {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected a positive `i32` batch and a capacity in `1..={maximum}` but got `{batch}` and \
                     `{capacity}`",
                ),
            });
        }
        if (0..configuration.history_count()).all(|index| configuration.history_window(index).is_some()) {
            return Err(ProgramError::InvalidArgument {
                message: "expected at least one unwindowed key and value history".to_string(),
            });
        }

        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let lengths = context.zero(&ArrayType::new_static(DataType::I32, [batch, 1]))?;
        let mut histories = Vec::with_capacity(configuration.history_count());
        for index in 0..configuration.history_count() {
            let shape = history_shape(configuration, index, batch, capacity);
            let keys = context.zero(&ArrayType::new_static(configuration.compute_type(), shape))?;
            histories.push((keys.clone(), keys));
        }
        Ok(Self { lengths, histories })
    }
}

impl<P: Parameter> KeyValueCache<P> {
    /// Returns the `i32` token counts of shape `[batch, 1]`.
    pub fn lengths(&self) -> &P {
        &self.lengths
    }

    /// Returns the keys and values of the history at `index`, each of shape `[batch, extent, heads, head_size]`.
    pub(crate) fn history(&self, index: usize) -> &(P, P) {
        &self.histories[index]
    }
}

impl<V: ArrayOperations> KeyValueCache<V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the attention mask of a chunk over the history at `index` and, in incremental calls, the cache write
    /// slot of each chunk position.
    ///
    /// Without `caches`, the mask covers the packed `inputs` alone. Otherwise `caches` holds the cache before and after
    /// [`Self::advance`]. A windowed history reads its ring, whose order follows the previous lengths. An unwindowed
    /// history reads its updated prefix, in which the slot index is the absolute position. Positive `groups`
    /// identifiers admit later keys from the same group in packed inputs and rings.
    ///
    /// The slots have shape `[batch, length, 1]`. The slot `-1` drops padding and positions that later tokens of the
    /// same chunk evict. All remaining slots are unique within a row. An unwindowed history also works as a ring
    /// because positions cannot exceed its capacity.
    pub(crate) fn attention_mask(
        configuration: &impl KeyValueCacheLayout,
        index: usize,
        inputs: &DecoderInputs<V>,
        groups: Option<&V>,
        caches: Option<(&Self, &Self)>,
    ) -> Result<(AttentionMask<V>, Option<V>), ProgramError> {
        let Some((previous, next)) = caches else {
            return Ok((AttentionMask::packed(inputs, groups)?, None));
        };

        let shape = static_shape(inputs.positions())?;
        let (batch, length) = (shape[0], shape[1]);
        let extent = static_shape(&next.histories[index].0)?[1];
        let start = Sub::sub(&next.lengths, &next.lengths.fill_like(extent as i32)?)?;
        let retain = inputs.positions().greater_than_or_equal(&start.broadcast_to([batch, length])?)?;
        let indices = Rem::rem(inputs.positions(), &inputs.positions().fill_like(extent as i32)?)?;
        let slots = And::and(inputs.valid(), &retain)?.select(&indices, &indices.fill_like(-1i32)?)?;
        let slots = slots.reshape([batch, length, 1])?;
        let mask = match configuration.history_window(index) {
            Some(_) => AttentionMask::ring(inputs.positions(), inputs.valid(), previous.lengths(), extent, groups)?,
            None => AttentionMask::prefix(inputs.positions(), inputs.valid(), extent)?,
        };
        Ok((mask, Some(slots)))
    }

    /// Checks all histories and the length array, returning the capacity of the first unwindowed history.
    pub(crate) fn validate_layout(
        &self,
        configuration: &impl KeyValueCacheLayout,
        batch: usize,
    ) -> Result<usize, ProgramError> {
        let invalid = || ProgramError::InvalidArgument {
            message: "key and value cache does not match the configuration and input batch".to_string(),
        };
        if self.histories.len() != configuration.history_count()
            || static_shape(&self.lengths)? != [batch, 1]
            || self.lengths.r#type().as_array_type()?.data_type() != DataType::I32
        {
            return Err(invalid());
        }

        let unwindowed = (0..self.histories.len())
            .find(|&index| configuration.history_window(index).is_none())
            .ok_or_else(invalid)?;
        let capacity = *static_shape(&self.histories[unwindowed].0)?.get(1).ok_or_else(invalid)?;
        if capacity == 0 || capacity > configuration.maximum_sequence_length() {
            return Err(invalid());
        }

        for (index, (keys, values)) in self.histories.iter().enumerate() {
            let shape = history_shape(configuration, index, batch, capacity);
            for array in [keys, values] {
                if static_shape(array)? != shape
                    || array.r#type().as_array_type()?.data_type() != configuration.compute_type()
                {
                    return Err(invalid());
                }
            }
        }
        Ok(capacity)
    }

    /// Returns the `i32` token count of each row of `inputs`, of shape `[batch, length]`, with shape `[batch, 1]`. It
    /// first checks that the valid tokens of each row form a prefix that continues one document at the row's entry of
    /// the `i32` `lengths` of shape `[batch, 1]` and fits within `capacity`. [`Self::advance`] applies this check to
    /// the lengths of the cache.
    pub(crate) fn extension_counts(
        lengths: &V,
        inputs: &DecoderInputs<V>,
        capacity: usize,
        batch: usize,
        length: usize,
    ) -> Result<V, ProgramError> {
        let count = inputs
            .valid()
            .convert_element_type(DataType::I32)?
            .reduce(&[1], ReductionKind::Sum)?
            .reshape([batch, 1])?;
        let non_negative = lengths.greater_than_or_equal(&lengths.zero_like()?)?;
        let remaining = Sub::sub(&count.fill_like(capacity as i32)?, &count)?;
        let fits = lengths.less_than_or_equal(&remaining)?;
        And::and(&non_negative, &fits)?
            .reduce_all(&[0, 1])?
            .assert("key and value cache capacity exceeded", &[])?;

        let slots = inputs.positions().iota_like(1, DataType::I32)?;
        let expected = Add::add(lengths, &slots)?;
        let same =
            inputs.segments().equal(&inputs.segments().slice_axis(1, 0, 1, 1)?.broadcast_to([batch, length])?)?;
        let matches = And::and(&same, &inputs.positions().equal(&expected)?)?;
        let padding = inputs.valid().equal(&inputs.valid().zero_like()?)?;
        let prefix = inputs.valid().equal(&slots.less_than(&count.broadcast_to([batch, length])?)?)?;
        And::and(&prefix, &Or::or(&matches, &padding)?)?
            .reduce_all(&[0, 1])?
            .assert("key and value cache expects one contiguous document per row at the current length", &[])?;
        Ok(count)
    }

    /// Validates the cache, then returns a copy with the new lengths. The caller fills its histories with
    /// [`Self::store`] using the original histories and the entire chunk, so window eviction never hides keys from
    /// earlier queries.
    pub(crate) fn advance(
        &self,
        configuration: &impl KeyValueCacheLayout,
        inputs: &DecoderInputs<V>,
        batch: usize,
        length: usize,
    ) -> Result<Self, ProgramError> {
        let capacity = self.validate_layout(configuration, batch)?;
        let count = Self::extension_counts(&self.lengths, inputs, capacity, batch, length)?;
        Ok(Self { lengths: Add::add(&self.lengths, &count)?, histories: self.histories.clone() })
    }

    /// Writes a chunk of `keys` and `values` of shape `[batch, length, heads, head_size]` to the history at `index`
    /// and returns the keys and values that the queries of the chunk read. The `mask` and `slots` are those that
    /// [`Self::attention_mask`] returns for this history.
    ///
    /// A single query or an unwindowed history reads the updated history. A longer chunk of a windowed history reads
    /// the original ring followed by the chunk, because the write can evict keys that earlier queries of the chunk
    /// need.
    pub(crate) fn store(
        &mut self,
        configuration: &impl KeyValueCacheLayout,
        index: usize,
        mask: &AttentionMask<V>,
        slots: &V,
        keys: &V,
        values: &V,
    ) -> Result<(V, V), ProgramError> {
        let extended = if static_shape(keys)?[1] > 1 && configuration.history_window(index).is_some() {
            let (old_keys, old_values) = &self.histories[index];
            Some((mask.extend_history(old_keys, keys)?, mask.extend_history(old_values, values)?))
        } else {
            None
        };

        let (old_keys, old_values) = &mut self.histories[index];
        *old_keys = write_history(old_keys, slots, keys)?;
        *old_values = write_history(old_values, slots, values)?;

        // Without an extended history, no query needs a key that this write evicts.
        Ok(extended.unwrap_or_else(|| self.histories[index].clone()))
    }
}

/// Writes a `chunk` of shape `[batch, length, heads, head_size]` to `history` of shape
/// `[batch, extent, heads, head_size]` at the `i32` `slots` of shape `[batch, length, 1]` that
/// [`KeyValueCache::attention_mask`] returns, and returns the updated history. The slot `-1` drops its position.
pub(crate) fn write_history<V: ArrayOperations>(history: &V, slots: &V, chunk: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let dimensions =
        ScatterDimensionNumbers::new(vec![2, 3], vec![1], vec![1]).with_batching_dimensions(vec![0], vec![0]);
    let options = ScatterOptions::new().with_mode(ScatterMode::Drop);
    history.scatter(slots, chunk, &dimensions, ScatterReductionKind::Overwrite, &options)
}

/// Returns the physical shape of the history at `index`.
fn history_shape(configuration: &impl KeyValueCacheLayout, index: usize, batch: usize, capacity: usize) -> [usize; 4] {
    let extent = configuration.history_window(index).map_or(capacity, |window| capacity.min(window));
    [batch, extent, configuration.history_head_count(index), configuration.history_head_size(index)]
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{AssertionError, Typed};

    use super::*;

    /// Layout with a windowed history of two positions and one head of size one, followed by an unwindowed history
    /// with one head of size two.
    struct TestLayout;

    impl KeyValueCacheLayout for TestLayout {
        fn compute_type(&self) -> DataType {
            DataType::F32
        }

        fn maximum_sequence_length(&self) -> usize {
            8
        }

        fn history_count(&self) -> usize {
            2
        }

        fn history_window(&self, index: usize) -> Option<usize> {
            (index == 0).then_some(2)
        }

        fn history_head_count(&self, index: usize) -> usize {
            let _ = index;
            1
        }

        fn history_head_size(&self, index: usize) -> usize {
            index + 1
        }
    }

    /// Layout whose only history is windowed, which leaves the cache without a capacity.
    struct WindowedLayout;

    impl KeyValueCacheLayout for WindowedLayout {
        fn compute_type(&self) -> DataType {
            DataType::F32
        }

        fn maximum_sequence_length(&self) -> usize {
            8
        }

        fn history_count(&self) -> usize {
            1
        }

        fn history_window(&self, index: usize) -> Option<usize> {
            let _ = index;
            Some(2)
        }

        fn history_head_count(&self, index: usize) -> usize {
            let _ = index;
            1
        }

        fn history_head_size(&self, index: usize) -> usize {
            let _ = index;
            1
        }
    }

    /// Returns a chunk of one row with valid tokens at `positions`, followed by `padding` invalid positions.
    fn chunk(positions: &[i32], padding: usize) -> DecoderInputs<Array> {
        let length = positions.len() + padding;
        let mut all = positions.to_vec();
        all.resize(length, 0);
        let valid = (0..length).map(|index| index < positions.len()).collect();
        DecoderInputs::new(
            Array::matrix(1, length, vec![1i32; length]).unwrap(),
            Array::matrix(1, length, all).unwrap(),
            Array::matrix(1, length, vec![0i32; length]).unwrap(),
            Array::matrix(1, length, valid).unwrap(),
        )
    }

    #[test]
    fn test_key_value_cache_zeros() {
        let cache = KeyValueCache::zeros(&TestLayout, 2, 3).unwrap();
        assert_eq!(cache.histories.len(), 2);
        assert_eq!(cache.histories[0].0.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 2, 1, 1]));
        assert_eq!(cache.histories[0].0.elements::<f32>().unwrap(), [0.0; 4]);
        assert_eq!(cache.histories[0].1, cache.histories[0].0);
        assert_eq!(static_shape(&cache.histories[1].0).unwrap(), [2, 3, 1, 2]);

        // A capacity below the window bounds the ring as well.
        let cache = KeyValueCache::zeros(&TestLayout, 1, 1).unwrap();
        assert_eq!(static_shape(&cache.histories[0].0).unwrap(), [1, 1, 1, 1]);
    }

    #[test]
    fn test_key_value_cache_zeros_invalid_arguments() {
        assert!(matches!(
            KeyValueCache::zeros(&TestLayout, 0, 3),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a positive `i32` batch and a capacity in `1..=8` but got `0` and `3`",
        ));
        assert!(matches!(
            KeyValueCache::zeros(&TestLayout, 2, 9),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a positive `i32` batch and a capacity in `1..=8` but got `2` and `9`",
        ));
        assert!(matches!(
            KeyValueCache::zeros(&WindowedLayout, 2, 3),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected at least one unwindowed key and value history",
        ));
    }

    #[test]
    fn test_key_value_cache_lengths() {
        let cache = KeyValueCache::zeros(&TestLayout, 2, 3).unwrap();
        assert_eq!(cache.lengths(), &Array::matrix(2, 1, vec![0i32, 0]).unwrap());
    }

    #[test]
    fn test_key_value_cache_attention_mask() {
        let cache = KeyValueCache::zeros(&TestLayout, 1, 3).unwrap();
        let inputs = chunk(&[0, 1, 2], 1);
        let next = cache.advance(&TestLayout, &inputs, 1, 4).unwrap();

        // The ring keeps only the last two positions of the chunk. Padding is dropped from both histories.
        let (_, slots) = KeyValueCache::attention_mask(&TestLayout, 0, &inputs, None, Some((&cache, &next))).unwrap();
        let slots = slots.unwrap();
        assert_eq!(static_shape(&slots).unwrap(), [1, 4, 1]);
        assert_eq!(slots.elements::<i32>().unwrap(), [-1, 1, 0, -1]);
        let (_, slots) = KeyValueCache::attention_mask(&TestLayout, 1, &inputs, None, Some((&cache, &next))).unwrap();
        assert_eq!(slots.unwrap().elements::<i32>().unwrap(), [0, 1, 2, -1]);

        // A packed input has no slots.
        let (_, slots) = KeyValueCache::attention_mask(&TestLayout, 0, &inputs, None, None).unwrap();
        assert_eq!(slots, None);
    }

    #[test]
    fn test_key_value_cache_validate_layout() {
        let mut cache = KeyValueCache::zeros(&TestLayout, 2, 3).unwrap();
        assert_eq!(cache.validate_layout(&TestLayout, 2), Ok(3));
        assert!(matches!(
            cache.validate_layout(&TestLayout, 1),
            Err(ProgramError::InvalidArgument { message })
                if message == "key and value cache does not match the configuration and input batch",
        ));

        // Every history must match the shape that the capacity of the unwindowed history implies.
        cache.histories[0].1 = cache.histories[1].1.clone();
        assert!(matches!(
            cache.validate_layout(&TestLayout, 2),
            Err(ProgramError::InvalidArgument { message })
                if message == "key and value cache does not match the configuration and input batch",
        ));
    }

    #[test]
    fn test_key_value_cache_extension_counts() {
        let lengths = Array::matrix(1, 1, vec![1i32]).unwrap();
        let count = KeyValueCache::extension_counts(&lengths, &chunk(&[1, 2], 1), 3, 1, 3).unwrap();
        assert_eq!(count, Array::matrix(1, 1, vec![2i32]).unwrap());

        // Padding cannot precede a valid token, even at the expected position.
        let inputs = DecoderInputs::new(
            Array::matrix(1, 2, vec![1i32; 2]).unwrap(),
            Array::matrix(1, 2, vec![0i32, 2]).unwrap(),
            Array::matrix(1, 2, vec![0i32; 2]).unwrap(),
            Array::matrix(1, 2, vec![false, true]).unwrap(),
        );
        let error = KeyValueCache::extension_counts(&lengths, &inputs, 3, 1, 2).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. })
                if message == "key and value cache expects one contiguous document per row at the current length",
        ));
    }

    #[test]
    fn test_key_value_cache_advance() {
        let cache = KeyValueCache::zeros(&TestLayout, 1, 3).unwrap();
        let next = cache.advance(&TestLayout, &chunk(&[0, 1], 1), 1, 3).unwrap();
        assert_eq!(next.lengths(), &Array::matrix(1, 1, vec![2i32]).unwrap());
        assert_eq!(next.histories, cache.histories);

        let error = next.advance(&TestLayout, &chunk(&[2, 3], 0), 1, 2).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "key and value cache capacity exceeded",
        ));

        let error = next.advance(&TestLayout, &chunk(&[1], 0), 1, 1).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. })
                if message == "key and value cache expects one contiguous document per row at the current length",
        ));
    }

    #[test]
    fn test_key_value_cache_store() {
        let cache = KeyValueCache::zeros(&TestLayout, 1, 3).unwrap();
        let inputs = chunk(&[0, 1, 2], 0);
        let advanced = cache.advance(&TestLayout, &inputs, 1, 3).unwrap();
        let mut next = advanced.clone();

        // A chunk longer than one query reads the original ring followed by the chunk.
        let (mask, slots) =
            KeyValueCache::attention_mask(&TestLayout, 0, &inputs, None, Some((&cache, &advanced))).unwrap();
        let keys = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 3, 1, 1]), &[1f32, 2.0, 3.0]).unwrap();
        let values = Array::from_elements(keys.r#type().as_ref().clone(), &[4f32, 5.0, 6.0]).unwrap();
        let (read_keys, read_values) = next.store(&TestLayout, 0, &mask, &slots.unwrap(), &keys, &values).unwrap();
        assert_eq!(read_keys.elements::<f32>().unwrap(), [0.0, 0.0, 1.0, 2.0, 3.0]);
        assert_eq!(read_values.elements::<f32>().unwrap(), [0.0, 0.0, 4.0, 5.0, 6.0]);
        assert_eq!(next.history(0).0.elements::<f32>().unwrap(), [3.0, 2.0]);
        assert_eq!(next.history(0).1.elements::<f32>().unwrap(), [6.0, 5.0]);

        // An unwindowed history reads its updated prefix.
        let (mask, slots) =
            KeyValueCache::attention_mask(&TestLayout, 1, &inputs, None, Some((&cache, &advanced))).unwrap();
        let elements = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let keys = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 3, 1, 2]), &elements).unwrap();
        let (read_keys, read_values) = next.store(&TestLayout, 1, &mask, &slots.unwrap(), &keys, &keys).unwrap();
        assert_eq!(read_keys, keys);
        assert_eq!(&read_keys, &next.history(1).0);
        assert_eq!(&read_values, &next.history(1).1);
    }

    #[test]
    fn test_write_history() {
        // The slot `-1` drops the second position of the chunk.
        let history = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 3, 1, 1]), &[0f32; 3]).unwrap();
        let chunk = Array::from_elements(history.r#type().as_ref().clone(), &[1f32, 2.0, 3.0]).unwrap();
        let slots = Array::from_elements(ArrayType::new_static(DataType::I32, [1, 3, 1]), &[2i32, -1, 0]).unwrap();
        let written = write_history(&history, &slots, &chunk).unwrap();
        assert_eq!(written.elements::<f32>().unwrap(), [3.0, 0.0, 1.0]);
    }
}
