//! Key and value histories. Local layers retain rings of recent positions. Global layers retain the whole prefix.
//! A layer that reuses keys and values reads its producer's history without allocating its own.

use ryft_core::{
    Add, And, Array, ArrayMemberType, ArrayOperation, ArrayOperations, ArrayType, DataType, EagerContext, Or,
    Parameter, ProgramError, ReductionKind, Rem, ScatterDimensionNumbers, ScatterMode, ScatterOptions,
    ScatterReductionKind, Sub, Zero,
};
use ryft_macros::Parameterized;

use crate::DecoderInputs;
use crate::gemma::configuration::Gemma4Configuration;
use crate::layers::static_shape;

/// Keys and values for one document per row, in the decoder's compute type. Lengths are absolute counts even when
/// local attention has wrapped around. Use [`Self::zeros`] to start new histories. Keep the same weights for the
/// lifetime of each history.
///
/// The cache is a [parameterized structure](ryft_core::Parameterized). A compiled call can consume it and return its
/// replacement without moving lengths or attention data to the host.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4Cache<P: Parameter> {
    /// Number of tokens already processed per row.
    lengths: P,

    /// One key and value pair per producer.
    layers: Vec<(P, P)>,
}

impl Gemma4Cache<Array> {
    /// Allocates empty histories for `batch` documents, each of which can hold up to `capacity` tokens.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty batch, a capacity outside the configured context or an allocation error.
    pub fn zeros(configuration: &Gemma4Configuration, batch: usize, capacity: usize) -> Result<Self, ProgramError> {
        if batch == 0 || capacity == 0 || capacity > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Gemma 4 requires a positive batch and cache capacity within the context length".to_string(),
            });
        }

        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let lengths = context.zero(&ArrayType::new_static(DataType::I32, [batch, 1]))?;
        let mut layers = Vec::with_capacity(configuration.producer_count());
        for layer in 0..configuration.producer_count() {
            let shape = cache_shape(configuration, layer, batch, capacity);
            let keys = context.zero(&ArrayType::new_static(configuration.compute_type(), shape))?;
            layers.push((keys.clone(), keys));
        }
        Ok(Self { lengths, layers })
    }
}

impl<P: Parameter> Gemma4Cache<P> {
    /// Returns the `i32` token counts of shape `[batch, 1]`.
    pub fn lengths(&self) -> &P {
        &self.lengths
    }

    /// Returns the history of a producer layer.
    pub(super) fn history(&self, layer: usize) -> Option<&(P, P)> {
        self.layers.get(layer)
    }
}

impl<V: ArrayOperations> Gemma4Cache<V>
where
    V::Type: ArrayMemberType,
{
    /// Checks all producer histories and the length array, returning the capacity of the global history.
    pub(super) fn validate_layout(
        &self,
        configuration: &Gemma4Configuration,
        batch: usize,
    ) -> Result<usize, ProgramError> {
        let invalid = || ProgramError::InvalidArgument {
            message: "Gemma 4 cache does not match the configuration and input batch".to_string(),
        };
        if self.layers.len() != configuration.producer_count()
            || static_shape(&self.lengths)? != [batch, 1]
            || self.lengths.r#type().as_array_type()?.data_type() != DataType::I32
        {
            return Err(invalid());
        }
        let global = self
            .layers
            .iter()
            .enumerate()
            .find_map(|(layer, history)| if configuration.is_local_layer(layer) { None } else { Some(history) })
            .ok_or_else(invalid)?;
        let capacity = *static_shape(&global.0)?.get(1).ok_or_else(invalid)?;
        if capacity == 0 || capacity > configuration.maximum_sequence_length() {
            return Err(invalid());
        }

        for (layer, history) in self.layers.iter().enumerate() {
            let (keys, values) = history;
            let shape = cache_shape(configuration, layer, batch, capacity);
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

    /// Validates the state, then returns a copy with the new lengths. The caller fills its histories using the
    /// original state and the entire chunk, so window eviction never hides keys from earlier queries.
    pub(super) fn advance(
        &self,
        configuration: &Gemma4Configuration,
        inputs: &DecoderInputs<V>,
        batch: usize,
        length: usize,
    ) -> Result<Self, ProgramError> {
        let capacity = self.validate_layout(configuration, batch)?;

        // Valid tokens must form a prefix per row and continue one document from the cache length.
        let count = inputs
            .valid()
            .convert_element_type(DataType::I32)?
            .reduce(&[1], ReductionKind::Sum)?
            .reshape([batch, 1])?;
        let nonnegative = self.lengths.greater_than_or_equal(&self.lengths.zero_like()?)?;
        let remaining = Sub::sub(&count.fill_like(capacity as i32)?, &count)?;
        let fits = self.lengths.less_than_or_equal(&remaining)?;
        And::and(&nonnegative, &fits)?.reduce_all(&[0, 1])?.assert("Gemma 4 cache capacity exceeded", &[])?;

        let slots = inputs.positions().iota_like(1, DataType::I32)?;
        let expected = Add::add(&self.lengths, &slots)?;
        let same =
            inputs.segments().equal(&inputs.segments().slice_axis(1, 0, 1, 1)?.broadcast_to([batch, length])?)?;
        let matches = And::and(&same, &inputs.positions().equal(&expected)?)?;
        let padding = inputs.valid().equal(&inputs.valid().zero_like()?)?;
        let prefix = inputs.valid().equal(&slots.less_than(&count.broadcast_to([batch, length])?)?)?;
        And::and(&prefix, &Or::or(&matches, &padding)?)?
            .reduce_all(&[0, 1])?
            .assert("Gemma 4 cache expects one contiguous document per row at the current length", &[])?;

        Ok(Self { lengths: Add::add(&self.lengths, &count)?, layers: self.layers.clone() })
    }

    /// Writes the surviving tokens of a chunk to their final slots. The index `-1` drops padding and positions
    /// evicted by later tokens in this chunk. All remaining indices are unique within a row.
    pub(super) fn store(&mut self, layer: usize, slots: &V, keys: &V, values: &V) -> Result<(), ProgramError> {
        let (old_keys, old_values) = &mut self.layers[layer];
        let dimensions =
            ScatterDimensionNumbers::new(vec![2, 3], vec![1], vec![1]).with_batching_dimensions(vec![0], vec![0]);
        let options = ScatterOptions::new().with_mode(ScatterMode::Drop);
        *old_keys = old_keys.scatter(slots, keys, &dimensions, ScatterReductionKind::Overwrite, &options)?;
        *old_values = old_values.scatter(slots, values, &dimensions, ScatterReductionKind::Overwrite, &options)?;
        Ok(())
    }

    /// Computes the absolute positions of the keys in a local ring before a chunk is appended. A negative
    /// position marks a slot that has never been written.
    pub(super) fn positions(&self, batch: usize, extent: usize) -> Result<V, ProgramError> {
        let latest = Sub::sub(&self.lengths, &self.lengths.fill_like(1i32)?)?.broadcast_to([batch, extent])?;
        let distance = Sub::sub(&latest, &latest.iota_like(1, DataType::I32)?)?;
        let modulus = distance.fill_like(extent as i32)?;
        Sub::sub(&latest, &Rem::rem(&Add::add(&distance, &modulus)?, &modulus)?)
    }

    /// Computes each write slot. The global history also works as a ring because positions cannot exceed capacity.
    pub(super) fn slots(
        &self,
        inputs: &DecoderInputs<V>,
        extent: usize,
        batch: usize,
        length: usize,
    ) -> Result<V, ProgramError> {
        let start = Sub::sub(&self.lengths, &self.lengths.fill_like(extent as i32)?)?;
        let retain = inputs.positions().greater_than_or_equal(&start.broadcast_to([batch, length])?)?;
        let indices = Rem::rem(inputs.positions(), &inputs.positions().fill_like(extent as i32)?)?;
        let slots = And::and(inputs.valid(), &retain)?.select(&indices, &indices.fill_like(-1i32)?)?;
        slots.reshape([batch, length, 1])
    }
}

/// Returns the physical shape for the producer at `layer`.
fn cache_shape(configuration: &Gemma4Configuration, layer: usize, batch: usize, capacity: usize) -> [usize; 4] {
    let extent =
        if configuration.is_local_layer(layer) { capacity.min(configuration.local_window_size()) } else { capacity };
    [batch, extent, configuration.key_value_head_count(layer), configuration.head_size(layer)]
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::gemma::configuration::Gemma4Variant;

    use super::*;

    #[test]
    fn test_gemma_4_cache_zeros() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        for (batch, capacity) in [(0, 6), (2, configuration.maximum_sequence_length() + 1)] {
            assert!(matches!(
                Gemma4Cache::zeros(&configuration, batch, capacity),
                Err(ProgramError::InvalidArgument { message })
                    if message == "Gemma 4 requires a positive batch and cache capacity within the context length",
            ));
        }
        let cache = Gemma4Cache::zeros(&configuration, 2, 6).unwrap();

        // The second pair of layers shares the first pair's keys and values.
        assert_eq!(cache.layers.len(), 2);
        assert_eq!(static_shape(&cache.layers[0].0).unwrap(), [2, 4, 1, 4]);
        assert_eq!(static_shape(&cache.layers[1].0).unwrap(), [2, 6, 1, 8]);
    }

    #[test]
    fn test_gemma_4_cache_lengths() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let cache = Gemma4Cache::zeros(&configuration, 2, 6).unwrap();
        assert_eq!(cache.lengths(), &Array::matrix(2, 1, vec![0i32, 0]).unwrap());
    }
}
