//! State of fixed capacity for incremental Mistral 5 decoding.

use ryft_core::{
    Array, ArrayMemberType, ArrayOperation, ArrayOperations, ArrayType, DataType, EagerContext, Parameter,
    ProgramError, Zero,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::DecoderInputs;
use crate::cache::{KeyValueCache, write_history};
use crate::layers::static_shape;
use crate::mistral::configuration::Mistral5Configuration;

/// State of fixed capacity for [`Mistral5Model::extend`](crate::Mistral5Model::extend). Each row represents one
/// document. The cache holds the keys, values and indexer keys of every sparse attention block, and the convolution
/// history and the recurrent state of every DeltaProduct block. All of them are ordinary parameters, so a staged step
/// can take the cache as an input and return the next cache without reading lengths on the host.
///
/// Keep a cache with the decoder, weights and configuration that produced it. Start a new document with
/// [`Self::zeros`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Cache<P: Parameter> {
    /// Lengths and the keys and values of the sparse attention blocks, in block order.
    keys: KeyValueCache<P>,

    /// Indexer keys of the sparse attention blocks, in block order, each of shape
    /// `[batch, capacity, 1, indexer_head_size]` in the compute type.
    indexer_keys: Vec<P>,

    /// Convolution histories of the DeltaProduct blocks, in block order, each of shape `[batch, width − 1, channels]`
    /// in the compute type with the oldest input first.
    histories: Vec<P>,

    /// Recurrent states of the DeltaProduct blocks, in block order, each of shape
    /// `[batch, heads, value_size, key_size]` in `F32`.
    states: Vec<P>,
}

impl Mistral5Cache<Array> {
    /// Creates an empty host cache.
    ///
    /// # Parameters
    ///
    ///   - `configuration`: Configuration of the decoder.
    ///   - `batch`: Number of independent documents.
    ///   - `capacity`: Maximum number of tokens in each document.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty batch, a capacity outside the configured context, a decoder without a
    /// sparse attention block or an allocation error.
    pub fn zeros(configuration: &Mistral5Configuration, batch: usize, capacity: usize) -> Result<Self, ProgramError> {
        let keys = KeyValueCache::zeros(configuration, batch, capacity)?;
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let compute_type = configuration.compute_type();
        let zero = |data_type, shape: &[usize]| context.zero(&ArrayType::new_static(data_type, shape.to_vec()));
        let (indexer_shape, history_shape, state_shape) = state_shapes(configuration, batch, capacity);

        let indexer_key = zero(compute_type, &indexer_shape)?;
        let history = zero(compute_type, &history_shape)?;
        let state = zero(DataType::F32, &state_shape)?;
        Ok(Self {
            keys,
            indexer_keys: vec![indexer_key; configuration.attention_count()],
            histories: vec![history; configuration.delta_product_count()],
            states: vec![state; configuration.delta_product_count()],
        })
    }
}

impl<P: Parameter> Mistral5Cache<P> {
    /// Returns the number of tokens already consumed in each row as an `i32` array of shape `[batch, 1]`.
    #[inline]
    pub fn lengths(&self) -> &P {
        self.keys.lengths()
    }

    /// Returns the lengths and the keys and values of the sparse attention blocks.
    #[inline]
    pub(super) fn keys(&self) -> &KeyValueCache<P> {
        &self.keys
    }

    /// Returns the mutable lengths and keys and values of the sparse attention blocks.
    #[inline]
    pub(super) fn keys_mut(&mut self) -> &mut KeyValueCache<P> {
        &mut self.keys
    }

    /// Returns the mutable convolution history and recurrent state of the DeltaProduct block at `index` among the
    /// DeltaProduct blocks.
    #[inline]
    pub(super) fn state_mut(&mut self, index: usize) -> (&mut P, &mut P) {
        (&mut self.histories[index], &mut self.states[index])
    }
}

impl<V: ArrayOperations> Mistral5Cache<V>
where
    V::Type: ArrayMemberType,
{
    /// Validates the cache against the configuration and a chunk of `inputs` of shape `[batch, length]`, then returns a
    /// copy with the new lengths. The caller fills the keys and states of the copy.
    pub(super) fn advance(
        &self,
        configuration: &Mistral5Configuration,
        inputs: &DecoderInputs<V>,
        batch: usize,
        length: usize,
    ) -> Result<Self, ProgramError> {
        let keys = self.keys.advance(configuration, inputs, batch, length)?;
        let capacity = static_shape(&keys.history(0).0)?[1];
        let compute_type = configuration.compute_type();
        let (indexer_shape, history_shape, state_shape) = state_shapes(configuration, batch, capacity);
        let matches = |array: &V, data_type: DataType, shape: &[usize]| -> Result<bool, ProgramError> {
            Ok(array.r#type().as_array_type()?.data_type() == data_type && static_shape(array)? == shape)
        };

        let mut valid = self.indexer_keys.len() == configuration.attention_count()
            && self.histories.len() == configuration.delta_product_count()
            && self.states.len() == configuration.delta_product_count();
        for array in &self.indexer_keys {
            valid &= matches(array, compute_type, &indexer_shape)?;
        }
        for (history, state) in self.histories.iter().zip(&self.states) {
            valid &= matches(history, compute_type, &history_shape)? && matches(state, DataType::F32, &state_shape)?;
        }
        if !valid {
            return Err(ProgramError::InvalidArgument {
                message: "Mistral 5 cache does not match the configuration and input batch".to_string(),
            });
        }
        Ok(Self { keys, ..self.clone() })
    }

    /// Writes the indexer `keys` of a chunk, of shape `[batch, length, 1, indexer_head_size]`, to the slots of the
    /// sparse attention block at `index` among the sparse attention blocks, and returns the updated indexer keys.
    pub(super) fn store_indexer_keys(&mut self, index: usize, slots: &V, keys: &V) -> Result<V, ProgramError> {
        self.indexer_keys[index] = write_history(&self.indexer_keys[index], slots, keys)?;
        Ok(self.indexer_keys[index].clone())
    }
}

/// Returns the shapes of the indexer keys of a sparse attention block and of the convolution history and the recurrent
/// state of a DeltaProduct block.
fn state_shapes(
    configuration: &Mistral5Configuration,
    batch: usize,
    capacity: usize,
) -> ([usize; 4], [usize; 3], [usize; 4]) {
    let (heads, value_size, key_size) =
        (configuration.delta_head_count(), configuration.delta_value_size(), configuration.delta_key_size());
    (
        [batch, capacity, 1, configuration.indexer_head_size()],
        [batch, configuration.convolution_width() - 1, configuration.convolution_channels()],
        [batch, heads, value_size, key_size],
    )
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Reshape, Typed};

    use super::*;

    #[test]
    fn test_mistral_5_cache_zeros() {
        let configuration = Mistral5Configuration::reduced();
        let cache = Mistral5Cache::zeros(&configuration, 2, 8).unwrap();
        assert_eq!(cache.indexer_keys.len(), 1);
        assert_eq!(static_shape(&cache.indexer_keys[0]).unwrap(), [2, 8, 1, 4]);
        assert_eq!(cache.histories.len(), 3);
        assert_eq!(static_shape(&cache.histories[0]).unwrap(), [2, 3, configuration.convolution_channels()]);
        assert_eq!(cache.states[0].r#type().as_array_type().unwrap().data_type(), DataType::F32);
        assert_eq!(static_shape(&cache.states[0]).unwrap(), [2, 2, 2, 4]);

        assert!(matches!(
            Mistral5Cache::zeros(&configuration, 1, 65),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a positive `i32` batch and a capacity in `1..=64` but got `1` and `65`",
        ));
    }

    #[test]
    fn test_mistral_5_cache_lengths() {
        let cache = Mistral5Cache::zeros(&Mistral5Configuration::reduced(), 2, 8).unwrap();
        assert_eq!(cache.lengths(), &Array::matrix(2, 1, vec![0i32, 0]).unwrap());
    }

    #[test]
    fn test_mistral_5_cache_advance() {
        let configuration = Mistral5Configuration::reduced();
        let cache = Mistral5Cache::zeros(&configuration, 1, 8).unwrap();
        let inputs = DecoderInputs::new(
            Array::matrix(1, 3, vec![1i32, 2, 0]).unwrap(),
            Array::matrix(1, 3, vec![0i32, 1, 0]).unwrap(),
            Array::matrix(1, 3, vec![0i32, 0, 0]).unwrap(),
            Array::matrix(1, 3, vec![true, true, false]).unwrap(),
        );
        let next = cache.advance(&configuration, &inputs, 1, 3).unwrap();
        assert_eq!(next.lengths(), &Array::matrix(1, 1, vec![2i32]).unwrap());
        assert_eq!(next.states, cache.states);

        let mut invalid = cache.clone();
        invalid.states.pop();
        assert!(matches!(
            invalid.advance(&configuration, &inputs, 1, 3),
            Err(ProgramError::InvalidArgument { message })
                if message == "Mistral 5 cache does not match the configuration and input batch",
        ));
    }

    #[test]
    fn test_mistral_5_cache_store_indexer_keys() {
        let configuration = Mistral5Configuration::reduced();
        let mut cache = Mistral5Cache::zeros(&configuration, 1, 2).unwrap();
        let keys = Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap().reshape([1, 1, 1, 4]).unwrap();
        let slots = Array::vector(vec![1i32]).unwrap().reshape([1, 1, 1]).unwrap();
        let stored = cache.store_indexer_keys(0, &slots, &keys).unwrap();
        assert_eq!(stored.elements::<f32>().unwrap(), [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cache.indexer_keys[0], stored);
    }
}
