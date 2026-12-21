//! History of each layer visit for incremental Inkling 2 decoding.

use ryft_core::{
    Add, Array, ArrayMemberType, ArrayOperation, ArrayOperations, ArrayType, DataType, EagerContext, Parameter,
    ProgramError, Zero,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::inkling::configuration::Inkling2Configuration;
use crate::layers::static_shape;
use crate::sequences::validate_array;

/// State of fixed capacity for [`Inkling2Model::extend`](crate::Inkling2Model::extend) and
/// [`Inkling2Model::decode_step`](crate::Inkling2Model::decode_step). Each row represents one document. The lengths,
/// cached keys and values, and four convolution histories per layer visit are all ordinary parameters. A staged step
/// can therefore take the cache as an input and return the next cache without reading lengths on the host.
///
/// Every visit has independent state, even when several visits share the same layer weights. A global visit retains the
/// full prefix. Local visits retain the last window in a ring when a global visit is present. Keep a cache with the
/// decoder, weights, configuration and projection policy that produced it. Start a new document with [`Self::zeros`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Cache<P: Parameter> {
    /// Number of consumed tokens per row, including any that left the local attention window.
    lengths: P,

    /// State of the applications in [`Inkling2Configuration::layer_schedule`] order.
    visits: Vec<Inkling2VisitCache<P>>,
}

impl Inkling2Cache<Array> {
    /// Creates an empty host cache. The keys, values and convolution histories use the decoder's compute type.
    ///
    /// # Parameters
    ///
    ///   - `configuration`: Configuration of the decoder.
    ///   - `batch`: Number of independent documents.
    ///   - `capacity`: Maximum number of tokens in each document.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty batch, a capacity outside the configured sequence length limit or an
    /// array that cannot be materialized.
    pub fn zeros(configuration: &Inkling2Configuration, batch: usize, capacity: usize) -> Result<Self, ProgramError> {
        validate_dimensions(configuration, batch, capacity)?;

        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let compute_type = configuration.compute_type();
        let heads = configuration.key_value_head_count();
        let size = configuration.head_size();
        let history = |channels| {
            context.zero(&ArrayType::new_static(compute_type, [batch, configuration.convolution_width() - 1, channels]))
        };

        let schedule = configuration.layer_schedule();
        let keys = context.zero(&ArrayType::new_static(compute_type, [batch, capacity, heads, size]))?;
        let global = Inkling2VisitCache {
            keys: keys.clone(),
            values: keys,
            key_history: history(heads * size)?,
            value_history: history(heads * size)?,
            attention_history: history(configuration.hidden_size())?,
            experts_history: history(configuration.hidden_size())?,
        };

        // A global visit records the overall capacity in its key shape. Keep full capacity throughout for a
        // custom decoder that has only local layers, so the cache needs no additional scalar parameter.
        let mut local = global.clone();
        if let Some(window) = ring_size(configuration, capacity) {
            local.keys = context.zero(&ArrayType::new_static(compute_type, [batch, window, heads, size]))?;
            local.values = local.keys.clone();
        }
        let visits = schedule
            .into_iter()
            .map(|layer| if configuration.is_local_layer(layer) { local.clone() } else { global.clone() })
            .collect();
        Ok(Self { lengths: context.zero(&ArrayType::new_static(DataType::I32, [batch, 1]))?, visits })
    }
}

impl<P: Parameter> Inkling2Cache<P> {
    /// Returns the number of tokens already consumed in each row as an `i32` array of shape `[batch, 1]`.
    #[inline]
    pub fn lengths(&self) -> &P {
        &self.lengths
    }

    /// Returns the state of every layer visit in [`Inkling2Configuration::layer_schedule`] order.
    #[inline]
    pub(super) fn visits(&self) -> &[Inkling2VisitCache<P>] {
        &self.visits
    }

    /// Returns the mutable state of the layer visit at index `visit` of the schedule.
    #[inline]
    pub(super) fn visit_mut(&mut self, visit: usize) -> &mut Inkling2VisitCache<P> {
        &mut self.visits[visit]
    }
}

impl<V: ArrayOperations> Inkling2Cache<V>
where
    V::Type: ArrayMemberType,
{
    /// Validates the cache before any layer can invoke the selected update with an incompatible layout, and returns
    /// its batch size and the capacity of its global visits.
    pub(super) fn validate(&self, configuration: &Inkling2Configuration) -> Result<(usize, usize), ProgramError> {
        let schedule = configuration.layer_schedule();
        if self.visits.len() != schedule.len() {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 cache does not match the configuration".to_string(),
            });
        }

        let heads = configuration.key_value_head_count();
        let size = configuration.head_size();
        let global = schedule.iter().position(|&layer| !configuration.is_local_layer(layer));
        let shape = static_shape(&self.visits[global.unwrap_or(0)].keys)?;
        let &[batch, capacity, _, _] = shape.as_slice() else {
            return Err(ProgramError::InvalidArgument { message: "expected rank-4 cached keys".to_string() });
        };
        validate_dimensions(configuration, batch, capacity)?;

        validate_array(&self.lengths, "lengths", DataType::I32, &[batch, 1])?;
        let compute_type = configuration.compute_type();
        let lags = configuration.convolution_width() - 1;
        let hidden = configuration.hidden_size();
        let ring = ring_size(configuration, capacity);
        for (visit, layer) in self.visits.iter().zip(schedule) {
            let capacity = match ring {
                Some(window) if configuration.is_local_layer(layer) => window,
                _ => capacity,
            };
            validate_array(&visit.keys, "keys", compute_type, &[batch, capacity, heads, size])?;
            validate_array(&visit.values, "values", compute_type, &[batch, capacity, heads, size])?;
            validate_array(&visit.key_history, "key history", compute_type, &[batch, lags, heads * size])?;
            validate_array(&visit.value_history, "value history", compute_type, &[batch, lags, heads * size])?;
            validate_array(&visit.attention_history, "attention history", compute_type, &[batch, lags, hidden])?;
            validate_array(&visit.experts_history, "expert history", compute_type, &[batch, lags, hidden])?;
        }
        Ok((batch, capacity))
    }

    /// Adds the `i32` token `counts` of shape `[batch, 1]` to the lengths after every layer visit has completed.
    pub(super) fn advance_lengths(&mut self, counts: &V) -> Result<(), ProgramError> {
        self.lengths = Add::add(&self.lengths, counts)?;
        Ok(())
    }
}

/// Cache of one layer visit. Histories contain the inputs of the convolutions from newest to oldest. The keys and
/// values hold the vectors after the convolution, followed by clipping and normalization respectively.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2VisitCache<P: Parameter> {
    /// Keys of shape `[batch, slots, key_value_heads, head_size]`. Local visits use a circular window of slots.
    keys: P,

    /// Values in the same order as the keys.
    values: P,

    /// Previous inputs to the key convolution.
    key_history: P,

    /// Previous inputs to the value convolution.
    value_history: P,

    /// Previous inputs to the attention output convolution.
    attention_history: P,

    /// Previous inputs to the expert output convolution.
    experts_history: P,
}

impl<P: Parameter> Inkling2VisitCache<P> {
    /// Returns the cached keys.
    #[inline]
    pub(super) fn keys(&self) -> &P {
        &self.keys
    }

    /// Returns the cached values.
    #[inline]
    pub(super) fn values(&self) -> &P {
        &self.values
    }

    /// Returns the mutable previous inputs to the key convolution.
    #[inline]
    pub(super) fn key_history_mut(&mut self) -> &mut P {
        &mut self.key_history
    }

    /// Returns the mutable previous inputs to the value convolution.
    #[inline]
    pub(super) fn value_history_mut(&mut self) -> &mut P {
        &mut self.value_history
    }

    /// Returns the mutable previous inputs to the attention output convolution.
    #[inline]
    pub(super) fn attention_history_mut(&mut self) -> &mut P {
        &mut self.attention_history
    }

    /// Returns the mutable previous inputs to the expert output convolution.
    #[inline]
    pub(super) fn experts_history_mut(&mut self) -> &mut P {
        &mut self.experts_history
    }

    /// Replaces the cached keys and values with arrays of the same types.
    #[inline]
    pub(super) fn replace_keys_and_values(&mut self, keys: P, values: P) {
        self.keys = keys;
        self.values = values;
    }
}

/// Validates that `batch` is positive and fits in `i32` and that `capacity` is positive and within the configured
/// sequence length limit, because both newly allocated caches and caches supplied by a caller use `i32` token indices.
fn validate_dimensions(
    configuration: &Inkling2Configuration,
    batch: usize,
    capacity: usize,
) -> Result<(), ProgramError> {
    let maximum = configuration.maximum_sequence_length();
    if batch == 0 || batch > i32::MAX as usize || capacity == 0 || capacity > maximum {
        return Err(ProgramError::InvalidArgument {
            message: format!(
                "expected a positive `i32` batch and a capacity in `1..={maximum}` but got `{batch}` and \
                 `{capacity}`",
            ),
        });
    }
    Ok(())
}

/// Returns the slot count of the local visits of a cache of `capacity` slots when they keep a ring, or [`None`] when
/// every visit keeps the full capacity. Local visits keep a ring only when the local window is shorter than the
/// capacity and the decoder has a global layer whose cached keys record the capacity.
pub(super) fn ring_size(configuration: &Inkling2Configuration, capacity: usize) -> Option<usize> {
    let window = configuration.local_window_size();
    let global = (0..configuration.layer_count()).any(|layer| !configuration.is_local_layer(layer));
    (window < capacity && global).then_some(window)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Parameterized, Typed};

    use crate::inkling::tests::test_configuration;

    use super::*;

    #[test]
    fn test_inkling_2_cache_zeros() {
        let configuration = test_configuration().with_compute_type(DataType::BF16).unwrap();
        let cache = Inkling2Cache::zeros(&configuration, 2, 7).unwrap();
        assert_eq!(cache.visits.len(), 12);
        assert_eq!(cache.parameters().count(), 1 + 12 * 6);
        assert!(cache.parameters().all(|array| array.logical_bytes().iter().all(|byte| *byte == 0)));
        let visit = &cache.visits[0];
        assert_eq!(visit.keys.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2, 4, 2, 8]));
        assert_eq!(cache.visits[1].keys.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2, 7, 2, 8]));
        assert_eq!(visit.values.r#type(), visit.keys.r#type());
        assert_eq!(visit.key_history.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2, 3, 16]));
        assert_eq!(visit.value_history.r#type(), visit.key_history.r#type());
        assert_eq!(visit.attention_history.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2, 3, 32]));
        assert_eq!(visit.experts_history.r#type(), visit.attention_history.r#type());

        let maximum = configuration.maximum_sequence_length();
        for (batch, capacity) in [(0, 1), (usize::MAX, 1), (1, 0), (1, maximum + 1)] {
            let expected = format!(
                "expected a positive `i32` batch and a capacity in `1..={maximum}` but got `{batch}` and \
                 `{capacity}`",
            );
            assert!(matches!(
                Inkling2Cache::zeros(&configuration, batch, capacity),
                Err(ProgramError::InvalidArgument { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_inkling_2_cache_lengths() {
        let cache = Inkling2Cache::zeros(&test_configuration(), 3, 1).unwrap();
        assert_eq!(cache.lengths().r#type().as_ref(), &ArrayType::new_static(DataType::I32, [3, 1]));
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), vec![0, 0, 0]);
    }
}
