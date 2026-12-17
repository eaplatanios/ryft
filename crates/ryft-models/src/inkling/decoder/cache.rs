//! Per-visit history and the visibility masks used for full and incremental Inkling 2 attention.

use ryft_core::{
    Add, And, Array, ArrayMemberType, ArrayOperation, ArrayOperations, ArrayType, DataType, EagerContext, Parameter,
    ProgramError, Rem, Sub, Zero,
};

use crate::DecoderInputs;
use crate::inkling::configuration::Inkling2Configuration;
use crate::inkling::decoder::{Inkling2Cache, Inkling2Masks, Inkling2VisitCache};
use crate::layers::{delay, scale, static_shape};
use crate::sequences::validate_array;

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
    /// Returns a [`ProgramError`] for an invalid configuration, empty batch, capacity outside the configured
    /// sequence length limit or an array that cannot be materialized.
    pub fn zeros(configuration: &Inkling2Configuration, batch: usize, capacity: usize) -> Result<Self, ProgramError> {
        configuration
            .validate()
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
        validate_dimensions(configuration, batch, capacity)?;

        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let compute_type = configuration.compute_type();
        let heads = configuration.key_value_head_count();
        let size = configuration.head_size();
        let history = |channels| {
            context.zero(&ArrayType::new_static(compute_type, [batch, configuration.convolution_width() - 1, channels]))
        };

        let schedule = configuration.layer_schedule();
        let window = configuration.local_window_size().min(capacity);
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
        if window < capacity && schedule.iter().any(|&layer| !configuration.is_local_layer(layer)) {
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
}

impl<V: ArrayOperations> Inkling2Cache<V>
where
    V::Type: ArrayMemberType,
{
    /// Validates the cache before any layer can invoke the selected update with an incompatible layout.
    pub(super) fn validate(&self, configuration: &Inkling2Configuration) -> Result<(usize, usize), ProgramError> {
        let schedule = configuration.layer_schedule();
        if self.visits.len() != schedule.len() {
            return Err(ProgramError::InvalidArgument {
                message: "cache does not match the decoder's layer schedule".to_string(),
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
        for (visit, layer) in self.visits.iter().zip(schedule) {
            let capacity = if global.is_some() && configuration.is_local_layer(layer) {
                capacity.min(configuration.local_window_size())
            } else {
                capacity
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
}

impl<V: ArrayOperations> Inkling2Masks<V>
where
    V::Type: ArrayMemberType,
{
    /// Derives the masks of `inputs`.
    pub(super) fn new(configuration: &Inkling2Configuration, inputs: &DecoderInputs<V>) -> Result<Self, ProgramError> {
        let (batch, length) = inputs.validate_documents(configuration.usable_vocabulary_size())?;
        if length > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 input exceeds the configured context".to_string(),
            });
        }

        let pairs = [batch, length, length];
        let delays = (1..configuration.convolution_width())
            .map(|lag| {
                inputs
                    .segments()
                    .equal(&delay(&inputs.segments().reshape([batch, length, 1])?, lag)?.reshape([batch, length])?)?
                    .convert_element_type(DataType::F32)?
                    .reshape([batch, length, 1])
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Positions are within documents, so the backward distance between two positions of one document is the
        // difference of their positions, and it is below the sequence length.
        let query_positions = inputs.positions().reshape([batch, length, 1])?.broadcast_to(pairs)?;
        let key_positions = inputs.positions().reshape([batch, 1, length])?.broadcast_to(pairs)?;
        let distances = Sub::sub(&query_positions, &key_positions)?;
        let causal = distances
            .iota_like(1, DataType::I32)?
            .greater_than_or_equal(&distances.iota_like(2, DataType::I32)?)?;
        let same_document = inputs
            .segments()
            .reshape([batch, length, 1])?
            .broadcast_to(pairs)?
            .equal(&inputs.segments().reshape([batch, 1, length])?.broadcast_to(pairs)?)?;
        let both_valid = And::and(
            &inputs.valid().reshape([batch, length, 1])?.broadcast_to(pairs)?,
            &inputs.valid().reshape([batch, 1, length])?.broadcast_to(pairs)?,
        )?;
        let global = And::and(&And::and(&causal, &same_document)?, &both_valid)?;
        Self::from_distances(configuration, inputs.positions(), inputs.valid(), delays, distances, global)
    }

    /// Computes absolute distances for a prefix or a circular local window. The chunk can wrap more than
    /// once. Only the last write to each physical slot survives, but earlier queries see the original history.
    pub(super) fn step(
        configuration: &Inkling2Configuration,
        lengths: &V,
        active: &V,
        counts: &V,
        capacity: usize,
        circular: bool,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(active)?;
        let (batch, length) = (shape[0], shape[1]);
        let offsets = active.iota_like(1, DataType::I32)?;
        let positions = Add::add(lengths, &offsets)?;
        let positions = active.select(&positions, &offsets.zero_like()?)?;
        let queries = positions.reshape([batch, length, 1])?;
        let slots = queries.broadcast_to([batch, length, capacity])?.iota_like(2, DataType::I32)?;
        let width = lengths.fill_like(capacity as i32)?;
        let mut writes = positions.clone();
        let mut keep = active.clone();

        let (distances, visible) = if circular {
            // Locate each physical slot's most recent absolute position. With a single token the cache can
            // be read after the write. Longer chunks read the original ring followed by the entire chunk.
            let end = if length == 1 {
                positions.clone()
            } else {
                Sub::sub(&lengths.max(&lengths.fill_like(1i32)?)?, &lengths.fill_like(1i32)?)?
            };
            let last_slot = Rem::rem(&end, &width)?.reshape([batch, 1, 1])?;
            let backward = Sub::sub(&last_slot, &slots)?;
            let backward = backward
                .less_than(&backward.zero_like()?)?
                .select(&Add::add(&backward, &width.reshape([batch, 1, 1])?)?, &backward)?;
            let keys = Sub::sub(&end.reshape([batch, 1, 1])?, &backward)?;
            writes = Rem::rem(&positions, &width)?;
            if length == 1 {
                (backward, keys.greater_than_or_equal(&keys.zero_like()?)?)
            } else {
                let retained = Sub::sub(counts, &width)?;
                keep = And::and(active, &offsets.greater_than_or_equal(&retained)?)?;
                let old = And::and(
                    &keys.greater_than_or_equal(&keys.zero_like()?)?,
                    &keys.less_than(&lengths.reshape([batch, 1, 1])?)?,
                )?;
                let new = Sub::sub(&queries, &positions.reshape([batch, 1, length])?)?;
                let causal =
                    And::and(&new.greater_than_or_equal(&new.zero_like()?)?, &active.reshape([batch, 1, length])?)?;
                (Sub::sub(&queries, &keys)?.concatenate_with([&new], 2)?, old.concatenate_with([&causal], 2)?)
            }
        } else {
            let distances = Sub::sub(&queries, &slots)?;
            let visible = distances.greater_than_or_equal(&distances.zero_like()?)?;
            (distances, visible)
        };

        let global = And::and(&active.reshape([batch, length, 1])?, &visible)?;
        let mut masks = Self::from_distances(configuration, &positions, active, Vec::new(), distances, global)?;
        masks.slots = Some(keep.select(&writes, &writes.fill_like(-1i32)?)?);
        if length > 1 {
            masks.history_start = Some(Sub::sub(&counts.fill_like(length as i32)?, counts)?);
        }
        Ok(masks)
    }

    /// Builds the same position scaling, relative table indices and local window in both evaluation modes.
    fn from_distances(
        configuration: &Inkling2Configuration,
        positions: &V,
        valid: &V,
        delays: Vec<V>,
        distances: V,
        global: V,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(&distances)?;
        let (batch, length, key_count) = (shape[0], shape[1], shape[2]);
        let table_extent = configuration.relative_extent().min(key_count);
        let active = valid.reshape([batch * length, 1])?;
        let valid = valid.convert_element_type(DataType::F32)?.reshape([batch, length, 1])?;
        let at_least = |limit: i32| distances.greater_than_or_equal(&distances.fill_like(limit)?);
        let below = |limit: usize| distances.less_than(&distances.fill_like(limit as i32)?);
        let local = And::and(&global, &And::and(&at_least(0)?, &below(configuration.local_window_size())?)?)?;
        let in_band = And::and(&at_least(0)?, &below(configuration.relative_extent())?)?
            .convert_element_type(DataType::F32)?
            .reshape([batch, length, 1, key_count])?;

        let positions = positions.convert_element_type(DataType::F32)?;
        let scaled =
            scale(&Add::add(&positions, &positions.fill_like(1.0f32)?)?, 1.0 / configuration.log_scaling_floor())?;
        let log_scale = scale(&scaled.max(&scaled.fill_like(1.0f32)?)?.log()?, configuration.log_scaling_alpha())?;
        let log_scale = Add::add(&log_scale, &log_scale.fill_like(1.0f32)?)?.reshape([batch, length, 1, 1])?;
        let distances =
            distances.clamp(&distances.fill_like(0i32)?, &distances.fill_like((table_extent - 1) as i32)?)?;
        Ok(Self {
            active,
            valid,
            delays,
            global,
            local,
            distances,
            in_band,
            log_scale,
            table_extent,
            slots: None,
            history_start: None,
        })
    }
}

/// Both newly allocated caches and caches supplied by a caller use signed 32-bit token indices.
fn validate_dimensions(
    configuration: &Inkling2Configuration,
    batch: usize,
    capacity: usize,
) -> Result<(), ProgramError> {
    if batch == 0 || batch > i32::MAX as usize || capacity == 0 || capacity > configuration.maximum_sequence_length() {
        return Err(ProgramError::InvalidArgument {
            message: "expected a positive batch and capacity within the configured sequence length limit".to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Parameterized, Typed};

    use crate::inkling::tests::{test_configuration, test_inputs};

    use super::*;

    #[test]
    fn test_inkling_2_cache_zeros() {
        let configuration = test_configuration().with_compute_type(DataType::BF16);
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

        for (batch, capacity) in [(0, 1), (usize::MAX, 1), (1, 0), (1, configuration.maximum_sequence_length() + 1)] {
            assert!(matches!(
                Inkling2Cache::zeros(&configuration, batch, capacity),
                Err(ProgramError::InvalidArgument { message })
                    if message == "expected a positive batch and capacity within the configured sequence length limit",
            ));
        }
    }

    #[test]
    fn test_inkling_2_cache_lengths() {
        let cache = Inkling2Cache::zeros(&test_configuration(), 3, 1).unwrap();
        assert_eq!(cache.lengths().r#type().as_ref(), &ArrayType::new_static(DataType::I32, [3, 1]));
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), vec![0, 0, 0]);
    }

    #[test]
    fn test_inkling_2_masks_new() {
        let configuration = test_configuration();
        let inputs = test_inputs(&[&vec![1; configuration.maximum_sequence_length() + 1]], 0);
        assert!(matches!(
            Inkling2Masks::new(&configuration, &inputs),
            Err(ProgramError::InvalidArgument { message })
                if message == "Inkling 2 input exceeds the configured context",
        ));
    }
}
