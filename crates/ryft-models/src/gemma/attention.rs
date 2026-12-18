//! Gemma 4 grouped-query attention. Layers of the same kind share position metadata and rotary frequencies.
//! Shared keys and values include the full current chunk even if its oldest positions have already left the cache.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{Add, ArrayMemberType, ArrayOperations, DataType, Div, Mul, Parameter, ProgramError, Sub};
use ryft_macros::Parameterized;

use crate::DecoderInputs;
use crate::attention::AttentionMask;
use crate::gemma::cache::Gemma4Cache;
use crate::gemma::configuration::Gemma4Configuration;
use crate::gemma::decoder::specification;
use crate::layers::{linear, rms_norm, scale, static_shape};

/// Query and output projections and the optional key and value producer of an attention layer.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4Attention<P: Parameter> {
    /// Query projection.
    query: P,

    /// Query normalization gain shared across heads.
    query_norm: P,

    /// Key projection, gain and optionally a separate value projection. Reuse layers omit all three.
    key_value: Option<(P, P, Option<P>)>,

    /// Projection from concatenated attention heads back to residual width.
    output: P,
}

impl Gemma4Attention<ArraySpecification> {
    /// Computes the layer's projection widths independently for local and global heads.
    pub(super) fn specification(configuration: &Gemma4Configuration, layer: usize, prefix: &str) -> Self {
        let size = configuration.head_size(layer);
        let width = configuration.hidden_size();
        let queries = configuration.head_count() * size;
        let keys = configuration.key_value_head_count(layer) * size;
        Self {
            query: specification(prefix, "self_attn.q_proj.weight", &[queries, width]),
            query_norm: specification(prefix, "self_attn.q_norm.weight", &[size]),
            key_value: configuration.shared_layer(layer).is_none().then(|| {
                (
                    specification(prefix, "self_attn.k_proj.weight", &[keys, width]),
                    specification(prefix, "self_attn.k_norm.weight", &[size]),
                    (!configuration.key_equals_value(layer))
                        .then(|| specification(prefix, "self_attn.v_proj.weight", &[keys, width])),
                )
            }),
            output: specification(prefix, "self_attn.o_proj.weight", &[width, queries]),
        }
    }
}

impl<V: ArrayOperations> Gemma4Attention<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies unit-scale grouped attention and retains only the latest producer of each kind for later reuse.
    pub(super) fn forward(
        &self,
        configuration: &Gemma4Configuration,
        layer: usize,
        input: &V,
        positions: &mut Positions<V>,
        cache: Option<&mut Gemma4Cache<V>>,
    ) -> Result<V, ProgramError> {
        let compute = configuration.compute_type();
        let epsilon = configuration.normalization_epsilon();
        let (batch, length) = (positions.batch, positions.length);
        let heads = configuration.head_count();
        let keys = configuration.key_value_head_count(layer);
        let group = heads / keys;
        let size = configuration.head_size(layer);
        let project = |weight: &V, count: usize| {
            linear(input, weight, compute, DataType::F32)?
                .convert_element_type(compute)?
                .reshape([batch, length, count, size])
        };
        let query = project(&self.query, heads)?;
        let query = positions.rotate(&query, &self.query_norm, epsilon, compute)?;

        if let Some((key, gain, value)) = &self.key_value {
            // The tied projection shares its raw output. Only keys receive a learned gain and rotary embedding.
            let key = project(key, keys)?;
            let value = match value {
                Some(value) => project(value, keys)?,
                None => key.clone(),
            };
            let key = positions.rotate(&key, gain, epsilon, compute)?;
            let value = rms_norm(&value, None, epsilon)?.convert_element_type(compute)?;
            let (key, value) = match cache {
                None => (key, value),
                Some(cache) if length == 1 || !configuration.is_local_layer(layer) => {
                    // No query needs a key evicted by this write. Attend directly to the updated histories.
                    cache.store(layer, positions.slots.as_ref().unwrap(), &key, &value)?;
                    cache.history(layer).unwrap().clone()
                }
                Some(cache) => {
                    let (old_keys, old_values) = cache.history(layer).unwrap();
                    let all_keys = old_keys.concatenate_with([&key], 1)?;
                    let all_values = old_values.concatenate_with([&value], 1)?;
                    cache.store(layer, positions.slots.as_ref().unwrap(), &key, &value)?;
                    (all_keys, all_values)
                }
            };
            positions.producer = Some((layer, key, value));
        }

        let (producer, key, value) = positions.producer.as_ref().unwrap();

        // An assistant's producer lives in the target, whose layer numbering is independent.
        if configuration.shared_layer(layer) != Some(layer) {
            debug_assert_eq!(*producer, configuration.shared_layer(layer).unwrap_or(layer));
        }
        let query = query.reshape([batch, length, keys, group, size])?;
        let context = positions.mask.attend(&query, key, value, positions.window, |_, scores, _, visible| {
            scores.masked_softmax(&visible, 4)?.convert_element_type(compute)
        })?;
        let context = context.reshape([batch, length, heads * size])?;
        linear(&context, &self.output, compute, DataType::F32)?.convert_element_type(compute)
    }
}

/// Position information and the most recent key/value producer shared by either all local or all global layers.
pub(super) struct Positions<V> {
    /// Valid query rows. Padding must not consume expert capacity.
    valid: V,

    batch: usize,
    length: usize,
    mask: AttentionMask<V>,
    window: Option<usize>,
    cosine: V,
    sine: V,
    slots: Option<V>,
    producer: Option<(usize, V, V)>,
}

impl<V: ArrayOperations> Positions<V>
where
    V::Type: ArrayMemberType,
{
    /// Shares the position metadata across each layer kind. A positive visual group can also admit later visual tokens.
    pub(super) fn new(
        configuration: &Gemma4Configuration,
        layer: usize,
        inputs: &DecoderInputs<V>,
        visual_groups: Option<&V>,
        caches: Option<(&Gemma4Cache<V>, &Gemma4Cache<V>)>,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(inputs.positions())?;
        let (batch, length) = (shape[0], shape[1]);
        let local = configuration.is_local_layer(layer);
        let (cosine, sine) = Self::rotary(configuration, layer, inputs.positions(), batch, length)?;
        let window = local.then(|| configuration.local_window_size());
        let groups = visual_groups.filter(|_| local && configuration.bidirectional_vision());
        let (mask, slots) = match caches {
            None => (AttentionMask::packed(inputs, groups)?, None),
            Some((previous, next)) => {
                let extent = static_shape(&next.history(layer).unwrap().0)?[1];
                let slots = next.slots(inputs, extent, batch, length)?;
                let mask = if local {
                    AttentionMask::ring(inputs.positions(), inputs.valid(), previous.lengths(), extent, groups)?
                } else {
                    AttentionMask::prefix(inputs.positions(), inputs.valid(), extent)?
                };
                (mask, Some(slots))
            }
        };

        Ok(Self { valid: inputs.valid().clone(), batch, length, mask, window, cosine, sine, slots, producer: None })
    }

    /// Supplies a single assistant query with the most recent local or global producer in a validated cache.
    pub(super) fn from_history(
        target: &Gemma4Configuration,
        cache: &Gemma4Cache<V>,
        local: bool,
        batch: usize,
        valid: V,
    ) -> Result<Self, ProgramError> {
        let layer = (0..target.producer_count()).rfind(|&layer| target.is_local_layer(layer) == local).unwrap();
        let (keys, values) = cache.history(layer).unwrap();
        let key_count = static_shape(keys)?[1];

        // Each ring has a valid prefix until it fills. After wrapping, every slot is visible. Keys already
        // encode their rotary positions, so their physical order does not affect attention.
        let last = Sub::sub(cache.lengths(), &cache.lengths().one_like()?)?;
        let mask = AttentionMask::prefix(&last, &valid, key_count)?;
        let (cosine, sine) = Self::rotary(target, layer, cache.lengths(), batch, 1)?;
        let producer = Some((layer, keys.clone(), values.clone()));
        Ok(Self { valid, batch, length: 1, mask, window: None, cosine, sine, slots: None, producer })
    }

    /// Returns the active token mask shared with the expert router.
    pub(super) fn valid(&self) -> &V {
        &self.valid
    }

    /// Computes rotary factors for a chunk of decoder positions or one assistant position per batch row.
    fn rotary(
        configuration: &Gemma4Configuration,
        layer: usize,
        positions: &V,
        batch: usize,
        length: usize,
    ) -> Result<(V, V), ProgramError> {
        // Use the full head width in the frequency denominator. Zero frequencies leave both halves unchanged
        // beyond the rotary fraction.
        let half = configuration.head_size(layer) / 2;
        let active = (half as f64 * configuration.rotary_fraction(layer)) as usize;
        let indices = positions
            .slice_axis(0, 0, 1, 1)?
            .slice_axis(1, 0, 1, 1)?
            .reshape([1])?
            .broadcast_to([half])?
            .iota_like(0, DataType::F32)?;
        let base = indices.fill_like(configuration.rotary_base(layer))?;
        let frequency = Div::div(&indices.one_like()?, &base.pow(&scale(&indices, 1.0 / half as f64)?)?)?;
        let frequency =
            indices.less_than(&indices.fill_like(active as f32)?)?.select(&frequency, &frequency.zero_like()?)?;
        let angles =
            Mul::mul(&positions.convert_element_type(DataType::F32)?.reshape([batch, length, 1, 1])?, &frequency)?;
        let cosine = angles.cos()?.convert_element_type(configuration.compute_type())?;
        let sine = angles.sin()?.convert_element_type(configuration.compute_type())?;
        Ok((cosine, sine))
    }

    /// Normalizes each head, then rotates pairs of coordinates drawn from opposite halves.
    fn rotate(&self, input: &V, gain: &V, epsilon: f64, compute: DataType) -> Result<V, ProgramError> {
        let input =
            rms_norm(input, Some(&gain.convert_element_type(compute)?), epsilon)?.convert_element_type(compute)?;
        let half = static_shape(&self.cosine)?[3];
        let first = input.slice_axis(3, 0, half, 1)?;
        let second = input.slice_axis(3, half, half * 2, 1)?;
        let left = Sub::sub(&Mul::mul(&first, &self.cosine)?, &Mul::mul(&second, &self.sine)?)?;
        let right = Add::add(&Mul::mul(&second, &self.cosine)?, &Mul::mul(&first, &self.sine)?)?;
        left.concatenate_with([&right], 3)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::gemma::configuration::Gemma4Variant;

    use super::*;

    #[test]
    fn test_positions_rotary() {
        // A reduced global head rotates only one pair, so use the release width to check the exponent and
        // the transition to the unrotated tail at the end of the first quarter.
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B).with_compute_type(DataType::F32).unwrap();
        let positions = Array::matrix(1, 1, vec![8192i32]).unwrap();
        let (cosine, sine) = Positions::rotary(&configuration, 5, &positions, 1, 1).unwrap();
        let cosine = cosine.elements::<f32>().unwrap();
        let sine = sine.elements::<f32>().unwrap();
        assert_eq!(cosine.len(), 256);
        for index in [0, 32, 63] {
            let angle = 8192.0 / 1_000_000f32.powf(index as f32 / 256.0);
            assert!((cosine[index] - angle.cos()).abs() < 1e-4);
            assert!((sine[index] - angle.sin()).abs() < 1e-4);
        }
        assert_eq!(&cosine[64..], &[1.0; 192]);
        assert_eq!(&sine[64..], &[0.0; 192]);
    }
}
