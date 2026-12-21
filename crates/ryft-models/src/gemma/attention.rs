//! Gemma 4 grouped-query attention. Layers of the same kind share position metadata and rotary frequencies. Shared keys
//! and values include the full current chunk even if its oldest positions have already left the cache.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{ArrayMemberType, ArrayOperations, Parameter, ProgramError, Sub};
use ryft_macros::Parameterized;

use crate::attention::AttentionMask;
use crate::cache::KeyValueCacheLayout;
use crate::gemma::Gemma4Cache;
use crate::gemma::configuration::Gemma4Configuration;
use crate::gemma::decoder::normalize;
use crate::layers::{project, rms_norm, rotary_phases, rotate_halves, static_shape};
use crate::parameters::specification;
use crate::{DecoderInputs, DecoderOperations};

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

impl<V: DecoderOperations> Gemma4Attention<V>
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
        let size = configuration.head_size(layer);
        let project_heads =
            |weight: &V, count: usize| project(input, weight, compute)?.reshape([batch, length, count, size]);
        let query = project_heads(&self.query, heads)?;
        let query = positions.rotate(configuration, &query, &self.query_norm)?;

        if let Some((key, gain, value)) = &self.key_value {
            // The tied projection shares its raw output. Only keys receive a learned gain and rotary embedding.
            let key = project_heads(key, keys)?;
            let value = match value {
                Some(value) => project_heads(value, keys)?,
                None => key.clone(),
            };
            let key = positions.rotate(configuration, &key, gain)?;
            let value = rms_norm(&value, None, epsilon)?.convert_element_type(compute)?;
            let (key, value) = match cache {
                None => (key, value),
                Some(cache) => {
                    let slots = positions.slots.as_ref().unwrap();
                    cache.store(configuration, layer, &positions.mask, slots, &key, &value)?
                }
            };
            positions.producer = Some((key, value));
        }

        let (key, value) = positions.producer.as_ref().unwrap();
        let context = positions.mask.attend(
            &query,
            key,
            value,
            1.0,
            positions.window,
            configuration.attention_score_budget(),
            None,
        )?;
        let context = context.reshape([batch, length, heads * size])?;
        project(&context, &self.output, compute)
    }
}

/// Position information and the most recent key/value producer shared by either all local or all global layers.
pub(super) struct Positions<V> {
    /// Number of batch rows.
    batch: usize,

    /// Number of query positions per row.
    length: usize,

    /// Attention mask over the keys that each query can read.
    mask: AttentionMask<V>,

    /// Local attention window, or [`None`] for global layers.
    window: Option<usize>,

    /// Rotary cosine factors of shape `[batch, length, 1, half]`.
    cosine: V,

    /// Rotary sine factors of shape `[batch, length, 1, half]`.
    sine: V,

    /// Cache write slot of each query position, where `-1` drops the position. Only incremental calls have slots.
    slots: Option<V>,

    /// Keys and values of the latest producer of this kind, which consumer layers reuse.
    producer: Option<(V, V)>,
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
        let (cosine, sine) = Self::rotary(configuration, layer, inputs.positions())?;
        let window = local.then(|| configuration.local_window_size());
        let groups = visual_groups.filter(|_| local && configuration.bidirectional_vision());
        let (mask, slots) = Gemma4Cache::attention_mask(configuration, layer, inputs, groups, caches)?;

        Ok(Self { batch, length, mask, window, cosine, sine, slots, producer: None })
    }

    /// Supplies a single assistant query with the most recent local or global producer in a validated cache.
    pub(super) fn from_history(
        target: &Gemma4Configuration,
        cache: &Gemma4Cache<V>,
        local: bool,
        batch: usize,
        valid: &V,
    ) -> Result<Self, ProgramError> {
        let layer = (0..target.history_count()).rfind(|&layer| target.is_local_layer(layer) == local).unwrap();
        let (keys, values) = cache.history(layer);
        let key_count = static_shape(keys)?[1];

        // Each ring has a valid prefix until it fills. After wrapping, every slot is visible. Keys already encode their
        // rotary positions, so their physical order does not affect attention.
        let last = Sub::sub(cache.lengths(), &cache.lengths().one_like()?)?;
        let mask = AttentionMask::prefix(&last, valid, key_count)?;
        let (cosine, sine) = Self::rotary(target, layer, cache.lengths())?;
        let producer = Some((keys.clone(), values.clone()));
        Ok(Self { batch, length: 1, mask, window: None, cosine, sine, slots: None, producer })
    }

    /// Computes rotary factors for a chunk of decoder positions or one assistant position per batch row.
    fn rotary(configuration: &Gemma4Configuration, layer: usize, positions: &V) -> Result<(V, V), ProgramError> {
        // Use the full head width in the frequency denominator. Zero frequencies leave both halves unchanged beyond the
        // rotary fraction.
        let half = configuration.head_size(layer) / 2;
        let active = (half as f64 * configuration.rotary_fraction(layer)) as usize;
        rotary_phases(positions, half, active, configuration.rotary_base(layer), configuration.compute_type())
    }

    /// Normalizes each head, then rotates pairs of coordinates drawn from opposite halves.
    fn rotate(&self, configuration: &Gemma4Configuration, input: &V, gain: &V) -> Result<V, ProgramError> {
        rotate_halves(&normalize(configuration, input, gain)?, &self.cosine, &self.sine)
    }
}
