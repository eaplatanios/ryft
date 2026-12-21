//! Muse Glimmer 1.5 grouped-query attention with normalized queries and keys and a gated output. Layers of the same
//! kind share position metadata. Only local layers rotate their queries and keys.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{ArrayMemberType, ArrayOperations, Mul, Parameter, ProgramError};
use ryft_macros::Parameterized;

use crate::attention::AttentionMask;
use crate::layers::{project, rms_norm, rotary_phases, rotate_halves, static_shape};
use crate::muse::MuseGlimmer1_5Cache;
use crate::muse::configuration::MuseGlimmer1_5Configuration;
use crate::parameters::specification;
use crate::{DecoderInputs, DecoderOperations};

/// Query, key, value, gate and output projections of an attention layer. Queries and keys are normalized without a
/// learned gain, so the layer has no normalization parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct MuseGlimmer1_5Attention<P: Parameter> {
    /// Query projection.
    query: P,

    /// Key projection.
    key: P,

    /// Value projection.
    value: P,

    /// Projection of the layer input to the sigmoid gate of each concatenated attention channel.
    gate: P,

    /// Projection from gated, concatenated attention heads back to residual width.
    output: P,
}

impl MuseGlimmer1_5Attention<ArraySpecification> {
    /// Describes the projections of one layer, which have the same widths in local and global layers.
    pub(super) fn specification(configuration: &MuseGlimmer1_5Configuration, prefix: &str) -> Self {
        let width = configuration.hidden_size();
        let queries = configuration.head_count() * configuration.head_size();
        let keys = configuration.key_value_head_count() * configuration.head_size();
        Self {
            query: specification(prefix, "self_attn.q_proj.weight", &[queries, width]),
            key: specification(prefix, "self_attn.k_proj.weight", &[keys, width]),
            value: specification(prefix, "self_attn.v_proj.weight", &[keys, width]),
            gate: specification(prefix, "self_attn.gate_proj.weight", &[queries, width]),
            output: specification(prefix, "self_attn.o_proj.weight", &[width, queries]),
        }
    }
}

impl<V: DecoderOperations> MuseGlimmer1_5Attention<V>
where
    V::Type: ArrayMemberType,
{
    /// Attends from the normalized layer `input` and stores the layer's keys and values in `cache` if one is provided.
    /// The query scale enters through the score scale instead of multiplying the queries.
    pub(super) fn forward(
        &self,
        configuration: &MuseGlimmer1_5Configuration,
        layer: usize,
        input: &V,
        positions: &Positions<V>,
        cache: Option<&mut MuseGlimmer1_5Cache<V>>,
    ) -> Result<V, ProgramError> {
        let compute = configuration.compute_type();
        let epsilon = configuration.normalization_epsilon();
        let (batch, length) = (positions.batch, positions.length);
        let heads = configuration.head_count();
        let keys = configuration.key_value_head_count();
        let size = configuration.head_size();
        let project_heads =
            |weight: &V, count: usize| project(input, weight, compute)?.reshape([batch, length, count, size]);
        let query = rms_norm(&project_heads(&self.query, heads)?, None, epsilon)?.convert_element_type(compute)?;
        let key = rms_norm(&project_heads(&self.key, keys)?, None, epsilon)?.convert_element_type(compute)?;
        let value = project_heads(&self.value, keys)?;

        // Global layers have no position embedding, so their attention depends on positions only through the mask.
        let (query, key) = match &positions.rotary {
            Some((cosine, sine)) => (rotate_halves(&query, cosine, sine)?, rotate_halves(&key, cosine, sine)?),
            None => (query, key),
        };
        let (key, value) = match cache {
            None => (key, value),
            Some(cache) => {
                let slots = positions.slots.as_ref().unwrap();
                cache.store(configuration, layer, &positions.mask, slots, &key, &value)?
            }
        };

        let context = positions.mask.attend(
            &query,
            &key,
            &value,
            configuration.query_scale() / (size as f64).sqrt(),
            positions.window,
            configuration.attention_score_budget(),
            None,
        )?;
        let context = context.reshape([batch, length, heads * size])?;
        let gate = project(input, &self.gate, compute)?.logistic()?;
        project(&Mul::mul(&context, &gate)?, &self.output, compute)
    }
}

/// Position information shared by either all local or all global layers.
pub(super) struct Positions<V> {
    /// Number of batch rows.
    batch: usize,

    /// Number of query positions per row.
    length: usize,

    /// Attention mask over the keys that each query can read.
    mask: AttentionMask<V>,

    /// Local attention window, or [`None`] for global layers.
    window: Option<usize>,

    /// Rotary cosine and sine factors of shape `[batch, length, 1, head_size / 2]`, or [`None`] for global layers.
    rotary: Option<(V, V)>,

    /// Cache write slot of each query position, where `-1` drops the position. Only incremental calls have slots.
    slots: Option<V>,
}

impl<V: ArrayOperations> Positions<V>
where
    V::Type: ArrayMemberType,
{
    /// Computes the position metadata of the kind of `layer` once for all layers of that kind.
    pub(super) fn new(
        configuration: &MuseGlimmer1_5Configuration,
        layer: usize,
        inputs: &DecoderInputs<V>,
        caches: Option<(&MuseGlimmer1_5Cache<V>, &MuseGlimmer1_5Cache<V>)>,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(inputs.positions())?;
        let (batch, length) = (shape[0], shape[1]);
        let local = configuration.is_local_layer(layer);
        let window = local.then(|| configuration.local_window_size());

        // Every pair of coordinates rotates, using the full head width in the frequency denominator.
        let half = configuration.head_size() / 2;
        let rotary = local
            .then(|| {
                rotary_phases(inputs.positions(), half, half, configuration.rotary_base(), configuration.compute_type())
            })
            .transpose()?;
        let (mask, slots) = MuseGlimmer1_5Cache::attention_mask(configuration, layer, inputs, None, caches)?;

        Ok(Self { batch, length, mask, window, rotary, slots })
    }
}
