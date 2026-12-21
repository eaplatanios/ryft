//! Muse Glimmer 1.5 text decoder, including its normalized embedding and its separate, scaled output projection.
//!
//! Use [`MuseGlimmer1_5Configuration::bind`] to check a parameterized structure against a configuration. Training and
//! incremental evaluation use the same layers. Only incremental calls carry a [`MuseGlimmer1_5Cache`].

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, Array, ArrayMemberType, ArrayOperations, DataType, GatherMode, Mul, Parameter, Parameterized, ProgramError,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::layers::{project, rms_norm, scale, silu, static_shape};
use crate::muse::MuseGlimmer1_5Cache;
use crate::muse::attention::{MuseGlimmer1_5Attention, Positions};
use crate::muse::configuration::MuseGlimmer1_5Configuration;
use crate::parameters::{random_array, specification, validate_bound_parameters};
use crate::sequences::{prepare_embeddings, validate_array, validate_indices};
use crate::{DecoderInputs, DecoderOperations, Targets, scoring};

/// Physical Muse Glimmer 1.5 weights. The embedding and the output projection are separate parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct MuseGlimmer1_5Decoder<P: Parameter> {
    /// Input token table, without the normalization that follows every lookup.
    embedding: P,

    /// Decoder layers.
    layers: Vec<MuseGlimmer1_5Layer<P>>,

    /// Final normalization gain, which scales the normalized states directly.
    output_norm: P,

    /// Output projection onto the vocabulary.
    unembedding: P,
}

/// Attention and feed-forward weights of one decoder layer. Each normalization scales by one plus its stored offset.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct MuseGlimmer1_5Layer<P: Parameter> {
    /// Normalization offset of the attention input.
    input_norm: P,

    /// Self-attention weights.
    attention: MuseGlimmer1_5Attention<P>,

    /// Normalization offset of the attention output.
    attention_norm: P,

    /// Normalization offset of the feed-forward input.
    feed_forward_norm: P,

    /// Gate projection of the feed-forward layer.
    gate: P,

    /// Up projection of the feed-forward layer.
    up: P,

    /// Down projection of the feed-forward layer.
    down: P,

    /// Normalization offset of the feed-forward output.
    output_norm: P,
}

impl MuseGlimmer1_5Decoder<ArraySpecification> {
    /// Returns the names and shapes of the decoder's `F32` master parameters.
    pub fn specification(configuration: &MuseGlimmer1_5Configuration) -> Self {
        let width = configuration.hidden_size();
        let vocabulary = configuration.vocabulary_size();
        let prefix = "model.language_model";
        Self {
            embedding: specification(prefix, "embed_tokens.weight", &[vocabulary, width]),
            layers: (0..configuration.layer_count())
                .map(|layer| MuseGlimmer1_5Layer::specification(configuration, &format!("{prefix}.layers.{layer}")))
                .collect(),
            output_norm: specification(prefix, "norm.weight", &[width]),
            unembedding: specification("lm_head", "weight", &[vocabulary, width]),
        }
    }
}

impl MuseGlimmer1_5Decoder<Array> {
    /// Generates deterministic `F32` parameters for testing and experiments. Normalization offsets start at zero and
    /// the final gain at one, as in the release's initialization. Matrices use independent uniform streams keyed by
    /// checkpoint name and `seed`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a parameter cannot be materialized on the host.
    pub fn random(configuration: &MuseGlimmer1_5Configuration, seed: u64) -> Result<Self, ProgramError> {
        MuseGlimmer1_5Decoder::specification(configuration).try_map_parameters(|parameter| {
            let shape = parameter.r#type().static_dimensions().unwrap();
            if shape.len() == 1 {
                let gain = if parameter.name().ends_with("layernorm.weight") { 0f32 } else { 1f32 };
                Array::from_elements(parameter.r#type().clone(), &vec![gain; shape[0]])
            } else {
                random_array(&parameter, 0.0, (3.0 / *shape.last().unwrap() as f32).sqrt(), seed)
            }
        })
    }
}

/// A configuration bound to compatible weights. The binding borrows arrays or tracers without copying parameters. Use
/// [`Self::logits`] or [`Self::loss`] for full sequences and [`Self::extend`] for a prompt chunk or a decode step.
pub struct MuseGlimmer1_5Model<'o, V: Parameter> {
    /// Configuration that the decoder was checked against.
    configuration: &'o MuseGlimmer1_5Configuration,

    /// Borrowed decoder weights.
    decoder: &'o MuseGlimmer1_5Decoder<V>,
}

impl MuseGlimmer1_5Configuration {
    /// Binds a decoder to this configuration for training or inference. Every parameter participates in gradient
    /// updates.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible parameters. Each parameter must have the specified shape and hold
    /// `F32` or `BF16` values. Sharding remains a property of the supplied arrays.
    pub fn bind<'o, V: ArrayOperations>(
        &'o self,
        decoder: &'o MuseGlimmer1_5Decoder<V>,
    ) -> Result<MuseGlimmer1_5Model<'o, V>, ProgramError>
    where
        V::Type: ArrayMemberType,
    {
        validate_bound_parameters("Muse Glimmer 1.5", &MuseGlimmer1_5Decoder::specification(self), decoder)?;
        Ok(MuseGlimmer1_5Model { configuration: self, decoder })
    }
}

impl<V: DecoderOperations> MuseGlimmer1_5Model<'_, V>
where
    V::Type: ArrayMemberType,
{
    /// Looks up valid token identifiers and normalizes each embedding by its root mean square, without a gain. Unlike
    /// in the reference, the row of the padding token receives gradients wherever that token appears at a valid
    /// position. Use [`insert_features`](crate::sequences::insert_features) to replace image positions in the result
    /// with features that are already normalized the same way.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] unless all identifiers are `i32` values in the vocabulary.
    pub fn embed(&self, tokens: &V) -> Result<V, ProgramError> {
        validate_array(tokens, "tokens", DataType::I32, &static_shape(tokens)?)?;
        validate_indices(tokens, self.configuration.vocabulary_size(), "token identifier outside the vocabulary")?;
        self.lookup(tokens)
    }

    /// Returns final normalized states of shape `[batch, sequence, hidden]`. Padding rows return zeros.
    ///
    /// Supply `embeddings` to use a merged sequence of token and image embeddings, such as one that [`Self::embed`]
    /// returns with image features inserted. The token identifiers must still be valid but do not affect the result.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for malformed [documents](DecoderInputs::validate_documents), a sequence exceeding
    /// the context length, or incompatible embeddings.
    pub fn hidden_states(&self, inputs: &DecoderInputs<V>, embeddings: Option<&V>) -> Result<V, ProgramError> {
        Ok(self.forward(inputs, embeddings, None)?.0)
    }

    /// Projects normalized states through the output head and soft caps the logits in `F32`. The states are scaled by
    /// the output multiplier before the projection, which equals scaling the logits up to rounding.
    pub fn project(&self, hidden: &V) -> Result<V, ProgramError> {
        let configuration = self.configuration;
        scoring::logits(
            &scale(hidden, configuration.output_multiplier())?,
            &self.decoder.unembedding,
            configuration.vocabulary_size(),
            configuration.compute_type(),
            Some(configuration.logit_softcap()),
        )
    }

    /// Computes next-token logits of shape `[batch, sequence, vocabulary]` over packed documents.
    pub fn logits(&self, inputs: &DecoderInputs<V>) -> Result<V, ProgramError> {
        self.project(&self.hidden_states(inputs, None)?)
    }

    /// Computes the weighted mean next-token loss for aligned targets. Returns zero without supervision.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for invalid inputs or [targets](Targets::validate_labels).
    pub fn loss(&self, inputs: &DecoderInputs<V>, targets: &Targets<V>) -> Result<V, ProgramError> {
        let labels = targets.validate_labels(inputs, self.configuration.vocabulary_size())?;
        scoring::decoder_loss(&self.logits(inputs)?, &labels, targets.weights())
    }

    /// Computes the log probability of each label from normalized hidden states, as [`Self::project`] scales them. The
    /// `i32` labels have the leading dimensions of `hidden`. Each tile covers up to `tile_size` classes.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty tile, incompatible shapes or labels outside the vocabulary.
    pub fn score(&self, hidden: &V, labels: &V, tile_size: usize) -> Result<V, ProgramError> {
        let configuration = self.configuration;
        scoring::scores(
            &scale(hidden, configuration.output_multiplier())?,
            &self.decoder.unembedding,
            labels,
            configuration.vocabulary_size(),
            configuration.compute_type(),
            Some(configuration.logit_softcap()),
            tile_size,
        )
    }

    /// Extends each document by a chunk. Returns only the normalized states selected by flattened `i32` row indices in
    /// `rows` and a replacement cache. An empty selection skips all vocabulary projections. Pass the selected states to
    /// [`Self::project`] or [`Self::score`]. The optional `embeddings` are those of [`Self::hidden_states`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an incompatible cache, invalid selection, non-contiguous extension or
    /// incompatible embeddings. Each row has one document. Its valid prefix starts at its cached length and must fit
    /// within capacity.
    pub fn extend(
        &self,
        inputs: &DecoderInputs<V>,
        cache: &MuseGlimmer1_5Cache<V>,
        rows: &V,
        embeddings: Option<&V>,
    ) -> Result<(V, MuseGlimmer1_5Cache<V>), ProgramError> {
        let (hidden, next) = self.forward(inputs, embeddings, Some(cache))?;
        Ok((scoring::select_rows(&hidden, rows)?, next.unwrap()))
    }

    /// Looks up embeddings in the compute type and normalizes them without a gain.
    fn lookup(&self, tokens: &V) -> Result<V, ProgramError> {
        let compute = self.configuration.compute_type();
        let embedding =
            self.decoder.embedding.gather_axis(tokens, 0, GatherMode::Clip)?.convert_element_type(compute)?;
        rms_norm(&embedding, None, self.configuration.normalization_epsilon())?.convert_element_type(compute)
    }

    /// Runs one traversal with separate local and global masks.
    fn forward(
        &self,
        inputs: &DecoderInputs<V>,
        embeddings: Option<&V>,
        cache: Option<&MuseGlimmer1_5Cache<V>>,
    ) -> Result<(V, Option<MuseGlimmer1_5Cache<V>>), ProgramError> {
        let configuration = self.configuration;
        let (batch, length) = match cache {
            None => inputs.validate_documents(configuration.vocabulary_size())?,
            Some(_) => inputs.validate(configuration.vocabulary_size())?,
        };
        if length > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Muse Glimmer 1.5 input exceeds the configured context".to_string(),
            });
        }

        let compute = configuration.compute_type();
        let width = configuration.hidden_size();
        let valid = inputs.valid().reshape([batch, length, 1])?;
        let mut state = match embeddings {
            None => self.lookup(inputs.tokens())?,
            Some(input) => prepare_embeddings("Muse Glimmer 1.5", input, &valid, width, compute)?,
        };

        let mut next = cache.map(|cache| cache.advance(configuration, inputs, batch, length)).transpose()?;
        let mut local = None;
        let mut global = None;
        for (layer, weights) in self.decoder.layers.iter().enumerate() {
            let positions = if configuration.is_local_layer(layer) { &mut local } else { &mut global };
            if positions.is_none() {
                *positions = Some(Positions::new(configuration, layer, inputs, cache.zip(next.as_ref()))?);
            }
            state = weights.forward(configuration, layer, &state, positions.as_ref().unwrap(), next.as_mut())?;
        }

        let gain = self.decoder.output_norm.convert_element_type(compute)?;
        let output =
            rms_norm(&state, Some(&gain), configuration.normalization_epsilon())?.convert_element_type(compute)?;
        Ok((valid.select(&output, &output.zero_like()?)?, next))
    }
}

impl MuseGlimmer1_5Layer<ArraySpecification> {
    /// Describes one layer, whose parameters have the same shapes in local and global layers.
    pub(super) fn specification(configuration: &MuseGlimmer1_5Configuration, prefix: &str) -> Self {
        let width = configuration.hidden_size();
        let hidden = configuration.intermediate_size();
        Self {
            input_norm: specification(prefix, "input_layernorm.weight", &[width]),
            attention: MuseGlimmer1_5Attention::specification(configuration, prefix),
            attention_norm: specification(prefix, "post_attention_layernorm.weight", &[width]),
            feed_forward_norm: specification(prefix, "pre_feedforward_layernorm.weight", &[width]),
            gate: specification(prefix, "mlp.gate_proj.weight", &[hidden, width]),
            up: specification(prefix, "mlp.up_proj.weight", &[hidden, width]),
            down: specification(prefix, "mlp.down_proj.weight", &[width, hidden]),
            output_norm: specification(prefix, "post_feedforward_layernorm.weight", &[width]),
        }
    }
}

impl<V: DecoderOperations> MuseGlimmer1_5Layer<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies attention and the feed-forward layer, each between an input and an output normalization and followed by
    /// its residual connection.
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
        let output_epsilon = configuration.post_normalization_epsilon();
        let attention = normalize(configuration, input, &self.input_norm, epsilon)?;
        let attention = self.attention.forward(configuration, layer, &attention, positions, cache)?;
        let residual = Add::add(input, &normalize(configuration, &attention, &self.attention_norm, output_epsilon)?)?;

        let hidden = normalize(configuration, &residual, &self.feed_forward_norm, epsilon)?;
        let gate = project(&hidden, &self.gate, compute)?;
        let up = project(&hidden, &self.up, compute)?;
        let activation = Mul::mul(&silu(&gate)?.convert_element_type(compute)?, &up)?;
        let output = project(&activation, &self.down, compute)?;
        Add::add(&residual, &normalize(configuration, &output, &self.output_norm, output_epsilon)?)
    }
}

/// Normalizes `input` with the gain one plus `offset`, rounding the offset before and the result after normalizing.
fn normalize<V: ArrayOperations>(
    configuration: &MuseGlimmer1_5Configuration,
    input: &V,
    offset: &V,
    epsilon: f64,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let compute = configuration.compute_type();
    let offset = offset.convert_element_type(compute)?.convert_element_type(DataType::F32)?;
    let gain = Add::add(&offset, &offset.one_like()?)?;
    rms_norm(input, Some(&gain), epsilon)?.convert_element_type(compute)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use ryft_core::{ArrayType, AssertionError, Slice};

    use crate::tests::{assert_close, chunk};

    use super::*;

    /// Returns parameters in which normalization offsets and gains are random too, so that the scalar reference can
    /// tell an offset from a gain.
    fn test_decoder(configuration: &MuseGlimmer1_5Configuration) -> MuseGlimmer1_5Decoder<Array> {
        MuseGlimmer1_5Decoder::specification(configuration)
            .try_map_parameters(|parameter| random_array(&parameter, 0.0, 0.5, 3))
            .unwrap()
    }

    /// Returns `weight · input` for a row-major `weight` with one column per element of `input`.
    fn multiply(weight: &[f32], input: &[f32]) -> Vec<f32> {
        weight
            .chunks(input.len())
            .map(|row| row.iter().zip(input).map(|(weight, value)| weight * value).sum())
            .collect()
    }

    /// Returns `input / sqrt(mean(input²) + epsilon)`, multiplied by `1 + offset` if an offset is provided.
    fn normalized(input: &[f32], offset: Option<&[f32]>, epsilon: f32) -> Vec<f32> {
        let mean_square = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
        let factor = 1.0 / (mean_square + epsilon).sqrt();
        match offset {
            None => input.iter().map(|value| value * factor).collect(),
            Some(offset) => input.iter().zip(offset).map(|(value, offset)| value * factor * (1.0 + offset)).collect(),
        }
    }

    /// Splits `weight · input` into heads of width `size`, normalizes each head and, if `position` is provided, rotates
    /// pairs of coordinates from opposite halves of the head to that position.
    fn heads(weight: &[f32], input: &[f32], size: usize, position: Option<usize>) -> Vec<Vec<f32>> {
        let half = size / 2;
        multiply(weight, input)
            .chunks(size)
            .map(|head| {
                let mut head = normalized(head, None, 1e-5);
                if let Some(position) = position {
                    for index in 0..half {
                        let angle = position as f32 / 500_000f32.powf(index as f32 / half as f32);
                        let (first, second) = (head[index], head[index + half]);
                        head[index] = first * angle.cos() - second * angle.sin();
                        head[index + half] = second * angle.cos() + first * angle.sin();
                    }
                }
                head
            })
            .collect()
    }

    /// Evaluates the final normalized states of one document of `tokens` with plain `f32` loops over the parameters of
    /// `decoder`, transcribing the equations of the reference implementation independently of the array program.
    fn reference_states(
        configuration: &MuseGlimmer1_5Configuration,
        decoder: &MuseGlimmer1_5Decoder<Array>,
        tokens: &[usize],
    ) -> Vec<Vec<f32>> {
        let weights = MuseGlimmer1_5Decoder::specification(configuration)
            .parameters()
            .map(|parameter| parameter.name().to_string())
            .zip(decoder.parameters().map(|array| array.elements::<f32>().unwrap()))
            .collect::<HashMap<_, _>>();
        let width = configuration.hidden_size();
        let size = configuration.head_size();
        let group = configuration.head_count() / configuration.key_value_head_count();
        let embedding = &weights["model.language_model.embed_tokens.weight"];
        let mut states = tokens
            .iter()
            .map(|&token| normalized(&embedding[token * width..(token + 1) * width], None, 1e-5))
            .collect::<Vec<_>>();

        for layer in 0..configuration.layer_count() {
            let prefix = format!("model.language_model.layers.{layer}");
            let weight = |name: &str| weights[&format!("{prefix}.{name}.weight")].as_slice();
            let local = configuration.is_local_layer(layer);
            let inputs = states
                .iter()
                .map(|state| normalized(state, Some(weight("input_layernorm")), 1e-5))
                .collect::<Vec<_>>();
            let rotation = |position: usize| local.then_some(position);
            let queries = (0..tokens.len())
                .map(|position| heads(weight("self_attn.q_proj"), &inputs[position], size, rotation(position)))
                .collect::<Vec<_>>();
            let keys = (0..tokens.len())
                .map(|position| heads(weight("self_attn.k_proj"), &inputs[position], size, rotation(position)))
                .collect::<Vec<_>>();
            let values = inputs.iter().map(|input| multiply(weight("self_attn.v_proj"), input)).collect::<Vec<_>>();

            for (position, input) in inputs.iter().enumerate() {
                let visible = (0..=position)
                    .filter(|&key| !local || position - key < configuration.local_window_size())
                    .collect::<Vec<_>>();
                let mut context = Vec::new();
                for (head, query) in queries[position].iter().enumerate() {
                    let scores = visible
                        .iter()
                        .map(|&key| {
                            let dot = query.iter().zip(&keys[key][head / group]).map(|(q, k)| q * k).sum::<f32>();
                            3.87 * dot / (size as f32).sqrt()
                        })
                        .collect::<Vec<_>>();
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exponentials = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
                    let total = exponentials.iter().sum::<f32>();
                    for channel in 0..size {
                        let offset = (head / group) * size + channel;
                        let mixture =
                            visible.iter().zip(&exponentials).map(|(&key, &weight)| weight * values[key][offset]);
                        context.push(mixture.sum::<f32>() / total);
                    }
                }
                let gate = multiply(weight("self_attn.gate_proj"), input);
                let gated =
                    context.iter().zip(&gate).map(|(value, gate)| value / (1.0 + (-gate).exp())).collect::<Vec<_>>();
                let output = multiply(weight("self_attn.o_proj"), &gated);
                let update = normalized(&output, Some(weight("post_attention_layernorm")), 1e-8);
                states[position].iter_mut().zip(update).for_each(|(state, update)| *state += update);
            }

            for state in &mut states {
                let hidden = normalized(state, Some(weight("pre_feedforward_layernorm")), 1e-5);
                let gate = multiply(weight("mlp.gate_proj"), &hidden);
                let up = multiply(weight("mlp.up_proj"), &hidden);
                let activation =
                    gate.iter().zip(&up).map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up).collect::<Vec<_>>();
                let output = multiply(weight("mlp.down_proj"), &activation);
                let update = normalized(&output, Some(weight("post_feedforward_layernorm")), 1e-8);
                state.iter_mut().zip(update).for_each(|(state, update)| *state += update);
            }
        }

        let gain = &weights["model.language_model.norm.weight"];
        states
            .iter()
            .map(|state| normalized(state, None, 1e-5).iter().zip(gain).map(|(value, gain)| value * gain).collect())
            .collect()
    }

    #[test]
    fn test_muse_glimmer_1_5_decoder_specification() {
        let configuration = MuseGlimmer1_5Configuration::new();
        let specification = MuseGlimmer1_5Decoder::specification(&configuration);
        assert_eq!(specification.layers.len(), 52);
        assert_eq!(specification.embedding.name(), "model.language_model.embed_tokens.weight");
        assert_eq!(specification.unembedding.name(), "lm_head.weight");
        assert_eq!(specification.unembedding.r#type().static_dimensions().unwrap(), [202_048, 6656]);
        assert_eq!(specification.layers[51].down.name(), "model.language_model.layers.51.mlp.down_proj.weight");
        assert_eq!(specification.layers[51].down.r#type().static_dimensions().unwrap(), [6656, 19_968]);
    }

    #[test]
    fn test_muse_glimmer_1_5_decoder_random() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 7).unwrap();
        assert_eq!(MuseGlimmer1_5Decoder::random(&configuration, 7).unwrap(), decoder);
        assert_ne!(MuseGlimmer1_5Decoder::random(&configuration, 8).unwrap(), decoder);

        // Layer normalizations start at the identity through a zero offset and the final normalization through a unit
        // gain.
        assert_eq!(decoder.layers[0].input_norm.elements::<f32>().unwrap(), [0f32; 16]);
        assert_eq!(decoder.output_norm.elements::<f32>().unwrap(), [1f32; 16]);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_bind() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 0).unwrap();
        assert!(configuration.bind(&decoder).is_ok());
        let rounded = decoder.clone().try_map_parameters(|parameter| parameter.converted_to(DataType::BF16)).unwrap();
        assert!(configuration.bind(&rounded).is_ok());

        // The remaining shape and element type checks are covered by the tests of `validate_bound_parameters`.
        assert!(matches!(
            MuseGlimmer1_5Configuration::new().bind(&decoder),
            Err(ProgramError::InvalidArgument { message })
                if message == "Muse Glimmer 1.5 weights do not match the configured structure",
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_model_embed() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let embedding = model.embed(&Array::vector(vec![2i32]).unwrap()).unwrap();
        let table = decoder.embedding.elements::<f32>().unwrap();
        assert_close(&embedding.elements::<f32>().unwrap(), &normalized(&table[32..48], None, 1e-5), 1e-6);

        let error = model.embed(&Array::vector(vec![32i32]).unwrap()).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "token identifier outside the vocabulary",
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_model_hidden_states() {
        // The last positions see only part of the prefix in local layers and all of it in the global layer.
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = chunk(0, 7);
        let hidden = model.hidden_states(&inputs, None).unwrap();
        let expected = reference_states(&configuration, &decoder, &[1, 2, 3, 4, 5, 6, 7]).concat();
        assert_close(&hidden.elements::<f32>().unwrap(), &expected, 1e-4);

        // Supplied embeddings replace the token lookup.
        let embeddings = model.embed(inputs.tokens()).unwrap();
        assert_eq!(model.hidden_states(&inputs, Some(&embeddings)).unwrap(), hidden);
    }

    #[test]
    fn test_muse_glimmer_1_5_model_hidden_states_invalid_embeddings() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let embeddings = Array::from_elements(ArrayType::new_static(DataType::I32, [1, 2, 16]), &[0i32; 32]).unwrap();
        assert!(matches!(
            model.hidden_states(&chunk(0, 2), Some(&embeddings)),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected Muse Glimmer 1.5 embeddings of shape `[batch, sequence, hidden]` in `f32` or \
                               `bf16`",
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_model_project() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let mut hidden = vec![0f32; 16];
        hidden[0] = 100.0;
        let logits = model.project(&Array::vector(hidden).unwrap()).unwrap();
        let head = decoder.unembedding.elements::<f32>().unwrap();
        let multiplier = configuration.output_multiplier() as f32;
        let expected =
            head.chunks(16).map(|row| 20.0 * (multiplier * 100.0 * row[0] / 20.0).tanh()).collect::<Vec<_>>();
        assert_close(&logits.elements::<f32>().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn test_muse_glimmer_1_5_model_logits() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let logits = configuration.bind(&decoder).unwrap().logits(&chunk(0, 7)).unwrap();
        let head = decoder.unembedding.elements::<f32>().unwrap();
        let multiplier = configuration.output_multiplier() as f32;
        let expected = reference_states(&configuration, &decoder, &[1, 2, 3, 4, 5, 6, 7])
            .iter()
            .flat_map(|state| multiply(&head, state))
            .map(|logit| 20.0 * (multiplier * logit / 20.0).tanh())
            .collect::<Vec<_>>();
        assert_close(&logits.elements::<f32>().unwrap(), &expected, 1e-4);
    }

    #[test]
    fn test_muse_glimmer_1_5_model_loss() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = chunk(0, 3);
        let targets =
            Targets::new(Array::matrix(1, 3, vec![2i32, 3, 4]).unwrap(), Array::matrix(1, 3, vec![1f32; 3]).unwrap());
        let logits = model.logits(&inputs).unwrap().elements::<f32>().unwrap();
        let expected = logits
            .chunks(32)
            .zip([2, 3, 4])
            .map(|(row, label)| row.iter().map(|logit| logit.exp()).sum::<f32>().ln() - row[label])
            .sum::<f32>()
            / 3.0;
        assert_close(&model.loss(&inputs, &targets).unwrap().elements::<f32>().unwrap(), &[expected], 1e-5);
    }

    #[test]
    fn test_muse_glimmer_1_5_model_score() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = chunk(0, 3);
        let labels = Array::matrix(1, 3, vec![2i32, 3, 4]).unwrap();
        let logits = model.logits(&inputs).unwrap().elements::<f32>().unwrap();
        let expected = logits
            .chunks(32)
            .zip([2, 3, 4])
            .map(|(row, label)| row[label] - row.iter().map(|logit| logit.exp()).sum::<f32>().ln())
            .collect::<Vec<_>>();
        let hidden = model.hidden_states(&inputs, None).unwrap();
        let scores = model.score(&hidden, &labels, 7).unwrap();
        assert_close(&scores.elements::<f32>().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn test_muse_glimmer_1_5_model_extend() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let full = model.hidden_states(&chunk(0, 8), None).unwrap().elements::<f32>().unwrap();
        let mut cache = MuseGlimmer1_5Cache::zeros(&configuration, 1, 8).unwrap();

        // The middle chunk evicts more than one window. Every query must still see its own window.
        for (start, length) in [(0, 2), (2, 5), (7, 1)] {
            let rows = Array::vector((0..length as i32).collect()).unwrap();
            let (hidden, next) = model.extend(&chunk(start, length), &cache, &rows, None).unwrap();
            let offset = start as usize * configuration.hidden_size();
            let end = offset + length * configuration.hidden_size();
            assert_close(&hidden.elements::<f32>().unwrap(), &full[offset..end], 1e-4);
            cache = next;
        }
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), [8]);

        let row = Array::vector(vec![0i32]).unwrap();
        let error = model.extend(&chunk(8, 1), &cache, &row, None).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "key and value cache capacity exceeded",
        ));

        let empty = MuseGlimmer1_5Cache::zeros(&configuration, 1, 8).unwrap();
        let error = model.extend(&chunk(1, 1), &empty, &row, None).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. })
                if message == "key and value cache expects one contiguous document per row at the current length",
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_model_extend_packed_batch() {
        // A `BF16` prompt of a full row and a row with padding matches a full traversal, including supplied embeddings.
        let configuration = MuseGlimmer1_5Configuration::reduced().with_compute_type(DataType::BF16).unwrap();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let inputs = DecoderInputs::new(
            Array::matrix(2, 6, vec![1i32, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0]).unwrap(),
            Array::matrix(2, 6, vec![0i32, 1, 2, 3, 4, 5, 0, 1, 0, 0, 0, 0]).unwrap(),
            Array::matrix(2, 6, vec![0i32; 12]).unwrap(),
            Array::matrix(2, 6, vec![true, true, true, true, true, true, true, true, false, false, false, false])
                .unwrap(),
        );
        let embeddings = model.embed(inputs.tokens()).unwrap();
        let cache = MuseGlimmer1_5Cache::zeros(&configuration, 2, 8).unwrap();
        let selected = Array::vector(vec![5i32, 0, 7]).unwrap();
        let full = model.hidden_states(&inputs, Some(&embeddings)).unwrap();
        let (states, cache) = model.extend(&inputs, &cache, &selected, Some(&embeddings)).unwrap();
        assert_eq!(states, scoring::select_rows(&full, &selected).unwrap());
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), [6, 2]);

        // Keep the full row idle while extending the shorter row without requesting any states.
        let continuation = DecoderInputs::new(
            Array::matrix(2, 1, vec![-1i32, 9]).unwrap(),
            Array::matrix(2, 1, vec![0i32, 2]).unwrap(),
            Array::matrix(2, 1, vec![0i32, 0]).unwrap(),
            Array::matrix(2, 1, vec![false, true]).unwrap(),
        );
        let rows = Array::vector(Vec::<i32>::new()).unwrap();
        let (states, next) = model.extend(&continuation, &cache, &rows, None).unwrap();
        assert_eq!(static_shape(&states).unwrap(), [0, 16]);
        assert_eq!(next.lengths().elements::<i32>().unwrap(), [6, 3]);
        for layer in 0..configuration.layer_count() {
            let (keys, values) = cache.history(layer);
            let (next_keys, next_values) = next.history(layer);
            assert_eq!(keys.index_axis(0, 0, false), next_keys.index_axis(0, 0, false));
            assert_eq!(values.index_axis(0, 0, false), next_values.index_axis(0, 0, false));
        }
    }
}
