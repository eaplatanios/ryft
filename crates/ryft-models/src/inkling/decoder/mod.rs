//! Text decoder of the Inkling 2 model family.
//!
//! The decoder maps token identifiers to next token logits. It embeds the tokens, applies its layers according to
//! [`Inkling2Configuration::layer_schedule`], reads a learned mixture of the resulting block states, and projects that
//! onto the vocabulary. Three properties distinguish it from an ordinary transformer decoder.
//!
//!   - **Attention Residuals:** Layers are grouped into blocks of [`Inkling2Configuration::block_layer_count`]. The
//!     residual stream restarts at the first layer of every block, and every layer input is a learned mixture (refer
//!     to [`residual_read`]) of the states of the completed blocks and of the running state of the current block.
//!   - **Fixed Loop:** The core layers are applied [`Inkling2LoopConfiguration::pass_count`] times with shared
//!     parameters. Every pass restarts from the state before the core, and every pass after the first one also reads
//!     the block states that the previous pass produced. Those messages enter the inputs of a core layer through
//!     [`Inkling2LoopGate`]s. A shared parameter therefore receives the sum of the gradients of all of its
//!     applications, which reverse mode differentiation produces without any special handling because the same leaf
//!     is used in every application.
//!   - **Hybrid Attention With a Sink:** Local layers attend over a sliding window and global layers over the whole
//!     document, both with grouped queries, a query conditioned relative position term, and a learned sink that
//!     takes part in the normalization of the attention weights without contributing a value.
//!
//! The decoder is a [parameterized structure](Parameterized). Use [`specification`](Inkling2Decoder::specification) for
//! trainable weights or [`quantized_specification`](Inkling2Decoder::quantized_specification) to keep the expert
//! weights and scales from a release checkpoint. Both run the same routing and attention code. The projector determines
//! how to contract the expert weights with the activations.
//!
//! [Full sequences](Inkling2Model::logits) compute attention in blocks of queries. For incremental inference,
//! [one step](Inkling2Model::decode_step) reads and advances an explicit [cache](Inkling2Cache), scoring one query
//! position against the bounded history. [`Inkling2Model::extend`] consumes a chunk per row. The [`ExpertProjector`]
//! receives compact routes and executes both projections, including the activation and reduction. The full sequence
//! path follows the floating reference implementation (i.e., `tests/unit_tests/models/inkling2/reference.py` of NVIDIA
//! NeMo AutoModel at commit `bdf1fff2e8e8ef3e4035308820495e593b7df089`) operation by operation, including the
//! positions at which values are rounded to [`Inkling2Configuration::compute_type`].
//!
//! [`Inkling2LoopConfiguration::pass_count`]: crate::inkling::Inkling2LoopConfiguration::pass_count

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, And, Array, ArrayMemberType, ArrayOperations, DataType, GatherMode, Parameter, ParameterPath,
    ParameterPathSegment, Parameterized, ProgramError, Rem, Sub, TopK,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::attention::AttentionMask;
use crate::inkling::configuration::Inkling2Configuration;
use crate::inkling::decoder::cache::ring_size;
use crate::layers::{delay, residual_mixture, residual_read, rms_norm, scale, static_shape};
use crate::parameters::{random_array, specification};
use crate::sequences::{prepare_embeddings, validate_array, validate_indices};
use crate::{
    DecoderInputs, DecoderOperations, ExpertProjector, FloatingExpertProjector, KeyValueCache, Targets, scoring,
};

pub mod attention;
mod cache;
pub mod layers;

pub use attention::{Inkling2Attention, Inkling2Convolution};
pub use cache::{Inkling2Cache, Inkling2VisitCache};
pub use layers::{Inkling2Experts, Inkling2Layer, Inkling2LoopGate, Inkling2LoopGates};

// TODO(eaplatanios): Review this module.

/// Intermediate values of one evaluation of an [`Inkling2Decoder`], which tests compare against a reference
/// implementation to locate the first layer application at which two implementations diverge.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Diagnostics<V> {
    /// Running block state after every layer application, in the order of
    /// [`Inkling2Configuration::layer_schedule`]. Each state has shape `[batch, sequence, hidden]` and the compute
    /// data type.
    states: Vec<V>,

    /// Routing weight of every expert for every token after every layer application, in the same order. Each array
    /// has the `f32` data type and shape `[batch · sequence, experts]`, and the experts that a token is not routed to
    /// have weight zero.
    routing_weights: Vec<V>,
}

impl<V> Inkling2Diagnostics<V> {
    /// Returns the running block state after every layer application.
    #[inline]
    pub fn states(&self) -> &[V] {
        &self.states
    }

    /// Returns the routing weights after each layer application. Padding and unselected experts have zero weight.
    #[inline]
    pub fn routing_weights(&self) -> &[V] {
        &self.routing_weights
    }
}

/// Text decoder of the Inkling 2 model family. Refer to the [module documentation](self) for its structure.
///
/// For inference with fixed parameters, [`Self::into_prepared`] keeps just the
/// [usable vocabulary](Inkling2Configuration::usable_vocabulary_size) rows of the output projection rounded to the
/// [compute type](Inkling2Configuration::compute_type). Refresh it when the weights or compute type change.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Decoder<P: Parameter> {
    /// Token embeddings of shape `[vocabulary, hidden]`.
    embedding: P,

    /// Normalization gain of shape `[hidden]` of the token embeddings.
    embedding_norm: P,

    /// Physical layers of the decoder.
    layers: Vec<Inkling2Layer<P>>,

    /// Queries of shape `[2 · core_layers, hidden]` of the residual reads that produce the loop messages for the
    /// query input (even rows) and for the experts input (odd rows) of every core layer. Only decoders with a loop
    /// have them.
    loop_queries: Option<P>,

    /// Queries of shape `[2 · core_layers, hidden]` of the residual reads that produce the loop messages for the key
    /// input (even rows) and for the value input (odd rows) of every core layer.
    loop_key_value_queries: Option<P>,

    /// Query of shape `[hidden]` of the residual read that produces the output state.
    output_query: P,

    /// Normalization gain of shape `[hidden]` of the output state.
    output_norm: P,

    /// Unembedding matrix of shape `[vocabulary, hidden]`, optionally without the padding rows during inference.
    unembedding: P,
}

impl Inkling2Decoder<ArraySpecification> {
    /// Returns the specification of the parameters of the decoder that `configuration` describes. Every leaf names
    /// the array of an Inkling 2 release checkpoint that it is imported from and has the `f32` data type, which is
    /// the type of the trainable master parameters. The shapes follow the layout of the checkpoint arrays.
    pub fn specification(configuration: &Inkling2Configuration) -> Self {
        let hidden = configuration.hidden_size();
        let array = |name: &str, shape: &[usize]| specification("model.llm", name, shape);
        let loop_queries = |name: &str| {
            configuration
                .r#loop()
                .map(|r#loop| array(name, &[2 * (r#loop.core_end() - r#loop.core_start()), hidden]))
        };
        Self {
            embedding: array("embed.weight", &[configuration.vocabulary_size(), hidden]),
            embedding_norm: array("embed_norm.weight", &[hidden]),
            layers: (0..configuration.layer_count())
                .map(|layer| Inkling2Layer::specification(configuration, layer))
                .collect(),
            loop_queries: loop_queries("middle_cycle_cross_pass_queries"),
            loop_key_value_queries: loop_queries("middle_cycle_cross_pass_kv_queries"),
            output_query: array("attn_res.output_query", &[hidden]),
            output_norm: array("norm.weight", &[hidden]),
            unembedding: array("unembed.weight", &[configuration.vocabulary_size(), hidden]),
        }
    }

    /// Describes the parameters that a [quantized importer](crate::Inkling2Importer::with_quantized) places for
    /// inference. Only the two expert projections differ from [`specification`](Self::specification).
    ///
    /// The first [`nvfp4_layer_count`](Inkling2Configuration::nvfp4_layer_count) layers keep their packed `U8` weights,
    /// `F8E4M3FN` block scales and one `f32` outer scale per expert and projection. The outer scale takes the place of
    /// the checkpoint's maximum magnitude and denominator, and the experts receive it as the `global_scale` of
    /// [`ExpertProjection::Quantized`](crate::ExpertProjection::Quantized). Later layers keep `F8E4M3FN` elements and
    /// `F8E8M0FNU` block scales. Both projections group consecutive inputs into blocks along the last axis.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] for a projection whose input width does not divide into whole blocks.
    pub fn quantized_specification(configuration: &Inkling2Configuration) -> Result<Self, ProgramError> {
        let mut decoder = Self::specification(configuration);
        for (index, layer) in decoder.layers.iter_mut().enumerate() {
            let nvfp4 = index < configuration.nvfp4_layer_count();
            layer.quantize_experts(nvfp4)?;
        }
        Ok(decoder)
    }

    /// Returns both routed projections in physical layer order for checkpoint validation.
    pub(super) fn expert_projections(&self) -> impl Iterator<Item = [&ArraySpecification; 2]> {
        self.layers.iter().map(Inkling2Layer::expert_projections)
    }
}

impl Inkling2Decoder<Array> {
    /// Returns a decoder for `configuration` whose parameters hold reproducible pseudo-random values, for tests and
    /// for experiments that do not need trained weights. This is not the initialization scheme that Inkling 2 models
    /// are trained from.
    ///
    /// Every leaf is filled from its own stream, which is seeded by `seed` and by the name of its checkpoint array,
    /// so the values of a leaf do not depend on the other leaves. Values are uniform in a range that depends on the
    /// role of the leaf. Normalization gains and clip gains are within `0.1` of one, residual read queries are within
    /// `1.5` of zero, convolution taps within `0.5`, router biases within `0.05`, relative position tables within
    /// `1`, and all other leaves within `sqrt(3 / n)` of zero, where `n` is their trailing extent, which gives the
    /// outputs of a projection roughly the variance of its inputs.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `configuration` describes a leaf that cannot be materialized.
    pub fn random(configuration: &Inkling2Configuration, seed: u64) -> Result<Self, ProgramError> {
        Inkling2Decoder::specification(configuration).try_map_parameters(|specification| {
            let name = specification.name();
            let shape = specification.r#type().static_dimensions().unwrap();
            let (center, radius) = if name.ends_with("norm.weight") || name.ends_with("clip.scale") {
                (1.0, 0.1)
            } else if name.contains("queries") || name.ends_with("output_query") {
                (0.0, 1.5)
            } else if name.ends_with("sconv.weight") || name.ends_with("sconv.static_w") {
                (0.0, 0.5)
            } else if name.ends_with("gate.bias") {
                (0.0, 0.05)
            } else if name.ends_with("rel_logits_proj.proj") {
                (0.0, 1.0)
            } else {
                (0.0, (3.0f32 / shape.last().copied().unwrap_or(1) as f32).sqrt())
            };

            random_array(&specification, center, radius, seed)
        })
    }
}

impl<P: Parameter> Inkling2Decoder<P> {
    /// Returns the vocabulary projection, including any padding rows.
    #[inline]
    pub fn unembedding(&self) -> &P {
        &self.unembedding
    }

    /// Returns whether the decoder holds quantized expert weights. Use
    /// [`QuantizedExpertProjector`](crate::QuantizedExpertProjector) for these weights.
    #[inline]
    pub fn is_quantized(&self) -> bool {
        self.layers.first().is_some_and(Inkling2Layer::is_quantized)
    }

    /// Replaces the vocabulary projection with the result of `map`. Use this to prepare the projection on a device
    /// without materializing the other decoder parameters on the host.
    pub fn try_map_unembedding<E>(mut self, map: impl FnOnce(P) -> Result<P, E>) -> Result<Self, E> {
        self.unembedding = map(self.unembedding)?;
        Ok(self)
    }
}

impl<V: ArrayOperations + TopK> Inkling2Decoder<V>
where
    V::Type: ArrayMemberType,
{
    /// Binds the weights to a configuration and an expert projection policy. Reuse the result for multiple evaluations.
    /// For floating-point weights, use [`Inkling2Configuration::bind`] or supply a projector for mixed precision
    /// training. [`BlockScaledExpertProjector`](crate::BlockScaledExpertProjector) follows the Inkling recipe and
    /// [`Nvfp4ExpertProjector`](crate::Nvfp4ExpertProjector) quantizes only the grouped projections of the leading
    /// layers. For packed weights use a [quantized projector](crate::QuantizedExpertProjector).
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an incompatible parameter structure, shapes or types.
    pub fn bind<'o, X: ExpertProjector<V>>(
        &'o self,
        configuration: &'o Inkling2Configuration,
        projector: X,
    ) -> Result<Inkling2Model<'o, V, X>, ProgramError> {
        if projector.supports_quantized() != self.is_quantized() {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 parameter format does not match the expert projector".to_string(),
            });
        }

        let specification = if self.is_quantized() {
            Inkling2Decoder::quantized_specification(configuration)?
        } else {
            Inkling2Decoder::specification(configuration)
        };
        if self.parameter_structure() != specification.parameter_structure() {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 weights do not match the configured structure".to_string(),
            });
        }

        for (value, parameter) in self.parameters().zip(specification.parameters()) {
            let r#type = value.r#type();
            let actual = r#type.as_array_type()?;
            let expected = parameter.r#type();
            if actual.data_type() == expected.data_type() && actual.shape() == expected.shape() {
                continue;
            }

            // Inference may round just the expert matrices and the vocabulary projection in advance. Scales and routing
            // biases retain their specified types even when the projections use lower precision.
            let rounded = actual.data_type() == configuration.compute_type();
            let head = parameter == &specification.unembedding
                && actual.static_dimensions().as_deref()
                    == Some(&[configuration.usable_vocabulary_size(), configuration.hidden_size()]);
            let expert = !self.is_quantized()
                && actual.shape() == expected.shape()
                && specification.expert_projections().flatten().any(|expert| parameter == expert);
            if !rounded || (!head && !expert) {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "expected Inkling 2 parameter `{}` of type `{expected}` but got `{actual}`",
                        parameter.name(),
                    ),
                });
            }
        }
        Ok(Inkling2Model { decoder: self, configuration, projector })
    }

    /// Removes vocabulary padding from the output projection and rounds it to the compute type. Use this once per set
    /// of immutable inference weights. Training and checkpoint export require the original weights.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the output projection has fewer rows than the usable vocabulary or cannot be
    /// converted.
    pub fn into_prepared(self, configuration: &Inkling2Configuration) -> Result<Self, ProgramError> {
        self.try_map_unembedding(|weight| {
            weight
                .slice_axis(0, 0, configuration.usable_vocabulary_size(), 1)?
                .convert_element_type(configuration.compute_type())
        })
    }

    /// Looks up validated token identifiers. Unused padding positions can hold out-of-range values.
    pub(super) fn lookup(&self, configuration: &Inkling2Configuration, tokens: &V) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let embeddings = self.embedding.gather_axis(tokens, 0, GatherMode::Clip)?;
        rms_norm(
            &embeddings.convert_element_type(compute_type)?,
            Some(&self.embedding_norm.convert_element_type(compute_type)?),
            configuration.normalization_epsilon(),
        )?
        .convert_element_type(compute_type)
    }

    /// Reads the messages for the core layer at `offset` from the start of the core out of the block states `bank`
    /// of the previous pass of the loop.
    fn loop_messages(&self, bank: &[V], offset: usize) -> Result<Inkling2LoopMessages<V>, ProgramError> {
        let (Some(queries), Some(key_value_queries)) = (&self.loop_queries, &self.loop_key_value_queries) else {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 decoder with a loop has no loop queries".to_string(),
            });
        };
        let read = |queries: &V, row: usize| residual_mixture(bank, &queries.index_axis(0, row, false)?);
        Ok(Inkling2LoopMessages {
            query: read(queries, 2 * offset)?,
            experts: read(queries, 2 * offset + 1)?,
            key: read(key_value_queries, 2 * offset)?,
            value: read(key_value_queries, 2 * offset + 1)?,
        })
    }
}

impl Inkling2Configuration {
    /// Returns whether a leaf of the floating-point decoder participates in gradient updates. A router bias
    /// changes discrete expert selection only. Keep it fixed, including under decoupled weight decay.
    pub fn is_trainable_parameter(path: &ParameterPath) -> bool {
        !matches!(path.segments().next_back(), Some(ParameterPathSegment::Field(field)) if field == "router_bias")
    }

    /// Binds a decoder with floating-point parameters using this configuration's compute type.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for packed parameters or a mismatch between the decoder and this configuration.
    pub fn bind<'o, V: ArrayOperations + TopK>(
        &'o self,
        decoder: &'o Inkling2Decoder<V>,
    ) -> Result<Inkling2Model<'o, V>, ProgramError>
    where
        V::Type: ArrayMemberType,
    {
        decoder.bind(self, FloatingExpertProjector::new(self.compute_type()))
    }
}

/// A configuration and an expert projector bound to compatible weights. The binding borrows arrays or tracers without
/// copying parameters. Use [`Self::logits`] or [`Self::loss`] for full sequences and [`Self::extend`] for a prompt
/// chunk or a decode step.
///
/// Use [`Inkling2Configuration::bind`] for floating-point weights or [`Inkling2Decoder::bind`] to specify the
/// projector for mixed precision training or packed inference.
pub struct Inkling2Model<'o, V: Parameter, X = FloatingExpertProjector> {
    /// Physical parameters shared across visits.
    decoder: &'o Inkling2Decoder<V>,

    /// Architecture and numerical constants.
    configuration: &'o Inkling2Configuration,

    /// Implementation of the expert contractions.
    projector: X,
}

impl<V: DecoderOperations, X: ExpertProjector<V>> Inkling2Model<'_, V, X>
where
    V::Type: ArrayMemberType,
{
    /// Looks up and normalizes token embeddings, returning the shape of `tokens` followed by `hidden` at the compute
    /// type (e.g., `[batch, sequence, hidden]` for tokens of shape `[batch, sequence]`). Tokens must be valid
    /// vocabulary indices. Replace image placeholders in this result before passing it to [`Self::hidden_states`] or
    /// [`Self::extend`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] unless all identifiers are `i32` values in the usable vocabulary.
    pub fn embed(&self, tokens: &V) -> Result<V, ProgramError> {
        validate_array(tokens, "tokens", DataType::I32, &static_shape(tokens)?)?;
        let vocabulary_size = self.configuration.usable_vocabulary_size();
        validate_indices(tokens, vocabulary_size, "token identifier outside the vocabulary")?;
        self.decoder.lookup(self.configuration, tokens)
    }

    /// Returns final normalized `f32` states of shape `[batch, sequence, hidden]`. Padding rows return zeros. Use
    /// [`scoring::select_rows`] to request only the predictions needed by a caller.
    ///
    /// Supply `embeddings` to use a merged sequence of token and image embeddings, such as one that [`Self::embed`]
    /// returns with image features inserted. The token identifiers must still be valid but do not affect the result.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for malformed [documents](DecoderInputs::validate_documents), a sequence exceeding
    /// the context length, or incompatible embeddings.
    pub fn hidden_states(&self, inputs: &DecoderInputs<V>, embeddings: Option<&V>) -> Result<V, ProgramError> {
        Ok(self.hidden_states_with_taps(inputs, embeddings, &[])?.0)
    }

    /// Returns [`Self::hidden_states`] and selected intermediate states for a drafter. Each tap is the index, starting
    /// at zero, of a visit in the [schedule](Inkling2Configuration::layer_schedule). It captures the running block
    /// state entering the visit, after any loop restart. A tap at the end of the schedule captures the normalized
    /// output. Tapped states use the compute type and, like the hidden states, are zero at padding positions. The
    /// optional `embeddings` are those of [`Self::hidden_states`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for out-of-range taps, taps that are not strictly increasing, or the inputs that
    /// [`Self::hidden_states`] rejects.
    pub fn hidden_states_with_taps(
        &self,
        inputs: &DecoderInputs<V>,
        embeddings: Option<&V>,
        taps: &[usize],
    ) -> Result<(V, Vec<V>), ProgramError> {
        let masks = Inkling2Masks::new(self.configuration, inputs)?;
        let embeddings = match embeddings {
            Some(embeddings) => embeddings.clone(),
            None => self.decoder.lookup(self.configuration, inputs.tokens())?,
        };
        self.forward(&embeddings, &masks, None, taps, None)
    }

    /// Projects normalized states through the output projection and soft caps the logits in `f32`, keeping only the
    /// usable vocabulary.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for states whose last extent is not the hidden size or if an operation fails.
    pub fn project(&self, hidden: &V) -> Result<V, ProgramError> {
        scoring::logits(
            hidden,
            &self.decoder.unembedding,
            self.configuration.usable_vocabulary_size(),
            self.configuration.compute_type(),
            Some(self.configuration.logit_softcap()),
        )
    }

    /// Computes next-token logits of shape `[batch, sequence, usable_vocabulary]` over packed documents. The padding
    /// rows of the vocabulary projection are excluded.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs or if an operation fails.
    pub fn logits(&self, inputs: &DecoderInputs<V>) -> Result<V, ProgramError> {
        self.project(&self.hidden_states(inputs, None)?)
    }

    /// Returns the logits of [`Self::logits`] together with the [`Inkling2Diagnostics`] of the evaluation.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs or if an operation fails.
    pub fn logits_with_diagnostics(
        &self,
        inputs: &DecoderInputs<V>,
    ) -> Result<(V, Inkling2Diagnostics<V>), ProgramError> {
        let masks = Inkling2Masks::new(self.configuration, inputs)?;
        let embeddings = self.decoder.lookup(self.configuration, inputs.tokens())?;
        let mut diagnostics = Inkling2Diagnostics { states: Vec::new(), routing_weights: Vec::new() };
        let (hidden, _) = self.forward(&embeddings, &masks, None, &[], Some(&mut diagnostics))?;
        Ok((self.project(&hidden)?, diagnostics))
    }

    /// Computes the weighted mean next-token loss for aligned targets as an `f32` scalar. Returns zero without
    /// supervision.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for invalid inputs or [targets](Targets::validate_labels), including labels outside
    /// the usable vocabulary.
    pub fn loss(&self, inputs: &DecoderInputs<V>, targets: &Targets<V>) -> Result<V, ProgramError> {
        let labels = targets.validate_labels(inputs, self.configuration.usable_vocabulary_size())?;
        scoring::decoder_loss(&self.logits(inputs)?, &labels, targets.weights())
    }

    /// Computes the log probability of each label from normalized hidden states. The `i32` labels have the leading
    /// dimensions of `hidden`. Each tile covers up to `tile_size` classes. The caller aligns each label with the
    /// preceding state, including across extension boundaries.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty tile, incompatible shapes or labels outside the usable vocabulary.
    pub fn score(&self, hidden: &V, labels: &V, tile_size: usize) -> Result<V, ProgramError> {
        scoring::scores(
            hidden,
            &self.decoder.unembedding,
            labels,
            self.configuration.usable_vocabulary_size(),
            self.configuration.compute_type(),
            Some(self.configuration.logit_softcap()),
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
        cache: &Inkling2Cache<V>,
        rows: &V,
        embeddings: Option<&V>,
    ) -> Result<(V, Inkling2Cache<V>), ProgramError> {
        let (hidden, _, next) = self.extend_with_taps(inputs, cache, embeddings, &[])?;
        Ok((scoring::select_rows(&hidden, rows)?, next))
    }

    /// Advances the cache as in [`Self::extend`] and returns all normalized states of the new chunk, the requested
    /// [intermediate states](Self::hidden_states_with_taps) and the updated cache. Each state has shape
    /// `[batch, sequence, hidden]` with zeros at padding positions. To draft without replaying a prefix, concatenate
    /// the valid positions of each tap across chunks in sequence order.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for invalid taps or the inputs that [`Self::extend`] rejects.
    pub fn extend_with_taps(
        &self,
        inputs: &DecoderInputs<V>,
        cache: &Inkling2Cache<V>,
        embeddings: Option<&V>,
        taps: &[usize],
    ) -> Result<(V, Vec<V>, Inkling2Cache<V>), ProgramError> {
        let configuration = self.configuration;
        let (batch, length) = inputs.validate(configuration.usable_vocabulary_size())?;
        if length > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 input exceeds the configured context".to_string(),
            });
        }
        let (cache_batch, capacity) = cache.validate(configuration)?;
        if cache_batch != batch {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 cache does not match the configuration and input batch".to_string(),
            });
        }

        let counts = KeyValueCache::extension_counts(cache.lengths(), inputs, capacity, batch, length)?;
        let embeddings = match embeddings {
            Some(embeddings) => embeddings.clone(),
            None => self.decoder.lookup(configuration, inputs.tokens())?,
        };
        self.advance(&embeddings, inputs.valid(), cache.lengths(), &counts, cache, capacity, taps, None)
    }

    /// Appends one token per active row to a cache of fixed capacity. Returns `f32` logits of shape
    /// `[batch, 1, usable_vocabulary]` and the updated cache. Unlike [`Self::extend`], a step skips rows that cannot
    /// advance instead of asserting, so a caller can keep feeding tokens on the device. Inactive rows and rows whose
    /// lengths are outside `0..capacity` return zero logits and retain every cache leaf. Callers can compare
    /// [`Inkling2Cache::lengths`] before and after the step to identify the rows that advanced.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Token identifiers of shape `[batch, 1]` and type `i32`.
    ///   - `active`: Boolean array of shape `[batch, 1]` selecting the rows with new tokens.
    ///   - `cache`: History of the same documents under these weights, initially [`Inkling2Cache::zeros`].
    ///   - `append`: Key and value update that the caller supplies when building the program, or [`None`] to scatter
    ///     the new vectors with ordinary array operations. All projections, convolutions, attention and routing use
    ///     the same model body either way. It is called once per [layer visit](Inkling2Configuration::layer_schedule).
    ///     Its first two arguments are the key and value arrays of shape `[batch, slots, key_value_heads, head_size]`.
    ///     The next two are the corresponding new vectors with extent one in place of the capacity. All four use the
    ///     compute type. The last two are the `i32` slot offsets and the effective Boolean mask, both of shape
    ///     `[batch, 1]`. The mask excludes inactive and out-of-range rows. Return the two updated arrays in order,
    ///     replacing only the slot at the offset of each selected row. For a local visit whose cache keeps a ring of
    ///     fewer slots than the capacity, the offsets are slot indices within that ring, with `-1` for excluded rows.
    ///     For every other visit, they are the unmodified [lengths](Inkling2Cache::lengths) of the cache before the
    ///     step, which can hold any value for excluded rows.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs, cache types or updated arrays, or if an operation fails.
    ///
    /// # Example
    ///
    /// Pass the returned cache into the next step to continue the same document.
    ///
    /// ```no_run
    /// # use ryft_core::{Array, ArrayType, DataType, ProgramError};
    /// # use ryft_models::{Inkling2Cache, Inkling2Configuration, Inkling2Decoder};
    /// let configuration = Inkling2Configuration::reduced();
    /// let decoder = Inkling2Decoder::random(&configuration, 7)?;
    /// let model = configuration.bind(&decoder)?;
    /// let mut cache = Inkling2Cache::zeros(&configuration, 1, 128)?;
    /// let active = Array::from_elements(ArrayType::new_static(DataType::Boolean, [1, 1]), &[true])?;
    /// for token in [11i32, 42, 7] {
    ///     let tokens = Array::from_elements(ArrayType::new_static(DataType::I32, [1, 1]), &[token])?;
    ///     let (logits, next) = model.decode_step(&tokens, &active, &cache, None)?;
    ///     cache = next;
    /// }
    /// # Ok::<(), ProgramError>(())
    /// ```
    pub fn decode_step(
        &self,
        tokens: &V,
        active: &V,
        cache: &Inkling2Cache<V>,
        append: Option<&mut Inkling2Append<'_, V>>,
    ) -> Result<(V, Inkling2Cache<V>), ProgramError> {
        let configuration = self.configuration;
        let (batch, capacity) = cache.validate(configuration)?;
        validate_array(active, "active rows", DataType::Boolean, &[batch, 1])?;
        validate_array(tokens, "tokens", DataType::I32, &[batch, 1])?;

        // Clamp the original lengths for arithmetic so that even invalid rows containing extreme integers retain their
        // original length and consume no tokens.
        let lengths = cache.lengths();
        let zero = lengths.zero_like()?;
        let limit = lengths.fill_like(capacity as i32)?;
        let in_bounds = And::and(&lengths.greater_than_or_equal(&zero)?, &lengths.less_than(&limit)?)?;
        let start = in_bounds.select(lengths, &zero)?;
        let active = And::and(active, &in_bounds)?;
        let counts = active.convert_element_type(DataType::I32)?;

        let embeddings = self.embed(&active.select(tokens, &tokens.zero_like()?)?)?;
        let (hidden, _, next) = self.advance(&embeddings, &active, &start, &counts, cache, capacity, &[], append)?;
        Ok((self.project(&hidden)?, next))
    }

    /// Advances the layers together and returns the normalized states, the tapped states and the next cache. The new
    /// lengths become visible only after all visits have completed.
    ///
    /// # Parameters
    ///
    ///   - `embeddings`: Embeddings of the chunk of shape `[batch, length, hidden]`.
    ///   - `active`: Boolean array of shape `[batch, length]` whose prefix in each row holds the new tokens.
    ///   - `lengths`: `i32` positions of shape `[batch, 1]` at which the new tokens of each row start.
    ///   - `counts`: `i32` numbers of shape `[batch, 1]` of the new tokens of each row.
    ///   - `cache`: History of the same documents, which every visit reads before the update.
    ///   - `capacity`: Capacity of the global visits of the cache.
    ///   - `taps`: Visits whose input states to return, as in [`Self::hidden_states_with_taps`].
    ///   - `append`: Optional key and value update of a single token, as in [`Self::decode_step`].
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &self,
        embeddings: &V,
        active: &V,
        lengths: &V,
        counts: &V,
        cache: &Inkling2Cache<V>,
        capacity: usize,
        taps: &[usize],
        append: Option<&mut Inkling2Append<'_, V>>,
    ) -> Result<(V, Vec<V>, Inkling2Cache<V>), ProgramError> {
        let configuration = self.configuration;
        let masks = Inkling2Masks::from_lengths(configuration, lengths, active, counts, capacity, false)?;
        let local_masks = ring_size(configuration, capacity)
            .map(|window| Inkling2Masks::from_lengths(configuration, lengths, active, counts, window, true))
            .transpose()?;

        let mut next = cache.clone();
        let step = Inkling2Step { cache: &mut next, active, append, local_masks };
        let (hidden, tapped) = self.forward(embeddings, &masks, Some(step), taps, None)?;
        next.advance_lengths(counts)?;
        Ok((hidden, tapped, next))
    }

    /// Applies the physical layers in visit order, optionally advancing state, retaining drafter taps and recording
    /// diagnostics. The normalized states and the taps are zero at padding positions.
    fn forward(
        &self,
        embeddings: &V,
        masks: &Inkling2Masks<V>,
        mut step: Option<Inkling2Step<'_, '_, V>>,
        taps: &[usize],
        mut diagnostics: Option<&mut Inkling2Diagnostics<V>>,
    ) -> Result<(V, Vec<V>), ProgramError> {
        let configuration = self.configuration;
        let compute_type = configuration.compute_type();
        let shape = static_shape(&masks.valid)?;
        let valid = masks.active.reshape([shape[0], shape[1], 1])?;
        let embeddings =
            prepare_embeddings("Inkling 2", embeddings, &valid, configuration.hidden_size(), compute_type)?;

        let schedule = configuration.layer_schedule();
        if taps.last().is_some_and(|&tap| tap > schedule.len()) || taps.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected increasing tap indices in `0..={}`", schedule.len()),
            });
        }

        let mut tapped = Vec::with_capacity(taps.len());
        let mut state = Inkling2State { completed: Vec::new(), current: embeddings };
        let mut start: Option<Inkling2State<V>> = None;
        let mut bank: Option<Vec<V>> = None;
        for (visit, layer) in schedule.into_iter().enumerate() {
            // A subsequent pass restarts at the prelude and reads only the previous pass's core blocks.
            // The first completed state that follows the prelude is the prelude's running state itself.
            let messages = if let Some(r#loop) = configuration.r#loop().filter(|_| configuration.is_core_layer(layer)) {
                if layer == r#loop.core_start() {
                    match &start {
                        None => start = Some(state.clone()),
                        Some(prelude) => {
                            // All four reads in every core layer share these normalized block states.
                            let previous =
                                state.completed[prelude.completed.len() + 1..].iter().chain([&state.current]);
                            bank = Some(
                                previous
                                    .map(|source| rms_norm(source, None, configuration.normalization_epsilon()))
                                    .collect::<Result<_, _>>()?,
                            );
                            state = prelude.clone();
                        }
                    }
                }
                bank.as_deref()
                    .map(|bank| self.decoder.loop_messages(bank, layer - r#loop.core_start()))
                    .transpose()?
            } else {
                None
            };

            if taps.get(tapped.len()) == Some(&visit) {
                tapped.push(state.current.clone());
            }
            let routing = self.decoder.layers[layer].forward(
                configuration,
                &self.projector,
                masks,
                (visit, layer),
                &mut state,
                messages.as_ref(),
                step.as_mut(),
                diagnostics.is_some(),
            )?;
            if let Some(diagnostics) = &mut diagnostics {
                diagnostics.states.push(state.current.clone());
                diagnostics.routing_weights.push(routing.unwrap());
            }
        }

        let output = state.read(configuration, &self.decoder.output_query)?;
        let gain = self.decoder.output_norm.convert_element_type(compute_type)?;
        let output = rms_norm(&output, Some(&gain), configuration.normalization_epsilon())?;
        let output = valid.select(&output, &output.zero_like()?)?;
        for state in &mut tapped {
            *state = valid.select(state, &state.zero_like()?)?;
        }
        if tapped.len() < taps.len() {
            tapped.push(output.convert_element_type(compute_type)?);
        }
        Ok((output, tapped))
    }
}

/// Appends the keys and values of a single token to the cache of one layer visit, given the slot offsets and the mask
/// of the rows to update, as documented for [`Inkling2Model::decode_step`].
type Inkling2Append<'o, V> = dyn FnMut(&V, &V, &V, &V, &V, &V) -> Result<(V, V), ProgramError> + 'o;

/// State threaded through the shared forward computation when extending one or more sequences.
struct Inkling2Step<'o, 's, V: Parameter> {
    /// Functional copy of the input state. Its lengths advance only after the last layer visit.
    cache: &'o mut Inkling2Cache<V>,

    /// Positions that have a token and a free slot for it.
    active: &'o V,

    /// Masks of the local visits when their caches keep a ring of fewer slots than the capacity, which uses different
    /// key positions and write slots from the prefix of the global visits.
    local_masks: Option<Inkling2Masks<V>>,

    /// Selected cache update implementation for a single token.
    append: Option<&'o mut Inkling2Append<'s, V>>,
}

/// Masks and position dependent factors that every layer application shares, derived once from the [`DecoderInputs`]
/// or the cache lengths and the active rows of a step.
struct Inkling2Masks<V> {
    /// Boolean routing mask of shape `[batch · sequence, 1]`, shared by all expert layers.
    active: V,

    /// Whether each position holds a token, as an `f32` array of shape `[batch, sequence, 1]`.
    valid: V,

    /// For every lag from one up to the convolution width minus one, whether the position that many steps earlier
    /// belongs to the same document, as an `f32` array of shape `[batch, sequence, 1]`.
    delays: Vec<V>,

    /// Positions shared by the attention layers that read this history.
    attention: AttentionMask<V>,

    /// Logarithmic position scale of the queries of global layers, as an `f32` array of shape
    /// `[batch, sequence, 1, 1]`.
    log_scale: V,

    /// Indices for the next convolution tails of a chunk of several tokens.
    history_start: Option<V>,

    /// Slots updated by each row. Out-of-range slots discard masked positions and overwritten writes.
    slots: Option<V>,
}

impl<V: ArrayOperations> Inkling2Masks<V>
where
    V::Type: ArrayMemberType,
{
    /// Derives the masks of `inputs`.
    fn new(configuration: &Inkling2Configuration, inputs: &DecoderInputs<V>) -> Result<Self, ProgramError> {
        let (batch, length) = inputs.validate_documents(configuration.usable_vocabulary_size())?;
        if length > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 input exceeds the configured context".to_string(),
            });
        }

        let delays = (1..configuration.convolution_width())
            .map(|lag| {
                inputs
                    .segments()
                    .equal(&delay(&inputs.segments().reshape([batch, length, 1])?, lag)?.reshape([batch, length])?)?
                    .convert_element_type(DataType::F32)?
                    .reshape([batch, length, 1])
            })
            .collect::<Result<Vec<_>, _>>()?;

        let attention = AttentionMask::packed(inputs, None)?;
        Self::from_positions(configuration, inputs.positions(), inputs.valid(), delays, attention)
    }

    /// Derives the masks of a chunk from the `lengths` at which the new tokens of each row start, the `active`
    /// positions of the chunk and the token `counts` of each row. The masks hold the attention positions, the slot that
    /// each active position writes and, for a chunk of several tokens, the start of the next convolution histories. A
    /// `circular` cache keeps a local window of `capacity` slots, which the chunk can wrap more than once. Only the
    /// last write to each physical slot survives, but earlier queries see the original history.
    fn from_lengths(
        configuration: &Inkling2Configuration,
        lengths: &V,
        active: &V,
        counts: &V,
        capacity: usize,
        circular: bool,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(active)?;
        let length = shape[1];
        let offsets = active.iota_like(1, DataType::I32)?;
        let positions = Add::add(lengths, &offsets)?;
        let positions = active.select(&positions, &offsets.zero_like()?)?;

        let (attention, writes, keep) = if circular {
            let attention = AttentionMask::ring(&positions, active, lengths, capacity, None)?;
            let width = lengths.fill_like(capacity as i32)?;
            let writes = Rem::rem(&positions, &width)?;
            let retained = Sub::sub(counts, &width)?;
            let keep = And::and(active, &offsets.greater_than_or_equal(&retained)?)?;
            (attention, writes, keep)
        } else {
            (AttentionMask::prefix(&positions, active, capacity)?, positions.clone(), active.clone())
        };

        let mut masks = Self::from_positions(configuration, &positions, active, Vec::new(), attention)?;
        masks.slots = Some(keep.select(&writes, &writes.fill_like(-1i32)?)?);
        if length > 1 {
            masks.history_start = Some(Sub::sub(&counts.fill_like(length as i32)?, counts)?);
        }
        Ok(masks)
    }

    /// Derives the routing and convolution masks and the scale for global queries.
    fn from_positions(
        configuration: &Inkling2Configuration,
        positions: &V,
        valid: &V,
        delays: Vec<V>,
        attention: AttentionMask<V>,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(positions)?;
        let (batch, length) = (shape[0], shape[1]);
        let active = valid.reshape([batch * length, 1])?;
        let valid = valid.convert_element_type(DataType::F32)?.reshape([batch, length, 1])?;

        let positions = positions.convert_element_type(DataType::F32)?;
        let scaled =
            scale(&Add::add(&positions, &positions.fill_like(1.0f32)?)?, 1.0 / configuration.log_scaling_floor())?;
        let log_scale = scale(&scaled.maximum(&scaled.fill_like(1.0f32)?)?.log()?, configuration.log_scaling_alpha())?;
        let log_scale = Add::add(&log_scale, &log_scale.fill_like(1.0f32)?)?.reshape([batch, length, 1, 1])?;
        Ok(Self { active, valid, delays, attention, log_scale, slots: None, history_start: None })
    }
}

/// Messages that one core layer reads from the block states of the previous pass of the loop.
struct Inkling2LoopMessages<V> {
    /// Message for the input from which queries are projected.
    query: V,

    /// Message for the input from which keys are projected.
    key: V,

    /// Message for the input from which values are projected.
    value: V,

    /// Message for the input of the experts.
    experts: V,
}

/// Block states of the decoder while its layers are applied.
#[derive(Clone)]
struct Inkling2State<V> {
    /// States of the completed blocks, starting with the embeddings, each of shape `[batch, sequence, hidden]`.
    completed: Vec<V>,

    /// Running state of the current block.
    current: V,
}

impl<V: ArrayOperations> Inkling2State<V>
where
    V::Type: ArrayMemberType,
{
    /// Reads the mixture of the completed block states and the running state that `query` selects.
    fn read(&self, configuration: &Inkling2Configuration, query: &V) -> Result<V, ProgramError> {
        let sources = self.completed.iter().chain(std::iter::once(&self.current)).collect::<Vec<_>>();
        residual_read(&sources, query, configuration.normalization_epsilon())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use ryft_checkpoints::Importer;
    use ryft_core::{
        ArrayOperation, ArrayType, AssertionError, ConvertElementType, EagerContext, RandomAlgorithm, Slice, Typed,
        ZeroLike, differentiate_at,
    };

    use crate::inkling::importer::tests::test_packed_checkpoint;
    use crate::inkling::tests::{test_configuration, test_configuration_with_schedule, test_decoder, test_inputs};
    use crate::tests::assert_close;
    use crate::{
        BlockScaledExpertProjector, BlockScaledFormat, BlockScaledProjections, Inkling2Importer, Nvfp4ExpertProjector,
        QuantizedExpertProjector,
    };

    use super::*;

    /// Logits of the pinned floating reference implementation for the reference parity test, with shape `[1, 12, 60]`.
    #[rustfmt::skip]
    const REFERENCE_LOGITS: [f32; 720] = [
        -0.0041926624, -0.294529, 0.98872215, -1.8936015, 1.1010361, 0.70328635, 1.5931106, 1.155435, -0.0870258,
        1.784771, -0.3074603, -2.2054596, -1.0632741, -0.970659, 0.69281, 0.81480736, -0.027210128, 0.94196075,
        0.30156425, 0.040493432, 2.281586, 0.7989078, -2.515344, 1.2053494, -1.5420872, 0.0977053, -0.33173293,
        -0.1882148, 0.2673032, -0.1395614, 0.31231672, -0.6228177, 1.0102525, -1.3769597, -0.42995518, -0.6425873,
        -0.9286554, -1.6614392, 1.6279267, -0.8072321, -1.3300475, -1.5364203, -1.2169807, -0.9391319, -0.30235398,
        -1.2044344, 0.84517616, -0.2513546, -1.9962121, -1.53131, -0.56828547, -0.6285432, 1.6272936, 0.03282892,
        0.74944705, 0.14411029, 0.10921541, 0.29227135, 1.5280793, 2.1055105, -0.8835558, -0.53783363, 1.5592163,
        0.37031317, -1.5131531, 0.7270836, 1.0698204, 0.90139097, 0.39875394, -0.04969743, -1.0676708, -0.20452738,
        -1.7696468, 0.97422445, -1.1720115, 1.635237, 0.7688502, -0.051348675, -0.33485106, -1.2359003, -0.17691581,
        -0.6856081, 0.4418821, 0.5546247, -1.5507461, -1.4470935, -0.24452794, 1.6937572, -1.1501358, 1.257873,
        1.4683409, 0.14317581, 1.5382192, -1.607642, -2.9494803, -0.47512498, -0.6707014, -0.4149822, -1.0839734,
        -0.06042709, -2.2453516, -2.6066706, 0.17492463, -0.9271163, -0.27967253, 0.74374187, -0.47717142, 0.4761405,
        -2.7292345, 0.12801033, 0.26748836, 1.8302577, 0.39163077, -1.4345089, -0.25281546, 0.37606144, -1.229323,
        -0.21479002, 1.0194763, 2.1554668, 0.07204765, -0.6983464, -0.7242971, 0.39569157, -0.73837715, -0.4749973,
        1.172243, 0.36234912, -0.25225928, -0.5025293, -0.97356844, -0.5929824, -0.43762192, 1.3123701, -0.39325893,
        0.76093096, -0.17717926, -0.27630875, 2.1685266, 0.9548673, -1.7462672, -1.7100393, 1.2091922, -1.194226,
        -0.25874132, -0.6925724, -1.390141, 0.8840504, -0.110040456, 0.7339409, 1.0786015, -0.15856801, 0.3189681,
        -0.3125346, -0.97284895, 0.18202305, -0.9858257, -0.3890448, -0.8194032, 0.2646796, -0.18200532, -1.1004355,
        -0.14953302, -0.01764016, -1.0955839, -0.29392976, -0.55681074, -0.04804562, -0.5603325, -0.537028, 0.8131628,
        0.49571487, 0.3336598, 0.41286188, 0.7154961, -0.2949155, -0.87447816, -1.1451186, 0.48363435, 0.37542695,
        -1.1788464, -0.44831538, 1.2445691, 0.81100696, 1.1479332, 0.5416323, 1.0478635, 0.52946186, 2.435487,
        -0.52673805, -0.6940291, 0.49727637, -1.7647195, -1.3938142, 0.123091236, 0.9412077, -0.48462364, -0.014548745,
        0.2113118, 1.188616, -0.4828302, 0.35634217, 0.3952093, 0.87979305, 0.5911405, -0.35125685, 0.41337532,
        2.431325, -0.5259935, 1.7713441, 0.4873347, -1.5197073, 2.1732848, 0.5893899, -1.4574114, 0.0638198,
        -0.55925065, 1.1725471, -1.5773449, 0.36930946, -1.9161507, -1.3405577, -2.0239036, -1.3147697, -1.1017027,
        -1.1819344, 1.0524372, 0.15290917, 0.8742159, -0.043142747, -0.76576763, 0.6383624, 0.5427145, 0.60337824,
        -0.71316564, -0.33960664, -1.4491119, 1.4856809, 0.7005823, 1.1450182, 0.27486783, -1.1143246, 0.19002959,
        -2.381166, 0.90590173, -0.6882785, 0.49534974, -0.04705131, 1.4821324, 1.4397985, -0.13401264, -0.35567325,
        -1.8002017, -1.9789195, -1.4152926, -0.17139596, 0.3110849, 1.4879047, 0.18887484, 1.2461735, -0.661928,
        -0.7701708, -0.42986462, 0.6431805, -0.47035787, -0.14832501, -1.3170168, 1.2633313, 0.8046772, 0.44217616,
        0.119466946, -1.5883117, -0.19215178, -1.0195478, -1.0325931, 0.40879163, -1.8573297, -0.029873198, 0.10112955,
        1.4541388, 0.47578347, -0.10687942, -1.0593346, -0.5434081, -1.517642, -0.78336763, 0.88554454, 0.64176553,
        0.6841654, -0.84095365, -1.2348526, -1.741997, 1.3699471, 0.8721559, -0.5308418, -0.8629014, 0.64793766,
        -0.43441132, 1.9250474, 1.1458169, -0.18355133, 1.9211652, 1.51239, -1.9399904, 0.501073, -0.017839363,
        0.4397449, 0.4127786, 1.6895146, 0.4296849, -2.1242476, 1.7314237, 0.41012442, -0.28251255, 0.33306712,
        0.060337592, 1.3450876, 0.66263944, -0.5190798, 1.9369651, -2.5879793, -0.40360597, -0.025626859, 1.7037958,
        0.8651802, 1.0416822, 0.33870858, 2.6289601, -0.3185604, 1.5191661, 0.6933104, 0.62896305, 0.6658308, 1.0928093,
        0.10542467, -0.7167592, -0.7409781, 0.6584964, -1.2269881, 0.38300952, -0.87243325, -0.2556626, -1.6802837,
        -1.2653208, 0.71101326, -0.22407392, -0.95035976, 1.6984432, -0.49486277, 0.18679978, 1.2343832, 0.42097822,
        0.7015636, 0.33604681, -0.3582214, -0.3478567, -1.7459761, 0.10897221, 1.8996983, 2.0447297, -1.1942474,
        -0.5148887, 1.4890162, 0.63544154, -0.9174095, -0.11487336, -0.05592191, 1.2374318, -1.5188249, -0.2029359,
        -0.7712762, -0.27573073, -0.564533, 0.40927452, -0.53134716, -0.17412663, 0.19353361, -0.673013, 2.6158483,
        1.4212373, 0.16226843, -0.37239233, 2.248947, -0.9077576, -0.17264043, -0.94369334, -0.06398803, 1.0974592,
        -0.5432417, -0.14740752, -0.6350855, 0.66083014, 0.30403748, -0.75415814, -0.40274045, 0.91088307, -0.48337775,
        -1.8476996, -0.41008833, 1.140204, -0.29101038, -0.38595155, -0.65829724, -1.6422639, -1.6128393, -0.060422506,
        0.40761855, -0.37520227, 0.1689788, -1.1124252, 0.00029005343, 0.77334154, -0.6942811, 0.24063201, 1.9462435,
        1.343115, -1.0260987, -0.9900321, 0.7622077, 0.83768225, 0.0898374, -0.30570695, 0.41204, 0.47833917, 1.4383891,
        -0.58482605, 0.15922813, 1.2217689, -1.7712691, 1.8802696, -0.7857258, -1.1856533, -0.91422385, 0.5429873,
        0.44109154, 2.088131, -0.7494562, -0.8915295, 1.7781916, -0.20691937, 1.6022654, -0.6796504, -0.24000077,
        -0.5081963, 0.40064093, -0.901458, 0.9248056, -0.71315044, 0.89987296, 0.36940065, 0.0985779, -1.5883061,
        0.056186434, 0.84093505, -1.8270922, -1.0095837, -1.2416975, -0.6013996, 1.5209355, 1.4193337, -0.097896606,
        -1.2996886, 0.8561696, -0.3218562, -0.35844907, -1.6870325, 1.2175822, -0.41407552, -0.69997925, -0.7937236,
        0.79744285, 1.1018009, 0.11560528, 2.0064476, 1.4333411, -0.89882475, -0.517694, 1.3870058, -0.59971136,
        0.4548923, 1.6331686, -0.6775443, 0.9203158, -1.0697911, -0.2916495, -0.6458049, 0.98981345, 1.2430454,
        0.25783396, 0.39431214, -1.9514616, -0.7457841, 0.8764963, 0.69055545, 1.1500193, -1.0361223, 0.16686612,
        0.2797541, 1.6295233, 0.56005955, -0.2954748, -0.27569133, -0.39477277, 0.4726054, 0.08142551, 0.21259469,
        1.5932219, 0.8364515, -0.93217856, 0.5440914, 0.7037685, 0.46461728, -0.21734543, -0.57554394, -0.9947552,
        -1.1823275, 0.2550014, -1.5693815, 0.95808965, -1.2029433, -1.0356346, -0.35008526, -0.6956089, 0.26599416,
        1.3566719, -1.1363572, -0.5948013, 0.82893306, 0.8133523, -0.50819296, 0.6708992, 1.8552178, 1.0572358,
        0.84722644, 0.4185155, -0.5958121, -1.2422285, -0.58348817, 1.5211289, 0.04844419, 0.5510284, 0.7102635,
        2.0640807, -0.093107335, 0.45404756, -0.16027959, -0.6304519, 2.4477649, -1.5842794, 0.9419075, -0.543422,
        -1.0361311, -0.08294871, 1.224839, 0.4908966, -1.0428606, 0.3492467, 0.36802173, 2.1588192, -0.4344104,
        1.3363948, 2.0451066, -0.75892293, 1.1652062, -0.07863261, -1.0049708, 1.6110644, 0.10207116, 0.30334896,
        0.8311627, -2.0342894, 0.016057279, -0.3335888, -0.4365438, -0.01412096, -1.86574, 0.119183764, -1.1818742,
        1.5404344, 1.0050069, -2.2530136, -1.0919752, 0.3645607, -0.86540014, 0.46244746, 0.23615701, -0.46331048,
        -0.15706953, 0.023252754, -0.42511138, 1.4752926, 1.1421646, 0.26793766, 1.0568849, 1.0529753, 0.68054485,
        -2.086653, 0.2851783, -0.46077082, 0.87001336, 0.73186195, -1.0003775, 0.33080208, 1.3330973, -1.6699128,
        -0.3618437, 0.5103634, 0.18541409, -0.31241992, 0.24613799, 0.27683675, -1.35293, 0.19369031, 1.7391623,
        1.6225393, 1.3575857, -1.3761466, -1.033462, -1.0871029, -0.262454, 1.5882452, 0.07517068, -1.5760607,
        -0.6424593, -1.6428525, -2.8716521, 2.246107, -1.9023004, -2.1253748, -0.27240586, 2.0248039, -0.00024734667,
        -0.2647406, -1.89434, -1.0540795, -0.5383472, 0.9928095, 0.51275706, -0.89284515, -1.6504736, -0.8324866,
        -1.9920077, 1.7000419, 2.258132, 0.37737724, 0.49655652, 0.629353, -1.9466096, -1.099119, -0.5879613,
        0.36981863, 1.2722294, 1.2763387, 0.7240797, 0.5162945, -1.8486255, -0.7389117, 0.654755, -0.5378679,
        0.69786215, -0.98653054, 1.4849337, 0.6952537, 0.32574928, 1.2746998, -0.21250315, -0.63152844, 1.5747651,
        0.9003989, -0.5060788, 0.32628065, 0.0016523, -0.4557642, -0.15747164, 0.013957588, -0.023256602, -0.47930232,
        0.6237202, 0.4416293, -0.5300377, 0.9638729, 2.2344007, -0.82559425, 0.25695992, 0.7158951, 0.7306155,
        -0.582684, 1.6521835, 0.6718152, 0.9811989, -1.342855, 1.0050306, 1.6443766, 1.4164577, 1.0795205, 0.2946096,
        -0.52010494, 0.7765004, -1.0780042, 0.69762164, -1.953717, -0.5653967, -1.0129194, -0.3029557, -0.19084366,
        0.043605033, -0.010136271, -0.4341456, 0.9415489, -0.004748245, 1.1620948, -0.6934339, -0.90615827, -0.9847235,
        -1.8467591, 2.8167586, -1.3997514, 2.04938, -1.3154302, 1.0713198,
    ];

    /// Loss of the reference implementation for the reference parity test.
    const REFERENCE_LOSS: f32 = 3.8852878;

    /// Size of the block state of the reference implementation after every layer application.
    #[rustfmt::skip]
    const REFERENCE_STATE_NORMS: [f32; 12] = [
        36.44949, 47.396427, 29.179478, 38.73393, 34.33074, 48.281464, 34.456223, 47.1829, 37.5557, 49.12348, 30.223486,
        45.63131,
    ];

    /// Experts that the reference implementation routes the first token to in every layer application.
    #[rustfmt::skip]
    const REFERENCE_ROUTING: [[usize; 2]; 12] = [
        [0, 2], [0, 2], [1, 2], [2, 3], [0, 3], [0, 3], [0, 3], [2, 3], [1, 3], [1, 3], [1, 2], [2, 3],
    ];

    /// Gradient of the loss of the reference implementation with respect to every parameter, as the name of the
    /// checkpoint array of the parameter, the norm of its gradient, and the leading values of its gradient.
    #[rustfmt::skip]
    const REFERENCE_GRADIENTS: [(&str, f32, &[f32]); 246] = [
        ("model.llm.attn_res.attn_queries.0", 0.08515943, &[-0.0035764077, 6.693695e-05, 0.007943752]),
        ("model.llm.attn_res.attn_queries.1", 0.50832605, &[-0.040975057, -0.19545352, -0.04615037]),
        ("model.llm.attn_res.attn_queries.2", 0.08890091, &[-0.004415988, 0.0026350152, 0.0005616769]),
        ("model.llm.attn_res.attn_queries.3", 0.40798262, &[0.0071876273, -0.020845518, -0.06759992]),
        ("model.llm.attn_res.attn_queries.4", 0.11773505, &[0.011942254, -0.0074647586, 0.0028772089]),
        ("model.llm.attn_res.attn_queries.5", 0.05413186, &[0.011345601, -0.0058491714, 0.0077961027]),
        ("model.llm.attn_res.attn_queries.6", 0.01572435, &[0.00082922727, -0.0005691533, 0.0002516057]),
        ("model.llm.attn_res.mlp_queries.0", 0.7784, &[-0.2720319, -0.023025382, -0.07604931]),
        ("model.llm.attn_res.mlp_queries.1", 0.4053905, &[0.072768845, 0.010630403, -0.0647556]),
        ("model.llm.attn_res.mlp_queries.2", 0.9044588, &[0.18133365, -0.136228, -0.19208653]),
        ("model.llm.attn_res.mlp_queries.3", 0.68889856, &[-0.021996226, -0.1341967, -0.040402338]),
        ("model.llm.attn_res.mlp_queries.4", 0.5643214, &[0.058913153, 0.04026013, -0.14076775]),
        ("model.llm.attn_res.mlp_queries.5", 0.37076527, &[-0.00074138585, 0.04816774, 0.13738859]),
        ("model.llm.attn_res.mlp_queries.6", 0.1377818, &[-0.025074996, 0.014078194, 0.010545937]),
        ("model.llm.attn_res.mlp_queries.7", 0.090205275, &[0.0133667225, 0.0072826114, 0.001451853]),
        ("model.llm.attn_res.output_query", 0.21637551, &[0.007234564, 0.002616246, 0.0042723315]),
        ("model.llm.embed.weight", 16.546707, &[0.0, 0.0, 0.0]),
        ("model.llm.embed_norm.weight", 2.7362404, &[0.6763283, 0.73145384, 0.0008680485]),
        ("model.llm.layers.0.attn.attn_sink_proj.weight", 2.2036607, &[-0.40309095, 0.28011727, 0.047192607]),
        ("model.llm.layers.0.attn.gate_attn.weight", 2.5370374, &[0.12213459, -0.024626005, -0.14350161]),
        ("model.llm.layers.0.attn.k_sconv.weight", 0.39391387, &[-0.001859678, 0.01070589, -0.0736602]),
        ("model.llm.layers.0.attn.q_l2_clip.scale", 0.22490029, &[-0.031439863, -0.11175149, -0.07562183]),
        ("model.llm.layers.0.attn.rel_l2_clip.scale", 0.5090265, &[0.069999084, 0.007143693, -0.1732708]),
        ("model.llm.layers.0.attn.rel_logits_proj.proj", 1.1739243, &[0.88938856, -0.16845527, -0.07557472]),
        ("model.llm.layers.0.attn.v_sconv.weight", 2.0961723, &[-0.08791468, -0.026024936, -0.04756316]),
        ("model.llm.layers.0.attn.wk_dv.weight", 1.4607775, &[0.0064406293, 0.017124733, -0.03323162]),
        ("model.llm.layers.0.attn.wo_ud.weight", 8.677388, &[-0.47327337, -0.020970155, 0.22582583]),
        ("model.llm.layers.0.attn.wq_du.weight", 1.6723351, &[0.12486433, -0.009485894, 0.07473437]),
        ("model.llm.layers.0.attn.wr_du.weight", 3.6817143, &[0.27702373, 0.05160494, -0.19402681]),
        ("model.llm.layers.0.attn.wv_dv.weight", 7.5974092, &[0.07068639, 0.12718748, -0.0007718385]),
        ("model.llm.layers.0.attn_norm.weight", 1.8828577, &[0.69628733, 0.08663979, 0.13038854]),
        ("model.llm.layers.0.attn_sconv.weight", 1.8757039, &[0.10215906, -0.026335208, 0.08341355]),
        ("model.llm.layers.0.mlp.experts.w13_weight", 10.678317, &[0.09123503, 0.20473433, -0.033521987]),
        ("model.llm.layers.0.mlp.experts.w2_weight", 7.5285096, &[-0.06194307, -0.008790425, 0.0015226947]),
        ("model.llm.layers.0.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.0.mlp.gate.weight", 1.7083248, &[-0.092143096, -0.32611978, -0.21476719]),
        ("model.llm.layers.0.mlp_norm.weight", 1.4582336, &[-0.45760483, 0.3686662, 0.027405206]),
        ("model.llm.layers.0.mlp_sconv.weight", 2.0732625, &[-0.021248773, 0.23375647, 0.315309]),
        ("model.llm.layers.1.attn.attn_sink_proj.weight", 0.24028108, &[0.0011871038, 0.0015900475, 0.0035566476]),
        ("model.llm.layers.1.attn.gate_attn.weight", 0.24838552, &[-0.0010512654, -0.00017673445, -0.0011139237]),
        ("model.llm.layers.1.attn.k_sconv.static_w", 0.02442725, &[0.0060001225, 0.0009251833, -0.004867628]),
        ("model.llm.layers.1.attn.k_sconv.weight_proj", 0.10563087, &[-0.0041647675, 0.008272161, 0.00069983874]),
        ("model.llm.layers.1.attn.q_l2_clip.scale", 0.015559476, &[0.00073843246, 0.006839865, 0.0023685968]),
        ("model.llm.layers.1.attn.rel_l2_clip.scale", 0.039906904, &[-0.0009728556, 0.018001288, -0.012403884]),
        ("model.llm.layers.1.attn.rel_logits_proj.proj", 0.10272024, &[0.030313017, -0.018792612, -0.022816231]),
        ("model.llm.layers.1.attn.v_sconv.static_w", 0.23400201, &[-0.0066242525, -0.09271979, -0.008158584]),
        ("model.llm.layers.1.attn.v_sconv.weight_proj", 0.82354736, &[0.039314672, -0.011854365, -0.008971967]),
        ("model.llm.layers.1.attn.wk_dv.weight", 0.14866465, &[-0.00076907524, -0.002516189, -0.009112892]),
        ("model.llm.layers.1.attn.wo_ud.weight", 0.59829915, &[0.0054708724, 0.034043957, -0.011174587]),
        ("model.llm.layers.1.attn.wq_du.weight", 0.15942048, &[-0.00060835754, -0.00078040507, 0.004006235]),
        ("model.llm.layers.1.attn.wr_du.weight", 0.28694823, &[0.0013067332, 0.00047205112, 0.00096483255]),
        ("model.llm.layers.1.attn.wv_dv.weight", 1.0682712, &[0.00521582, -0.0026583553, 0.015465584]),
        ("model.llm.layers.1.attn_sconv.weight", 0.11873547, &[-0.0040153502, 0.0031649484, -0.0035833763]),
        ("model.llm.layers.1.k_input_norm.weight", 0.028830193, &[-0.0007708913, -0.0046134945, -0.010067954]),
        ("model.llm.layers.1.mlp.experts.w13_weight", 7.7757754, &[-0.017762836, 0.070327856, -0.030041948]),
        ("model.llm.layers.1.mlp.experts.w2_weight", 5.3080916, &[-0.01067508, 0.02882758, 0.010287251]),
        ("model.llm.layers.1.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.1.mlp.gate.weight", 1.1774404, &[0.016860658, -0.023987396, 0.009018998]),
        ("model.llm.layers.1.mlp_norm.weight", 1.3628932, &[0.13265835, 0.19826187, -0.18659821]),
        ("model.llm.layers.1.mlp_sconv.weight", 1.2775495, &[0.09841196, -0.042146657, 0.031971633]),
        ("model.llm.layers.1.q_input_norm.weight", 0.070949085, &[-0.00055370096, 0.008903256, 0.009260358]),
        ("model.llm.layers.1.v_input_norm.weight", 0.18839334, &[0.015605292, 0.030900497, -0.0074024987]),
        ("model.llm.layers.2.attn.attn_sink_proj.weight", 3.2170286, &[-0.03106091, 0.00262372, -0.035838217]),
        ("model.llm.layers.2.attn.gate_attn.weight", 2.4627514, &[0.06270659, 0.016167188, 0.13581023]),
        ("model.llm.layers.2.attn.k_sconv.weight", 0.34905168, &[-0.008101355, 0.0024938795, -0.013180884]),
        ("model.llm.layers.2.attn.q_l2_clip.scale", 0.36635026, &[-0.0054337466, 0.008124073, -0.029265797]),
        ("model.llm.layers.2.attn.rel_l2_clip.scale", 0.37813875, &[-0.007796035, 0.09813674, -0.014840961]),
        ("model.llm.layers.2.attn.rel_logits_proj.proj", 0.7289763, &[-0.29093832, -0.067095846, 0.112692654]),
        ("model.llm.layers.2.attn.v_sconv.weight", 1.0111357, &[0.23941644, 0.11370141, 0.16567297]),
        ("model.llm.layers.2.attn.wk_dv.weight", 1.7630254, &[0.047296204, 0.02109985, 0.08705659]),
        ("model.llm.layers.2.attn.wo_ud.weight", 7.4350386, &[0.025468862, -0.07648168, -0.00053242967]),
        ("model.llm.layers.2.attn.wq_du.weight", 2.2833247, &[0.001063338, -0.010161913, -0.0385773]),
        ("model.llm.layers.2.attn.wr_du.weight", 2.1338832, &[0.030557495, 0.027701957, 0.052853897]),
        ("model.llm.layers.2.attn.wv_dv.weight", 5.533789, &[0.009973617, 0.16052787, -0.0026846696]),
        ("model.llm.layers.2.attn_norm.weight", 1.228754, &[0.0042830426, 0.13700461, 0.11432632]),
        ("model.llm.layers.2.attn_sconv.weight", 1.6633987, &[-0.061288714, -0.03319451, 0.00030147657]),
        ("model.llm.layers.2.controllers.attn.down_weight", 1.2475069, &[0.037176196, 0.04396072, 0.043295402]),
        ("model.llm.layers.2.controllers.attn.forget_weight", 0.29975614, &[0.011004452, -0.0048503713, -0.0018222422]),
        ("model.llm.layers.2.controllers.attn.gain_weight", 0.36340547, &[0.004187278, -0.0010377866, 0.00033204397]),
        ("model.llm.layers.2.controllers.k.down_weight", 0.6216963, &[0.0066756443, -0.011289889, 0.0010935661]),
        ("model.llm.layers.2.controllers.k.forget_weight", 0.13059542, &[-0.0010215777, -9.506162e-05, 0.0017801917]),
        ("model.llm.layers.2.controllers.k.gain_weight", 0.12351635, &[0.0019109811, 0.0024243095, -0.0007729885]),
        ("model.llm.layers.2.controllers.mlp.down_weight", 2.6783967, &[0.06962422, 0.095068716, -0.050259992]),
        ("model.llm.layers.2.controllers.mlp.forget_weight", 0.6276377, &[0.047733616, 0.01659158, 0.062336463]),
        ("model.llm.layers.2.controllers.mlp.gain_weight", 0.556827, &[-0.006071783, 0.004000269, -0.008731817]),
        ("model.llm.layers.2.controllers.v.down_weight", 2.4703438, &[0.07563893, 0.13849452, 0.2168087]),
        ("model.llm.layers.2.controllers.v.forget_weight", 0.6049484, &[-0.008344516, 0.014962057, 0.0100846095]),
        ("model.llm.layers.2.controllers.v.gain_weight", 0.7742162, &[-0.006551415, 0.012243962, 0.009478755]),
        ("model.llm.layers.2.mlp.experts.w13_weight", 7.547047, &[-0.07839173, -0.0036326821, -0.015003697]),
        ("model.llm.layers.2.mlp.experts.w2_weight", 4.9732647, &[-0.09355792, 0.014760533, 0.065068275]),
        ("model.llm.layers.2.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.2.mlp.gate.weight", 2.2896895, &[-0.30384225, -0.08399693, 0.025776159]),
        ("model.llm.layers.2.mlp_norm.weight", 1.0658691, &[-0.05201308, 0.058431823, 0.09866143]),
        ("model.llm.layers.2.mlp_sconv.weight", 1.1406683, &[0.026084531, -0.15211897, -0.064117275]),
        ("model.llm.layers.3.attn.attn_sink_proj.weight", 0.10099738, &[-0.01105857, -0.0052388166, -0.007172522]),
        ("model.llm.layers.3.attn.gate_attn.weight", 0.15396674, &[0.0049215225, 0.0027514787, -0.0017385785]),
        ("model.llm.layers.3.attn.k_sconv.static_w", 0.01672208, &[-0.0020211134, 0.0007897014, 0.0018000179]),
        ("model.llm.layers.3.attn.k_sconv.weight_proj", 0.08948316, &[0.000801623, -0.0035835833, -0.0044008577]),
        ("model.llm.layers.3.attn.q_l2_clip.scale", 0.013999726, &[-0.0015699615, 0.0010930377, 0.0029575515]),
        ("model.llm.layers.3.attn.rel_l2_clip.scale", 0.021641705, &[-0.0011714692, -0.0012816521, 0.0020916732]),
        ("model.llm.layers.3.attn.rel_logits_proj.proj", 0.05450902, &[0.033586573, 0.0014207006, -0.002072148]),
        ("model.llm.layers.3.attn.v_sconv.static_w", 0.087333865, &[0.05431569, -0.037672926, 0.00069409236]),
        ("model.llm.layers.3.attn.v_sconv.weight_proj", 0.22987004, &[-0.02890871, 0.0130146425, -0.005647626]),
        ("model.llm.layers.3.attn.wk_dv.weight", 0.08809519, &[-0.0025984382, -0.0032723816, -0.0021608924]),
        ("model.llm.layers.3.attn.wo_ud.weight", 0.52230626, &[0.004200786, 0.0047872295, 0.0011554582]),
        ("model.llm.layers.3.attn.wq_du.weight", 0.11024279, &[0.0016946413, 0.0024328558, 0.000930737]),
        ("model.llm.layers.3.attn.wr_du.weight", 0.16391021, &[0.005121085, 0.010074297, 0.00016211692]),
        ("model.llm.layers.3.attn.wv_dv.weight", 0.52186394, &[-0.0141937705, 0.023235222, 0.037883222]),
        ("model.llm.layers.3.attn_sconv.weight", 0.11924866, &[-0.003519853, -0.0065806266, -0.010878163]),
        ("model.llm.layers.3.controllers.attn.down_weight", 0.12551056, &[0.0066313385, -0.0008666183, -0.0023167906]),
        (
            "model.llm.layers.3.controllers.attn.forget_weight",
            0.03722027,
            &[-0.00080104097, -0.0015226345, -0.0033291501],
        ),
        (
            "model.llm.layers.3.controllers.attn.gain_weight",
            0.031935647,
            &[-0.00016248437, -0.00075285096, -0.0031239055],
        ),
        ("model.llm.layers.3.controllers.k.down_weight", 0.054785717, &[0.0021434473, -0.0019902568, -0.00041483305]),
        ("model.llm.layers.3.controllers.k.forget_weight", 0.0135467835, &[-0.0025231964, -4.623975e-05, 0.0015054115]),
        ("model.llm.layers.3.controllers.k.gain_weight", 0.017606061, &[-0.0014268772, -0.000230345, 0.0012103306]),
        ("model.llm.layers.3.controllers.mlp.down_weight", 2.175412, &[0.023908364, -0.007246986, -0.23518538]),
        ("model.llm.layers.3.controllers.mlp.forget_weight", 0.44879714, &[0.017504027, -0.011912744, -0.014239606]),
        ("model.llm.layers.3.controllers.mlp.gain_weight", 0.52077657, &[-0.0061445595, 0.0051949923, 0.023490045]),
        ("model.llm.layers.3.controllers.v.down_weight", 0.47433192, &[-0.020979356, -0.00073526666, -0.0049874457]),
        ("model.llm.layers.3.controllers.v.forget_weight", 0.052328456, &[-0.0018869828, 0.0032796087, 0.0005143221]),
        ("model.llm.layers.3.controllers.v.gain_weight", 0.11210543, &[0.0013269461, -0.0048164474, -0.0018573981]),
        ("model.llm.layers.3.k_input_norm.weight", 0.021848336, &[-0.0056310683, -0.0012787944, -0.007123382]),
        ("model.llm.layers.3.mlp.experts.w13_weight", 6.168632, &[0.0072193854, -0.009142733, -0.023268297]),
        ("model.llm.layers.3.mlp.experts.w2_weight", 3.5192928, &[0.018794045, 0.023185642, 0.044407558]),
        ("model.llm.layers.3.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.3.mlp.gate.weight", 0.58373076, &[0.029239058, -0.0833215, 0.069849685]),
        ("model.llm.layers.3.mlp_norm.weight", 1.0919666, &[-0.22928937, 0.21599835, -0.020815823]),
        ("model.llm.layers.3.mlp_sconv.weight", 0.83600664, &[-0.06983175, 0.014750058, 0.07472941]),
        ("model.llm.layers.3.q_input_norm.weight", 0.042308766, &[-0.008171105, -0.0068456037, -0.004829835]),
        ("model.llm.layers.3.v_input_norm.weight", 0.0897834, &[-0.008819098, -0.00062486326, 0.003696383]),
        ("model.llm.layers.4.attn.attn_sink_proj.weight", 0.31013444, &[-0.006920678, -0.03049072, -0.012098183]),
        ("model.llm.layers.4.attn.gate_attn.weight", 0.810537, &[0.03100694, 0.02335243, 0.03873715]),
        ("model.llm.layers.4.attn.k_sconv.weight", 0.15396573, &[0.029842447, 0.014488355, -0.008285691]),
        ("model.llm.layers.4.attn.q_l2_clip.scale", 0.10532455, &[-0.0048956512, -0.0016594781, -0.006704305]),
        ("model.llm.layers.4.attn.rel_l2_clip.scale", 0.112504184, &[0.046973377, 0.045438394, 0.0020287507]),
        ("model.llm.layers.4.attn.rel_logits_proj.proj", 0.27889174, &[0.013772043, 0.03465129, -0.0054664216]),
        ("model.llm.layers.4.attn.v_sconv.weight", 0.65407896, &[-0.080550775, 0.009403851, -0.041056164]),
        ("model.llm.layers.4.attn.wk_dv.weight", 0.6727582, &[0.01210928, -0.013135321, -0.0071525676]),
        ("model.llm.layers.4.attn.wo_ud.weight", 2.468657, &[-0.022306835, -0.05717704, -0.037393622]),
        ("model.llm.layers.4.attn.wq_du.weight", 0.68271565, &[-0.0063184947, 0.0119943125, -0.005185266]),
        ("model.llm.layers.4.attn.wr_du.weight", 1.1474075, &[-0.040931694, -0.066304654, 0.0062451717]),
        ("model.llm.layers.4.attn.wv_dv.weight", 2.3981242, &[-0.13102295, -0.013057031, 0.010780644]),
        ("model.llm.layers.4.attn_norm.weight", 0.40527773, &[0.061232056, -0.03259891, 0.07013388]),
        ("model.llm.layers.4.attn_sconv.weight", 0.71268874, &[-0.026470935, 0.026243178, -0.022029772]),
        ("model.llm.layers.4.controllers.attn.down_weight", 0.9174777, &[0.0028742487, -0.019207317, -0.05420325]),
        (
            "model.llm.layers.4.controllers.attn.forget_weight",
            0.19583793,
            &[-0.008103073, -0.0028036726, -0.0024415555],
        ),
        ("model.llm.layers.4.controllers.attn.gain_weight", 0.20836447, &[0.0035477835, -0.003075338, 0.0054287584]),
        ("model.llm.layers.4.controllers.k.down_weight", 0.22670776, &[-0.008684624, -0.0016302596, -0.0005419991]),
        ("model.llm.layers.4.controllers.k.forget_weight", 0.059344295, &[-0.0025340924, 0.0004427296, -0.0047018733]),
        ("model.llm.layers.4.controllers.k.gain_weight", 0.086224124, &[-5.787409e-05, -0.0035310953, 0.00022497633]),
        ("model.llm.layers.4.controllers.mlp.down_weight", 1.6592015, &[0.11884456, 0.0594464, 0.034598548]),
        ("model.llm.layers.4.controllers.mlp.forget_weight", 0.3578633, &[0.0052141296, -0.010856869, -0.005705924]),
        ("model.llm.layers.4.controllers.mlp.gain_weight", 0.4904615, &[-0.014861714, -0.018841643, 0.009604045]),
        ("model.llm.layers.4.controllers.v.down_weight", 0.9669037, &[-0.017304096, 0.1057943, 0.074273765]),
        ("model.llm.layers.4.controllers.v.forget_weight", 0.23332869, &[-0.00079318736, 0.0011993519, 0.0023631975]),
        ("model.llm.layers.4.controllers.v.gain_weight", 0.3094418, &[-0.0035751688, 0.01209604, 0.001894105]),
        ("model.llm.layers.4.mlp.experts.w13_weight", 4.8275003, &[-0.0021983562, 0.053065717, 0.024034739]),
        ("model.llm.layers.4.mlp.experts.w2_weight", 3.0207684, &[0.00421547, 0.02783828, -0.0046330276]),
        ("model.llm.layers.4.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.4.mlp.gate.weight", 0.37553218, &[0.0062366175, 0.028259126, 0.011541501]),
        ("model.llm.layers.4.mlp_norm.weight", 0.86798507, &[0.01435596, -0.3517003, 0.035085104]),
        ("model.llm.layers.4.mlp_sconv.weight", 0.83447665, &[-0.05888654, -0.060200825, -0.05843196]),
        ("model.llm.layers.5.attn.attn_sink_proj.weight", 0.15757854, &[-0.009269776, 0.0017394192, -0.0013233339]),
        ("model.llm.layers.5.attn.gate_attn.weight", 0.099744454, &[-0.0022290852, 0.002044494, -0.0009220389]),
        ("model.llm.layers.5.attn.k_sconv.static_w", 0.013393088, &[-0.0033751463, -0.0012092069, 0.007121158]),
        ("model.llm.layers.5.attn.k_sconv.weight_proj", 0.062746614, &[-0.00704375, 0.0037796297, 0.0024627754]),
        ("model.llm.layers.5.attn.q_l2_clip.scale", 0.018580649, &[-0.00019288051, 0.0010520457, 0.0031361762]),
        ("model.llm.layers.5.attn.rel_l2_clip.scale", 0.037149176, &[0.016316192, -0.016314188, 0.0023517683]),
        ("model.llm.layers.5.attn.rel_logits_proj.proj", 0.049760588, &[-0.014430759, 0.0011269939, -0.0034607684]),
        ("model.llm.layers.5.attn.v_sconv.static_w", 0.12626965, &[0.06586299, -0.023121843, 0.022471141]),
        ("model.llm.layers.5.attn.v_sconv.weight_proj", 1.2602732, &[-0.22341974, 0.039322972, -0.18317765]),
        ("model.llm.layers.5.attn.wk_dv.weight", 0.14273742, &[-0.01392671, 0.01221724, 0.008199134]),
        ("model.llm.layers.5.attn.wo_ud.weight", 0.26446244, &[0.013523908, 1.3541838e-05, 0.008405017]),
        ("model.llm.layers.5.attn.wq_du.weight", 0.10754626, &[-0.0027624553, 0.0033179875, -0.0053514084]),
        ("model.llm.layers.5.attn.wr_du.weight", 0.17715026, &[0.0052140807, -0.013458843, -0.0070110867]),
        ("model.llm.layers.5.attn.wv_dv.weight", 0.48310733, &[-0.010451556, 0.013348952, 0.006074715]),
        ("model.llm.layers.5.attn_sconv.weight", 0.06396793, &[-0.00042312162, 0.00465798, 0.0035816855]),
        ("model.llm.layers.5.controllers.attn.down_weight", 0.07803781, &[0.0028440976, -0.00018766221, -0.002592856]),
        (
            "model.llm.layers.5.controllers.attn.forget_weight",
            0.014194227,
            &[-0.0005360297, 0.00028247604, -4.6533554e-05],
        ),
        (
            "model.llm.layers.5.controllers.attn.gain_weight",
            0.023326637,
            &[-0.00023690678, 0.00040992044, -0.00065416907],
        ),
        ("model.llm.layers.5.controllers.k.down_weight", 0.05545498, &[-0.0017221126, 0.002869028, 0.00087252236]),
        ("model.llm.layers.5.controllers.k.forget_weight", 0.010288171, &[-0.0011604519, 0.0004997094, 5.1864045e-05]),
        ("model.llm.layers.5.controllers.k.gain_weight", 0.012784118, &[-1.7046194e-05, 0.0003481115, 2.1149639e-05]),
        ("model.llm.layers.5.controllers.mlp.down_weight", 1.1000092, &[0.010018736, 0.024649559, 0.030241914]),
        (
            "model.llm.layers.5.controllers.mlp.forget_weight",
            0.28727987,
            &[-0.0042760377, -0.0045772996, -0.0019588291],
        ),
        ("model.llm.layers.5.controllers.mlp.gain_weight", 0.38956735, &[0.009012955, 0.013676417, -0.0043055853]),
        ("model.llm.layers.5.controllers.v.down_weight", 0.3131824, &[-0.009033636, 0.005550464, -0.022957802]),
        ("model.llm.layers.5.controllers.v.forget_weight", 0.07541791, &[-0.0021387844, -0.0028234927, -0.0013233878]),
        ("model.llm.layers.5.controllers.v.gain_weight", 0.12637186, &[-0.0002628186, 0.0003396713, -2.2319327e-05]),
        ("model.llm.layers.5.k_input_norm.weight", 0.026657635, &[0.0021034346, -0.0008199761, -0.000953026]),
        ("model.llm.layers.5.mlp.experts.w13_weight", 2.9747245, &[0.01695568, -0.010756346, -0.0142047815]),
        ("model.llm.layers.5.mlp.experts.w2_weight", 2.0027773, &[-0.012900945, -0.0060665198, 0.0533313]),
        ("model.llm.layers.5.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.5.mlp.gate.weight", 0.40273973, &[-0.055213697, 0.040368274, 0.009923889]),
        ("model.llm.layers.5.mlp_norm.weight", 0.5568921, &[-0.012083232, 0.04527709, -0.03709463]),
        ("model.llm.layers.5.mlp_sconv.weight", 0.5254076, &[0.035783004, 0.003697645, -0.089381754]),
        ("model.llm.layers.5.q_input_norm.weight", 0.04506682, &[-0.005743926, 0.00045356015, 0.0058436375]),
        ("model.llm.layers.5.v_input_norm.weight", 0.1789293, &[-0.044584848, -0.0064458125, -0.019557152]),
        ("model.llm.layers.6.attn.attn_sink_proj.weight", 0.0954722, &[-0.0115272645, -0.010911525, 0.0071459115]),
        ("model.llm.layers.6.attn.gate_attn.weight", 0.23280787, &[0.0065406924, -0.0016173286, -0.008630589]),
        ("model.llm.layers.6.attn.k_sconv.weight", 0.031961877, &[0.000370474, -0.0007613116, -0.0010145998]),
        ("model.llm.layers.6.attn.q_l2_clip.scale", 0.017342787, &[-0.00050663075, -0.00042252304, -0.0009710996]),
        ("model.llm.layers.6.attn.rel_l2_clip.scale", 0.065488994, &[0.00040914642, -0.0022143803, -0.009333216]),
        ("model.llm.layers.6.attn.rel_logits_proj.proj", 0.11660047, &[0.044119187, 0.0137486495, -0.032454435]),
        ("model.llm.layers.6.attn.v_sconv.weight", 0.17344199, &[-0.008784518, 0.016831672, 0.02157493]),
        ("model.llm.layers.6.attn.wk_dv.weight", 0.11916894, &[0.0018976836, -0.0017034615, 0.0023151094]),
        ("model.llm.layers.6.attn.wo_ud.weight", 0.59285915, &[0.0038352339, 0.0031708549, 0.002994557]),
        ("model.llm.layers.6.attn.wq_du.weight", 0.13326901, &[0.0009019896, 0.0002941199, 0.00033260614]),
        ("model.llm.layers.6.attn.wr_du.weight", 0.3375649, &[0.012152613, -0.0036688026, 0.0025857491]),
        ("model.llm.layers.6.attn.wv_dv.weight", 0.6906214, &[-0.029890426, -0.02273907, -0.029246971]),
        ("model.llm.layers.6.attn_norm.weight", 0.16862123, &[-0.015301992, -0.022125442, 0.047103703]),
        ("model.llm.layers.6.attn_sconv.weight", 0.19907184, &[-0.010827609, -0.023507847, -0.012030547]),
        ("model.llm.layers.6.mlp.experts.w13_weight", 1.2363255, &[-0.011031404, -0.011479268, -0.0043036286]),
        ("model.llm.layers.6.mlp.experts.w2_weight", 0.82264274, &[0.0066396953, -0.0028736265, 0.000102399674]),
        ("model.llm.layers.6.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.6.mlp.gate.weight", 0.13137001, &[2.7440517e-05, 0.006515532, 0.019622745]),
        ("model.llm.layers.6.mlp_norm.weight", 0.18145384, &[-0.04223981, -0.03909542, -0.010838505]),
        ("model.llm.layers.6.mlp_sconv.weight", 0.2748712, &[0.025416143, 0.017729975, 0.030823616]),
        ("model.llm.layers.7.attn.attn_sink_proj.weight", 0.015550975, &[0.00028827335, -0.0007159634, 0.0011456694]),
        ("model.llm.layers.7.attn.gate_attn.weight", 0.027140275, &[-0.00018718741, 0.00033332402, 0.00026193095]),
        ("model.llm.layers.7.attn.k_sconv.static_w", 0.0036153952, &[3.276694e-05, -0.00013464461, -1.2562377e-05]),
        ("model.llm.layers.7.attn.k_sconv.weight_proj", 0.020521142, &[-0.00070035446, -0.00058619806, -0.00092737214]),
        ("model.llm.layers.7.attn.q_l2_clip.scale", 0.0036883473, &[0.000405949, -2.8787217e-05, -0.00023380073]),
        ("model.llm.layers.7.attn.rel_l2_clip.scale", 0.0038670076, &[-0.00031645864, -0.00011503813, 0.0012259183]),
        ("model.llm.layers.7.attn.rel_logits_proj.proj", 0.010282493, &[0.0016469993, 0.0020700893, -0.000840513]),
        ("model.llm.layers.7.attn.v_sconv.static_w", 0.011021288, &[0.00025495305, 0.002664948, -0.0018229076]),
        ("model.llm.layers.7.attn.v_sconv.weight_proj", 0.071591906, &[-0.0003874014, -0.0028522105, 0.0034620839]),
        ("model.llm.layers.7.attn.wk_dv.weight", 0.023388023, &[-1.648389e-06, -5.8739092e-06, 0.00035060412]),
        ("model.llm.layers.7.attn.wo_ud.weight", 0.071833715, &[-0.0014511658, -0.0062768757, -0.003447688]),
        ("model.llm.layers.7.attn.wq_du.weight", 0.020101314, &[0.00013090062, -0.00032680994, 0.0004376706]),
        ("model.llm.layers.7.attn.wr_du.weight", 0.037180796, &[0.0004188111, -0.0017579866, 0.0005483515]),
        ("model.llm.layers.7.attn.wv_dv.weight", 0.07250131, &[0.0005958862, -0.0006608127, -0.0010208653]),
        ("model.llm.layers.7.attn_sconv.weight", 0.02558977, &[0.001397766, 0.0014938936, 0.0014337428]),
        ("model.llm.layers.7.k_input_norm.weight", 0.0045937514, &[0.00029920656, -0.0012878736, -2.375084e-05]),
        ("model.llm.layers.7.mlp.experts.w13_weight", 1.1127671, &[-0.0067474223, -0.033677083, 0.049458552]),
        ("model.llm.layers.7.mlp.experts.w2_weight", 0.8035065, &[0.004031355, 0.0044093467, -0.046813373]),
        ("model.llm.layers.7.mlp.gate.bias", 0.0, &[0.0, 0.0, 0.0]),
        ("model.llm.layers.7.mlp.gate.weight", 0.06498617, &[0.010296827, -0.0066361018, -0.0014621875]),
        ("model.llm.layers.7.mlp_norm.weight", 0.17605105, &[0.026479349, -0.0023329773, 0.04492807]),
        ("model.llm.layers.7.mlp_sconv.weight", 0.23523831, &[0.011227549, 0.020743996, 0.0029655322]),
        ("model.llm.layers.7.q_input_norm.weight", 0.008867762, &[0.0010680736, 0.0009932978, 0.00019823885]),
        ("model.llm.layers.7.v_input_norm.weight", 0.019778442, &[-0.00024010082, 0.005681996, 0.0032149435]),
        ("model.llm.middle_cycle_cross_pass_kv_queries", 0.11216471, &[0.0008312168, 0.019300157, 0.0065014767]),
        ("model.llm.middle_cycle_cross_pass_queries", 0.3348509, &[-0.0009644777, 0.011708567, 0.00589022]),
        ("model.llm.norm.weight", 0.30277503, &[0.009862576, -0.08493154, -0.098451026]),
        ("model.llm.unembed.weight", 1.7488251, &[0.0017246037, 0.002532447, -0.0019391123]),
    ];

    /// Returns the hidden states or logits at one flattened batch and sequence position.
    fn position_values(values: &Array, position: usize) -> Vec<f32> {
        let width = values.r#type().static_shape().unwrap().dimensions()[2];
        values.elements::<f32>().unwrap()[position * width..(position + 1) * width].to_vec()
    }

    /// Returns a chunk of one document per row that continues each row at its cached length in `lengths`. Every row
    /// holds its tokens followed by padding up to `width` positions.
    fn test_chunk(rows: &[&[i32]], lengths: &[i32], width: usize) -> DecoderInputs<Array> {
        let (mut tokens, mut positions, mut valid) = (Vec::new(), Vec::new(), Vec::new());
        for (row, &length) in rows.iter().zip(lengths) {
            for index in 0..width {
                tokens.push(row.get(index).copied().unwrap_or(0));
                positions.push(if index < row.len() { length + index as i32 } else { 0 });
                valid.push(index < row.len());
            }
        }
        DecoderInputs::new(
            Array::matrix(rows.len(), width, tokens).unwrap(),
            Array::matrix(rows.len(), width, positions).unwrap(),
            Array::matrix(rows.len(), width, vec![0i32; rows.len() * width]).unwrap(),
            Array::matrix(rows.len(), width, valid).unwrap(),
        )
    }

    #[test]
    fn test_inkling_2_decoder_specification() {
        // The specification of the release configuration names one checkpoint array per leaf.
        let specification = Inkling2Decoder::specification(&Inkling2Configuration::mini());
        let leaves = specification.named_parameters().collect::<Vec<_>>();
        let leaf = |path: &str| {
            let (_, leaf) = leaves.iter().find(|(leaf_path, _)| leaf_path.to_string() == path).unwrap();
            (leaf.name().to_string(), leaf.r#type().static_shape().unwrap().dimensions().to_vec())
        };
        assert_eq!(leaf("$.embedding"), ("model.llm.embed.weight".to_string(), vec![201_024, 2304]));
        assert_eq!(leaf("$.unembedding"), ("model.llm.unembed.weight".to_string(), vec![201_024, 2304]));
        assert_eq!(
            leaf("$.layers[1].attention_queries.0"),
            ("model.llm.attn_res.attn_queries.0".to_string(), vec![2304]),
        );
        assert_eq!(
            leaf("$.layers[5].attention_queries.0"),
            ("model.llm.attn_res.attn_queries.4".to_string(), vec![3, 2304]),
        );
        assert_eq!(
            leaf("$.layers[5].attention_norms[2]"),
            ("model.llm.layers.5.v_input_norm.weight".to_string(), vec![2304]),
        );
        assert_eq!(
            leaf("$.layers[5].attention.key_convolution.generator.0"),
            ("model.llm.layers.5.attn.k_sconv.weight_proj".to_string(), vec![32, 2304]),
        );
        assert_eq!(
            leaf("$.layers[4].attention.key_convolution.taps"),
            ("model.llm.layers.4.attn.k_sconv.weight".to_string(), vec![1024, 1, 4]),
        );
        assert_eq!(
            leaf("$.layers[23].experts.gate_up"),
            ("model.llm.layers.23.mlp.experts.w13_weight".to_string(), vec![128, 2304, 2304]),
        );
        assert_eq!(
            leaf("$.layers[6].loop_gates.0.experts.down"),
            ("model.llm.layers.6.controllers.mlp.down_weight".to_string(), vec![64, 4608]),
        );
        assert_eq!(
            leaf("$.loop_key_value_queries.0"),
            ("model.llm.middle_cycle_cross_pass_kv_queries".to_string(), vec![24, 2304]),
        );

        // Only core layers have loop gates, and only the first layer has no attention queries.
        assert!(leaves.iter().all(|(path, _)| !path.to_string().starts_with("$.layers[5].loop_gates.")));
        assert!(leaves.iter().all(|(path, _)| !path.to_string().starts_with("$.layers[0].attention_queries.")));

        // The release stores 822 language model arrays, of which 128 are the scales of packed expert projections (i.e.,
        // three per `NVFP4` projection of 20 layers and one per `MXFP8` projection of 4 layers).
        assert_eq!(leaves.len(), 822 - (20 * 2 * 3 + 4 * 2));
    }

    #[test]
    fn test_inkling_2_decoder_quantized_specification() {
        // Every pair of maximum and denominator arrays gives one outer scale array.
        let configuration = Inkling2Configuration::mini();
        let decoder = Inkling2Decoder::quantized_specification(&configuration).unwrap();
        assert_eq!(decoder.parameters().count(), 822 - 20 * 2);
    }

    #[test]
    fn test_inkling_2_decoder_random() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        assert_eq!(decoder, Inkling2Decoder::random(&configuration, 7).unwrap());
        assert_ne!(decoder, Inkling2Decoder::random(&configuration, 8).unwrap());
        let specification = Inkling2Decoder::specification(&configuration);
        for (parameter, array) in specification.parameters().zip(decoder.parameters()) {
            assert_eq!(array.r#type().as_ref(), parameter.r#type());
            let values = array.elements::<f32>().unwrap();
            let low = values.iter().fold(f32::MAX, |low, &value| low.min(value));
            let high = values.iter().fold(f32::MIN, |high, &value| high.max(value));
            if parameter.name().ends_with("norm.weight") || parameter.name().ends_with("clip.scale") {
                assert!((0.9..=1.1).contains(&low) && (0.9..=1.1).contains(&high), "{}", parameter.name());
            } else {
                assert!(low < 0.0 && high > 0.0 && low >= -1.5 && high <= 1.5, "{}", parameter.name());
            }
        }
    }

    #[test]
    fn test_inkling_2_decoder_is_quantized() {
        let configuration = test_configuration();
        assert!(!Inkling2Decoder::specification(&configuration).is_quantized());
        let configuration = configuration.with_nvfp4_layer_count(0).unwrap();
        assert!(Inkling2Decoder::quantized_specification(&configuration).unwrap().is_quantized());
    }

    #[test]
    fn test_inkling_2_decoder_try_map_unembedding() {
        let decoder = Inkling2Decoder::specification(&test_configuration());
        let result = decoder.try_map_unembedding(|projection| Err(projection.name().to_string()));
        assert_eq!(result.unwrap_err(), "model.llm.unembed.weight");
    }

    #[test]
    fn test_inkling_2_decoder_bind() {
        let configuration = test_configuration();
        let mut decoder = test_decoder(&configuration);
        let projector = FloatingExpertProjector::new(DataType::F32);
        assert!(decoder.bind(&configuration, &projector).is_ok());

        // Inference may keep just the usable vocabulary rows of the output projection at the compute type.
        let prepared = decoder.clone().into_prepared(&configuration).unwrap();
        assert!(prepared.bind(&configuration, &projector).is_ok());

        assert!(matches!(
            decoder.bind(&configuration, QuantizedExpertProjector::new(DataType::F32)),
            Err(ProgramError::InvalidArgument { message })
                if message == "Inkling 2 parameter format does not match the expert projector",
        ));

        decoder.unembedding = decoder.unembedding.slice_axis(0, 0, 59, 1).unwrap();
        let expected = format!(
            "expected Inkling 2 parameter `model.llm.unembed.weight` of type `{}` but got `{}`",
            ArrayType::new_static(DataType::F32, [64, 32]),
            ArrayType::new_static(DataType::F32, [59, 32]),
        );
        assert!(matches!(
            decoder.bind(&configuration, &projector),
            Err(ProgramError::InvalidArgument { message }) if message == expected,
        ));

        decoder.layers.pop();
        assert!(matches!(
            decoder.bind(&configuration, &projector),
            Err(ProgramError::InvalidArgument { message })
                if message == "Inkling 2 weights do not match the configured structure",
        ));
    }

    #[test]
    fn test_inkling_2_decoder_into_prepared() {
        let configuration = test_configuration().with_compute_type(DataType::BF16).unwrap();
        let decoder = test_decoder(&configuration);
        let prepared = decoder.clone().into_prepared(&configuration).unwrap();
        assert_eq!(decoder.unembedding().r#type().as_ref(), &ArrayType::new_static(DataType::F32, [64, 32]));
        assert_eq!(prepared.unembedding().r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [60, 32]));
        let model = configuration.bind(&decoder).unwrap();
        let prepared = configuration.bind(&prepared).unwrap();
        let mut cache = Inkling2Cache::zeros(&configuration, 1, 2).unwrap();
        for token in [11, 42] {
            let input = test_inputs(&[&[token]], 0);
            let expected = model.decode_step(input.tokens(), input.valid(), &cache, None).unwrap();
            assert_eq!(prepared.decode_step(input.tokens(), input.valid(), &cache, None).unwrap(), expected);
            cache = expected.1;
        }
    }

    #[test]
    fn test_inkling_2_configuration_is_trainable_parameter() {
        let configuration = test_configuration();
        let specification = Inkling2Decoder::specification(&configuration);
        let frozen = specification
            .named_parameters()
            .filter(|(path, _)| !Inkling2Configuration::is_trainable_parameter(path))
            .map(|(_, leaf)| leaf.name())
            .collect::<Vec<_>>();
        assert_eq!(frozen.len(), configuration.layer_count());
        assert!(frozen.iter().all(|name| name.ends_with(".mlp.gate.bias")));
    }

    #[test]
    fn test_inkling_2_configuration_bind() {
        // The configuration selects floating-point expert projections at its compute type.
        let configuration = test_configuration().with_compute_type(DataType::BF16).unwrap();
        let mut decoder = test_decoder(&configuration);
        let inputs = test_inputs(&[&[11, 42]], 0);
        let projector = FloatingExpertProjector::new(DataType::BF16);
        assert_eq!(
            configuration.bind(&decoder).unwrap().logits(&inputs).unwrap(),
            decoder.bind(&configuration, projector).unwrap().logits(&inputs).unwrap(),
        );

        decoder.layers.pop();
        assert!(matches!(
            configuration.bind(&decoder),
            Err(ProgramError::InvalidArgument { message })
                if message == "Inkling 2 weights do not match the configured structure",
        ));
    }

    #[test]
    fn test_inkling_2_model_embed() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();

        // Each position has unit root mean square before the normalization gain, including the last usable token.
        let tokens = Array::matrix(1, 2, vec![11i32, 59]).unwrap();
        let embeddings = model.embed(&tokens).unwrap();
        assert_eq!(embeddings.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 2, 32]));
        let gain = decoder.embedding_norm.elements::<f32>().unwrap();
        let squares = embeddings
            .elements::<f32>()
            .unwrap()
            .iter()
            .zip(gain.iter().cycle())
            .map(|(value, gain)| (value / gain).powi(2))
            .collect::<Vec<_>>();
        let mean_squares = [squares[..32].iter().sum::<f32>() / 32.0, squares[32..].iter().sum::<f32>() / 32.0];
        assert_close(&mean_squares, &[1.0, 1.0], 1e-4);

        // Tokens of another rank keep their shape, followed by the hidden axis.
        let vector = model.embed(&Array::vector(vec![11i32, 59]).unwrap()).unwrap();
        assert_eq!(vector.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 32]));

        // The embedding matrix also contains padding rows, which are never valid input identifiers.
        let tokens = Array::matrix(1, 2, vec![11i32, 60]).unwrap();
        let error = model.embed(&tokens).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "token identifier outside the vocabulary",
        ));
    }

    #[test]
    fn test_inkling_2_model_hidden_states() {
        // The states are the normalized output that a tap at the end of the schedule captures.
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[11, 42]], 0);
        let hidden = model.hidden_states(&inputs, None).unwrap();
        assert_eq!(hidden.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 2, 32]));
        assert_eq!(model.hidden_states_with_taps(&inputs, None, &[12]).unwrap().1, vec![hidden.clone()]);

        // Padding rows return zeros and leave the states of the valid positions unchanged.
        let padded = model.hidden_states(&test_inputs(&[&[11, 42]], 1), None).unwrap().elements::<f32>().unwrap();
        assert_close(&padded[..64], &hidden.elements::<f32>().unwrap(), 1e-5);
        assert_eq!(&padded[64..], &[0.0; 32]);
    }

    #[test]
    fn test_inkling_2_model_hidden_states_with_taps() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[11, 42]], 0);

        // The second pass restarts from exactly the same prelude state as the first one.
        let (hidden, taps) = model.hidden_states_with_taps(&inputs, None, &[2, 5, 6, 12]).unwrap();
        assert_eq!(taps.len(), 4);
        assert_eq!(taps[0], taps[2]);
        assert_ne!(taps[0], taps[1]);
        assert_eq!(taps[3], hidden);

        // Taps must be strictly increasing and at most the length of the schedule.
        let expected = "expected increasing tap indices in `0..=12`";
        assert!(matches!(
            model.hidden_states_with_taps(&inputs, None, &[2, 2]),
            Err(ProgramError::InvalidArgument { message }) if message == expected,
        ));
        assert!(matches!(
            model.hidden_states_with_taps(&inputs, None, &[5, 2]),
            Err(ProgramError::InvalidArgument { message }) if message == expected,
        ));
        assert!(matches!(
            model.hidden_states_with_taps(&inputs, None, &[13]),
            Err(ProgramError::InvalidArgument { message }) if message == expected,
        ));
    }

    #[test]
    fn test_inkling_2_model_hidden_states_with_taps_embeddings() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let inputs = test_inputs(&[&[11, 42]], 0);
        let replacement = test_inputs(&[&[11, 7]], 0);
        let model = configuration.bind(&decoder).unwrap();
        let embeddings = model.embed(replacement.tokens()).unwrap();

        // The supplied features replace the token lookup and bypass a second normalization.
        let states = model.hidden_states_with_taps(&inputs, Some(&embeddings), &[1]).unwrap();
        assert_eq!(states, model.hidden_states_with_taps(&replacement, None, &[1]).unwrap());
        assert_ne!(states.1, model.hidden_states_with_taps(&inputs, None, &[1]).unwrap().1);

        // `F32` features are converted to a `BF16` compute type.
        let bf16 = test_configuration().with_compute_type(DataType::BF16).unwrap();
        let bf16_model = bf16.bind(&decoder).unwrap();
        let converted = embeddings.convert_element_type(DataType::BF16).unwrap();
        assert_eq!(
            bf16_model.hidden_states_with_taps(&inputs, Some(&embeddings), &[1]).unwrap(),
            bf16_model.hidden_states_with_taps(&inputs, Some(&converted), &[1]).unwrap(),
        );

        // Features of another width or of another floating-point type are rejected.
        let expected = "expected Inkling 2 embeddings of shape `[batch, sequence, hidden]` in `f32` or `bf16`";
        for invalid in
            [embeddings.slice_axis(2, 0, 16, 1).unwrap(), embeddings.convert_element_type(DataType::F16).unwrap()]
        {
            assert!(matches!(
                model.hidden_states_with_taps(&inputs, Some(&invalid), &[1]),
                Err(ProgramError::InvalidArgument { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_inkling_2_model_project() {
        // Each state gets the soft capped products with the unembedding rows of the usable vocabulary.
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let states = (0..96).map(|index| ((index % 7) as f32 - 3.0) / 10.0).collect::<Vec<_>>();
        let hidden = Array::from_elements(ArrayType::new_static(DataType::F32, [3, 32]), &states).unwrap();
        let logits = model.project(&hidden).unwrap();
        assert_eq!(logits.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [3, 60]));
        let unembedding = decoder.unembedding.elements::<f32>().unwrap();
        let cap = configuration.logit_softcap() as f32;
        let expected = states
            .chunks(32)
            .flat_map(|state| {
                unembedding.chunks(32).take(60).map(move |row| {
                    let product = state.iter().zip(row).map(|(state, weight)| state * weight).sum::<f32>();
                    cap * (product / cap).tanh()
                })
            })
            .collect::<Vec<_>>();
        assert_close(&logits.elements::<f32>().unwrap(), &expected, 1e-4);
    }

    #[test]
    fn test_inkling_2_model_logits() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let first = [11, 42, 7, 30, 5, 9, 13, 2, 57, 15];
        let second = [8, 59, 23];
        let logits = model.logits(&test_inputs(&[&first], 0)).unwrap();
        assert_eq!(logits.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 10, 60]));
        let values = logits.elements::<f32>().unwrap();
        assert!(values.iter().all(|value| value.is_finite() && value.abs() < 30.0));
        assert!(values.iter().any(|value| value.abs() > 0.1));

        // The decoder is causal, so changing a token leaves the logits of the earlier positions unchanged.
        let mut changed = first;
        changed[6] = 14;
        let changed_logits = model.logits(&test_inputs(&[&changed], 0)).unwrap();
        for position in 0..6 {
            assert_eq!(position_values(&changed_logits, position), position_values(&logits, position));
        }
        assert_ne!(position_values(&changed_logits, 6), position_values(&logits, 6));

        // Padding and a second document that is packed into the same sequence do not change the logits of a
        // document, and the packed document gets the logits that it gets on its own.
        let packed = model.logits(&test_inputs(&[&first, &second], 2)).unwrap();
        let alone = model.logits(&test_inputs(&[&second], 0)).unwrap();
        for position in 0..10 {
            assert_close(&position_values(&packed, position), &position_values(&logits, position), 1e-4);
        }
        for position in 0..3 {
            assert_close(&position_values(&packed, 10 + position), &position_values(&alone, position), 1e-4);
        }
    }

    #[test]
    fn test_inkling_2_model_logits_compute_type() {
        // Computing at `bf16` rounds parameters and activations at every layer, so the logits are still `f32` values
        // over the usable vocabulary but they differ from the ones that are computed at `f32`.
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let inputs = test_inputs(&[&[11, 42, 7, 30]], 0);
        let reference = configuration.bind(&decoder).unwrap().logits(&inputs).unwrap();
        let configuration = configuration.with_compute_type(DataType::BF16).unwrap();
        let narrow = configuration.bind(&decoder).unwrap().logits(&inputs).unwrap();
        assert_eq!(narrow.r#type(), reference.r#type());
        assert_ne!(narrow, reference);
        assert!(narrow.elements::<f32>().unwrap().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_inkling_2_model_logits_block_scaled_experts() {
        // With block-scaled expert projections, the first 6 layers contract `NVFP4` values and the last 2 contract
        // `MXFP8` values. The forward pass rounds to nearest, so it does not depend on the random generator state, and
        // its logits differ from the floating-point ones.
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let inputs = test_inputs(&[&[11, 42, 7, 30]], 0);
        let projections = BlockScaledProjections::<EagerContext<Array, ArrayOperation<Array>>>::new().unwrap();
        let projector = |seed: u64| {
            let random_state = Array::from_elements(RandomAlgorithm::ThreeFry.state_type(), &[seed, 0]).unwrap();
            BlockScaledExpertProjector::new(
                &projections,
                configuration.nvfp4_layer_count(),
                DataType::F32,
                random_state,
            )
        };
        assert_eq!(projector(3).format(5), BlockScaledFormat::Nvfp4);
        assert_eq!(projector(3).format(6), BlockScaledFormat::Mxfp8);
        let logits = decoder.bind(&configuration, &projector(3)).unwrap().logits(&inputs).unwrap();
        let reference = configuration.bind(&decoder).unwrap().logits(&inputs).unwrap();
        assert_eq!(logits.r#type(), reference.r#type());
        assert_ne!(logits, reference);
        assert!(logits.elements::<f32>().unwrap().iter().all(|value| value.is_finite()));
        assert_eq!(decoder.bind(&configuration, &projector(4)).unwrap().logits(&inputs).unwrap(), logits);
    }

    #[test]
    fn test_inkling_2_model_logits_nvfp4_experts() {
        let configuration = test_configuration().with_compute_type(DataType::BF16).unwrap();
        let decoder = test_decoder(&configuration);
        let inputs = test_inputs(&[&[11, 42, 7]], 1);
        let logits = |count| {
            let projector = Nvfp4ExpertProjector::<EagerContext<Array, ArrayOperation<Array>>>::new(
                count,
                configuration.compute_type(),
            )
            .unwrap();
            decoder.bind(&configuration, &projector).unwrap().logits(&inputs).unwrap()
        };

        // With no layers selected, the projector reproduces the default `bf16` model through every loop visit.
        let reference = configuration.bind(&decoder).unwrap().logits(&inputs).unwrap();
        assert_eq!(logits(0), reference);
        let mixed = logits(configuration.nvfp4_layer_count());
        assert_ne!(mixed, reference);
        assert!(mixed.elements::<f32>().unwrap().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_inkling_2_model_logits_with_diagnostics() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[11, 42, 7]], 1);
        let (logits, diagnostics) = model.logits_with_diagnostics(&inputs).unwrap();
        assert_eq!(logits, model.logits(&inputs).unwrap());

        // The loop applies the 4 core layers twice, which gives 12 layer applications of the 8 layers.
        assert_eq!(configuration.layer_schedule(), vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]);
        assert_eq!(diagnostics.states().len(), 12);
        assert_eq!(diagnostics.routing_weights().len(), 12);
        for state in diagnostics.states() {
            assert_eq!(state.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 4, 32]));
        }

        // Every real token is routed to exactly 2 experts whose weights sum to the route scale.
        for weights in diagnostics.routing_weights() {
            assert_eq!(weights.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [4, 4]));
            let values = weights.elements::<f32>().unwrap();
            assert_eq!(&values[12..], &[0.0; 4]);
            for token in values[..12].as_chunks::<4>().0 {
                assert_eq!(token.iter().filter(|&&weight| weight > 0.0).count(), 2);
                assert!((token.iter().sum::<f32>() - 8.0).abs() < 1e-4);
            }
        }

        // The second pass of the loop sees messages from the first pass, so it does not repeat the first pass.
        assert_ne!(diagnostics.states()[2], diagnostics.states()[6]);
    }

    #[test]
    fn test_inkling_2_model_logits_with_diagnostics_reference_parity() {
        // The reference constants hold the outputs of the pinned floating reference implementation (i.e., the oracle
        // of NVIDIA NeMo AutoModel at commit `bdf1fff2e8e8ef3e4035308820495e593b7df089`) for the test decoder computing
        // at `f32`, on one document of 12 tokens. They were produced by exporting the test decoder with
        // `export_inkling_2_decoder` and evaluating the oracle on that checkpoint.
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let projector = FloatingExpertProjector::new(DataType::F32);
        let inputs = test_inputs(&[&[11, 42, 7, 30, 5, 9, 13, 2, 57, 15, 21, 3]], 0);
        let (logits, diagnostics) =
            decoder.bind(&configuration, &projector).unwrap().logits_with_diagnostics(&inputs).unwrap();

        // The logits and the size of the block state after every layer application agree.
        assert_close(&logits.elements::<f32>().unwrap(), &REFERENCE_LOGITS, 2e-3);
        assert_eq!(REFERENCE_STATE_NORMS.len(), diagnostics.states().len());
        for (state, expected_norm) in diagnostics.states().iter().zip(&REFERENCE_STATE_NORMS) {
            let norm = state.elements::<f32>().unwrap().iter().map(|value| value * value).sum::<f32>().sqrt();
            assert!((norm - expected_norm).abs() <= 1e-3 * expected_norm, "{norm} is not close to {expected_norm}");
        }

        // The first token is routed to the same experts in every layer application.
        for (weights, expected) in diagnostics.routing_weights().iter().zip(&REFERENCE_ROUTING) {
            let weights = weights.elements::<f32>().unwrap();
            let selected = (0..4).filter(|&expert| weights[expert] > 0.0).collect::<Vec<_>>();
            assert_eq!(selected, expected.to_vec());
        }

        // The loss and the gradient of every parameter agree, including the gradients of the parameters of the
        // looped layers, which accumulate the contributions of both of their applications.
        let labels = Array::from_elements(
            ArrayType::new_static(DataType::I32, [1, 12]),
            &[42i32, 7, 30, 5, 9, 13, 2, 57, 15, 21, 3, 0],
        )
        .unwrap();
        let weights = Array::from_elements(
            ArrayType::new_static(DataType::F32, [1, 12]),
            &[1.0f32, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        )
        .unwrap();
        let (loss, gradients) = differentiate_at(decoder)
            .with_captures((inputs, labels, weights))
            .value_and_gradient(|decoder, (inputs, labels, weights)| {
                decoder.bind(&configuration, &projector)?.loss(&inputs, &Targets::new(labels, weights))
            })
            .unwrap();
        assert_close(&loss.elements::<f32>().unwrap(), &[REFERENCE_LOSS], 1e-4);
        let expected_gradients = REFERENCE_GRADIENTS
            .iter()
            .map(|&(name, norm, head)| (name, (norm, head)))
            .collect::<HashMap<_, _>>();
        let specification = Inkling2Decoder::specification(&configuration);
        let mut compared = 0;
        for (leaf, gradient) in specification.parameters().zip(gradients.parameters()) {
            let (expected_norm, head) = expected_gradients[leaf.name()];
            let gradient = gradient.elements::<f32>().unwrap();
            let norm = gradient.iter().map(|value| value * value).sum::<f32>().sqrt();
            let tolerance = 5e-3 * expected_norm + 1e-6;
            assert!((norm - expected_norm).abs() <= tolerance, "{}: norm {norm} vs {expected_norm}", leaf.name());
            for (index, (actual, expected)) in gradient.iter().zip(head).enumerate() {
                assert!((actual - expected).abs() <= tolerance, "{}[{index}]: {actual} vs {expected}", leaf.name());
            }
            compared += 1;
        }
        assert_eq!(compared, 246);
    }

    #[test]
    fn test_inkling_2_model_loss() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let inputs = test_inputs(&[&[11, 42, 7, 30]], 1);
        let model = configuration.bind(&decoder).unwrap();
        let labels = Array::matrix(1, 5, vec![42i32, 7, 30, 0, 0]).unwrap();
        let weights = Array::matrix(1, 5, vec![0.0f32, 1.0, 1.0, 0.0, 0.0]).unwrap();
        let loss = model.loss(&inputs, &Targets::new(labels.clone(), weights)).unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::scalar(DataType::F32));

        // The loss is the mean over the supervised positions of the negative log-probabilities of their labels.
        let logits = model.logits(&inputs).unwrap();
        let negative_log_probability = |position: usize, label: usize| {
            let logits = position_values(&logits, position);
            let maximum = logits.iter().fold(f32::MIN, |maximum, &logit| maximum.max(logit));
            let normalizer = logits.iter().map(|logit| (logit - maximum).exp()).sum::<f32>().ln() + maximum;
            normalizer - logits[label]
        };
        let expected = (negative_log_probability(1, 7) + negative_log_probability(2, 30)) / 2.0;
        assert_close(&loss.elements::<f32>().unwrap(), &[expected], 1e-4);

        // A batch with no supervised positions contributes zero loss.
        let targets = Targets::new(labels, Array::matrix(1, 5, vec![0f32; 5]).unwrap());
        assert_eq!(model.loss(&inputs, &targets).unwrap().elements::<f32>().unwrap(), vec![0.0]);
    }

    #[test]
    fn test_inkling_2_model_score() {
        // Small visits each layer once. Mini runs its core three times. Predict across a chunk boundary
        // and compare the score of the continuation with the full vocabulary distribution.
        for passes in [1, 3] {
            let configuration = test_configuration_with_schedule(8, passes);
            let decoder = test_decoder(&configuration);
            let model = configuration.bind(&decoder).unwrap();
            let inputs = test_inputs(&[&[11, 42, 7]], 0);
            let logits = position_values(&model.logits(&inputs).unwrap(), 1);
            let expected = logits[7] - logits.iter().map(|value| value.exp()).sum::<f32>().ln();

            let cache = Inkling2Cache::zeros(&configuration, 1, 3).unwrap();
            let prefix = test_inputs(&[&[11, 42]], 0);
            let rows = Array::vector(vec![1i32]).unwrap();
            let (hidden, _) = model.extend(&prefix, &cache, &rows, None).unwrap();
            let labels = Array::vector(vec![7i32]).unwrap();
            let score = model.score(&hidden, &labels, 17).unwrap();
            assert_close(&score.elements::<f32>().unwrap(), &[expected], 1e-4);
        }
    }

    #[test]
    fn test_inkling_2_model_extend() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[11, 42, 7, 30, 5, 9, 13, 2, 57, 15], &[8, 14, 24, 10]], 0);
        let reference = model.hidden_states(&inputs, None).unwrap();
        let empty = Inkling2Cache::zeros(&configuration, 2, 10).unwrap();

        // The second row has a shorter valid prefix. A prefill can skip prediction altogether.
        let chunk = test_chunk(&[&[11, 42, 7], &[8]], &[0, 0], 3);
        let rows = Array::vector(Vec::<i32>::new()).unwrap();
        let (selected, cache) = model.extend(&chunk, &empty, &rows, None).unwrap();
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), vec![3, 1]);
        assert_eq!(selected.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [0, 32]));

        // Wrap the local ring twice within a chunk and select both early and late predictions.
        let chunk = test_chunk(&[&[30, 5, 9, 13, 2, 57], &[14, 24]], &[3, 1], 6);
        let rows = Array::vector(vec![0i32, 5, 7, 8]).unwrap();
        let (selected, cache) = model.extend(&chunk, &cache, &rows, None).unwrap();
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), vec![9, 3]);
        let selected = selected.elements::<f32>().unwrap();
        for (row, position) in [3, 8, 12].into_iter().enumerate() {
            assert_close(&selected[row * 32..(row + 1) * 32], &position_values(&reference, position), 1e-4);
        }
        assert_eq!(&selected[96..], &[0.0; 32]);

        // Fill the first row and keep it idle at full capacity while the second row advances. The idle row retains
        // every cache leaf.
        let rows = Array::vector(vec![0i32]).unwrap();
        let (_, full) = model.extend(&test_chunk(&[&[15], &[]], &[9, 3], 1), &cache, &rows, None).unwrap();
        let rows = Array::vector(vec![1i32]).unwrap();
        let (selected, next) = model.extend(&test_chunk(&[&[], &[10]], &[10, 3], 1), &full, &rows, None).unwrap();
        assert_eq!(next.lengths().elements::<i32>().unwrap(), vec![10, 4]);
        assert_close(&selected.elements::<f32>().unwrap(), &position_values(&reference, 13), 1e-4);
        for (actual, expected) in next.parameters().zip(full.parameters()) {
            assert_eq!(actual.slice_axis(0, 0, 1, 1).unwrap(), expected.slice_axis(0, 0, 1, 1).unwrap());
        }

        // Each row's valid prefix starts at its cached length and must fit within capacity.
        let rows = Array::vector(vec![0i32]).unwrap();
        let error = model.extend(&test_chunk(&[&[15, 21], &[10]], &[9, 3], 2), &cache, &rows, None).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "key and value cache capacity exceeded",
        ));
        let expected = "key and value cache expects one contiguous document per row at the current length";
        let error = model.extend(&test_chunk(&[&[15], &[10]], &[9, 2], 1), &cache, &rows, None).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == expected,
        ));

        // The cache must have one row per input row.
        assert!(matches!(
            model.extend(&test_chunk(&[&[15]], &[9], 1), &cache, &rows, None),
            Err(ProgramError::InvalidArgument { message })
                if message == "Inkling 2 cache does not match the configuration and input batch",
        ));
    }

    #[test]
    fn test_inkling_2_model_extend_embeddings() {
        // The supplied embeddings replace the token lookup in both the predictions and the cache.
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let cache = Inkling2Cache::zeros(&configuration, 2, 6).unwrap();
        let inputs = test_chunk(&[&[11, 42, 7], &[8]], &[0, 0], 3);
        let replacement = test_chunk(&[&[11, 7, 7], &[9]], &[0, 0], 3);
        let embeddings = model.embed(replacement.tokens()).unwrap();
        let rows = Array::vector(vec![2i32, 3]).unwrap();
        let extended = model.extend(&inputs, &cache, &rows, Some(&embeddings)).unwrap();
        assert_eq!(extended, model.extend(&replacement, &cache, &rows, None).unwrap());
        assert_ne!(extended, model.extend(&inputs, &cache, &rows, None).unwrap());
    }

    #[test]
    fn test_inkling_2_model_extend_with_taps() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[11, 42, 7, 30, 5, 9, 13, 2, 57, 15], &[8, 14, 24, 10]], 0);
        let taps = [2, 6, 12];
        let (_, expected) = model.hidden_states_with_taps(&inputs, None, &taps).unwrap();
        let empty = Inkling2Cache::zeros(&configuration, 2, 10).unwrap();
        let chunk = test_chunk(&[&[11, 42, 7, 30, 5, 9, 13, 2, 57], &[8, 14, 24]], &[0, 0], 9);
        let rows = Array::vector(Vec::<i32>::new()).unwrap();
        let (_, cache) = model.extend(&chunk, &empty, &rows, None).unwrap();

        // The next step sees both the retained keys and all convolution histories after the first row wrapped the local
        // ring twice, and also for the shorter row.
        let chunk = test_chunk(&[&[15], &[10]], &[9, 3], 1);
        let (hidden, actual, cache) = model.extend_with_taps(&chunk, &cache, None, &taps).unwrap();
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), vec![10, 4]);
        assert_eq!(actual.len(), taps.len());
        assert_eq!(actual[2], hidden);
        for (state, expected) in actual.iter().zip(expected) {
            let values = state.elements::<f32>().unwrap();
            assert_close(&values[..32], &position_values(&expected, 9), 1e-4);
            assert_close(&values[32..], &position_values(&expected, 13), 1e-4);
        }
    }

    #[test]
    fn test_inkling_2_model_decode_step() {
        // Cross the convolution width, local window, logarithmic scale floor and relative position band.
        let document = [11, 42, 7, 30, 5, 9, 13, 2];
        let inputs = test_inputs(&[&document], 0);
        for compute_type in [DataType::F32, DataType::BF16] {
            let configuration = test_configuration().with_compute_type(compute_type).unwrap();
            let decoder = test_decoder(&configuration);
            let reference = configuration.bind(&decoder).unwrap().logits(&inputs).unwrap();

            // The released model can keep its unpacked expert projections in the compute type.
            let specification = Inkling2Decoder::specification(&configuration);
            let mut names = specification.parameters().map(|specification| specification.name());
            let decoder = decoder
                .map_parameters(|array| match names.next().unwrap() {
                    name if name.ends_with("experts.w13_weight") || name.ends_with("experts.w2_weight") => {
                        array.convert_element_type(compute_type).unwrap()
                    }
                    _ => array,
                })
                .unwrap();
            let model = configuration.bind(&decoder).unwrap();
            let mut cache = Inkling2Cache::zeros(&configuration, 1, document.len()).unwrap();
            for (position, token) in document.iter().enumerate() {
                let input = test_inputs(&[&[*token]], 0);
                let (logits, next) = model.decode_step(input.tokens(), input.valid(), &cache, None).unwrap();
                assert_eq!(logits.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 1, 60]));
                assert_close(&position_values(&logits, 0), &position_values(&reference, position), 1e-4);
                assert_eq!(next.lengths().elements::<i32>().unwrap(), vec![position as i32 + 1]);
                cache = next;
            }
            let leaves =
                cache.named_parameters().map(|(path, leaf)| (path.to_string(), leaf)).collect::<HashMap<_, _>>();
            assert_ne!(leaves["$.visits[2].keys"], leaves["$.visits[6].keys"]);
            assert_ne!(leaves["$.visits[2].experts_history"], leaves["$.visits[6].experts_history"]);

            // A full row stays unchanged even when the caller provides another active token.
            let input = test_inputs(&[&[5]], 0);
            let (logits, next) = model.decode_step(input.tokens(), input.valid(), &cache, None).unwrap();
            assert_eq!(position_values(&logits, 0), vec![0.0; 60]);
            assert_eq!(next, cache);
        }
    }

    #[test]
    fn test_inkling_2_model_decode_step_selected_projections() {
        /// Checks the number of projections that reach both contractions in single-row decoding.
        struct SelectedProjections(FloatingExpertProjector);

        impl ExpertProjector<Array> for SelectedProjections {
            fn project_shared(&self, layer: usize, input: &Array, weights: &Array) -> Result<Array, ProgramError> {
                assert_eq!(weights.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 64, 32]));
                self.0.project_shared(layer, input, weights)
            }

            fn project_grouped(&self, layer: usize, input: &Array, weights: &Array) -> Result<Array, ProgramError> {
                assert_eq!(weights.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 32, 32]));
                self.0.project_grouped(layer, input, weights)
            }
        }

        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let projector = SelectedProjections(FloatingExpertProjector::new(DataType::F32));
        let cache = Inkling2Cache::zeros(&configuration, 1, 1).unwrap();
        let input = test_inputs(&[&[11]], 0);
        let (logits, _) = decoder
            .bind(&configuration, &projector)
            .unwrap()
            .decode_step(input.tokens(), input.valid(), &cache, None)
            .unwrap();
        assert_eq!(logits, decoder.bind(&configuration, &projector.0).unwrap().logits(&input).unwrap());
    }

    #[test]
    fn test_inkling_2_model_decode_step_selected_routes() {
        /// Records the projections that receive indices together with the full stack.
        struct Routes {
            /// Ordinary contractions used for both paths.
            projector: FloatingExpertProjector,

            /// Physical layers and contractions in evaluation order.
            calls: RefCell<Vec<(usize, &'static str)>>,
        }

        impl ExpertProjector<Array> for Routes {
            fn project_selected_shared(
                &self,
                layer: usize,
                input: &Array,
                weights: &Array,
                indices: &Array,
            ) -> Result<Array, ProgramError> {
                assert_eq!(input.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [1, 32]));
                assert_eq!(weights.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [4, 64, 32]));
                assert_eq!(indices, &Array::vector(vec![1i32, 3]).unwrap());
                self.calls.borrow_mut().push((layer, "shared"));
                self.projector.project_selected_shared(layer, input, weights, indices)
            }

            fn project_selected_grouped(
                &self,
                layer: usize,
                input: &Array,
                weights: &Array,
                indices: &Array,
            ) -> Result<Array, ProgramError> {
                assert_eq!(input.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [1, 2, 32]));
                assert_eq!(weights.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [4, 32, 32]));
                assert_eq!(indices, &Array::vector(vec![1i32, 3]).unwrap());
                self.calls.borrow_mut().push((layer, "grouped"));
                self.projector.project_selected_grouped(layer, input, weights, indices)
            }
        }

        let configuration = test_configuration().with_compute_type(DataType::BF16).unwrap();

        // Expert 3 wins and expert 1 wins the tie with expert 2. Both projections receive them in index order.
        let specification = Inkling2Decoder::specification(&configuration);
        let mut names = specification.parameters().map(|specification| specification.name());
        let decoder = test_decoder(&configuration)
            .map_parameters(|array| match names.next().unwrap() {
                name if name.ends_with("mlp.gate.weight") => array.zero_like().unwrap(),
                name if name.ends_with("mlp.gate.bias") => Array::vector(vec![0.0f32, 1.0, 1.0, 2.0]).unwrap(),
                _ => array,
            })
            .unwrap();
        let projector = FloatingExpertProjector::new(DataType::BF16);
        let routes = Routes { projector, calls: RefCell::default() };
        let model = decoder.bind(&configuration, &routes).unwrap();
        let reference = configuration.bind(&decoder).unwrap();
        let input = test_inputs(&[&[11]], 0);
        let cache = Inkling2Cache::zeros(&configuration, 1, 1).unwrap();
        assert_eq!(
            model.decode_step(input.tokens(), input.valid(), &cache, None).unwrap(),
            reference.decode_step(input.tokens(), input.valid(), &cache, None).unwrap(),
        );
        let expected = configuration
            .layer_schedule()
            .into_iter()
            .flat_map(|layer| [(layer, "shared"), (layer, "grouped")])
            .collect::<Vec<_>>();
        assert_eq!(routes.calls.take(), expected);

        // Full forward and batched decode select each row independently.
        let input = test_inputs(&[&[11, 42]], 0);
        let actual = model.logits(&input).unwrap();
        assert_eq!(actual, reference.logits(&input).unwrap());
        let expected = configuration
            .layer_schedule()
            .into_iter()
            .flat_map(|layer| [(layer, "shared"), (layer, "grouped")].repeat(2))
            .collect::<Vec<_>>();
        assert_eq!(routes.calls.take(), expected);

        let cache = Inkling2Cache::zeros(&configuration, 2, 1).unwrap();
        let tokens = Array::matrix(2, 1, vec![11i32, 42]).unwrap();
        let active = Array::matrix(2, 1, vec![true, true]).unwrap();
        let actual = model.decode_step(&tokens, &active, &cache, None).unwrap();
        assert_eq!(actual, reference.decode_step(&tokens, &active, &cache, None).unwrap());
        assert_eq!(routes.calls.take(), expected);
    }

    #[test]
    fn test_inkling_2_model_decode_step_imported_projections() {
        let configuration = test_configuration();
        let decoder = Inkling2Importer::new(configuration.clone())
            .with_quantized(true)
            .import(&test_packed_checkpoint(), |_, array| Ok(array))
            .unwrap();

        // Cached steps must select the same experts and their corresponding scales as full sequences on every visit,
        // including when the loop revisits a layer.
        let model = decoder.bind(&configuration, QuantizedExpertProjector::new(configuration.compute_type())).unwrap();
        let tokens = [11, 42];
        let logits = model.logits(&test_inputs(&[&tokens], 0)).unwrap();
        let mut cache = Inkling2Cache::zeros(&configuration, 1, tokens.len()).unwrap();
        for (position, token) in tokens.iter().enumerate() {
            let input = test_inputs(&[&[*token]], 0);
            let (actual, next) = model.decode_step(input.tokens(), input.valid(), &cache, None).unwrap();
            let expected = logits.slice_axis(1, position, position + 1, 1).unwrap();
            assert_eq!(actual, expected);
            cache = next;
        }
    }

    #[test]
    fn test_inkling_2_model_decode_step_inactive_single_row() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let empty = Inkling2Cache::zeros(&configuration, 1, 2).unwrap();
        let first = test_inputs(&[&[11]], 0);
        let (_, mut cache) = model.decode_step(first.tokens(), first.valid(), &empty, None).unwrap();
        let second = test_inputs(&[&[42]], 0);

        // Preserve even the occupied first slot when the inactive update uses zero as its safe offset.
        let inactive = Array::matrix(1, 1, vec![false]).unwrap();
        let (logits, next) = model.decode_step(second.tokens(), &inactive, &cache, None).unwrap();
        assert_eq!(next, cache);
        assert_eq!(logits.elements::<f32>().unwrap(), vec![0.0; 60]);

        // An active row whose length, the first leaf of the cache, is outside `0..capacity` also stays unchanged.
        *cache.parameters_mut().next().unwrap() = Array::matrix(1, 1, vec![2]).unwrap();
        let (logits, next) = model.decode_step(second.tokens(), second.valid(), &cache, None).unwrap();
        assert_eq!(next, cache);
        assert_eq!(logits.elements::<f32>().unwrap(), vec![0.0; 60]);

        *cache.parameters_mut().next().unwrap() = Array::matrix(1, 1, vec![i32::MIN]).unwrap();
        let (logits, next) = model.decode_step(second.tokens(), second.valid(), &cache, None).unwrap();
        assert_eq!(next, cache);
        assert_eq!(logits.elements::<f32>().unwrap(), vec![0.0; 60]);

        *cache.parameters_mut().next().unwrap() = Array::matrix(1, 1, vec![i32::MAX]).unwrap();
        let (logits, next) = model.decode_step(second.tokens(), second.valid(), &cache, None).unwrap();
        assert_eq!(next, cache);
        assert_eq!(logits.elements::<f32>().unwrap(), vec![0.0; 60]);
    }

    #[test]
    fn test_inkling_2_model_decode_step_inactive_rows() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[11, 7, 30], &[42, 9, 2]], 0);
        let reference = model.logits(&inputs).unwrap();
        let mut cache = Inkling2Cache::zeros(&configuration, 2, 3).unwrap();

        // Rows can pause, resume, advance together at different offsets and reach capacity separately.
        for (tokens, active, lengths, positions) in [
            ([11, 0], [true, false], [1, 0], [Some(0), None]),
            ([0, 42], [false, true], [1, 1], [None, Some(3)]),
            ([7, 0], [true, false], [2, 1], [Some(1), None]),
            ([30, 9], [true, true], [3, 2], [Some(2), Some(4)]),
            ([0, 2], [true, true], [3, 3], [None, Some(5)]),
        ] {
            let tokens = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 1]), &tokens).unwrap();
            let mask = Array::from_elements(ArrayType::new_static(DataType::Boolean, [2, 1]), &active).unwrap();
            let (logits, next) = model.decode_step(&tokens, &mask, &cache, None).unwrap();
            assert_eq!(next.lengths().elements::<i32>().unwrap(), lengths.to_vec());
            for (row, position) in positions.into_iter().enumerate() {
                if let Some(position) = position {
                    assert_close(&position_values(&logits, row), &position_values(&reference, position), 1e-4);
                } else {
                    assert_eq!(position_values(&logits, row), vec![0.0; 60]);
                    for (before, after) in cache.parameters().zip(next.parameters()) {
                        let bytes = before.logical_bytes();
                        let size = bytes.len() / 2;
                        let range = row * size..(row + 1) * size;
                        assert_eq!(&after.logical_bytes()[range.clone()], &bytes[range]);
                    }
                }
            }
            cache = next;
        }
    }

    #[test]
    fn test_inkling_2_model_decode_step_append() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let input = test_inputs(&[&[11]], 0);
        let cache = Inkling2Cache::zeros(&configuration, 1, 1).unwrap();
        let (tokens, active) = (input.tokens(), input.valid());
        let expected = model.decode_step(tokens, active, &cache, None).unwrap();
        let mut visits = 0;
        let mut append = |keys: &Array, values: &Array, key: &Array, value: &Array, lengths: &Array, mask: &Array| {
            assert_eq!(lengths, cache.lengths());
            assert_eq!(mask, active);
            assert_eq!(keys, cache.visits()[visits].keys());
            assert_eq!(values, cache.visits()[visits].values());
            visits += 1;
            Ok((key.clone(), value.clone()))
        };
        let result = model.decode_step(tokens, active, &cache, Some(&mut append)).unwrap();
        assert_eq!(visits, 12);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_inkling_2_model_decode_step_append_invalid_lengths() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let mut cache = Inkling2Cache::zeros(&configuration, 3, 2).unwrap();
        let integers = ArrayType::new_static(DataType::I32, [3, 1]);
        *cache.parameters_mut().next().unwrap() =
            Array::from_elements(integers.clone(), &[i32::MIN, 2, i32::MAX]).unwrap();
        let tokens = Array::from_elements(integers, &[11, 42, 7]).unwrap();
        let active = Array::from_elements(ArrayType::new_static(DataType::Boolean, [3, 1]), &[true; 3]).unwrap();
        let mut append = |keys: &Array, values: &Array, _: &Array, _: &Array, lengths: &Array, mask: &Array| {
            assert_eq!(lengths, cache.lengths());
            assert_eq!(mask.elements::<bool>().unwrap(), vec![false; 3]);
            Ok((keys.clone(), values.clone()))
        };
        let (logits, next) = model.decode_step(&tokens, &active, &cache, Some(&mut append)).unwrap();
        assert_eq!(logits.elements::<f32>().unwrap(), vec![0.0; 3 * 60]);
        assert_eq!(next, cache);
    }

    #[test]
    fn test_inkling_2_model_decode_step_invalid_state() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let input = test_inputs(&[&[11]], 0);
        let cache = Inkling2Cache::zeros(&configuration, 1, 2).unwrap();
        let (tokens, active) = (input.tokens(), input.valid());
        let mut append =
            |_: &Array, _: &Array, key: &Array, value: &Array, _: &Array, _: &Array| Ok((key.clone(), value.clone()));
        let result = model.decode_step(tokens, active, &cache, Some(&mut append));
        let actual = ArrayType::new_static(DataType::F32, [1, 1, 2, 8]);
        let expected = format!("expected updated keys of type `f32` and shape `[1, 2, 2, 8]` but got `{actual}`");
        assert!(matches!(
            result,
            Err(ProgramError::InvalidArgument { message }) if message == expected,
        ));

        // The cache of a decoder without the loop has fewer visits.
        let cache = Inkling2Cache::zeros(&test_configuration_with_schedule(8, 1), 1, 2).unwrap();
        assert!(matches!(
            model.decode_step(tokens, active, &cache, None),
            Err(ProgramError::InvalidArgument { message })
                if message == "Inkling 2 cache does not match the configuration",
        ));

        // Malformed lengths, the first leaf of the cache, report the cache error before the active rows are checked.
        let mut cache = Inkling2Cache::zeros(&configuration, 1, 2).unwrap();
        *cache.parameters_mut().next().unwrap() = Array::matrix(2, 1, vec![0, 0]).unwrap();
        let inactive = Array::matrix(1, 1, vec![false]).unwrap();
        let actual = ArrayType::new_static(DataType::I32, [2, 1]);
        let expected = format!("expected lengths of type `i32` and shape `[1, 1]` but got `{actual}`");
        assert!(matches!(
            model.decode_step(tokens, &inactive, &cache, None),
            Err(ProgramError::InvalidArgument { message }) if message == expected,
        ));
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
