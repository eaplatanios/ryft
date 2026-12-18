//! Gemma 4 text decoder, including its tied output projection, optional parallel experts and per-layer inputs.
//!
//! Use [`Gemma4Configuration::bind`] to check a parameterized structure against a configuration. Training and
//! incremental evaluation use the same layers. Only incremental calls carry a [`Gemma4Cache`].

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, Div, GatherMode, Mul, Parameter, ParameterPath,
    ParameterPathSegment, Parameterized, ProgramError, ReductionKind, TopK,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::experts::ExpertGroups;
use crate::gemma::attention::{Gemma4Attention, Positions};
use crate::gemma::cache::Gemma4Cache;
use crate::gemma::configuration::Gemma4Configuration;
use crate::layers::{gelu, linear, random_array, rms_norm, scale, static_shape};
use crate::sequences::{validate_array, validate_indices};
use crate::{DecoderInputs, DecoderOperations, Targets, scoring};

/// Physical Gemma 4 weights. The embedding is also the output projection, so gradients from both uses accumulate
/// in one parameter. The per-layer scalars are checkpoint buffers. Keep them fixed during optimizer updates.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4Decoder<P: Parameter> {
    /// Shared input and output table, without the input scale.
    embedding: P,

    /// Additional E2B and E4B inputs in layer order.
    per_layer_inputs: Option<Gemma4LayerInputs<P>>,

    /// Physical decoder layers, including consumers of earlier keys and values.
    layers: Vec<Gemma4Layer<P>>,

    /// Final normalization gain for every use of the tied output projection.
    output_norm: P,
}

/// Token-identity table and context-dependent projection packed across all E2B or E4B layers.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4LayerInputs<P: Parameter> {
    embedding: P,
    projection: P,
    norm: P,
}

/// Attention, feed-forward and optional per-layer residual weights of one decoder layer.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4Layer<P: Parameter> {
    input_norm: P,
    attention: Gemma4Attention<P>,
    attention_norm: P,
    feed_forward_norm: P,
    gate: P,
    up: P,
    down: P,
    experts: Option<Gemma4Experts<P>>,
    output_norm: P,

    /// Gate, projection and post-normalization gain of the per-layer residual.
    per_layer_input: Option<(P, P, P)>,

    /// Immutable scale applied to the complete output, including the residual.
    scalar: P,
}

/// Parallel routed branch of a 26B-A4B decoder layer, including its input and output gains.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4Experts<P: Parameter> {
    router: P,
    scale: P,
    expert_scale: P,
    input_norm: P,

    /// One stack of expert matrices, with the gate rows preceding the up projection in each matrix.
    gate_up: P,

    down: P,
    dense_norm: P,
    output_norm: P,
}

impl Gemma4Decoder<ArraySpecification> {
    /// Returns the names and shapes of the decoder's `F32` master parameters.
    /// A layer that reuses a preceding layer's keys and values has no key or value parameters of its own.
    pub fn specification(configuration: &Gemma4Configuration) -> Self {
        let width = configuration.hidden_size();
        let vocabulary = configuration.vocabulary_size();
        let size = configuration.per_layer_input_size();
        let total = size * configuration.layer_count();
        let prefix = "model.language_model";
        Self {
            embedding: specification(prefix, "embed_tokens.weight", &[vocabulary, width]),
            per_layer_inputs: (size > 0).then(|| Gemma4LayerInputs {
                embedding: specification(prefix, "embed_tokens_per_layer.weight", &[vocabulary, total]),
                projection: specification(prefix, "per_layer_model_projection.weight", &[total, width]),
                norm: specification(prefix, "per_layer_projection_norm.weight", &[size]),
            }),
            layers: (0..configuration.layer_count())
                .map(|layer| {
                    Gemma4Layer::specification(configuration, layer, &format!("model.language_model.layers.{layer}"))
                })
                .collect(),
            output_norm: specification(prefix, "norm.weight", &[width]),
        }
    }
}

impl Gemma4Decoder<Array> {
    /// Generates deterministic `F32` parameters for testing and experiments. Norm gains, router scales and layer
    /// scalars start at one. Matrices use independent uniform streams keyed by checkpoint name and `seed`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a parameter cannot be materialized on the host.
    pub fn random(configuration: &Gemma4Configuration, seed: u64) -> Result<Self, ProgramError> {
        Gemma4Decoder::specification(configuration).try_map_parameters(|parameter| {
            let shape = parameter.r#type().static_dimensions().unwrap();
            if shape.len() == 1 {
                Array::from_elements(parameter.r#type().clone(), &vec![1f32; shape[0]])
            } else {
                random_array(&parameter, 0.0, (3.0 / *shape.last().unwrap() as f32).sqrt(), seed)
            }
        })
    }
}

impl Gemma4Layer<ArraySpecification> {
    /// Describes one physical layer, including the wider projections on E2B reuse layers.
    pub(super) fn specification(configuration: &Gemma4Configuration, layer: usize, prefix: &str) -> Self {
        let width = configuration.hidden_size();
        let hidden = configuration.intermediate_size(layer);
        let size = configuration.per_layer_input_size();
        let count = configuration.expert_count();
        let expert = configuration.expert_size();
        Self {
            input_norm: specification(prefix, "input_layernorm.weight", &[width]),
            attention: Gemma4Attention::specification(configuration, layer, prefix),
            attention_norm: specification(prefix, "post_attention_layernorm.weight", &[width]),
            feed_forward_norm: specification(prefix, "pre_feedforward_layernorm.weight", &[width]),
            gate: specification(prefix, "mlp.gate_proj.weight", &[hidden, width]),
            up: specification(prefix, "mlp.up_proj.weight", &[hidden, width]),
            down: specification(prefix, "mlp.down_proj.weight", &[width, hidden]),
            experts: (count > 0).then(|| Gemma4Experts {
                router: specification(prefix, "router.proj.weight", &[count, width]),
                scale: specification(prefix, "router.scale", &[width]),
                expert_scale: specification(prefix, "router.per_expert_scale", &[count]),
                input_norm: specification(prefix, "pre_feedforward_layernorm_2.weight", &[width]),
                gate_up: specification(prefix, "experts.gate_up_proj", &[count, 2 * expert, width]),
                down: specification(prefix, "experts.down_proj", &[count, width, expert]),
                dense_norm: specification(prefix, "post_feedforward_layernorm_1.weight", &[width]),
                output_norm: specification(prefix, "post_feedforward_layernorm_2.weight", &[width]),
            }),
            output_norm: specification(prefix, "post_feedforward_layernorm.weight", &[width]),
            per_layer_input: (size > 0).then(|| {
                (
                    specification(prefix, "per_layer_input_gate.weight", &[size, width]),
                    specification(prefix, "per_layer_projection.weight", &[width, size]),
                    specification(prefix, "post_per_layer_input_norm.weight", &[width]),
                )
            }),
            scalar: specification(prefix, "layer_scalar", &[1]),
        }
    }
}

/// A configuration bound to compatible weights. The binding borrows arrays or tracers without copying parameters.
/// Use [`Self::logits`] or [`Self::loss`] for full sequences and [`Self::extend`] for a prompt chunk or a decode step.
pub struct Gemma4Model<'o, V: Parameter> {
    configuration: &'o Gemma4Configuration,
    decoder: &'o Gemma4Decoder<V>,
}

impl Gemma4Configuration {
    /// Returns whether a decoder, vision or audio parameter participates in gradient updates. Use paths relative
    /// to the corresponding parameter tree. Exclude layer scalars, clipping bounds and standardization buffers
    /// from optimizer updates, including decoupled weight decay.
    pub fn is_trainable_parameter(path: &ParameterPath) -> bool {
        !path.segments().any(|segment| {
            matches!(segment, ParameterPathSegment::Field(name)
                if matches!(name.as_ref(), "scalar" | "bounds" | "standardization"))
        })
    }

    /// Binds a decoder to this configuration for training or inference.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible parameters. Each parameter must have the specified shape
    /// and hold `F32` or `BF16` values. Sharding remains a property of the supplied arrays.
    pub fn bind<'o, V: ArrayOperations>(
        &'o self,
        decoder: &'o Gemma4Decoder<V>,
    ) -> Result<Gemma4Model<'o, V>, ProgramError>
    where
        V::Type: ArrayMemberType,
    {
        let expected = Gemma4Decoder::specification(self);
        if expected.parameter_structure() != decoder.parameter_structure() {
            return Err(ProgramError::InvalidArgument {
                message: "Gemma 4 weights do not match the configured structure".to_string(),
            });
        }
        for (parameter, specification) in decoder.parameters().zip(expected.parameters()) {
            let actual = parameter.r#type();
            let actual = actual.as_array_type()?;
            if !matches!(actual.data_type(), DataType::F32 | DataType::BF16)
                || actual.shape() != specification.r#type().shape()
            {
                return Err(ProgramError::InvalidArgument {
                    message: format!("incompatible Gemma 4 parameter `{}` of type `{actual}`", specification.name()),
                });
            }
        }
        Ok(Gemma4Model { configuration: self, decoder })
    }
}

impl<V: DecoderOperations> Gemma4Model<'_, V>
where
    V::Type: ArrayMemberType,
{
    /// Looks up valid token identifiers and scales embeddings by the square root of the residual width.
    /// The padding row (token zero) receives gradients only through the tied output projection.
    /// Use [`Gemma4Media::insert`](crate::gemma::Gemma4Media::insert) to replace media positions in the result.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] unless all identifiers are `i32` values in the vocabulary.
    pub fn embed(&self, tokens: &V) -> Result<V, ProgramError> {
        validate_array(tokens, "tokens", DataType::I32, &static_shape(tokens)?)?;
        validate_indices(tokens, self.configuration.vocabulary_size(), "token identifier outside the vocabulary")?;
        self.lookup(tokens, &self.decoder.embedding, self.configuration.hidden_size())
    }

    /// Returns final normalized states of shape `[batch, sequence, hidden]`. Padding rows return zeros.
    ///
    /// Supply `embeddings` to use a merged sequence of token and media embeddings. Keep the token IDs for
    /// per-layer lookups, using the padding ID at media positions. An optional `i32` array `visual_groups`
    /// of shape `[batch, sequence]` assigns each contiguous run of image or video placeholders a distinct
    /// positive group and other tokens zero. Frame timestamps and markers separate runs.
    /// Only local layers of variants with bidirectional vision attend to later positions within a group.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for malformed [documents](DecoderInputs::validate_documents), a sequence
    /// exceeding the context length, or incompatible embeddings or visual groups.
    pub fn hidden_states(
        &self,
        inputs: &DecoderInputs<V>,
        embeddings: Option<&V>,
        visual_groups: Option<&V>,
    ) -> Result<V, ProgramError> {
        Ok(self.forward(inputs, embeddings, visual_groups, None)?.0)
    }

    /// Projects normalized states through the unscaled, tied token embedding and soft caps the logits in `F32`.
    pub fn project(&self, hidden: &V) -> Result<V, ProgramError> {
        let configuration = self.configuration;
        scoring::logits(
            hidden,
            &self.decoder.embedding,
            configuration.vocabulary_size(),
            configuration.compute_type(),
            configuration.logit_softcap(),
        )
    }

    /// Computes next-token logits of shape `[batch, sequence, vocabulary]` over packed documents.
    pub fn logits(&self, inputs: &DecoderInputs<V>) -> Result<V, ProgramError> {
        self.project(&self.hidden_states(inputs, None, None)?)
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

    /// Computes the log probability of each label from normalized hidden states. The `i32` labels have the
    /// leading dimensions of `hidden`. Each tile covers up to `tile_size` classes.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty tile, incompatible shapes or labels outside the vocabulary.
    pub fn score(&self, hidden: &V, labels: &V, tile_size: usize) -> Result<V, ProgramError> {
        let configuration = self.configuration;
        scoring::scores(
            hidden,
            &self.decoder.embedding,
            labels,
            configuration.vocabulary_size(),
            configuration.compute_type(),
            configuration.logit_softcap(),
            tile_size,
        )
    }

    /// Extends each document by a chunk of text. Returns only the normalized states selected by flattened `i32`
    /// row indices in `rows` and a replacement cache. An empty selection skips all vocabulary projections.
    /// Pass the selected states to [`Self::project`] or [`Self::score`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an incompatible cache, invalid selection or non-contiguous extension.
    /// Each row has one document. Its valid prefix starts at its cached length and must fit within capacity.
    pub fn extend(
        &self,
        inputs: &DecoderInputs<V>,
        cache: &Gemma4Cache<V>,
        rows: &V,
    ) -> Result<(V, Gemma4Cache<V>), ProgramError> {
        self.extend_with_embeddings(inputs, cache, rows, None, None)
    }

    /// Performs [`Self::extend`] with the optional inputs of [`Self::hidden_states`]. A bidirectional visual
    /// group must fit entirely in one chunk so all of its queries can see all of its eligible keys.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for the same reasons as [`Self::extend`] or for incompatible media arrays.
    pub fn extend_with_embeddings(
        &self,
        inputs: &DecoderInputs<V>,
        cache: &Gemma4Cache<V>,
        rows: &V,
        embeddings: Option<&V>,
        visual_groups: Option<&V>,
    ) -> Result<(V, Gemma4Cache<V>), ProgramError> {
        let (hidden, next) = self.forward(inputs, embeddings, visual_groups, Some(cache))?;
        Ok((scoring::select_rows(&hidden, rows)?, next.unwrap()))
    }

    /// Both embedding tables use padding index zero, including at valid media positions. Preserve the
    /// checkpoint value there while excluding its lookup from the embedding gradient.
    fn lookup(&self, tokens: &V, table: &V, width: usize) -> Result<V, ProgramError> {
        let embedding = table
            .gather_axis(tokens, 0, GatherMode::Clip)?
            .convert_element_type(self.configuration.compute_type())?;
        let mut shape = static_shape(tokens)?;
        shape.push(1);
        let padding = tokens.equal(&tokens.zero_like()?)?.reshape(shape)?;
        let embedding = padding.select(&embedding.stop_gradient()?, &embedding)?;
        scale(&embedding, (width as f64).sqrt())
    }

    /// Runs one traversal with separate local and global masks, angles and producers.
    fn forward(
        &self,
        inputs: &DecoderInputs<V>,
        embeddings: Option<&V>,
        visual_groups: Option<&V>,
        cache: Option<&Gemma4Cache<V>>,
    ) -> Result<(V, Option<Gemma4Cache<V>>), ProgramError> {
        let configuration = self.configuration;
        let (batch, length) = match cache {
            None => inputs.validate_documents(configuration.vocabulary_size())?,
            Some(_) => inputs.validate(configuration.vocabulary_size())?,
        };
        let compute = configuration.compute_type();
        let width = configuration.hidden_size();
        if length > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Gemma 4 input exceeds the configured context".to_string(),
            });
        }
        if let Some(groups) = visual_groups {
            validate_array(groups, "visual groups", DataType::I32, &[batch, length])?;
        }

        let valid = inputs.valid().reshape([batch, length, 1])?;
        let mut state = match embeddings {
            None => self.lookup(inputs.tokens(), &self.decoder.embedding, width)?,
            Some(input)
                if static_shape(input)? == [batch, length, width]
                    && matches!(input.r#type().as_array_type()?.data_type(), DataType::BF16 | DataType::F32) =>
            {
                // A masked attention weight of zero still propagates NaNs from unused value rows.
                let input = input.convert_element_type(compute)?;
                valid.select(&input, &input.zero_like()?)?
            }
            Some(_) => {
                return Err(ProgramError::InvalidArgument {
                    message: "expected Gemma 4 embeddings of shape `[batch, sequence, hidden]`".to_string(),
                });
            }
        };

        let per_layer_inputs = if let Some(weights) = &self.decoder.per_layer_inputs {
            let size = configuration.per_layer_input_size();
            let shape = [batch, length, configuration.layer_count(), size];
            let token = self.lookup(inputs.tokens(), &weights.embedding, size)?.reshape(shape)?;
            let projected =
                linear(&state, &weights.projection, compute, DataType::F32)?.convert_element_type(compute)?;
            let context = scale(&projected, 1.0 / (width as f64).sqrt())?.reshape(shape)?;
            let context = normalize(configuration, &context, &weights.norm)?;
            Some(scale(&Add::add(&context, &token)?, std::f64::consts::FRAC_1_SQRT_2)?)
        } else {
            None
        };

        let mut next = cache.map(|cache| cache.advance(configuration, inputs, batch, length)).transpose()?;
        let mut local = None;
        let mut global = None;
        for (layer, weights) in self.decoder.layers.iter().enumerate() {
            let positions = if configuration.is_local_layer(layer) { &mut local } else { &mut global };
            if positions.is_none() {
                *positions =
                    Some(Positions::new(configuration, layer, inputs, visual_groups, cache.zip(next.as_ref()))?);
            }
            let per_layer = per_layer_inputs.as_ref().map(|array| array.index_axis(2, layer, false)).transpose()?;
            state = weights.forward(
                configuration,
                layer,
                &state,
                per_layer.as_ref(),
                positions.as_mut().unwrap(),
                next.as_mut(),
            )?;
        }

        let output = normalize(configuration, &state, &self.decoder.output_norm)?;
        Ok((valid.select(&output, &output.zero_like()?)?, next))
    }
}

impl<V: DecoderOperations> Gemma4Layer<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies attention, dense and optional routed feed-forward branches, then the per-layer gated residual.
    pub(super) fn forward(
        &self,
        configuration: &Gemma4Configuration,
        layer: usize,
        input: &V,
        per_layer: Option<&V>,
        positions: &mut Positions<V>,
        cache: Option<&mut Gemma4Cache<V>>,
    ) -> Result<V, ProgramError> {
        let compute = configuration.compute_type();
        let attention = normalize(configuration, input, &self.input_norm)?;
        let attention = self.attention.forward(configuration, layer, &attention, positions, cache)?;
        let residual = Add::add(input, &normalize(configuration, &attention, &self.attention_norm)?)?;

        let hidden = normalize(configuration, &residual, &self.feed_forward_norm)?;
        let gate = linear(&hidden, &self.gate, compute, DataType::F32)?.convert_element_type(compute)?;
        let up = linear(&hidden, &self.up, compute, DataType::F32)?.convert_element_type(compute)?;
        let activation = Mul::mul(&gelu(&gate, true)?, &up)?;
        let dense = linear(&activation, &self.down, compute, DataType::F32)?.convert_element_type(compute)?;
        let output = match &self.experts {
            None => dense,
            Some(experts) => {
                let dense = normalize(configuration, &dense, &experts.dense_norm)?;
                Add::add(&dense, &experts.forward(configuration, &residual, positions.valid())?)?
            }
        };
        let mut state = Add::add(&residual, &normalize(configuration, &output, &self.output_norm)?)?;

        if let (Some((gate, projection, norm)), Some(per_layer)) = (&self.per_layer_input, per_layer) {
            let gate = linear(&state, gate, compute, DataType::F32)?.convert_element_type(compute)?;
            let gated = Mul::mul(&gelu(&gate, true)?, per_layer)?;
            let update = linear(&gated, projection, compute, DataType::F32)?.convert_element_type(compute)?;
            state = Add::add(&state, &normalize(configuration, &update, norm)?)?;
        }
        Mul::mul(&state, &self.scalar.stop_gradient()?.convert_element_type(compute)?)
    }
}

impl<V: ArrayOperations + TopK> Gemma4Experts<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies the expert scale after normalizing selected probabilities. Gemma weights expert outputs,
    /// which preserves the gated activations' rounding.
    fn forward(&self, configuration: &Gemma4Configuration, residual: &V, valid: &V) -> Result<V, ProgramError> {
        let compute = configuration.compute_type();
        let shape = static_shape(residual)?;
        let tokens = shape[0] * shape[1];
        let hidden = residual.reshape([tokens, configuration.hidden_size()])?;
        let router = rms_norm(&hidden, None, configuration.normalization_epsilon())?.convert_element_type(compute)?;
        let router = scale(
            &Mul::mul(&router, &self.scale.convert_element_type(compute)?)?,
            1.0 / (configuration.hidden_size() as f64).sqrt(),
        )?;
        let logits = linear(&router, &self.router, compute, DataType::F32)?.convert_element_type(compute)?;
        let probabilities = logits.convert_element_type(DataType::F32)?.softmax(1)?;
        let selected = configuration.experts_per_token();
        let (weights, indices) = probabilities.top_k(selected, 1)?;
        let total = weights.reduce(&[1], ReductionKind::Sum)?.reshape([tokens, 1])?;
        let scales = self
            .expert_scale
            .gather_axis(&indices, 0, GatherMode::PromiseInBounds)?
            .convert_element_type(DataType::F32)?;
        let weights = Mul::mul(&Div::div(&weights, &total)?, &scales)?.reshape([tokens, selected, 1])?;

        let count = configuration.expert_count();
        let active = valid.reshape([tokens, 1])?.select(&indices, &indices.fill_like(count as i32)?)?;
        let groups = ExpertGroups::new(&active, count)?;
        let inputs = groups.dispatch(&normalize(configuration, &hidden, &self.input_norm)?)?;
        let projected = groups.project(&inputs, &self.gate_up.convert_element_type(compute)?)?;
        let width = configuration.expert_size();
        let gate = projected.slice_axis(1, 0, width, 1)?;
        let up = projected.slice_axis(1, width, 2 * width, 1)?;
        let activation = Mul::mul(&gelu(&gate, true)?, &up)?;
        let outputs = groups.project(&activation, &self.down.convert_element_type(compute)?)?;

        // Accumulate weighted contributions in `F32` to avoid rounding each term to `BF16` before summation.
        let contributions = Mul::mul(&groups.restore(&outputs)?.convert_element_type(DataType::F32)?, &weights)?;
        let sum = contributions.reduce(&[1], ReductionKind::Sum)?.reshape(shape)?.convert_element_type(compute)?;
        normalize(configuration, &sum, &self.output_norm)
    }
}

/// Names one parameter using the checkpoint's component prefix.
pub(super) fn specification(prefix: &str, name: &str, shape: &[usize]) -> ArraySpecification {
    ArraySpecification::new(format!("{prefix}.{name}"), ArrayType::new_static(DataType::F32, shape.to_vec()))
}

/// Rounds both the gain and normalized vector at the boundaries of the normalization.
fn normalize<V: ArrayOperations>(configuration: &Gemma4Configuration, input: &V, gain: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let compute = configuration.compute_type();
    rms_norm(input, Some(&gain.convert_element_type(compute)?), configuration.normalization_epsilon())?
        .convert_element_type(compute)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{AssertionError, ConvertElementType, Reduce, Slice, Typed, differentiate_at};

    use crate::gemma::configuration::Gemma4Variant;
    use crate::gemma::vision::Gemma4VisionEncoder;

    use super::*;

    fn chunk(start: i32, length: usize) -> DecoderInputs<Array> {
        let positions = (start..start + length as i32).collect::<Vec<_>>();
        DecoderInputs::new(
            Array::matrix(1, length, positions.iter().map(|&p| p + 1).collect()).unwrap(),
            Array::matrix(1, length, positions).unwrap(),
            Array::matrix(1, length, vec![0i32; length]).unwrap(),
            Array::matrix(1, length, vec![true; length]).unwrap(),
        )
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!((actual - expected).abs() <= tolerance, "element {i} was {actual}, expected {expected}");
        }
    }

    #[test]
    fn test_gemma_4_decoder_specification() {
        // The E2B transition widens the MLP, retains the queries and reuses the latest local and global keys.
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        let specification = Gemma4Decoder::specification(&configuration);
        let names = specification.parameters().map(|array| array.name()).collect::<Vec<_>>();
        assert!(names.contains(&"model.language_model.layers.14.self_attn.k_proj.weight"));
        assert!(names.contains(&"model.language_model.layers.15.self_attn.q_proj.weight"));
        assert!(!names.contains(&"model.language_model.layers.15.self_attn.k_proj.weight"));
        assert!(!names.contains(&"model.language_model.layers.19.self_attn.v_proj.weight"));
        let width = specification.layers[14].gate.r#type().static_dimensions().unwrap()[0];
        assert_eq!(specification.layers[15].gate.r#type().static_dimensions().unwrap(), [2 * width, 1536]);
    }

    #[test]
    fn test_gemma_4_decoder_random() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let decoder = Gemma4Decoder::random(&configuration, 7).unwrap();
        assert_eq!(Gemma4Decoder::random(&configuration, 7).unwrap(), decoder);
        assert_ne!(Gemma4Decoder::random(&configuration, 8).unwrap(), decoder);
    }

    #[test]
    fn test_gemma_4_configuration_is_trainable_parameter() {
        for variant in [Gemma4Variant::E2B, Gemma4Variant::Dense31B] {
            let configuration = Gemma4Configuration::reduced(variant);
            let decoder = Gemma4Decoder::specification(&configuration);
            let vision = Gemma4VisionEncoder::specification(&configuration);
            for (path, parameter) in decoder.named_parameters().chain(vision.named_parameters()) {
                let name = parameter.name();
                let frozen =
                    ["layer_scalar", "input_min", "input_max", "output_min", "output_max", "std_bias", "std_scale"];
                let expected = !frozen.iter().any(|suffix| name.ends_with(suffix));
                assert_eq!(Gemma4Configuration::is_trainable_parameter(&path), expected, "{name}");
            }
        }
    }

    #[test]
    fn test_gemma_4_configuration_bind() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E2B);
        let mut decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
        assert!(matches!(
            Gemma4Configuration::reduced(Gemma4Variant::Moe26BA4B).bind(&decoder),
            Err(ProgramError::InvalidArgument { message })
                if message == "Gemma 4 weights do not match the configured structure",
        ));
        let gate = decoder.layers[2].gate.r#type();
        let name = "model.language_model.layers.2.mlp.gate_proj.weight";
        assert!(matches!(
            Gemma4Configuration::reduced(Gemma4Variant::E4B).bind(&decoder),
            Err(ProgramError::InvalidArgument { message })
                if message == format!("incompatible Gemma 4 parameter `{name}` of type `{gate}`"),
        ));
        decoder.embedding = decoder.embedding.convert_element_type(DataType::I32).unwrap();
        let embedding = decoder.embedding.r#type();
        let name = "model.language_model.embed_tokens.weight";
        assert!(matches!(
            configuration.bind(&decoder),
            Err(ProgramError::InvalidArgument { message })
                if message == format!("incompatible Gemma 4 parameter `{name}` of type `{embedding}`"),
        ));
    }

    #[test]
    fn test_gemma_4_model_embed() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Unified12B);
        let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let embedding = model.embed(&Array::vector(vec![0i32, 1]).unwrap()).unwrap();
        let table = decoder.embedding.elements::<f32>().unwrap();
        assert_eq!(embedding.elements::<f32>().unwrap(), table[..32].iter().map(|&x| 4.0 * x).collect::<Vec<_>>());

        let error = model.embed(&Array::vector(vec![32i32]).unwrap()).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "token identifier outside the vocabulary",
        ));
    }

    #[test]
    fn test_gemma_4_model_hidden_states() {
        let inputs = chunk(0, 3);
        let both = Array::matrix(1, 3, vec![1i32, 1, 0]).unwrap();
        let separate = Array::matrix(1, 3, vec![1i32, 2, 0]).unwrap();
        for variant in [Gemma4Variant::Dense31B, Gemma4Variant::E4B] {
            let configuration = Gemma4Configuration::reduced(variant);
            let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
            let model = configuration.bind(&decoder).unwrap();
            let first = |groups| {
                let output = model.hidden_states(&inputs, None, groups).unwrap();
                output.elements::<f32>().unwrap()[..configuration.hidden_size()].to_vec()
            };
            let causal = first(None);
            assert_eq!(first(Some(&separate)), causal);
            assert_eq!(first(Some(&both)) != causal, variant == Gemma4Variant::Dense31B);
        }
    }

    #[test]
    fn test_gemma_4_model_hidden_states_nan_padding() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E2B);
        let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let inputs = DecoderInputs::new(
            Array::matrix(1, 2, vec![1i32, 0]).unwrap(),
            Array::matrix(1, 2, vec![0i32, 0]).unwrap(),
            Array::matrix(1, 2, vec![0i32, 0]).unwrap(),
            Array::matrix(1, 2, vec![true, false]).unwrap(),
        );
        let expected = model.hidden_states(&inputs, None, None).unwrap();

        // Unused rows in a supplied embedding buffer must not affect valid queries.
        let embeddings = model.embed(inputs.tokens()).unwrap();
        let mut values = embeddings.elements::<f32>().unwrap();
        values[configuration.hidden_size()..].fill(f32::NAN);
        let padded = Array::from_elements(embeddings.r#type().as_ref().clone(), &values).unwrap();
        assert_eq!(model.hidden_states(&inputs, Some(&padded), None).unwrap(), expected);
    }

    #[test]
    fn test_gemma_4_model_hidden_states_padding_gradients() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E2B);
        let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();

        // Both positions are valid. The first uses the padding ID, as a media placeholder does.
        let inputs = DecoderInputs::new(
            Array::matrix(1, 2, vec![0i32, 1]).unwrap(),
            Array::matrix(1, 2, vec![0i32, 1]).unwrap(),
            Array::matrix(1, 2, vec![0i32, 0]).unwrap(),
            Array::matrix(1, 2, vec![true, true]).unwrap(),
        );
        let gradients = differentiate_at(decoder)
            .with_captures(inputs)
            .gradient(|decoder, inputs| {
                configuration
                    .bind(&decoder)?
                    .hidden_states(&inputs, None, None)?
                    .reduce(&[0, 1, 2], ReductionKind::Sum)
            })
            .unwrap();

        for table in [gradients.embedding, gradients.per_layer_inputs.unwrap().embedding] {
            let width = static_shape(&table).unwrap()[1];
            let values = table.elements::<f32>().unwrap();
            assert_eq!(&values[..width], vec![0f32; width]);
            assert!(values[width..2 * width].iter().any(|&value| value != 0.0));
        }
    }

    #[test]
    fn test_gemma_4_model_project() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let mut hidden = vec![0f32; 16];
        hidden[0] = 100.0;
        let logits = model.project(&Array::vector(hidden).unwrap()).unwrap();
        let table = decoder.embedding.elements::<f32>().unwrap();
        let expected = table.chunks(16).map(|row| 30.0 * (100.0 * row[0] / 30.0).tanh()).collect::<Vec<_>>();
        assert_close(&logits.elements::<f32>().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn test_gemma_4_model_logits() {
        // A scalar Python evaluation of the Gemma 4 equations in double precision, using the same seeded
        // parameters. It processes one token at a time and sums the selected experts individually. The last
        // sample falls beyond the first local attention window.
        for (variant, reference) in [
            (Gemma4Variant::E2B, [1.247836, -0.294021, -1.481147]),
            (Gemma4Variant::E4B, [0.996400, -0.128129, -2.093212]),
            (Gemma4Variant::Moe26BA4B, [-1.164787, -0.777759, 0.512915]),
            (Gemma4Variant::Dense31B, [-0.511707, -0.439379, 1.074394]),
        ] {
            let configuration = Gemma4Configuration::reduced(variant);
            let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
            let logits = configuration.bind(&decoder).unwrap().logits(&chunk(0, 7)).unwrap();
            let values = logits.elements::<f32>().unwrap();
            assert_close(&[values[0], values[2 * 32 + 15], values[6 * 32 + 31]], &reference, 1e-4);
        }
    }

    #[test]
    fn test_gemma_4_model_loss() {
        // Central differences (step 1e-5) in the same scalar reference capture both uses of the tied embedding,
        // the contributions of E2B's key reuse layers and the derivative through the selected expert weights.
        for (variant, expected, embedding, key) in [
            (Gemma4Variant::E2B, 4.30578, -2.569252, 0.207660),
            (Gemma4Variant::Moe26BA4B, 4.194176, -1.967274, -0.608017),
            (Gemma4Variant::Dense31B, 4.236876, -0.250894, -4.933584),
        ] {
            let configuration = Gemma4Configuration::reduced(variant);
            let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
            let inputs = chunk(0, 3);
            let targets = Targets::new(
                Array::matrix(1, 3, vec![2i32, 3, 4]).unwrap(),
                Array::matrix(1, 3, vec![1f32; 3]).unwrap(),
            );
            let (loss, gradients) = differentiate_at(decoder)
                .with_captures((inputs, targets))
                .value_and_gradient(|decoder, (inputs, targets)| configuration.bind(&decoder)?.loss(&inputs, &targets))
                .unwrap();
            assert_close(&loss.elements::<f32>().unwrap(), &[expected], 1e-4);
            let specification = Gemma4Decoder::specification(&configuration);
            let (_, projection) = specification
                .parameters()
                .zip(gradients.parameters())
                .find(|(parameter, _)| parameter.name().ends_with("layers.0.self_attn.k_proj.weight"))
                .unwrap();

            // The tied output projection still updates the padding row.
            let embedding_gradient = gradients.embedding.elements::<f32>().unwrap();
            assert!(embedding_gradient[..configuration.hidden_size()].iter().any(|&value| value != 0.0));
            let actual = embedding_gradient[19];
            let projected = projection.elements::<f32>().unwrap()[2];
            assert_close(&[actual, projected], &[embedding, key], 1e-3);
            if variant == Gemma4Variant::Moe26BA4B {
                let experts = gradients.layers[0].experts.as_ref().unwrap();
                assert_close(&experts.router.elements::<f32>().unwrap()[..1], &[-0.122348], 1e-4);
            }
            assert_eq!(gradients.layers[0].scalar.elements::<f32>().unwrap(), [0.0]);
        }
    }

    #[test]
    fn test_gemma_4_model_score() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let hidden = model.hidden_states(&chunk(0, 3), None, None).unwrap();
        let labels = Array::matrix(1, 3, vec![2i32, 3, 4]).unwrap();
        let scores = model.score(&hidden, &labels, 7).unwrap();
        let loss = -scores.elements::<f32>().unwrap().iter().sum::<f32>() / 3.0;
        assert_close(&[loss], &[4.236876], 1e-4);
    }

    #[test]
    fn test_gemma_4_model_extend() {
        for variant in [Gemma4Variant::E2B, Gemma4Variant::Unified12B, Gemma4Variant::Moe26BA4B] {
            let configuration = Gemma4Configuration::reduced(variant);
            let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
            let model = configuration.bind(&decoder).unwrap();
            let full = model.hidden_states(&chunk(0, 8), None, None).unwrap().elements::<f32>().unwrap();
            let mut cache = Gemma4Cache::zeros(&configuration, 1, 8).unwrap();

            // The middle chunk evicts more than one window. Every query must still see its own window.
            for (start, length) in [(0, 2), (2, 5), (7, 1)] {
                let rows = Array::vector((0..length as i32).collect()).unwrap();
                let (hidden, next) = model.extend(&chunk(start, length), &cache, &rows).unwrap();
                let offset = start as usize * configuration.hidden_size();
                let end = offset + length * configuration.hidden_size();
                assert_close(&hidden.elements::<f32>().unwrap(), &full[offset..end], 1e-4);
                cache = next;
            }
            assert_eq!(cache.lengths().elements::<i32>().unwrap(), [8]);
            let row = Array::vector(vec![0i32]).unwrap();
            let error = model.extend(&chunk(8, 1), &cache, &row).unwrap_err();
            assert!(matches!(
                error.downcast_custom::<AssertionError>(),
                Some(AssertionError::Failed { message, .. }) if message == "Gemma 4 cache capacity exceeded",
            ));
            let empty = Gemma4Cache::zeros(&configuration, 1, 8).unwrap();
            let error = model.extend(&chunk(1, 1), &empty, &row).unwrap_err();
            assert!(matches!(
                error.downcast_custom::<AssertionError>(),
                Some(AssertionError::Failed { message, .. })
                    if message == "Gemma 4 cache expects one contiguous document per row at the current length",
            ));
        }
    }

    #[test]
    fn test_gemma_4_model_extend_with_embeddings() {
        let configuration =
            Gemma4Configuration::reduced(Gemma4Variant::Moe26BA4B).with_compute_type(DataType::BF16).unwrap();
        let decoder = Gemma4Decoder::random(&configuration, 0).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let inputs = DecoderInputs::new(
            Array::matrix(2, 3, vec![0i32, 0, 1, 2, 0, 0]).unwrap(),
            Array::matrix(2, 3, vec![0i32, 1, 2, 0, 0, 0]).unwrap(),
            Array::matrix(2, 3, vec![0i32; 6]).unwrap(),
            Array::matrix(2, 3, vec![true, true, true, true, false, false]).unwrap(),
        );
        let groups = Array::matrix(2, 3, vec![1i32, 1, 0, 0, 0, 0]).unwrap();
        let features = model.embed(&Array::matrix(2, 3, vec![3i32, 4, 1, 2, 0, 0]).unwrap()).unwrap();
        let cache = Gemma4Cache::zeros(&configuration, 2, 3).unwrap();
        let selected = Array::vector(vec![3i32, 0, 5]).unwrap();
        let full = model.hidden_states(&inputs, Some(&features), Some(&groups)).unwrap();
        let (states, cache) =
            model.extend_with_embeddings(&inputs, &cache, &selected, Some(&features), Some(&groups)).unwrap();
        assert_eq!(states, scoring::select_rows(&full, &selected).unwrap());
        assert_eq!(cache.lengths().elements::<i32>().unwrap(), [3, 1]);

        // Keep the full row idle while extending the shorter row without requesting any logits.
        let continuation = DecoderInputs::new(
            Array::matrix(2, 1, vec![-1i32, 3]).unwrap(),
            Array::matrix(2, 1, vec![0i32, 1]).unwrap(),
            Array::matrix(2, 1, vec![0i32, 0]).unwrap(),
            Array::matrix(2, 1, vec![false, true]).unwrap(),
        );
        let rows = Array::vector(Vec::<i32>::new()).unwrap();
        let (states, next) = model.extend(&continuation, &cache, &rows).unwrap();
        assert_eq!(static_shape(&states).unwrap(), [0, 16]);
        assert_eq!(next.lengths().elements::<i32>().unwrap(), [3, 2]);
        for layer in 0..configuration.layer_count() {
            let (keys, values) = cache.history(layer).unwrap();
            let (next_keys, next_values) = next.history(layer).unwrap();
            assert_eq!(keys.index_axis(0, 0, false), next_keys.index_axis(0, 0, false));
            assert_eq!(values.index_axis(0, 0, false), next_values.index_axis(0, 0, false));
        }
    }
}
