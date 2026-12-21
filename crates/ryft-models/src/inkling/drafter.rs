//! [DSpark] draft blocks for Inkling 2 Mini and Small. The drafter has its own checkpoint, `mtp.safetensors`.
//! It reads the target's token embedding, unembedding and residuals without updating the target. Sampling and
//! verification belong to the caller.
//!
//! [DSpark]: https://github.com/lightseekorg/tokenspeed/blob/61462b2b/python/tokenspeed/runtime/models/inkling2_mtp.py

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError};
use ryft_core::{
    Add, Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, GatherMode, Mul, Parameter, ParameterPath,
    ProgramError, Sub, TopK,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::inkling::configuration::Inkling2Configuration;
use crate::inkling::decoder::Inkling2Decoder;
use crate::inkling::importer::Inkling2Importer;
use crate::layers::{linear, project, rms_norm, rotate_halves, scale, silu, static_shape};
use crate::parameters::import_parameters;
use crate::scoring;
use crate::sequences::{validate_array, validate_indices};

/// Number of positions in a draft block, which are the anchor followed by the seven proposals that both checkpoints
/// predict.
const BLOCK_SIZE: usize = 8;

/// Largest width of the recurrent head's state and token embedding.
const RECURRENT_RANK: usize = 256;

/// Base of the rotary phase frequencies.
const ROTARY_BASE: f64 = 1_000_000.0;

impl Inkling2Configuration {
    /// Returns the target visits whose incoming residuals the paired drafter reads, in checkpoint order.
    /// Visit 48 denotes the final normalized output. Visits count repeated passes through Mini's core separately.
    /// These indices require the 48-visit release schedules, including [`Self::reduced`].
    #[inline]
    pub fn drafter_taps(&self) -> &'static [usize] {
        if self.r#loop().is_some() { &[5, 23, 41, 48] } else { &[5, 11, 17, 23, 29, 35, 41, 48] }
    }

    /// Validates that the target makes exactly 48 visits, so that the last tap reads the normalized output even when a
    /// custom schedule would reach visit 48 in the middle of the loop.
    fn validate_drafter_target(&self) -> Result<(), ProgramError> {
        let repeats = self.r#loop().map_or(0, |core| (core.core_end() - core.core_start()) * (core.pass_count() - 1));
        let visits = self.layer_count() + repeats;
        if visits != 48 {
            return Err(ProgramError::InvalidArgument {
                message: format!("the Inkling 2 drafter requires 48 target visits but got {visits}"),
            });
        }
        Ok(())
    }
}

/// Parameters of a drafter paired with an [`Inkling2Decoder`]. Load them with [`Inkling2Importer::import_drafter`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Drafter<P: Parameter> {
    /// Logits of one mixture of the target taps per layer and one for the recurrent head.
    mixtures: P,

    /// Learned embedding shared by the seven positions following the anchor.
    mask: P,

    /// Bidirectional decoder layers. Only the middle layer sees the full prefix.
    layers: Vec<Inkling2DrafterLayer<P>>,

    /// Normalization gain for the output of the last layer.
    norm: P,

    /// Normalization gain for the recurrent head's mixture of target taps.
    context_norm: P,

    /// Recurrent embedding of the preceding token.
    embedding: P,

    /// Weight and bias producing the retention gate, candidate state and output.
    recurrent: (P, P),

    /// Weight and bias mapping the recurrent output to the target hidden width.
    correction: (P, P),
}

/// One drafter layer. Its projections for the target prefix differ from its projections for the draft block.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2DrafterLayer<P: Parameter> {
    /// Normalization gain for the prefix mixture.
    context_norm: P,

    /// Key projection of the prefix.
    context_key: P,

    /// Per-head key normalization gain for the prefix.
    context_key_norm: P,

    /// Value projection of the prefix.
    context_value: P,

    /// Normalization gain before attention.
    input_norm: P,

    /// Query projection.
    query: P,

    /// Per-head query normalization gain.
    query_norm: P,

    /// Key projection of the draft block.
    key: P,

    /// Per-head key normalization gain for the draft block.
    key_norm: P,

    /// Value projection of the draft block.
    value: P,

    /// Projection of the concatenated heads.
    output: P,

    /// Normalization gain before the feed-forward network.
    post_attention_norm: P,

    /// Gate projection of the feed-forward network.
    gate: P,

    /// Up projection of the feed-forward network.
    up: P,

    /// Down projection of the feed-forward network.
    down: P,
}

impl Inkling2Drafter<ArraySpecification> {
    /// Returns the `f32` master parameter layout corresponding to the target configuration.
    pub fn specification(target: &Inkling2Configuration) -> Self {
        let width = target.hidden_size();
        let query_width = target.head_count() * target.head_size();
        let key_width = target.key_value_head_count() * target.head_size();
        let head_size = target.head_size();
        let rank = width.min(RECURRENT_RANK);
        let count = if target.r#loop().is_some() { 3 } else { 5 };
        let array = |name: &str, shape: &[usize]| {
            ArraySpecification::new(name, ArrayType::new_static(DataType::F32, shape.to_vec()))
        };

        let layers = (0..count)
            .map(|layer| {
                let weight = |name: &str, shape: &[usize]| array(&format!("layers.{layer}.{name}.weight"), shape);
                let attention = |name: &str, shape: &[usize]| weight(&format!("self_attn.{name}"), shape);
                Inkling2DrafterLayer {
                    context_norm: weight("dflare_norm", &[width]),
                    context_key: attention("k_proj_ctx", &[key_width, width]),
                    context_key_norm: attention("k_norm_ctx", &[head_size]),
                    context_value: attention("v_proj_ctx", &[key_width, width]),
                    input_norm: weight("input_layernorm", &[width]),
                    query: attention("q_proj", &[query_width, width]),
                    query_norm: attention("q_norm", &[head_size]),
                    key: attention("k_proj", &[key_width, width]),
                    key_norm: attention("k_norm", &[head_size]),
                    value: attention("v_proj", &[key_width, width]),
                    output: attention("o_proj", &[width, query_width]),
                    post_attention_norm: weight("post_attention_layernorm", &[width]),
                    gate: weight("mlp.gate_proj", &[4 * width, width]),
                    up: weight("mlp.up_proj", &[4 * width, width]),
                    down: weight("mlp.down_proj", &[width, 4 * width]),
                }
            })
            .collect();

        Self {
            mixtures: array("fuse_weight", &[count + 1, target.drafter_taps().len()]),
            mask: array("mask_embed", &[width]),
            layers,
            norm: array("norm.weight", &[width]),
            context_norm: array("markov_head.dflare_norm.weight", &[width]),
            embedding: array("markov_head.markov_w1.weight", &[target.vocabulary_size(), rank]),
            recurrent: (
                array("markov_head.rnn_proj.weight", &[3 * rank, 2 * (rank + width)]),
                array("markov_head.rnn_proj.bias", &[3 * rank]),
            ),
            correction: (
                array("markov_head.hidden_out.weight", &[width, rank]),
                array("markov_head.hidden_out.bias", &[width]),
            ),
        }
    }
}

impl Inkling2Importer {
    /// Imports the separate `mtp.safetensors` checkpoint as `f32` master parameters.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for an incompatible layout or a read or placement failure.
    pub fn import_drafter<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: impl FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
    ) -> Result<Inkling2Drafter<P>, CheckpointError> {
        self.configuration().validate_drafter_target()?;
        import_parameters(
            Inkling2Drafter::specification(self.configuration()),
            &[""],
            &[DataType::BF16],
            checkpoint,
            place,
        )
    }
}

impl<V: ArrayOperations + TopK> Inkling2Drafter<V>
where
    V::Type: ArrayMemberType,
{
    /// Proposes seven tokens per row, returning their identifiers in an `i32` array of shape `[batch, 7]`.
    ///
    /// Pass the [taps](Inkling2Configuration::drafter_taps) returned by
    /// [`hidden_states_with_taps`](crate::inkling::Inkling2Model::hidden_states_with_taps) for one non-empty,
    /// contiguous, unpadded prefix per row, starting at position zero. For cached decoding, accumulate the
    /// taps returned by [`extend_with_taps`](crate::inkling::Inkling2Model::extend_with_taps) instead.
    /// The `anchor` of shape `[batch]` is the token sampled from the last target prediction. It has not yet
    /// been appended to the prefix.
    ///
    /// For each zero-based step, `select` receives `f32` logits of shape `[batch, usable_vocabulary]` and returns
    /// one `i32` token identifier per row. During training it can return the label. During inference the caller
    /// must verify the proposals with the target before committing them.
    ///
    /// The recurrent correction is applied in hidden space before the shared unembedding. This keeps the trainable
    /// parameters independent, with different rounding from combining the two projections ahead of time.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs, invalid token identifiers or failed operations.
    pub fn draft(
        &self,
        target: &Inkling2Configuration,
        decoder: &Inkling2Decoder<V>,
        taps: &[V],
        anchor: &V,
        mut select: impl FnMut(usize, &V) -> Result<V, ProgramError>,
    ) -> Result<V, ProgramError> {
        target.validate_drafter_target()?;
        let compute = target.compute_type();
        let width = target.hidden_size();
        let rank = width.min(RECURRENT_RANK);
        let vocabulary = target.usable_vocabulary_size();
        let maximum = target.maximum_sequence_length().saturating_sub(BLOCK_SIZE);
        let shape = if taps.len() == target.drafter_taps().len() { static_shape(&taps[0])? } else { Vec::new() };
        let (batch, length) = match shape.as_slice() {
            &[batch, length, _] if batch > 0 && length > 0 && length <= maximum => (batch, length),
            _ => {
                return Err(ProgramError::InvalidArgument {
                    message: "expected one non-empty prefix per row at each target tap".to_string(),
                });
            }
        };
        for tap in taps {
            validate_array(tap, "target tap", compute, &[batch, length, width])?;
        }
        validate_array(anchor, "anchor", DataType::I32, &[batch])?;

        // The first position conditions every prediction. Only the seven masked rows become proposals.
        let anchor_tokens = anchor.reshape([batch, 1])?;
        validate_indices(&anchor_tokens, vocabulary, "token identifier outside the vocabulary")?;
        let first = decoder.lookup(target, &anchor_tokens)?;
        let mask = self.mask.convert_element_type(compute)?.broadcast_to([batch, BLOCK_SIZE - 1, width])?;
        let mut hidden = first.concatenate_with([&mask], 1)?;
        let weights = self.mixtures.convert_element_type(DataType::F32)?.softmax(1)?.convert_element_type(compute)?;
        let context = |stage, start, gain: &V| {
            let row = weights.slice_axis(0, stage, stage + 1, 1)?.convert_element_type(DataType::F32)?;
            let weighted = |index: usize| {
                let value = taps[index].slice_axis(1, start, length, 1)?.convert_element_type(DataType::F32)?;
                Mul::mul(&value, &row.slice_axis(1, index, index + 1, 1)?)
            };
            let mut sum = weighted(0)?;
            for index in 1..taps.len() {
                sum = Add::add(&sum, &weighted(index)?)?;
            }
            rms_norm(&sum, Some(gain), target.normalization_epsilon())?.convert_element_type(compute)
        };

        // The local window ends at the anchor. All eight rows can also attend to the entire draft block.
        let positions = RotaryPositions::new(target, &self.mask, length)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let start = if index == self.layers.len() / 2 {
                0
            } else {
                (length + 1).saturating_sub(target.local_window_size())
            };
            let prefix = context(index, start, &layer.context_norm)?;
            hidden = layer.forward(target, &positions, &prefix, &hidden)?;
        }

        let hidden =
            rms_norm(&hidden, Some(&self.norm), target.normalization_epsilon())?.convert_element_type(compute)?;

        let features = context(self.layers.len(), length - 1, &self.context_norm)?.reshape([batch, width])?;
        let mut state = features.slice_axis(1, 0, rank, 1)?.zero_like()?;
        let mut previous = anchor.clone();
        let mut proposals = Vec::with_capacity(BLOCK_SIZE - 1);
        let project = |input: &V, (weight, bias): &(V, V)| {
            let projected = linear(input, weight, compute, DataType::F32)?;
            Add::add(&projected, &bias.convert_element_type(DataType::F32)?)?.convert_element_type(compute)
        };
        for step in 1..BLOCK_SIZE {
            let row = hidden.slice_axis(1, step, step + 1, 1)?.reshape([batch, width])?;
            let embedding =
                self.embedding.gather_axis(&previous, 0, GatherMode::Clip)?.convert_element_type(compute)?;
            let input = state.concatenate_with([&embedding, &row, &features], 1)?;

            let projected = project(&input, &self.recurrent)?;
            let gate = projected.slice_axis(1, 0, rank, 1)?.logistic()?;
            let candidate = projected.slice_axis(1, rank, 2 * rank, 1)?.tanh()?;
            let output = projected.slice_axis(1, 2 * rank, 3 * rank, 1)?.tanh()?;
            let update = Mul::mul(&Sub::sub(&gate.fill_like(1.0)?, &gate)?, &candidate)?;
            state = Add::add(&Mul::mul(&gate, &state)?, &update)?;

            let corrected = Add::add(&row, &project(&output, &self.correction)?)?;
            let logits =
                scoring::logits(&corrected, decoder.unembedding(), vocabulary, compute, Some(target.logit_softcap()))?;
            previous = select(step - 1, &logits)?;
            validate_array(&previous, "draft token", DataType::I32, &[batch])?;
            validate_indices(&previous, vocabulary, "draft token outside the vocabulary")?;
            proposals.push(previous.reshape([batch, 1])?);
        }
        V::concatenate(proposals.iter(), 1)
    }
}

impl<V: ArrayOperations> Inkling2DrafterLayer<V>
where
    V::Type: ArrayMemberType,
{
    /// Attends to separately projected prefix and block states, then applies the gated feed-forward network.
    fn forward(
        &self,
        target: &Inkling2Configuration,
        positions: &RotaryPositions<V>,
        prefix: &V,
        hidden: &V,
    ) -> Result<V, ProgramError> {
        let shape = static_shape(prefix)?;
        let (batch, length) = (shape[0], shape[1]);
        let compute = target.compute_type();
        let heads = target.head_count();
        let keys = target.key_value_head_count();
        let head_size = target.head_size();
        let norm = |input: &V, gain: &V| {
            rms_norm(input, Some(gain), target.normalization_epsilon())?.convert_element_type(compute)
        };
        let input = norm(hidden, &self.input_norm)?;
        let query = project(&input, &self.query, compute)?.reshape([batch, BLOCK_SIZE, heads, head_size])?;
        let query = positions.rotate(&norm(&query, &self.query_norm)?)?;
        let query = query.reshape([batch, BLOCK_SIZE, keys, heads / keys, head_size])?;

        let context_key = project(prefix, &self.context_key, compute)?.reshape([batch, length, keys, head_size])?;
        let key = project(&input, &self.key, compute)?.reshape([batch, BLOCK_SIZE, keys, head_size])?;
        let key = norm(&context_key, &self.context_key_norm)?.concatenate_with([&norm(&key, &self.key_norm)?], 1)?;
        let key = positions.rotate(&key)?;
        let value = project(prefix, &self.context_value, compute)?
            .concatenate_with([&project(&input, &self.value, compute)?], 1)?;
        let value = value.reshape([batch, length + BLOCK_SIZE, keys, head_size])?;

        // Normalize the full-precision sums before rounding the residual stream for the next addition.
        let scores = V::einsum("btkgd,bskd->bkgts", [&query, &key])?.convert_element_type(DataType::F32)?;
        let weights = scale(&scores, 1.0 / (head_size as f64).sqrt())?.softmax(4)?.convert_element_type(compute)?;
        let output =
            V::einsum("bkgts,bskd->btkgd", [&weights, &value])?.reshape([batch, BLOCK_SIZE, heads * head_size])?;
        let add = |residual: &V, update: &V| {
            let rounded = residual.convert_element_type(compute)?.convert_element_type(DataType::F32)?;
            Add::add(&rounded, &update.convert_element_type(DataType::F32)?)
        };
        let residual = add(hidden, &project(&output, &self.output, compute)?)?;

        let input = norm(&residual, &self.post_attention_norm)?;
        let gate = project(&input, &self.gate, compute)?.convert_element_type(DataType::F32)?;
        let up = project(&input, &self.up, compute)?.convert_element_type(DataType::F32)?;
        let activated = Mul::mul(&silu(&gate)?, &up)?;
        add(&residual, &project(&activated, &self.down, compute)?)
    }
}

/// Full-width rotary embeddings shared by every drafter layer.
struct RotaryPositions<V> {
    /// Number of positions, which are the target prefix followed by the draft block.
    length: usize,

    /// Cosines of the phases of shape `[1, length, 1, head_size / 2]`.
    cosine: V,

    /// Sines of the phases of shape `[1, length, 1, head_size / 2]`.
    sine: V,
}

impl<V: ArrayOperations> RotaryPositions<V>
where
    V::Type: ArrayMemberType,
{
    /// Builds the rotary phases of the target prefix followed by the anchor and the seven masked positions.
    fn new(target: &Inkling2Configuration, reference: &V, prefix: usize) -> Result<Self, ProgramError> {
        let length = prefix + BLOCK_SIZE;
        let half = target.head_size() / 2;
        let scalar = reference.slice_axis(0, 0, 1, 1)?;
        let coordinates = scalar.broadcast_to([half])?.iota_like(0, DataType::F32)?;
        let frequency = scale(&coordinates, -ROTARY_BASE.ln() / half as f64)?.exp()?;
        let position = scalar.broadcast_to([1, length, 1, 1])?.iota_like(1, DataType::F32)?;
        let angles = Mul::mul(&position, &frequency)?;
        let cosine = angles.cos()?.convert_element_type(target.compute_type())?;
        let sine = angles.sin()?.convert_element_type(target.compute_type())?;
        Ok(Self { length, cosine, sine })
    }

    /// Rotates the halves of each head of `input` by the phases of its trailing positions. Every query and key span
    /// ends at the final draft position, including truncated local prefixes.
    fn rotate(&self, input: &V) -> Result<V, ProgramError> {
        let length = static_shape(input)?[1];
        let cosine = self.cosine.slice_axis(1, self.length - length, self.length, 1)?;
        let sine = self.sine.slice_axis(1, self.length - length, self.length, 1)?;
        rotate_halves(input, &cosine, &sine)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{AssertionError, Parameterized, Reshape, Slice, differentiate_at};

    use crate::inkling::tests::{test_configuration_with_schedule, test_inputs};
    use crate::tests::test_checkpoint;

    use super::*;

    /// Provides the same deterministic weights to the target embedding, unembedding and draft model.
    fn parameter(specification: ArraySpecification) -> Array {
        let name = specification.name();
        let seed = name.bytes().map(usize::from).sum::<usize>();
        Array::from_fn_elements(specification.r#type().clone(), |index| {
            let value = ((index * 17 + index / 5 * 13 + seed) % 29) as f32 - 14.0;
            Ok(value * 0.01 + if name.ends_with("norm.weight") { 1.0 } else { 0.0 })
        })
        .unwrap()
    }

    /// Creates one five-token prefix in the order and precision of the target's taps.
    fn taps(target: &Inkling2Configuration) -> Vec<Array> {
        (0..target.drafter_taps().len())
            .map(|index| {
                parameter(ArraySpecification::new(
                    format!("tap{index}"),
                    ArrayType::new_static(DataType::F32, [1, 5, target.hidden_size()]),
                ))
                .converted_to(target.compute_type())
                .unwrap()
            })
            .collect()
    }

    #[test]
    fn test_inkling_2_configuration_drafter_taps() {
        assert_eq!(Inkling2Configuration::mini().drafter_taps(), &[5, 23, 41, 48]);
        assert_eq!(Inkling2Configuration::small().drafter_taps(), &[5, 11, 17, 23, 29, 35, 41, 48]);
    }

    #[test]
    fn test_inkling_2_drafter_specification() {
        // Both layouts come from the headers of the separate mtp.safetensors files.
        let mini = Inkling2Configuration::mini();
        let small = Inkling2Configuration::small();
        for (target, count, width) in [(&mini, 54, 5120), (&small, 84, 9728)] {
            let specification = Inkling2Drafter::specification(target);
            assert_eq!(specification.parameter_count(), count);
            assert_eq!(specification.recurrent.0.r#type().static_dimensions().unwrap(), [768, width]);
        }
    }

    #[test]
    fn test_inkling_2_importer_import_drafter() {
        let importer = Inkling2Importer::new(test_configuration_with_schedule(8, 11));
        let specification = Inkling2Drafter::specification(importer.configuration());
        let mut arrays = specification
            .parameters()
            .map(|parameter_specification| {
                let name = parameter_specification.name().to_string();
                (name, parameter(parameter_specification.clone()).converted_to(DataType::BF16).unwrap())
            })
            .collect::<Vec<_>>();
        let draft = importer.import_drafter(&test_checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        for (value, (_, stored)) in draft.parameters().zip(&arrays) {
            assert_eq!(value, &stored.converted_to(DataType::F32).unwrap());
        }

        // A longer traversal still has a state at visit 48, but it is an intermediate residual.
        let longer = Inkling2Importer::new(test_configuration_with_schedule(8, 12));
        assert!(matches!(
            longer.import_drafter::<Array>(&test_checkpoint(&arrays), |_, _| panic!()),
            Err(CheckpointError::Program(ProgramError::InvalidArgument { message }))
                if message == "the Inkling 2 drafter requires 48 target visits but got 52",
        ));

        // Catch a mismatch at the end of the checkpoint before any parameter reaches the destination.
        arrays.last_mut().unwrap().1 = Array::scalar(0.0f32).unwrap();
        assert!(matches!(
            importer.import_drafter::<Array>(&test_checkpoint(&arrays), |_, _| panic!()),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "markov_head.hidden_out.bias"
                    && message == "expected `bf16` with shape `[32]` but got `f32` with shape `[]`",
        ));
    }

    #[test]
    fn test_inkling_2_drafter_draft() {
        let target = test_configuration_with_schedule(8, 11);
        let decoder = Inkling2Decoder::specification(&target).map_parameters(parameter).unwrap();
        let drafter = Inkling2Drafter::specification(&target).map_parameters(parameter).unwrap();
        let anchor = Array::vector(vec![2i32]).unwrap();
        let taps = taps(&target);

        // Independent NumPy evaluation in `f64` of the TokenSpeed equations linked above, with the same weights
        // and tokens. The three local prefix positions and the full five-position prefix distinguish the masks.
        let expected = [
            [-0.7843373, 0.2252066, -0.6250262],
            [-0.6952507, 0.0929183, -0.7806772],
            [-0.6793494, 0.050433, -0.8759627],
            [-0.7444171, 0.0536979, -0.90951],
            [-0.8409728, 0.170182, -0.7335774],
            [-0.8699895, 0.2741598, -0.5739618],
            [-0.825452, 0.2241043, -0.6187575],
        ];
        let tokens = drafter
            .draft(&target, &decoder, &taps, &anchor, |step, logits| {
                assert_eq!(static_shape(logits)?, [1, 60]);
                let values = logits.elements::<f32>()?;
                for (index, expected) in [0, 11, 59].into_iter().zip(expected[step]) {
                    let actual = values[index];
                    assert!((actual - expected).abs() < 1e-5, "step {step}, token {index}, {actual} vs {expected}");
                }
                Array::vector(vec![step as i32 + 3])
            })
            .unwrap();
        assert_eq!(tokens, Array::matrix(1, 7, (3i32..10).collect::<Vec<_>>()).unwrap());

        // Teacher-force the anchor at every step. Compare gradients of logit zero of the last proposal with
        // central differences of the `f64` reference (step 1e-5), including the recurrence through earlier steps.
        let (value, gradients) = differentiate_at(drafter)
            .with_captures((decoder, taps, anchor))
            .value_and_gradient(|draft, (decoder, taps, anchor)| {
                let mut last = None;
                draft.draft(&target, &decoder, &taps, &anchor, |_, logits| {
                    last = Some(logits.clone());
                    Ok(anchor.clone())
                })?;
                last.unwrap().slice_axis(1, 0, 1, 1)?.reshape([])
            })
            .unwrap();
        assert!((value.elements::<f32>().unwrap()[0] + 0.82652134).abs() < 1e-5);
        for (gradient, index, expected) in [
            (&gradients.recurrent.0, 333, 0.0005728023),
            (&gradients.mixtures, 2, 0.0027488537),
            (&gradients.mask, 11, -0.28300145),
            (&gradients.layers[1].context_key, 73, -0.000233313),
        ] {
            let actual = gradient.elements::<f32>().unwrap()[index];
            assert!((actual - expected).abs() < 1e-6 + 1e-4 * expected.abs(), "{actual} vs {expected}");
        }
    }

    #[test]
    fn test_inkling_2_drafter_draft_invalid_proposal() {
        let target = test_configuration_with_schedule(8, 11);
        let decoder = Inkling2Decoder::specification(&target).map_parameters(parameter).unwrap();
        let drafter = Inkling2Drafter::specification(&target).map_parameters(parameter).unwrap();
        let anchor = Array::vector(vec![2i32]).unwrap();
        let taps = taps(&target);

        // The next step would otherwise clip the proposal to the last row of the embedding table.
        let error = drafter.draft(&target, &decoder, &taps, &anchor, |_, _| Array::vector(vec![60i32])).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "draft token outside the vocabulary",
        ));
    }

    #[test]
    fn test_inkling_2_drafter_draft_target_states() {
        // Use the narrow fixture with 48 visits so the drafter can read the actual target states at release indices.
        let target = test_configuration_with_schedule(8, 11);
        assert_eq!(target.layer_schedule().len(), Inkling2Configuration::reduced().layer_schedule().len());
        let decoder = Inkling2Decoder::specification(&target).map_parameters(parameter).unwrap();
        let model = target.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[2, 7]], 0);
        let (_, taps) = model.hidden_states_with_taps(&inputs, None, target.drafter_taps()).unwrap();

        let drafter = Inkling2Drafter::specification(&target).map_parameters(parameter).unwrap();
        let anchor = Array::vector(vec![11i32]).unwrap();
        let tokens = drafter
            .draft(&target, &decoder, &taps, &anchor, |_, logits| {
                assert!(logits.elements::<f32>()?.iter().all(|value| value.is_finite()));
                Ok(anchor.clone())
            })
            .unwrap();
        assert_eq!(tokens, Array::matrix(1, 7, vec![11i32; 7]).unwrap());
    }

    #[test]
    fn test_inkling_2_drafter_draft_small() {
        let target = test_configuration_with_schedule(48, 1).with_compute_type(DataType::BF16).unwrap();
        let decoder = Inkling2Decoder::specification(&target).map_parameters(parameter).unwrap();
        let drafter = Inkling2Drafter::specification(&target).map_parameters(parameter).unwrap();
        let anchor = Array::vector(vec![2i32]).unwrap();
        let taps = taps(&target);

        // The same reference with five layers and eight taps. Allow for rounding at the release precision.
        let expected = [-0.4722444, -0.3998877, -0.3706733, -0.374137, -0.4283712, -0.4792774, -0.4751446];
        drafter
            .draft(&target, &decoder, &taps, &anchor, |step, logits| {
                let actual = logits.elements::<f32>()?[0];
                assert!((actual - expected[step]).abs() < 0.02, "step {step}, {actual}");
                Array::vector(vec![step as i32 + 3])
            })
            .unwrap();

        // Mini's four taps cannot supply Small's eight inputs.
        assert!(matches!(
            drafter.draft(&target, &decoder, &taps[..4], &anchor, |_, _| panic!()),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected one non-empty prefix per row at each target tap",
        ));
    }
}
