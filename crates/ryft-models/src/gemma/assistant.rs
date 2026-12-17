//! Gemma 4 instruction-tuned [assistants] use four decoder layers with read-only access to the target's most
//! recent local and global key and value producers. The assistant checkpoint is separate from the target's.
//! The input order, rotary positions and vocabulary grouping follow the Gemma 4 assistant and candidate
//! generator in Transformers revision `bf24d72bac06bfc853f12117e27c45e99627cec6`.
//!
//! [assistants]: https://huggingface.co/docs/transformers/model_doc/gemma4_assistant

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, import_arrays};
use ryft_core::{
    And, Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, GatherMode, Parameter, ParameterPath,
    Parameterized, ProgramError, ReductionKind, ScatterDimensionNumbers, ScatterOptions, ScatterReductionKind, Sub,
    TopK,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::gemma::attention::Positions;
use crate::gemma::cache::Gemma4Cache;
use crate::gemma::configuration::{Gemma4Configuration, Gemma4Variant};
use crate::gemma::decoder::{Gemma4Layer, specification};
use crate::gemma::importer::{Gemma4Importer, validate_array};
use crate::layers::{linear, rms_norm, static_shape};

/// Parameters paired with a target decoder. Load them with [`Gemma4Importer::import_assistant`] and use
/// [`Self::draft`] to predict a token before verifying it with the target.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4Assistant<P: Parameter> {
    /// Maps a target embedding and the previous hidden state to the assistant's residual width.
    input: P,

    /// Three local layers followed by a global layer. All four lack key and value projections.
    layers: Vec<Gemma4Layer<P>>,

    /// Final normalization gain shared by the two output projections.
    norm: P,

    /// Projects the normalized state back to the target width for the next draft.
    output: P,

    /// The assistant uses the tied token table only for its output projection.
    embedding: P,

    /// Centroid weights and the permutation grouping vocabulary entries by centroid on E2B and E4B.
    clusters: Option<(P, P)>,
}

impl Gemma4Assistant<ArraySpecification> {
    /// Returns the companion checkpoint layout for `target`. The token permutation is an immutable `I64` buffer.
    /// The remaining parameters have `F32` master weights.
    pub fn specification(target: &Gemma4Configuration) -> Self {
        let configuration = target.assistant();
        let width = configuration.hidden_size();
        let vocabulary = target.vocabulary_size();
        let layers = (0..configuration.layer_count())
            .map(|layer| Gemma4Layer::specification(&configuration, layer, &format!("model.layers.{layer}")))
            .collect();
        let clusters = matches!(target.variant(), Gemma4Variant::E2B | Gemma4Variant::E4B).then(|| {
            let count = if target.is_reduced() { 4 } else { 2048 };
            (
                specification("masked_embedding", "centroids.weight", &[count, width]),
                ArraySpecification::new(
                    "masked_embedding.token_ordering",
                    ArrayType::new_static(DataType::I64, [vocabulary]),
                ),
            )
        });
        Self {
            input: specification("pre_projection", "weight", &[width, 2 * target.hidden_size()]),
            layers,
            norm: specification("model", "norm.weight", &[width]),
            output: specification("post_projection", "weight", &[target.hidden_size(), width]),
            embedding: specification("model", "embed_tokens.weight", &[vocabulary, width]),
            clusters,
        }
    }
}

impl Gemma4Importer {
    /// Imports an assistant from its own checkpoint, checking the layout against the target configuration.
    /// Keep the integer token permutation of E2B and E4B intact when placing parameters.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for an incompatible layout, an invalid permutation or a read or placement error.
    pub fn import_assistant<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: impl FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
    ) -> Result<Gemma4Assistant<P>, CheckpointError> {
        let assistant = Gemma4Assistant::specification(self.configuration());
        if assistant.parameter_count() != checkpoint.arrays().len() {
            return Err(CheckpointError::Import {
                message: format!(
                    "expected {} Gemma 4 assistant arrays but got {}",
                    assistant.parameter_count(),
                    checkpoint.arrays().len()
                ),
            });
        }

        for parameter in assistant.parameters() {
            let name = parameter.name();
            let shape = parameter.r#type().static_dimensions().unwrap();
            if parameter.r#type().data_type() == DataType::I64 {
                let descriptor =
                    checkpoint.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
                if descriptor.shape() != shape || descriptor.data_type() != DataType::I64 {
                    return Err(CheckpointError::InvalidArray {
                        name: name.to_string(),
                        message: format!("expected an `i64` token permutation with shape {shape:?}"),
                    });
                }
            } else {
                validate_array(checkpoint, name, &shape)?;
            }
        }

        import_arrays(
            assistant,
            |parameter| {
                let array = checkpoint.read(parameter.name())?;
                if parameter.r#type().data_type() != DataType::I64 {
                    return Ok(array.converted_to(DataType::F32)?);
                }

                let mut seen = vec![false; self.configuration().vocabulary_size()];
                for token in array.elements::<i64>()? {
                    if token < 0 || token as usize >= seen.len() || std::mem::replace(&mut seen[token as usize], true) {
                        return Err(CheckpointError::InvalidArray {
                            name: parameter.name().to_string(),
                            message: "expected a permutation of the Gemma 4 vocabulary".to_string(),
                        });
                    }
                }
                Ok(array)
            },
            place,
        )
    }
}

impl<V: ArrayOperations + TopK> Gemma4Assistant<V>
where
    V::Type: ArrayMemberType,
{
    /// Predicts one draft token per row without updating the target's cache.
    ///
    /// Start with the last normalized target state from [`extend`](crate::gemma::Gemma4Model::extend) and
    /// the [target embedding](crate::gemma::Gemma4Model::embed) of the token sampled from that state. Both have
    /// shape `[batch, target_width]`. Embed token IDs of shape `[batch]` and leave the sampled token out
    /// of the cache until verification.
    ///
    /// Returns `F32` logits of shape `[batch, vocabulary]` and the next state of shape `[batch, target_width]`.
    /// Both projections round to the configured compute type before the logits are widened to `F32`.
    /// To continue drafting, pass the next state and the target embedding of the chosen draft token, keeping
    /// the cache fixed. Verify proposals with the target before committing them. E2B and E4B assign every
    /// token outside their selected clusters a score one below the smallest selected score in the batch.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible shapes, a missing target history or a prefix length
    /// outside `1..=capacity`.
    pub fn draft(
        &self,
        target: &Gemma4Configuration,
        embedding: &V,
        hidden: &V,
        cache: &Gemma4Cache<V>,
    ) -> Result<(V, V), ProgramError> {
        let configuration = target.assistant();
        let compute = configuration.compute_type();
        let shape = static_shape(embedding)?;
        let batch = shape.first().copied().unwrap_or(0);
        let expected = [batch, target.hidden_size()];
        if batch == 0
            || shape != expected
            || static_shape(hidden)? != expected
            || self.layers.len() != configuration.layer_count()
            || self.clusters.is_some() != matches!(target.variant(), Gemma4Variant::E2B | Gemma4Variant::E4B)
        {
            return Err(ProgramError::InvalidArgument {
                message: "Gemma 4 assistant inputs do not match the target".to_string(),
            });
        }

        let capacity = cache.validate_layout(target, batch)?;
        let lengths = cache.lengths();
        let valid = And::and(
            &lengths.greater_than(&lengths.zero_like()?)?,
            &lengths.less_than_or_equal(&lengths.fill_like(capacity as i32)?)?,
        )?;
        valid
            .reduce_all(&[0, 1])?
            .assert("Gemma 4 assistant requires a nonempty target prefix within the cache capacity", &[])?;

        // The position of the first uncached token stays fixed throughout the draft. Each query sees only target
        // keys and values, including the latest committed token and excluding all tentative draft tokens.
        let mut local = Positions::from_history(target, cache, true, batch, valid.clone())?;
        let mut global = Positions::from_history(target, cache, false, batch, valid)?;
        let joined = embedding
            .convert_element_type(compute)?
            .concatenate_with([&hidden.convert_element_type(compute)?], 1)?;
        let mut state = linear(&joined, &self.input, compute, DataType::F32)?
            .convert_element_type(compute)?
            .reshape([batch, 1, configuration.hidden_size()])?;

        for (layer, weights) in self.layers.iter().enumerate() {
            let positions = if configuration.is_local_layer(layer) { &mut local } else { &mut global };
            state = weights.forward(&configuration, layer, &state, None, positions, None)?;
        }

        let state = state.reshape([batch, configuration.hidden_size()])?;
        let state =
            rms_norm(&state, Some(&self.norm.convert_element_type(compute)?), configuration.normalization_epsilon())?
                .convert_element_type(compute)?;
        let output = linear(&state, &self.output, compute, DataType::F32)?.convert_element_type(compute)?;
        let logits = match &self.clusters {
            None => linear(&state, &self.embedding, compute, DataType::F32)?.convert_element_type(compute)?,
            Some((centroids, ordering)) => self.cluster_logits(&configuration, &state, centroids, ordering, batch)?,
        };
        Ok((logits.convert_element_type(DataType::F32)?, output))
    }

    /// Scores only the chosen clusters, then scatters those scores back to canonical token IDs.
    fn cluster_logits(
        &self,
        configuration: &Gemma4Configuration,
        state: &V,
        centroids: &V,
        ordering: &V,
        batch: usize,
    ) -> Result<V, ProgramError> {
        let compute = configuration.compute_type();
        let vocabulary = configuration.vocabulary_size();
        let count = if configuration.is_reduced() { 4 } else { 2048 };
        let selected = if configuration.is_reduced() { 2 } else { 32 };
        let per_cluster = vocabulary / count;
        let scores = linear(state, centroids, compute, DataType::F32)?.convert_element_type(compute)?;
        let (_, indices) = scores.top_k(selected, 1)?;
        let tokens = ordering
            .reshape([count, per_cluster])?
            .gather_axis(&indices, 0, GatherMode::Clip)?
            .reshape([batch, selected * per_cluster])?;
        let weights = self.embedding.gather_axis(&tokens, 0, GatherMode::Clip)?.convert_element_type(compute)?;
        let logits = V::einsum("bh,bth->bt", [state, &weights])?;

        let minimum = logits.reduce(&[0, 1], ReductionKind::Min)?;
        let masked = Sub::sub(&minimum, &minimum.fill_like(1f32)?)?.broadcast_to([batch, vocabulary])?;
        let dimensions =
            ScatterDimensionNumbers::new(vec![], vec![1], vec![1]).with_batching_dimensions(vec![0], vec![0]);
        let indices = tokens.reshape([batch, selected * per_cluster, 1])?;
        masked.scatter(&indices, &logits, &dimensions, ScatterReductionKind::Overwrite, &ScatterOptions::new())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "safetensors")]
    use std::collections::BTreeMap;
    #[cfg(feature = "safetensors")]
    use std::io::Cursor;

    use pretty_assertions::assert_eq;
    #[cfg(feature = "safetensors")]
    use ryft_checkpoints::{SafetensorsCheckpoint, write_safetensors};
    use ryft_core::{AssertionError, Typed};

    use crate::DecoderInputs;
    use crate::gemma::decoder::Gemma4Decoder;

    use super::*;

    /// Uses exactly representable values, including when a checkpoint stores them in `BF16`.
    fn values(shape: ArrayType, seed: usize) -> Result<Array, ProgramError> {
        Array::from_fn_elements(shape, |index| Ok((((index * 17 + index / 5 * 13 + seed) % 29) as f32 - 14.0) / 64.0))
    }

    /// Uses unit gains, distinct matrices by checkpoint name, and a reversed vocabulary permutation.
    fn assistant(configuration: &Gemma4Configuration) -> Gemma4Assistant<Array> {
        Gemma4Assistant::specification(configuration)
            .try_map_parameters(|parameter| {
                let shape = parameter.r#type().clone();
                if shape.data_type() == DataType::I64 {
                    Array::from_fn_elements(shape, |index| Ok(31 - index as i64))
                } else if shape.rank() == 1 {
                    Array::from_fn_elements(shape, |_| Ok(1f32))
                } else {
                    values(shape, parameter.name().bytes().map(usize::from).sum())
                }
            })
            .unwrap()
    }

    #[test]
    fn test_gemma_4_assistant_specification() {
        for (variant, width, target_width, ordered) in [
            (Gemma4Variant::E2B, 256, 1536, true),
            (Gemma4Variant::E4B, 256, 2560, true),
            (Gemma4Variant::Unified12B, 1024, 3840, false),
            (Gemma4Variant::Moe26BA4B, 1024, 2816, false),
            (Gemma4Variant::Dense31B, 1024, 5376, false),
        ] {
            let assistant = Gemma4Assistant::specification(&Gemma4Configuration::new(variant));
            assert_eq!(assistant.parameter_count(), if ordered { 50 } else { 48 });
            assert_eq!(assistant.input.r#type().static_dimensions(), Some(vec![width, 2 * target_width]));
            assert_eq!(assistant.output.r#type().static_dimensions(), Some(vec![target_width, width]));
            assert_eq!(assistant.embedding.r#type().static_dimensions(), Some(vec![262144, width]));
            assert_eq!(assistant.clusters.is_some(), ordered);
            assert!(
                !assistant
                    .parameters()
                    .any(|p| p.name().ends_with("k_proj.weight") || p.name().ends_with("v_proj.weight"))
            );
        }
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_gemma_4_importer_import_assistant() {
        let target = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        let expected = assistant(&target);
        let specification = Gemma4Assistant::specification(&target);
        let mut arrays = specification
            .parameters()
            .zip(expected.parameters())
            .map(|(p, array)| {
                let array = if p.r#type().data_type() == DataType::I64 {
                    array.clone()
                } else {
                    array.converted_to(DataType::BF16).unwrap()
                };
                (p.name().to_string(), array)
            })
            .collect::<Vec<_>>();
        let importer = Gemma4Importer::new(target);
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();
        let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "assistant").unwrap();
        assert_eq!(importer.import_assistant(&checkpoint, |_, array| Ok(array)), Ok(expected));

        // Duplicate entries would overwrite each other's scores and leave some token IDs unreachable.
        arrays.last_mut().unwrap().1 = Array::vector(vec![0i64; 32]).unwrap();
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();
        let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "assistant").unwrap();
        assert!(matches!(
            importer.import_assistant(&checkpoint, |_, array| Ok(array)),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "masked_embedding.token_ordering"
                    && message == "expected a permutation of the Gemma 4 vocabulary",
        ));
    }

    #[test]
    fn test_gemma_4_assistant_draft() {
        let embedding = values(ArrayType::new_static(DataType::F32, [2, 16]), 17).unwrap();
        let hidden = values(ArrayType::new_static(DataType::F32, [2, 16]), 27).unwrap();

        // Scalar reference for the four layers. The first local ring has wrapped, while the second row has
        // unused slots containing nonzero values. Sample the first token of each cluster in canonical order.
        for (variant, states, logits) in [
            (
                Gemma4Variant::E2B,
                [0.46214873, 0.13084547],
                [0.5683895, -1.6253419, -1.6253419, 0.34732676, 0.10990567, -1.6253419, 0.35331547, -1.6253419],
            ),
            (
                Gemma4Variant::Dense31B,
                [0.30141065, 0.5025848],
                [0.40767035, -0.04311615, 0.11334773, 0.2200694, 0.5790046, 0.0871192, 0.0662717, -0.72076344],
            ),
        ] {
            let target = Gemma4Configuration::reduced(variant);
            let assistant = assistant(&target);
            let mut cache = Gemma4Cache::zeros(&target, 2, 7).unwrap();
            for (index, array) in cache.parameters_mut().enumerate() {
                *array = if index == 0 {
                    Array::matrix(2, 1, vec![6i32, 3]).unwrap()
                } else {
                    values(array.r#type().as_ref().clone(), index).unwrap()
                };
            }

            let original = cache.clone();
            let (actual, next) = assistant.draft(&target, &embedding, &hidden, &cache).unwrap();
            assert_eq!(cache, original);
            assert_eq!(static_shape(&actual).unwrap(), [2, 32]);
            assert_eq!(static_shape(&next).unwrap(), [2, 16]);

            for (actual, expected) in next.elements::<f32>().unwrap().iter().step_by(16).zip(states) {
                assert!((actual - expected).abs() < 2e-5, "{variant:?} state {actual} != {expected}");
            }
            for (actual, expected) in actual.elements::<f32>().unwrap().iter().step_by(8).zip(logits) {
                assert!((actual - expected).abs() < 2e-5, "{variant:?} logit {actual} != {expected}");
            }
        }
    }

    #[test]
    fn test_gemma_4_assistant_draft_invalid_cache() {
        let target = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let assistant = assistant(&target);
        let mut cache = Gemma4Cache::zeros(&target, 2, 7).unwrap();
        let state = values(ArrayType::new_static(DataType::F32, [2, 16]), 17).unwrap();

        for invalid in [0i32, 8] {
            *cache.parameters_mut().next().unwrap() = Array::matrix(2, 1, vec![7i32, invalid]).unwrap();
            let error = assistant.draft(&target, &state, &state, &cache).unwrap_err();
            assert!(matches!(
                error.downcast_custom::<AssertionError>(),
                Some(AssertionError::Failed { message, .. })
                    if message == "Gemma 4 assistant requires a nonempty target prefix within the cache capacity",
            ));
        }

        // Check the entire cache even though the assistant reads only the last producer of each kind.
        *cache.parameters_mut().next().unwrap() = Array::matrix(2, 1, vec![7i32, 1]).unwrap();
        *cache.parameters_mut().nth(1).unwrap() = state.clone();
        assert!(matches!(
            assistant.draft(&target, &state, &state, &cache),
            Err(ProgramError::InvalidArgument { message })
                if message == "Gemma 4 cache does not match the configuration and input batch",
        ));
    }

    #[test]
    fn test_gemma_4_assistant_draft_target_verification() {
        let target = Gemma4Configuration::reduced(Gemma4Variant::E2B).with_compute_type(DataType::BF16).unwrap();
        let decoder = Gemma4Decoder::random(&target, 42).unwrap();
        let model = target.bind(&decoder).unwrap();
        let assistant = assistant(&target);
        let chunk = |start: i32, tokens: Vec<i32>| {
            let length = tokens.len();
            DecoderInputs::new(
                Array::matrix(1, length, tokens).unwrap(),
                Array::matrix(1, length, (start..start + length as i32).collect()).unwrap(),
                Array::matrix(1, length, vec![0i32; length]).unwrap(),
                Array::matrix(1, length, vec![true; length]).unwrap(),
            )
        };

        let empty = Gemma4Cache::zeros(&target, 1, 8).unwrap();
        let prompt = chunk(0, vec![2, 7, 5, 3, 11]);
        let (hidden, prefix) = model.extend(&prompt, &empty, &Array::vector(vec![4i32]).unwrap()).unwrap();
        let mut tokens = vec![13i32];
        let mut state = hidden;
        for _ in 0..2 {
            let embedding = model.embed(&Array::vector(vec![*tokens.last().unwrap()]).unwrap()).unwrap();
            let (logits, next) = assistant.draft(&target, &embedding, &state, &prefix).unwrap();
            assert_eq!(logits.r#type().data_type(), DataType::F32);
            assert_eq!(next.r#type().data_type(), DataType::BF16);
            let (_, choice) = logits.top_k(1, 1).unwrap();
            tokens.push(choice.converted_to(DataType::I32).unwrap().elements::<i32>().unwrap()[0]);
            state = next;
        }

        // Verification evaluates all proposals together. On rejecting the first proposal, replay just the
        // sampled token against the same prefix. Its prediction must be independent of the discarded suffix.
        let row = Array::vector(vec![0i32]).unwrap();
        let (verified, provisional) = model.extend(&chunk(5, tokens), &prefix, &row).unwrap();
        let (committed, accepted) = model.extend(&chunk(5, vec![13]), &prefix, &row).unwrap();
        assert_eq!(verified, committed);
        assert_eq!(prefix.lengths().elements::<i32>().unwrap(), [5]);
        assert_eq!(provisional.lengths().elements::<i32>().unwrap(), [8]);
        assert_eq!(accepted.lengths().elements::<i32>().unwrap(), [6]);
    }
}
