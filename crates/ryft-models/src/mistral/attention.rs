//! Sparse multi-query attention of Mistral 5, whose lightning indexer selects the keys that each query reads.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    And, ArrayMemberType, ArrayOperations, DataType, DotDimensionNumbers, GatherDimensionNumbers, GatherOptions, Mul,
    Parameter, ProgramError, ReductionKind, Sub, TopK,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::DecoderInputs;
use crate::attention::DEFAULT_ATTENTION_SCORE_BUDGET;
use crate::cache::KeyValueCache;
use crate::layers::{layer_norm, linear, project, scale, static_shape};
use crate::mistral::cache::Mistral5Cache;
use crate::mistral::configuration::Mistral5Configuration;
use crate::mistral::decoder::Mistral5Operations;
use crate::parameters::specification;

/// Sparse attention of one Mistral 5 block, with multiple query heads, one key and value head and no positional
/// encoding.
///
/// A query at position `t` can read the keys at positions `0..=t` of its document. When there are more of them than the
/// indexer top-k of the configuration, it reads only the keys with the largest indexer scores, and the attention
/// weights are an exact softmax over those keys. The query and key contractions of the indexer and of the attention
/// accumulate in `F32`, and the attention scores are scaled by `1 / sqrt(head_size)`. Selection has no gradient, so the
/// indexer weights receive none from the language modeling loss.
///
/// When the keys outnumber the indexer top-k, the selection is evaluated for blocks of at most 128 queries, so the
/// indexer scores and the gathered keys of one block bound the memory instead of those of the whole sequence. Each
/// block is recomputed for differentiation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5SparseAttention<P: Parameter> {
    /// Query projection of shape `[heads · head_size, hidden]`.
    query: P,

    /// Key projection of shape `[head_size, hidden]`.
    key: P,

    /// Value projection of shape `[head_size, hidden]`.
    value: P,

    /// Output projection of shape `[hidden, heads · head_size]`.
    output: P,

    /// Indexer that selects the keys of every query.
    indexer: Mistral5Indexer<P>,
}

/// Lightning indexer of a sparse attention block. The score of the key at position `s` for the query at position `t` is
/// `∑ₕ w[t, h] · relu(⟨q[t, h], k[s]⟩)`, where the indexer queries `q` are projected from a layer normalization of the
/// block input, the single indexer key `k` is a layer normalization of a projection of the block input, and the head
/// weights `w` are a projection of the block input scaled by `1 / sqrt(heads · head_size)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Indexer<P: Parameter> {
    /// Query projection of shape `[indexer_heads · indexer_head_size, hidden]`.
    query: P,

    /// Gain of the layer normalization of the query input, of shape `[hidden]`.
    query_norm: P,

    /// Bias of the layer normalization of the query input, of shape `[hidden]`.
    query_norm_bias: P,

    /// Key projection of shape `[indexer_head_size, hidden]`.
    key: P,

    /// Gain of the layer normalization of the key, of shape `[indexer_head_size]`.
    key_norm: P,

    /// Bias of the layer normalization of the key, of shape `[indexer_head_size]`.
    key_norm_bias: P,

    /// Head weight projection of shape `[indexer_heads, hidden]`.
    weights: P,
}

impl Mistral5SparseAttention<ArraySpecification> {
    /// Returns the specification of the attention whose arrays are named with the prefix `prefix`.
    pub(super) fn specification(configuration: &Mistral5Configuration, prefix: &str) -> Self {
        let hidden = configuration.hidden_size();
        let queries = configuration.head_count() * configuration.head_size();
        let size = configuration.head_size();
        let (indexer_heads, indexer_size) = (configuration.indexer_head_count(), configuration.indexer_head_size());
        let indexer = format!("{prefix}.indexer");
        Self {
            query: specification(prefix, "wq.weight", &[queries, hidden]),
            key: specification(prefix, "wk.weight", &[size, hidden]),
            value: specification(prefix, "wv.weight", &[size, hidden]),
            output: specification(prefix, "wo.weight", &[hidden, queries]),
            indexer: Mistral5Indexer {
                query: specification(&indexer, "wq_b.weight", &[indexer_heads * indexer_size, hidden]),
                query_norm: specification(&indexer, "q_input_norm.weight", &[hidden]),
                query_norm_bias: specification(&indexer, "q_input_norm.bias", &[hidden]),
                key: specification(&indexer, "wk.weight", &[indexer_size, hidden]),
                key_norm: specification(&indexer, "k_norm.weight", &[indexer_size]),
                key_norm_bias: specification(&indexer, "k_norm.bias", &[indexer_size]),
                weights: specification(&indexer, "weights_proj.weight", &[indexer_heads, hidden]),
            },
        }
    }
}

impl<V: Mistral5Operations> Mistral5SparseAttention<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies this attention to `input` of shape `[batch, sequence, hidden]` and returns an array of the same shape in
    /// the compute type.
    ///
    /// # Parameters
    ///
    ///   - `configuration`: Configuration of the decoder.
    ///   - `history`: Index of this block among the sparse attention blocks, which identifies its cached keys.
    ///   - `input`: Normalized mixer input.
    ///   - `inputs`: Inputs of the decoder, whose positions, documents and padding determine the visible keys.
    ///   - `caches`: Cache before and after [`Mistral5Cache::advance`] in an incremental call. The chunk's keys are
    ///     written to the latter.
    pub(super) fn forward(
        &self,
        configuration: &Mistral5Configuration,
        history: usize,
        input: &V,
        inputs: &DecoderInputs<V>,
        caches: Option<(&Mistral5Cache<V>, &mut Mistral5Cache<V>)>,
    ) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let (heads, size) = (configuration.head_count(), configuration.head_size());
        let shape = static_shape(input)?;
        let (batch, length) = (shape[0], shape[1]);

        let query = project(input, &self.query, compute_type)?.reshape([batch, length, heads, size])?;
        let key = project(input, &self.key, compute_type)?.reshape([batch, length, 1, size])?;
        let value = project(input, &self.value, compute_type)?.reshape([batch, length, 1, size])?;
        let indexer_key = self.indexer.key(configuration, input)?;

        let pair = caches.as_ref().map(|(previous, next)| (previous.keys(), next.keys()));
        let (mask, slots) = KeyValueCache::attention_mask(configuration, history, inputs, None, pair)?;
        let (keys, values, indexer_keys) = match (caches, slots) {
            (Some((_, next)), Some(slots)) => {
                let (keys, values) = next.keys_mut().store(configuration, history, &mask, &slots, &key, &value)?;
                (keys, values, next.store_indexer_keys(history, &slots, &indexer_key)?)
            }
            _ => (key, value, indexer_key),
        };

        let factor = 1.0 / (size as f64).sqrt();
        let count = static_shape(&keys)?[1];
        let selected = configuration.indexer_top_k();
        let output = if count <= selected {
            // Widening the queries and the keys makes the shared attention accumulate their scores in `F32`.
            let (query, keys) = (query.convert_element_type(DataType::F32)?, keys.convert_element_type(DataType::F32)?);
            mask.attend(&query, &keys, &values, factor, None, DEFAULT_ATTENTION_SCORE_BUDGET, None)?
        } else {
            let (indexer_queries, indexer_weights) = self.indexer.queries(configuration, input)?;
            let queries = Mistral5SparseQueries {
                vectors: query,
                indexer_queries,
                indexer_weights,
                positions: mask.query_positions().clone(),
                segments: mask.segments().cloned(),
            };
            let indexer_size = configuration.indexer_head_size();
            let keys = Mistral5SparseKeys {
                vectors: keys.reshape([batch, count, size])?,
                values: values.reshape([batch, count, size])?,
                indexer_keys: indexer_keys.convert_element_type(DataType::F32)?.reshape([
                    batch,
                    count,
                    indexer_size,
                ])?,
                positions: mask.key_positions().clone(),
                segments: mask.segments().cloned(),
            };
            V::sparse_attention(queries, keys, selected, factor)?
        };
        project(&output.reshape([batch, length, heads * size])?, &self.output, compute_type)
    }
}

impl<V: ArrayOperations> Mistral5Indexer<V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the indexer keys of `input` of shape `[batch, sequence, hidden]`, with shape
    /// `[batch, sequence, 1, indexer_head_size]` in the compute type.
    fn key(&self, configuration: &Mistral5Configuration, input: &V) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let shape = static_shape(input)?;
        let key = project(input, &self.key, compute_type)?;
        layer_norm(&key, &self.key_norm, &self.key_norm_bias, configuration.indexer_epsilon())?
            .convert_element_type(compute_type)?
            .reshape([shape[0], shape[1], 1, configuration.indexer_head_size()])
    }

    /// Returns the `F32` indexer queries of shape `[batch, sequence, indexer_heads, indexer_head_size]` and the scaled
    /// `F32` head weights of shape `[batch, sequence, indexer_heads, 1]` of `input` of shape
    /// `[batch, sequence, hidden]`.
    fn queries(&self, configuration: &Mistral5Configuration, input: &V) -> Result<(V, V), ProgramError> {
        let compute_type = configuration.compute_type();
        let (heads, size) = (configuration.indexer_head_count(), configuration.indexer_head_size());
        let shape = static_shape(input)?;
        let (batch, length) = (shape[0], shape[1]);

        let normalized = layer_norm(input, &self.query_norm, &self.query_norm_bias, configuration.indexer_epsilon())?
            .convert_element_type(compute_type)?;
        let queries = project(&normalized, &self.query, compute_type)?
            .convert_element_type(DataType::F32)?
            .reshape([batch, length, heads, size])?;
        let weights = linear(input, &self.weights, compute_type, DataType::F32)?;
        let weights = scale(&weights, 1.0 / ((heads * size) as f64).sqrt())?.reshape([batch, length, heads, 1])?;
        Ok((queries, weights))
    }
}

/// Queries of a sparse attention block with their indexer queries and the metadata that determines the keys they can
/// see. [`Mistral5Loops::sparse_attention`](crate::mistral::loops::Mistral5Loops::sparse_attention) splits them into
/// blocks along the sequence axis.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5SparseQueries<P: Parameter> {
    /// Query vectors of shape `[batch, queries, heads, head_size]`.
    vectors: P,

    /// `F32` indexer queries of shape `[batch, queries, indexer_heads, indexer_head_size]`.
    indexer_queries: P,

    /// `F32` scaled indexer head weights of shape `[batch, queries, indexer_heads, 1]`.
    indexer_weights: P,

    /// Positions of the queries within their documents, of shape `[batch, queries]`, which are negative for padding.
    positions: P,

    /// Document identifiers of the queries of a packed input, of shape `[batch, queries]`.
    segments: Option<P>,
}

/// Keys and values of a sparse attention block with their indexer keys and visibility metadata.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5SparseKeys<P: Parameter> {
    /// Key vectors of shape `[batch, keys, head_size]`.
    vectors: P,

    /// Value vectors of shape `[batch, keys, head_size]`.
    values: P,

    /// `F32` indexer keys of shape `[batch, keys, indexer_head_size]`.
    indexer_keys: P,

    /// Positions of the keys, of shape `[batch, keys]`, which are negative for padding and unwritten cache slots.
    positions: P,

    /// Document identifiers of the keys of a packed input, of shape `[batch, keys]`.
    segments: Option<P>,
}

impl<V: ArrayOperations + TopK> Mistral5SparseQueries<V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the shape `[batch, queries, heads, head_size]` of the query vectors.
    pub(super) fn shape(&self) -> Result<Vec<usize>, ProgramError> {
        static_shape(&self.vectors)
    }

    /// Attends from every query to the `selected` keys with the largest indexer scores among the keys that it can see.
    /// A query sees the keys at its own and earlier positions, and only those of its own document when the queries and
    /// the keys have document identifiers. Ties go to the earlier key. The selection has no gradient. The result has
    /// the shape of the query vectors and the data type of the values.
    pub(super) fn attend(
        &self,
        keys: &Mistral5SparseKeys<V>,
        selected: usize,
        scale_factor: f64,
    ) -> Result<V, ProgramError> {
        let shape = static_shape(&self.vectors)?;
        let (batch, length, heads, size) = (shape[0], shape[1], shape[2], shape[3]);
        let count = static_shape(&keys.positions)?[1];
        let full = [batch, length, count];

        let products = V::einsum("bthd,bsd->bths", [&self.indexer_queries, &keys.indexer_keys])?;
        let products = products.maximum(&products.zero_like()?)?;
        let scores = Mul::mul(&products, &self.indexer_weights)?.reduce(&[2], ReductionKind::Sum)?;

        let queries = self.positions.reshape([batch, length, 1])?.broadcast_to(full)?;
        let positions = keys.positions.reshape([batch, 1, count])?.broadcast_to(full)?;
        let causal = Sub::sub(&queries, &positions)?;
        let mut visible = And::and(
            &causal.greater_than_or_equal(&causal.zero_like()?)?,
            &positions.greater_than_or_equal(&positions.zero_like()?)?,
        )?;
        visible = And::and(&visible, &queries.greater_than_or_equal(&queries.zero_like()?)?)?;
        if let (Some(queries), Some(keys)) = (&self.segments, &keys.segments) {
            let same = queries.reshape([batch, length, 1])?.broadcast_to(full)?;
            visible = And::and(&visible, &same.equal(&keys.reshape([batch, 1, count])?.broadcast_to(full)?)?)?;
        }

        // A masked key can be selected only when fewer keys are visible, so its infinite score also masks the
        // selection.
        let scores = visible.select(&scores, &scores.fill_like(f32::NEG_INFINITY)?)?;
        let (scores, indices) = scores.top_k(selected, 2)?;
        let chosen = scores.greater_than(&scores.fill_like(f32::NEG_INFINITY)?)?;
        let dimensions = GatherDimensionNumbers::new(vec![3], vec![1], vec![1]).with_batching_dimensions(vec![(0, 0)]);
        let indices = indices.reshape([batch, length, selected, 1])?;
        let gather = |array: &V| array.gather(&indices, &dimensions, &[1, 1, size], &GatherOptions::new());
        let (vectors, values) = (gather(&keys.vectors)?, gather(&keys.values)?);

        let dimensions = DotDimensionNumbers::new(vec![3], vec![3], vec![0, 1], vec![0, 1]);
        let logits = self.vectors.dot_with_accumulation_type(&vectors, &dimensions, DataType::F32)?;
        let logits = scale(&logits, scale_factor)?;
        let mask = chosen.reshape([batch, length, 1, selected])?.broadcast_to([batch, length, heads, selected])?;
        let weights = logits
            .masked_softmax(&mask, 3)?
            .convert_element_type(values.r#type().as_array_type()?.data_type())?;
        V::einsum("bthk,btkd->bthd", [&weights, &values])
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Einsum, Parameterized, Reshape, differentiate_at};

    use crate::mistral::loops::Mistral5Loops;
    use crate::mistral::tests::matrix_vector;
    use crate::parameters::random_array;
    use crate::tests::assert_close;

    use super::*;

    /// Returns the layer normalization `(x − mean(x)) / sqrt(variance(x) + 1e-6) · gain + bias`.
    fn normalize(input: &[f32], gain: &[f32], bias: &[f32]) -> Vec<f32> {
        let mean = input.iter().sum::<f32>() / input.len() as f32;
        let variance = input.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / input.len() as f32;
        input
            .iter()
            .zip(gain.iter().zip(bias))
            .map(|(value, (gain, bias))| (value - mean) / (variance + 1e-6).sqrt() * gain + bias)
            .collect()
    }

    /// Transcribes the attention for one document with plain scalar arithmetic, selecting the `top_k` keys with the
    /// largest indexer scores for every query.
    fn reference(
        configuration: &Mistral5Configuration,
        attention: &Mistral5SparseAttention<Array>,
        input: &[Vec<f32>],
    ) -> Vec<f32> {
        let element = |array: &Array| array.elements::<f32>().unwrap();
        let indexer = &attention.indexer;
        let (heads, size) = (configuration.head_count(), configuration.head_size());
        let (indexer_heads, indexer_size) = (configuration.indexer_head_count(), configuration.indexer_head_size());
        let keys = input.iter().map(|token| matrix_vector(&element(&attention.key), token)).collect::<Vec<_>>();
        let values = input.iter().map(|token| matrix_vector(&element(&attention.value), token)).collect::<Vec<_>>();
        let indexer_keys = input
            .iter()
            .map(|token| {
                let key = matrix_vector(&element(&indexer.key), token);
                normalize(&key, &element(&indexer.key_norm), &element(&indexer.key_norm_bias))
            })
            .collect::<Vec<_>>();

        let mut output = Vec::new();
        for (position, token) in input.iter().enumerate() {
            let normalized = normalize(token, &element(&indexer.query_norm), &element(&indexer.query_norm_bias));
            let queries = matrix_vector(&element(&indexer.query), &normalized);
            let weights = matrix_vector(&element(&indexer.weights), token);
            let mut scores = (0..=position)
                .map(|key| {
                    let score = (0..indexer_heads)
                        .map(|head| {
                            let query = &queries[head * indexer_size..(head + 1) * indexer_size];
                            let product = query.iter().zip(&indexer_keys[key]).map(|(query, key)| query * key);
                            let product = product.sum::<f32>();
                            weights[head] / ((indexer_heads * indexer_size) as f32).sqrt() * product.max(0.0)
                        })
                        .sum::<f32>();
                    (key, score)
                })
                .collect::<Vec<_>>();
            scores.sort_by(|first, second| second.1.total_cmp(&first.1));
            let selected = scores.iter().take(configuration.indexer_top_k()).map(|(key, _)| *key).collect::<Vec<_>>();

            let query = matrix_vector(&element(&attention.query), token);
            let mut heads_output = Vec::new();
            for head in 0..heads {
                let query = &query[head * size..(head + 1) * size];
                let logits = selected
                    .iter()
                    .map(|&key| {
                        query.iter().zip(&keys[key]).map(|(query, key)| query * key).sum::<f32>() / (size as f32).sqrt()
                    })
                    .collect::<Vec<_>>();
                let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exponentials = logits.iter().map(|logit| (logit - maximum).exp()).collect::<Vec<_>>();
                let total = exponentials.iter().sum::<f32>();
                heads_output.extend((0..size).map(|index| {
                    selected
                        .iter()
                        .zip(&exponentials)
                        .map(|(&key, weight)| weight / total * values[key][index])
                        .sum::<f32>()
                }));
            }
            output.extend(matrix_vector(&element(&attention.output), &heads_output));
        }
        output
    }

    #[test]
    fn test_mistral_5_sparse_attention_forward() {
        let configuration = Mistral5Configuration::reduced();
        let attention = Mistral5SparseAttention::specification(&configuration, "layers.2.attention")
            .try_map_parameters(|parameter| random_array(&parameter, 0.0, 0.6, 11))
            .unwrap();
        let hidden = configuration.hidden_size();

        // Three tokens read all their keys densely, and six tokens read only the three keys that the indexer selects.
        // Forty tokens also exceed the test value of `SELECTION_BLOCK_SIZE`, so their selection is evaluated in blocks.
        for length in [3, 6, 40] {
            let tokens = (0..length)
                .map(|token| {
                    (0..hidden).map(|index| (((token * hidden + index) * 7 % 19) as f32 - 9.0) / 5.0).collect()
                })
                .collect::<Vec<Vec<f32>>>();
            let input = Array::vector(tokens.concat()).unwrap().reshape([1, length, hidden]).unwrap();
            let inputs = DecoderInputs::new(
                Array::matrix(1, length, vec![1i32; length]).unwrap(),
                Array::matrix(1, length, (0..length as i32).collect()).unwrap(),
                Array::matrix(1, length, vec![0i32; length]).unwrap(),
                Array::matrix(1, length, vec![true; length]).unwrap(),
            );
            let output = attention.forward(&configuration, 0, &input, &inputs, None).unwrap();
            assert_close(&output.elements::<f32>().unwrap(), &reference(&configuration, &attention, &tokens), 1e-4);
        }
    }

    #[test]
    fn test_mistral_5_sparse_queries_attend() {
        // Every key has its index as its value and indexer scores that increase with the index, so the output of a
        // query is the latest key that it can see.
        let array = |values: Vec<f32>, shape: &[usize]| Array::vector(values).unwrap().reshape(shape).unwrap();
        let matrix = |values: Vec<i32>| Array::matrix(1, values.len(), values).unwrap();
        let queries = |positions: Vec<i32>, segments: Option<Vec<i32>>| {
            let length = positions.len();
            Mistral5SparseQueries {
                vectors: array(vec![1.0; length], &[1, length, 1, 1]),
                indexer_queries: array(vec![1.0; length], &[1, length, 1, 1]),
                indexer_weights: array(vec![1.0; length], &[1, length, 1, 1]),
                positions: matrix(positions),
                segments: segments.map(matrix),
            }
        };
        let keys = |positions: Vec<i32>, segments: Option<Vec<i32>>| Mistral5SparseKeys {
            vectors: array(vec![1.0; 3], &[1, 3, 1]),
            values: array(vec![0.0, 1.0, 2.0], &[1, 3, 1]),
            indexer_keys: array(vec![1.0, 2.0, 3.0], &[1, 3, 1]),
            positions: matrix(positions),
            segments: segments.map(matrix),
        };

        // Packed queries see neither later keys nor the keys of other documents.
        let (positions, segments) = (vec![0, 1, 0], vec![0, 0, 1]);
        let packed = keys(positions.clone(), Some(segments.clone()));
        let output = queries(positions, Some(segments)).attend(&packed, 1, 1.0).unwrap();
        assert_eq!(output.elements::<f32>().unwrap(), [0.0, 1.0, 2.0]);

        // A cached query sees the slots up to its position.
        let output = queries(vec![1], None).attend(&keys(vec![0, 1, 2], None), 1, 1.0).unwrap();
        assert_eq!(output.elements::<f32>().unwrap(), [1.0]);
    }

    #[test]
    fn test_mistral_5_sparse_queries_attend_query_blocks() {
        // Two rows of 40 positions span three query blocks, the last one partial. The first row packs documents of 20
        // and 15 tokens followed by padding, so each document crosses a block boundary. The second row holds one
        // document of 37 tokens followed by padding.
        let (batch, length, hidden) = (2, 40, 8);
        let array = |shape: &[usize], seed: usize| {
            let count = shape.iter().product::<usize>();
            let values = (0..count).map(|index| (((index * 7 + seed) % 23) as f32 - 11.0) / 12.0).collect();
            Array::vector(values).unwrap().reshape(shape).unwrap()
        };
        let row = |documents: &[usize]| {
            let (mut positions, mut segments) = (Vec::new(), Vec::new());
            for (segment, &document) in documents.iter().enumerate() {
                positions.extend(0..document as i32);
                segments.extend(vec![segment as i32; document]);
            }
            positions.resize(length, -1);
            segments.resize(length, documents.len() as i32);
            (positions, segments)
        };
        let ((first_positions, first_segments), (second_positions, second_segments)) = (row(&[20, 15]), row(&[37]));
        let positions = Array::matrix(batch, length, [first_positions, second_positions].concat()).unwrap();
        let segments = Array::matrix(batch, length, [first_segments, second_segments].concat()).unwrap();

        // The upstream gain and the projections are differentiated. The indexer reads the same scaled input, so its
        // scores depend on the gain too.
        let parameters = (array(&[8, hidden], 1), array(&[4, hidden], 2), array(&[4, hidden], 3), array(&[hidden], 4));
        let indexer = (array(&[8, hidden], 5), array(&[4, hidden], 6), array(&[2, hidden], 7));
        let captures = (array(&[batch, length, hidden], 8), indexer, positions, segments);
        let evaluate = |blocked: bool| {
            let (output, pullback) = differentiate_at(parameters.clone())
                .with_captures(captures.clone())
                .vjp(|(query, key, value, gain), (input, indexer, positions, segments)| {
                    let (indexer_query, indexer_key, weights) = indexer;
                    let input = Mul::mul(&input, &gain.reshape([1, 1, hidden])?)?;
                    let project = |weights: &_| Einsum::einsum("bth,oh->bto", [&input, weights]);
                    let queries = Mistral5SparseQueries {
                        vectors: project(&query)?.reshape([batch, length, 2, 4])?,
                        indexer_queries: project(&indexer_query)?.reshape([batch, length, 2, 4])?,
                        indexer_weights: project(&weights)?.reshape([batch, length, 2, 1])?,
                        positions: positions.clone(),
                        segments: Some(segments.clone()),
                    };
                    let keys = Mistral5SparseKeys {
                        vectors: project(&key)?,
                        values: project(&value)?,
                        indexer_keys: project(&indexer_key)?,
                        positions,
                        segments: Some(segments),
                    };
                    if blocked {
                        Mistral5Loops::sparse_attention(queries, keys, 3, 0.5)
                    } else {
                        queries.attend(&keys, 3, 0.5)
                    }
                })
                .unwrap();
            let (query, key, value, gain) = pullback.apply_materialized(array(&[batch, length, 2, 4], 9)).unwrap();
            [output, query, key, value, gain]
        };

        // The output and the gradients of the blocked evaluation match those of a single block.
        for (blocked, direct) in evaluate(true).iter().zip(evaluate(false)) {
            assert_close(&blocked.elements::<f32>().unwrap(), &direct.elements::<f32>().unwrap(), 1e-5);
        }
    }
}
