//! Mistral 5 decoder, including its wide residual streams and untied output projection.
//!
//! Use [`Mistral5Configuration::bind`] to check a parameterized structure against a configuration. Training and
//! incremental evaluation use the same blocks. Only incremental calls carry a [`Mistral5Cache`].

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, Array, ArrayMemberType, ArrayOperations, DataType, GatherMode, Mul, Neg, Parameter, ParameterPath,
    ParameterPathSegment, Parameterized, ProgramError, Sub,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::layers::{rms_norm, scale, static_shape};
use crate::mistral::attention::Mistral5SparseAttention;
use crate::mistral::cache::Mistral5Cache;
use crate::mistral::configuration::{Mistral5Configuration, Mistral5FeedForwardKind, Mistral5MixerKind};
use crate::mistral::delta_product::Mistral5DeltaProduct;
use crate::mistral::experts::Mistral5Experts;
use crate::mistral::feed_forward::Mistral5FeedForward;
use crate::mistral::loops::Mistral5Loops;
use crate::parameters::{random_array, specification, validate_bound_parameters};
use crate::{DecoderInputs, DecoderOperations, Targets, scoring};

/// Physical Mistral 5 weights, with checkpoint names that follow the sublayer indices of the release.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Decoder<P: Parameter> {
    /// Token embedding table of shape `[vocabulary, hidden]`, which is used without scaling.
    embedding: P,

    /// Blocks in execution order.
    blocks: Vec<Mistral5Block<P>>,

    /// Final read of the residual streams, whose gain is the final normalization gain.
    readout: Mistral5Reader<P>,

    /// Output projection onto the vocabulary, of shape `[vocabulary, hidden]`, which is separate from the embedding
    /// table.
    unembedding: P,
}

/// Weights of one block, i.e., one mixer and an optional feed-forward branch, each with its own residual connection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Block<P: Parameter> {
    /// Residual connection of the mixer.
    mixer_connection: Mistral5Connection<P>,

    /// Sequence mixer.
    mixer: Mistral5Mixer<P>,

    /// Feed-forward branch, absent in blocks that have none.
    feed_forward: Option<Mistral5FeedForwardBranch<P>>,
}

/// Sequence mixer of a Mistral 5 block.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub enum Mistral5Mixer<P: Parameter> {
    /// Gated DeltaProduct mixer.
    DeltaProduct(Mistral5DeltaProduct<P>),

    /// Sparse attention mixer.
    SparseAttention(Mistral5SparseAttention<P>),
}

/// Feed-forward branch of a Mistral 5 block with its residual connection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub enum Mistral5FeedForwardBranch<P: Parameter> {
    /// Dense feed-forward network.
    Dense {
        /// Residual connection of the branch.
        connection: Mistral5Connection<P>,

        /// Feed-forward network.
        network: Mistral5FeedForward<P>,
    },

    /// Latent shortcut experts.
    Experts {
        /// Read of the residual streams before the mixer, which is the input of the routed experts.
        shortcut: Mistral5Reader<P>,

        /// Residual connection of the branch.
        connection: Mistral5Connection<P>,

        /// Routed and shared experts.
        experts: Mistral5Experts<P>,
    },
}

/// Learned read of the residual streams. For streams `X_k` and read logits `r_k`, the read is
/// `rms_norm(∑ₖ sigmoid(r_k) · X_k) · gain`, computed in `F32` and rounded to the compute type.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Reader<P: Parameter> {
    /// Normalization gain of shape `[hidden]`.
    norm: P,

    /// Read logit of every residual stream, of shape `[streams]`.
    read: P,
}

/// Residual connection of a mixer or feed-forward branch. It reads the branch input with its [`Mistral5Reader`] and
/// writes the branch output `U` back to every stream as `X_k ← X_k · (1 − f · sigmoid(−q_k)) + 2 · sigmoid(w_k) · U`,
/// where `f` is the maximum forget fraction of the configuration, `q_k` the retention logits and `w_k` the write
/// logits. The write is computed in `F32` and rounded to the compute type.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Connection<P: Parameter> {
    /// Read of the branch input.
    reader: Mistral5Reader<P>,

    /// Write logit of every residual stream, of shape `[streams]`.
    write: P,

    /// Retention logit of every residual stream, of shape `[streams]`.
    retention: P,
}

/// Array operations used by the Mistral 5 decoder, i.e., the [`DecoderOperations`] and the structured loops of its
/// mixers, which are the DeltaProduct recurrence over the sequence axis and the sparse attention over blocks of
/// queries. Implemented automatically for Ryft's eager arrays and their tracing and differentiation contexts. Generic
/// Mistral 5 code uses this bound in place of [`DecoderOperations`], together with `V::Type: ArrayMemberType`.
pub trait Mistral5Operations: DecoderOperations + Mistral5Loops {}

impl<V: DecoderOperations + Mistral5Loops> Mistral5Operations for V {}

impl Mistral5Decoder<ArraySpecification> {
    /// Returns the names and shapes of the decoder's `F32` master parameters. The routed experts of a block are stacked
    /// along a leading expert axis.
    pub fn specification(configuration: &Mistral5Configuration) -> Self {
        let hidden = configuration.hidden_size();
        let vocabulary = configuration.vocabulary_size();
        let streams = configuration.residual_count();
        Self {
            embedding: specification("tok_embeddings", "weight", &[vocabulary, hidden]),
            blocks: (0..configuration.block_count())
                .map(|block| Mistral5Block::specification(configuration, block))
                .collect(),
            readout: Mistral5Reader {
                norm: specification("norm", "weight", &[hidden]),
                read: specification("wide_residual_readout", "read_logit", &[streams]),
            },
            unembedding: specification("output", "weight", &[vocabulary, hidden]),
        }
    }
}

impl Mistral5Decoder<Array> {
    /// Generates deterministic `F32` parameters for testing and experiments. Vectors start at one, which gives every
    /// stream the same read, write and retention gains. Matrices use independent uniform streams keyed by checkpoint
    /// name and `seed`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a parameter cannot be materialized on the host.
    pub fn random(configuration: &Mistral5Configuration, seed: u64) -> Result<Self, ProgramError> {
        Mistral5Decoder::specification(configuration).try_map_parameters(|parameter| {
            let shape = parameter.r#type().static_dimensions().unwrap();
            if shape.len() == 1 {
                Array::from_elements(parameter.r#type().clone(), &vec![1f32; shape[0]])
            } else {
                random_array(&parameter, 0.0, (3.0 / *shape.last().unwrap() as f32).sqrt(), seed)
            }
        })
    }
}

/// A configuration bound to compatible weights. The binding borrows arrays or tracers without copying parameters. Use
/// [`Self::logits`] or [`Self::loss`] for full sequences and [`Self::extend`] for a prompt chunk or a decode step.
pub struct Mistral5Model<'o, V: Parameter> {
    /// Configuration that the decoder was checked against.
    configuration: &'o Mistral5Configuration,

    /// Borrowed decoder weights.
    decoder: &'o Mistral5Decoder<V>,
}

impl Mistral5Configuration {
    /// Returns whether a decoder parameter participates in gradient updates. The router biases are selection metadata
    /// and the indexer weights receive no gradient from the language modeling loss, because the key and expert
    /// selections have none. Exclude them from optimizer updates, including decoupled weight decay. The release trains
    /// both with rules of its own, which this crate does not reproduce.
    pub fn is_trainable_parameter(path: &ParameterPath) -> bool {
        !path.segments().any(|segment| {
            matches!(segment, ParameterPathSegment::Field(name) if matches!(name.as_ref(), "router_bias" | "indexer"))
        })
    }

    /// Binds a decoder to this configuration for training or inference.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible parameters. Each parameter must have the specified shape and hold
    /// `F32` or `BF16` values. Sharding remains a property of the supplied arrays.
    pub fn bind<'o, V: ArrayOperations>(
        &'o self,
        decoder: &'o Mistral5Decoder<V>,
    ) -> Result<Mistral5Model<'o, V>, ProgramError>
    where
        V::Type: ArrayMemberType,
    {
        validate_bound_parameters("Mistral 5", &Mistral5Decoder::specification(self), decoder)?;
        Ok(Mistral5Model { configuration: self, decoder })
    }
}

impl<V: Mistral5Operations> Mistral5Model<'_, V>
where
    V::Type: ArrayMemberType,
{
    /// Returns final normalized states of shape `[batch, sequence, hidden]` in the compute type. Padding positions
    /// return zeros.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for malformed [documents](DecoderInputs::validate_documents) or a sequence exceeding
    /// the context length.
    pub fn hidden_states(&self, inputs: &DecoderInputs<V>) -> Result<V, ProgramError> {
        Ok(self.forward(inputs, None)?.0)
    }

    /// Projects normalized states through the output projection, computing the logits in `F32` without a soft cap.
    pub fn project(&self, hidden: &V) -> Result<V, ProgramError> {
        let vocabulary = self.configuration.vocabulary_size();
        scoring::logits(hidden, &self.decoder.unembedding, vocabulary, DataType::F32, None)
    }

    /// Computes next-token logits of shape `[batch, sequence, vocabulary]` over packed documents.
    pub fn logits(&self, inputs: &DecoderInputs<V>) -> Result<V, ProgramError> {
        self.project(&self.hidden_states(inputs)?)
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

    /// Computes the log probability of each label from normalized hidden states. The `i32` labels have the leading
    /// dimensions of `hidden`. Each tile covers up to `tile_size` classes.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty tile, incompatible shapes or labels outside the vocabulary.
    pub fn score(&self, hidden: &V, labels: &V, tile_size: usize) -> Result<V, ProgramError> {
        let vocabulary = self.configuration.vocabulary_size();
        scoring::scores(hidden, &self.decoder.unembedding, labels, vocabulary, DataType::F32, None, tile_size)
    }

    /// Extends each document by a chunk. Returns only the normalized states selected by flattened `i32` row indices in
    /// `rows` and a replacement cache. An empty selection skips all vocabulary projections. Pass the selected states to
    /// [`Self::project`] or [`Self::score`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an incompatible cache, invalid selection or non-contiguous extension. Each row
    /// has one document. Its valid prefix starts at its cached length and must fit within capacity.
    pub fn extend(
        &self,
        inputs: &DecoderInputs<V>,
        cache: &Mistral5Cache<V>,
        rows: &V,
    ) -> Result<(V, Mistral5Cache<V>), ProgramError> {
        let (hidden, next) = self.forward(inputs, Some(cache))?;
        Ok((scoring::select_rows(&hidden, rows)?, next.unwrap()))
    }

    /// Runs all blocks over `inputs`, continuing the documents of `cache` when it is present.
    fn forward(
        &self,
        inputs: &DecoderInputs<V>,
        cache: Option<&Mistral5Cache<V>>,
    ) -> Result<(V, Option<Mistral5Cache<V>>), ProgramError> {
        let configuration = self.configuration;
        let (batch, length) = match cache {
            None => inputs.validate_documents(configuration.vocabulary_size())?,
            Some(_) => inputs.validate(configuration.vocabulary_size())?,
        };
        if length > configuration.maximum_sequence_length() {
            return Err(ProgramError::InvalidArgument {
                message: "Mistral 5 input exceeds the configured context".to_string(),
            });
        }

        let embedding = self
            .decoder
            .embedding
            .gather_axis(inputs.tokens(), 0, GatherMode::Clip)?
            .convert_element_type(configuration.compute_type())?;
        let mut streams = vec![embedding; configuration.residual_count()];

        let mut next = cache.map(|cache| cache.advance(configuration, inputs, batch, length)).transpose()?;
        let counts = match (cache, &next) {
            (Some(cache), Some(next)) => Some(Sub::sub(next.lengths(), cache.lengths())?),
            _ => None,
        };
        let (mut attention, mut delta_product) = (0, 0);
        for (block, weights) in self.decoder.blocks.iter().enumerate() {
            let index = match &weights.mixer {
                Mistral5Mixer::DeltaProduct(_) => &mut delta_product,
                Mistral5Mixer::SparseAttention(_) => &mut attention,
            };
            let caches =
                cache.zip(next.as_mut()).zip(counts.as_ref()).map(|((cache, next), counts)| (cache, next, counts));
            weights.forward(configuration, block, *index, &mut streams, inputs, caches)?;
            *index += 1;
        }

        let output = self.decoder.readout.read(configuration, &streams)?;
        let valid = inputs.valid().reshape([batch, length, 1])?.broadcast_to(static_shape(&output)?)?;
        Ok((valid.select(&output, &output.zero_like()?)?, next))
    }
}

impl Mistral5Block<ArraySpecification> {
    /// Returns the specification of `block`.
    fn specification(configuration: &Mistral5Configuration, block: usize) -> Self {
        let hidden = configuration.hidden_size();
        let streams = configuration.residual_count();
        let prefix = format!("layers.{}", configuration.sublayer(block));
        let mixer = format!("{prefix}.attention");
        let mixer = match configuration.mixer_kind(block) {
            Mistral5MixerKind::DeltaProduct => {
                Mistral5Mixer::DeltaProduct(Mistral5DeltaProduct::specification(configuration, &mixer))
            }
            Mistral5MixerKind::SparseAttention => {
                Mistral5Mixer::SparseAttention(Mistral5SparseAttention::specification(configuration, &mixer))
            }
        };

        let feed_forward = configuration.feed_forward_kind(block).zip(configuration.feed_forward_sublayer(block));
        let feed_forward = feed_forward.map(|(kind, sublayer)| {
            let feed_forward = format!("layers.{sublayer}");
            let connection = Mistral5Connection::specification(configuration, &feed_forward, "ffn");
            match kind {
                Mistral5FeedForwardKind::Dense => Mistral5FeedForwardBranch::Dense {
                    connection,
                    network: Mistral5FeedForward::specification(
                        configuration,
                        &format!("{feed_forward}.ffn.ffn"),
                        configuration.feed_forward_size(),
                    ),
                },
                Mistral5FeedForwardKind::Experts => Mistral5FeedForwardBranch::Experts {
                    shortcut: Mistral5Reader {
                        norm: specification(&prefix, "shortcut_moe_pre_norm.weight", &[hidden]),
                        read: specification(&prefix, "shortcut_moe_reader.read_logit", &[streams]),
                    },
                    connection,
                    experts: Mistral5Experts::specification(configuration, &feed_forward),
                },
            }
        });
        Self {
            mixer_connection: Mistral5Connection::specification(configuration, &prefix, "attention"),
            mixer,
            feed_forward,
        }
    }
}

impl<V: Mistral5Operations> Mistral5Block<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies the mixer and the feed-forward branch of this block to the residual `streams`.
    ///
    /// # Parameters
    ///
    ///   - `configuration`: Configuration of the decoder.
    ///   - `block`: Index of this block.
    ///   - `index`: Index of this block among the blocks with the same mixer, which identifies its cached state.
    ///   - `streams`: Residual streams of shape `[batch, sequence, hidden]` in the compute type, updated in place.
    ///   - `inputs`: Inputs of the decoder.
    ///   - `caches`: Cache before and after [`Mistral5Cache::advance`] in an incremental call, with the `i32` numbers
    ///     of valid positions of shape `[batch, 1]`.
    fn forward(
        &self,
        configuration: &Mistral5Configuration,
        block: usize,
        index: usize,
        streams: &mut [V],
        inputs: &DecoderInputs<V>,
        caches: Option<(&Mistral5Cache<V>, &mut Mistral5Cache<V>, &V)>,
    ) -> Result<(), ProgramError> {
        let input = self.mixer_connection.reader.read(configuration, streams)?;

        // The routed experts read the streams before the mixer writes to them.
        let shortcut = match &self.feed_forward {
            Some(Mistral5FeedForwardBranch::Experts { shortcut, .. }) => Some(shortcut.read(configuration, streams)?),
            Some(Mistral5FeedForwardBranch::Dense { .. }) | None => None,
        };
        let update = match &self.mixer {
            Mistral5Mixer::DeltaProduct(mixer) => {
                let state = caches.map(|(_, next, counts)| (next.state_mut(index), counts));
                mixer.forward(configuration, &input, inputs.positions(), inputs.valid(), state)?
            }
            Mistral5Mixer::SparseAttention(mixer) => {
                let caches = caches.map(|(previous, next, _)| (previous, next));
                mixer.forward(configuration, index, &input, inputs, caches)?
            }
        };
        self.mixer_connection.write(configuration, streams, &update)?;

        match (&self.feed_forward, shortcut) {
            (Some(Mistral5FeedForwardBranch::Dense { connection, network }), _) => {
                let input = connection.reader.read(configuration, streams)?;
                connection.write(configuration, streams, &network.forward(configuration, &input)?)
            }
            (Some(Mistral5FeedForwardBranch::Experts { connection, experts, .. }), Some(shortcut)) => {
                let input = connection.reader.read(configuration, streams)?;
                let update = experts.forward(configuration, block, &shortcut, &input, inputs.valid())?;
                connection.write(configuration, streams, &update)
            }
            (Some(Mistral5FeedForwardBranch::Experts { .. }), None) => unreachable!("the shortcut is read above"),
            (None, _) => Ok(()),
        }
    }
}

impl<V: ArrayOperations> Mistral5Reader<V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the read of `streams`, each of shape `[batch, sequence, hidden]`, in the compute type.
    fn read(&self, configuration: &Mistral5Configuration, streams: &[V]) -> Result<V, ProgramError> {
        let gains = self.read.convert_element_type(DataType::F32)?.logistic()?;
        let mut sum: Option<V> = None;
        for (stream, gain) in streams.iter().zip(stream_gains(&gains, streams.len())?) {
            let term = Mul::mul(&stream.convert_element_type(DataType::F32)?, &gain)?;
            sum = Some(match sum {
                Some(sum) => Add::add(&sum, &term)?,
                None => term,
            });
        }
        rms_norm(&sum.unwrap(), Some(&self.norm), configuration.normalization_epsilon())?
            .convert_element_type(configuration.compute_type())
    }
}

impl Mistral5Connection<ArraySpecification> {
    /// Returns the specification of the connection of the branch `name` (i.e., `attention` or `ffn`) whose arrays are
    /// named with the prefix `prefix`.
    fn specification(configuration: &Mistral5Configuration, prefix: &str, name: &str) -> Self {
        let streams = configuration.residual_count();
        let connection = format!("{prefix}.{name}_connection");
        Self {
            reader: Mistral5Reader {
                norm: specification(prefix, &format!("{name}_norm.weight"), &[configuration.hidden_size()]),
                read: specification(&connection, "reader.read_logit", &[streams]),
            },
            write: specification(&connection, "writer.write_logit", &[streams]),
            retention: specification(&connection, "writer.discount.retention_logit", &[streams]),
        }
    }
}

impl<V: ArrayOperations> Mistral5Connection<V>
where
    V::Type: ArrayMemberType,
{
    /// Writes the branch output `update` of shape `[batch, sequence, hidden]` to every stream of `streams`.
    fn write(&self, configuration: &Mistral5Configuration, streams: &mut [V], update: &V) -> Result<(), ProgramError> {
        let count = streams.len();
        let writes = scale(&self.write.convert_element_type(DataType::F32)?.logistic()?, 2.0)?;
        let forgets = Neg::neg(&self.retention.convert_element_type(DataType::F32)?)?.logistic()?;
        let retentions = Sub::sub(&forgets.one_like()?, &scale(&forgets, configuration.maximum_forget())?)?;
        let update = update.convert_element_type(DataType::F32)?;
        let gains = stream_gains(&writes, count)?.into_iter().zip(stream_gains(&retentions, count)?);
        for (stream, (write, retention)) in streams.iter_mut().zip(gains) {
            let retained = Mul::mul(&stream.convert_element_type(DataType::F32)?, &retention)?;
            *stream =
                Add::add(&retained, &Mul::mul(&update, &write)?)?.convert_element_type(configuration.compute_type())?;
        }
        Ok(())
    }
}

/// Splits the `F32` per-stream factors of shape `[streams]` into `count` arrays of shape `[1, 1, 1]`, which broadcast
/// against the streams.
fn stream_gains<V: ArrayOperations>(factors: &V, count: usize) -> Result<Vec<V>, ProgramError>
where
    V::Type: ArrayMemberType,
{
    (0..count).map(|stream| factors.slice_axis(0, stream, stream + 1, 1)?.reshape([1, 1, 1])).collect()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{AssertionError, ConvertElementType, Reshape, Typed, differentiate_at};

    use crate::mistral::tests::{matrix_vector, sigmoid};
    use crate::tests::assert_close;

    use super::*;

    /// Returns a decoder with pseudo-random parameters for `configuration`.
    fn test_decoder(configuration: &Mistral5Configuration) -> Mistral5Decoder<Array> {
        Mistral5Decoder::random(configuration, 7).unwrap()
    }

    /// Returns inputs for one row that consists of the provided documents followed by `padding` padding positions.
    fn test_inputs(documents: &[&[i32]], padding: usize) -> DecoderInputs<Array> {
        let (mut tokens, mut positions, mut segments, mut valid) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (segment, document) in documents.iter().enumerate() {
            for (position, &token) in document.iter().enumerate() {
                tokens.push(token);
                positions.push(position as i32);
                segments.push(segment as i32);
                valid.push(true);
            }
        }

        let length = tokens.len() + padding;
        tokens.resize(length, 0);
        positions.resize(length, 0);
        segments.resize(length, documents.len() as i32);
        valid.resize(length, false);

        DecoderInputs::new(
            Array::matrix(1, length, tokens).unwrap(),
            Array::matrix(1, length, positions).unwrap(),
            Array::matrix(1, length, segments).unwrap(),
            Array::matrix(1, length, valid).unwrap(),
        )
    }

    /// Returns one chunk of a batch of rows, each holding the `tokens` of its row from its `start` position, padded to
    /// `length` positions.
    fn chunk(rows: &[(&[i32], usize)], length: usize) -> DecoderInputs<Array> {
        let (mut tokens, mut positions, mut valid) = (Vec::new(), Vec::new(), Vec::new());
        for (row, start) in rows {
            for index in 0..length {
                tokens.push(row.get(index).copied().unwrap_or(0));
                positions.push((start + index) as i32);
                valid.push(index < row.len());
            }
        }
        let batch = rows.len();
        DecoderInputs::new(
            Array::matrix(batch, length, tokens).unwrap(),
            Array::matrix(batch, length, positions).unwrap(),
            Array::matrix(batch, length, vec![0i32; batch * length]).unwrap(),
            Array::matrix(batch, length, valid).unwrap(),
        )
    }

    /// Returns the log softmax of every row of `logits`, which holds rows of `vocabulary` values.
    fn log_softmax(logits: &[f32], vocabulary: usize) -> Vec<f32> {
        logits
            .chunks(vocabulary)
            .flat_map(|row| {
                let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let total = row.iter().map(|value| (value - maximum).exp()).sum::<f32>().ln() + maximum;
                row.iter().map(move |value| value - total)
            })
            .collect()
    }

    /// Checks that extending empty caches chunk by chunk reproduces the hidden states of the full documents.
    fn check_extend(configuration: &Mistral5Configuration, tolerance: f32) {
        let decoder = test_decoder(configuration);
        let model = configuration.bind(&decoder).unwrap();
        let hidden = configuration.hidden_size();
        let documents: [&[i32]; 2] = [&[3, 5, 7, 9, 11, 13, 2], &[4, 6, 8, 10, 12]];
        let expected = documents.map(|document| {
            let states = model.hidden_states(&test_inputs(&[document], 0)).unwrap();
            states.convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap()
        });

        // Chunks of three, three and one tokens cross the indexer top-k, and the second row ends with padding.
        let mut cache = Mistral5Cache::zeros(configuration, 2, 8).unwrap();
        let mut actual = [Vec::new(), Vec::new()];
        for (start, length) in [(0, 3), (3, 3), (6, 1)] {
            let rows =
                documents.map(|document| &document[start.min(document.len())..(start + length).min(document.len())]);
            let inputs = chunk(&[(rows[0], start), (rows[1], start)], length);
            let selection = (0..2)
                .flat_map(|row| (0..rows[row].len()).map(move |index| (row * length + index) as i32))
                .collect::<Vec<_>>();
            let (states, next) = model.extend(&inputs, &cache, &Array::vector(selection).unwrap()).unwrap();
            let states = states.convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap();
            let (first, second) = states.split_at(rows[0].len() * hidden);
            actual[0].extend_from_slice(first);
            actual[1].extend_from_slice(second);
            cache = next;
        }
        assert_eq!(cache.lengths(), &Array::matrix(2, 1, vec![7i32, 5]).unwrap());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_close(actual, expected, tolerance);
        }
    }

    /// Checks that the loss gradient with respect to the first element of the parameter `name` is above `1e-2` and
    /// agrees with a central difference within 2%, that every gradient is finite, and that the indexer and the router
    /// biases receive no gradient.
    fn check_loss_gradient(
        configuration: &Mistral5Configuration,
        inputs: &DecoderInputs<Array>,
        targets: &Targets<Array>,
        name: &str,
    ) {
        let decoder = test_decoder(configuration);
        let (value, gradients) = differentiate_at(decoder.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|decoder, (inputs, targets)| configuration.bind(&decoder)?.loss(&inputs, &targets))
            .unwrap();
        assert_eq!(value, configuration.bind(&decoder).unwrap().loss(inputs, targets).unwrap());
        let names = Mistral5Decoder::specification(configuration)
            .parameters()
            .map(|parameter| parameter.name().to_string())
            .collect::<Vec<_>>();
        let index = names.iter().position(|parameter| parameter == name).unwrap();
        let gradient = gradients.parameters().nth(index).unwrap().elements::<f32>().unwrap()[0];
        let perturbed = |delta: f32| {
            let mut position = 0;
            let decoder = decoder
                .clone()
                .try_map_parameters(|parameter| {
                    position += 1;
                    let mut elements = parameter.elements::<f32>()?;
                    if position - 1 == index {
                        elements[0] += delta;
                    }
                    Array::from_elements(parameter.r#type().as_ref().clone(), &elements)
                })
                .unwrap();
            configuration.bind(&decoder).unwrap().loss(inputs, targets).unwrap().elements::<f32>().unwrap()[0]
        };
        // Larger steps change the selected keys and experts, and `F32` rounding perturbs this difference by about
        // `1e-3`, so the gradient must be well above that.
        let difference = (perturbed(1e-3) - perturbed(-1e-3)) / 2e-3;
        assert!(gradient.abs() > 1e-2, "{name} has a gradient of only {gradient}");
        assert_close(&[gradient], &[difference], 0.02 * gradient.abs());
        for (name, gradient) in names.iter().zip(gradients.parameters()) {
            let elements = gradient.elements::<f32>().unwrap();
            assert!(elements.iter().all(|value| value.is_finite()));
            if name.contains(".indexer.") || name.ends_with("router_biases") {
                assert!(elements.iter().all(|value| *value == 0.0), "{name} has a gradient");
            }
        }
    }

    #[test]
    fn test_mistral_5_decoder_specification() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::specification(&configuration);
        let names = decoder.parameters().map(|parameter| parameter.name().to_string()).collect::<Vec<_>>();
        assert_eq!(names[0], "tok_embeddings.weight");
        assert_eq!(names[1], "layers.0.attention_norm.weight");
        assert_eq!(names[2], "layers.0.attention_connection.reader.read_logit");
        assert_eq!(names.last().unwrap(), "output.weight");
        assert!(names.contains(&"layers.1.ffn_norm.weight".to_string()));
        assert!(names.contains(&"layers.1.ffn.ffn.w1.weight".to_string()));
        assert!(names.contains(&"layers.2.attention.indexer.wq_b.weight".to_string()));
        assert!(names.contains(&"layers.2.ffn_connection.writer.discount.retention_logit".to_string()));
        assert!(names.contains(&"layers.2.experts.w1.weight".to_string()));
        assert!(names.contains(&"layers.4.attention.decay.A_log".to_string()));

        // Four arrays per connection, 13 per DeltaProduct mixer, 11 per sparse attention mixer, two per dense network,
        // two per shortcut read and nine per expert branch.
        assert_eq!(names.len(), 4 + 7 * 4 + 3 * 13 + 11 + 2 + 2 * 2 + 2 * 9);
    }

    #[test]
    fn test_mistral_5_decoder_random() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::random(&configuration, 3).unwrap();
        assert_eq!(decoder, Mistral5Decoder::random(&configuration, 3).unwrap());
        assert_eq!(decoder.readout.read.elements::<f32>().unwrap(), [1.0; 3]);
        assert_ne!(decoder.embedding, Mistral5Decoder::random(&configuration, 4).unwrap().embedding);
    }

    #[test]
    fn test_mistral_5_configuration_is_trainable_parameter() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::specification(&configuration);
        let frozen = decoder
            .parameter_paths()
            .zip(decoder.parameters())
            .filter(|(path, _)| !Mistral5Configuration::is_trainable_parameter(path))
            .map(|(_, parameter)| parameter.name().to_string())
            .collect::<Vec<_>>();
        assert_eq!(frozen.len(), 7 + 2);
        assert!(frozen.iter().all(|name| name.contains(".indexer.") || name.ends_with("router_biases")));
    }

    #[test]
    fn test_mistral_5_configuration_bind() {
        let configuration = Mistral5Configuration::reduced();
        let mut decoder = test_decoder(&configuration);
        assert!(configuration.bind(&decoder).is_ok());

        // The shape and element type checks are covered by the tests of `validate_bound_parameters`.
        decoder.blocks.pop();
        assert!(matches!(
            configuration.bind(&decoder),
            Err(ProgramError::InvalidArgument { message })
                if message == "Mistral 5 weights do not match the configured structure",
        ));
    }

    #[test]
    fn test_mistral_5_model_hidden_states() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let hidden = configuration.hidden_size();
        let (first, second): (&[i32], &[i32]) = (&[3, 5, 7, 9, 11], &[4, 6, 8, 10]);

        // Packed documents are independent of each other, and padding returns zeros.
        let packed = model.hidden_states(&test_inputs(&[first, second], 2)).unwrap().elements::<f32>().unwrap();
        let alone = model.hidden_states(&test_inputs(&[second], 0)).unwrap().elements::<f32>().unwrap();
        assert_close(&packed[5 * hidden..9 * hidden], &alone, 1e-5);
        assert_eq!(&packed[9 * hidden..], vec![0f32; 2 * hidden]);
        assert!(packed.iter().all(|value| value.is_finite()));

        let inputs = test_inputs(&[&[3, 40]], 0);
        assert!(matches!(
            model.hidden_states(&inputs).unwrap_err().downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "token identifier outside the vocabulary",
        ));
        let inputs = test_inputs(&[&[3; 65]], 0);
        assert!(matches!(
            model.hidden_states(&inputs),
            Err(ProgramError::InvalidArgument { message })
                if message == "Mistral 5 input exceeds the configured context",
        ));
    }

    #[test]
    fn test_mistral_5_model_project() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let hidden = Array::matrix(1, 16, (0..16).map(|index| index as f32 / 8.0 - 1.0).collect()).unwrap();
        let expected =
            matrix_vector(&decoder.unembedding.elements::<f32>().unwrap(), &hidden.elements::<f32>().unwrap());
        assert_close(&model.project(&hidden).unwrap().elements::<f32>().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn test_mistral_5_model_logits() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[3, 5, 7, 9]], 1);
        let expected = model.project(&model.hidden_states(&inputs).unwrap()).unwrap();
        let logits = model.logits(&inputs).unwrap();
        assert_eq!(static_shape(&logits).unwrap(), [1, 5, 32]);
        assert_eq!(logits, expected);
    }

    #[test]
    fn test_mistral_5_model_loss() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let inputs = test_inputs(&[&[3, 5, 7, 9]], 1);
        let labels = Array::matrix(1, 5, vec![5i32, 7, 9, 2, -100]).unwrap();
        let weights = Array::matrix(1, 5, vec![0f32, 1.0, 2.0, 0.5, 0.0]).unwrap();
        let targets = Targets::new(labels, weights);
        let loss = model.loss(&inputs, &targets).unwrap();

        let probabilities = log_softmax(&model.logits(&inputs).unwrap().elements::<f32>().unwrap(), 32);
        let expected =
            -(probabilities[32 + 7] + 2.0 * probabilities[2 * 32 + 9] + 0.5 * probabilities[3 * 32 + 2]) / 3.5;
        assert_close(&loss.elements::<f32>().unwrap(), &[expected], 1e-5);

        // The DeltaProduct keys reach the loss only through the recurrence.
        check_loss_gradient(&configuration, &inputs, &targets, "layers.0.attention.wk.weight");
    }

    #[test]
    fn test_mistral_5_model_loss_query_blocks() {
        // Two packed documents of 20 and 15 tokens and five padding positions span three query blocks of the sparse
        // attention, so its gradient passes through the blocked selection of the indexer top-k keys.
        let configuration = Mistral5Configuration::reduced();
        let tokens = (0..35).map(|index| index * 7 % 29 + 2).collect::<Vec<i32>>();
        let inputs = test_inputs(&[&tokens[..20], &tokens[20..]], 5);
        let mut labels = tokens[1..].to_vec();
        labels[19] = -100;
        labels.extend([-100; 6]);
        let weights = labels.iter().map(|&label| if label < 0 { 0f32 } else { 1.0 }).collect();
        let targets = Targets::new(Array::matrix(1, 40, labels).unwrap(), Array::matrix(1, 40, weights).unwrap());
        check_loss_gradient(&configuration, &inputs, &targets, "layers.2.attention.wv.weight");
    }

    #[test]
    fn test_mistral_5_model_score() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let hidden = model.hidden_states(&test_inputs(&[&[3, 5, 7]], 0)).unwrap();
        let labels = Array::matrix(1, 3, vec![5i32, 31, 0]).unwrap();
        let probabilities = log_softmax(&model.project(&hidden).unwrap().elements::<f32>().unwrap(), 32);
        let expected = [probabilities[5], probabilities[32 + 31], probabilities[64]];
        for tile_size in [5, 32] {
            let scores = model.score(&hidden, &labels, tile_size).unwrap();
            assert_close(&scores.elements::<f32>().unwrap(), &expected, 1e-5);
        }
    }

    #[test]
    fn test_mistral_5_model_extend() {
        // On the host the chunks reproduce the full documents exactly, and the tolerances only absorb a reordered
        // accumulation.
        check_extend(&Mistral5Configuration::reduced(), 1e-5);
        check_extend(&Mistral5Configuration::reduced().with_compute_type(DataType::BF16).unwrap(), 2e-2);

        let configuration = Mistral5Configuration::reduced();
        let decoder = test_decoder(&configuration);
        let model = configuration.bind(&decoder).unwrap();
        let cache = Mistral5Cache::zeros(&configuration, 1, 4).unwrap();

        // An empty selection returns no states and still advances the cache.
        let inputs = chunk(&[(&[3, 5][..], 0)], 2);
        let (states, next) = model.extend(&inputs, &cache, &Array::vector(Vec::<i32>::new()).unwrap()).unwrap();
        assert_eq!(static_shape(&states).unwrap(), [0, 16]);
        assert_eq!(next.lengths(), &Array::matrix(1, 1, vec![2i32]).unwrap());

        let rows = Array::vector(vec![0i32]).unwrap();
        let error = model.extend(&chunk(&[(&[3, 5, 7, 9, 11][..], 0)], 5), &cache, &rows).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. }) if message == "key and value cache capacity exceeded",
        ));
        let error = model.extend(&chunk(&[(&[3][..], 1)], 1), &cache, &rows).unwrap_err();
        assert!(matches!(
            error.downcast_custom::<AssertionError>(),
            Some(AssertionError::Failed { message, .. })
                if message == "key and value cache expects one contiguous document per row at the current length",
        ));
        let other = Mistral5Cache::zeros(&configuration, 2, 4).unwrap();
        assert!(matches!(
            model.extend(&inputs, &other, &rows),
            Err(ProgramError::InvalidArgument { message })
                if message == "key and value cache does not match the configuration and input batch",
        ));
    }

    #[test]
    fn test_mistral_5_reader_read() {
        let configuration = Mistral5Configuration::reduced();
        let reader = Mistral5Reader {
            norm: Array::vector((0..16).map(|index| 0.5 + index as f32 / 16.0).collect()).unwrap(),
            read: Array::vector(vec![0f32, 1.0, -2.0]).unwrap(),
        };
        let values = |offset: f32| (0..16).map(|index| index as f32 / 4.0 - offset).collect::<Vec<_>>();
        let streams = [values(1.0), values(2.0), values(-1.0)];
        let arrays = streams.clone().map(|stream| Array::vector(stream).unwrap().reshape([1, 1, 16]).unwrap());
        let output = reader.read(&configuration, &arrays).unwrap();

        let gains = [sigmoid(0.0), sigmoid(1.0), sigmoid(-2.0)];
        let mixture = (0..16)
            .map(|index| (0..3).map(|stream| gains[stream] * streams[stream][index]).sum())
            .collect::<Vec<f32>>();
        let mean = mixture.iter().map(|value| value * value).sum::<f32>() / 16.0;
        let expected = mixture
            .iter()
            .enumerate()
            .map(|(index, value)| value / (mean + 1e-5).sqrt() * (0.5 + index as f32 / 16.0))
            .collect::<Vec<_>>();
        assert_close(&output.elements::<f32>().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn test_mistral_5_connection_write() {
        let configuration = Mistral5Configuration::reduced();
        let connection = Mistral5Connection {
            reader: Mistral5Reader {
                norm: Array::vector(vec![1f32; 2]).unwrap(),
                read: Array::vector(vec![0f32; 2]).unwrap(),
            },
            write: Array::vector(vec![0f32, 2.0]).unwrap(),
            retention: Array::vector(vec![-1f32, 3.0]).unwrap(),
        };
        let mut streams = [
            Array::vector(vec![1f32, -2.0]).unwrap().reshape([1, 1, 2]).unwrap(),
            Array::vector(vec![0.5f32, 4.0]).unwrap().reshape([1, 1, 2]).unwrap(),
        ];
        let update = Array::vector(vec![3f32, -1.0]).unwrap().reshape([1, 1, 2]).unwrap();
        connection.write(&configuration, &mut streams, &update).unwrap();

        let retained = |logit: f32| 1.0 - 0.1 * sigmoid(-logit);
        let expected: [[f32; 2]; 2] = [
            [1.0 * retained(-1.0) + 2.0 * sigmoid(0.0) * 3.0, -2.0 * retained(-1.0) - 2.0 * sigmoid(0.0)],
            [0.5 * retained(3.0) + 2.0 * sigmoid(2.0) * 3.0, 4.0 * retained(3.0) - 2.0 * sigmoid(2.0)],
        ];
        for (stream, expected) in streams.iter().zip(expected) {
            assert_close(&stream.elements::<f32>().unwrap(), &expected, 1e-6);
            assert_eq!(stream.r#type().as_array_type().unwrap().data_type(), DataType::F32);
        }
    }
}
