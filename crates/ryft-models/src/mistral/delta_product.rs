//! Gated DeltaProduct mixers of Mistral 5, i.e., linear attention whose state is updated by several gated Householder
//! steps per token.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, And, ArrayMemberType, ArrayOperations, DataType, GatherDimensionNumbers, GatherOptions, Mul, Neg, Parameter,
    ProgramError, ReductionKind, Sub,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::layers::{project, rms_norm, scale, silu, static_shape};
use crate::mistral::configuration::Mistral5Configuration;
use crate::mistral::decoder::Mistral5Operations;
use crate::parameters::specification;

/// Stabilizer of the L2 normalization of the DeltaProduct queries and keys.
const L2_EPSILON: f64 = 1e-6;

/// Gated DeltaProduct mixer of one Mistral 5 block.
///
/// The mixer projects its input to queries, keys and values, applies a causal depthwise convolution of the configured
/// width followed by the sigmoid linear unit to their concatenation, and splits the result into heads. Every token has
/// one query and, for each of the Householder steps, one key, one value and one rate per head. The queries and keys are
/// normalized to unit L2 length. Every head keeps an `F32` state `S` of shape `[value_size, key_size]`, which each
/// token first decays by `α = exp(−exp(A_log) · softplus(d + dt_bias))` and then updates once per step with
/// `S ← S + β (v − S k) kᵀ`. The token reads `S q / sqrt(key_size)` after its last step.
///
/// The read of each head is multiplied by the sigmoid linear unit of a gate projection, normalized by its root mean
/// square per head, multiplied by the output gain and projected back to the residual width. The state and the
/// convolution history restart at the start of every document.
///
/// This implementation evaluates the recurrence sequentially with one [`scan`](ryft_core::scan) iteration per token, so
/// a prompt of `n` tokens takes `n` dependent steps in every DeltaProduct block. A chunked form would expose more
/// parallelism for long prompts.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5DeltaProduct<P: Parameter> {
    /// Query projection of shape `[heads · key_size, hidden]`.
    query: P,

    /// Key projection of shape `[heads · steps · key_size, hidden]`, with the steps of each head adjacent.
    key: P,

    /// Value projection of shape `[heads · steps · value_size, hidden]`, with the steps of each head adjacent.
    value: P,

    /// Output gate projection of shape `[heads · value_size, hidden]`.
    gate: P,

    /// Decay projection of shape `[heads, hidden]`.
    decay: P,

    /// Rate projection of shape `[heads · steps, hidden]`.
    rate: P,

    /// Convolution taps of the queries, of shape `[heads · key_size, width]`, with the oldest tap first.
    query_taps: P,

    /// Convolution taps of the keys, of shape `[heads · steps · key_size, width]`.
    key_taps: P,

    /// Convolution taps of the values, of shape `[heads · steps · value_size, width]`.
    value_taps: P,

    /// Logarithm of the decay rate of each head, of shape `[heads]`.
    decay_log_rate: P,

    /// Bias of the decay projection, of shape `[heads]`.
    decay_bias: P,

    /// Output normalization gain of shape `[heads · value_size]`.
    output_norm: P,

    /// Output projection of shape `[hidden, heads · value_size]`.
    output: P,
}

impl Mistral5DeltaProduct<ArraySpecification> {
    /// Returns the specification of the mixer whose arrays are named with the prefix `prefix`.
    pub(super) fn specification(configuration: &Mistral5Configuration, prefix: &str) -> Self {
        let hidden = configuration.hidden_size();
        let heads = configuration.delta_head_count();
        let steps = configuration.householder_count();
        let keys = heads * configuration.delta_key_size();
        let values = heads * configuration.delta_value_size();
        let width = configuration.convolution_width();
        Self {
            query: specification(prefix, "wq.weight", &[keys, hidden]),
            key: specification(prefix, "wk.weight", &[steps * keys, hidden]),
            value: specification(prefix, "wv.weight", &[steps * values, hidden]),
            gate: specification(prefix, "wo_gate.weight", &[values, hidden]),
            decay: specification(prefix, "w_decay.weight", &[heads, hidden]),
            rate: specification(prefix, "w_beta.weight", &[heads * steps, hidden]),
            query_taps: specification(prefix, "q_conv1d.weight", &[keys, width]),
            key_taps: specification(prefix, "k_conv1d.weight", &[steps * keys, width]),
            value_taps: specification(prefix, "v_conv1d.weight", &[steps * values, width]),
            decay_log_rate: specification(prefix, "decay.A_log", &[heads]),
            decay_bias: specification(prefix, "decay.dt_bias", &[heads]),
            output_norm: specification(prefix, "o_norm.weight", &[values]),
            output: specification(prefix, "wo.weight", &[hidden, values]),
        }
    }
}

impl<V: Mistral5Operations> Mistral5DeltaProduct<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies this mixer to `input` of shape `[batch, sequence, hidden]` and returns an array of the same shape in the
    /// compute type.
    ///
    /// # Parameters
    ///
    ///   - `configuration`: Configuration of the decoder.
    ///   - `input`: Normalized mixer input.
    ///   - `positions`: `i32` positions of shape `[batch, sequence]` within each document. A position below the lag of
    ///     a convolution tap hides that tap and position zero restarts the state.
    ///   - `valid`: Boolean array of shape `[batch, sequence]` of the positions that hold a token. Other positions
    ///     leave the state unchanged.
    ///   - `state`: Convolution history of shape `[batch, width − 1, channels]` in the compute type, oldest input
    ///     first, and `F32` recurrent state of shape `[batch, heads, value_size, key_size]`, with the `i32` numbers of
    ///     valid positions of shape `[batch, 1]`. The valid positions of each row must form a prefix. The history and
    ///     the recurrent state are replaced by their values after the valid positions. Without a state, both start at
    ///     zero.
    pub(super) fn forward(
        &self,
        configuration: &Mistral5Configuration,
        input: &V,
        positions: &V,
        valid: &V,
        state: Option<((&mut V, &mut V), &V)>,
    ) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let heads = configuration.delta_head_count();
        let (key_size, value_size) = (configuration.delta_key_size(), configuration.delta_value_size());
        let steps = configuration.householder_count();
        let width = configuration.convolution_width();
        let channels = configuration.convolution_channels();
        let shape = static_shape(input)?;
        let (batch, length) = (shape[0], shape[1]);

        let query = project(input, &self.query, compute_type)?;
        let key = project(input, &self.key, compute_type)?;
        let value = project(input, &self.value, compute_type)?;
        let mixed = V::concatenate([&query, &key, &value], 2)?;
        let mask = valid.reshape([batch, length, 1])?.broadcast_to([batch, length, channels])?;
        let mixed = mask.select(&mixed, &mixed.zero_like()?)?;

        // The history holds the newest inputs before the chunk, so tap `j` of position `t` reads index `t + j` of the
        // extended sequence. A tap whose lag exceeds the position reads an earlier document or the zero history.
        let (history, recurrent) = match &state {
            Some(((history, recurrent), _)) => ((**history).clone(), (**recurrent).clone()),
            None => {
                let zero = mixed.slice_axis(1, 0, 1, 1)?.zero_like()?;
                let state = query.slice_axis(1, 0, 1, 1)?.slice_axis(2, 0, 1, 1)?.reshape([batch, 1, 1, 1])?;
                let state = state.convert_element_type(DataType::F32)?.zero_like()?;
                (
                    zero.broadcast_to([batch, width - 1, channels])?,
                    state.broadcast_to([batch, heads, value_size, key_size])?,
                )
            }
        };
        let extended = history.concatenate_with([&mixed], 1)?;
        let wide = extended.convert_element_type(DataType::F32)?;
        let taps = V::concatenate([&self.query_taps, &self.key_taps, &self.value_taps], 0)?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?;
        let positions = positions.reshape([batch, length, 1])?;
        let mut convolved = None;
        for tap in 0..width {
            let lag = width - 1 - tap;
            let coefficients = taps.slice_axis(1, tap, tap + 1, 1)?.reshape([1, 1, channels])?;
            let mut term = Mul::mul(&wide.slice_axis(1, tap, tap + length, 1)?, &coefficients)?;
            if lag > 0 {
                let visible = positions.greater_than_or_equal(&positions.fill_like(lag as i32)?)?;
                term = Mul::mul(&term, &visible.convert_element_type(DataType::F32)?)?;
            }
            convolved = Some(match convolved {
                Some(sum) => Add::add(&sum, &term)?,
                None => term,
            });
        }
        let convolved = silu(&convolved.unwrap())?.convert_element_type(compute_type)?;
        let convolved = convolved.convert_element_type(DataType::F32)?;

        let queries = heads * key_size;
        let keys = steps * queries;
        let query = convolved.slice_axis(2, 0, queries, 1)?.reshape([batch, length, heads, key_size])?;
        let key = convolved
            .slice_axis(2, queries, queries + keys, 1)?
            .reshape([batch, length, heads, steps, key_size])?;
        let value = convolved
            .slice_axis(2, queries + keys, channels, 1)?
            .reshape([batch, length, heads, steps, value_size])?;

        let rates = project(input, &self.rate, compute_type)?.convert_element_type(DataType::F32)?.logistic()?;
        let decay = project(input, &self.decay, compute_type)?.convert_element_type(DataType::F32)?;
        let decay = Add::add(&decay, &self.decay_bias.convert_element_type(DataType::F32)?)?;
        let decay = decay.log_add_exp(&decay.zero_like()?)?;
        let rate = self.decay_log_rate.convert_element_type(DataType::F32)?.exp()?;
        let decay = Neg::neg(&Mul::mul(&decay, &rate)?)?.exp()?;

        let positions = positions.reshape([batch, length])?;
        let resets = And::and(valid, &positions.equal(&positions.zero_like()?)?)?;
        let steps_input = Mistral5DeltaProductSteps {
            queries: l2_normalize(&query)?.transpose([1, 0, 2, 3])?,
            keys: l2_normalize(&key)?.transpose([1, 0, 2, 3, 4])?,
            values: value.transpose([1, 0, 2, 3, 4])?,
            decays: decay.transpose([1, 0, 2])?,
            rates: rates.reshape([batch, length, heads, steps])?.transpose([1, 0, 2, 3])?,
            resets: resets.transpose([1, 0])?,
            active: valid.transpose([1, 0])?,
        };
        let (recurrent, reads) = V::delta_product(recurrent, steps_input, 1.0 / (key_size as f64).sqrt())?;
        let reads = reads.transpose([1, 0, 2, 3])?;

        if let Some(((history, state), counts)) = state {
            // Keep the newest inputs after the valid prefix of each row.
            let dimensions =
                GatherDimensionNumbers::new(vec![1, 2], vec![], vec![1]).with_batching_dimensions(vec![(0, 0)]);
            *history = extended.gather(counts, &dimensions, &[1, width - 1, channels], &GatherOptions::new())?;
            *state = recurrent;
        }

        let gate = silu(&project(input, &self.gate, compute_type)?)?.reshape([batch, length, heads, value_size])?;
        let gain = self.output_norm.convert_element_type(DataType::F32)?.reshape([heads, value_size])?;
        let gated = rms_norm(&Mul::mul(&reads, &gate)?, None, configuration.normalization_epsilon())?;
        let gated = Mul::mul(&gated, &gain)?.convert_element_type(compute_type)?;
        let gated = gated.reshape([batch, length, heads * value_size])?;
        project(&gated, &self.output, compute_type)
    }
}

/// Time-major inputs of the DeltaProduct recurrence, with the sequence axis first. Inside the scan every array has lost
/// that axis.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5DeltaProductSteps<P: Parameter> {
    /// Unit-length queries of shape `[sequence, batch, heads, key_size]`.
    queries: P,

    /// Unit-length keys of shape `[sequence, batch, heads, steps, key_size]`.
    keys: P,

    /// Values of shape `[sequence, batch, heads, steps, value_size]`.
    values: P,

    /// Decay factors of shape `[sequence, batch, heads]`.
    decays: P,

    /// Rates of shape `[sequence, batch, heads, steps]`.
    rates: P,

    /// Boolean array of shape `[sequence, batch]` of the tokens that start a document.
    resets: P,

    /// Boolean array of shape `[sequence, batch]` of the tokens that update the state.
    active: P,
}

impl<V: ArrayOperations> Mistral5DeltaProductSteps<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies one token to `state` and returns the next state and the read of the token multiplied by `scale_factor`.
    pub(super) fn step(&self, state: &V, scale_factor: f64) -> Result<(V, V), ProgramError> {
        let shape = static_shape(state)?;
        let (batch, heads, value_size, key_size) = (shape[0], shape[1], shape[2], shape[3]);
        let mask = |mask: &V| mask.reshape([batch, 1, 1, 1])?.broadcast_to(shape.clone());

        let restarted = mask(&self.resets)?.select(&state.zero_like()?, state)?;
        let mut next = Mul::mul(&restarted, &self.decays.reshape([batch, heads, 1, 1])?)?;
        for step in 0..static_shape(&self.rates)?[2] {
            let key = self.keys.index_axis(2, step, false)?.reshape([batch, heads, 1, key_size])?;
            let value = self.values.index_axis(2, step, false)?;
            let rate = self.rates.index_axis(2, step, false)?.reshape([batch, heads, 1])?;
            let prediction = Mul::mul(&next, &key)?.reduce(&[3], ReductionKind::Sum)?;
            let delta = Mul::mul(&Sub::sub(&value, &prediction)?, &rate)?.reshape([batch, heads, value_size, 1])?;
            next = Add::add(&next, &Mul::mul(&delta, &key)?)?;
        }

        let query = self.queries.reshape([batch, heads, 1, key_size])?;
        let read = scale(&Mul::mul(&next, &query)?.reduce(&[3], ReductionKind::Sum)?, scale_factor)?;
        Ok((mask(&self.active)?.select(&next, state)?, read))
    }
}

/// Normalizes the trailing axis of the `F32` array `input` to unit L2 length.
fn l2_normalize<V: ArrayOperations>(input: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let mut shape = static_shape(input)?;
    let axis = shape.len() - 1;
    shape[axis] = 1;
    let squares = Mul::mul(input, input)?.reduce(&[axis], ReductionKind::Sum)?.reshape(shape)?;
    Mul::mul(input, &Add::add(&squares, &squares.fill_like(L2_EPSILON)?)?.rsqrt()?)
}

#[cfg(test)]
mod tests {
    use ryft_core::{Array, Parameterized, Reshape};

    use crate::mistral::tests::{matrix_vector, sigmoid};
    use crate::parameters::random_array;
    use crate::tests::assert_close;

    use super::*;

    /// Returns `x · sigmoid(x)`.
    fn silu(value: f32) -> f32 {
        value * sigmoid(value)
    }

    /// Returns `x / sqrt(Σx² + 1e-6)`.
    fn normalize(input: &[f32]) -> Vec<f32> {
        let norm = (input.iter().map(|value| value * value).sum::<f32>() + 1e-6).sqrt();
        input.iter().map(|value| value / norm).collect()
    }

    /// Transcribes the mixer for one row of tokens with plain scalar arithmetic.
    fn reference(
        configuration: &Mistral5Configuration,
        mixer: &Mistral5DeltaProduct<Array>,
        input: &[Vec<f32>],
        positions: &[usize],
    ) -> Vec<f32> {
        let element = |array: &Array| array.elements::<f32>().unwrap();
        let heads = configuration.delta_head_count();
        let (key_size, value_size, steps) =
            (configuration.delta_key_size(), configuration.delta_value_size(), configuration.householder_count());
        let width = configuration.convolution_width();
        let taps = [element(&mixer.query_taps), element(&mixer.key_taps), element(&mixer.value_taps)].concat();
        let (log_rates, biases, gain) =
            (element(&mixer.decay_log_rate), element(&mixer.decay_bias), element(&mixer.output_norm));

        let mixed = input
            .iter()
            .map(|token| {
                [
                    matrix_vector(&element(&mixer.query), token),
                    matrix_vector(&element(&mixer.key), token),
                    matrix_vector(&element(&mixer.value), token),
                ]
                .concat()
            })
            .collect::<Vec<_>>();
        let mut state = vec![0f32; heads * value_size * key_size];
        let mut output = Vec::new();
        for (index, token) in input.iter().enumerate() {
            if positions[index] == 0 {
                state.fill(0.0);
            }
            let convolved = (0..mixed[index].len())
                .map(|channel| {
                    let sum = (0..width)
                        .filter(|tap| width - 1 - tap <= positions[index])
                        .map(|tap| taps[channel * width + tap] * mixed[index + tap + 1 - width][channel])
                        .sum::<f32>();
                    silu(sum)
                })
                .collect::<Vec<_>>();
            let decays = matrix_vector(&element(&mixer.decay), token);
            let rates = matrix_vector(&element(&mixer.rate), token);
            let gate = matrix_vector(&element(&mixer.gate), token);
            let mut gated = Vec::new();
            for head in 0..heads {
                let softplus = (1.0 + (decays[head] + biases[head]).exp()).ln();
                let alpha = (-log_rates[head].exp() * softplus).exp();
                let state = &mut state[head * value_size * key_size..(head + 1) * value_size * key_size];
                state.iter_mut().for_each(|value| *value *= alpha);
                for step in 0..steps {
                    let key_start = heads * key_size + (head * steps + step) * key_size;
                    let key = normalize(&convolved[key_start..key_start + key_size]);
                    let value_start = heads * key_size * (1 + steps) + (head * steps + step) * value_size;
                    let value = &convolved[value_start..value_start + value_size];
                    let beta = sigmoid(rates[head * steps + step]);
                    let prediction = matrix_vector(state, &key);
                    for row in 0..value_size {
                        for column in 0..key_size {
                            state[row * key_size + column] += beta * (value[row] - prediction[row]) * key[column];
                        }
                    }
                }
                let query = normalize(&convolved[head * key_size..(head + 1) * key_size]);
                let read = matrix_vector(state, &query)
                    .into_iter()
                    .enumerate()
                    .map(|(row, value)| value / (key_size as f32).sqrt() * silu(gate[head * value_size + row]))
                    .collect::<Vec<_>>();
                let mean = read.iter().map(|value| value * value).sum::<f32>() / value_size as f32;
                gated.extend(
                    read.iter()
                        .enumerate()
                        .map(|(row, value)| value / (mean + 1e-5).sqrt() * gain[head * value_size + row]),
                );
            }
            output.extend(matrix_vector(&element(&mixer.output), &gated));
        }
        output
    }

    #[test]
    fn test_mistral_5_delta_product_forward() {
        let configuration = Mistral5Configuration::reduced();
        let mixer = Mistral5DeltaProduct::specification(&configuration, "layers.0.attention")
            .try_map_parameters(|parameter| random_array(&parameter, 0.0, 0.5, 9))
            .unwrap();
        let hidden = configuration.hidden_size();

        // Two packed documents, so the second one restarts both the convolution and the state.
        let positions = [0usize, 1, 2, 3, 0, 1];
        let tokens = (0..positions.len())
            .map(|token| (0..hidden).map(|index| (((token * hidden + index) * 7 % 17) as f32 - 8.0) / 6.0).collect())
            .collect::<Vec<Vec<f32>>>();
        let input = Array::vector(tokens.concat()).unwrap().reshape([1, positions.len(), hidden]).unwrap();
        let position_array = Array::matrix(1, 6, positions.map(|position| position as i32).to_vec()).unwrap();
        let valid = Array::matrix(1, 6, vec![true; 6]).unwrap();
        let output = mixer.forward(&configuration, &input, &position_array, &valid, None).unwrap();
        assert_close(&output.elements::<f32>().unwrap(), &reference(&configuration, &mixer, &tokens, &positions), 1e-4);

        // Feeding the first document in two chunks through a state gives the same outputs.
        let channels = configuration.convolution_channels();
        let mut history = Array::vector(vec![0f32; 3 * channels]).unwrap().reshape([1, 3, channels]).unwrap();
        let (heads, value_size, key_size) =
            (configuration.delta_head_count(), configuration.delta_value_size(), configuration.delta_key_size());
        let mut state = Array::vector(vec![0f32; heads * value_size * key_size])
            .unwrap()
            .reshape([1, heads, value_size, key_size])
            .unwrap();
        let mut chunks = Vec::new();
        for (start, end, padding) in [(0, 3, 1), (3, 4, 0)] {
            let length = end - start + padding;
            let mut values = tokens[start..end].concat();
            values.resize(length * hidden, 0.0);
            let chunk = Array::vector(values).unwrap().reshape([1, length, hidden]).unwrap();
            let positions = (start..start + length).map(|position| position as i32).collect::<Vec<_>>();
            let positions = Array::matrix(1, length, positions).unwrap();
            let valid = Array::matrix(1, length, (0..length).map(|index| index < end - start).collect()).unwrap();
            let counts = Array::matrix(1, 1, vec![(end - start) as i32]).unwrap();
            let output = mixer
                .forward(&configuration, &chunk, &positions, &valid, Some(((&mut history, &mut state), &counts)))
                .unwrap();
            chunks.extend_from_slice(&output.elements::<f32>().unwrap()[..(end - start) * hidden]);
        }
        assert_close(&chunks, &output.elements::<f32>().unwrap()[..4 * hidden], 1e-5);
    }

    #[test]
    fn test_l2_normalize() {
        let input = Array::matrix(2, 2, vec![3f32, 4.0, 0.0, 0.0]).unwrap();
        let output = l2_normalize(&input).unwrap();
        assert_close(&output.elements::<f32>().unwrap(), &[0.6, 0.8, 0.0, 0.0], 1e-6);
    }
}
