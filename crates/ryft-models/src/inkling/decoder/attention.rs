//! Short convolutions and grouped-query attention for the local and global Inkling 2 layers.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, ArrayMemberType, ArrayOperations, ArrayType, DataType, GatherDimensionNumbers, GatherOptions, Mul, Parameter,
    ProgramError, ScatterDimensionNumbers, ScatterMode, ScatterOptions, ScatterReductionKind,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::inkling::configuration::Inkling2Configuration;
use crate::inkling::decoder::{Inkling2Masks, Inkling2Step};
use crate::layers::{clip_norm, delay, linear, rms_norm, scale, static_shape};
use crate::sequences::validate_array;

/// Causal short convolution along the sequence axis, which adds a learned combination of the current and the
/// preceding positions of every channel to its input. With `w` taps, an input `x`, and tap coefficients `c`, position
/// `t` of the result is `(x[t] + ∑ₗ c[l] · x[t − l]) / z`, where the lag `l` ranges over `0..w` and positions before
/// the start of a document contribute zero.
///
/// A _static_ convolution has one learned coefficient per channel and lag and uses `z = sqrt(w + 1)`. A _generated_
/// convolution adds coefficients that a learned projection of another input generates per token, lag, and group of
/// channels (i.e., per attention head) to its static coefficients, and it uses `z = sqrt(2w + 1)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Convolution<P: Parameter> {
    /// Static tap coefficients. A static convolution stores them with shape `[channels, 1, width]` and with the taps
    /// in the order of decreasing lag. A generated convolution stores them with shape `[width, channels]` and with
    /// the taps in the order of increasing lag.
    taps: P,

    /// Projection of shape `[groups · width, hidden]` that generates the additional coefficients of a generated
    /// convolution, or [`None`] for a static convolution.
    generator: Option<P>,
}

impl Inkling2Convolution<ArraySpecification> {
    /// Returns the specification of a static convolution over `channels` channels whose taps are stored in the
    /// array named `name`.
    pub(super) fn static_specification(configuration: &Inkling2Configuration, name: String, channels: usize) -> Self {
        let taps = ArrayType::new_static(DataType::F32, [channels, 1, configuration.convolution_width()]);
        Self { taps: ArraySpecification::new(name, taps), generator: None }
    }

    /// Returns the specification of a generated convolution over `channels` channels in `groups` groups, whose
    /// arrays are named with the prefix `prefix`.
    fn generated_specification(
        configuration: &Inkling2Configuration,
        prefix: &str,
        channels: usize,
        groups: usize,
    ) -> Self {
        let width = configuration.convolution_width();
        let taps = ArrayType::new_static(DataType::F32, [width, channels]);
        let generator = ArrayType::new_static(DataType::F32, [groups * width, configuration.hidden_size()]);
        Self {
            taps: ArraySpecification::new(format!("{prefix}.static_w"), taps),
            generator: Some(ArraySpecification::new(format!("{prefix}.weight_proj"), generator)),
        }
    }
}

impl<V: ArrayOperations> Inkling2Convolution<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies this convolution to `input`, which has shape `[batch, sequence, channels]`, and returns an array of
    /// the same shape and data type. The sums are accumulated in `f32`.
    ///
    /// # Parameters
    ///
    ///   - `configuration`: Configuration of the decoder.
    ///   - `masks`: Masks of the inputs of the decoder.
    ///   - `input`: Array to convolve.
    ///   - `generator_input`: Array of shape `[batch, sequence, hidden]` from which a generated convolution generates
    ///     its additional coefficients, with one group of channels per `groups`. It is ignored by a static
    ///     convolution.
    ///   - `groups`: Number of channel groups of a generated convolution.
    ///   - `history`: Previous `width - 1` inputs, newest first. Rows advance by their active prefix length.
    pub(super) fn forward(
        &self,
        configuration: &Inkling2Configuration,
        masks: &Inkling2Masks<V>,
        input: &V,
        generator_input: Option<&V>,
        groups: usize,
        history: Option<&mut V>,
    ) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let width = configuration.convolution_width();
        let shape = static_shape(input)?;
        let (batch, length, channels) = (shape[0], shape[1], shape[2]);
        let input_type = input.r#type().as_array_type()?.data_type();
        let input = Mul::mul(&input.convert_element_type(DataType::F32)?, &masks.valid)?;
        let taps = self.taps.convert_element_type(compute_type)?.convert_element_type(DataType::F32)?;

        // The coefficients that a generated convolution adds have shape `[batch, sequence, groups, width]`, and every
        // group of channels shares the coefficients of its group.
        let generated = match (&self.generator, generator_input) {
            (Some(generator), Some(generator_input)) => Some(
                linear(generator_input, generator, compute_type, compute_type)?
                    .convert_element_type(DataType::F32)?
                    .reshape([batch, length, groups, width])?,
            ),
            _ => None,
        };

        // Reversing the new chunk puts the most recent token first, as in the stored history. Append the
        // previous history before reading any tap, so a chunk boundary never acts like a document boundary.
        let extended = match &history {
            Some(history) if width > 1 && length > 1 => {
                Some(input.reverse([1])?.concatenate_with([&history.convert_element_type(DataType::F32)?], 1)?)
            }
            _ => None,
        };
        let mut output = input.clone();
        for lag in 0..width {
            let coefficients = match &generated {
                None => taps.slice_axis(2, width - 1 - lag, width - lag, 1)?.reshape([1, 1, channels])?,
                Some(generated) => {
                    let generated = generated
                        .slice_axis(3, lag, lag + 1, 1)?
                        .broadcast_to([batch, length, groups, channels / groups])?
                        .reshape([batch, length, channels])?;
                    Add::add(&generated, &taps.slice_axis(0, lag, lag + 1, 1)?.reshape([1, 1, channels])?)?
                }
            };
            let delayed = match (lag, &history, &extended) {
                (0, _, _) => input.clone(),
                (_, Some(_), Some(extended)) => extended.slice_axis(1, lag, lag + length, 1)?.reverse([1])?,
                (_, Some(history), None) => {
                    history.slice_axis(1, lag - 1, lag, 1)?.convert_element_type(DataType::F32)?
                }
                (_, None, _) => Mul::mul(&delay(&input, lag)?, &masks.delays[lag - 1])?,
            };
            output = Add::add(&output, &Mul::mul(&delayed, &coefficients)?)?;
        }

        if let Some(history) = history
            && width > 1
        {
            *history = match extended {
                Some(extended) => {
                    // Skip each row's unused suffix and keep its newest inputs, including any old taps still needed.
                    let dimensions =
                        GatherDimensionNumbers::new(vec![1, 2], vec![], vec![1]).with_batching_dimensions(vec![(0, 0)]);
                    extended
                        .gather(
                            masks.history_start.as_ref().unwrap(),
                            &dimensions,
                            &[1, width - 1, channels],
                            &GatherOptions::new(),
                        )?
                        .convert_element_type(input_type)?
                }
                None => {
                    let next = input.convert_element_type(input_type)?.concatenate_with([&*history], 1)?;
                    masks
                        .valid
                        .convert_element_type(DataType::Boolean)?
                        .select(&next.slice_axis(1, 0, width - 1, 1)?, history)?
                }
            };
        }

        let normalizer = if generated.is_some() { 2 * width + 1 } else { width + 1 };
        let output = scale(&output, 1.0 / (normalizer as f64).sqrt())?.convert_element_type(input_type)?;
        Mul::mul(&output, &masks.valid.convert_element_type(input_type)?)
    }
}

/// Hybrid grouped query attention of one Inkling 2 layer, which attends from every position over the earlier positions
/// of its document.
///
/// Queries, relative position features, the output gate, and the sink logit are projected from the query input of the
/// layer, keys from its key input, and values from its value input. Keys and values pass through their short
/// convolutions. Query and key head vectors are clipped to an L2 length of
/// [`Inkling2Configuration::query_key_clip_threshold`], relative position features to
/// [`Inkling2Configuration::relative_clip_threshold`], and value head vectors are normalized by their root mean square.
/// A global layer additionally multiplies its queries and relative position features by
/// `1 + alpha · ln(max(1, (position + 1) / floor))`.
///
/// The score of query head `h` at position `t` for the key at position `s` is
/// `⟨q, k⟩ / sqrt(head_size) + ⟨r, table[:, d]⟩`, where `d` is the backward distance between the two positions and the
/// second term is present only for `d` below [`Inkling2Configuration::relative_extent`]. A local layer attends over
/// the keys with `d` below
/// [`Inkling2Configuration::local_window_size`] and a global layer over all earlier keys of the document. The attention
/// weights are the softmax over the visible keys together with the sink logit of the query head, so they sum to less
/// than one, and the weighted sum of the values is multiplied by the sigmoid of the output gate before the output
/// projection. Scores and sums are accumulated in `f32`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Attention<P: Parameter> {
    /// Query projection of shape `[heads · head_size, hidden]`.
    query: P,

    /// Key projection of shape `[key_value_heads · head_size, hidden]`.
    key: P,

    /// Value projection of shape `[key_value_heads · head_size, hidden]`.
    value: P,

    /// Projection of shape `[heads · relative_size, hidden]` that produces the relative position features of every
    /// query head.
    relative: P,

    /// Projection of shape `[heads · head_size, hidden]` that produces the gate of the attention output.
    gate: P,

    /// Projection of shape `[heads, hidden]` that produces the sink logit of every query head.
    sink: P,

    /// Output projection of shape `[hidden, heads · head_size]`.
    output: P,

    /// Gain of shape `[heads, head_size]` that multiplies the query head vectors before their length is clipped.
    query_gain: P,

    /// Gain of shape `[heads, relative_size]` that multiplies the relative position features before their length is
    /// clipped.
    relative_gain: P,

    /// Relative position table of shape `[relative_size, relative_extent]`, whose column `d` holds the features of
    /// keys at backward distance `d`.
    relative_table: P,

    /// Short convolution of the projected keys.
    key_convolution: Inkling2Convolution<P>,

    /// Short convolution of the projected values.
    value_convolution: Inkling2Convolution<P>,
}

impl Inkling2Attention<ArraySpecification> {
    /// Returns the specification of the attention of `layer`.
    pub(super) fn specification(configuration: &Inkling2Configuration, layer: usize) -> Self {
        let prefix = format!("model.llm.layers.{layer}.attn");
        let hidden = configuration.hidden_size();
        let heads = configuration.head_count();
        let key_value_heads = configuration.key_value_head_count();
        let head_size = configuration.head_size();
        let relative_size = configuration.relative_size();
        let array = |name: &str, shape: &[usize]| {
            ArraySpecification::new(format!("{prefix}.{name}"), ArrayType::new_static(DataType::F32, shape.to_vec()))
        };
        let convolution = |name: &str| {
            let channels = key_value_heads * head_size;
            if configuration.is_local_layer(layer) {
                Inkling2Convolution::static_specification(configuration, format!("{prefix}.{name}.weight"), channels)
            } else {
                Inkling2Convolution::generated_specification(
                    configuration,
                    &format!("{prefix}.{name}"),
                    channels,
                    key_value_heads,
                )
            }
        };
        Self {
            query: array("wq_du.weight", &[heads * head_size, hidden]),
            key: array("wk_dv.weight", &[key_value_heads * head_size, hidden]),
            value: array("wv_dv.weight", &[key_value_heads * head_size, hidden]),
            relative: array("wr_du.weight", &[heads * relative_size, hidden]),
            gate: array("gate_attn.weight", &[heads * head_size, hidden]),
            sink: array("attn_sink_proj.weight", &[heads, hidden]),
            output: array("wo_ud.weight", &[hidden, heads * head_size]),
            query_gain: array("q_l2_clip.scale", &[heads, head_size]),
            relative_gain: array("rel_l2_clip.scale", &[heads, relative_size]),
            relative_table: array("rel_logits_proj.proj", &[relative_size, configuration.relative_extent()]),
            key_convolution: convolution("k_sconv"),
            value_convolution: convolution("v_sconv"),
        }
    }
}

impl<V: ArrayOperations> Inkling2Attention<V>
where
    V::Type: ArrayMemberType,
{
    /// Attends from every position over the earlier positions of its document and returns the projected attention
    /// output with shape `[batch, sequence, hidden]` and the compute data type.
    pub(super) fn forward(
        &self,
        configuration: &Inkling2Configuration,
        masks: &Inkling2Masks<V>,
        local: bool,
        [query_input, key_input, value_input]: [&V; 3],
        mut step: Option<&mut Inkling2Step<'_, '_, V>>,
    ) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let heads = configuration.head_count();
        let key_value_heads = configuration.key_value_head_count();
        let group_size = heads / key_value_heads;
        let head_size = configuration.head_size();
        let relative_size = configuration.relative_size();
        let shape = static_shape(query_input)?;
        let (batch, length) = (shape[0], shape[1]);
        let project = |input: &V, weight: &V| linear(input, weight, compute_type, compute_type);
        let rounded = |value: &V| value.convert_element_type(compute_type)?.convert_element_type(DataType::F32);

        let query = project(query_input, &self.query)?;
        let relative = project(query_input, &self.relative)?;
        let gate = project(query_input, &self.gate)?.convert_element_type(DataType::F32)?;
        let sink = project(query_input, &self.sink)?.convert_element_type(DataType::F32)?;
        let generator_input = |input| if local { None } else { Some(input) };
        let key = self.key_convolution.forward(
            configuration,
            masks,
            &project(key_input, &self.key)?,
            generator_input(key_input),
            key_value_heads,
            step.as_deref_mut().map(|step| &mut step.cache.visits[step.visit].key_history),
        )?;
        let value = self.value_convolution.forward(
            configuration,
            masks,
            &project(value_input, &self.value)?,
            generator_input(value_input),
            key_value_heads,
            step.as_deref_mut().map(|step| &mut step.cache.visits[step.visit].value_history),
        )?;

        let query = clip_norm(
            &query.reshape([batch, length, heads, head_size])?,
            Some(&self.query_gain.convert_element_type(compute_type)?),
            configuration.query_key_clip_threshold(),
        )?;
        let key = clip_norm(
            &key.reshape([batch, length, key_value_heads, head_size])?,
            None,
            configuration.query_key_clip_threshold(),
        )?;
        let relative = clip_norm(
            &relative.reshape([batch, length, heads, relative_size])?,
            Some(&self.relative_gain.convert_element_type(compute_type)?),
            configuration.relative_clip_threshold(),
        )?;
        let (query, relative) = if local {
            (rounded(&query)?, rounded(&relative)?)
        } else {
            (
                rounded(&Mul::mul(&rounded(&query)?, &masks.log_scale)?)?,
                rounded(&Mul::mul(&rounded(&relative)?, &masks.log_scale)?)?,
            )
        };
        let key = key.convert_element_type(compute_type)?;
        let value = rms_norm(
            &value.reshape([batch, length, key_value_heads, head_size])?,
            None,
            configuration.normalization_epsilon(),
        )?
        .convert_element_type(compute_type)?;

        // A local ring can wrap in the middle of a chunk. Read the old ring and the new keys together to
        // avoid evicting the preceding history needed by the chunk's first queries.
        let mut masks = masks;
        let (key, value) = if let Some(step) = step {
            let circular = local && step.local_masks.is_some();
            if let Some(local_masks) = step.local_masks.as_ref().filter(|_| local) {
                masks = local_masks;
            }
            let visit = &mut step.cache.visits[step.visit];
            let slots = masks.slots.as_ref().unwrap();
            let (keys, values) = if let Some(append) = &mut step.append {
                let offsets = if circular { slots } else { &step.cache.lengths };
                let (keys, values) = append(&visit.keys, &visit.values, &key, &value, offsets, step.active)?;
                let shape = static_shape(&visit.keys)?;
                validate_array(&keys, "updated keys", compute_type, &shape)?;
                validate_array(&values, "updated values", compute_type, &shape)?;
                (keys, values)
            } else {
                let dimensions = ScatterDimensionNumbers::new(vec![2, 3], vec![1], vec![1])
                    .with_batching_dimensions(vec![0], vec![0]);
                let options = ScatterOptions::new().with_mode(ScatterMode::Drop);
                let indices = slots.reshape([batch, length, 1])?;
                let write = |state: &V, update: &V| {
                    state.scatter(&indices, update, &dimensions, ScatterReductionKind::Overwrite, &options)
                };
                (write(&visit.keys, &key)?, write(&visit.values, &value)?)
            };

            let read = if circular && length > 1 {
                (visit.keys.concatenate_with([&key], 1)?, visit.values.concatenate_with([&value], 1)?)
            } else {
                (keys.clone(), values.clone())
            };
            visit.keys = keys;
            visit.values = values;
            read
        } else {
            (key, value)
        };
        let key = key.convert_element_type(DataType::F32)?;
        let value = value.convert_element_type(DataType::F32)?;
        let query = query.reshape([batch, length, key_value_heads, group_size, head_size])?;
        let window = local.then(|| configuration.local_window_size());
        let extent = configuration.relative_extent().min(static_shape(&key)?[1]);
        let table = rounded(&self.relative_table)?.slice_axis(1, 0, extent, 1)?;
        let dimensions =
            GatherDimensionNumbers::new(vec![2], vec![3], vec![3]).with_batching_dimensions(vec![(0, 0), (1, 1)]);
        let context = masks.attention.attend(&query, &key, &value, window, |rows, scores, distances, visible| {
            let length = rows.len();
            let key_count = static_shape(&distances)?[2];
            let scores = scale(&scores, 1.0 / (head_size as f64).sqrt())?;

            // Project once per relative distance before gathering scores. Only visible keys at distances
            // below the extent have a relative contribution. Clipping also keeps masked reads in bounds.
            let relative = relative.slice_axis(1, rows.start, rows.end, 1)?;
            let relative = rounded(&V::einsum("btnr,rs->btns", [&relative, &table])?)?;
            let in_band = distances
                .less_than(&distances.fill_like(extent as i32)?)?
                .convert_element_type(DataType::F32)?
                .reshape([batch, length, 1, key_count])?;
            let indices = distances.clamp(&distances.zero_like()?, &distances.fill_like((extent - 1) as i32)?)?;
            let relative = relative.gather(
                &indices.reshape([batch, length, key_count, 1])?,
                &dimensions,
                &[1, 1, heads, 1],
                &GatherOptions::new(),
            )?;
            let relative = Mul::mul(&relative, &in_band)?.transpose([0, 2, 1, 3])?.reshape([
                batch,
                key_value_heads,
                group_size,
                length,
                key_count,
            ])?;
            let scores = Add::add(&scores, &relative)?;

            // Include the learned sink exactly once per query. Its value is zero.
            let sink = sink
                .slice_axis(1, rows.start, rows.end, 1)?
                .reshape([batch, length, key_value_heads, group_size, 1])?
                .transpose([0, 2, 3, 1, 4])?;
            let sink_visible = visible.slice_axis(4, 0, 1, 1)?.fill_like(true)?;
            scores
                .concatenate_with([&sink], 4)?
                .masked_softmax(&visible.concatenate_with([&sink_visible], 4)?, 4)?
                .slice_axis(4, 0, key_count, 1)
        })?;
        let context = context.reshape([batch, length, heads * head_size])?;
        let context = Mul::mul(&context, &gate.logistic()?)?;
        let output = project(&context, &self.output)?;
        Mul::mul(&output, &masks.valid.convert_element_type(compute_type)?)
    }
}

#[cfg(test)]
mod tests {
    use ryft_core::{Array, Reshape};

    use crate::inkling::tests::{test_configuration, test_inputs};

    use super::*;

    #[test]
    fn test_inkling_2_convolution_forward() {
        let configuration = test_configuration();
        let inputs = test_inputs(&[&[1, 2], &[3, 4, 5, 6]], 1);
        let masks = Inkling2Masks::new(&configuration, &inputs).unwrap();
        let input = Array::vector(vec![1f32, 2., 3., 4., 5., 6., 7.]).unwrap().reshape([1, 7, 1]).unwrap();

        // Both filters give the current input unit weight and earlier inputs weights of two, four and eight.
        // Their layouts put the current coefficient at opposite ends. The input also has a residual connection.
        let fixed = Inkling2Convolution {
            taps: Array::vector(vec![8f32, 4., 2., 1.]).unwrap().reshape([1, 1, 4]).unwrap(),
            generator: None,
        };
        let generated = Inkling2Convolution {
            taps: Array::matrix(4, 1, vec![1f32, 1., 2., 4.]).unwrap(),
            generator: Some(Array::matrix(4, 1, vec![0f32, 1., 2., 4.]).unwrap()),
        };
        let ones = Array::vector(vec![1f32; 7]).unwrap().reshape([1, 7, 1]).unwrap();
        let fixed = fixed.forward(&configuration, &masks, &input, None, 1, None).unwrap();
        let generated = generated.forward(&configuration, &masks, &input, Some(&ones), 1, None).unwrap();

        // The second document begins with empty history. Padding produces zero despite the nonzero input.
        for (output, normalizer) in [(fixed, 5f32.sqrt()), (generated, 3.)] {
            let expected = [2f32, 6., 6., 14., 30., 62., 0.];
            for (actual, expected) in output.elements::<f32>().unwrap().iter().zip(expected) {
                assert!((actual - expected / normalizer).abs() < 1e-5);
            }
        }
    }
}
