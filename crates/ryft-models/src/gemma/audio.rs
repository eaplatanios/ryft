//! Audio inputs for the Gemma 4 decoder.
//!
//! Use [`Gemma4Audio::from_samples`] on a single mono clip at 16 kHz. Pass the resulting host array to
//! [`Gemma4AudioEncoder::encode`] in the same domain as the weights. Each output row replaces one audio placeholder
//! via [`Gemma4Media::insert`](crate::gemma::Gemma4Media::insert), excluding the start and end markers.
//!
//! E2B and E4B use log mel features, two strided convolutions and a stack of Conformer blocks. Unified processes raw
//! waveform frames directly. Both paths share the final projection into the text embedding space.

use std::f64::consts::{E, LN_2, TAU};

use ryft_checkpoints::ArraySpecification;
use ryft_core::{
    Add, And, Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, Maximum, Mul, Parameter, ProgramError, Sub,
};
use ryft_macros::Parameterized;

use crate::gemma::configuration::{Gemma4Configuration, Gemma4Variant};
use crate::gemma::projections::Gemma4ClippedLinear;
use crate::layers::{layer_norm, linear, rms_norm, scale, softcap, static_shape};

/// Audio features for one unpadded clip and their space requirement in a rendered prompt.
#[derive(Clone, Debug)]
pub struct Gemma4Audio {
    features: Array,
    token_count: usize,
}

impl Gemma4Audio {
    /// Converts mono `samples` at 16 kHz to an unpadded `F32` matrix. E2B and E4B produce one row per 160 samples
    /// after reserving one lookahead sample. Every four rows give one token, rounding up. Unified produces one token
    /// per row of 640 samples and pads the last row with zeros.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] if the variant lacks audio support, the clip has nonfinite samples,
    /// has no complete frame or exceeds 30 seconds. Split longer clips before preprocessing.
    pub fn from_samples(variant: Gemma4Variant, samples: &[f32]) -> Result<Self, ProgramError> {
        if samples.is_empty() || samples.len() > 480_000 || samples.iter().any(|sample| !sample.is_finite()) {
            return Err(ProgramError::InvalidArgument {
                message: "expected between 1 and 480000 finite audio samples".to_string(),
            });
        }

        match variant {
            Gemma4Variant::E2B | Gemma4Variant::E4B => {}
            Gemma4Variant::Unified12B => {
                let frames = samples.len().div_ceil(640);
                let mut padded = samples.to_vec();
                padded.resize(frames * 640, 0.0);
                return Ok(Self { features: Array::matrix(frames, 640, padded)?, token_count: frames });
            }
            Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B => {
                return Err(ProgramError::InvalidArgument {
                    message: "this Gemma 4 variant does not accept audio".to_string(),
                });
            }
        }

        // The first window starts 160 samples before the clip. Keep only frames whose lookahead sample is real.
        let frames = (samples.len() - 1) / 160;
        if frames == 0 {
            return Err(ProgramError::InvalidArgument {
                message: "a Gemma 4 mel frame requires at least 161 samples".to_string(),
            });
        }
        let features = Array::matrix(frames, 128, log_mel_features(samples, frames))?;
        Ok(Self { features, token_count: frames.div_ceil(4) })
    }

    /// Returns the `F32` matrix of log mel bins or raw waveform frames for [`Gemma4AudioEncoder::encode`].
    #[inline]
    pub fn features(&self) -> &Array {
        &self.features
    }

    /// Returns the number of consecutive decoder positions occupied by this clip, excluding its delimiters.
    #[inline]
    pub fn token_count(&self) -> usize {
        self.token_count
    }
}

/// Audio parameters for E2B, E4B or Unified. Only E2B and E4B include a Conformer tower.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioEncoder<P: Parameter> {
    tower: Option<Gemma4AudioTower<P>>,
    projection: P,
}

impl Gemma4AudioEncoder<ArraySpecification> {
    /// Describes the `F32` master parameters with the release names and shapes. Reduced configurations keep the
    /// preprocessing and attention window but shrink the trainable layers.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] for a variant without audio inputs.
    pub fn specification(configuration: &Gemma4Configuration) -> Result<Self, ProgramError> {
        let (tower, width) = match configuration.variant() {
            Gemma4Variant::E2B | Gemma4Variant::E4B => {
                if configuration.is_reduced() {
                    (Some(Gemma4AudioTower::specification([4, 2], 8, 4, 1, 8)), 8)
                } else {
                    (Some(Gemma4AudioTower::specification([128, 32], 1024, 128, 12, 1536)), 1536)
                }
            }
            Gemma4Variant::Unified12B => (None, 640),
            Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B => {
                return Err(ProgramError::InvalidArgument {
                    message: "this Gemma 4 variant does not accept audio".to_string(),
                });
            }
        };

        let projection = parameter("model.embed_audio", "embedding_projection", &[configuration.hidden_size(), width]);
        Ok(Self { tower, projection })
    }
}

impl<V: ArrayOperations> Gemma4AudioEncoder<V>
where
    V::Type: ArrayMemberType,
{
    /// Maps one [preprocessed](Gemma4Audio::from_samples) clip to a matrix of shape `[tokens, hidden_size]`.
    /// Projections accumulate in `F32` and return `compute_type` (`F32` or `BF16`). The convolutions, attention and
    /// projections are differentiable in the learned parameters. Freeze calibration bounds during training.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible shapes or types or if an array operation fails.
    pub fn encode(&self, features: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let shape = static_shape(features)?;
        let (limit, width) = if self.tower.is_some() { (2999, 128) } else { (750, 640) };
        if !matches!(shape.as_slice(), &[rows, size] if (1..=limit).contains(&rows) && size == width)
            || features.r#type().as_array_type()?.data_type() != DataType::F32
            || !matches!(compute_type, DataType::F32 | DataType::BF16)
        {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected `f32` audio features of shape `[1..={limit}, {width}]` and `f32` or `bf16` computation"
                ),
            });
        }

        let input = match &self.tower {
            Some(tower) => tower.forward(features, compute_type)?,
            None => features.convert_element_type(compute_type)?,
        };
        let normalized = rms_norm(&input, None, 1e-6)?;
        linear(&normalized, &self.projection, compute_type, DataType::F32)?.convert_element_type(compute_type)
    }
}

/// Strided front end, Conformer layers and output projection of an E2B or E4B audio encoder.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioTower<P: Parameter> {
    first: Gemma4AudioSubsampling<P>,
    second: Gemma4AudioSubsampling<P>,
    input: P,
    layers: Vec<Gemma4AudioLayer<P>>,
    output: P,
    bias: P,
}

impl Gemma4AudioTower<ArraySpecification> {
    /// Describes the tower for the selected channel counts, attention dimensions and output width.
    fn specification(channels: [usize; 2], hidden: usize, head_size: usize, depth: usize, output: usize) -> Self {
        let prefix = "model.audio_tower";
        let subsampling = format!("{prefix}.subsample_conv_projection");
        Self {
            first: Gemma4AudioSubsampling::specification(&format!("{subsampling}.layer0"), 1, channels[0]),
            second: Gemma4AudioSubsampling::specification(&format!("{subsampling}.layer1"), channels[0], channels[1]),
            input: parameter(&subsampling, "input_proj_linear", &[hidden, 32 * channels[1]]),
            layers: (0..depth).map(|index| Gemma4AudioLayer::specification(index, hidden, head_size)).collect(),
            output: parameter(prefix, "output_proj", &[output, hidden]),
            bias: ArraySpecification::new(
                format!("{prefix}.output_proj.bias"),
                ArrayType::new_static(DataType::F32, [output]),
            ),
        }
    }
}

impl<V: ArrayOperations> Gemma4AudioTower<V>
where
    V::Type: ArrayMemberType,
{
    /// Reduces time and frequency by four and processes the resulting sequence in 12-token attention blocks.
    fn forward(&self, features: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let frames = static_shape(features)?[0];
        let input = features.reshape([frames, 128, 1])?;
        let input = self.first.forward(&input, compute_type)?;
        let input = self.second.forward(&input, compute_type)?;
        let shape = static_shape(&input)?;
        let input = input.reshape([shape[0], shape[1] * shape[2]])?;
        let mut state = linear(&input, &self.input, compute_type, DataType::F32)?.convert_element_type(compute_type)?;

        let context = AudioContext::new(&state)?;
        for layer in &self.layers {
            state = layer.forward(&state, &context, compute_type)?;
        }

        let output = linear(&state, &self.output, compute_type, DataType::F32)?;
        Add::add(&output, &self.bias.convert_element_type(compute_type)?)?.convert_element_type(compute_type)
    }
}

/// A stride-two convolution over time and frequency with a channel normalization gain.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioSubsampling<P: Parameter> {
    kernel: P,
    gain: P,
}

impl Gemma4AudioSubsampling<ArraySpecification> {
    /// Describes a three-by-three kernel and its output gain.
    fn specification(prefix: &str, input: usize, output: usize) -> Self {
        Self { kernel: parameter(prefix, "conv", &[output, input, 3, 3]), gain: parameter(prefix, "norm", &[output]) }
    }
}

impl<V: ArrayOperations> Gemma4AudioSubsampling<V>
where
    V::Type: ArrayMemberType,
{
    /// Convolves a `[time, frequency, channels]` array and applies layer normalization followed by ReLU.
    fn forward(&self, input: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let shape = static_shape(input)?;
        let time = shape[0].div_ceil(2);
        let frequency = shape[1].div_ceil(2);
        let channels = shape[2];
        let [output] = static_shape(&self.gain)?[..] else {
            return Err(ProgramError::InvalidArgument { message: "expected a vector of channel gains".to_string() });
        };

        // Pack the nine spatial offsets into one contraction. The release kernel stores channels before the two
        // spatial dimensions, whereas the packed input has channels last.
        let zero = input.index_axis(0, 0, false)?.index_axis(0, 0, false)?.index_axis(0, 0, false)?.zero_like()?;
        let padded = input.pad(&zero, &[1, 1, 0], &[1, 1, 0], &[0; 3])?;
        let patches = (0..9)
            .map(|offset| {
                let row = offset / 3;
                let column = offset % 3;
                padded
                    .slice_axis(0, row, row + 2 * time - 1, 2)?
                    .slice_axis(1, column, column + 2 * frequency - 1, 2)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input = V::concatenate(patches.iter(), 2)?;
        let kernel = self.kernel.transpose([0, 2, 3, 1])?.reshape([output, 9 * channels])?;
        let convolved = linear(&input, &kernel, compute_type, DataType::F32)?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?;

        let gain = self.gain.convert_element_type(compute_type)?;
        let normalized = layer_norm(&convolved, &gain, &gain.zero_like()?, 1e-6)?;
        Maximum::maximum(&normalized, &normalized.zero_like()?)?.convert_element_type(compute_type)
    }
}

/// A Conformer block with two half-step feed-forward updates surrounding local attention and causal convolution.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioLayer<P: Parameter> {
    first: Gemma4AudioFeedForward<P>,
    second: Gemma4AudioFeedForward<P>,
    attention: Gemma4AudioAttention<P>,
    convolution: Gemma4AudioConvolution<P>,
    before: P,
    after: P,
    output: P,
}

impl Gemma4AudioLayer<ArraySpecification> {
    /// Describes one block under its physical layer index.
    fn specification(index: usize, hidden: usize, head_size: usize) -> Self {
        let prefix = format!("model.audio_tower.layers.{index}");
        Self {
            first: Gemma4AudioFeedForward::specification(&format!("{prefix}.feed_forward1"), hidden),
            second: Gemma4AudioFeedForward::specification(&format!("{prefix}.feed_forward2"), hidden),
            attention: Gemma4AudioAttention::specification(&format!("{prefix}.self_attn"), hidden, head_size),
            convolution: Gemma4AudioConvolution::specification(&format!("{prefix}.lconv1d"), hidden),
            before: parameter(&prefix, "norm_pre_attn", &[hidden]),
            after: parameter(&prefix, "norm_post_attn", &[hidden]),
            output: parameter(&prefix, "norm_out", &[hidden]),
        }
    }
}

impl<V: ArrayOperations> Gemma4AudioLayer<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies the residual updates and final normalization in release order.
    fn forward(&self, input: &V, context: &AudioContext<V>, compute_type: DataType) -> Result<V, ProgramError> {
        let residual = self.first.forward(input, compute_type)?;
        let normalized = normalize(&residual, &self.before, compute_type)?;
        let attention = self.attention.forward(&normalized, context, compute_type)?;
        let state = Add::add(&residual, &normalize(&attention, &self.after, compute_type)?)?;

        let state = self.convolution.forward(&state, compute_type)?;
        let state = self.second.forward(&state, compute_type)?;
        normalize(&state, &self.output, compute_type)
    }
}

/// One half-step update of a Conformer block.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioFeedForward<P: Parameter> {
    before: P,
    expand: Gemma4ClippedLinear<P>,
    contract: Gemma4ClippedLinear<P>,
    after: P,
}

impl Gemma4AudioFeedForward<ArraySpecification> {
    /// Describes the two projections and their surrounding normalization gains.
    fn specification(prefix: &str, hidden: usize) -> Self {
        Self {
            before: parameter(prefix, "pre_layer_norm", &[hidden]),
            expand: Gemma4ClippedLinear::specification(&format!("{prefix}.ffw_layer_1"), hidden, 4 * hidden, true),
            contract: Gemma4ClippedLinear::specification(&format!("{prefix}.ffw_layer_2"), 4 * hidden, hidden, true),
            after: parameter(prefix, "post_layer_norm", &[hidden]),
        }
    }
}

impl<V: ArrayOperations> Gemma4AudioFeedForward<V>
where
    V::Type: ArrayMemberType,
{
    /// Adds half of the normalized feed-forward output to the residual stream.
    fn forward(&self, input: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let state = normalize(input, &self.before, compute_type)?;
        let state = self.expand.forward(&state, compute_type)?;
        let state = self.contract.forward(&silu(&state)?, compute_type)?;
        Add::add(input, &scale(&normalize(&state, &self.after, compute_type)?, 0.5)?)
    }
}

/// Depthwise causal convolution with a gated input and a SiLU output.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioConvolution<P: Parameter> {
    before: P,
    start: Gemma4ClippedLinear<P>,
    kernel: P,
    after: P,
    end: Gemma4ClippedLinear<P>,
}

impl Gemma4AudioConvolution<ArraySpecification> {
    /// Describes the projections and five taps per channel.
    fn specification(prefix: &str, hidden: usize) -> Self {
        Self {
            before: parameter(prefix, "pre_layer_norm", &[hidden]),
            start: Gemma4ClippedLinear::specification(&format!("{prefix}.linear_start"), hidden, hidden * 2, true),
            kernel: parameter(prefix, "depthwise_conv1d", &[hidden, 1, 5]),
            after: parameter(prefix, "conv_norm", &[hidden]),
            end: Gemma4ClippedLinear::specification(&format!("{prefix}.linear_end"), hidden, hidden, true),
        }
    }
}

impl<V: ArrayOperations> Gemma4AudioConvolution<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies each channel's taps to the preceding four inputs and the current one.
    fn forward(&self, input: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let shape = static_shape(input)?;
        let (time, hidden) = (shape[0], shape[1]);
        let state = rms_norm(input, Some(&self.before.convert_element_type(compute_type)?), 1e-6)?;

        // Round the GLU product once before the depthwise convolution. The sigmoid stays in single precision.
        let state = self.start.forward(&state, compute_type)?.convert_element_type(DataType::F32)?;
        let gate = state.slice_axis(1, hidden, 2 * hidden, 1)?.logistic()?;
        let state = Mul::mul(&state.slice_axis(1, 0, hidden, 1)?, &gate)?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?;

        // Checkpoint taps run from oldest to newest. Accumulate the depthwise product in single precision.
        let zero = state.index_axis(0, 0, false)?.index_axis(0, 0, false)?.zero_like()?;
        let padded = state.pad(&zero, &[4, 0], &[0; 2], &[0; 2])?;
        let taps = self
            .kernel
            .reshape([hidden, 5])?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?;
        let mut convolved = state.zero_like()?;
        for offset in 0..5 {
            let frame = padded.slice_axis(0, offset, offset + time, 1)?;
            let coefficient = taps.index_axis(1, offset, false)?;
            convolved = Add::add(&convolved, &Mul::mul(&frame, &coefficient)?)?;
        }

        let state = normalize(&convolved.convert_element_type(compute_type)?, &self.after, compute_type)?;
        let output = self.end.forward(&silu(&state)?, compute_type)?;
        Add::add(input, &output)
    }
}

/// Local multi-head attention with learned per-channel scales and sinusoidal relative keys.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4AudioAttention<P: Parameter> {
    query: Gemma4ClippedLinear<P>,
    key: Gemma4ClippedLinear<P>,
    value: Gemma4ClippedLinear<P>,
    output: Gemma4ClippedLinear<P>,
    relative_key: P,
    scale: P,
}

impl Gemma4AudioAttention<ArraySpecification> {
    /// Describes all attention projections and the shared per-head scale.
    fn specification(prefix: &str, hidden: usize, head_size: usize) -> Self {
        Self {
            query: Gemma4ClippedLinear::specification(&format!("{prefix}.q_proj"), hidden, hidden, true),
            key: Gemma4ClippedLinear::specification(&format!("{prefix}.k_proj"), hidden, hidden, true),
            value: Gemma4ClippedLinear::specification(&format!("{prefix}.v_proj"), hidden, hidden, true),
            output: Gemma4ClippedLinear::specification(&format!("{prefix}.post"), hidden, hidden, true),
            relative_key: parameter(prefix, "relative_k_proj", &[hidden, hidden]),
            scale: ArraySpecification::new(
                format!("{prefix}.per_dim_scale"),
                ArrayType::new_static(DataType::F32, [head_size]),
            ),
        }
    }
}

impl<V: ArrayOperations> Gemma4AudioAttention<V>
where
    V::Type: ArrayMemberType,
{
    /// Groups queries by block and pairs each block with just its own keys and the preceding block's keys.
    fn forward(&self, input: &V, context: &AudioContext<V>, compute_type: DataType) -> Result<V, ProgramError> {
        let shape = static_shape(input)?;
        let (time, hidden) = (shape[0], shape[1]);
        let blocks = time.div_ceil(12);
        let [head_size] = static_shape(&self.scale)?[..] else {
            return Err(ProgramError::InvalidArgument {
                message: "expected a vector of audio attention scales".to_string(),
            });
        };
        if head_size == 0 || !hidden.is_multiple_of(head_size) {
            return Err(ProgramError::InvalidArgument { message: "incompatible Gemma 4 audio head size".to_string() });
        }
        let heads = hidden / head_size;
        let padded = (blocks * 12 - time) as i64;

        let query = self.query.forward(input, compute_type)?.convert_element_type(DataType::F32)?;
        let query =
            query.pad(&context.zero, &[0; 2], &[padded, 0], &[0; 2])?.reshape([blocks, 12, heads, head_size])?;

        // The learned gain is the softplus rounded to the parameter precision before scaling the F32 query.
        let gain = self.scale.convert_element_type(compute_type)?.convert_element_type(DataType::F32)?;
        let gain = gain
            .log_add_exp(&gain.zero_like()?)?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?;
        let query = Mul::mul(&scale(&query, 1.0 / ((head_size as f64).sqrt() * LN_2))?, &gain)?;

        let windows = |projection: &Gemma4ClippedLinear<V>| {
            let values = projection.forward(input, compute_type)?.convert_element_type(DataType::F32)?;
            let values = values.pad(&context.zero, &[12, 0], &[padded, 0], &[0; 2])?.reshape([
                blocks + 1,
                12,
                heads,
                head_size,
            ])?;
            let previous = values.slice_axis(0, 0, blocks, 1)?;
            previous.concatenate_with([&values.slice_axis(0, 1, blocks + 1, 1)?], 1)
        };
        let keys = scale(&windows(&self.key)?, E.ln_1p() / LN_2)?;
        let content = V::einsum("bthd,bshd->bhts", [&query, &keys])?;

        // Row i stores scores for distances 12 through 0. Padding it to 25 and reading at stride 24 shifts its
        // first score to column i. The visibility mask excludes the remaining entries.
        let relative = linear(&context.positions, &self.relative_key, compute_type, DataType::F32)?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?
            .reshape([13, heads, head_size])?;
        let bias = V::einsum("bthd,rhd->bhtr", [&query, &relative])?
            .pad(&context.zero, &[0; 4], &[0, 0, 0, 12], &[0; 4])?
            .reshape([blocks, heads, 12 * 25])?
            .slice_axis(2, 0, 12 * 24, 1)?
            .reshape([blocks, heads, 12, 24])?;
        let scores = softcap(&Add::add(&content, &bias)?, 50.0)?;
        let visible = context.visible.broadcast_to([blocks, heads, 12, 24])?;
        let weights = scores.masked_softmax(&visible, 3)?;

        let output = V::einsum("bhts,bshd->bthd", [&weights, &windows(&self.value)?])?
            .reshape([blocks * 12, hidden])?
            .slice_axis(0, 0, time, 1)?;
        self.output.forward(&output, compute_type)
    }
}

/// Relative embeddings and causal windows shared by the layers of a single clip.
struct AudioContext<V> {
    zero: V,
    positions: V,
    visible: V,
}

impl<V: ArrayOperations> AudioContext<V>
where
    V::Type: ArrayMemberType,
{
    /// Builds 13 relative positions for the release projection and a 12-token window including the current key.
    fn new(input: &V) -> Result<Self, ProgramError> {
        let shape = static_shape(input)?;
        let blocks = shape[0].div_ceil(12);
        let half = shape[1] / 2;
        if half < 2 || !shape[1].is_multiple_of(2) {
            return Err(ProgramError::InvalidArgument {
                message: "expected an even audio attention width of at least four".to_string(),
            });
        }

        let zero = input
            .index_axis(0, 0, false)?
            .index_axis(0, 0, false)?
            .convert_element_type(DataType::F32)?
            .zero_like()?;

        // The reference stores the inverse timescales at model precision. Round them before multiplying by
        // the distance so the trigonometric functions also see the rounded angles.
        let compute_type = input.r#type().as_array_type()?.data_type();
        let grid = zero.broadcast_to([13, half])?;
        let distances = Sub::sub(&grid.fill_like(12f32)?, &grid.iota_like(0, DataType::F32)?)?;
        let frequencies = scale(&grid.iota_like(1, DataType::F32)?, -10000f64.ln() / (half - 1) as f64)?.exp()?;
        let angle =
            Mul::mul(&distances.convert_element_type(compute_type)?, &frequencies.convert_element_type(compute_type)?)?;
        let positions = angle.sin()?.concatenate_with([&angle.cos()?], 1)?;

        // A block's first 12 keys come from the previous block. The first block has none. The padded final
        // queries are discarded and cannot affect any earlier query. The reference window excludes distance 12.
        let grid = zero.broadcast_to([blocks, 1, 12, 24])?;
        let queries = grid.iota_like(2, DataType::I32)?;
        let keys = grid.iota_like(3, DataType::I32)?;
        let previous = Sub::sub(&keys, &keys.fill_like(12i32)?)?;
        let window = And::and(&keys.greater_than(&queries)?, &queries.greater_than_or_equal(&previous)?)?;
        let exists = keys
            .iota_like(0, DataType::I32)?
            .greater_than(&keys.zero_like()?)?
            .or(&previous.greater_than_or_equal(&previous.zero_like()?)?)?;
        let visible = And::and(&window, &exists)?;
        Ok(Self { zero, positions, visible })
    }
}

/// Names the weight matrix or vector of an audio component.
fn parameter(prefix: &str, name: &str, shape: &[usize]) -> ArraySpecification {
    ArraySpecification::new(format!("{prefix}.{name}.weight"), ArrayType::new_static(DataType::F32, shape.to_vec()))
}

/// Computes SiLU in single precision. The following projection rounds the product to the compute type.
fn silu<V: ArrayOperations>(input: &V) -> Result<V, ProgramError> {
    let input = input.convert_element_type(DataType::F32)?;
    Mul::mul(&input, &input.logistic()?)
}

/// Applies the release's clipping before RMS normalization and rounds the result to the working precision.
fn normalize<V: ArrayOperations>(input: &V, gain: &V, compute_type: DataType) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let clipped = input.clamp(&input.fill_like(-1e10f32)?, &input.fill_like(1e10f32)?)?;
    rms_norm(&clipped, Some(&gain.convert_element_type(compute_type)?), 1e-6)?.convert_element_type(compute_type)
}

/// Applies a periodic Hann window and a 512-point real Fourier transform to each 20 ms frame. The 128 triangular
/// filters have centers spaced uniformly on the HTK mel scale, with linear slopes in hertz.
fn log_mel_features(samples: &[f32], frames: usize) -> Vec<f32> {
    let window: [f32; 320] = std::array::from_fn(|index| (0.5 - 0.5 * (TAU * index as f64 / 320.0).cos()) as f32);
    let roots: [(f64, f64); 256] = std::array::from_fn(|index| (-TAU * index as f64 / 512.0).sin_cos());

    // Each frequency bin contributes to at most two bands. Collect only the nonzero coefficients once per clip.
    let edges: [f64; 130] =
        std::array::from_fn(|index| 700.0 * ((1.0 + 8000.0 / 700.0f64).powf(index as f64 / 129.0) - 1.0));
    let mut coefficients = Vec::new();
    for (band, triangle) in edges.windows(3).enumerate() {
        for bin in 0..=256 {
            let frequency = bin as f64 * 16000.0 / 512.0;
            let rising = (frequency - triangle[0]) / (triangle[1] - triangle[0]);
            let falling = (triangle[2] - frequency) / (triangle[2] - triangle[1]);
            let weight = rising.min(falling);
            if weight > 0.0 {
                coefficients.push((band, bin, weight));
            }
        }
    }

    let mut features = Vec::with_capacity(frames * 128);
    for frame in 0..frames {
        // Write directly in bit-reversed order for the in-place radix-two transform. The imaginary parts and the
        // 192 samples beyond the analysis window start at zero.
        let mut spectrum = [(0f64, 0f64); 512];
        for (index, gain) in window.iter().enumerate() {
            if let Some(sample) = (frame * 160 + index).checked_sub(160) {
                spectrum[index.reverse_bits() >> (usize::BITS - 9)].0 = f64::from(samples[sample] * gain);
            }
        }
        for stage in 1..=9 {
            let size = 1 << stage;
            for chunk in spectrum.chunks_exact_mut(size) {
                let (first, second) = chunk.split_at_mut(size / 2);
                for (index, (left, right)) in first.iter_mut().zip(second).enumerate() {
                    let (sine, cosine) = roots[index * (512 / size)];
                    let real = cosine * right.0 - sine * right.1;
                    let imaginary = sine * right.0 + cosine * right.1;
                    *right = (left.0 - real, left.1 - imaginary);
                    *left = (left.0 + real, left.1 + imaginary);
                }
            }
        }

        let magnitudes: [f64; 257] = std::array::from_fn(|bin| spectrum[bin].0.hypot(spectrum[bin].1));
        let mut energies = [0f64; 128];
        for &(band, bin, weight) in &coefficients {
            energies[band] += magnitudes[bin] * weight;
        }
        features.extend(energies.map(|energy| (energy + 1e-3).ln() as f32));
    }
    features
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Parameterized, Reduce, ReductionKind, Typed, differentiate_at};

    use super::*;
    use crate::DecoderInputs;
    use crate::gemma::decoder::Gemma4Decoder;
    use crate::sequences::insert_features;

    /// Distinguishes the query, key and value projections and gives calibration scalars ordered bounds.
    fn encoder(variant: Gemma4Variant) -> Gemma4AudioEncoder<Array> {
        Gemma4AudioEncoder::specification(&Gemma4Configuration::reduced(variant))
            .unwrap()
            .try_map_parameters(|parameter| {
                let name = parameter.name();
                let seed = match name.rsplit('.').nth(2) {
                    Some("q_proj") => 1,
                    Some("k_proj") => 2,
                    Some("v_proj") => 3,
                    _ => 0,
                };
                Array::from_fn_elements(parameter.r#type().clone(), |index| {
                    if name.ends_with("_min") {
                        Ok(-10.0)
                    } else if name.ends_with("_max") {
                        Ok(10.0)
                    } else {
                        Ok((((index * 13 + seed) % 29) as f32 - 14.0) / 32.0)
                    }
                })
            })
            .unwrap()
    }

    #[test]
    fn test_gemma_4_audio_from_samples() {
        assert!(matches!(
            Gemma4Audio::from_samples(Gemma4Variant::E2B, &[0.0; 160]),
            Err(ProgramError::InvalidArgument { message })
                if message == "a Gemma 4 mel frame requires at least 161 samples",
        ));
        assert!(matches!(
            Gemma4Audio::from_samples(Gemma4Variant::E4B, &[f32::NAN; 161]),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected between 1 and 480000 finite audio samples",
        ));
        assert!(matches!(
            Gemma4Audio::from_samples(Gemma4Variant::Moe26BA4B, &[0.0; 161]),
            Err(ProgramError::InvalidArgument { message }) if message == "this Gemma 4 variant does not accept audio",
        ));
    }

    #[test]
    fn test_gemma_4_audio_features() {
        // NumPy real FFT and a dense HTK filter bank, including the left-padded first frame.
        let samples = (0..801).map(|index| (index % 13) as f32 / 16.0 - 0.375).collect::<Vec<_>>();
        let clip = Gemma4Audio::from_samples(Gemma4Variant::E4B, &samples).unwrap();
        assert_eq!(static_shape(clip.features()).unwrap(), [5, 128]);
        let values = clip.features().elements::<f32>().unwrap();
        for (index, expected) in [(0, -6.907755), (37, 0.12666562), (219, -1.8462992), (639, -4.5944395)] {
            assert!((values[index] - expected).abs() < 1e-5, "{index}: {}", values[index]);
        }

        let clip = Gemma4Audio::from_samples(Gemma4Variant::Unified12B, &samples).unwrap();
        assert_eq!(static_shape(clip.features()).unwrap(), [2, 640]);
        let values = clip.features().elements::<f32>().unwrap();
        assert_eq!(values[..801], samples);
        assert_eq!(values[801..], [0.0; 479]);
    }

    #[test]
    fn test_gemma_4_audio_token_count() {
        assert_eq!(Gemma4Audio::from_samples(Gemma4Variant::E2B, &[0.0; 800]).unwrap().token_count(), 1);
        assert_eq!(Gemma4Audio::from_samples(Gemma4Variant::E2B, &[0.0; 801]).unwrap().token_count(), 2);
        assert_eq!(Gemma4Audio::from_samples(Gemma4Variant::Unified12B, &[0.0; 640]).unwrap().token_count(), 1);
        assert_eq!(Gemma4Audio::from_samples(Gemma4Variant::Unified12B, &[0.0; 641]).unwrap().token_count(), 2);
    }

    #[test]
    fn test_gemma_4_audio_encoder_specification() {
        for variant in [Gemma4Variant::E2B, Gemma4Variant::E4B, Gemma4Variant::Unified12B] {
            let configuration = Gemma4Configuration::new(variant);
            let specification = Gemma4AudioEncoder::specification(&configuration).unwrap();
            let (count, width) = if variant == Gemma4Variant::Unified12B { (1, 640) } else { (752, 1536) };
            assert_eq!(specification.parameter_count(), count);
            assert_eq!(specification.projection.name(), "model.embed_audio.embedding_projection.weight");
            assert_eq!(
                specification.projection.r#type(),
                &ArrayType::new_static(DataType::F32, [configuration.hidden_size(), width]),
            );
        }
        assert!(matches!(
            Gemma4AudioEncoder::specification(&Gemma4Configuration::new(Gemma4Variant::Dense31B)),
            Err(ProgramError::InvalidArgument { message }) if message == "this Gemma 4 variant does not accept audio",
        ));
    }

    #[test]
    fn test_gemma_4_audio_encoder_encode() {
        // PyTorch convolutions, dense relative attention and autograd with 14 tokens. At the block boundary, row
        // 12 loses sight of row 0. Transformers 5.14.1 agrees after converting its additive mask to a boolean
        // visibility mask before blocking. The reduced subsampler also needs a 64-column input projection.
        let features = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [53, 128]), |index| {
            Ok(((index * 13 % 29) as f32 - 14.0) / 32.0)
        })
        .unwrap();
        let encoder = encoder(Gemma4Variant::E2B);
        let output = encoder.encode(&features, DataType::F32).unwrap();
        assert_eq!(static_shape(&output).unwrap(), [14, 16]);
        let values = output.elements::<f32>().unwrap();
        for (index, expected) in [(0, 1.219362), (176, 1.8784298), (192, 1.5012656), (208, 1.5392587)] {
            assert!((values[index] - expected).abs() < 2e-5, "{index}: {}", values[index]);
        }

        // The same Transformers model in BF16. These channels distinguish rounding the GLU and SiLU
        // outputs from rounding their sigmoid first, and check the precision of the attention gain.
        let narrow = encoder.encode(&features, DataType::BF16).unwrap().to_f64s();
        assert_eq!([narrow[8], narrow[18], narrow[34]], [0.419921875, -0.0634765625, -0.04736328125]);

        let gradients = differentiate_at(encoder)
            .with_captures(features)
            .gradient(|encoder, features| encoder.encode(&features, DataType::F32)?.reduce(&[0, 1], ReductionKind::Sum))
            .unwrap();
        let tower = gradients.tower.unwrap();
        for (gradient, expected) in [
            (&tower.first.kernel, -0.14305542),
            (&tower.layers[0].attention.relative_key, -0.06471317),
            (&tower.layers[0].convolution.kernel, -0.868887),
            (&gradients.projection, -6.041483),
        ] {
            let actual = gradient.elements::<f32>().unwrap()[0];
            assert!((actual - expected).abs() < 2e-4, "{actual} differs from {expected}");
        }
    }

    #[test]
    fn test_gemma_4_audio_encoder_encode_unified() {
        let encoder = encoder(Gemma4Variant::Unified12B);
        let clip = Gemma4Audio::from_samples(Gemma4Variant::Unified12B, &[1.0; 640]).unwrap();
        let output = encoder.encode(clip.features(), DataType::BF16).unwrap();
        assert_eq!(output.r#type().data_type(), DataType::BF16);
        let values = output.converted_to(DataType::F32).unwrap().elements::<f32>().unwrap();
        assert_eq!(values[0], -15.0 / 32.0);

        assert!(matches!(
            encoder.encode(&output, DataType::F32),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected `f32` audio features of shape `[1..=750, 640]` and `f32` or `bf16` computation",
        ));
    }

    #[test]
    fn test_gemma_4_audio_encoder_encode_decoder_inputs() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E2B).with_compute_type(DataType::BF16).unwrap();
        let decoder = Gemma4Decoder::random(&configuration, 42).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let encoder = encoder(configuration.variant());

        // The audio position keeps its padding identifier for the per-layer embeddings. Audio is causal, so
        // changing the clip must leave the first prediction untouched.
        let inputs = DecoderInputs::new(
            Array::matrix(1, 3, vec![1i32, 0, 2]).unwrap(),
            Array::matrix(1, 3, vec![0i32, 1, 2]).unwrap(),
            Array::matrix(1, 3, vec![0i32; 3]).unwrap(),
            Array::matrix(1, 3, vec![true; 3]).unwrap(),
        );
        let embeddings = model.embed(inputs.tokens()).unwrap();
        let predict = |samples| {
            let clip = Gemma4Audio::from_samples(configuration.variant(), samples).unwrap();
            let features = encoder.encode(clip.features(), configuration.compute_type()).unwrap();
            let merged = insert_features(&embeddings, &features, 0, 1..2).unwrap();
            let hidden = model.hidden_states(&inputs, Some(&merged), None).unwrap();
            model.project(&hidden).unwrap().elements::<f32>().unwrap()
        };

        let silence = predict(&[0.0; 640]);
        let pulse = predict(&[1.0; 640]);
        let width = configuration.vocabulary_size();
        assert_eq!(&silence[..width], &pulse[..width]);
        assert_ne!(&silence[2 * width..], &pulse[2 * width..]);
    }

    #[test]
    fn test_audio_context_new() {
        // Transformers 5.14.1 with BF16 buffers, width eight and relative distances 12 and 11.
        let input = Array::matrix(1, 8, vec![0f32; 8]).unwrap().converted_to(DataType::BF16).unwrap();
        let positions = AudioContext::new(&input).unwrap().positions.to_f64s();
        assert_eq!([positions[5], positions[9]], [0.8515625, 0.490234375]);
    }
}
