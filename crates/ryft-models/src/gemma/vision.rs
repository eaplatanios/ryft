//! Image and video frame processing for Gemma 4.
//!
//! Prepare each RGB image or sampled frame with [`Gemma4Image::from_rgb`]. Reserve [`Gemma4Image::token_count`]
//! consecutive positions in the conversation. Pass the [pixels](Gemma4Image::pixels) to [`Gemma4VisionEncoder::encode`]
//! and use [`Gemma4Media`](crate::gemma::Gemma4Media) to replace the placeholder embeddings and group the positions
//! belonging to each frame for the decoder's attention mask.
//!
//! The processor keeps the actual rectangular patch grid. Its two dimensions determine the factorized position
//! embeddings, the axial rotary angles and the pooling groups without padding the image to the token budget.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{Add, Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, Mul, Parameter, ProgramError, Sub};
use ryft_macros::Parameterized;

use crate::gemma::configuration::{Gemma4Configuration, Gemma4Variant};
use crate::gemma::projections::Gemma4ClippedLinear;
use crate::layers::{gelu, image_attention, layer_norm, linear, project, rms_norm, scale, static_shape};
use crate::parameters::specification;

/// Side length in pixels of the square that contributes one decoder token.
const TOKEN_SIZE: usize = 48;

/// An unpadded Gemma 4 image or video frame ready for upload to a backend.
#[derive(Clone, Debug)]
pub struct Gemma4Image {
    /// Resized `F32` pixels of shape `[height, width, 3]` in row-major RGB order with values in `[0, 1]`.
    pixels: Array,

    /// Number of decoder positions that the image occupies, one per `48 × 48` tile.
    token_count: usize,
}

impl Gemma4Image {
    /// Resizes interleaved RGB bytes with an antialiased bicubic filter. Each side is rounded down to a multiple of 48
    /// pixels after scaling to the area budget, with at least one token along each axis. The actual token count depends
    /// on the aspect ratio. Supported values of `maximum_tokens` are 70, 140, 280, 560 and 1120. For video, use the
    /// same budget and resolution for each frame.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for empty or inconsistent dimensions, an unsupported budget or an array error.
    pub fn from_rgb(width: usize, height: usize, pixels: &[u8], maximum_tokens: usize) -> Result<Self, ProgramError> {
        if pixels.is_empty() || width.checked_mul(height).and_then(|area| area.checked_mul(3)) != Some(pixels.len()) {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected a non-empty `{width} × {height}` RGB image but got {} bytes", pixels.len()),
            });
        }
        if !matches!(maximum_tokens, 70 | 140 | 280 | 560 | 1120) {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected a Gemma 4 image budget of 70, 140, 280, 560 or 1120 but got {maximum_tokens}"
                ),
            });
        }

        let factor = ((maximum_tokens * TOKEN_SIZE.pow(2)) as f64 / (width * height) as f64).sqrt();
        let columns = ((width as f64 * factor / TOKEN_SIZE as f64) as usize).clamp(1, maximum_tokens);
        let rows = ((height as f64 * factor / TOKEN_SIZE as f64) as usize).clamp(1, maximum_tokens);
        let target_width = columns * TOKEN_SIZE;
        let target_height = rows * TOKEN_SIZE;

        let resized = resize(width, height, pixels, target_width, target_height);
        let pixels =
            Array::from_fn_elements(ArrayType::new_static(DataType::F32, [target_height, target_width, 3]), |index| {
                Ok(resized[index] as f32 * (1.0 / 255.0))
            })?;
        Ok(Self { pixels, token_count: rows * columns })
    }

    /// Returns the resized `F32` image with shape `[height, width, 3]` and channel values in `[0, 1]`.
    #[inline]
    pub fn pixels(&self) -> &Array {
        &self.pixels
    }

    /// Returns the number of consecutive decoder positions that the encoded image occupies.
    #[inline]
    pub fn token_count(&self) -> usize {
        self.token_count
    }
}

/// Physical vision parameters for a Gemma 4 release. All variants project their visual features into the text decoder's
/// embedding space. The Unified model projects merged patches directly. The other variants first contextualize 16-pixel
/// patches with a bidirectional transformer and pool each three-by-three neighborhood.
///
/// Keep the calibration bounds and standardization buffers fixed when training the encoder.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4VisionEncoder<P: Parameter> {
    /// Projection of flattened RGB patches to the encoder width.
    patch_projection: P,

    /// Learned position embeddings of each patch row and column.
    positions: P,

    /// Transformer tower or the normalization of the direct Unified patch embedding.
    backbone: Gemma4VisionBackbone<P>,

    /// Projection of shape `[hidden_size, width]` from visual features into the text embedding space.
    embedding_projection: P,
}

impl Gemma4VisionEncoder<ArraySpecification> {
    /// Describes the vision parameters using release array names and `F32` master values. Reduced configurations keep
    /// the patch sizes and position layouts but reduce the channel counts and layer count.
    pub fn specification(configuration: &Gemma4Configuration) -> Self {
        let output = configuration.hidden_size();
        match (configuration.variant(), configuration.is_reduced()) {
            (Gemma4Variant::E2B | Gemma4Variant::E4B, false) => Self::tower(768, 3072, 64, 16, output, true),
            (Gemma4Variant::E2B | Gemma4Variant::E4B, true) => Self::tower(8, 16, 4, 1, output, true),
            (Gemma4Variant::Unified12B, reduced) => Self::unified(if reduced { 8 } else { 3840 }, output),
            (Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B, false) => {
                Self::tower(1152, 4304, 72, 27, output, false)
            }
            (Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B, true) => Self::tower(8, 16, 4, 1, output, false),
        }
    }

    /// Constructs a tower whose width is a multiple of the head size. The smaller towers use calibrated projections and
    /// the larger towers use standardization after pooling.
    fn tower(
        hidden: usize,
        intermediate: usize,
        head_size: usize,
        layer_count: usize,
        output: usize,
        clipped: bool,
    ) -> Self {
        let prefix = "model.vision_tower";
        let layers = (0..layer_count)
            .map(|index| Gemma4VisionLayer::specification(index, hidden, intermediate, head_size, clipped))
            .collect();
        let standardization = (!clipped)
            .then(|| (specification(prefix, "std_bias", &[hidden]), specification(prefix, "std_scale", &[hidden])));
        Self {
            patch_projection: specification(prefix, "patch_embedder.input_proj.weight", &[hidden, 16 * 16 * 3]),
            positions: specification(prefix, "patch_embedder.position_embedding_table", &[2, 10_240, hidden]),
            backbone: Gemma4VisionBackbone::Tower { layers, standardization },
            embedding_projection: specification("model.embed_vision", "embedding_projection.weight", &[output, hidden]),
        }
    }

    /// Constructs the direct patch embedding used by Gemma 4 Unified.
    fn unified(hidden: usize, output: usize) -> Self {
        let prefix = "model.vision_embedder";
        let patch = TOKEN_SIZE * TOKEN_SIZE * 3;
        let normalization = |name: &str, width| {
            (
                specification(prefix, &format!("{name}.weight"), &[width]),
                specification(prefix, &format!("{name}.bias"), &[width]),
            )
        };
        Self {
            patch_projection: specification(prefix, "patch_dense.weight", &[hidden, patch]),
            positions: specification(prefix, "pos_embedding", &[1120, 2, hidden]),
            backbone: Gemma4VisionBackbone::Unified {
                input_norm: normalization("patch_ln1", patch),
                bias: specification(prefix, "patch_dense.bias", &[hidden]),
                output_norm: normalization("patch_ln2", hidden),
                position_norm: normalization("pos_norm", hidden),
            },
            embedding_projection: specification("model.embed_vision", "embedding_projection.weight", &[output, hidden]),
        }
    }
}

impl<V: ArrayOperations> Gemma4VisionEncoder<V>
where
    V::Type: ArrayMemberType,
{
    /// Encodes one resized image or frame of shape `[height, width, 3]` in row-major RGB order with `F32` values in
    /// `[0, 1]`. Returns `[height / 48 * width / 48, hidden_size]` embeddings in raster order at `compute_type`. The
    /// same operations run on host arrays and on values under differentiation or compilation.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if either side is empty or indivisible by 48, the image exceeds 1120 tokens, pixels
    /// are not `F32`, the compute type is neither `F32` nor `BF16`, or an array operation fails.
    pub fn encode(&self, pixels: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let shape = static_shape(pixels)?;
        let (rows, columns) = match shape.as_slice() {
            &[height, width, 3] if height.is_multiple_of(TOKEN_SIZE) && width.is_multiple_of(TOKEN_SIZE) => {
                (height / TOKEN_SIZE, width / TOKEN_SIZE)
            }
            _ => (0, 0),
        };
        if !matches!(rows.checked_mul(columns), Some(1..=1120)) {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected a Gemma 4 image of 1 to 1120 complete `48 × 48` RGB tiles but got `{shape:?}`"
                ),
            });
        }
        let pixel_type = pixels.r#type().as_array_type()?.data_type();
        if pixel_type != DataType::F32 {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected normalized `f32` Gemma 4 pixels but got `{pixel_type}`"),
            });
        }
        if !matches!(compute_type, DataType::F32 | DataType::BF16) {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected `f32` or `bf16` for Gemma 4 vision but got `{compute_type}`"),
            });
        }

        let kernel = match self.backbone {
            Gemma4VisionBackbone::Tower { .. } => 3,
            Gemma4VisionBackbone::Unified { .. } => 1,
        };
        let side = TOKEN_SIZE / kernel;
        let height = rows * kernel;
        let width = columns * kernel;
        let patches = pixels.reshape([height, side, width, side, 3])?.transpose([0, 2, 1, 3, 4])?.reshape([
            height,
            width,
            side * side * 3,
        ])?;

        // Slice the position table to the image extent before splitting its axes. The two checkpoint layouts store the
        // axis dimension on opposite sides of the position dimension.
        let positions = |axis, channels| -> Result<V, ProgramError> {
            let table = self.positions.slice_axis(1 - axis, 0, width.max(height), 1)?;
            let horizontal = table.index_axis(axis, 0, false)?.slice_axis(0, 0, width, 1)?;
            let vertical = table.index_axis(axis, 1, false)?.slice_axis(0, 0, height, 1)?;
            Add::add(
                &horizontal.convert_element_type(compute_type)?,
                &vertical.convert_element_type(compute_type)?.reshape([height, 1, channels])?,
            )
        };
        let features = match &self.backbone {
            Gemma4VisionBackbone::Tower { layers, standardization } => {
                let patches = scale(&Sub::sub(&patches, &patches.fill_like(0.5f32)?)?, 2.0)?;
                let projected = project(&patches, &self.patch_projection, compute_type)?;
                let channels = static_shape(&projected)?[2];
                let mut hidden = Add::add(&projected, &positions(0, channels)?)?;
                let &[head] = static_shape(&layers[0].query_norm)?.as_slice() else {
                    return Err(ProgramError::InvalidArgument {
                        message: "expected a Gemma 4 vision query scale vector".to_string(),
                    });
                };
                let rotation = Rotation::new(&hidden, height, width, head, compute_type)?;
                for layer in layers {
                    hidden = layer.forward(&hidden, &rotation, compute_type)?;
                }

                // Pool in two spatial dimensions. Standardization subtracts a large bias, so the scaling and
                // subtraction stay in `F32` even when the transformer runs in `BF16`.
                let pooled = hidden
                    .convert_element_type(DataType::F32)?
                    .reshape([rows, kernel, columns, kernel, channels])?
                    .reduce_mean(&[1, 3])?
                    .convert_element_type(compute_type)?
                    .convert_element_type(DataType::F32)?;
                let pooled = scale(&pooled, (channels as f64).sqrt())?;
                match standardization {
                    Some((bias, gain)) => {
                        let buffer = |value: &V| {
                            value
                                .stop_gradient()?
                                .convert_element_type(compute_type)?
                                .convert_element_type(DataType::F32)
                        };
                        Mul::mul(&Sub::sub(&pooled, &buffer(bias)?)?, &buffer(gain)?)?
                    }
                    None => pooled,
                }
            }
            Gemma4VisionBackbone::Unified { input_norm, bias, output_norm, position_norm } => {
                let normalize = |input: &V, (gain, bias): &(V, V)| {
                    layer_norm(
                        &input.convert_element_type(compute_type)?,
                        &gain.convert_element_type(compute_type)?,
                        &bias.convert_element_type(compute_type)?,
                        1e-5,
                    )?
                    .convert_element_type(compute_type)
                };
                let patches = normalize(&patches, input_norm)?;
                let projected = linear(&patches, &self.patch_projection, compute_type, DataType::F32)?;
                let projected = Add::add(
                    &projected,
                    &bias.convert_element_type(compute_type)?.convert_element_type(DataType::F32)?,
                )?;
                let hidden = normalize(&projected, output_norm)?;
                normalize(&Add::add(&hidden, &positions(1, static_shape(&hidden)?[2])?)?, position_norm)?
            }
        };

        let normalized = rms_norm(&features.convert_element_type(compute_type)?, None, 1e-6)?;
        let output = linear(&normalized, &self.embedding_projection, compute_type, DataType::F32)?;
        output.reshape([rows * columns, static_shape(&output)?[2]])?.convert_element_type(compute_type)
    }
}

/// Parameters specific to either the transformer tower or the direct Unified projection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub enum Gemma4VisionBackbone<P: Parameter> {
    /// Bidirectional transformer layers and optional post-pooling bias and scale.
    Tower { layers: Vec<Gemma4VisionLayer<P>>, standardization: Option<(P, P)> },

    /// Affine normalization pairs and the dense bias for the merged patch projection.
    Unified { input_norm: (P, P), bias: P, output_norm: (P, P), position_norm: (P, P) },
}

/// A Gemma 4 vision transformer layer with bidirectional attention followed by a gated feed-forward block.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4VisionLayer<P: Parameter> {
    /// Normalization gain of the attention input.
    input_norm: P,

    /// Query projection.
    query: Gemma4ClippedLinear<P>,

    /// Query normalization gain shared across heads.
    query_norm: P,

    /// Key projection.
    key: Gemma4ClippedLinear<P>,

    /// Key normalization gain shared across heads.
    key_norm: P,

    /// Value projection.
    value: Gemma4ClippedLinear<P>,

    /// Projection of the concatenated heads back to the hidden width.
    output: Gemma4ClippedLinear<P>,

    /// Normalization gain of the attention output before the residual addition.
    attention_norm: P,

    /// Normalization gain of the feed-forward input.
    feed_forward_norm: P,

    /// Gate projection, activated by the tanh approximation of GELU.
    gate: Gemma4ClippedLinear<P>,

    /// Up projection multiplied by the activated gate.
    up: Gemma4ClippedLinear<P>,

    /// Down projection back to the hidden width.
    down: Gemma4ClippedLinear<P>,

    /// Normalization gain of the feed-forward output before the residual addition.
    output_norm: P,
}

impl Gemma4VisionLayer<ArraySpecification> {
    /// Describes the projections, normalization scales and optional clipping bounds for one physical layer.
    fn specification(index: usize, hidden: usize, intermediate: usize, head_size: usize, clipped: bool) -> Self {
        let prefix = format!("model.vision_tower.encoder.layers.{index}");
        let normalization = |name: &str, size| specification(&prefix, &format!("{name}.weight"), &[size]);
        let projection = |name: &str, input, output| {
            Gemma4ClippedLinear::specification(&format!("{prefix}.{name}"), input, output, clipped)
        };
        Self {
            input_norm: normalization("input_layernorm", hidden),
            query: projection("self_attn.q_proj", hidden, hidden),
            query_norm: normalization("self_attn.q_norm", head_size),
            key: projection("self_attn.k_proj", hidden, hidden),
            key_norm: normalization("self_attn.k_norm", head_size),
            value: projection("self_attn.v_proj", hidden, hidden),
            output: projection("self_attn.o_proj", hidden, hidden),
            attention_norm: normalization("post_attention_layernorm", hidden),
            feed_forward_norm: normalization("pre_feedforward_layernorm", hidden),
            gate: projection("mlp.gate_proj", hidden, intermediate),
            up: projection("mlp.up_proj", hidden, intermediate),
            down: projection("mlp.down_proj", intermediate, hidden),
            output_norm: normalization("post_feedforward_layernorm", hidden),
        }
    }
}

impl<V: ArrayOperations> Gemma4VisionLayer<V>
where
    V::Type: ArrayMemberType,
{
    /// Normalizes the inputs and outputs of both residual branches. The query and key additionally receive a learned
    /// normalization per head before rotation. The value has no gain or rotation.
    fn forward(&self, input: &V, rotation: &Rotation<V>, compute_type: DataType) -> Result<V, ProgramError> {
        let normalize = |value: &V, gain: Option<&V>| {
            let gain = gain.map(|gain| gain.convert_element_type(compute_type)).transpose()?;
            rms_norm(value, gain.as_ref(), 1e-6)?.convert_element_type(compute_type)
        };
        let hidden = normalize(input, Some(&self.input_norm))?;
        let shape = static_shape(&hidden)?;
        let tokens = shape[0] * shape[1];
        let head = rotation.head;
        let heads = shape[2] / head;
        let project = |projection: &Gemma4ClippedLinear<V>, gain: Option<&V>| {
            let projected = projection.forward(&hidden, compute_type)?.reshape([tokens, heads, head])?;
            normalize(&projected, gain)
        };
        let query = rotation.apply(&project(&self.query, Some(&self.query_norm))?)?;
        let key = rotation.apply(&project(&self.key, Some(&self.key_norm))?)?;
        let value = project(&self.value, None)?;

        let context = image_attention(&query, &key, &value, compute_type, 1.0)?.reshape(shape)?;
        let attention = self.output.forward(&context, compute_type)?;
        let residual = Add::add(input, &normalize(&attention, Some(&self.attention_norm))?)?;

        let hidden = normalize(&residual, Some(&self.feed_forward_norm))?;
        let gate = self.gate.forward(&hidden, compute_type)?;
        let gate = gelu(&gate.convert_element_type(DataType::F32)?, true)?.convert_element_type(compute_type)?;
        let up = self.up.forward(&hidden, compute_type)?;
        let output = self.down.forward(&Mul::mul(&gate, &up)?, compute_type)?;
        Add::add(&residual, &normalize(&output, Some(&self.output_norm))?)
    }
}

/// Axial rotation shared by all layers of an image. Each rotary pair has one angle per spatial coordinate.
struct Rotation<V> {
    /// Width of each attention head.
    head: usize,

    /// Cosines of the angles, of shape `[tokens, 1, 2, head / 4]`, for columns and then rows.
    cosine: V,

    /// Sines of the angles, of the same shape as the cosines.
    sine: V,
}

impl<V: ArrayOperations> Rotation<V>
where
    V::Type: ArrayMemberType,
{
    /// Makes a row-major grid of angles for frequencies `100^(-4i/head)`. Columns rotate the first half of each head
    /// and rows rotate the second half.
    fn new(input: &V, height: usize, width: usize, head: usize, compute_type: DataType) -> Result<Self, ProgramError> {
        let channels = static_shape(input)?[2];
        if head == 0 || !head.is_multiple_of(4) || !channels.is_multiple_of(head) {
            return Err(ProgramError::InvalidArgument {
                message: format!("cannot rotate Gemma 4 vision heads of size {head} in {channels} channels"),
            });
        }

        let quarter = head / 4;
        let grid = input.slice_axis(2, 0, quarter, 1)?;
        let indices = grid.iota_like(2, DataType::F32)?;
        let frequencies = scale(&indices, -100f64.ln() / quarter as f64)?.exp()?;
        let columns = Mul::mul(&grid.iota_like(1, DataType::F32)?, &frequencies)?;
        let rows = Mul::mul(&grid.iota_like(0, DataType::F32)?, &frequencies)?;
        let angles = columns.concatenate_with([&rows], 2)?.reshape([height * width, 1, 2, quarter])?;
        Ok(Self {
            head,
            cosine: angles.cos()?.convert_element_type(compute_type)?,
            sine: angles.sin()?.convert_element_type(compute_type)?,
        })
    }

    /// Rotates the two halves of each spatial axis as real and imaginary components.
    fn apply(&self, input: &V) -> Result<V, ProgramError> {
        let shape = static_shape(input)?;
        let components = input.reshape([shape[0], shape[1], 2, 2, self.head / 4])?;
        let real = components.index_axis(3, 0, false)?;
        let imaginary = components.index_axis(3, 1, false)?;
        let rotated_real = Sub::sub(&Mul::mul(&real, &self.cosine)?, &Mul::mul(&imaginary, &self.sine)?)?;
        let rotated_imaginary = Add::add(&Mul::mul(&imaginary, &self.cosine)?, &Mul::mul(&real, &self.sine)?)?;
        rotated_real.concatenate_with([&rotated_imaginary], 3)?.reshape(shape)
    }
}

/// Resizes interleaved RGB pixels, rounding to bytes between the horizontal and vertical passes.
fn resize(width: usize, height: usize, pixels: &[u8], target_width: usize, target_height: usize) -> Vec<u8> {
    if width == target_width && height == target_height {
        return pixels.to_vec();
    }

    // Every source row uses the same horizontal coefficients. A vertical coefficient is needed only once, so generate
    // it as its row enters the sum.
    let (horizontal_bits, horizontal) = bicubic_filters(width, target_width);
    let horizontal = horizontal.map(|(start, weights)| (start, weights.collect::<Vec<_>>())).collect::<Vec<_>>();
    let (vertical_bits, vertical) = bicubic_filters(height, target_height);
    let round = |sum: i64, bits: u32| ((sum + (1 << (bits - 1))) >> bits).clamp(0, 255) as u8;

    let pixels = pixels.as_chunks::<3>().0;
    let filter_row = |position: usize, row: &mut [u8]| {
        let source = &pixels[position * width..][..width];
        for (pixel, (offset, taps)) in row.as_chunks_mut::<3>().0.iter_mut().zip(&horizontal) {
            let mut rgb = [0i64; 3];
            for (sample, tap) in source[*offset..].iter().zip(taps) {
                for channel in 0..3 {
                    rgb[channel] += sample[channel] as i64 * tap;
                }
            }
            *pixel = rgb.map(|sum| round(sum, horizontal_bits));
        }
    };

    // Adjacent vertical filters overlap. Cache one filter's worth of horizontally resized rows, capped at the output
    // height. On extremely tall inputs, recompute any evicted rows that the next filter needs.
    let stride = target_width * 3;
    let rows = (4 * height.div_ceil(target_height)).min(height).min(target_height);
    let mut cache = vec![(usize::MAX, vec![0u8; stride]); rows];
    let mut sums = vec![0i64; stride];
    let mut output = Vec::with_capacity(target_height * stride);
    for (start, weights) in vertical {
        sums.fill(0);
        for (position, weight) in (start..).zip(weights) {
            let (cached, row) = &mut cache[position % rows];
            if *cached != position {
                filter_row(position, row);
                *cached = position;
            }

            for (sum, byte) in sums.iter_mut().zip(row) {
                *sum += weight * *byte as i64;
            }
        }
        output.extend(sums.iter().map(|&sum| round(sum, vertical_bits)));
    }
    output
}

/// Returns the fixed-point precision and, for each output pixel, the first source pixel and the coefficients of the
/// antialiased bicubic filter. Generate the coefficients lazily so the vertical pass can consume them without storing a
/// table proportional to the input height.
fn bicubic_filters(source: usize, target: usize) -> (u32, impl Iterator<Item = (usize, impl Iterator<Item = i64>)>) {
    let ratio = source as f64 / target as f64;
    let radius = ratio.max(1.0);
    let weights = move |center: f64| {
        let start = (center - 2.0 * radius + 0.5) as usize;
        let end = ((center + 2.0 * radius + 0.5) as usize).min(source);
        let taps = (start..end).map(move |position| {
            let distance = (position as f64 + 0.5 - center).abs() / radius;
            if distance < 1.0 {
                1.0 + distance * distance * (1.5 * distance - 2.5)
            } else {
                -0.5 * (distance - 1.0) * (distance - 2.0).powi(2)
            }
        });
        (start, taps)
    };

    // PyTorch selects one precision for the entire axis. Normalize at the edges before finding the largest coefficient
    // that must fit in a signed 16-bit integer.
    let mut maximum = 0f64;
    let mut filters = Vec::with_capacity(target);
    for index in 0..target {
        let center = (index as f64 + 0.5) * ratio;
        let (_, taps) = weights(center);
        let (total, peak) = taps.fold((0.0, 0f64), |(sum, peak), tap| (sum + tap, peak.max(tap)));
        maximum = maximum.max(peak / total);
        filters.push((center, total));
    }

    let mut bits = 0;
    while bits < 22 && (maximum * (2 << bits) as f64).round() <= i16::MAX as f64 {
        bits += 1;
    }

    let filters = filters.into_iter().map(move |(center, total)| {
        let (start, taps) = weights(center);
        (start, taps.map(move |weight| (weight / total * (1 << bits) as f64).round() as i64))
    });
    (bits, filters)
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use pretty_assertions::assert_eq;
    use ryft_core::{Parameterized, Reduce, ReductionKind, Typed, differentiate_at};
    use ryft_sequences::renderers::RenderedConversation;

    use crate::gemma::decoder::Gemma4Decoder;
    use crate::gemma::media::Gemma4Media;

    use super::*;

    /// Seeding each array by checkpoint name distinguishes the different projections and supplies ordered calibration
    /// bounds in both Ryft and the reference encoders.
    fn encoder(variant: Gemma4Variant) -> Gemma4VisionEncoder<Array> {
        Gemma4VisionEncoder::specification(&Gemma4Configuration::reduced(variant))
            .try_map_parameters(|parameter| {
                let name = parameter.name();
                let seed = name.bytes().map(usize::from).sum::<usize>();
                let base = if name.ends_with("_min") {
                    -0.8
                } else if name.ends_with("_max") {
                    0.8
                } else if name.ends_with("std_scale") || name.ends_with(".weight") && parameter.r#type().rank() == 1 {
                    1.0
                } else {
                    0.0
                };
                Array::from_fn_elements(parameter.r#type().clone(), |index| {
                    let value = ((index % 97 * 31 + index / 7 + seed) % 97) as f32 - 48.0;
                    Ok(base + value / 400.0)
                })
            })
            .unwrap()
    }

    #[test]
    fn test_gemma_4_image_from_rgb() {
        let image = Gemma4Image::from_rgb(1, 1, &[0, 128, 255], 70).unwrap();
        assert_eq!(&image.pixels.elements::<f32>().unwrap()[..3], &[0.0, 128.0 / 255.0, 1.0]);
        assert!(matches!(
            Gemma4Image::from_rgb(2, 1, &[0; 3], 70),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a non-empty `2 × 1` RGB image but got 3 bytes"
        ));
        assert!(matches!(
            Gemma4Image::from_rgb(1, 1, &[0; 3], 71),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a Gemma 4 image budget of 70, 140, 280, 560 or 1120 but got 71"
        ));
    }

    #[test]
    fn test_gemma_4_image_pixels() {
        // FNV-1a fingerprints of the complete PyTorch 2.13.0 antialiased bicubic RGB outputs. The last image expands
        // horizontally and shrinks vertically, reusing rows across many cache wraps.
        for (width, height, shape, expected) in [
            (4, 2, [240, 528, 3], 0x835805c0cccda121),
            (600, 300, [240, 528, 3], 0xbb6237d5ac83c09f),
            (5, 16423, [3360, 48, 3], 0x16a0360c633be21e),
        ] {
            let bytes = (0..width * height * 3).map(|index| (index * 11) as u8).collect::<Vec<_>>();
            let image = Gemma4Image::from_rgb(width, height, &bytes, 70).unwrap();
            assert_eq!(image.pixels().r#type().as_ref(), &ArrayType::new_static(DataType::F32, shape));
            let fingerprint =
                image.pixels().elements::<f32>().unwrap().iter().fold(0xcbf29ce484222325u64, |hash, value| {
                    (hash ^ (value * 255.0).round() as u64).wrapping_mul(0x100000001b3)
                });
            assert_eq!(fingerprint, expected);
        }
    }

    #[test]
    fn test_gemma_4_image_token_count() {
        let image = Gemma4Image::from_rgb(1, 80, &[0; 240], 70).unwrap();
        assert_eq!(image.token_count(), 70);
    }

    #[test]
    fn test_gemma_4_vision_encoder_specification() {
        for (variant, parameters, channels) in [
            (Gemma4Variant::E2B, 659, 768),
            (Gemma4Variant::E4B, 659, 768),
            (Gemma4Variant::Unified12B, 10, 3840),
            (Gemma4Variant::Moe26BA4B, 356, 1152),
            (Gemma4Variant::Dense31B, 356, 1152),
        ] {
            let configuration = Gemma4Configuration::new(variant);
            let specification = Gemma4VisionEncoder::specification(&configuration);
            assert_eq!(specification.parameter_count(), parameters);
            assert_eq!(
                specification.embedding_projection.r#type(),
                &ArrayType::new_static(DataType::F32, [configuration.hidden_size(), channels])
            );
        }
    }

    #[test]
    fn test_gemma_4_vision_encoder_encode() {
        // Transformers 5.14.1 with `F32` and `BF16` parameters. Compare two channels of each output token and the `F32`
        // patch projection gradient norm for the sum of all channels. The rectangle tests both axes.
        let pixels = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [48, 96, 3]), |index| {
            Ok((index % 251) as f32 / 250.0)
        })
        .unwrap();
        for (variant, expected, expected_bf16, norm) in [
            (
                Gemma4Variant::E2B,
                [0.3219611, -0.1533464, 0.2757081, -0.0713160],
                [0.3203125, -0.15332031, 0.27929688, -0.068847656],
                24.759323,
            ),
            (
                Gemma4Variant::Unified12B,
                [-0.1174317, 0.1328637, -0.0982359, 0.1894914],
                [-0.11767578, 0.1328125, -0.09765625, 0.19042969],
                2.282263,
            ),
            (
                Gemma4Variant::Dense31B,
                [0.3514335, -0.0256432, 0.3195908, -0.0790564],
                [0.3515625, -0.024902344, 0.32226563, -0.07763672],
                16.310875,
            ),
        ] {
            let encoder = encoder(variant);
            let output = encoder.encode(&pixels, DataType::F32).unwrap();
            assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 16]));
            let values = output.elements::<f32>().unwrap();
            for (index, expected) in [0, 1, 16, 17].into_iter().zip(expected) {
                assert!((values[index] - expected).abs() < 2e-5, "{variant:?} at {index} got {}", values[index]);
            }

            let narrow = encoder.encode(&pixels, DataType::BF16).unwrap();
            assert_eq!(narrow.r#type().data_type(), DataType::BF16);
            let narrow = narrow.converted_to(DataType::F32).unwrap().elements::<f32>().unwrap();
            assert_eq!([narrow[0], narrow[1], narrow[16], narrow[17]], expected_bf16, "{variant:?}");

            let gradients = differentiate_at(encoder)
                .with_captures(pixels.clone())
                .gradient(|encoder, pixels| encoder.encode(&pixels, DataType::F32)?.reduce(&[0, 1], ReductionKind::Sum))
                .unwrap();
            let gradient = gradients.patch_projection.elements::<f32>().unwrap();
            let actual = gradient.iter().map(|value| value * value).sum::<f32>().sqrt();
            assert!((actual - norm).abs() < 2e-4, "{variant:?} got {actual}");
        }
    }

    #[test]
    fn test_gemma_4_vision_encoder_encode_invalid_pixels() {
        let pixels =
            Array::from_fn_elements(ArrayType::new_static(DataType::F32, [48, 49, 3]), |_| Ok(0.0f32)).unwrap();
        assert!(matches!(
            encoder(Gemma4Variant::E4B).encode(&pixels, DataType::F32),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a Gemma 4 image of 1 to 1120 complete `48 × 48` RGB tiles but got \
                    `[48, 49, 3]`"
        ));

        let bytes = Array::from_fn_elements(ArrayType::new_static(DataType::U8, [48, 48, 3]), |_| Ok(255u8)).unwrap();
        assert!(matches!(
            encoder(Gemma4Variant::E4B).encode(&bytes, DataType::F32),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected normalized `f32` Gemma 4 pixels but got `u8`",
        ));

        let pixels =
            Array::from_fn_elements(ArrayType::new_static(DataType::F32, [48, 48, 3]), |_| Ok(0.0f32)).unwrap();
        assert!(matches!(
            encoder(Gemma4Variant::E4B).encode(&pixels, DataType::F16),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected `f32` or `bf16` for Gemma 4 vision but got `f16`",
        ));
    }

    #[test]
    fn test_gemma_4_vision_encoder_encode_packed_documents() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let decoder = Gemma4Decoder::random(&configuration, 42).unwrap();
        let model = configuration.bind(&decoder).unwrap();
        let documents = [
            RenderedConversation::new(vec![1, 40, 2], vec![false; 3])
                .unwrap()
                .with_image_spans(once(1..2).collect())
                .unwrap(),
            RenderedConversation::new(vec![3], vec![false]).unwrap(),
        ];
        let (inputs, _, media) = Gemma4Media::pack(&documents, 4).unwrap();
        let embeddings = model.embed(inputs.tokens()).unwrap();
        let encoder = encoder(configuration.variant());
        let predict = |channel| {
            let pixels = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [48, 48, 3]), |index| {
                Ok(if index % 3 == channel { 1.0f32 } else { 0.0 })
            })
            .unwrap();
            let features = encoder.encode(&pixels, configuration.compute_type()).unwrap();
            let merged = media.insert(&embeddings, &[features], &[], &[]).unwrap();
            let hidden = model.hidden_states(&inputs, Some(&merged), Some(media.visual_groups())).unwrap();
            model.project(&hidden).unwrap().elements::<f32>().unwrap()
        };

        // With fixed tokens the image can affect a later prediction in its own document only.
        let red = predict(0);
        let blue = predict(2);
        let width = configuration.vocabulary_size();
        assert_eq!(&red[..width], &blue[..width]);
        assert_ne!(&red[2 * width..3 * width], &blue[2 * width..3 * width]);
        assert_eq!(&red[3 * width..], &blue[3 * width..]);
    }

    #[test]
    fn test_resize() {
        // Both vertical filters span more rows than the cache can hold. The expected bytes come from filtering the
        // whole image horizontally before applying the vertical filters.
        let bytes = (0..3 * 19 * 3).map(|index| (index * 11) as u8).collect::<Vec<_>>();
        assert_eq!(
            resize(3, 19, &bytes, 4, 2),
            [
                120, 133, 115, 124, 130, 131, 127, 120, 134, 125, 112, 122, 124, 117, 128, 134, 125, 116, 135, 130,
                122, 125, 129, 141
            ],
        );
    }
}
