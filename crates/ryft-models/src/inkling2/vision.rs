//! Inkling 2 maps a still image to one decoder input per 40 × 40 pixel tile. Prepare the image with
//! [`Inkling2Image::from_pixels`] and use [`Inkling2Image::token_count`] for its
//! [`ContentPart::Image`](crate::ContentPart::Image). Load the vision weights separately from the text decoder
//! with [`Inkling2VisionConfiguration`]'s [`Importer`] implementation.
//!
//! [`Inkling2VisionEncoder::encode`] processes one image at a time so that patches in different images never attend
//! to each other. Pass its output to [`insert_features`](crate::sequences::insert_features) with the corresponding
//! [image span](crate::RenderedConversation::image_spans) after normalizing the text embeddings. Keeping the features
//! as ordinary arrays lets a trainer either reuse frozen features or differentiate through the encoder.
//! Use the combined embeddings with [full sequences](crate::inkling2::Inkling2Decoder::logits_from_embeddings)
//! or [incremental decoding](crate::inkling2::Inkling2Model::extend_from_embeddings).

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, Importer, import_arrays};
use ryft_core::{
    Add, Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, GatherMode, Mul, Parameter, ParameterPath,
    Parameterized, ProgramError, ReductionKind, Sub, Typed,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::inkling2::configuration::Inkling2Configuration;
use crate::layers::{gelu, layer_norm, linear, scale, static_shape};
use crate::sequences::{validate_array, validate_indices};

/// Width and height in pixels of one of the four patches merged into a decoder token.
const PATCH_SIZE: usize = 20;

/// Number of RGB components in a flattened patch.
const PATCH_WIDTH: usize = PATCH_SIZE * PATCH_SIZE * 3;

/// Dimensions of the Inkling 2 vision transformer and its projection to the text decoder. Mini and Small share the
/// same vision architecture up to the output width. Importing a configuration reads only the `model.visual.`
/// parameters as `f32` arrays that can serve as trainable master weights.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Inkling2VisionConfiguration {
    /// Width of a patch representation.
    hidden_size: usize,

    /// Number of independent attention heads.
    head_count: usize,

    /// Number of vision transformer layers.
    layer_count: usize,

    /// Side of the square position embedding grid.
    grid_size: usize,

    /// Width of each feature inserted into the decoder.
    output_size: usize,

    /// Precision of the linear projections and the residual stream.
    compute_type: DataType,
}

impl Inkling2VisionConfiguration {
    /// Selects the released 23-layer encoder with the output width and compute type of `decoder`.
    pub fn new(decoder: &Inkling2Configuration) -> Self {
        Self {
            hidden_size: 1024,
            head_count: 16,
            layer_count: 23,
            grid_size: 32,
            output_size: decoder.hidden_size(),
            compute_type: decoder.compute_type(),
        }
    }

    /// Selects one eight-channel layer for experiments. Keeps the patch sizes, position interpolation and
    /// decoder interface of the released encoder.
    pub fn reduced(decoder: &Inkling2Configuration) -> Self {
        Self { hidden_size: 8, head_count: 1, layer_count: 1, grid_size: 2, ..Self::new(decoder) }
    }
}

impl Importer<dyn ArrayCheckpoint + '_> for Inkling2VisionConfiguration {
    type Value = Array;
    type Parameters<P: Parameter> = Inkling2VisionEncoder<P>;

    fn import<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: F,
    ) -> Result<Inkling2VisionEncoder<P>, CheckpointError> {
        let specification = Inkling2VisionEncoder::specification(self);
        for parameter in specification.parameters() {
            let name = parameter.name();
            let descriptor =
                checkpoint.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
            let shape = parameter.r#type().static_dimensions().unwrap();
            if !matches!(descriptor.data_type(), DataType::BF16 | DataType::F32) || shape != descriptor.shape() {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: format!(
                        "expected a `bf16` or `f32` vision parameter with shape {shape:?} but got `{}` {:?}",
                        descriptor.data_type(),
                        descriptor.shape(),
                    ),
                });
            }
        }

        let count = checkpoint.arrays().iter().filter(|array| array.name().starts_with("model.visual.")).count();
        if count != specification.parameter_count() {
            return Err(CheckpointError::Import {
                message: format!("expected {} vision parameters but got {count}", specification.parameter_count()),
            });
        }

        import_arrays(
            specification,
            |parameter| Ok(checkpoint.read(parameter.name())?.converted_to(DataType::F32)?),
            place,
        )
    }
}

/// A preprocessed image, including the metadata needed to interpolate learned positions and rotate attention heads.
/// Move its arrays together using [`Parameterized`]. The learned position table stays in the encoder so its entries
/// receive gradients from every image that uses them.
#[derive(Clone, Debug, PartialEq, Eq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Image<P: Parameter> {
    /// Flattened RGB patches grouped in fours in tile order.
    patches: P,

    /// Four neighboring position indices per patch.
    indices: P,

    /// Bilinear weights corresponding to `indices`.
    weights: P,

    /// Cosines for consecutive pairs of channels, including the class token.
    cosines: P,

    /// Sines for the same pairs.
    sines: P,
}

impl Inkling2Image<Array> {
    /// Converts interleaved RGB or RGBA pixels in row-major order to the input of [`Inkling2VisionEncoder::encode`].
    /// Transparent pixels show an eight-pixel checkerboard. The processor pads the right and bottom edges to whole
    /// tiles before normalizing the channels.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an empty or inconsistent image, unsupported channel count or excessive size.
    pub fn from_pixels<const CHANNELS: usize>(
        configuration: &Inkling2VisionConfiguration,
        width: usize,
        height: usize,
        pixels: &[[u8; CHANNELS]],
    ) -> Result<Self, ProgramError> {
        if !matches!(CHANNELS, 3 | 4) || pixels.is_empty() || height.checked_mul(width) != Some(pixels.len()) {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected a non-empty RGB or RGBA image of shape [{height}, {width}]"),
            });
        }

        // A tile's four consecutive patch vectors are concatenated without a permutation by the output projection.
        let rows = height.div_ceil(2 * PATCH_SIZE);
        let columns = width.div_ceil(2 * PATCH_SIZE);
        let count = rows
            .checked_mul(columns)
            .and_then(|tiles| tiles.checked_mul(4))
            .filter(|&count| count <= isize::MAX as usize / (PATCH_WIDTH * size_of::<f32>()))
            .ok_or_else(|| ProgramError::InvalidArgument { message: "image patch storage is too large".to_string() })?;
        let pairs = configuration.hidden_size / configuration.head_count / 2;
        let mut patches = Vec::with_capacity(count * PATCH_WIDTH);
        let mut indices = Vec::with_capacity(count * 4);
        let mut weights = Vec::with_capacity(count * 4);

        // The class token at (0, 0) is never rotated. The patches have one-based coordinates.
        let mut cosines = vec![1.0f32; pairs];
        let mut sines = vec![0.0f32; pairs];
        let frequencies = (0..pairs / 2)
            .map(|index| 1.0 / 10000.0f32.powf(index as f32 / (pairs / 2) as f32))
            .collect::<Vec<_>>();

        for patch in 0..count {
            let row = patch / (4 * columns) * 2 + patch / 2 % 2;
            let column = patch / 4 % columns * 2 + patch % 2;
            for y in row * PATCH_SIZE..(row + 1) * PATCH_SIZE {
                for x in column * PATCH_SIZE..(column + 1) * PATCH_SIZE {
                    if y >= height || x >= width {
                        // The release uses -1 on the original byte scale, outside the range of real pixels.
                        patches.extend([-128.5f32 / 127.5; 3]);
                        continue;
                    }

                    let pixel = pixels[y * width + x];
                    let alpha = if CHANNELS == 4 { u32::from(pixel[3]) } else { 255 };
                    let background = if (y / 8 + x / 8).is_multiple_of(2) { 204 } else { 153 };
                    for &channel in &pixel[..3] {
                        let value = (u32::from(channel) * alpha + background * (255 - alpha) + 127) / 255;
                        patches.push((value as f32 - 127.5) / 127.5);
                    }
                }
            }

            let side = configuration.grid_size;
            for (y, vertical) in interpolation(row, 2 * rows, side) {
                for (x, horizontal) in interpolation(column, 2 * columns, side) {
                    indices.push((y * side + x) as i32);
                    weights.push(vertical * horizontal);
                }
            }

            // The first half of the pairs rotates along the horizontal axis, the second along the vertical axis.
            for coordinate in [column + 1, row + 1] {
                for frequency in &frequencies {
                    let (sine, cosine) = (coordinate as f32 * frequency).sin_cos();
                    cosines.push(cosine);
                    sines.push(sine);
                }
            }
        }

        Ok(Self {
            patches: Array::matrix(count, PATCH_WIDTH, patches)?,
            indices: Array::matrix(count, 4, indices)?,
            weights: Array::matrix(count, 4, weights)?,
            cosines: Array::matrix(count + 1, pairs, cosines)?,
            sines: Array::matrix(count + 1, pairs, sines)?,
        })
    }

    /// Returns the number of placeholders to request in the rendered conversation.
    pub fn token_count(&self) -> usize {
        Array::element_count(&self.patches.r#type()).unwrap() / (4 * PATCH_WIDTH)
    }
}

/// Vision transformer and the two projections that map a tile to a decoder input. The transformer operates on
/// 20 × 20 patches and a leading class token. Only patch outputs enter the projections.
#[derive(Clone, Debug, PartialEq, Eq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2VisionEncoder<P: Parameter> {
    patch_embedding: P,
    position_embedding: P,
    class_embedding: P,
    class_position: P,
    normalization: (P, P),
    layers: Vec<Inkling2VisionLayer<P>>,
    projection_input: P,
    projection_output: P,
}

impl Inkling2VisionEncoder<ArraySpecification> {
    /// Describes the `f32` master parameters in the order used by [`Inkling2VisionConfiguration`] for import.
    pub fn specification(configuration: &Inkling2VisionConfiguration) -> Self {
        let hidden = configuration.hidden_size;
        let expanded = 4 * hidden;
        let array = |name: &str, shape: &[usize]| {
            ArraySpecification::new(format!("model.visual.{name}"), ArrayType::new_static(DataType::F32, shape))
        };
        let normalization =
            |name: &str| (array(&format!("{name}.weight"), &[hidden]), array(&format!("{name}.bias"), &[hidden]));
        let layers = (0..configuration.layer_count)
            .map(|index| {
                let name = format!("backbone.layers.{index}");
                let projection = |suffix: &str, input, output| {
                    (
                        array(&format!("{name}.{suffix}.weight"), &[output, input]),
                        array(&format!("{name}.{suffix}.bias"), &[output]),
                    )
                };

                Inkling2VisionLayer {
                    attention_norm: normalization(&format!("{name}.ln_1")),
                    query: projection("self_attn.q_proj", hidden, hidden),
                    key: projection("self_attn.k_proj", hidden, hidden),
                    value: projection("self_attn.v_proj", hidden, hidden),
                    output: projection("self_attn.out_proj", hidden, hidden),
                    attention_scale: array(&format!("{name}.ls_1.gamma"), &[hidden]),
                    feed_forward_norm: normalization(&format!("{name}.ln_2")),
                    expansion: projection("mlp.c_fc", hidden, expanded),
                    contraction: projection("mlp.c_proj", expanded, hidden),
                    feed_forward_scale: array(&format!("{name}.ls_2.gamma"), &[hidden]),
                }
            })
            .collect();

        Self {
            patch_embedding: array("backbone.embeddings.patch_embedding.weight", &[hidden, PATCH_WIDTH]),
            position_embedding: array(
                "backbone.embeddings.position_embedding",
                &[configuration.grid_size.pow(2), hidden],
            ),
            class_embedding: array("backbone.embeddings.class_embedding", &[hidden]),
            class_position: array("backbone.embeddings.cls_position_embedding", &[hidden]),
            normalization: normalization("backbone.ln_pre"),
            layers,
            projection_input: array("proj_in.weight", &[expanded, expanded]),
            projection_output: array("proj_out.weight", &[configuration.output_size, expanded]),
        }
    }
}

impl<V: ArrayOperations> Inkling2VisionEncoder<V>
where
    V::Type: ArrayMemberType,
{
    /// Encodes one image into a matrix of shape `[tiles, decoder_width]` in the decoder's compute type. Attention
    /// includes the learned class token. The merger drops it and concatenates the four patches of each tile in
    /// raster order. The result replaces the corresponding normalized token embeddings without further normalization.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for inconsistent dimensions, compute types other than `bf16` and `f32`, or an
    /// array operation failure.
    pub fn encode(
        &self,
        configuration: &Inkling2VisionConfiguration,
        image: &Inkling2Image<V>,
    ) -> Result<V, ProgramError> {
        let hidden = configuration.hidden_size;
        let head_size = hidden / configuration.head_count;
        let compute_type = configuration.compute_type;
        if !matches!(compute_type, DataType::BF16 | DataType::F32) {
            return Err(ProgramError::InvalidArgument {
                message: format!("compute data type must be `bf16` or `f32` but got `{compute_type}`"),
            });
        }

        let shape = static_shape(&image.patches)?;
        if shape.len() != 2 || shape[0] == 0 || !shape[0].is_multiple_of(4) || shape[1] != PATCH_WIDTH {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected groups of four RGB patches of width {PATCH_WIDTH} but got {shape:?}"),
            });
        }

        let count = shape[0];
        let length = count + 1;
        let grid = configuration.grid_size.pow(2);
        validate_array(&image.patches, "patches", DataType::F32, &shape)?;
        validate_array(&image.indices, "position indices", DataType::I32, &[count, 4])?;
        validate_array(&image.weights, "interpolation weights", DataType::F32, &[count, 4])?;
        validate_array(&image.cosines, "cosines", DataType::F32, &[length, head_size / 2])?;
        validate_array(&image.sines, "sines", DataType::F32, &[length, head_size / 2])?;
        validate_indices(&image.indices, grid, "image position outside the learned grid")?;

        if self.layers.len() != configuration.layer_count
            || static_shape(&self.position_embedding)? != [grid, hidden]
            || static_shape(&self.projection_output)? != [configuration.output_size, 4 * hidden]
        {
            return Err(ProgramError::InvalidArgument {
                message: "image positions or vision encoder do not match the Inkling 2 configuration".to_string(),
            });
        }

        // Interpolate in full precision. The transformer sees both terms rounded to the compute type.
        let positions = self.position_embedding.gather_axis(&image.indices, 0, GatherMode::Clip)?;
        let positions = Mul::mul(
            &positions.convert_element_type(compute_type)?.convert_element_type(DataType::F32)?,
            &image.weights.reshape([count, 4, 1])?,
        )?
        .reduce(&[1], ReductionKind::Sum)?;

        let patches = linear(&image.patches, &self.patch_embedding, compute_type, DataType::F32)?;
        let patches =
            Add::add(&patches.convert_element_type(compute_type)?, &positions.convert_element_type(compute_type)?)?;
        let class = Add::add(
            &self.class_embedding.convert_element_type(compute_type)?,
            &self.class_position.convert_element_type(compute_type)?,
        )?;
        let embeddings = class.reshape([1, hidden])?.concatenate_with([&patches], 0)?;
        let mut states = normalize(&embeddings, &self.normalization, compute_type)?;

        let cosines = image.cosines.reshape([length, 1, head_size / 2])?;
        let sines = image.sines.reshape([length, 1, head_size / 2])?;
        for layer in &self.layers {
            states = layer.forward(configuration, &states, length, &cosines, &sines)?;
        }

        let merged = states.slice_axis(0, 1, length, 1)?.reshape([count / 4, 4 * hidden])?;
        let projected = linear(&merged, &self.projection_input, compute_type, DataType::F32)?;
        let activated =
            gelu(&projected.convert_element_type(compute_type)?.convert_element_type(DataType::F32)?, false)?;
        linear(&activated, &self.projection_output, compute_type, DataType::F32)?.convert_element_type(compute_type)
    }
}

/// The parameters of one bidirectional vision layer. Each affine transformation stores its weight before its bias.
#[derive(Clone, Debug, PartialEq, Eq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2VisionLayer<P: Parameter> {
    attention_norm: (P, P),
    query: (P, P),
    key: (P, P),
    value: (P, P),
    output: (P, P),
    attention_scale: P,
    feed_forward_norm: (P, P),
    expansion: (P, P),
    contraction: (P, P),
    feed_forward_scale: P,
}

impl<V: ArrayOperations> Inkling2VisionLayer<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies the attention and feed-forward residuals with separate learned channel scales.
    fn forward(
        &self,
        configuration: &Inkling2VisionConfiguration,
        states: &V,
        length: usize,
        cosines: &V,
        sines: &V,
    ) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type;
        let hidden = configuration.hidden_size;
        let heads = configuration.head_count;
        let head_size = hidden / heads;

        let input = normalize(states, &self.attention_norm, compute_type)?;
        let rotate = |projection: &(V, V)| {
            // Adjacent channel pairs rotate together. The class token's cosines and sines are one and zero.
            let channels = project(&input, projection, compute_type)?
                .reshape([length, heads, head_size])?
                .convert_element_type(DataType::F32)?;
            let even = channels.slice_axis(2, 0, head_size, 2)?;
            let odd = channels.slice_axis(2, 1, head_size, 2)?;
            let real = Sub::sub(&Mul::mul(&even, cosines)?, &Mul::mul(&odd, sines)?)?;
            let imaginary = Add::add(&Mul::mul(&even, sines)?, &Mul::mul(&odd, cosines)?)?;
            let pairs = [length, heads, head_size / 2, 1];
            real.reshape(pairs)?
                .concatenate_with([&imaginary.reshape(pairs)?], 3)?
                .reshape([length, heads, head_size])?
                .convert_element_type(compute_type)?
                .convert_element_type(DataType::F32)
        };
        let query = rotate(&self.query)?;
        let key = rotate(&self.key)?;
        let value = project(&input, &self.value, compute_type)?
            .reshape([length, heads, head_size])?
            .convert_element_type(DataType::F32)?;

        let scores = V::einsum("thd,shd->hts", [&query, &key])?.convert_element_type(compute_type)?;
        let probabilities = scale(&scores, 1.0 / (head_size as f64).sqrt())?
            .convert_element_type(DataType::F32)?
            .softmax(2)?
            .convert_element_type(compute_type)?
            .convert_element_type(DataType::F32)?;
        let context = V::einsum("hts,shd->thd", [&probabilities, &value])?.reshape([length, hidden])?;
        let attention = project(&context, &self.output, compute_type)?;
        let states =
            Add::add(states, &Mul::mul(&attention, &self.attention_scale.convert_element_type(compute_type)?)?)?;

        let input = normalize(&states, &self.feed_forward_norm, compute_type)?;
        let expansion = project(&input, &self.expansion, compute_type)?;
        let activation = gelu(&expansion.convert_element_type(DataType::F32)?, false)?;
        let output = project(&activation, &self.contraction, compute_type)?;
        Add::add(&states, &Mul::mul(&output, &self.feed_forward_scale.convert_element_type(compute_type)?)?)
    }
}

/// Returns both neighbors of a patch center along one grid axis. Border replication clamps each index independently
/// while retaining the original weights.
fn interpolation(index: usize, extent: usize, side: usize) -> [(usize, f32); 2] {
    let coordinate = (index as f32 + 0.5) * side as f32 / extent as f32 - 0.5;
    let lower = coordinate.floor();
    let fraction = coordinate - lower;
    [(lower as usize, 1.0 - fraction), (((lower + 1.0) as usize).min(side - 1), fraction)]
}

/// Normalizes one patch at a time with the release's fixed LayerNorm epsilon.
fn normalize<V: ArrayOperations>(input: &V, parameters: &(V, V), compute_type: DataType) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    layer_norm(
        input,
        &parameters.0.convert_element_type(compute_type)?,
        &parameters.1.convert_element_type(compute_type)?,
        1e-5,
    )?
    .convert_element_type(compute_type)
}

/// Adds the bias to the projection before rounding to the residual stream's precision.
fn project<V: ArrayOperations>(input: &V, parameters: &(V, V), compute_type: DataType) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let projection = linear(input, &parameters.0, compute_type, DataType::F32)?;
    let bias = parameters.1.convert_element_type(compute_type)?.convert_element_type(DataType::F32)?;
    Add::add(&projection, &bias)?.convert_element_type(compute_type)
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
    use ryft_core::{Reduce, differentiate_at};

    use crate::FloatingExpertProjector;
    use crate::inkling2::tests::{test_configuration, test_decoder, test_inputs};
    use crate::sequences::insert_features;

    use super::*;

    /// Provides deterministic weights for the scalar reference fixture. The full checkpoint name distinguishes
    /// otherwise identical projection shapes.
    fn encoder(configuration: &Inkling2VisionConfiguration) -> Inkling2VisionEncoder<Array> {
        Inkling2VisionEncoder::specification(configuration)
            .try_map_parameters(|parameter| {
                let name = parameter.name();
                let seed = name.bytes().map(usize::from).sum::<usize>();
                let gain = name.ends_with(".gamma") || name.contains(".ln_") && name.ends_with(".weight");

                Array::from_fn_elements(parameter.r#type().clone(), |index| {
                    let value = ((index * 17 + index / 5 * 13 + seed) % 29) as f32 - 14.0;
                    Ok(value * 0.01 + if gain { 1.0 } else { 0.0 })
                })
            })
            .unwrap()
    }

    #[test]
    fn test_inkling2_vision_configuration_new() {
        let configuration = Inkling2VisionConfiguration::new(&Inkling2Configuration::inkling_2_mini());
        assert_eq!(configuration.output_size, 2304);
        assert_eq!(configuration.head_count, 16);
        assert_eq!(configuration.layer_count, 23);
        assert_eq!(configuration.compute_type, DataType::BF16);
    }

    #[test]
    fn test_inkling2_vision_configuration_reduced() {
        let configuration = Inkling2VisionConfiguration::reduced(&test_configuration());
        assert_eq!(configuration.output_size, 32);
        assert_eq!(configuration.hidden_size, 8);
        assert_eq!(configuration.layer_count, 1);
        assert_eq!(configuration.compute_type, DataType::F32);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_inkling2_vision_configuration_import() {
        let configuration = Inkling2VisionConfiguration::reduced(&test_configuration());
        let specification = Inkling2VisionEncoder::specification(&configuration);
        let expected = encoder(&configuration);
        let mut arrays = specification
            .parameters()
            .zip(expected.parameters())
            .map(|(parameter, array)| (parameter.name().to_string(), array.converted_to(DataType::BF16).unwrap()))
            .collect::<Vec<_>>();
        arrays.push(("model.llm.norm.weight".to_string(), Array::scalar(1.0f32).unwrap()));

        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();
        let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "vision").unwrap();
        let actual = configuration.import(&checkpoint, |_, array| Ok(array)).unwrap();
        for (array, (_, stored)) in actual.parameters().zip(&arrays) {
            assert_eq!(array, &stored.converted_to(DataType::F32).unwrap());
        }

        // A bad shape at the end of the checkpoint prevents even the first placement.
        arrays[specification.parameter_count() - 1].1 = Array::scalar(0.0f32).unwrap();
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();
        let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "vision").unwrap();
        assert!(matches!(
            configuration.import::<Array, _>(&checkpoint, |_, _| panic!()),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "model.visual.proj_out.weight"
                    && message == "expected a `bf16` or `f32` vision parameter with shape [32, 32] but got `f32` []",
        ));
    }

    #[test]
    fn test_inkling2_image_from_pixels() {
        let configuration = Inkling2VisionConfiguration::reduced(&test_configuration());
        let mut pixels = vec![[0, 0, 0, 0]; 41];
        pixels[20] = [255, 0, 0, 255];
        pixels[40] = [0, 255, 0, 128];
        let image = Inkling2Image::from_pixels(&configuration, 41, 1, &pixels).unwrap();
        let patches = image.patches.elements::<f32>().unwrap();

        // Transparent pixels alternate between two checkerboard colors. The last patch of each tile is padding.
        assert_eq!(&patches[..3], &[0.6; 3]);
        assert_eq!(&patches[24..27], &[0.2; 3]);
        assert_eq!(&patches[PATCH_WIDTH..PATCH_WIDTH + 3], &[1.0, -1.0, -1.0]);
        assert_eq!(patches[3 * PATCH_WIDTH], -128.5 / 127.5);
        assert_eq!(&patches[4 * PATCH_WIDTH..4 * PATCH_WIDTH + 3], &[-51.5 / 127.5, 0.6, -51.5 / 127.5]);

        // At the left edge both taps address the first column. The next patch lies a quarter of the way across.
        assert_eq!(&image.indices.elements::<i32>().unwrap()[..8], &[0, 0, 2, 2, 0, 1, 2, 3]);
        assert_eq!(&image.weights.elements::<f32>().unwrap()[4..8], &[0.75, 0.25, 0.0, 0.0]);
        assert!(matches!(
            Inkling2Image::from_pixels(&configuration, 40, 1, &pixels),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected a non-empty RGB or RGBA image of shape [1, 40]",
        ));
    }

    #[test]
    fn test_inkling2_image_token_count() {
        let configuration = Inkling2VisionConfiguration::new(&Inkling2Configuration::inkling_2_small());
        let image = Inkling2Image::from_pixels(&configuration, 40, 81, &vec![[0; 3]; 81 * 40]).unwrap();
        assert_eq!(image.token_count(), 3);
    }

    #[test]
    fn test_inkling2_vision_encoder_specification() {
        for decoder in [Inkling2Configuration::inkling_2_mini(), Inkling2Configuration::inkling_2_small()] {
            let specification = Inkling2VisionEncoder::specification(&Inkling2VisionConfiguration::new(&decoder));
            assert_eq!(specification.parameter_count(), 422);
            assert_eq!(specification.patch_embedding.name(), "model.visual.backbone.embeddings.patch_embedding.weight");
            assert_eq!(specification.patch_embedding.r#type(), &ArrayType::new_static(DataType::F32, [1024, 1200]));
            assert_eq!(
                specification.layers[22].feed_forward_scale.name(),
                "model.visual.backbone.layers.22.ls_2.gamma",
            );
            assert_eq!(
                specification.projection_output.r#type(),
                &ArrayType::new_static(DataType::F32, [decoder.hidden_size(), 4096]),
            );
        }
    }

    #[test]
    fn test_inkling2_vision_encoder_encode() {
        let configuration = Inkling2VisionConfiguration::reduced(&test_configuration());
        let pixels = (0..39u8).flat_map(|y| (0..41u8).map(move |x| [x * 3, y * 4, 255 - x - y])).collect::<Vec<_>>();
        let image = Inkling2Image::from_pixels(&configuration, 41, 39, &pixels).unwrap();
        let encoder = encoder(&configuration);
        let features = encoder.encode(&configuration, &image).unwrap();
        assert_eq!(features.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 32]));

        // Independent scalar Python implementation of the Inkling 2 vision equations at Transformers revision
        // 6173a2f679ff4ed393afc499aefc569da7e68bc1, with double precision, math.erf and one head of width eight.
        let values = features.elements::<f32>().unwrap();
        for (index, expected) in [(0, -0.010923979), (31, -0.07856775), (32, -0.025818627), (63, -0.08824575)] {
            assert!((values[index] - expected).abs() < 2e-5, "{index}: {}", values[index]);
        }

        // Central differences of the sum of both rows with a step of 1e-5 check the complete encoder gradient.
        let (total, gradients) = differentiate_at(encoder)
            .with_captures(image)
            .value_and_gradient(|encoder, image| {
                encoder.encode(&configuration, &image)?.reduce(&[0, 1], ReductionKind::Sum)
            })
            .unwrap();
        assert!((total.elements::<f32>().unwrap()[0] + 0.2213876).abs() < 2e-5);
        for (gradient, index, expected) in [
            (&gradients.patch_embedding, 2311, 0.3225293),
            (&gradients.position_embedding, 14, 0.12286261),
            (&gradients.layers[0].query.0, 3, 0.00009823857),
            (&gradients.layers[0].value.0, 6, 0.010204833),
            (&gradients.projection_output, 5, -0.06216458),
        ] {
            let actual = gradient.elements::<f32>().unwrap()[index];
            assert!((actual - expected).abs() < 1e-6 + 1e-4 * expected.abs(), "{index}: {actual}");
        }
    }

    #[test]
    fn test_inkling2_vision_encoder_encode_incompatible_configuration() {
        let configuration = Inkling2VisionConfiguration::reduced(&test_configuration());
        let image = Inkling2Image::from_pixels(&configuration, 1, 1, &[[0, 0, 0]]).unwrap();
        let encoder = encoder(&configuration);

        let unsupported = Inkling2VisionConfiguration { compute_type: DataType::F64, ..configuration };
        assert!(matches!(
            encoder.encode(&unsupported, &image),
            Err(ProgramError::InvalidArgument { message })
                if message == "compute data type must be `bf16` or `f32` but got `f64`",
        ));

        let mismatched = Inkling2VisionConfiguration::reduced(&Inkling2Configuration::inkling_2_small());
        assert!(matches!(
            encoder.encode(&mismatched, &image),
            Err(ProgramError::InvalidArgument { message })
                if message == "image positions or vision encoder do not match the Inkling 2 configuration",
        ));
    }

    #[test]
    fn test_inkling2_vision_encoder_encode_decoder_inputs() {
        let decoder_configuration = test_configuration().with_compute_type(DataType::BF16);
        let decoder = test_decoder(&decoder_configuration);
        let projector = FloatingExpertProjector::new(decoder_configuration.compute_type());
        let configuration = Inkling2VisionConfiguration::reduced(&decoder_configuration);
        let encoder = encoder(&configuration);
        let inputs = test_inputs(&[&[1, 2, 3]], 0);
        let embeddings = decoder.embeddings(&decoder_configuration, inputs.tokens()).unwrap();

        // Only the pixels change. The first text token precedes the image and cannot see the replacement.
        let mut predictions = Vec::new();
        for pixel in [[255, 0, 0], [0, 0, 255]] {
            let image = Inkling2Image::from_pixels(&configuration, 40, 40, &vec![pixel; 1600]).unwrap();
            let features = encoder.encode(&configuration, &image).unwrap();
            let combined = insert_features(&embeddings, &features, 0, 1..2).unwrap();
            let logits =
                decoder.logits_from_embeddings(&decoder_configuration, &projector, &inputs, &combined).unwrap();
            predictions.push(logits.elements::<f32>().unwrap());
        }

        let width = decoder_configuration.usable_vocabulary_size();
        assert_eq!(&predictions[0][..width], &predictions[1][..width]);
        assert_ne!(&predictions[0][2 * width..], &predictions[1][2 * width..]);
    }
}
