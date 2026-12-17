//! Import and export of Inkling 2 decoder parameters in the array layout of Inkling 2 release checkpoints.
//!
//! A release checkpoint stores most arrays as `bf16` or `f32` arrays and the two projections of the experts of every
//! layer in a packed block-scaled format, which is `NVFP4` for the leading layers and `MXFP8` for the remaining ones
//! (refer to the [`codecs`](ryft_checkpoints::codecs) module for both formats). A packed projection named `w` comes
//! with the block scales `w_scale` and, for `NVFP4`, with the per expert largest magnitudes `w_amax` and the scalar
//! `w_outer_scale_denominator`, whose quotient is the outer scale of an expert. Packed projections have the layout
//! `[experts, outputs, inputs]` with blocks along the input axis.
//!
//! Choose how [`Inkling2Importer`] handles the two expert projections before placing the decoder parameters.
//!
//! - For training, [`import`](Importer::import) decodes one expert at a time into `f32` master weights. It also reads
//!   the floating-point checkpoints that [`export_inkling2_decoder`] writes.
//! - For inference, [`import_quantized`](Inkling2Importer::import_quantized) keeps the release's weight and scale bytes
//!   and computes the outer scales once. Use [`QuantizedExpertProjector`](crate::QuantizedExpertProjector) to contract
//!   these weights with quantized activations.
//!
//! Both paths convert other parameters to `f32`. Before reading any payloads, they check that every required array is
//! present and every language model array is accounted for. They leave the vision encoder (`model.visual.`) unread.
//! For matrices that do not fit in memory, use [`Inkling2Importer::import_slices`] or
//! [`Inkling2Importer::import_quantized_slices`] to place blocks of rows or experts independently.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use ryft_checkpoints::codecs::{MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE, decode_mxfp8, decode_nvfp4};
use ryft_checkpoints::{
    ArrayCheckpoint, ArraySpecification, CheckpointError, CodecError, Importer, Manifest, Nvfp4OuterScale,
    import_arrays,
};
use ryft_core::{Array, ArrayType, DataType, Parameter, ParameterPath, Parameterized, Typed};

use crate::inkling2::configuration::Inkling2Configuration;
use crate::inkling2::decoder::Inkling2Decoder;

// TODO(eaplatanios): Review this module.

/// Prefix of the names of the arrays of the vision encoder, which the decoder importer leaves unread.
const VISION_ARRAY_PREFIX: &str = "model.visual.";

/// Name of the checkpoint file of the Inkling 2 Mini release.
pub const INKLING_2_MINI_CHECKPOINT_FILE: &str = "model-00001-of-00001.safetensors";

/// Number of arrays in the checkpoint file of the Inkling 2 Mini release, which are the 694 arrays of the decoder,
/// the 128 sidecars of its packed projections, and the 422 arrays of the vision encoder.
pub const INKLING_2_MINI_ARRAY_COUNT: usize = 1244;

/// Number of arrays across the 24 target shards of Inkling 2 Small, including the vision encoder.
pub const INKLING_2_SMALL_ARRAY_COUNT: usize = 1770;

/// Number of arrays across the 48 target shards of the alternate `MXFP8` release of Inkling 2 Small.
pub const INKLING_2_SMALL_MXFP8_ARRAY_COUNT: usize = 1610;

/// Returns the pinned [`Manifest`] for Inkling 2 Mini. It records the SHA-256 digests and sizes of the model
/// shard, index, configuration, quantization, tokenizer, template and processor files. Use
/// [`Inkling2Importer::validate`] for the array layout.
pub fn inkling_2_mini_manifest() -> Manifest {
    Manifest::from_json(include_str!("mini.json")).unwrap()
}

/// Returns the pinned [`Manifest`] for Inkling 2 Small, with the same metadata as
/// [`inkling_2_mini_manifest`] and one file record per target shard. The drafter checkpoint is separate.
pub fn inkling_2_small_manifest() -> Manifest {
    Manifest::from_json(include_str!("small.json")).unwrap()
}

/// Returns the pinned [`Manifest`] for the alternate `MXFP8` release of Inkling 2 Small. Use the Small
/// [configuration](Inkling2Configuration::inkling_2_small) with
/// [zero `NVFP4` layers](Inkling2Configuration::with_nvfp4_layer_count).
pub fn inkling_2_small_mxfp8_manifest() -> Manifest {
    Manifest::from_json(include_str!("small_mxfp8.json")).unwrap()
}

/// [`Importer`] of the parameters of an [`Inkling2Decoder`] from a checkpoint in the array layout of Inkling 2
/// releases. Refer to the [module documentation](self) for the formats that it reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Importer {
    /// Configuration of the decoder whose parameters are imported.
    configuration: Inkling2Configuration,
}

impl Inkling2Importer {
    /// Creates a new [`Inkling2Importer`] for the decoder that `configuration` describes.
    #[inline]
    pub fn new(configuration: Inkling2Configuration) -> Self {
        Self { configuration }
    }

    /// Returns the configuration of the decoder whose parameters are imported.
    #[inline]
    pub fn configuration(&self) -> &Inkling2Configuration {
        &self.configuration
    }

    /// Checks that `checkpoint` holds the array of every leaf of the decoder with a supported storage format and
    /// the shape that the configuration requires, together with the scale arrays of every packed projection, and
    /// that it holds no other language model array. Only the expert projections may be packed and their formats
    /// must agree with the configured precision split.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Import`] that names the first missing, malformed, or unaccounted array.
    pub fn validate(&self, checkpoint: &dyn ArrayCheckpoint) -> Result<(), CheckpointError> {
        self.specification(checkpoint, false).map(|_| ())
    }

    /// Imports the decoder for inference with [`QuantizedExpertProjector`](crate::QuantizedExpertProjector). Pass
    /// `place` as in [`Importer::import`] to keep each array on the host or upload it directly to a device.
    ///
    /// The checkpoint must use `NVFP4` for both expert projections of the first
    /// [`nvfp4_layer_count`](Inkling2Configuration::nvfp4_layer_count) layers and `MXFP8` for the rest. The decoder
    /// keeps two `NVFP4` weights per byte. Its [specification](Inkling2Decoder::quantized_specification) lists the
    /// shapes and data types that `place` receives, including the scales.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the configuration or checkpoint layout is invalid, a projection has the wrong
    /// format, an element or scale has an invalid encoding, or reading or placing a parameter fails. Layout checks
    /// finish before the first call to `place`. Later failures leave earlier placements intact.
    pub fn import_quantized<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: F,
    ) -> Result<Inkling2Decoder<P>, CheckpointError> {
        let specification = self.specification(checkpoint, true)?;
        import_arrays(
            specification,
            |parameter| {
                read_quantized_array(checkpoint, parameter, 0..parameter.r#type().static_dimensions().unwrap()[0])
            },
            place,
        )
    }

    /// Imports `f32` master weights in caller-selected slices. For each parameter, `place` receives its path, its
    /// full specification and a reader for half-open ranges along its leading dimension. Each read returns an owned
    /// array of the requested shape. For an expert projection, `read(i..i + 1)` decodes just expert `i` with its
    /// own scales. A caller can upload each slice and return a handle to the assembled parameter.
    ///
    /// Validation precedes placement. A caller that skips a range also skips validation of that range’s values.
    /// For an asynchronous upload the caller must retain the array until the device has finished reading it.
    ///
    /// # Errors
    ///
    /// Propagates the first validation, read, decoding or placement error returned by the caller. Earlier placements
    /// are not rolled back. The reader rejects reversed and out-of-bounds ranges.
    pub fn import_slices<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        mut place: impl FnMut(
            &ParameterPath,
            &ArraySpecification,
            &dyn Fn(Range<usize>) -> Result<Array, CheckpointError>,
        ) -> Result<P, CheckpointError>,
    ) -> Result<Inkling2Decoder<P>, CheckpointError> {
        self.specification(checkpoint, false)?.try_map_named_parameters(|path, parameter| {
            place(path, &parameter, &|range| read_array(checkpoint, &parameter, range))
        })
    }

    /// Imports the inference representation from [`Self::import_quantized`] with the placement and range semantics
    /// of [`Self::import_slices`]. Use the same leading range for each projection and its block and outer scales.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::import_quantized`] and [`Self::import_slices`].
    pub fn import_quantized_slices<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        mut place: impl FnMut(
            &ParameterPath,
            &ArraySpecification,
            &dyn Fn(Range<usize>) -> Result<Array, CheckpointError>,
        ) -> Result<P, CheckpointError>,
    ) -> Result<Inkling2Decoder<P>, CheckpointError> {
        self.specification(checkpoint, true)?.try_map_named_parameters(|path, parameter| {
            place(path, &parameter, &|range| read_quantized_array(checkpoint, &parameter, range))
        })
    }

    /// Checks the entire checkpoint layout before returning the parameter types that the destination will receive.
    fn specification(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        quantized: bool,
    ) -> Result<Inkling2Decoder<ArraySpecification>, CheckpointError> {
        self.configuration
            .validate()
            .map_err(|error| CheckpointError::Import { message: error.to_string() })?;
        let specification = Inkling2Decoder::specification(&self.configuration);

        // The parameter tree determines which leaves may be packed. A coincidental match in rank or storage type
        // must not turn an unrelated matrix into an expert projection.
        let mut projections = HashMap::new();
        for (layer, weights) in specification.expert_projections().enumerate() {
            let data_type =
                if layer < self.configuration.nvfp4_layer_count() { DataType::U8 } else { DataType::F8E4M3FN };
            for weight in weights {
                projections.insert(weight.name(), data_type);
            }
        }

        let mut expected = HashSet::new();
        for parameter in specification.parameters() {
            let projection = projections.get(parameter.name()).copied();
            validate_array(checkpoint, parameter, projection, quantized, &mut expected)?;
        }
        for array in checkpoint.arrays() {
            if !array.name().starts_with(VISION_ARRAY_PREFIX) && !expected.contains(array.name()) {
                return Err(CheckpointError::Import {
                    message: format!("checkpoint array `{}` is not an array of the Inkling 2 decoder", array.name()),
                });
            }
        }

        if quantized {
            return Ok(Inkling2Decoder::quantized_specification(&self.configuration)?);
        }
        Ok(specification)
    }
}

impl Importer<dyn ArrayCheckpoint + '_> for Inkling2Importer {
    type Value = Array;
    type Parameters<P: Parameter> = Inkling2Decoder<P>;

    fn import<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: F,
    ) -> Result<Self::Parameters<P>, CheckpointError> {
        import_arrays(
            self.specification(checkpoint, false)?,
            |parameter| read_array(checkpoint, parameter, 0..parameter.r#type().static_dimensions().unwrap()[0]),
            place,
        )
    }
}

/// Exports the `f32` master parameters of `decoder` under the names and in the layouts of an Inkling 2 release
/// checkpoint. Writing them with `ryft_checkpoints::write_safetensors` produces a checkpoint that [`Inkling2Importer`]
/// reads back without loss. A [quantized decoder](Inkling2Decoder::is_quantized) has separate scale arrays and cannot
/// be exported as master parameters.
///
/// # Errors
///
/// Returns [`CheckpointError::Import`] for an invalid configuration, [`CheckpointError::InvalidArray`] if a leaf
/// has the wrong type, or [`CheckpointError::Parameter`] if the decoder has the wrong parameter structure.
pub fn export_inkling2_decoder(
    configuration: &Inkling2Configuration,
    decoder: &Inkling2Decoder<Array>,
) -> Result<Vec<(String, Array)>, CheckpointError> {
    configuration.validate().map_err(|error| CheckpointError::Import { message: error.to_string() })?;
    let specification = Inkling2Decoder::specification(configuration);
    let expected_paths = specification.parameter_paths().collect::<Vec<_>>();
    decoder.validate_parameter_structure(&expected_paths)?;
    specification
        .parameters()
        .zip(decoder.parameters())
        .map(|(specification, leaf)| {
            if leaf.r#type().as_ref() != specification.r#type() {
                return Err(CheckpointError::InvalidArray {
                    name: specification.name().to_string(),
                    message: format!(
                        "leaf must have type `{}` but has type `{}`",
                        specification.r#type(),
                        leaf.r#type(),
                    ),
                });
            }
            Ok((specification.name().to_string(), leaf.clone()))
        })
        .collect()
}

/// Associates a layout error with the name of its array.
fn import_error(specification: &ArraySpecification, message: String) -> CheckpointError {
    CheckpointError::Import { message: format!("checkpoint array `{}` {message}", specification.name()) }
}

/// Checks the shape, type and scale sidecars of an array and records the names consumed by this parameter.
fn validate_array<'c>(
    checkpoint: &'c dyn ArrayCheckpoint,
    specification: &ArraySpecification,
    projection: Option<DataType>,
    quantized: bool,
    expected: &mut HashSet<&'c str>,
) -> Result<(), CheckpointError> {
    let name = specification.name();
    let shape = specification.r#type().static_dimensions().unwrap();
    let array = checkpoint.array(name).ok_or_else(|| import_error(specification, "is missing".to_string()))?;
    let data_type = array.data_type();
    let (divisor, block_size) = match data_type {
        DataType::BF16 | DataType::F16 | DataType::F32 | DataType::F64 => (1, 1),
        DataType::U8 => (2, NVFP4_BLOCK_SIZE),
        DataType::F8E4M3FN => (1, MXFP8_BLOCK_SIZE),
        _ => return Err(import_error(specification, format!("has unsupported data type `{data_type}`"))),
    };

    let packed = block_size > 1;
    if let Some(required) = projection {
        if (packed || quantized) && data_type != required {
            return Err(import_error(
                specification,
                format!("has type `{data_type}` but the configured projection requires `{required}`"),
            ));
        }
    } else if packed {
        return Err(import_error(specification, "is packed but is not an expert projection".to_string()));
    }
    if packed && (shape.len() != 3 || !shape[2].is_multiple_of(block_size)) {
        return Err(import_error(
            specification,
            format!("is block-scaled but its leaf has shape {shape:?}, which is not a stack of block aligned matrices"),
        ));
    }
    let scaled = |divisor: usize| {
        let mut scaled = shape.clone();
        if let Some(extent) = scaled.last_mut() {
            *extent /= divisor;
        }
        scaled
    };
    if array.shape() != scaled(divisor) {
        return Err(import_error(
            specification,
            format!("has shape {:?} but shape {:?} is required", array.shape(), scaled(divisor)),
        ));
    }

    expected.insert(array.name());
    let mut sidecar = |suffix: &str, data_type: DataType, shape: Vec<usize>| {
        let sidecar_name = format!("{name}{suffix}");
        match checkpoint.array(&sidecar_name) {
            Some(sidecar) if sidecar.data_type() == data_type && sidecar.shape() == shape => {
                expected.insert(sidecar.name());
                Ok(())
            }
            Some(sidecar) => Err(CheckpointError::Import {
                message: format!(
                    "checkpoint array `{sidecar_name}` is `{}` {:?} but `{data_type}` {shape:?} is required",
                    sidecar.data_type(),
                    sidecar.shape(),
                ),
            }),
            None => Err(CheckpointError::Import { message: format!("checkpoint array `{sidecar_name}` is missing") }),
        }
    };
    match data_type {
        DataType::U8 => {
            sidecar("_scale", DataType::F8E4M3FN, scaled(NVFP4_BLOCK_SIZE))?;
            sidecar("_amax", DataType::F32, vec![shape[0]])?;
            sidecar("_outer_scale_denominator", DataType::F32, vec![1])?;
        }
        DataType::F8E4M3FN => sidecar("_scale", DataType::U8, scaled(MXFP8_BLOCK_SIZE))?,
        _ => {}
    }
    Ok(())
}

/// Returns the decoded shape for a range of an Inkling 2 parameter. The outer scale of an expert is stored as one
/// number and gains two singleton dimensions for broadcasting, so the result shape comes from the specification.
fn slice_shape(specification: &ArraySpecification, range: &Range<usize>) -> Result<Vec<usize>, CheckpointError> {
    let mut shape = specification.r#type().static_dimensions().unwrap();
    if range.start > range.end || range.end > shape[0] {
        return Err(CheckpointError::InvalidArray {
            name: specification.name().to_string(),
            message: format!(
                "leading axis range {}..{} is not within the leading extent {}",
                range.start, range.end, shape[0],
            ),
        });
    }
    shape[0] = range.len();
    Ok(shape)
}

/// Reads the requested rows of a master parameter, decoding packed expert projections.
fn read_array(
    checkpoint: &dyn ArrayCheckpoint,
    specification: &ArraySpecification,
    range: Range<usize>,
) -> Result<Array, CheckpointError> {
    let name = specification.name();
    let shape = slice_shape(specification, &range)?;
    let array = checkpoint.array(name).ok_or_else(|| import_error(specification, "is missing".to_string()))?;
    if !matches!(array.data_type(), DataType::U8 | DataType::F8E4M3FN) {
        return Ok(checkpoint.read_leading(name, range)?.converted_to(DataType::F32)?);
    }

    let quantization_error =
        |error: CodecError| CheckpointError::InvalidArray { name: name.to_string(), message: error.to_string() };
    let scales_name = format!("{name}_scale");
    let outer_scales = if array.data_type() == DataType::U8 {
        Some(read_outer_scales(checkpoint, name, range.clone())?)
    } else {
        None
    };

    // Decode one expert at a time. The largest persistent allocation is the requested range.
    let mut bytes = Vec::with_capacity(shape.iter().product::<usize>() * size_of::<f32>());
    for (index, expert) in range.enumerate() {
        let elements = checkpoint.read_leading(name, expert..expert + 1)?;
        let scales = checkpoint.read_leading(&scales_name, expert..expert + 1)?;
        let values = match &outer_scales {
            Some(outer) => decode_nvfp4(elements.storage_bytes(), scales.storage_bytes(), outer[index]),
            None => decode_mxfp8(elements.storage_bytes(), scales.storage_bytes()),
        }
        .map_err(quantization_error)?;
        bytes.extend(values.into_iter().flat_map(f32::to_ne_bytes));
    }
    Ok(Array::new(ArrayType::new_static(DataType::F32, shape), bytes)?)
}

/// Reads one inference leaf. Both formats store block scales as single bytes, but `MXFP8` checkpoints label the
/// exponent bytes as `U8`. Reinterpret those bits directly so that exponent 127 represents a scale of one.
fn read_quantized_array(
    checkpoint: &dyn ArrayCheckpoint,
    specification: &ArraySpecification,
    range: Range<usize>,
) -> Result<Array, CheckpointError> {
    let name = specification.name();
    let shape = slice_shape(specification, &range)?;
    if let Some(projection) = name.strip_suffix("_amax") {
        let scales = read_outer_scales(checkpoint, projection, range)?;
        return Ok(Array::from_elements(ArrayType::new_static(DataType::F32, shape), &scales)?);
    }
    let invalid =
        |message: &str| CheckpointError::InvalidArray { name: name.to_string(), message: message.to_string() };
    match specification.r#type().data_type() {
        DataType::F32 => Ok(checkpoint.read_leading(name, range)?.converted_to(DataType::F32)?),
        DataType::U8 => checkpoint.read_leading(name, range),
        DataType::F8E4M3FN => {
            let array = checkpoint.read_leading(name, range)?;
            if name.ends_with("_scale") {
                // Negative zero is invalid for a block scale. Both signs are valid for an element.
                if array.storage_bytes().iter().any(|&byte| byte >= 0x7f) {
                    return Err(invalid("the `NVFP4` block scale is negative or not finite"));
                }
            } else if array.storage_bytes().iter().any(|&byte| byte & 0x7f == 0x7f) {
                return Err(invalid("the `MXFP8` element is not finite"));
            }
            Ok(array)
        }
        DataType::F8E8M0FNU => {
            let row_size = (shape[1] * shape[2]) as u64;
            let bytes = checkpoint.read_bytes(name, range.start as u64 * row_size..range.end as u64 * row_size)?;
            if bytes.contains(&0xff) {
                return Err(invalid("the `MXFP8` scale exponent 255 encodes NaN"));
            }
            Ok(Array::new(ArrayType::new_static(DataType::F8E8M0FNU, shape), bytes)?)
        }
        _ => unreachable!(),
    }
}

/// Combines the maximum magnitude of each expert with the denominator shared by the projection.
fn read_outer_scales(
    checkpoint: &dyn ArrayCheckpoint,
    name: &str,
    range: Range<usize>,
) -> Result<Vec<f32>, CheckpointError> {
    let amax = checkpoint.read_leading(&format!("{name}_amax"), range)?.elements::<f32>()?;
    let denominator = checkpoint.read(&format!("{name}_outer_scale_denominator"))?.elements::<f32>()?[0];
    amax.into_iter()
        .map(|amax| {
            Nvfp4OuterScale::for_weights(amax, denominator)
                .map(|outer| outer.scale())
                .map_err(|error| CheckpointError::InvalidArray { name: name.to_string(), message: error.to_string() })
        })
        .collect()
}

#[cfg(test)]
pub(super) mod tests {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    #[cfg(feature = "safetensors")]
    use std::io::Cursor;

    use pretty_assertions::assert_eq;
    use ryft_checkpoints::codecs::{encode_mxfp8, encode_nvfp4};
    use ryft_checkpoints::{ArrayDescriptor, Nvfp4ScaleSelection};
    #[cfg(feature = "safetensors")]
    use ryft_checkpoints::{SafetensorsCheckpoint, write_safetensors};
    use ryft_core::Slice;

    use crate::inkling2::tests::{test_configuration, test_decoder};

    use super::*;

    /// [`ArrayCheckpoint`] that holds its arrays in memory, in the order in which they are provided.
    struct MemoryCheckpoint {
        /// Descriptors of the arrays, whose byte ranges follow each other.
        descriptors: Vec<ArrayDescriptor>,

        /// Contents of the arrays.
        contents: Vec<Vec<u8>>,

        /// Largest request served by [`ArrayCheckpoint::read_bytes`], in bytes.
        largest_read: Cell<u64>,
    }

    impl ArrayCheckpoint for MemoryCheckpoint {
        fn arrays(&self) -> &[ArrayDescriptor] {
            &self.descriptors
        }

        fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
            self.descriptors.iter().find(|descriptor| descriptor.name() == name)
        }

        fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
            let index = self
                .descriptors
                .iter()
                .position(|descriptor| descriptor.name() == name)
                .ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
            self.largest_read.set(self.largest_read.get().max(byte_range.end - byte_range.start));
            Ok(self.contents[index][byte_range.start as usize..byte_range.end as usize].to_vec())
        }
    }

    /// Returns an in-memory checkpoint that holds `arrays`.
    fn checkpoint(arrays: &[(String, Array)]) -> MemoryCheckpoint {
        let mut offset = 0;
        let mut descriptors = Vec::with_capacity(arrays.len());
        let mut contents = Vec::with_capacity(arrays.len());
        for (name, array) in arrays {
            let bytes = array.storage_bytes().to_vec();
            let r#type = array.r#type();
            let shape = r#type.static_shape().unwrap().dimensions().to_vec();
            descriptors.push(ArrayDescriptor::new(
                name.clone(),
                r#type.data_type(),
                shape,
                offset..offset + bytes.len() as u64,
            ));
            offset += bytes.len() as u64;
            contents.push(bytes);
        }
        MemoryCheckpoint { descriptors, contents, largest_read: Cell::new(0) }
    }

    /// Encodes both expert projections in the release layout and records the represented values for the training
    /// importer. The first six layers use `NVFP4` and the last two use `MXFP8`.
    fn packed_checkpoint() -> (MemoryCheckpoint, BTreeMap<String, Vec<f32>>) {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let mut arrays = Vec::new();
        let mut expected = BTreeMap::new();
        for (name, array) in export_inkling2_decoder(&configuration, &decoder).unwrap() {
            let layer = name
                .strip_prefix("model.llm.layers.")
                .and_then(|rest| rest.split('.').next()?.parse::<usize>().ok());
            let (Some(layer), true) = (layer, name.contains(".mlp.experts.w")) else {
                arrays.push((name, array));
                continue;
            };
            let shape = array.r#type().static_shape().unwrap().dimensions().to_vec();
            let values = array.elements::<f32>().unwrap();
            let expert_size = shape[1] * shape[2];
            let nvfp4 = layer < configuration.nvfp4_layer_count();
            let (mut elements, mut scales, mut amaxes, mut decoded) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for expert in values.chunks_exact(expert_size) {
                if nvfp4 {
                    let amax = expert.iter().fold(0.0f32, |amax, value| amax.max(value.abs()));
                    let outer_scale = Nvfp4OuterScale::for_weights(amax, 2688.0).unwrap();
                    let (packed, block_scales) = encode_nvfp4(expert, outer_scale, Nvfp4ScaleSelection::Six).unwrap();
                    decoded.extend(decode_nvfp4(&packed, &block_scales, outer_scale.scale()).unwrap());
                    elements.extend(packed);
                    scales.extend(block_scales);
                    amaxes.push(amax);
                } else {
                    let (values, exponents) = encode_mxfp8(expert).unwrap();
                    decoded.extend(decode_mxfp8(&values, &exponents).unwrap());
                    elements.extend(values);
                    scales.extend(exponents);
                }
            }
            let array = |data_type, shape: Vec<usize>, bytes: Vec<u8>| {
                Array::new(ArrayType::new_static(data_type, shape), bytes).unwrap()
            };
            if nvfp4 {
                arrays.push((name.clone(), array(DataType::U8, vec![shape[0], shape[1], shape[2] / 2], elements)));
                arrays.push((
                    format!("{name}_scale"),
                    array(DataType::F8E4M3FN, vec![shape[0], shape[1], shape[2] / 16], scales),
                ));
                arrays.push((format!("{name}_amax"), Array::vector(amaxes).unwrap()));
                arrays.push((format!("{name}_outer_scale_denominator"), Array::vector(vec![2688.0f32]).unwrap()));
            } else {
                arrays.push((name.clone(), array(DataType::F8E4M3FN, shape.clone(), elements)));
                arrays.push((
                    format!("{name}_scale"),
                    array(DataType::U8, vec![shape[0], shape[1], shape[2] / 32], scales),
                ));
            }
            expected.insert(name, decoded);
        }

        (checkpoint(&arrays), expected)
    }

    /// Returns a packed checkpoint for the family integration tests.
    pub(in crate::inkling2) fn test_packed_checkpoint() -> impl ArrayCheckpoint {
        packed_checkpoint().0
    }

    /// Checks one leading row from every parameter, including packed weights and scale sidecars.
    fn assert_last_rows(slices: &Inkling2Decoder<Array>, decoder: &Inkling2Decoder<Array>) {
        for (slice, array) in slices.parameters().zip(decoder.parameters()) {
            let end = array.r#type().static_dimensions().unwrap()[0];
            assert_eq!(slice, &array.slice_axis(0, end - 1, end, 1).unwrap());
        }
    }

    #[test]
    fn test_inkling_2_mini_manifest() {
        let manifest = inkling_2_mini_manifest();
        assert_eq!(manifest.repository(), "thinkingmachines/Inkling-2-Mini");
        assert_eq!(manifest.revision(), "ed40e7da625f594fc9c4990f5f66be24873c22d7");
        assert_eq!(manifest.arrays(), &[]);
        let file = manifest.file(INKLING_2_MINI_CHECKPOINT_FILE).unwrap();
        assert_eq!(file.byte_count(), 19_526_019_168);
        assert_eq!(file.sha256(), Some("65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"));
    }

    #[test]
    fn test_inkling_2_small_manifest() {
        let manifest = inkling_2_small_manifest();
        assert_eq!(manifest.repository(), "thinkingmachines/Inkling-2-Small");
        assert_eq!(manifest.revision(), "885d78bfca61a7e9a498e33cfa7ad35850533b8c");
        assert_eq!(manifest.files().len(), 32);
        for index in 1..=24 {
            let shard = manifest.file(&format!("model-{index:05}-of-00024.safetensors")).unwrap();
            assert!(shard.sha256().is_some());
        }
        let index = manifest.file("model.safetensors.index.json").unwrap();
        assert_eq!(index.byte_count(), 153240);
        assert_eq!(index.sha256(), Some("380049228e9932948bcb1e45b99834d2153fce4dc85df6d5eeeb74a92cbc0bb4"));
    }

    #[test]
    fn test_inkling_2_small_mxfp8_manifest() {
        let manifest = inkling_2_small_mxfp8_manifest();
        assert_eq!(manifest.repository(), "thinkingmachines/Inkling-2-Small-MXFP8");
        assert_eq!(manifest.revision(), "14f2cb29a5d0f4c1fda8f645fa339e936c2147a2");
        assert_eq!(manifest.files().len(), 56);
        for index in 1..=48 {
            let shard = manifest.file(&format!("model-{index:05}-of-00048.safetensors")).unwrap();
            assert!(shard.sha256().is_some());
        }
    }

    #[test]
    fn test_inkling2_importer_new() {
        let importer = Inkling2Importer::new(test_configuration());
        assert_eq!(importer.configuration(), &test_configuration());
    }

    #[test]
    fn test_inkling2_importer_validate() {
        let configuration = test_configuration();
        let importer = Inkling2Importer::new(configuration.clone());
        let mut arrays = export_inkling2_decoder(&configuration, &test_decoder(&configuration)).unwrap();
        assert_eq!(importer.validate(&checkpoint(&arrays)), Ok(()));

        // Vision arrays are accepted and left unread, and other unaccounted arrays are rejected.
        arrays.push(("model.visual.proj_out.weight".to_string(), Array::scalar(0.0f32).unwrap()));
        assert_eq!(importer.validate(&checkpoint(&arrays)), Ok(()));
        arrays.push(("model.llm.extra".to_string(), Array::scalar(0.0f32).unwrap()));
        assert_eq!(
            importer.validate(&checkpoint(&arrays)),
            Err(CheckpointError::Import {
                message: "checkpoint array `model.llm.extra` is not an array of the Inkling 2 decoder".to_string(),
            }),
        );

        // A missing array and an array with a wrong shape are reported by name.
        let arrays = export_inkling2_decoder(&configuration, &test_decoder(&configuration)).unwrap();
        assert_eq!(
            importer.validate(&checkpoint(&arrays[1..])),
            Err(CheckpointError::Import {
                message: "checkpoint array `model.llm.embed.weight` is missing".to_string(),
            }),
        );
        let mut packed = arrays.clone();
        packed[0].1 = Array::matrix(64, 16, vec![0u8; 64 * 16]).unwrap();
        assert_eq!(
            importer.validate(&checkpoint(&packed)),
            Err(CheckpointError::Import {
                message: "checkpoint array `model.llm.embed.weight` is packed but is not an expert projection"
                    .to_string(),
            }),
        );

        let mut reshaped = arrays.clone();
        reshaped[1].1 = Array::vector(vec![0.0f32; 3]).unwrap();
        assert_eq!(
            importer.validate(&checkpoint(&reshaped)),
            Err(CheckpointError::Import {
                message: "checkpoint array `model.llm.embed_norm.weight` has shape [3] but shape [32] is required"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_inkling2_importer_import_quantized() {
        let configuration = test_configuration();
        let (checkpoint, _) = packed_checkpoint();
        let specification = Inkling2Decoder::quantized_specification(&configuration).unwrap();
        let mut leaves = specification.named_parameters();
        let decoder = Inkling2Importer::new(configuration.clone())
            .import_quantized(&checkpoint, |path, array| {
                let (expected, leaf) = leaves.next().unwrap();
                assert_eq!(path, &expected);
                assert_eq!(array.r#type().as_ref(), leaf.r#type());
                let stored = checkpoint.read(leaf.name())?;
                if leaf.name().ends_with("_amax") {
                    let scales = stored.elements::<f32>()?.into_iter().map(|x| x / 2688.0).collect::<Vec<_>>();
                    assert_eq!(array.elements::<f32>()?, scales);
                } else {
                    assert_eq!(array.storage_bytes(), stored.storage_bytes());
                }
                Ok(array)
            })
            .unwrap();
        assert_eq!(leaves.next(), None);
        assert!(matches!(export_inkling2_decoder(&configuration, &decoder), Err(CheckpointError::Parameter(_))));
    }

    #[test]
    fn test_inkling2_importer_import_quantized_invalid_format() {
        let (mut checkpoint, _) = packed_checkpoint();
        let configuration = test_configuration().with_nvfp4_layer_count(7);
        let importer = Inkling2Importer::new(configuration);
        assert!(matches!(
            importer.validate(&checkpoint),
            Err(CheckpointError::Import { message }) if message.contains("model.llm.layers.6.mlp.experts.w13_weight")
        ));
        assert!(matches!(
            importer.import_quantized::<Array, _>(&checkpoint, |_, _| panic!("placed a mismatched checkpoint")),
            Err(CheckpointError::Import { message })
                if message == "checkpoint array `model.llm.layers.6.mlp.experts.w13_weight` has type `f8e4m3fn` \
                    but the configured projection requires `u8`"
        ));

        let importer = Inkling2Importer::new(test_configuration());
        for (suffix, byte, expected) in [
            ("0.mlp.experts.w13_weight_scale", 0x80, "the `NVFP4` block scale is negative or not finite"),
            ("6.mlp.experts.w2_weight", 0x7f, "the `MXFP8` element is not finite"),
            ("6.mlp.experts.w2_weight_scale", 0xff, "the `MXFP8` scale exponent 255 encodes NaN"),
        ] {
            let name = format!("model.llm.layers.{suffix}");
            let index = checkpoint.descriptors.iter().position(|array| array.name() == name).unwrap();
            let original = std::mem::replace(&mut checkpoint.contents[index][0], byte);
            assert_eq!(
                importer.import_quantized(&checkpoint, |_, array| Ok(array)),
                Err(CheckpointError::InvalidArray { name, message: expected.to_string() }),
            );
            checkpoint.contents[index][0] = original;
        }
    }

    #[test]
    fn test_inkling2_importer_import_slices() {
        let (checkpoint, _) = packed_checkpoint();
        let importer = Inkling2Importer::new(test_configuration());
        let decoder = importer.import(&checkpoint, |_, array| Ok(array)).unwrap();
        checkpoint.largest_read.set(0);
        let slices = importer
            .import_slices(&checkpoint, |_, parameter, read| {
                let rows = parameter.r#type().static_dimensions().unwrap()[0];
                assert!(matches!(read(rows..rows + 1), Err(CheckpointError::InvalidArray { .. })));
                read(rows - 1..rows)
            })
            .unwrap();

        // The largest read is one expert's 64 by 32 matrix of MXFP8 gate and up weights.
        assert_eq!(checkpoint.largest_read.get(), 64 * 32);
        assert_last_rows(&slices, &decoder);
    }

    #[test]
    fn test_inkling2_importer_import_slices_placement_error() {
        let (checkpoint, _) = packed_checkpoint();
        let mut placed = Vec::new();
        let importer = Inkling2Importer::new(test_configuration());
        let result = importer.import_slices(&checkpoint, |_, parameter, read| {
            let row = read(0..1)?;
            if parameter.name() == "model.llm.embed_norm.weight" {
                return Err(CheckpointError::Import { message: "placement failed".to_string() });
            }
            placed.push(row);
            Ok(placed.len() - 1)
        });
        assert_eq!(result, Err(CheckpointError::Import { message: "placement failed".to_string() }));
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].storage_bytes().len(), 32 * size_of::<f32>());
    }

    #[test]
    fn test_inkling2_importer_import_quantized_slices() {
        let (checkpoint, _) = packed_checkpoint();
        let importer = Inkling2Importer::new(test_configuration());
        let slices = importer
            .import_quantized_slices(&checkpoint, |_, parameter, read| {
                let end = parameter.r#type().static_dimensions().unwrap()[0];
                read(end - 1..end)
            })
            .unwrap();
        assert_eq!(checkpoint.largest_read.get(), 64 * 32);

        let decoder = importer.import_quantized(&checkpoint, |_, array| Ok(array)).unwrap();
        assert_last_rows(&slices, &decoder);
    }

    #[test]
    fn test_inkling2_importer_import() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let arrays = export_inkling2_decoder(&configuration, &decoder).unwrap();
        let mut paths = Vec::new();
        let imported = Inkling2Importer::new(configuration.clone()).import(&checkpoint(&arrays), |path, array| {
            paths.push(path.to_string());
            Ok(array)
        });
        assert_eq!(imported, Ok(decoder.clone()));
        assert_eq!(paths.len(), decoder.parameter_count());
        assert_eq!(&paths[..2], &["$.embedding".to_string(), "$.embedding_norm".to_string()]);

        // Narrower floating-point arrays are converted to `f32` masters.
        let narrow = arrays
            .iter()
            .map(|(name, array)| (name.clone(), array.converted_to(DataType::BF16).unwrap()))
            .collect::<Vec<_>>();
        let imported = Inkling2Importer::new(configuration).import(&checkpoint(&narrow), |_, array| Ok(array)).unwrap();
        assert_eq!(
            imported.parameters().next().unwrap(),
            &arrays[0].1.converted_to(DataType::BF16).unwrap().converted_to(DataType::F32).unwrap(),
        );
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_inkling2_importer_import_borrowed_checkpoint() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let arrays = export_inkling2_decoder(&configuration, &decoder).unwrap();
        let imported = {
            let mut bytes = Vec::new();
            write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();

            // An owning cursor would hide a `'static` bound on the checkpoint.
            let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes.as_slice()), "memory").unwrap();
            Inkling2Importer::new(configuration).import(&checkpoint, |_, array| Ok(array))
        };

        assert_eq!(imported, Ok(decoder));
    }

    #[test]
    fn test_inkling2_importer_import_packed_experts() {
        let configuration = test_configuration();
        let (checkpoint, expected) = packed_checkpoint();
        let specification = Inkling2Decoder::specification(&configuration);
        let imported = Inkling2Importer::new(configuration).import(&checkpoint, |_, array| Ok(array)).unwrap();
        let mut compared = 0;
        for (leaf, array) in specification.parameters().zip(imported.parameters()) {
            if let Some(expected) = expected.get(leaf.name()) {
                assert_eq!(&array.elements::<f32>().unwrap(), expected);
                compared += 1;
            }
        }
        assert_eq!(compared, 2 * 8);
    }

    #[test]
    fn test_export_inkling2_decoder() {
        let configuration = test_configuration();
        let decoder = test_decoder(&configuration);
        let arrays = export_inkling2_decoder(&configuration, &decoder).unwrap();
        assert_eq!(arrays.len(), decoder.parameter_count());
        assert_eq!(arrays[0].0, "model.llm.embed.weight");
        assert_eq!(&arrays[0].1, decoder.parameters().next().unwrap());

        // A decoder with another structure and a decoder whose leaves have another type are both rejected.
        assert!(matches!(
            export_inkling2_decoder(&Inkling2Configuration::reduced(), &decoder),
            Err(CheckpointError::Parameter(_)),
        ));
        let narrow = decoder.map_parameters(|leaf| leaf.converted_to(DataType::BF16).unwrap()).unwrap();
        assert_eq!(
            export_inkling2_decoder(&configuration, &narrow).map(|_| ()),
            Err(CheckpointError::InvalidArray {
                name: "model.llm.embed.weight".to_string(),
                message: "leaf must have type `f32[64, 32]` but has type `bf16[64, 32]`".to_string(),
            }),
        );
    }
}
