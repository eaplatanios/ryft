//! Read and write the decoder parameters of a Mistral 5 release, including its packed `MXFP4` experts.
//!
//! [`Mistral5Importer`] accepts any [`ArrayCheckpoint`], such as an `IndexedSafetensorsCheckpoint` over the shards of a
//! release. The importer checks the requested layout before reading any payloads and converts every array to `F32`
//! master parameters. A release stores each routed expert in separate `MXFP4` arrays, which the importer decodes on the
//! host and stacks along a leading expert axis. [`export_mistral_5_decoder`] writes either that layout or the stacked
//! floating-point experts, and the importer reads both. [`export_mistral_5_decoder_slices`] produces the same arrays
//! one at a time, packing one expert per read.
//!
//! Decoding turns every packed byte into two `F32` values on the host. The routed experts of one Mistral 5 Nano block
//! hold 3.2 billion values, i.e., 12.9 GB in `F32`, so read them in slices with [`Mistral5Importer::import_slices`] to
//! bound host memory.

use std::collections::HashSet;
use std::ops::Range;

use ryft_checkpoints::codecs::{MXFP4_BLOCK_SIZE, decode_mxfp4, encode_mxfp4};
use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, Importer, import_arrays};
use ryft_core::{Array, ArrayType, DataType, Parameter, ParameterPath, Parameterized, Typed};

use crate::mistral::configuration::Mistral5Configuration;
use crate::mistral::decoder::Mistral5Decoder;
use crate::parameters::{FLOAT_TYPES, export_parameters, validate_known_arrays, validate_parameter};

/// Checkpoint name prefixes of the vision encoder and of the multi-token prediction layers, which the decoder does not
/// read.
const IGNORED_PREFIXES: &[&str] =
    &["vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.", "mtp_"];

/// Suffix of the `F32` block scales that a release stores next to the projections that were trained on an `FP8` grid.
/// The `BF16` projection already holds the exact value, so the scales are not read.
const SCALE_SUFFIX: &str = ".qscale_weight";

/// Imports a [`Mistral5Decoder`] by checkpoint name. [`Importer::import`] places whole parameters.
/// [`Self::import_slices`] lets the caller read a large embedding or expert stack in bounded pieces.
///
/// The vision encoder, the multi-token prediction layers and the `FP8` block scales of a release are checked only by
/// name and left unread.
#[derive(Clone, Debug, PartialEq)]
pub struct Mistral5Importer {
    /// Configuration that determines the expected layout.
    configuration: Mistral5Configuration,
}

impl Mistral5Importer {
    /// Creates an importer for the supplied decoder layout.
    pub fn new(configuration: Mistral5Configuration) -> Self {
        Self { configuration }
    }

    /// Returns the configuration used to check the checkpoint and build its parameterized structure.
    pub fn configuration(&self) -> &Mistral5Configuration {
        &self.configuration
    }

    /// Verifies the names, data types and shapes of the decoder parameters without reading array data.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for a missing, malformed or unexpected decoder array.
    pub fn validate(&self, checkpoint: &dyn ArrayCheckpoint) -> Result<(), CheckpointError> {
        self.validated_layout(checkpoint)?;
        Ok(())
    }

    /// Calls `place` with each decoder parameter's path, specification and a reader for half-open ranges of the leading
    /// axis. Reading `i..i + 1` of an expert stack decodes just one expert. The caller owns the returned arrays and
    /// must retain them until any asynchronous transfer completes.
    ///
    /// # Errors
    ///
    /// Returns the first validation, read or placement error. Earlier placements are not rolled back.
    pub fn import_slices<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        mut place: impl FnMut(
            &ParameterPath,
            &ArraySpecification,
            &dyn Fn(Range<usize>) -> Result<Array, CheckpointError>,
        ) -> Result<P, CheckpointError>,
    ) -> Result<Mistral5Decoder<P>, CheckpointError> {
        let (decoder, packed) = self.validated_layout(checkpoint)?;
        decoder.try_map_named_parameters(|path, parameter| {
            place(path, &parameter, &|range| read(checkpoint, &parameter, &packed, range))
        })
    }

    /// Validates the complete decoder layout once before handing over the first parameter, and returns the
    /// specification together with the names of the expert stacks that the checkpoint stores as packed experts.
    fn validated_layout(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
    ) -> Result<(Mistral5Decoder<ArraySpecification>, HashSet<String>), CheckpointError> {
        let decoder = Mistral5Decoder::specification(&self.configuration);
        let mut expected = HashSet::new();
        let mut packed = HashSet::new();
        for parameter in decoder.parameters() {
            let name = parameter.name();
            let shape = parameter.r#type().static_dimensions().unwrap();
            match packed_prefix(name) {
                Some((prefix, projection)) if checkpoint.array(name).is_none() => {
                    let (experts, rows, columns) = (shape[0], shape[1], shape[2]);
                    validate_packed_columns(name, columns)?;
                    for expert in 0..experts {
                        let elements = format!("{prefix}.{expert}.{projection}.weight");
                        let scales = format!("{elements}_scale");
                        let element_shape = [rows, columns / 2];
                        let scale_shape = [rows, columns / MXFP4_BLOCK_SIZE];
                        for (name, shape) in [(&elements, element_shape), (&scales, scale_shape)] {
                            expected.insert(validate_parameter(checkpoint, name, &shape, &[DataType::U8])?.name());
                        }
                    }
                    packed.insert(name.to_string());
                }
                _ => {
                    expected.insert(validate_parameter(checkpoint, name, &shape, FLOAT_TYPES)?.name());
                }
            }
        }

        validate_known_arrays(checkpoint, &expected, |name| {
            let scale = name
                .strip_suffix(SCALE_SUFFIX)
                .is_some_and(|base| expected.contains(format!("{base}.weight").as_str()));
            scale || IGNORED_PREFIXES.iter().any(|prefix| name.starts_with(prefix))
        })?;
        Ok((decoder, packed))
    }
}

impl Importer<dyn ArrayCheckpoint + '_> for Mistral5Importer {
    type Value = Array;
    type Parameters<P: Parameter> = Mistral5Decoder<P>;

    fn import<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: F,
    ) -> Result<Self::Parameters<P>, CheckpointError> {
        let (decoder, packed) = self.validated_layout(checkpoint)?;
        import_arrays(
            decoder,
            |parameter| {
                let experts = parameter.r#type().static_dimensions().unwrap()[0];
                read(checkpoint, parameter, &packed, 0..experts)
            },
            place,
        )
    }
}

/// Exports the decoder's `F32` master parameters in parameter traversal order. [`Mistral5Importer`] reads the result
/// back with either expert layout.
///
/// # Parameters
///
///   - `configuration`: Configuration that determines the expected layout.
///   - `decoder`: Master parameters to export.
///   - `packed`: Whether to store each routed expert as the `MXFP4` element and scale arrays of a release, in the
///     place of its expert stack. Otherwise, the routed experts of every block stay stacked in one floating-point
///     array per projection. Packing quantizes the experts with [`encode_mxfp4`], so it loses precision unless they
///     were imported from packed experts, which pack back to the values they were decoded from.
///
/// # Errors
///
/// Returns a [`CheckpointError`] if the structure, shapes or element types disagree with `configuration`, or if
/// `packed` is set and the inputs of an expert projection do not fill whole blocks of 32 values or hold NaN.
pub fn export_mistral_5_decoder(
    configuration: &Mistral5Configuration,
    decoder: &Mistral5Decoder<Array>,
    packed: bool,
) -> Result<Vec<(String, Array)>, CheckpointError> {
    let stacked = export_parameters(&Mistral5Decoder::specification(configuration), decoder)?;
    if !packed {
        return Ok(stacked);
    }

    // The check above leaves only dense `F32` masters, whose storage holds the leading items one after the other.
    let (specifications, arrays) =
        export_mistral_5_decoder_slices(configuration, decoder, packed, |_, array, range| {
            let shape = array.r#type().static_dimensions().unwrap();
            let size = shape[1..].iter().product::<usize>() * size_of::<f32>();
            let r#type = ArrayType::new_static(DataType::F32, [&[range.len()], &shape[1..]].concat());
            Ok(Array::new(r#type, array.storage_bytes()[range.start * size..range.end * size].to_vec())?)
        })?;
    specifications
        .iter()
        .zip(arrays)
        .map(|(specification, array)| Ok((specification.name().to_string(), array?)))
        .collect()
}

/// Exports the decoder's parameters one array at a time, reading each from wherever `P` keeps it. The specifications
/// name and type every array in order, and the iterator produces the matching arrays. It reads a parameter only when
/// its array is requested, so the host holds one array at a time when the caller drops each before requesting the
/// next, as `ryft_checkpoints::stream_safetensors` does. [`export_mistral_5_decoder`] returns the same arrays for
/// masters that are already on the host.
///
/// With `packed`, the iterator reads and encodes one routed expert at a time, so the largest arrays on the host are
/// the embeddings and the output projection. Without it, every expert stack is read and produced whole.
///
/// # Parameters
///
///   - `configuration`: Configuration that determines the expected layout.
///   - `decoder`: Parameters to export.
///   - `packed`: Whether to store each routed expert as `MXFP4` arrays, as in [`export_mistral_5_decoder`].
///   - `read`: Returns the half-open range of the leading axis of a parameter as a dense `F32` array, given the
///     specification of the whole parameter. The range covers one expert of a packed stack and the whole of every
///     other parameter.
///
/// # Errors
///
/// Returns a [`CheckpointError`] if the structure of `decoder` disagrees with `configuration`, or if `packed` is set
/// and the inputs of an expert projection do not fill whole blocks of 32 values. The iterator yields the errors of
/// `read`, and a [`CheckpointError::InvalidArray`] for a range that it returns with another type or with NaN values
/// in a packed expert.
pub fn export_mistral_5_decoder_slices<'d, P: Parameter>(
    configuration: &Mistral5Configuration,
    decoder: &'d Mistral5Decoder<P>,
    packed: bool,
    mut read: impl FnMut(&ArraySpecification, &P, Range<usize>) -> Result<Array, CheckpointError> + 'd,
) -> Result<(Vec<ArraySpecification>, impl Iterator<Item = Result<Array, CheckpointError>> + 'd), CheckpointError> {
    let specification = Mistral5Decoder::specification(configuration);
    decoder.validate_parameter_structure(&specification.parameter_paths().collect::<Vec<_>>())?;

    // Each source is a parameter with the expert to pack, which produces its scales followed by its elements.
    let mut specifications = Vec::new();
    let mut sources = Vec::new();
    for (parameter, value) in specification.parameters().zip(decoder.parameters()) {
        let name = parameter.name();
        match packed_prefix(name).filter(|_| packed) {
            Some((prefix, projection)) => {
                let shape = parameter.r#type().static_dimensions().unwrap();
                let (experts, rows, columns) = (shape[0], shape[1], shape[2]);
                validate_packed_columns(name, columns)?;
                for expert in 0..experts {
                    let elements = format!("{prefix}.{expert}.{projection}.weight");
                    let scales_type = ArrayType::new_static(DataType::U8, [rows, columns / MXFP4_BLOCK_SIZE]);
                    specifications.push(ArraySpecification::new(format!("{elements}_scale"), scales_type));
                    let elements_type = ArrayType::new_static(DataType::U8, [rows, columns / 2]);
                    specifications.push(ArraySpecification::new(elements, elements_type));
                    sources.push((parameter.clone(), value, Some(expert)));
                }
            }
            None => {
                specifications.push(parameter.clone());
                sources.push((parameter.clone(), value, None));
            }
        }
    }

    let types = specifications.iter().map(|specification| specification.r#type().clone()).collect::<Vec<_>>();
    let mut types = types.into_iter();
    let mut sources = sources.into_iter();
    let mut elements = None;
    let arrays = std::iter::from_fn(move || {
        if let Some(elements) = elements.take() {
            types.next();
            return Some(Ok(elements));
        }

        let (parameter, value, expert) = sources.next()?;
        let mut produce = || {
            let name = parameter.name();
            let shape = parameter.r#type().static_dimensions().unwrap();
            let range = expert.map_or(0..shape[0], |expert| expert..expert + 1);
            let expected = ArrayType::new_static(DataType::F32, [&[range.len()], &shape[1..]].concat());
            let array = read(&parameter, value, range)?;
            if array.r#type().as_ref() != &expected {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: format!("expected `{expected}` but got `{}`", array.r#type()),
                });
            }

            let scales_type = types.next().unwrap();
            if expert.is_none() {
                return Ok(array);
            }

            // Every row holds whole scale blocks, so the row-major blocks follow the row-major scales.
            let (packed, scales) = encode_mxfp4(&array.elements::<f32>()?).map_err(|error| {
                CheckpointError::InvalidArray { name: name.to_string(), message: error.to_string() }
            })?;
            elements = Some(Array::from_elements(types.as_slice()[0].clone(), &packed)?);
            Ok(Array::from_elements(scales_type, &scales)?)
        };
        Some(produce())
    });
    Ok((specifications, arrays))
}

/// Checks that the `columns` inputs of the expert stack named `name` fill whole `MXFP4` blocks.
fn validate_packed_columns(name: &str, columns: usize) -> Result<(), CheckpointError> {
    if columns.is_multiple_of(MXFP4_BLOCK_SIZE) {
        Ok(())
    } else {
        Err(CheckpointError::Import {
            message: format!("checkpoint array `{name}` cannot be stored as `MXFP4` experts"),
        })
    }
}

/// Returns the prefix of the per-expert arrays and the projection name (i.e., `w1` or `w2`) of the expert stack named
/// `name`, or [`None`] if `name` is not an expert stack.
fn packed_prefix(name: &str) -> Option<(&str, &str)> {
    ["w1", "w2"].into_iter().find_map(|projection| {
        let suffix = format!(".{projection}.weight");
        name.strip_suffix(suffix.as_str())
            .filter(|prefix| prefix.ends_with(".experts"))
            .map(|prefix| (prefix, projection))
    })
}

/// Reads the leading `range` of `parameter` in `F32`, decoding packed experts when the checkpoint stores them.
fn read(
    checkpoint: &dyn ArrayCheckpoint,
    parameter: &ArraySpecification,
    packed: &HashSet<String>,
    range: Range<usize>,
) -> Result<Array, CheckpointError> {
    let name = parameter.name();
    if !packed.contains(name) {
        return Ok(checkpoint.read_leading(name, range)?.converted_to(DataType::F32)?);
    }

    let shape = parameter.r#type().static_dimensions().unwrap();
    if range.start > range.end || range.end > shape[0] {
        return Err(CheckpointError::Import {
            message: format!(
                "checkpoint array `{name}` leading axis range {}..{} is not within the leading extent {}",
                range.start, range.end, shape[0],
            ),
        });
    }
    let (prefix, projection) = packed_prefix(name).unwrap();
    let mut values = Vec::with_capacity(range.len() * shape[1] * shape[2]);
    for expert in range.clone() {
        let elements = format!("{prefix}.{expert}.{projection}.weight");
        let scales = checkpoint.read(&format!("{elements}_scale"))?;
        let elements = checkpoint.read(&elements)?;

        // Every row holds whole scale blocks, so the row-major blocks follow the row-major scales.
        let decoded = decode_mxfp4(elements.storage_bytes(), scales.storage_bytes())
            .map_err(|error| CheckpointError::InvalidArray { name: name.to_string(), message: error.to_string() })?;
        values.extend(decoded);
    }
    Ok(Array::from_elements(ArrayType::new_static(DataType::F32, [range.len(), shape[1], shape[2]]), &values)?)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use pretty_assertions::assert_eq;

    use crate::mistral::configuration::tests::packed_configuration;
    use crate::tests::test_checkpoint;

    use super::*;

    /// Replaces the stacked experts of an exported checkpoint with packed per-expert arrays and returns the expected
    /// decoded stacks by name.
    fn pack_experts(arrays: &mut Vec<(String, Array)>) -> Vec<(String, Vec<f32>)> {
        let mut decoded = Vec::new();
        let mut packed = Vec::new();
        arrays.retain(|(name, array)| {
            let Some((prefix, projection)) = packed_prefix(name) else {
                return true;
            };
            let shape = array.r#type().static_dimensions().unwrap();
            let (rows, columns) = (shape[1], shape[2]);
            let mut values = Vec::new();
            for expert in 0..shape[0] {
                let elements =
                    (0..rows * columns / 2).map(|index| ((expert * 37 + index * 11) % 256) as u8).collect::<Vec<_>>();
                let scales =
                    (0..rows * columns / 32).map(|index| (125 + (expert + index) % 4) as u8).collect::<Vec<_>>();
                values.extend(decode_mxfp4(&elements, &scales).unwrap());
                let name = format!("{prefix}.{expert}.{projection}.weight");
                let matrix = |bytes: Vec<u8>, width: usize| {
                    Array::from_elements(ArrayType::new_static(DataType::U8, [rows, width]), &bytes).unwrap()
                };
                packed.push((format!("{name}_scale"), matrix(scales, columns / 32)));
                packed.push((name, matrix(elements, columns / 2)));
            }
            decoded.push((name.clone(), values));
            false
        });
        arrays.extend(packed);
        decoded
    }

    #[test]
    fn test_mistral_5_importer_new() {
        let configuration = Mistral5Configuration::reduced();
        assert_eq!(Mistral5Importer::new(configuration.clone()).configuration, configuration);
    }

    #[test]
    fn test_mistral_5_importer_configuration() {
        let configuration = Mistral5Configuration::nano();
        assert_eq!(Mistral5Importer::new(configuration.clone()).configuration(), &configuration);
    }

    #[test]
    fn test_mistral_5_importer_validate() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::random(&configuration, 3).unwrap();
        let mut arrays = export_mistral_5_decoder(&configuration, &decoder, false).unwrap();
        let importer = Mistral5Importer::new(configuration);
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));

        // Block scales of projections, vision arrays and multi-token prediction arrays are left unread.
        let scalar = Array::scalar(0f32).unwrap();
        arrays.push(("layers.2.attention.wq.qscale_weight".to_string(), scalar.clone()));
        arrays.push(("vision_encoder.ln_pre.weight".to_string(), scalar.clone()));
        arrays.push(("mtp_layers.0.attention.wq.weight".to_string(), scalar.clone()));
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));

        let mut unexpected = arrays.clone();
        unexpected.push(("layers.2.attention.extra.qscale_weight".to_string(), scalar.clone()));
        assert!(matches!(
            importer.validate(&test_checkpoint(&unexpected)),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `layers.2.attention.extra.qscale_weight`",
        ));

        arrays[0].1 = scalar;
        assert!(matches!(
            importer.validate(&test_checkpoint(&arrays)),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "tok_embeddings.weight"
                    && message
                        == "expected `f32` or `bf16` or `f16` with shape `[32, 16]` but got `f32` with shape `[]`",
        ));

        // Packed experts need whole scale blocks along their inputs.
        let arrays = export_mistral_5_decoder(importer.configuration(), &decoder, false)
            .unwrap()
            .into_iter()
            .filter(|(name, _)| packed_prefix(name).is_none())
            .collect::<Vec<_>>();
        assert!(matches!(
            importer.validate(&test_checkpoint(&arrays)),
            Err(CheckpointError::Import { message })
                if message == "checkpoint array `layers.2.experts.w1.weight` cannot be stored as `MXFP4` experts",
        ));
    }

    #[test]
    fn test_mistral_5_importer_import_slices() {
        let configuration = packed_configuration();
        let decoder = Mistral5Decoder::random(&configuration, 5).unwrap();
        let mut arrays = export_mistral_5_decoder(&configuration, &decoder, false).unwrap();
        let decoded = pack_experts(&mut arrays);
        let importer = Mistral5Importer::new(configuration);
        let checkpoint = test_checkpoint(&arrays);

        let mut paths = decoder.parameter_paths();
        let imported = importer
            .import_slices(&checkpoint, |path, parameter, read| {
                assert_eq!(paths.next().as_ref(), Some(path));
                let shape = parameter.r#type().static_dimensions().unwrap();
                let mut values = Vec::new();
                for row in 0..shape[0] {
                    values.extend(read(row..row + 1)?.elements::<f32>()?);
                }
                Ok(Array::from_elements(parameter.r#type().clone(), &values)?)
            })
            .unwrap();

        let specification = Mistral5Decoder::specification(importer.configuration());
        for ((parameter, imported), original) in
            specification.parameters().zip(imported.parameters()).zip(decoder.parameters())
        {
            match decoded.iter().find(|(name, _)| name == parameter.name()) {
                Some((_, values)) => assert_eq!(&imported.elements::<f32>().unwrap(), values),
                None => assert_eq!(imported, original),
            }
        }

        // A packed stack rejects a range beyond its experts and a scale that encodes NaN.
        let name = "layers.2.experts.w1.weight";
        let parameter = specification.parameters().find(|parameter| parameter.name() == name).unwrap();
        let packed = HashSet::from([name.to_string()]);
        assert!(matches!(
            read(&checkpoint, parameter, &packed, 0..5),
            Err(CheckpointError::Import { message })
                if message == "checkpoint array `layers.2.experts.w1.weight` leading axis range 0..5 is not within the \
                    leading extent 4",
        ));
        let scale = arrays.iter_mut().find(|(name, _)| name == "layers.2.experts.0.w1.weight_scale").unwrap();
        let mut bytes = scale.1.storage_bytes().to_vec();
        bytes[0] = u8::MAX;
        scale.1 = Array::from_elements(scale.1.r#type().as_ref().clone(), &bytes).unwrap();
        assert!(matches!(
            read(&test_checkpoint(&arrays), parameter, &packed, 0..1),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "layers.2.experts.w1.weight"
                    && message == "invalid block-scaled encoding: the MXFP4 scale byte `0xff` encodes NaN",
        ));
    }

    #[test]
    fn test_mistral_5_importer_import() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::random(&configuration, 7).unwrap();
        let mut arrays = export_mistral_5_decoder(&configuration, &decoder, false).unwrap();
        arrays[0].1 = arrays[0].1.converted_to(DataType::BF16).unwrap();
        let importer = Mistral5Importer::new(configuration);
        let imported = importer.import(&test_checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        assert_eq!(imported.parameters().next(), Some(&arrays[0].1.converted_to(DataType::F32).unwrap()));
        assert_eq!(imported.parameters().skip(1).collect::<Vec<_>>(), decoder.parameters().skip(1).collect::<Vec<_>>());

        // Validation rejects an unexpected array before placing any parameter.
        arrays.push(("layers.0.extra".to_string(), Array::scalar(0f32).unwrap()));
        let place =
            |_: &ParameterPath, _: Array| -> Result<Array, CheckpointError> { panic!("placed before validation") };
        assert!(matches!(
            importer.import(&test_checkpoint(&arrays), place),
            Err(CheckpointError::Import { message }) if message == "unexpected checkpoint array `layers.0.extra`",
        ));
    }

    #[test]
    fn test_export_mistral_5_decoder() {
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::random(&configuration, 11).unwrap();
        let arrays = export_mistral_5_decoder(&configuration, &decoder, false).unwrap();
        assert_eq!(arrays[0].0, "tok_embeddings.weight");
        assert_eq!(arrays.last().unwrap().0, "output.weight");
        assert_eq!(arrays.len(), decoder.parameters().count());

        // The reduced experts do not fill whole scale blocks.
        assert!(matches!(
            export_mistral_5_decoder(&configuration, &decoder, true),
            Err(CheckpointError::Import { message })
                if message == "checkpoint array `layers.2.experts.w1.weight` cannot be stored as `MXFP4` experts",
        ));

        // Packing replaces each expert stack with the element and scale arrays of its experts, which the importer
        // decodes to the nearest `MXFP4` values of the masters.
        let configuration = packed_configuration();
        let decoder = Mistral5Decoder::random(&configuration, 11).unwrap();
        let stacked = export_mistral_5_decoder(&configuration, &decoder, false).unwrap();
        let packed = export_mistral_5_decoder(&configuration, &decoder, true).unwrap();
        let position = packed.iter().position(|(name, _)| name == "layers.2.experts.0.w1.weight_scale").unwrap();
        assert_eq!(packed[position].1.r#type().as_ref(), &ArrayType::new_static(DataType::U8, [64, 1]));
        assert_eq!(packed[position + 1].0, "layers.2.experts.0.w1.weight");
        assert_eq!(packed[position + 1].1.r#type().as_ref(), &ArrayType::new_static(DataType::U8, [64, 16]));
        assert!(packed.iter().all(|(name, _)| packed_prefix(name).is_none()));

        let importer = Mistral5Importer::new(configuration.clone());
        let imported = importer.import(&test_checkpoint(&packed), |_, array| Ok(array)).unwrap();
        let mut quantized = 0;
        for ((name, original), imported) in stacked.iter().zip(imported.parameters()) {
            if packed_prefix(name).is_none() {
                assert_eq!(imported, original);
                continue;
            }

            quantized += 1;
            let original = original.elements::<f32>().unwrap();
            let (elements, scales) = encode_mxfp4(&original).unwrap();
            assert_eq!(imported.elements::<f32>().unwrap(), decode_mxfp4(&elements, &scales).unwrap());
        }
        assert!(quantized > 0);

        // Decoded experts pack back to the same values, so a second round trip changes nothing.
        let repacked = export_mistral_5_decoder(&configuration, &imported, true).unwrap();
        assert_eq!(importer.import(&test_checkpoint(&repacked), |_, array| Ok(array)), Ok(imported));
    }

    #[test]
    fn test_export_mistral_5_decoder_slices() {
        let configuration = packed_configuration();
        let decoder = Mistral5Decoder::random(&configuration, 13).unwrap();
        let whole = export_mistral_5_decoder(&configuration, &decoder, false).unwrap();

        // Without packing, each parameter is read whole, and only once its array is requested.
        let ranges = RefCell::new(Vec::new());
        let read = |parameter: &ArraySpecification, array: &Array, range: Range<usize>| {
            ranges.borrow_mut().push((parameter.name().to_string(), range));
            Ok(array.clone())
        };
        let (specifications, mut arrays) =
            export_mistral_5_decoder_slices(&configuration, &decoder, false, read).unwrap();
        let expected = Mistral5Decoder::specification(&configuration);
        assert_eq!(specifications, expected.parameters().cloned().collect::<Vec<_>>());
        assert_eq!(*ranges.borrow(), vec![]);
        assert_eq!(arrays.next(), Some(Ok(whole[0].1.clone())));
        assert_eq!(*ranges.borrow(), vec![("tok_embeddings.weight".to_string(), 0..32)]);
        let rest = whole[1..].iter().map(|(_, array)| array.clone()).collect::<Vec<_>>();
        assert_eq!(arrays.collect::<Result<Vec<_>, _>>().unwrap(), rest);

        // With packing, each expert is read on its own and gives its scales followed by its elements.
        let packed = export_mistral_5_decoder(&configuration, &decoder, true).unwrap();
        let ranges = RefCell::new(Vec::new());
        let read = |parameter: &ArraySpecification, array: &Array, range: Range<usize>| {
            ranges.borrow_mut().push((parameter.name().to_string(), range.clone()));
            let shape = parameter.r#type().static_dimensions().unwrap();
            let size = shape[1..].iter().product::<usize>();
            let values = array.elements::<f32>()?;
            let r#type = ArrayType::new_static(DataType::F32, [&[range.len()], &shape[1..]].concat());
            Ok(Array::from_elements(r#type, &values[range.start * size..range.end * size])?)
        };
        let (specifications, arrays) = export_mistral_5_decoder_slices(&configuration, &decoder, true, read).unwrap();
        let arrays = arrays.collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(specifications.len(), packed.len());
        for ((specification, array), (name, expected)) in specifications.iter().zip(&arrays).zip(&packed) {
            assert_eq!((specification.name(), array), (name.as_str(), expected));
            assert_eq!(specification.r#type(), expected.r#type().as_ref());
        }
        let ranges = ranges.into_inner().into_iter().filter(|(name, _)| name == "layers.2.experts.w1.weight");
        assert_eq!(ranges.map(|(_, range)| range).collect::<Vec<_>>(), vec![0..1, 1..2, 2..3, 3..4]);

        // A range of another type is rejected under the name of its parameter, and iteration continues after it.
        let read = |_: &ArraySpecification, _: &Array, _: Range<usize>| Ok(Array::scalar(0f32)?);
        let (_, mut arrays) = export_mistral_5_decoder_slices(&configuration, &decoder, true, read).unwrap();
        assert!(matches!(
            arrays.next(),
            Some(Err(CheckpointError::InvalidArray { name, message }))
                if name == "tok_embeddings.weight"
                    && message == "expected `f32[32, 16]` but got `f32[]`",
        ));

        // The layout is checked before the first read.
        let configuration = Mistral5Configuration::reduced();
        let decoder = Mistral5Decoder::random(&configuration, 13).unwrap();
        let read = |_: &ArraySpecification, _: &Array, _: Range<usize>| -> Result<Array, CheckpointError> {
            panic!("read before validation")
        };
        assert!(matches!(
            export_mistral_5_decoder_slices(&configuration, &decoder, true, read).map(|_| ()),
            Err(CheckpointError::Import { message })
                if message == "checkpoint array `layers.2.experts.w1.weight` cannot be stored as `MXFP4` experts",
        ));
    }

    #[test]
    fn test_packed_prefix() {
        assert_eq!(packed_prefix("layers.5.experts.w1.weight"), Some(("layers.5.experts", "w1")));
        assert_eq!(packed_prefix("layers.5.experts.w2.weight"), Some(("layers.5.experts", "w2")));
        assert_eq!(packed_prefix("layers.5.shared_experts.w1.weight"), None);
    }
}
