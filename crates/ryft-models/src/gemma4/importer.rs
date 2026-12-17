//! Read the text, vision and audio parameters of a Gemma 4 release independently.
//!
//! [`Gemma4Importer`] accepts any [`ArrayCheckpoint`]. For Safetensors, open a single file with
//! `SafetensorsCheckpoint` or a sharded release's `model.safetensors.index.json` with `IndexedSafetensorsCheckpoint`.
//! The importer checks the requested layout before reading any payloads and converts floating-point arrays to `F32`
//! master parameters. The destination chooses placement and can convert them to the compute type.

use std::collections::HashSet;
use std::ops::Range;

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, Importer, import_arrays};
use ryft_core::{Array, DataType, Parameter, ParameterPath, Parameterized, ParameterizedFamily, ProgramError, Typed};

use crate::gemma4::audio::Gemma4AudioEncoder;
use crate::gemma4::configuration::{Gemma4Configuration, Gemma4Variant};
use crate::gemma4::decoder::Gemma4Decoder;
use crate::gemma4::vision::Gemma4VisionEncoder;
use crate::layers::random_array;

/// Imports a [`Gemma4Decoder`] by checkpoint name. [`Importer::import`] places whole parameters.
/// [`Self::import_slices`] lets the caller read a large embedding or expert stack in bounded pieces.
///
/// Both paths import the tied embedding once. E2B and E4B releases may store unused key and value projections
/// in layers that reuse another layer's history. The importer checks their shapes and leaves their bytes unread.
/// Use [`Self::import_vision`] and [`Self::import_audio`] separately to read the corresponding media parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4Importer {
    configuration: Gemma4Configuration,
}

impl Gemma4Importer {
    /// Creates an importer for the supplied decoder layout.
    pub fn new(configuration: Gemma4Configuration) -> Self {
        Self { configuration }
    }

    /// Returns the configuration used to check the checkpoint and build its parameterized structure.
    pub fn configuration(&self) -> &Gemma4Configuration {
        &self.configuration
    }

    /// Verifies the names, data types and shapes of the decoder parameters without reading tensor data.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for a missing, malformed or unexpected decoder array.
    pub fn validate(&self, checkpoint: &dyn ArrayCheckpoint) -> Result<(), CheckpointError> {
        self.validated_specification(checkpoint)?;
        Ok(())
    }

    /// Calls `place` with each decoder parameter's path, specification and a reader for half-open ranges of the
    /// leading axis. Reading `i..i + 1` of an expert stack materializes just one expert. The caller owns the
    /// returned arrays and must retain them until any asynchronous transfer completes.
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
    ) -> Result<Gemma4Decoder<P>, CheckpointError> {
        self.validated_specification(checkpoint)?.try_map_named_parameters(|path, parameter| {
            place(path, &parameter, &|range| {
                Ok(checkpoint.read_leading(parameter.name(), range)?.converted_to(DataType::F32)?)
            })
        })
    }

    /// Imports only the vision encoder, including its projection into the decoder's residual stream.
    ///
    /// # Errors
    ///
    /// Returns the first layout, read or placement error for the vision parameters.
    pub fn import_vision<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: impl FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
    ) -> Result<Gemma4VisionEncoder<P>, CheckpointError> {
        import_parameters(Gemma4VisionEncoder::specification(&self.configuration), checkpoint, place)
    }

    /// Imports only the audio parameters of E2B, E4B or 12B Unified.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for a decoder without audio support or the first layout, read or placement error.
    pub fn import_audio<P: Parameter>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: impl FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
    ) -> Result<Gemma4AudioEncoder<P>, CheckpointError> {
        import_parameters(Gemma4AudioEncoder::specification(&self.configuration)?, checkpoint, place)
    }

    /// Validates the complete decoder layout once before handing over the first parameter.
    fn validated_specification(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
    ) -> Result<Gemma4Decoder<ArraySpecification>, CheckpointError> {
        let configuration = &self.configuration;
        let decoder = Gemma4Decoder::specification(configuration);
        let mut expected = HashSet::new();
        for parameter in decoder.parameters() {
            validate_array(checkpoint, parameter.name(), &parameter.r#type().static_dimensions().unwrap())?;
            expected.insert(parameter.name().to_string());
        }

        // Official E checkpoints include full projections even for consumers. A floating export omits all three
        // redundant arrays. In either case no consumer has a separate optimizer state for these projections.
        for layer in 0..configuration.layer_count() {
            if configuration.shared_layer(layer).is_none() {
                continue;
            }

            let prefix = format!("model.language_model.layers.{layer}.self_attn");
            let key = format!("{prefix}.k_proj.weight");
            if checkpoint.array(&key).is_some() {
                let width = configuration.head_size(layer);
                let projection = [configuration.key_value_head_count(layer) * width, configuration.hidden_size()];
                let value = format!("{prefix}.v_proj.weight");
                let gain = format!("{prefix}.k_norm.weight");
                validate_array(checkpoint, &key, &projection)?;
                validate_array(checkpoint, &value, &projection)?;
                validate_array(checkpoint, &gain, &[width])?;
                expected.extend([key, value, gain]);
            }
        }

        for array in checkpoint.arrays() {
            let name = array.name();
            let media = name.starts_with("model.embed_vision.")
                || match configuration.variant() {
                    Gemma4Variant::E2B | Gemma4Variant::E4B => {
                        name.starts_with("model.vision_tower.")
                            || name.starts_with("model.audio_tower.")
                            || name.starts_with("model.embed_audio.")
                    }
                    Gemma4Variant::Unified12B => {
                        name.starts_with("model.vision_embedder.") || name.starts_with("model.embed_audio.")
                    }
                    Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B => name.starts_with("model.vision_tower."),
                };
            if !media && !expected.contains(name) {
                return Err(CheckpointError::Import {
                    message: format!("unexpected Gemma 4 checkpoint array `{name}`"),
                });
            }
        }

        Ok(decoder)
    }
}

impl Importer<dyn ArrayCheckpoint + '_> for Gemma4Importer {
    type Value = Array;
    type Parameters<P: Parameter> = Gemma4Decoder<P>;

    fn import<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: F,
    ) -> Result<Self::Parameters<P>, CheckpointError> {
        import_arrays(
            self.validated_specification(checkpoint)?,
            |parameter| Ok(checkpoint.read(parameter.name())?.converted_to(DataType::F32)?),
            place,
        )
    }
}

impl Gemma4Decoder<Array> {
    /// Generates deterministic `F32` parameters for testing and experiments. Norm gains, router scales and layer
    /// scalars start at one. Matrices use independent uniform streams keyed by checkpoint name and `seed`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a parameter cannot be materialized on the host.
    pub fn random(configuration: &Gemma4Configuration, seed: u64) -> Result<Self, ProgramError> {
        Gemma4Decoder::specification(configuration).try_map_parameters(|parameter| {
            let shape = parameter.r#type().static_dimensions().unwrap();
            if shape.len() == 1 {
                Array::from_elements(parameter.r#type().clone(), &vec![1f32; shape[0]])
            } else {
                random_array(&parameter, 0.0, (3.0 / *shape.last().unwrap() as f32).sqrt(), seed)
            }
        })
    }
}

/// Exports the decoder's `F32` master parameters under release names in parameter traversal order. The tied
/// embedding appears once and layers that reuse earlier keys and values have no redundant projections.
///
/// # Errors
///
/// Returns a [`CheckpointError`] if the structure, shapes or element types disagree with `configuration`.
pub fn export_gemma4_decoder(
    configuration: &Gemma4Configuration,
    decoder: &Gemma4Decoder<Array>,
) -> Result<Vec<(String, Array)>, CheckpointError> {
    let specification = Gemma4Decoder::specification(configuration);
    decoder.validate_parameter_structure(&specification.parameter_paths().collect::<Vec<_>>())?;
    specification
        .parameters()
        .zip(decoder.parameters())
        .map(|(parameter, array)| {
            if array.r#type().as_ref() != parameter.r#type() {
                return Err(CheckpointError::InvalidArray {
                    name: parameter.name().to_string(),
                    message: format!("expected `{}` but got `{}`", parameter.r#type(), array.r#type()),
                });
            }

            Ok((parameter.name().to_string(), array.clone()))
        })
        .collect()
}

/// Validates one parameter's shape and supported floating-point encoding.
pub(super) fn validate_array(
    checkpoint: &dyn ArrayCheckpoint,
    name: &str,
    shape: &[usize],
) -> Result<(), CheckpointError> {
    let array = checkpoint.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
    if array.shape() != shape || !matches!(array.data_type(), DataType::F32 | DataType::BF16 | DataType::F16) {
        return Err(CheckpointError::InvalidArray {
            name: name.to_string(),
            message: format!(
                "expected `f32`, `bf16` or `f16` with shape {shape:?} but got `{}` with shape {:?}",
                array.data_type(),
                array.shape(),
            ),
        });
    }

    Ok(())
}

/// Checks a media parameter group before placing its first array. Other groups remain unread.
fn import_parameters<S, P, F>(
    specifications: S,
    checkpoint: &dyn ArrayCheckpoint,
    place: F,
) -> Result<S::To<P>, CheckpointError>
where
    S: Parameterized<ArraySpecification>,
    S::Family: ParameterizedFamily<P>,
    P: Parameter,
    F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
{
    for parameter in specifications.parameters() {
        validate_array(checkpoint, parameter.name(), &parameter.r#type().static_dimensions().unwrap())?;
    }

    import_arrays(
        specifications,
        |parameter| Ok(checkpoint.read(parameter.name())?.converted_to(DataType::F32)?),
        place,
    )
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

    use super::*;

    /// Writes a complete file in memory to exercise both whole-array and range reads.
    #[cfg(feature = "safetensors")]
    fn checkpoint(arrays: &[(String, Array)]) -> SafetensorsCheckpoint<Cursor<Vec<u8>>> {
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, arrays, &BTreeMap::new()).unwrap();
        SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "gemma4").unwrap()
    }

    #[test]
    fn test_gemma4_importer_new() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!(Gemma4Importer::new(configuration.clone()).configuration, configuration);
    }

    #[test]
    fn test_gemma4_importer_configuration() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Moe26BA4B);
        assert_eq!(Gemma4Importer::new(configuration.clone()).configuration(), &configuration);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_gemma4_importer_validate() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E2B);
        let decoder = Gemma4Decoder::random(&configuration, 42).unwrap();
        let mut arrays = export_gemma4_decoder(&configuration, &decoder).unwrap();
        let importer = Gemma4Importer::new(configuration);
        assert_eq!(importer.validate(&checkpoint(&arrays)), Ok(()));

        // The release stores projections for a layer that instead consumes its predecessor's keys and values.
        let projection = Array::matrix(4, 16, vec![0f32; 64]).unwrap();
        arrays.push(("model.language_model.layers.2.self_attn.k_proj.weight".to_string(), projection.clone()));
        assert!(matches!(
            importer.validate(&checkpoint(&arrays)),
            Err(CheckpointError::UnknownArray { name })
                if name == "model.language_model.layers.2.self_attn.v_proj.weight",
        ));
        arrays.push(("model.language_model.layers.2.self_attn.v_proj.weight".to_string(), projection));
        arrays.push((
            "model.language_model.layers.2.self_attn.k_norm.weight".to_string(),
            Array::vector(vec![1f32; 4]).unwrap(),
        ));
        assert_eq!(importer.validate(&checkpoint(&arrays)), Ok(()));

        // A separate output matrix would silently break weight tying.
        arrays.push(("lm_head.weight".to_string(), arrays[0].1.clone()));
        assert!(matches!(
            importer.import(&checkpoint(&arrays), |_, _| -> Result<Array, _> { panic!("placed before validation") }),
            Err(CheckpointError::Import { message })
                if message == "unexpected Gemma 4 checkpoint array `lm_head.weight`",
        ));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_gemma4_importer_import_slices() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Moe26BA4B);
        let decoder = Gemma4Decoder::random(&configuration, 11).unwrap();
        let arrays = export_gemma4_decoder(&configuration, &decoder).unwrap();
        let mut paths = decoder.parameter_paths();
        let imported = Gemma4Importer::new(configuration)
            .import_slices(&checkpoint(&arrays), |path, parameter, read| {
                assert_eq!(paths.next().as_ref(), Some(path));
                let shape = parameter.r#type().static_dimensions().unwrap();
                let mut bytes = Vec::new();
                for row in 0..shape[0] {
                    bytes.extend_from_slice(read(row..row + 1)?.storage_bytes());
                }
                Ok(Array::new(parameter.r#type().clone(), bytes)?)
            })
            .unwrap();
        assert_eq!(imported, decoder);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_gemma4_importer_import_vision() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Unified12B);
        let specification = Gemma4VisionEncoder::specification(&configuration);
        let arrays = specification
            .parameters()
            .map(|parameter| (parameter.name().to_string(), random_array(parameter, 0.0, 0.1, 12).unwrap()))
            .collect::<Vec<_>>();
        let vision = Gemma4Importer::new(configuration)
            .import_vision(&checkpoint(&arrays), |_, array| Ok(array))
            .unwrap();
        assert_eq!(vision.parameters().collect::<Vec<_>>(), arrays.iter().map(|(_, array)| array).collect::<Vec<_>>());
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_gemma4_importer_import_audio() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Unified12B);
        let projection = Array::matrix(16, 640, vec![1f32; 16 * 640]).unwrap();
        let source = checkpoint(&[("model.embed_audio.embedding_projection.weight".to_string(), projection.clone())]);
        let audio = Gemma4Importer::new(configuration).import_audio(&source, |_, array| Ok(array)).unwrap();
        assert_eq!(audio.parameters().collect::<Vec<_>>(), [&projection]);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_gemma4_importer_import() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let decoder = Gemma4Decoder::random(&configuration, 7).unwrap();
        let mut arrays = export_gemma4_decoder(&configuration, &decoder).unwrap();
        arrays[0].1 = arrays[0].1.converted_to(DataType::BF16).unwrap();
        let imported = Gemma4Importer::new(configuration).import(&checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        assert_eq!(imported.parameters().next(), Some(&arrays[0].1.converted_to(DataType::F32).unwrap()));
        assert_eq!(imported.parameters().skip(1).collect::<Vec<_>>(), decoder.parameters().skip(1).collect::<Vec<_>>());
    }

    #[test]
    fn test_gemma4_decoder_random() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let decoder = Gemma4Decoder::random(&configuration, 7).unwrap();
        assert_eq!(Gemma4Decoder::random(&configuration, 7).unwrap(), decoder);
        assert_ne!(Gemma4Decoder::random(&configuration, 8).unwrap(), decoder);
    }

    #[test]
    fn test_export_gemma4_decoder() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        let decoder = Gemma4Decoder::random(&configuration, 11).unwrap();
        let arrays = export_gemma4_decoder(&configuration, &decoder).unwrap();
        assert_eq!(arrays[0].0, "model.language_model.embed_tokens.weight");
        assert_eq!(arrays[1].0, "model.language_model.embed_tokens_per_layer.weight");
        assert_eq!(arrays.last().unwrap().0, "model.language_model.norm.weight");
        assert_eq!(arrays.len(), 5 + 4 * 17 - 2 * 3);
    }
}
