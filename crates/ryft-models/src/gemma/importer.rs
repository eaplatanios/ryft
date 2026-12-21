//! Read the text, vision and audio parameters of a Gemma 4 release independently.
//!
//! [`Gemma4Importer`] accepts any [`ArrayCheckpoint`]. For Safetensors, open a single file with `SafetensorsCheckpoint`
//! or a sharded release's `model.safetensors.index.json` with `IndexedSafetensorsCheckpoint`. The importer checks the
//! requested layout before reading any payloads and converts floating-point arrays to `F32` master parameters. The
//! destination chooses placement and can convert them to the compute type.

use std::ops::Range;

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, Importer, import_arrays};
use ryft_core::{Array, DataType, Parameter, ParameterPath, Parameterized};

use crate::cache::KeyValueCacheLayout;
use crate::gemma::audio::Gemma4AudioEncoder;
use crate::gemma::configuration::{Gemma4Configuration, Gemma4Variant};
use crate::gemma::decoder::Gemma4Decoder;
use crate::gemma::vision::Gemma4VisionEncoder;
use crate::parameters::{
    FLOAT_TYPES, export_parameters, import_parameters, validate_known_arrays, validate_parameter, validate_parameters,
};

/// Checkpoint name prefixes of the vision encoders of all variants and their projection into the decoder.
const VISION_PREFIXES: &[&str] = &["model.vision_tower.", "model.embed_vision.", "model.vision_embedder."];

/// Checkpoint name prefixes of the audio encoders of all variants and their projection into the decoder.
const AUDIO_PREFIXES: &[&str] = &["model.audio_tower.", "model.embed_audio."];

/// Imports a [`Gemma4Decoder`] by checkpoint name. [`Importer::import`] places whole parameters.
/// [`Self::import_slices`] lets the caller read a large embedding or expert stack in bounded pieces.
///
/// Both paths import the tied embedding once. E2B and E4B releases may store unused key and value projections in layers
/// that reuse another layer's history. The importer checks their shapes and leaves their bytes unread. Use
/// [`Self::import_vision`] and [`Self::import_audio`] separately to read the corresponding media parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4Importer {
    /// Decoder layout that the checkpoint must match.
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

    /// Verifies the names, data types and shapes of the decoder parameters without reading array data.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for a missing, malformed or unexpected decoder array.
    pub fn validate(&self, checkpoint: &dyn ArrayCheckpoint) -> Result<(), CheckpointError> {
        self.validated_specification(checkpoint)?;
        Ok(())
    }

    /// Calls `place` with each decoder parameter's path, specification and a reader for half-open ranges of the leading
    /// axis. Reading `i..i + 1` of an expert stack materializes just one expert. The caller owns the returned arrays
    /// and must retain them until any asynchronous transfer completes.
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
        import_parameters(
            Gemma4VisionEncoder::specification(&self.configuration),
            VISION_PREFIXES,
            FLOAT_TYPES,
            checkpoint,
            place,
        )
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
        import_parameters(
            Gemma4AudioEncoder::specification(&self.configuration)?,
            AUDIO_PREFIXES,
            FLOAT_TYPES,
            checkpoint,
            place,
        )
    }

    /// Validates the complete decoder layout once before handing over the first parameter.
    fn validated_specification(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
    ) -> Result<Gemma4Decoder<ArraySpecification>, CheckpointError> {
        let configuration = &self.configuration;
        let decoder = Gemma4Decoder::specification(configuration);
        let mut expected = validate_parameters(checkpoint, &decoder, FLOAT_TYPES)?;

        // E2B and E4B releases include full projections even for consumers. An export from `export_gemma_4_decoder`
        // omits all three redundant arrays. In either case no consumer has a separate optimizer state for these
        // projections.
        for layer in configuration.history_count()..configuration.layer_count() {
            let prefix = format!("model.language_model.layers.{layer}.self_attn");
            let key = format!("{prefix}.k_proj.weight");
            if checkpoint.array(&key).is_some() {
                let width = configuration.head_size(layer);
                let projection = [configuration.key_value_head_count(layer) * width, configuration.hidden_size()];
                expected.insert(validate_parameter(checkpoint, &key, &projection, FLOAT_TYPES)?.name());
                let value = format!("{prefix}.v_proj.weight");
                expected.insert(validate_parameter(checkpoint, &value, &projection, FLOAT_TYPES)?.name());
                let gain = format!("{prefix}.k_norm.weight");
                expected.insert(validate_parameter(checkpoint, &gain, &[width], FLOAT_TYPES)?.name());
            }
        }

        // Each variant stores only the media prefixes that its own encoders read.
        let tower = ["model.vision_tower.", "model.embed_vision."];
        let (vision, audio): (&[&str], &[&str]) = match configuration.variant() {
            Gemma4Variant::E2B | Gemma4Variant::E4B => (&tower, AUDIO_PREFIXES),
            Gemma4Variant::Unified12B => (&["model.embed_vision.", "model.vision_embedder."], &["model.embed_audio."]),
            Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B => (&tower, &[]),
        };
        validate_known_arrays(checkpoint, &expected, |name| {
            vision.iter().chain(audio).any(|prefix| name.starts_with(prefix))
        })?;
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

/// Exports the decoder's `F32` master parameters under release names in parameter traversal order. The tied embedding
/// appears once and layers that reuse earlier keys and values have no redundant projections.
///
/// # Errors
///
/// Returns a [`CheckpointError`] if the structure, shapes or element types disagree with `configuration`.
pub fn export_gemma_4_decoder(
    configuration: &Gemma4Configuration,
    decoder: &Gemma4Decoder<Array>,
) -> Result<Vec<(String, Array)>, CheckpointError> {
    export_parameters(&Gemma4Decoder::specification(configuration), decoder)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::parameters::random_array;
    use crate::tests::test_checkpoint;

    use super::*;

    #[test]
    fn test_gemma_4_importer_new() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!(Gemma4Importer::new(configuration.clone()).configuration, configuration);
    }

    #[test]
    fn test_gemma_4_importer_configuration() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Moe26BA4B);
        assert_eq!(Gemma4Importer::new(configuration.clone()).configuration(), &configuration);
    }

    #[test]
    fn test_gemma_4_importer_validate() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E2B);
        let decoder = Gemma4Decoder::random(&configuration, 42).unwrap();
        let mut arrays = export_gemma_4_decoder(&configuration, &decoder).unwrap();
        let importer = Gemma4Importer::new(configuration);
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));

        // The release stores projections for a layer that instead consumes its predecessor's keys and values.
        let projection = Array::matrix(4, 16, vec![0f32; 64]).unwrap();
        arrays.push(("model.language_model.layers.2.self_attn.k_proj.weight".to_string(), projection.clone()));
        assert!(matches!(
            importer.validate(&test_checkpoint(&arrays)),
            Err(CheckpointError::UnknownArray { name })
                if name == "model.language_model.layers.2.self_attn.v_proj.weight",
        ));
        arrays.push(("model.language_model.layers.2.self_attn.v_proj.weight".to_string(), projection));
        arrays.push((
            "model.language_model.layers.2.self_attn.k_norm.weight".to_string(),
            Array::vector(vec![1f32; 4]).unwrap(),
        ));
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));

        // The media arrays of this variant are left to the media importers, while those of 12B Unified are unexpected.
        arrays.push(("model.audio_tower.extra".to_string(), Array::scalar(0f32).unwrap()));
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));
        let mut unified = arrays.clone();
        unified.push(("model.vision_embedder.extra".to_string(), Array::scalar(0f32).unwrap()));
        assert!(matches!(
            importer.validate(&test_checkpoint(&unified)),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `model.vision_embedder.extra`",
        ));

        // A separate output matrix would silently break weight tying.
        arrays.push(("lm_head.weight".to_string(), arrays[0].1.clone()));
        assert!(matches!(
            importer.validate(&test_checkpoint(&arrays)),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `lm_head.weight`",
        ));
    }

    #[test]
    fn test_gemma_4_importer_import_slices() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Moe26BA4B);
        let decoder = Gemma4Decoder::random(&configuration, 11).unwrap();
        let arrays = export_gemma_4_decoder(&configuration, &decoder).unwrap();
        let mut paths = decoder.parameter_paths();
        let imported = Gemma4Importer::new(configuration)
            .import_slices(&test_checkpoint(&arrays), |path, parameter, read| {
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

    #[test]
    fn test_gemma_4_importer_import_vision() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Unified12B);
        let specification = Gemma4VisionEncoder::specification(&configuration);
        let mut arrays = specification
            .parameters()
            .map(|parameter| (parameter.name().to_string(), random_array(parameter, 0.0, 0.1, 12).unwrap()))
            .collect::<Vec<_>>();
        let importer = Gemma4Importer::new(configuration);
        let vision = importer.import_vision(&test_checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        assert_eq!(vision.parameters().collect::<Vec<_>>(), arrays.iter().map(|(_, array)| array).collect::<Vec<_>>());

        arrays.push(("model.vision_tower.extra".to_string(), Array::scalar(0f32).unwrap()));
        assert!(matches!(
            importer.import_vision::<Array>(&test_checkpoint(&arrays), |_, _| panic!("placed before validation")),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `model.vision_tower.extra`",
        ));
    }

    #[test]
    fn test_gemma_4_importer_import_audio() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Unified12B);
        let projection = Array::matrix(16, 640, vec![1f32; 16 * 640]).unwrap();
        let importer = Gemma4Importer::new(configuration);
        let mut arrays = vec![
            ("model.embed_audio.embedding_projection.weight".to_string(), projection.clone()),
            ("model.vision_embedder.patch_dense.bias".to_string(), Array::scalar(0f32).unwrap()),
        ];
        let audio = importer.import_audio(&test_checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        assert_eq!(audio.parameters().collect::<Vec<_>>(), [&projection]);

        arrays.push(("model.embed_audio.extra".to_string(), Array::scalar(0f32).unwrap()));
        assert!(matches!(
            importer.import_audio::<Array>(&test_checkpoint(&arrays), |_, _| panic!("placed before validation")),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `model.embed_audio.extra`",
        ));
    }

    #[test]
    fn test_gemma_4_importer_import() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
        let decoder = Gemma4Decoder::random(&configuration, 7).unwrap();
        let mut arrays = export_gemma_4_decoder(&configuration, &decoder).unwrap();
        arrays[0].1 = arrays[0].1.converted_to(DataType::BF16).unwrap();
        let importer = Gemma4Importer::new(configuration);
        let imported = importer.import(&test_checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        assert_eq!(imported.parameters().next(), Some(&arrays[0].1.converted_to(DataType::F32).unwrap()));
        assert_eq!(imported.parameters().skip(1).collect::<Vec<_>>(), decoder.parameters().skip(1).collect::<Vec<_>>());

        // Validation rejects an unexpected array before placing any parameter.
        arrays.push(("lm_head.weight".to_string(), arrays[0].1.clone()));
        let checkpoint = test_checkpoint(&arrays);
        assert!(matches!(
            importer.import(&checkpoint, |_, _| -> Result<Array, _> { panic!("placed before validation") }),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `lm_head.weight`",
        ));
    }

    #[test]
    fn test_export_gemma_4_decoder() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        let decoder = Gemma4Decoder::random(&configuration, 11).unwrap();
        let arrays = export_gemma_4_decoder(&configuration, &decoder).unwrap();
        assert_eq!(arrays[0].0, "model.language_model.embed_tokens.weight");
        assert_eq!(arrays[1].0, "model.language_model.embed_tokens_per_layer.weight");
        assert_eq!(arrays.last().unwrap().0, "model.language_model.norm.weight");

        // Five top-level arrays, 17 per layer, minus the key, gain and value of the two consumer layers.
        assert_eq!(arrays.len(), 5 + 4 * 17 - 2 * 3);
    }
}
