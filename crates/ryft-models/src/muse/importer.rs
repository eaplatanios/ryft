//! Read the text decoder parameters of a Muse Glimmer 1.5 release.
//!
//! [`MuseGlimmer1_5Importer`] accepts any [`ArrayCheckpoint`]. For Safetensors, open a single file with
//! `SafetensorsCheckpoint` or the release's `model.safetensors.index.json` with `IndexedSafetensorsCheckpoint`. The
//! importer checks the decoder layout before reading any payloads and converts floating-point arrays to `F32` master
//! parameters. The destination chooses placement and can convert them to the compute type.

use std::ops::Range;

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, Importer, import_arrays};
use ryft_core::{Array, DataType, Parameter, ParameterPath, Parameterized};

use crate::muse::configuration::MuseGlimmer1_5Configuration;
use crate::muse::decoder::MuseGlimmer1_5Decoder;
use crate::parameters::{FLOAT_TYPES, export_parameters, validate_known_arrays, validate_parameters};

/// Checkpoint name prefixes of the vision encoder, its adapter and its projection into the decoder.
const VISION_PREFIXES: &[&str] = &["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."];

/// Imports a [`MuseGlimmer1_5Decoder`] by checkpoint name. [`Importer::import`] places whole parameters.
/// [`Self::import_slices`] lets the caller read a large embedding or output projection in bounded pieces. Both paths
/// leave the vision arrays of the release unread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseGlimmer1_5Importer {
    /// Decoder layout that the checkpoint must match.
    configuration: MuseGlimmer1_5Configuration,
}

impl MuseGlimmer1_5Importer {
    /// Creates an importer for the supplied decoder layout.
    pub fn new(configuration: MuseGlimmer1_5Configuration) -> Self {
        Self { configuration }
    }

    /// Returns the configuration used to check the checkpoint and build its parameterized structure.
    pub fn configuration(&self) -> &MuseGlimmer1_5Configuration {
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
    /// axis. Reading `i..i + 1` of the embedding materializes just one row. The caller owns the returned arrays and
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
    ) -> Result<MuseGlimmer1_5Decoder<P>, CheckpointError> {
        self.validated_specification(checkpoint)?.try_map_named_parameters(|path, parameter| {
            place(path, &parameter, &|range| {
                Ok(checkpoint.read_leading(parameter.name(), range)?.converted_to(DataType::F32)?)
            })
        })
    }

    /// Validates the complete decoder layout once before handing over the first parameter.
    fn validated_specification(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
    ) -> Result<MuseGlimmer1_5Decoder<ArraySpecification>, CheckpointError> {
        let decoder = MuseGlimmer1_5Decoder::specification(&self.configuration);
        let expected = validate_parameters(checkpoint, &decoder, FLOAT_TYPES)?;
        validate_known_arrays(checkpoint, &expected, |name| {
            VISION_PREFIXES.iter().any(|prefix| name.starts_with(prefix))
        })?;
        Ok(decoder)
    }
}

impl Importer<dyn ArrayCheckpoint + '_> for MuseGlimmer1_5Importer {
    type Value = Array;
    type Parameters<P: Parameter> = MuseGlimmer1_5Decoder<P>;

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

/// Exports the decoder's `F32` master parameters under release names in parameter traversal order.
///
/// # Errors
///
/// Returns a [`CheckpointError`] if the structure, shapes or element types disagree with `configuration`.
pub fn export_muse_glimmer_1_5_decoder(
    configuration: &MuseGlimmer1_5Configuration,
    decoder: &MuseGlimmer1_5Decoder<Array>,
) -> Result<Vec<(String, Array)>, CheckpointError> {
    export_parameters(&MuseGlimmer1_5Decoder::specification(configuration), decoder)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::tests::test_checkpoint;

    use super::*;

    #[test]
    fn test_muse_glimmer_1_5_importer_new() {
        let configuration = MuseGlimmer1_5Configuration::new();
        assert_eq!(MuseGlimmer1_5Importer::new(configuration.clone()).configuration, configuration);
    }

    #[test]
    fn test_muse_glimmer_1_5_importer_configuration() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        assert_eq!(MuseGlimmer1_5Importer::new(configuration.clone()).configuration(), &configuration);
    }

    #[test]
    fn test_muse_glimmer_1_5_importer_validate() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 42).unwrap();
        let mut arrays = export_muse_glimmer_1_5_decoder(&configuration, &decoder).unwrap();
        let importer = MuseGlimmer1_5Importer::new(configuration);
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));

        // The vision arrays of the release are left unread.
        arrays.push(("model.vision_adapter.fc1.weight".to_string(), Array::scalar(0f32).unwrap()));
        assert_eq!(importer.validate(&test_checkpoint(&arrays)), Ok(()));

        // The decoder has no learned query or key normalization gains.
        let mut normalized = arrays.clone();
        normalized.push((
            "model.language_model.layers.0.self_attn.q_norm.weight".to_string(),
            Array::vector(vec![1f32; 8]).unwrap(),
        ));
        assert!(matches!(
            importer.validate(&test_checkpoint(&normalized)),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `model.language_model.layers.0.self_attn.q_norm.weight`",
        ));

        let head = arrays.iter().position(|(name, _)| name == "lm_head.weight").unwrap();
        arrays[head].1 = Array::matrix(32, 8, vec![0f32; 256]).unwrap();
        assert!(matches!(
            importer.validate(&test_checkpoint(&arrays)),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "lm_head.weight"
                    && message == "expected `f32` or `bf16` or `f16` with shape `[32, 16]` but got `f32` with shape \
                                   `[32, 8]`",
        ));

        arrays.remove(head);
        assert!(matches!(
            importer.validate(&test_checkpoint(&arrays)),
            Err(CheckpointError::UnknownArray { name }) if name == "lm_head.weight",
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_importer_import_slices() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 11).unwrap();
        let arrays = export_muse_glimmer_1_5_decoder(&configuration, &decoder).unwrap();
        let mut paths = decoder.parameter_paths();
        let imported = MuseGlimmer1_5Importer::new(configuration)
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
    fn test_muse_glimmer_1_5_importer_import() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 7).unwrap();
        let mut arrays = export_muse_glimmer_1_5_decoder(&configuration, &decoder).unwrap();
        arrays[0].1 = arrays[0].1.converted_to(DataType::BF16).unwrap();
        let importer = MuseGlimmer1_5Importer::new(configuration);
        let imported = importer.import(&test_checkpoint(&arrays), |_, array| Ok(array)).unwrap();
        assert_eq!(imported.parameters().next(), Some(&arrays[0].1.converted_to(DataType::F32).unwrap()));
        assert_eq!(imported.parameters().skip(1).collect::<Vec<_>>(), decoder.parameters().skip(1).collect::<Vec<_>>());

        // Validation rejects an unexpected array before placing any parameter.
        arrays.push(("model.language_model.extra".to_string(), Array::scalar(0f32).unwrap()));
        let place =
            |_: &ParameterPath, _: Array| -> Result<Array, CheckpointError> { panic!("placed before validation") };
        assert!(matches!(
            importer.import(&test_checkpoint(&arrays), place),
            Err(CheckpointError::Import { message })
                if message == "unexpected checkpoint array `model.language_model.extra`",
        ));
    }

    #[test]
    fn test_export_muse_glimmer_1_5_decoder() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        let decoder = MuseGlimmer1_5Decoder::random(&configuration, 11).unwrap();
        let arrays = export_muse_glimmer_1_5_decoder(&configuration, &decoder).unwrap();
        assert_eq!(arrays[0].0, "model.language_model.embed_tokens.weight");
        assert_eq!(arrays[1].0, "model.language_model.layers.0.input_layernorm.weight");
        assert_eq!(arrays[arrays.len() - 2].0, "model.language_model.norm.weight");
        assert_eq!(arrays.last().unwrap().0, "lm_head.weight");

        // Three top-level arrays and 12 per layer, as in the release.
        assert_eq!(arrays.len(), 3 + 4 * 12);
    }
}
