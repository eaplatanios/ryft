#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg"
)]

//! Train and run [Inkling 2](inkling), [Gemma 4](gemma), [Mistral 5](mistral) and [Muse Glimmer 1.5](muse) with the
//! same parameterized structures and array operations. Use a [tokenizer](ryft_sequences::tokenizers::Tokenizer) and a
//! [renderer](ryft_sequences::renderers::Renderer) to turn a conversation into tokens and a supervision mask.
//! [Pack](DecoderInputs::pack) documents into a padded row to align each supervised token with the state that predicts
//! it. A new document starts a new attention and convolution history.
//!
//! # Scoring a Document
//!
//! Start with a small, randomly initialized Gemma 4 decoder. The last input predicts no target here. To generate
//! another token, request just its state and [project](Gemma4Model::project) it over the vocabulary.
//!
//! ```
//! use ryft_core::Array;
//! use ryft_models::{DecoderInputs, Gemma4Cache, Gemma4Configuration, Gemma4Decoder, Gemma4Variant};
//! use ryft_sequences::renderers::RenderedConversation;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
//! let weights = Gemma4Decoder::random(&configuration, 7)?;
//! let model = configuration.bind(&weights)?;
//! let document = RenderedConversation::new(vec![2, 7, 5], vec![false, false, true])?;
//! let (inputs, targets) = DecoderInputs::pack(&[document], 3)?;
//! assert_eq!(targets.weights().elements::<f32>()?, vec![0.0, 1.0, 0.0]);
//! let loss = model.loss(&inputs, &targets)?;
//! assert!(loss.elements::<f32>()?[0].is_finite());
//!
//! let cache = Gemma4Cache::zeros(&configuration, 1, 8)?;
//! let rows = Array::vector(vec![2i32])?;
//! let (states, next) = model.extend(&inputs, &cache, &rows, None, None)?;
//! let logits = model.project(&states)?;
//! assert_eq!(logits.elements::<f32>()?.len(), configuration.vocabulary_size());
//! assert_eq!(next.lengths().elements::<i32>()?, vec![3]);
//! # Ok(())
//! # }
//! ```
//!
//! # Parameters and Execution
//!
//! [Import](ryft_checkpoints::Importer::import) floating-point parameters for training. Each importer hands one array
//! at a time to the caller. Use the `import_slices` function of an importer, such as
//! [`Gemma4Importer::import_slices`], for large parameters. [`Inkling2Importer::with_quantized`] preserves the packed
//! expert weights for inference.
//!
//! The decoders are [parameterized structures](ryft_core::Parameterized). Bind the configuration to the weights inside
//! a transformation to differentiate or compile the same [layers] and [scoring] functions. Keep a cache, such as a
//! [`KeyValueCache`], with the weights that produced it. After an optimizer update, recompute the prefix before
//! resuming generation.
//!
//! Enable the `mosaic` feature to use Mosaic GPU kernels for [grouped `NVFP4` expert
//! projections](Nvfp4ExpertProjector::with_grouped_kernel) on XLA.

mod attention;
pub mod cache;
pub mod errors;
pub mod experts;
pub mod gemma;
pub mod inkling;
pub mod layers;
pub mod mistral;
pub mod muse;
mod parameters;
pub mod scoring;
pub mod sequences;

#[cfg(feature = "mosaic")]
mod mosaic;

pub use attention::DecoderOperations;
pub use cache::{KeyValueCache, KeyValueCacheLayout};
pub use errors::{ConfigurationError, Error};
pub use experts::{
    BlockScaledBackwardPrecision, BlockScaledExpertProjector, BlockScaledFormat, BlockScaledProjections,
    ExpertProjection, ExpertProjector, FloatingExpertProjector, Nvfp4ExpertKernel, Nvfp4ExpertProjector,
    QuantizedExpertProjector,
};
pub use gemma::{
    Gemma4Cache, Gemma4Configuration, Gemma4Decoder, Gemma4Importer, Gemma4Model, Gemma4Variant, export_gemma_4_decoder,
};
pub use inkling::{
    Inkling2Cache, Inkling2Configuration, Inkling2Decoder, Inkling2Importer, Inkling2LoopConfiguration, Inkling2Model,
    export_inkling_2_decoder,
};
pub use mistral::{
    Mistral5Cache, Mistral5Configuration, Mistral5Decoder, Mistral5Importer, Mistral5Model, Mistral5Operations,
    export_mistral_5_decoder, export_mistral_5_decoder_slices,
};
pub use muse::{
    MuseGlimmer1_5Cache, MuseGlimmer1_5Configuration, MuseGlimmer1_5Decoder, MuseGlimmer1_5Importer,
    MuseGlimmer1_5Model, export_muse_glimmer_1_5_decoder,
};
pub use sequences::{DecoderInputs, Targets};

#[cfg(feature = "mosaic")]
pub use mosaic::MosaicNvfp4ExpertKernel;

// TODO(eaplatanios): Review this module.

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::ops::Range;

    use pretty_assertions::assert_eq;
    use ryft_checkpoints::{ArrayCheckpoint, ArrayDescriptor, CheckpointError};
    use ryft_core::{Array, Typed};

    use crate::DecoderInputs;

    /// [`ArrayCheckpoint`] that holds its arrays in memory, in the order in which they are provided.
    pub(crate) struct MemoryCheckpoint {
        /// Descriptors of the arrays, whose byte ranges follow each other.
        pub(crate) descriptors: Vec<ArrayDescriptor>,

        /// Contents of the arrays.
        pub(crate) contents: Vec<Vec<u8>>,

        /// Largest request served by [`ArrayCheckpoint::read_bytes`], in bytes.
        pub(crate) largest_read: Cell<u64>,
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
    pub(crate) fn test_checkpoint(arrays: &[(String, Array)]) -> MemoryCheckpoint {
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

    /// Returns one row of `length` valid tokens at positions `start..start + length`, where each token is its position
    /// plus one.
    pub(crate) fn chunk(start: i32, length: usize) -> DecoderInputs<Array> {
        let positions = (start..start + length as i32).collect::<Vec<_>>();
        DecoderInputs::new(
            Array::matrix(1, length, positions.iter().map(|&position| position + 1).collect()).unwrap(),
            Array::matrix(1, length, positions).unwrap(),
            Array::matrix(1, length, vec![0i32; length]).unwrap(),
            Array::matrix(1, length, vec![true; length]).unwrap(),
        )
    }

    /// Asserts that two lists of `f32` values have the same length and agree element by element within the absolute
    /// `tolerance`.
    pub(crate) fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!((actual - expected).abs() <= tolerance, "element {index}: {actual} is not close to {expected}");
        }
    }
}
