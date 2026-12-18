#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg"
)]

//! Train and run [Inkling 2](inkling) and [Gemma 4](gemma) with the same parameter trees and array operations.
//! Use a [tokenizer](tokenizers) and a [renderer](renderers) to turn a conversation into tokens and a supervision
//! mask. [Pack](DecoderInputs::pack) documents into a padded row to align each supervised token with the state that
//! predicts it. A new document starts a new attention and convolution history.
//!
//! # Scoring a Document
//!
//! Start with a small, randomly initialized Gemma 4 decoder. The last input predicts no target here. To generate
//! another token, request just its state and [project](Gemma4Model::project) it over the vocabulary.
//!
//! ```
//! use ryft_core::Array;
//! use ryft_models::{
//!     DecoderInputs, Gemma4Cache, Gemma4Configuration, Gemma4Decoder, Gemma4Variant, RenderedConversation,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
//! let weights = Gemma4Decoder::random(&configuration, 7)?;
//! let model = configuration.bind(&weights)?;
//! let document = RenderedConversation::new(vec![2, 7, 5], vec![false, false, true], vec![])?;
//! let (inputs, targets) = DecoderInputs::pack(&[document], 3)?;
//! assert_eq!(targets.weights().elements::<f32>()?, vec![0.0, 1.0, 0.0]);
//! let loss = model.loss(&inputs, &targets)?;
//! assert!(loss.elements::<f32>()?[0].is_finite());
//!
//! let cache = Gemma4Cache::zeros(&configuration, 1, 8)?;
//! let rows = Array::vector(vec![2i32])?;
//! let (states, next) = model.extend(&inputs, &cache, &rows)?;
//! let logits = model.project(&states)?;
//! assert_eq!(logits.elements::<f32>()?.len(), configuration.vocabulary_size());
//! assert_eq!(next.lengths().elements::<i32>()?, vec![3]);
//! # Ok(())
//! # }
//! ```
//!
//! # Parameters and Execution
//!
//! [Import](ryft_checkpoints::Importer::import) floating-point parameters for training. Each importer hands one
//! array at a time to the caller. Use [`Gemma4Importer::import_slices`] or [`Inkling2Importer::import_slices`]
//! for large parameters. [`Inkling2Importer::import_quantized`] preserves the packed expert weights for inference.
//!
//! Both decoders are [parameterized structures](ryft_core::Parameterized). Bind the configuration to the weights
//! inside a transformation to differentiate or compile the same [layers] and [scoring] functions. Keep a cache
//! with the weights that produced it. After an optimizer update, recompute the prefix before resuming generation.

mod attention;
pub mod errors;
pub mod experts;
pub mod gemma;
pub mod inkling;
pub mod json;
pub mod layers;
mod parameters;
pub mod renderers;
pub mod scoring;
pub mod sequences;
pub mod tokenizers;

pub use attention::DecoderOperations;
pub use errors::Error;
pub use experts::{
    BlockScaledExpertProjector, BlockScaledFormat, BlockScaledProjections, ExpertProjection, ExpertProjector,
    FloatingExpertProjector, QuantizedExpertProjector,
};
pub use gemma::{
    Gemma4Cache, Gemma4Configuration, Gemma4ConfigurationError, Gemma4Decoder, Gemma4Importer, Gemma4Model,
    Gemma4Variant, export_gemma_4_decoder,
};
pub use inkling::{
    Inkling2Cache, Inkling2Configuration, Inkling2ConfigurationError, Inkling2Decoder, Inkling2Importer,
    Inkling2LoopConfiguration, Inkling2Model, export_inkling_2_decoder,
};
pub use json::{JsonError, JsonValue};
pub use renderers::{
    ContentPart, Conversation, Gemma4Renderer, Inkling2Renderer, Message, ReasoningEffort, RenderedConversation,
    Renderer, RendererError, Role, Tool, ToolCall,
};
pub use sequences::{DecoderInputs, Targets};
pub use tokenizers::{HuggingFaceTokenizer, SpecialTokenHandling, TokenDecoder, TokenId, Tokenizer, TokenizerError};

// TODO(eaplatanios): Review this module.
