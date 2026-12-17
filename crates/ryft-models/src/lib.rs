#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg"
)]

//! Build a model, import its weights and turn messages into tokens for the decoder. The same model definition works
//! with host arrays and with tracers for differentiation or compilation. Model parameters form a [parameterized
//! structure](ryft_core::Parameterized), and the layers use the [`ArrayOperations`](ryft_core::ArrayOperations)
//! capabilities of the backend.
//!
//! For Inkling 2 inference, [`Inkling2Importer::import_quantized`] keeps the expert weights and scales from the
//! checkpoint. Pass a [`QuantizedExpertProjector`] to [`Inkling2Decoder::decode_step`] to reuse those weights as each
//! new token arrives. For training, [import](ryft_checkpoints::Importer::import) floating-point master parameters and
//! choose a [`FloatingExpertProjector`] or [`BlockScaledExpertProjector`].
//!
//! # Modules
//!
//!   - [`tokenizers`] converts between text and token identifiers ([`Tokenizer`], [`HuggingFaceTokenizer`]).
//!   - [`renderers`] converts between structured conversations and token sequences ([`Renderer`],
//!     [`Inkling2Renderer`]).
//!   - [`layers`] holds numerical building blocks that model definitions share.
//!   - [`experts`] abstracts the projections of routed experts ([`ExpertProjector`]), including the mixed precision
//!     training recipe of the Inkling 2 models ([`BlockScaledExpertProjector`]).
//!   - [`inkling2`] is the Inkling 2 model family ([`Inkling2Decoder`]) and the importer of its release checkpoints
//!     ([`Inkling2Importer`]), which implements the `Importer` trait of `ryft-checkpoints`.
//!   - [`json`] is an insertion ordered JSON value with exact number parsing, which renderers and configuration
//!     readers share.
//!
//! # From a Release to a Training Step
//!
//! The following outlines how the pieces fit together for the Inkling 2 Mini release.
//!
//! ```text
//!  `config.json` ───▶ `Inkling2Configuration` ─────────────────────────────┐
//!                                                                          ▼
//!  `model.safetensors` ──▶ `SafetensorsCheckpoint` ──▶ `Inkling2Importer` ──▶ `Inkling2Decoder<P>`
//!                               ▲                                          │
//!  `Manifest` ┄┄ validates ┄┄┄┄┄┘                                          ▼
//!                                                          `Inkling2Decoder::loss` ◀── `ExpertProjector`
//!  `tokenizer.json` ──▶ `HuggingFaceTokenizer` ──▶ `Inkling2Renderer` ──▶ tokens and supervision
//! ```
//!
//! The importer hands every decoded leaf to a function of the caller, which places it (e.g., on an accelerator), so
//! the leaf type `P` of the decoder is the value type of the backend that evaluates it.

pub mod errors;
pub mod experts;
pub mod inkling2;
pub mod json;
pub mod layers;
pub mod renderers;
pub mod tokenizers;

pub use errors::Error;
pub use experts::{
    BlockScaledExpertProjector, BlockScaledFormat, BlockScaledProjections, ExpertProjector, FloatingExpertProjector,
    QuantizedExpertProjector,
};
pub use inkling2::{
    Inkling2Cache, Inkling2Configuration, Inkling2ConfigurationError, Inkling2Decoder, Inkling2Importer,
    Inkling2Inputs, Inkling2LoopConfiguration, export_inkling2_decoder,
};
pub use json::{JsonError, JsonValue};
pub use renderers::{
    ContentPart, Conversation, Inkling2Renderer, Message, ReasoningEffort, RenderedConversation, Renderer,
    RendererError, Role, Tool, ToolCall,
};
pub use tokenizers::{HuggingFaceTokenizer, SpecialTokenHandling, TokenId, Tokenizer, TokenizerError};

// TODO(eaplatanios): Review this module.
