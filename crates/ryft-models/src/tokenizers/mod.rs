//! Tokenizers convert between text and the token identifiers that language models consume and produce.
//!
//! A [`Tokenizer`] encodes a fragment of text without inserting a start or end token. Use
//! [`SpecialTokenHandling::Literal`] for ordinary user text. Use [`SpecialTokenHandling::Parse`] for a trusted fragment
//! containing control tokens. [Renderers](crate::renderers) choose the control tokens and combine fragments into a
//! conversation. Decoding yields normalized text, which can differ from the input.
//!
//! [`HuggingFaceTokenizer`] reads the byte pair encoding definitions of Inkling 2 and Gemma 4 from `tokenizer.json`.
//! Use [`HuggingFaceTokenizer::encode_prompt`] to apply the release template to a plain completion prompt and
//! [`HuggingFaceTokenizer::decoder`] to decode output incrementally.
//!
//! # Release Parity Tests
//!
//! Set `RYFT_MODELS_INKLING_2_RELEASE_DIRECTORY` and `RYFT_MODELS_GEMMA_4_RELEASE_DIRECTORY` to the directories
//! containing `tokenizer.json` for Inkling 2 Mini and Gemma 4 31B-IT. Run
//! `cargo test -p ryft-models tokenizers:: -- --ignored` to compare token sequences with Hugging Face.

use thiserror::Error;

// TODO(eaplatanios): Review this module.

/// Error produced when loading a tokenizer definition, encoding text, or decoding tokens.
#[derive(Error, Clone, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    #[error("failed to read the tokenizer definition: {message}")]
    Io { message: String },

    #[error("invalid tokenizer definition: {message}")]
    InvalidDefinition { message: String },

    #[error("unsupported tokenizer definition: {message}")]
    UnsupportedDefinition { message: String },

    #[error("failed to encode text: {message}")]
    Encoding { message: String },

    #[error("failed to decode tokens: {message}")]
    Decoding { message: String },
}

pub mod hugging_face;

pub use hugging_face::{HuggingFaceTokenizer, TokenDecoder};

/// Identifier of a token in a tokenizer vocabulary.
pub type TokenId = u32;

/// Treatment of special token strings that occur in the text passed to [`Tokenizer::encode`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SpecialTokenHandling {
    /// Occurrences of special token strings in the text become their special token identifiers.
    Parse,

    /// The text is ordinary text, so special token strings in it are tokenized like any other characters.
    Literal,
}

/// Bidirectional mapping between text and sequences of [`TokenId`]s, backed by a vocabulary of token strings.
pub trait Tokenizer {
    /// Encodes a fragment of `text` without inserting start or end tokens. With [`SpecialTokenHandling::Literal`],
    /// the result contains no special identifiers. Encoding fails if the tokenizer cannot represent such a fragment.
    ///
    /// # Parameters
    ///
    ///   - `text`: Text to encode.
    ///   - `special_tokens`: Whether occurrences of special token strings in `text` become special tokens (i.e.,
    ///     [`SpecialTokenHandling::Parse`]) or are encoded as ordinary text (i.e., [`SpecialTokenHandling::Literal`]).
    fn encode(&self, text: &str, special_tokens: SpecialTokenHandling) -> Result<Vec<TokenId>, TokenizerError>;

    /// Decodes `tokens` into text. Decoding fails for identifiers that are not in the vocabulary.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Token identifiers to decode.
    ///   - `skip_special_tokens`: Whether special tokens are dropped instead of contributing their strings.
    fn decode(&self, tokens: &[TokenId], skip_special_tokens: bool) -> Result<String, TokenizerError>;

    /// Returns the number of token identifiers of this tokenizer (i.e., its largest identifier plus one).
    fn vocabulary_size(&self) -> usize;

    /// Returns the identifier of the token whose vocabulary string is `token`, including special tokens, or [`None`]
    /// if the vocabulary has no such token.
    fn token_id(&self, token: &str) -> Option<TokenId>;

    /// Returns the vocabulary string of the token with identifier `id`, including special tokens, or [`None`] if the
    /// vocabulary has no such token.
    fn token(&self, id: TokenId) -> Option<&str>;

    /// Returns whether `id` identifies a special token. Unknown identifiers return `false`.
    fn is_special(&self, id: TokenId) -> bool;
}
