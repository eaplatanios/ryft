//! Encode text as a sequence of [token identifiers](TokenId) and decode it, one chunk at a time or all at once.
//!
//! Use [`BytePairEncodingTokenizer::from_ranks`] if you have the bytes of each token in rank order. To load a model
//! release, use [`HuggingFaceTokenizer::from_file`] for `tokenizer.json` or [`TekkenTokenizer::from_file`] for
//! `tekken.json`. All three implement [`Tokenizer`]. Use [`BatchTokenEncoder`] to encode independent documents
//! together and [`Tokenizer::encoder`] for chunks of a single document.
//!
//! [`Tokenizer::encode`] takes a [`SpecialTokenEncoding`] argument. Use [`SpecialTokenEncoding::Literal`] if you want
//! text that spells a special token (e.g., the "begin of sequence" token) to be treated as ordinary text, and use
//! [`SpecialTokenEncoding::Parse`] to recognize special tokens instead of treating them as ordinary text. Encoding
//! never adds tokens that the text does not contain. If a model expects a token at the start of its input, insert it
//! yourself (e.g., [`HuggingFaceTokenizer::start_token`]). Pass [`SpecialTokenDecoding::Keep`] to [`Tokenizer::decode`]
//! or [`Tokenizer::decoder`] to include special token strings in the decoded text, and pass
//! [`SpecialTokenDecoding::Skip`] to omit them.
//!
//! Use [`Tokenizer::token_bytes`] to inspect a vocabulary entry even when its bytes do not form valid UTF-8.
//! [`Tokenizer::token_ids_for_bytes`] finds every token whose text representation matches those bytes. Use
//! [`Tokenizer::special_token_id`] to look up a special token by its spelling and [`Tokenizer::is_special_token`]
//! to check an identifier. An ordinary token and a special token can have the same spelling. Use
//! [`Tokenizer::token_with_special_flag`] to look up both the spelling and the flag by identifier.
//!
//! # Encoding Text as It Arrives
//!
//! Each call to [`Tokenizer::encoder`] creates a [`StreamingProcessor`] that borrows the tokenizer. Separate streams
//! can share a vocabulary while keeping their own pending text. The tokenizer in this example splits text into words
//! and spaces. The first 256 tokens each represent a single byte. Token 256 represents `ab`. The encoder waits for the
//! end of a word because the next chunk can continue it.
//!
//! ```rust
//! # use ryft_sequences::{BytePairEncodingTokenizer, SpecialTokenEncoding, StreamingProcessor, Tokenizer};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
//! ranks.push(b"ab".to_vec());
//! let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, r"\w+|\s", vec![])?;
//!
//! let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Literal);
//! assert!(encoder.process("a")?.is_empty());
//! assert_eq!(encoder.process("b a")?, [256, 32]);
//! assert_eq!(encoder.finish("b")?, [256]);
//! # Ok(())
//! # }
//! ```
//!
//! Pass the last chunk to [`StreamingProcessor::finish`], or an empty one if the stream has already ended. All tokens
//! together match [`Tokenizer::encode`] on the entire text.
//!
//! # Decoding Tokens as They Arrive
//!
//! Each call to [`Tokenizer::decoder`] creates a [`StreamingProcessor`] in the same way. In this example the two bytes
//! of `é` have separate tokens. The first token has the vocabulary spelling `Ã`, which represents the byte `0xc3`. The
//! decoder waits for the second byte before it emits any text.
//!
//! ```rust
//! # use ryft_sequences::{
//! #     HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, StreamingProcessor, Tokenizer,
//! # };
//! # fn main() -> Result<(), ryft_sequences::TokenizerError> {
//! let tokenizer = HuggingFaceTokenizer::from_json(r#"{
//!     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
//!     "decoder": {"type": "ByteLevel"},
//!     "model": {"type": "BPE", "vocab": {"Ã": 0, "©": 1}, "merges": []}
//! }"#)?;
//!
//! let tokens = tokenizer.encode("é", SpecialTokenEncoding::Literal)?;
//! assert_eq!(tokens, [0, 1]);
//! assert_eq!(tokenizer.token_bytes(0), Some("Ã".as_bytes()));
//! assert_eq!(tokenizer.token_ids_for_bytes("Ã".as_bytes()).collect::<Vec<_>>(), vec![0]);
//!
//! let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
//! assert_eq!(decoder.process(&tokens[..1])?, "");
//! assert_eq!(decoder.process(&tokens[1..])?, "é");
//! assert_eq!(decoder.finish(&[])?, "");
//! # Ok(())
//! # }
//! ```
//!
//! The text of all chunks together matches [`Tokenizer::decode`] on the entire sequence. Note that normalization can
//! make the decoded text differ from the original input text.
//!
//! # Tracing Tokens to Text
//!
//! [`Tokenizer::encode_with_alignment`] and [`Tokenizer::decode_with_alignment`] also return an
//! [`Alignment`](crate::Alignment) between the tokens and the bytes of the text. They return the same tokens and text
//! as [`Tokenizer::encode`] and [`Tokenizer::decode`], which skip the work of recording it. In the following example,
//! the token `ab` comes from the first two bytes of the text, and these bytes come from that token when decoding it:
//!
//! ```rust
//! # use ryft_sequences::{HuggingFaceTokenizer, Projection, SpecialTokenDecoding, SpecialTokenEncoding, Tokenizer};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tokenizer = HuggingFaceTokenizer::from_json(r#"{
//!     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
//!     "decoder": {"type": "ByteLevel"},
//!     "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]}
//! }"#)?;
//!
//! let (tokens, alignment) = tokenizer.encode_with_alignment("aba", SpecialTokenEncoding::Literal)?.into_parts();
//! assert_eq!(tokens, [2, 0]);
//! assert_eq!(alignment.sources(&[0..1])?, [0..2]);
//! assert_eq!(alignment.targets(&[1..3], Projection::Overlapping)?, [0..2]);
//!
//! let (text, alignment) = tokenizer.decode_with_alignment(&tokens, SpecialTokenDecoding::Keep)?.into_parts();
//! assert_eq!(text, "aba");
//! assert_eq!(alignment.sources(&[1..3])?, [0..2]);
//! assert_eq!(alignment.targets(&[0..1], Projection::Overlapping)?, [0..2]);
//! # Ok(())
//! # }
//! ```
//!
//! Use [`Tokenizer::encoding_processor`] or [`Tokenizer::decoding_processor`] to encode or decode the output of another
//! [`Processor`]. Use [`StreamingProcessor::then`] to combine an encoder or a decoder with other steps of a stream,
//! which does not return an alignment.
//!
//! # Tokens That Respect Annotations
//!
//! A tokenizer can merge the end of one part of a text with the start of the next one, so a token does not always
//! belong to a single part. To keep the parts apart, label them in an [`AnnotatedText`] and encode it with a
//! [`SplitTokenEncoder`], whose documentation has an example that follows the labels from the text to the tokens.

pub mod batching;
pub mod byte_pair_encoding;
pub mod hugging_face;
pub mod tekken;

mod alignment;
mod decoding;
mod matching;
mod normalization;

pub use batching::{BatchEncodingError, BatchTokenEncoder, TokenBatch};
pub use byte_pair_encoding::{BytePairEncodingError, BytePairEncodingTokenizer};
pub use hugging_face::{HuggingFaceTokenDecoder, HuggingFaceTokenizer};
pub use tekken::TekkenTokenizer;

#[cfg(feature = "parallel")]
pub use batching::ParallelBatchTokenEncoder;

use std::str::from_utf8;
use std::sync::Arc;

use thiserror::Error;

use crate::{AlignedOutput, AlignmentBuilder, AnnotatedText, Processor, StreamingProcessor};

/// Error produced when loading a serialized tokenizer, encoding text, or decoding tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TokenizerError {
    #[error("failed to read the serialized tokenizer from `{path}`: {message}")]
    Io { path: String, message: String },

    #[error("failed to deserialize the tokenizer: {message}")]
    Serialization { message: String },

    #[error("the token `{token}` cannot become a special token: {message}")]
    InvalidSpecialToken { token: String, message: String },

    #[error("failed to encode text: {message}")]
    Encoding { message: String },

    #[error("failed to decode tokens: {message}")]
    Decoding { message: String },
}

/// Unit of positions that count the UTF-8 bytes of a text. A position can be inside a character. Types such as
/// [`Alignment`](crate::Alignment) use this unit to keep these positions apart from those that count something else.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Bytes;

/// Unit of positions that count the tokens of a sequence, no matter which identifiers they have.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Tokens;

/// Unique identifier of a token in a vocabulary.
pub type TokenId = usize;

/// How [`Tokenizer::encode`] interprets special token strings in the input.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SpecialTokenEncoding {
    /// Occurrences of special token strings in the text become their special token identifiers.
    Parse,

    /// The text is ordinary text, so special token strings in it are tokenized like any other characters.
    Literal,
}

/// Treatment of special token identifiers in the input to [`Tokenizer::decode`] and [`Tokenizer::decoder`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SpecialTokenDecoding {
    /// Special tokens contribute their strings to the decoded text.
    Keep,

    /// Special tokens contribute no text.
    Skip,
}

/// Bidirectional mapping between text and sequences of [`TokenId`]s, backed by a vocabulary of tokens.
///
/// Threads can share a tokenizer. For any tokenizer `T`, `&T`, [`Box<T>`](Box) and [`Arc<T>`](Arc) forward each call
/// to `T`.
pub trait Tokenizer: Send + Sync {
    /// Returns the number of token identifiers of this tokenizer.
    fn vocabulary_size(&self) -> usize;

    /// Returns the identifier of the token whose vocabulary string is `token`, including special tokens, or [`None`]
    /// if the vocabulary has no such token.
    fn token_id(&self, token: &str) -> Option<TokenId>;

    /// Returns the identifier of the special token whose vocabulary string is `token`, or [`None`] if no special
    /// token has that spelling.
    ///
    /// The default implementation checks the identifier returned by [`Self::token_id`] with [`Self::is_special_token`].
    /// Override it if an ordinary token can take precedence over a special token with the same spelling.
    #[inline]
    fn special_token_id(&self, token: &str) -> Option<TokenId> {
        self.token_id(token).filter(|&id| self.is_special_token(id))
    }

    /// Returns every identifier for which [`Self::token_bytes`] returns `Some(bytes)`. Each match appears once, in
    /// no particular order. If no token matches, the iterator is empty. For example, with byte fallback enabled for
    /// [`HuggingFaceTokenizer`], the tokens `A` and `<0x41>` can both represent the byte `0x41`.
    ///
    /// The default implementation looks up valid UTF-8 with [`Self::token_id`] and yields at most one identifier.
    #[inline]
    fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
        from_utf8(bytes).ok().and_then(|token| self.token_id(token)).into_iter()
    }

    /// Returns the vocabulary string of the token with identifier `id`, including special tokens, or [`None`] if the
    /// vocabulary has no such token or its entry is raw bytes that are not valid UTF-8. Use [`Self::token_bytes`] to
    /// distinguish those cases.
    fn token(&self, id: TokenId) -> Option<&str>;

    /// Returns the vocabulary string of `id` and whether the token is special. Like [`Self::token`], returns [`None`]
    /// for an unknown identifier or a token whose bytes are not valid UTF-8.
    ///
    /// [`ResponseParser`](crate::ResponseParser) calls this function for each token to recognize markers in the current
    /// state of the response format. The default implementation calls [`Self::token`] and [`Self::is_special_token`].
    /// Override the latter to avoid decoding each token, or override this function to read the string and flag from
    /// the same vocabulary entry in one lookup.
    #[inline]
    fn token_with_special_flag(&self, id: TokenId) -> Option<(&str, bool)> {
        self.token(id).map(|token| (token, self.is_special_token(id)))
    }

    /// Returns the vocabulary bytes of the token with identifier `id`, including special tokens, or [`None`] if the
    /// identifier is unknown. These bytes can be invalid UTF-8 and can differ from the text that [`Self::decode`]
    /// produces. For example, a byte level tokenizer stores `Ġ` for a space.
    ///
    /// The default implementation borrows the UTF-8 bytes of [`Self::token`]. Tokenizers with raw bytes or byte
    /// fallback override this function and [`Self::token_ids_for_bytes`] together.
    #[inline]
    fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        self.token(id).map(str::as_bytes)
    }

    /// Returns whether `id` identifies a special token. Returns `false` for unknown identifiers.
    ///
    /// The default implementation decodes `id` alone and checks that [`SpecialTokenDecoding::Skip`] produces no text
    /// and [`SpecialTokenDecoding::Keep`] produces some text. Tokenizers that store this information in the vocabulary
    /// can avoid decoding by overriding this function.
    #[inline]
    fn is_special_token(&self, id: TokenId) -> bool {
        let is_empty = |special_tokens| self.decode(&[id], special_tokens).map(|text| text.is_empty());
        is_empty(SpecialTokenDecoding::Skip) == Ok(true) && is_empty(SpecialTokenDecoding::Keep) == Ok(false)
    }

    /// Encodes `text`. With [`SpecialTokenEncoding::Literal`], the result contains no special token identifiers.
    /// Use this when assembling a conversation whose format already specifies where to insert special tokens.
    ///
    /// Each call tokenizes its input independently. For example, a tokenizer that merges `a` and `b` into one token
    /// when encoding `ab` cannot merge them across two calls. If the boundary is arbitrary, join the text before
    /// encoding it or use [`Self::encoder`].
    ///
    /// The default implementation calls [`Self::encode_with_alignment`] and drops the alignment. Tokenizers override
    /// this function to avoid the work of recording it.
    ///
    /// # Parameters
    ///
    ///   - `text`: Text to encode.
    ///   - `special_tokens`: Whether occurrences of special token strings in `text` become special tokens (i.e.,
    ///     [`SpecialTokenEncoding::Parse`]) or are encoded as ordinary text (i.e., [`SpecialTokenEncoding::Literal`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Encoding`] if the tokenizer cannot represent `text` (e.g., a byte that has no token).
    #[inline]
    fn encode(&self, text: &str, special_tokens: SpecialTokenEncoding) -> Result<Vec<TokenId>, TokenizerError> {
        Ok(self.encode_with_alignment(text, special_tokens)?.into_parts().0)
    }

    /// Encodes `text` like [`Self::encode`] and aligns the tokens with the bytes of `text`.
    ///
    /// In the [`Alignment`](crate::Alignment), a token comes from the bytes that it encodes in the original text. These
    /// bytes can start or end inside a character. Text that the tokenizer drops has no tokens. A boundary between two
    /// tokens corresponds to the end of the bytes of the first token and to the start of the bytes of the second. It
    /// has no counterpart if both tokens encode parts of the same space, which happens when a Unicode vocabulary
    /// replaces spaces with `▁`, for example, but only has tokens for the individual bytes of that marker. The start
    /// and the end of the text correspond to the start and the end of the tokens.
    ///
    /// Some tokenizers normalize the text first, which can compose several characters into one or change their order. A
    /// token of such characters comes from all bytes that the normalizer replaced together, even if it only encodes a
    /// part of the result. For example, if a tokenizer composes `e` and a combining accent into `é`, each token of `é`
    /// comes from the `e` and the accent. A boundary between two such tokens has no counterpart either.
    ///
    /// A tokenizer that does not know the origin of each token can align all tokens with the entire text.
    ///
    /// # Parameters
    ///
    ///   - `text`: Text to encode.
    ///   - `special_tokens`: Whether occurrences of special token strings in `text` become special tokens (i.e.,
    ///     [`SpecialTokenEncoding::Parse`]) or are encoded as ordinary text (i.e., [`SpecialTokenEncoding::Literal`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Encoding`] if the tokenizer cannot represent `text` (e.g., a byte that has no token).
    fn encode_with_alignment(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError>;

    /// Starts an incremental encoder, which returns tokens as chunks of text arrive. Together, the chunks yield the
    /// same tokens as calling [`Self::encode`] on the complete text with `special_tokens`. Later text can change the
    /// tokens at the end of a chunk, so a chunk can yield no tokens or the tokens of earlier chunks.
    ///
    /// The encoder returns [`TokenizerError::Encoding`] if the tokenizer cannot represent the text whose tokens are
    /// determined. An error from [`StreamingProcessor::process`] leaves the encoder unchanged.
    ///
    /// The default implementation holds back the entire text and calls [`Self::encode`] at the end of the stream.
    /// Tokenizers override this function to return tokens earlier.
    #[inline]
    fn encoder(
        &self,
        special_tokens: SpecialTokenEncoding,
    ) -> impl StreamingProcessor<str, Output = Vec<TokenId>, Error = TokenizerError> + Send {
        PendingTextEncoder::new(move |text, finish| {
            if finish { Ok((self.encode(text, special_tokens)?, text.len())) } else { Ok((Vec::new(), 0)) }
        })
    }

    /// Returns a [`Processor`] that calls [`Self::encode`] or [`Self::encode_with_alignment`] with `special_tokens`.
    #[inline]
    fn encoding_processor(&self, special_tokens: SpecialTokenEncoding) -> TokenizationEncodingProcessor<'_, Self> {
        TokenizationEncodingProcessor { tokenizer: self, special_tokens }
    }

    /// Decodes `tokens` into text.
    ///
    /// The default implementation calls [`Self::decode_with_alignment`] and drops the alignment. Tokenizers override
    /// this function to avoid the work of recording it.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Token identifiers to decode.
    ///   - `special_tokens`: Whether to include the strings of special tokens (i.e., [`SpecialTokenDecoding::Keep`])
    ///     or omit them (i.e., [`SpecialTokenDecoding::Skip`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Decoding`] for an identifier that is not in the vocabulary.
    #[inline]
    fn decode(&self, tokens: &[TokenId], special_tokens: SpecialTokenDecoding) -> Result<String, TokenizerError> {
        Ok(self.decode_with_alignment(tokens, special_tokens)?.into_parts().0)
    }

    /// Decodes `tokens` like [`Self::decode`] and aligns the text with the tokens.
    ///
    /// In the [`Alignment`](crate::Alignment), each character comes from all tokens that contribute to it, so the text
    /// of a token never starts or ends inside a character. The same holds for a `U+FFFD` that replaces invalid bytes,
    /// for example. A skipped special token has no text. The boundary between two tokens has no counterpart if it is
    /// inside a character.
    ///
    /// A tokenizer that does not know the origin of each character can align the entire text with all tokens.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Token identifiers to decode.
    ///   - `special_tokens`: Whether to include the strings of special tokens (i.e., [`SpecialTokenDecoding::Keep`])
    ///     or omit them (i.e., [`SpecialTokenDecoding::Skip`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Decoding`] for an identifier that is not in the vocabulary.
    fn decode_with_alignment(
        &self,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError>;

    /// Starts an incremental decoder, which returns text as chunks of tokens arrive. Together, the chunks yield the
    /// same text as calling [`Self::decode`] on the complete sequence with `special_tokens`. A character may span
    /// several tokens, so a chunk can yield no text. Bytes that never form a complete character yield replacement
    /// characters.
    ///
    /// The decoder returns [`TokenizerError::Decoding`] for an identifier that is not in the vocabulary. An error from
    /// [`StreamingProcessor::process`] leaves the decoder unchanged. A decoder that holds back such an identifier
    /// returns the error from [`StreamingProcessor::finish`] instead.
    ///
    /// The default implementation holds back all tokens and calls [`Self::decode`] at the end of the stream.
    /// Tokenizers override this function to return text earlier.
    #[inline]
    fn decoder(
        &self,
        special_tokens: SpecialTokenDecoding,
    ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> + Send {
        PendingTokenDecoder { tokenizer: self, special_tokens, tokens: Vec::new() }
    }

    /// Returns a [`Processor`] that calls [`Self::decode`] or [`Self::decode_with_alignment`] with `special_tokens`.
    #[inline]
    fn decoding_processor(&self, special_tokens: SpecialTokenDecoding) -> TokenizationDecodingProcessor<'_, Self> {
        TokenizationDecodingProcessor { tokenizer: self, special_tokens }
    }
}

/// Implements [`Tokenizer`] for a pointer to a tokenizer `T` by forwarding every function to that tokenizer.
macro_rules! impl_tokenizer_for_pointer {
    // Accepts the pointer type, which must dereference to `T`.
    ($pointer:ty) => {
        impl<T: Tokenizer + ?Sized> Tokenizer for $pointer {
            #[inline]
            fn vocabulary_size(&self) -> usize {
                (**self).vocabulary_size()
            }

            #[inline]
            fn token_id(&self, token: &str) -> Option<TokenId> {
                (**self).token_id(token)
            }

            #[inline]
            fn special_token_id(&self, token: &str) -> Option<TokenId> {
                (**self).special_token_id(token)
            }

            #[inline]
            fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
                (**self).token_ids_for_bytes(bytes)
            }

            #[inline]
            fn token(&self, id: TokenId) -> Option<&str> {
                (**self).token(id)
            }

            #[inline]
            fn token_with_special_flag(&self, id: TokenId) -> Option<(&str, bool)> {
                (**self).token_with_special_flag(id)
            }

            #[inline]
            fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
                (**self).token_bytes(id)
            }

            #[inline]
            fn is_special_token(&self, id: TokenId) -> bool {
                (**self).is_special_token(id)
            }

            #[inline]
            fn encode(&self, text: &str, special_tokens: SpecialTokenEncoding) -> Result<Vec<TokenId>, TokenizerError> {
                (**self).encode(text, special_tokens)
            }

            #[inline]
            fn encode_with_alignment(
                &self,
                text: &str,
                special_tokens: SpecialTokenEncoding,
            ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
                (**self).encode_with_alignment(text, special_tokens)
            }

            #[inline]
            fn encoder(
                &self,
                special_tokens: SpecialTokenEncoding,
            ) -> impl StreamingProcessor<str, Output = Vec<TokenId>, Error = TokenizerError> + Send {
                (**self).encoder(special_tokens)
            }

            #[inline]
            fn decode(
                &self,
                tokens: &[TokenId],
                special_tokens: SpecialTokenDecoding,
            ) -> Result<String, TokenizerError> {
                (**self).decode(tokens, special_tokens)
            }

            #[inline]
            fn decode_with_alignment(
                &self,
                tokens: &[TokenId],
                special_tokens: SpecialTokenDecoding,
            ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
                (**self).decode_with_alignment(tokens, special_tokens)
            }

            #[inline]
            fn decoder(
                &self,
                special_tokens: SpecialTokenDecoding,
            ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> + Send {
                (**self).decoder(special_tokens)
            }
        }
    };
}

impl_tokenizer_for_pointer!(&T);
impl_tokenizer_for_pointer!(Box<T>);
impl_tokenizer_for_pointer!(Arc<T>);

/// [`StreamingProcessor`] that encodes text and holds back the part whose tokens later text can still change.
struct PendingTextEncoder<F> {
    /// Function that encodes the pending text and returns the tokens with the number of bytes that they encode. Its
    /// second argument is `true` if no more text follows, in which case the function must encode the entire text.
    encode: F,

    /// Text that is not encoded yet.
    text: String,
}

impl<F: Fn(&str, bool) -> Result<(Vec<TokenId>, usize), TokenizerError>> PendingTextEncoder<F> {
    /// Creates a [`PendingTextEncoder`] that encodes its text with `encode`.
    fn new(encode: F) -> Self {
        Self { encode, text: String::new() }
    }
}

impl<F: Fn(&str, bool) -> Result<(Vec<TokenId>, usize), TokenizerError>> StreamingProcessor<str>
    for PendingTextEncoder<F>
{
    type Output = Vec<TokenId>;
    type Error = TokenizerError;

    fn process(&mut self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        let pending_length = self.text.len();
        self.text.push_str(text);
        let (tokens, encoded_length) =
            (self.encode)(&self.text, false).inspect_err(|_| self.text.truncate(pending_length))?;
        self.text.drain(..encoded_length);
        Ok(tokens)
    }

    fn finish(mut self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        self.text.push_str(text);
        Ok((self.encode)(&self.text, true)?.0)
    }
}

/// [`Processor`] that encodes text with a [`Tokenizer`]. Create one with [`Tokenizer::encoding_processor`]. It accepts
/// a [`str`] and any type that refers to one, such as [`String`].
#[derive(Clone, Debug)]
pub struct TokenizationEncodingProcessor<'o, T: ?Sized> {
    /// Tokenizer that encodes the text.
    tokenizer: &'o T,

    /// Interpretation of special token strings in the text.
    special_tokens: SpecialTokenEncoding,
}

impl<Text: AsRef<str> + ?Sized, T: Tokenizer + ?Sized> Processor<Text> for TokenizationEncodingProcessor<'_, T> {
    type Source = Bytes;
    type Target = Tokens;
    type Output = Vec<TokenId>;
    type Error = TokenizerError;

    fn process(&self, text: &Text) -> Result<Vec<TokenId>, TokenizerError> {
        self.tokenizer.encode(text.as_ref(), self.special_tokens)
    }

    fn process_with_alignment(
        &self,
        text: &Text,
    ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
        self.tokenizer.encode_with_alignment(text.as_ref(), self.special_tokens)
    }
}

/// [`StreamingProcessor`] that decodes tokens and holds back all of them until the end of the stream.
struct PendingTokenDecoder<'o, T: ?Sized> {
    /// Tokenizer that decodes the tokens.
    tokenizer: &'o T,

    /// Treatment of special tokens in the stream.
    special_tokens: SpecialTokenDecoding,

    /// Tokens of the stream so far.
    tokens: Vec<TokenId>,
}

impl<T: Tokenizer + ?Sized> StreamingProcessor<[TokenId]> for PendingTokenDecoder<'_, T> {
    type Output = String;
    type Error = TokenizerError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.tokens.extend_from_slice(tokens);
        Ok(String::new())
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.tokens.extend_from_slice(tokens);
        self.tokenizer.decode(&self.tokens, self.special_tokens)
    }
}

/// [`Processor`] that decodes tokens with a [`Tokenizer`]. Create one with [`Tokenizer::decoding_processor`].
/// It accepts a slice of [`TokenId`]s and any type that refers to one, such as [`Vec<TokenId>`](Vec).
#[derive(Clone, Debug)]
pub struct TokenizationDecodingProcessor<'o, T: ?Sized> {
    /// Tokenizer that decodes the tokens.
    tokenizer: &'o T,

    /// Treatment of special tokens in the input.
    special_tokens: SpecialTokenDecoding,
}

impl<Ids: AsRef<[TokenId]> + ?Sized, T: Tokenizer + ?Sized> Processor<Ids> for TokenizationDecodingProcessor<'_, T> {
    type Source = Tokens;
    type Target = Bytes;
    type Output = String;
    type Error = TokenizerError;

    fn process(&self, tokens: &Ids) -> Result<String, TokenizerError> {
        self.tokenizer.decode(tokens.as_ref(), self.special_tokens)
    }

    fn process_with_alignment(&self, tokens: &Ids) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
        self.tokenizer.decode_with_alignment(tokens.as_ref(), self.special_tokens)
    }
}

/// [`Processor`] that encodes an [`AnnotatedText`] such that no token crosses the start or the end of the annotations
/// that a function selects.
///
/// The encoder splits the text at the start and the end of each selected annotation and passes each piece on its own to
/// a [`Tokenizer`]. A selected annotation therefore covers whole tokens. An empty one also splits the text, so it has
/// an exact place between two tokens. All other annotations leave the tokens unchanged.
///
/// # Example
///
/// An application renders three actions in the following example. The second one contributes no text, and the third one
/// also covers a period that a later step writes. Without the split, the tokenizer would merge `foot` and `ball` into
/// `football`:
///
/// ```rust
/// # use ryft_sequences::{
/// #     AnnotatedText, BytePairEncodingTokenizer, Processor, Projection, SpecialTokenEncoding, SplitTokenEncoder,
/// #     Tokenizer,
/// # };
///
/// /// Label of the application for a part of its text.
/// #[derive(Debug, PartialEq)]
/// enum Label {
///     /// Action with this index.
///     Action(usize),
///
///     /// Word that an action says.
///     Word,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // The first 256 tokens each represent a single byte.
/// let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
/// ranks.extend([b"foot".to_vec(), b"ball".to_vec(), b"football".to_vec()]);
/// let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, r"\w+|\W", vec![])?;
/// assert_eq!(tokenizer.encode("football.", SpecialTokenEncoding::Literal)?, [258, 46]);
///
/// // Render the actions:
/// //
/// //            0 1 2 3 4 5 6 7 8 9
/// // Text:      |f|o|o|t|b|a|l|l|.|
/// // Action 0:  |       |
/// // Action 1:          ^
/// // Action 2:          |         |
/// // Word:              |       |
/// let mut text = AnnotatedText::new();
/// let action = text.annotate(Label::Action(0));
/// text.push_str("foot");
/// text.extend(action);
///
/// text.annotate(Label::Action(1));
///
/// let action = text.annotate(Label::Action(2));
/// let word = text.annotate(Label::Word);
/// text.push_str("ball");
/// text.extend(word);
/// text.extend(action);
///
/// text.push_str(".");
/// text.extend(action);
///
/// // Split the text at the actions but not at the word, and encode the pieces:
/// //
/// // Text:      |f|o|o|t|b|a|l|l|.|
/// // Pieces:    |       |         |
/// // Tokens:    | foot  | ball  |.|
/// //            0       1       2 3
/// let encoder =
///     SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |label| matches!(label, Label::Action(_)));
/// let (tokens, alignment) = encoder.process_with_alignment(&text)?.into_parts();
/// assert_eq!(tokens, [256, 257, 46]);
///
/// // Find the tokens of each label. The second action is the point between the first two tokens.
/// let annotations = text.annotations();
/// let projected = annotations.project(&alignment, Projection::Overlapping)?;
/// let ranges = projected.groups().iter().map(|((_, label), ranges)| (*label, ranges.clone()));
/// assert_eq!(
///     ranges.collect::<Vec<_>>(),
///     [
///         (&Label::Action(0), vec![0..1]),
///         (&Label::Action(1), vec![1..1]),
///         (&Label::Word, vec![1..2]),
///         (&Label::Action(2), vec![1..3]),
///     ],
/// );
/// # Ok(())
/// # }
/// ```
///
/// An annotation can also have no range in the tokens. This happens to an empty one that does not split the text if it
/// is inside a token, and to one whose text the tokenizer leaves out. Handle an empty list of ranges if your labels
/// allow this.
///
/// If you only need the tokens of your labels, [`Self::with_exact_alignment`] can save time.
///
/// To label the tokens of your own values instead of a text, implement a [`Processor`] that renders them as an
/// [`AnnotatedText`] and pass this encoder to [`Processor::then`]. The documentation of the [`trees`](crate::trees)
/// module has an example.
#[derive(Clone, Debug)]
pub struct SplitTokenEncoder<'o, T: ?Sized, F> {
    /// Tokenizer that encodes each piece of the text.
    tokenizer: &'o T,

    /// Interpretation of special token strings in the text.
    special_tokens: SpecialTokenEncoding,

    /// Function that returns whether to split the text at the start and the end of an annotation.
    splits: F,

    /// Whether the alignment traces every token to its own text.
    exact_alignment: bool,
}

impl<'o, T: ?Sized, F> SplitTokenEncoder<'o, T, F> {
    /// Creates a [`SplitTokenEncoder`].
    ///
    /// # Parameters
    ///
    ///   - `tokenizer`: Tokenizer that encodes each piece of the text.
    ///   - `special_tokens`: Whether occurrences of special token strings become special tokens. A string that a split
    ///     cuts in two is always ordinary text.
    ///   - `splits`: Function that returns whether to split the text at the start and the end of an annotation.
    pub fn new<A>(tokenizer: &'o T, special_tokens: SpecialTokenEncoding, splits: F) -> Self
    where
        F: Fn(&A) -> bool,
    {
        Self { tokenizer, special_tokens, splits, exact_alignment: true }
    }

    /// Sets whether [`Processor::process_with_alignment`] traces every token to its own text, which is the default.
    ///
    /// Without exact alignment, all tokens of a piece come from the entire piece, unless an annotation starts or ends
    /// inside it. The encoder then does not need the alignment of the tokenizer for that piece, which is faster. Each
    /// annotation still covers the same tokens, except that it also covers the ones that the tokenizer generates in
    /// such a piece. Keep the exact alignment to find other ranges of the text, such as the matches of a search.
    pub fn with_exact_alignment(mut self, exact_alignment: bool) -> Self {
        self.exact_alignment = exact_alignment;
        self
    }

    /// Returns the boundaries of the pieces of `text` in order, including its start and its end. No two are equal,
    /// so every piece has text.
    fn boundaries<A>(&self, text: &AnnotatedText<A>) -> Vec<usize>
    where
        F: Fn(&A) -> bool,
    {
        let mut boundaries = vec![0, text.text().len()];
        for (range, annotation) in text.annotations().entries() {
            if (self.splits)(annotation) {
                boundaries.extend([range.start, range.end]);
            }
        }

        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }
}

impl<A, T: Tokenizer + ?Sized, F: Fn(&A) -> bool> Processor<AnnotatedText<A>> for SplitTokenEncoder<'_, T, F> {
    type Source = Bytes;
    type Target = Tokens;
    type Output = Vec<TokenId>;
    type Error = TokenizerError;

    fn process(&self, text: &AnnotatedText<A>) -> Result<Vec<TokenId>, TokenizerError> {
        let mut tokens = Vec::new();
        for &[start, end] in self.boundaries(text).array_windows() {
            tokens.extend(self.tokenizer.encode(&text.text()[start..end], self.special_tokens)?);
        }
        Ok(tokens)
    }

    fn process_with_alignment(
        &self,
        text: &AnnotatedText<A>,
    ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
        let mut tokens = Vec::new();
        let mut builder = AlignmentBuilder::new();

        // An empty text has no pieces, but its only boundary still corresponds to the one of the empty output.
        builder.add_boundary(0, 0);

        // Find the ends of the annotations that the pieces do not already keep.
        let mut ends = Vec::new();
        for (range, annotation) in text.annotations().entries() {
            if !(self.splits)(annotation) {
                ends.extend([range.start, range.end]);
            }
        }
        ends.sort_unstable();

        for &[start, end] in self.boundaries(text).array_windows() {
            let piece = &text.text()[start..end];
            let next = ends.partition_point(|position| *position <= start);
            if self.exact_alignment || ends.get(next).is_some_and(|position| *position < end) {
                let encoded = self.tokenizer.encode_with_alignment(piece, self.special_tokens)?;
                builder.add_alignment(encoded.alignment(), start, tokens.len());
                tokens.extend(encoded.into_parts().0);
            } else {
                let encoded = self.tokenizer.encode(piece, self.special_tokens)?;
                builder.add_shared(start..end, tokens.len()..tokens.len() + encoded.len());
                tokens.extend(encoded);
                builder.add_boundary(end, tokens.len());
            }
        }

        // The pieces cover the text, and the alignment of each piece covers its tokens.
        let extent = text.text().len();
        let alignment = builder.build(extent, tokens.len()).unwrap();
        Ok(AlignedOutput::new(extent, tokens.len(), tokens, alignment).unwrap())
    }
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::alignments::tests::Contributors;
    use crate::{AlignmentBuilder, AlignmentError, Annotations, Projection};

    use super::*;

    /// Splitting pattern of the Mistral 5 release, which needs lookahead to group digits in threes from the right.
    pub(super) const MISTRAL_5_PATTERN: &str = concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    );

    /// Returns a byte level tokenizer with the tokens `a`, `b` and the byte `0xc3`, and with the special token `<s>`.
    fn tokenizer() -> HuggingFaceTokenizer {
        let definition = json!({
            "added_tokens": [{"id": 3, "content": "<s>", "special": true}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ã": 2}, "merges": []},
        });
        HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap()
    }

    /// Returns a tokenizer where parsing the special token `ba` breaks the ordinary merge `ab` on either side.
    fn overlapping_tokenizer() -> HuggingFaceTokenizer {
        let definition = json!({
            "added_tokens": [{"id": 3, "content": "ba", "special": true}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
        });
        HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap()
    }

    /// [`Tokenizer`] with only the required functions. It encodes each ASCII character as its value and aligns its
    /// entire input with its entire output. The decoder also recognizes the special token `<s>` and an empty token.
    pub(super) struct CharacterTokenizer;

    impl CharacterTokenizer {
        /// Pairs `output` with the alignment of its `target_extent` elements with `source_extent` elements.
        fn align<Source, Target, Output>(
            source_extent: usize,
            target_extent: usize,
            output: Output,
        ) -> AlignedOutput<Source, Target, Output> {
            let mut builder = AlignmentBuilder::new();
            builder.add_shared(0..source_extent, 0..target_extent);
            let alignment = builder.build(source_extent, target_extent).unwrap();
            AlignedOutput::new(source_extent, target_extent, output, alignment).unwrap()
        }
    }

    impl Tokenizer for CharacterTokenizer {
        fn vocabulary_size(&self) -> usize {
            130
        }

        fn token_id(&self, token: &str) -> Option<TokenId> {
            match token.as_bytes() {
                [byte] if byte.is_ascii() => Some(TokenId::from(*byte)),
                b"<s>" => Some(128),
                b"" => Some(129),
                _ => None,
            }
        }

        fn token(&self, _id: TokenId) -> Option<&str> {
            unimplemented!()
        }

        fn encode_with_alignment(
            &self,
            text: &str,
            _special_tokens: SpecialTokenEncoding,
        ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
            if !text.is_ascii() {
                return Err(TokenizerError::Encoding { message: format!("`{text}` is not ASCII") });
            }
            Ok(Self::align(text.len(), text.len(), text.bytes().map(TokenId::from).collect()))
        }

        fn decode_with_alignment(
            &self,
            tokens: &[TokenId],
            special_tokens: SpecialTokenDecoding,
        ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
            let mut text = String::new();
            for &id in tokens {
                match id {
                    0..128 => text.push(char::from(id as u8)),
                    128 if special_tokens == SpecialTokenDecoding::Keep => text.push_str("<s>"),
                    128 | 129 => {}
                    _ => return Err(TokenizerError::Decoding { message: format!("unknown token identifier {id}") }),
                }
            }
            Ok(Self::align(tokens.len(), text.len(), text))
        }
    }

    /// Checks streamed encoding against whole-text encoding for every partition of short inputs and for fixed and
    /// irregular chunk sizes on longer ones.
    pub(super) fn assert_streamed_encoding(
        tokenizer: &impl Tokenizer,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) {
        let expected = tokenizer.encode(text, special_tokens);
        let ends = text.char_indices().map(|(start, character)| start + character.len_utf8()).collect::<Vec<_>>();
        let check = |cuts: &[usize]| {
            let encode = || {
                let mut encoder = tokenizer.encoder(special_tokens);
                let mut tokens = encoder.process("")?;
                let mut start = 0;
                for &end in cuts {
                    tokens.extend(encoder.process(&text[start..end])?);
                    tokens.extend(encoder.process("")?);
                    start = end;
                }
                tokens.extend(encoder.finish(&text[start..])?);
                Ok(tokens)
            };
            assert_eq!(encode(), expected, "{text:?} split at byte offsets {cuts:?}");
        };

        if ends.len() <= 8 {
            // The last bit decides whether the final chunk goes to `process` or `finish`.
            for mask in 0..1usize << ends.len() {
                let cuts = ends.iter().enumerate().filter(|(index, _)| mask >> index & 1 == 1);
                check(&cuts.map(|(_, &end)| end).collect::<Vec<_>>());
            }
        } else {
            for length in 1..=ends.len() {
                check(&ends.chunks(length).map(|chunk| *chunk.last().unwrap()).collect::<Vec<_>>());
            }

            // Sample reproducible irregular cuts, leaving at least the last character for `finish`.
            let mut state = 1u32;
            for _ in 0..8 {
                let cuts = ends[..ends.len() - 1].iter().copied().filter(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    state >> 31 == 1
                });
                check(&cuts.collect::<Vec<_>>());
            }
        }
    }

    /// Checks that a pointer to the test tokenizer forwards the complete [`Tokenizer`] API.
    fn assert_forwarding(tokenizer: impl Tokenizer) {
        assert_eq!(tokenizer.vocabulary_size(), 4);
        assert_eq!(tokenizer.token_id("<s>"), Some(3));
        assert_eq!(tokenizer.special_token_id("<s>"), Some(3));
        assert_eq!(tokenizer.token_ids_for_bytes(b"<s>").collect::<Vec<_>>(), vec![3]);
        assert_eq!(tokenizer.token(1), Some("b"));
        assert_eq!(tokenizer.token_with_special_flag(3), Some(("<s>", true)));
        assert_eq!(tokenizer.token_bytes(2), Some("Ã".as_bytes()));
        assert!(tokenizer.is_special_token(3));

        assert_eq!(tokenizer.encode("ab<s>", SpecialTokenEncoding::Parse), Ok(vec![0, 1, 3]));
        let encoded = tokenizer.encode_with_alignment("a<s>", SpecialTokenEncoding::Parse).unwrap();
        assert_eq!(encoded.output(), &[0, 3]);
        assert_eq!(encoded.alignment().sources(&[1..2]), Ok(vec![1..4]));
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("a<s>b"), Ok(vec![0, 3]));
        assert_eq!(encoder.finish(""), Ok(vec![1]));
        let processor = tokenizer.encoding_processor(SpecialTokenEncoding::Parse);
        assert_eq!(processor.process("b<s>"), Ok(vec![1, 3]));

        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Skip), Ok("ab".to_string()));
        let decoded = tokenizer.decode_with_alignment(&[3, 0, 1], SpecialTokenDecoding::Skip).unwrap();
        assert_eq!(decoded.output(), "ab");
        assert_eq!(decoded.alignment().sources(&[0..1]), Ok(vec![1..2]));
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[3, 0, 2]), Ok("<s>a".to_string()));
        assert_eq!(decoder.finish(&[]), Ok("\u{fffd}".to_string()));
        let processor = tokenizer.decoding_processor(SpecialTokenDecoding::Skip);
        assert_eq!(processor.process(&[1, 3]), Ok("b".to_string()));
    }

    /// Checks all pointer implementations without assuming that `T` is sized.
    fn assert_pointer_forwarding<T: Tokenizer + ?Sized>(boxed: Box<T>, shared: Arc<T>) {
        assert_forwarding(boxed.as_ref());
        assert_forwarding(boxed);
        assert_forwarding(shared);
    }

    #[test]
    fn test_tokenizer_error() {
        let error = TokenizerError::Io { path: "tokenizer.json".to_string(), message: "file not found".to_string() };
        assert_eq!(error.to_string(), "failed to read the serialized tokenizer from `tokenizer.json`: file not found");
        let error = TokenizerError::Serialization { message: "missing vocabulary".to_string() };
        assert_eq!(error.to_string(), "failed to deserialize the tokenizer: missing vocabulary");

        let error = TokenizerError::Encoding { message: "missing byte".to_string() };
        assert_eq!(error.to_string(), "failed to encode text: missing byte");
        let error = TokenizerError::Decoding { message: "unknown token".to_string() };
        assert_eq!(error.to_string(), "failed to decode tokens: unknown token");
    }

    #[test]
    fn test_tokenizer_special_token_id() {
        assert_eq!(CharacterTokenizer.special_token_id("<s>"), Some(128));
        assert_eq!(CharacterTokenizer.special_token_id("a"), None);
        assert_eq!(CharacterTokenizer.special_token_id("<unknown>"), None);
    }

    #[test]
    fn test_tokenizer_token_with_special_flag() {
        // The ordinary byte and the special token have the same spelling.
        let ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect();
        let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, r"\w+|\W", vec!["a".to_string()]).unwrap();
        assert_eq!(tokenizer.token_with_special_flag(0), Some(("a", true)));
        assert_eq!(tokenizer.token_with_special_flag(1 + TokenId::from(b'a')), Some(("a", false)));
        assert_eq!(tokenizer.token_with_special_flag(1 + 0xc3), None);
        assert_eq!(tokenizer.token_with_special_flag(TokenId::MAX), None);
    }

    #[test]
    fn test_tokenizer_is_special_token() {
        assert!(CharacterTokenizer.is_special_token(128));
        assert!(!CharacterTokenizer.is_special_token(97));
        // The empty token produces no text even when the decoder keeps special tokens.
        assert!(!CharacterTokenizer.is_special_token(129));
        assert!(!CharacterTokenizer.is_special_token(130));
    }

    #[test]
    fn test_tokenizer_defaults() {
        assert_eq!(CharacterTokenizer.encode("ab", SpecialTokenEncoding::Literal), Ok(vec![97, 98]));
        assert_eq!(CharacterTokenizer.decode(&[97, 98], SpecialTokenDecoding::Keep), Ok("ab".to_string()));

        // The encoder and the decoder hold back everything, including errors, until the end of the stream.
        let mut encoder = CharacterTokenizer.encoder(SpecialTokenEncoding::Literal);
        assert_eq!(encoder.process("a"), Ok(vec![]));
        assert_eq!(encoder.process("b"), Ok(vec![]));
        assert_eq!(encoder.finish("c"), Ok(vec![97, 98, 99]));

        let mut encoder = CharacterTokenizer.encoder(SpecialTokenEncoding::Literal);
        assert_eq!(encoder.process("é"), Ok(vec![]));
        assert_eq!(encoder.finish(""), Err(TokenizerError::Encoding { message: "`é` is not ASCII".to_string() }));

        let mut decoder = CharacterTokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[97]), Ok(String::new()));
        assert_eq!(decoder.process(&[98]), Ok(String::new()));
        assert_eq!(decoder.finish(&[99]), Ok("abc".to_string()));

        let mut decoder = CharacterTokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[130]), Ok(String::new()));
        assert_eq!(
            decoder.finish(&[]),
            Err(TokenizerError::Decoding { message: "unknown token identifier 130".to_string() }),
        );
    }

    #[test]
    fn test_tokenizer_encoding_processor() {
        let tokenizer = tokenizer();
        let processor = tokenizer.encoding_processor(SpecialTokenEncoding::Parse);
        assert_eq!(processor.process("ab<s>"), Ok(vec![0, 1, 3]));
        let encoded = processor.process_with_alignment("ab<s>").unwrap();
        assert_eq!(encoded.output(), &[0, 1, 3]);
        assert_eq!(encoded.alignment().sources(&[2..3]), Ok(vec![2..5]));

        // The processor also accepts a `String`, and it returns the error of the tokenizer.
        assert_eq!(processor.process(&"ab".to_string()), Ok(vec![0, 1]));
        let processor = tokenizer.encoding_processor(SpecialTokenEncoding::Literal);
        let error = TokenizerError::Encoding { message: "the vocabulary has no token for the byte `0x3c`".to_string() };
        assert_eq!(processor.process("<s>"), Err(error.clone()));
        assert_eq!(processor.process_with_alignment("<s>").unwrap_err(), error);
    }

    #[test]
    fn test_tokenizer_encoding_processor_annotations() {
        let tokenizer = overlapping_tokenizer();
        let labels = [(0..2, "half"), (0..4, "all"), (2..2, "end"), (2..2, "start"), (2..4, "half")];
        let annotations = Annotations::new(4, labels).unwrap();
        let entries = annotations.entries();

        // Parsing `ba` moves both points inside a token. Neither half contains that token.
        let parsed = tokenizer.encoding_processor(SpecialTokenEncoding::Parse).process_with_alignment("abab").unwrap();
        let projected = annotations.project(parsed.alignment(), Projection::Contained).unwrap();
        assert_eq!(
            projected.groups(),
            &[
                (&entries[0], vec![0..1]),
                (&entries[1], vec![0..3]),
                (&entries[2], vec![]),
                (&entries[3], vec![]),
                (&entries[4], vec![2..3]),
            ],
        );
        let indexed = projected.indexed();
        assert_eq!(indexed.spans_at(1).unwrap().collect::<Vec<_>>(), vec![&(0..3, &entries[1])]);
        assert_eq!(indexed.points_at(1).unwrap().next(), None);

        // With literal text, both points survive between the two copies of `ab`.
        let processor = tokenizer.encoding_processor(SpecialTokenEncoding::Literal);
        let literal = processor.process_with_alignment("abab").unwrap();
        let indexed = annotations.project(literal.alignment(), Projection::Contained).unwrap().indexed();
        let points = indexed.points_at(1).unwrap().collect::<Vec<_>>();
        assert_eq!(points, vec![&(1..1, &entries[2]), &(1..1, &entries[3])]);
    }

    #[test]
    fn test_tokenizer_encoding_processor_composition() {
        /// Unit of positions in the input to [`RenderActions`].
        struct Actions;

        /// Renders selected actions out of order with a generated prefix.
        struct RenderActions;

        impl Processor<[char; 4]> for RenderActions {
            type Source = Actions;
            type Target = Bytes;
            type Output = String;
            type Error = AlignmentError;

            fn process_with_alignment(
                &self,
                actions: &[char; 4],
            ) -> Result<AlignedOutput<Actions, Bytes, String>, AlignmentError> {
                let mut text = String::from("a");
                let mut builder = AlignmentBuilder::new();
                builder.add_generated(0..1);
                for action in [2, 0, 1, 0, 2] {
                    let start = text.len();
                    text.push(actions[action]);
                    builder.add_shared(action..action + 1, start..text.len());
                    builder.add_boundary(action, start);
                    builder.add_boundary(action + 1, text.len());
                }

                let alignment = builder.build(actions.len(), text.len())?;
                AlignedOutput::new(actions.len(), text.len(), text, alignment)
            }
        }

        // The first and third actions appear twice, the fourth disappears and the prefix has no source.
        let actions = ['a', 'b', 'b', 'x'];
        let (text, rendering) = RenderActions.process_with_alignment(&actions).unwrap().into_parts();
        assert_eq!(text, "ababab");
        let mut builder = AlignmentBuilder::new();
        builder.add_generated(0..1);
        builder.add_consecutive(2, 1..2);
        builder.add_consecutive(0, 2..4);
        builder.add_consecutive(0, 4..5);
        builder.add_consecutive(2, 5..6);
        let contributors = Contributors::new(&builder, actions.len(), text.len());

        // The generated prefix shares a token with the third action only in literal mode.
        let tokenizer = overlapping_tokenizer();
        for (mode, tokens, origins) in [
            (SpecialTokenEncoding::Literal, vec![2, 2, 2], vec![0..2, 2..4, 4..6]),
            (SpecialTokenEncoding::Parse, vec![0, 3, 3, 1], vec![0..1, 1..3, 3..5, 5..6]),
        ] {
            let mut builder = AlignmentBuilder::new();
            for (position, range) in origins.into_iter().enumerate() {
                builder.add_boundary(range.start, position);
                builder.add_shared(range, position..position + 1);
            }
            builder.add_boundary(text.len(), tokens.len());
            let expected = Contributors::new(&builder, text.len(), tokens.len());
            let encoded = tokenizer.encode_with_alignment(&text, mode).unwrap();
            assert_eq!(encoded.output(), &tokens);
            expected.assert_matches(encoded.alignment());

            let composed = contributors.then(&expected);
            composed.assert_matches(&rendering.then(encoded.alignment()).unwrap());
            let pipeline = RenderActions.then(tokenizer.encoding_processor(mode));
            let aligned = pipeline.process_with_alignment(&actions).unwrap();
            assert_eq!(aligned.output(), &tokens);
            composed.assert_matches(aligned.alignment());
        }
    }

    #[test]
    fn test_tokenizer_decode() {
        let tokenizer = tokenizer();
        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Keep), Ok("<s>ab".to_string()));
        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Skip), Ok("ab".to_string()));

        // The incomplete character at the end of the sequence becomes a replacement character.
        assert_eq!(tokenizer.decode(&[0, 2], SpecialTokenDecoding::Keep), Ok("a\u{fffd}".to_string()));
        assert_eq!(
            tokenizer.decode(&[0, 4], SpecialTokenDecoding::Keep),
            Err(TokenizerError::Decoding { message: "unknown token identifier 4".to_string() }),
        );
    }

    #[test]
    fn test_tokenizer_decode_with_alignment() {
        let tokenizer = tokenizer();

        // The incomplete character at the end of the sequence becomes a replacement character.
        let decoded = tokenizer.decode_with_alignment(&[3, 0, 2], SpecialTokenDecoding::Skip).unwrap();
        let (text, alignment) = decoded.into_parts();
        assert_eq!(text, "a\u{fffd}");
        assert_eq!((alignment.source_extent(), alignment.target_extent()), (3, 4));
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![1..2]));
        assert_eq!(alignment.sources(&[1..4]), Ok(vec![2..3]));
        assert_eq!(alignment.source_boundaries(0), Ok(vec![0, 1]));

        let decoded = tokenizer.decode_with_alignment(&[], SpecialTokenDecoding::Keep).unwrap();
        assert_eq!(decoded.output(), "");
        assert_eq!(decoded.alignment().target_boundaries(0), Ok(vec![0]));

        assert!(matches!(
            tokenizer.decode_with_alignment(&[0, 4], SpecialTokenDecoding::Keep),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 4",
        ));
    }

    #[test]
    fn test_tokenizer_decoding_processor() {
        let tokenizer = tokenizer();
        let processor = tokenizer.decoding_processor(SpecialTokenDecoding::Skip);
        assert_eq!(processor.process(&[3, 0, 1]), Ok("ab".to_string()));
        let decoded = processor.process_with_alignment(&[3, 0, 1]).unwrap();
        assert_eq!(decoded.output(), "ab");
        assert_eq!(decoded.alignment().sources(&[0..1]), Ok(vec![1..2]));

        let error = TokenizerError::Decoding { message: "unknown token identifier 4".to_string() };
        assert_eq!(processor.process(&[4]), Err(error.clone()));
        assert_eq!(processor.process_with_alignment(&[4]).unwrap_err(), error);

        // The processor also accepts the output of the processor that encodes text.
        let pipeline = tokenizer.encoding_processor(SpecialTokenEncoding::Parse).then(processor);
        assert_eq!(pipeline.process("<s>ab"), Ok("ab".to_string()));
        let aligned = pipeline.process_with_alignment("<s>ab").unwrap();
        assert_eq!(aligned.output(), "ab");
        assert_eq!(aligned.alignment().sources(&[0..2]), Ok(vec![3..5]));
    }

    #[test]
    fn test_tokenizer_processors_without_alignment() {
        /// [`Tokenizer`] that can only encode `a` and decode its token without an alignment.
        struct PlainTokenizer;

        impl Tokenizer for PlainTokenizer {
            fn vocabulary_size(&self) -> usize {
                1
            }

            fn token_id(&self, _token: &str) -> Option<TokenId> {
                unimplemented!()
            }

            fn token(&self, _id: TokenId) -> Option<&str> {
                unimplemented!()
            }

            fn encode(
                &self,
                _text: &str,
                _special_tokens: SpecialTokenEncoding,
            ) -> Result<Vec<TokenId>, TokenizerError> {
                Ok(vec![0])
            }

            fn encode_with_alignment(
                &self,
                _text: &str,
                _special_tokens: SpecialTokenEncoding,
            ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
                unimplemented!()
            }

            fn decode(
                &self,
                _tokens: &[TokenId],
                _special_tokens: SpecialTokenDecoding,
            ) -> Result<String, TokenizerError> {
                Ok("a".to_string())
            }

            fn decode_with_alignment(
                &self,
                _tokens: &[TokenId],
                _special_tokens: SpecialTokenDecoding,
            ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
                unimplemented!()
            }
        }

        assert_eq!(PlainTokenizer.encoding_processor(SpecialTokenEncoding::Literal).process("a"), Ok(vec![0]));
        assert_eq!(PlainTokenizer.decoding_processor(SpecialTokenDecoding::Keep).process(&[0]), Ok("a".to_string()));
        let encoder = SplitTokenEncoder::new(&PlainTokenizer, SpecialTokenEncoding::Literal, |_: &()| true);
        assert_eq!(encoder.process(&AnnotatedText::from("a")), Ok(vec![0]));
    }

    #[test]
    fn test_split_token_encoder_process() {
        // Two annotations overlap in `ababab`. The first one covers the bytes `1..4` and the second one `3..6`.
        let tokenizer = overlapping_tokenizer();
        let mut text = AnnotatedText::from("a");
        let first = text.annotate("first");
        text.push_str("ba");
        let second = text.annotate("second");
        text.push_str("b");
        text.extend(first);
        text.push_str("ab");
        text.extend(second);

        let encoder = SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |_: &&str| false);
        assert_eq!(encoder.process(&text), Ok(vec![2, 2, 2]));
        let encoder =
            SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |label: &&str| *label == "first");
        assert_eq!(encoder.process(&text), Ok(vec![0, 1, 2, 2]));
        let encoder =
            SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |label: &&str| *label == "second");
        assert_eq!(encoder.process(&text), Ok(vec![2, 0, 1, 2]));

        // The encoder only finds the special token `ba` within a piece.
        let encoder = SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Parse, |_: &&str| false);
        assert_eq!(encoder.process(&text), Ok(vec![0, 3, 3, 1]));
        let encoder = SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Parse, |label: &&str| *label == "first");
        assert_eq!(encoder.process(&text), Ok(vec![0, 3, 1, 2]));
    }

    #[test]
    fn test_split_token_encoder_process_errors() {
        let encoder = SplitTokenEncoder::new(&CharacterTokenizer, SpecialTokenEncoding::Literal, |_: &()| true);
        let mut text = AnnotatedText::from("a");
        text.annotate(());
        text.push_str("é");
        let error = TokenizerError::Encoding { message: "`é` is not ASCII".to_string() };
        assert_eq!(encoder.process(&text), Err(error.clone()));
        assert_eq!(encoder.process_with_alignment(&text).unwrap_err(), error);
    }

    #[test]
    fn test_split_token_encoder_process_with_alignment() {
        // The tokenizer drops `-`, and `é` has one token for each of its two bytes. Split a text at every range.
        let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
        ranks.push(b"ab".to_vec());
        let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, "[^-]+", vec!["ba".to_string()]).unwrap();
        let encoder = SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Parse, |_: &()| true);
        let content = "ab-ébab";
        let boundaries = (0..=content.len()).filter(|boundary| content.is_char_boundary(*boundary)).collect::<Vec<_>>();
        for (index, &start) in boundaries.iter().enumerate() {
            for &end in &boundaries[index..] {
                let mut text = AnnotatedText::from(&content[..start]);
                let annotation = text.annotate(());
                text.push_str(&content[start..end]);
                text.extend(annotation);
                text.push_str(&content[end..]);

                let pieces = [&content[..start], &content[start..end], &content[end..]];
                let pieces = pieces.map(|piece| tokenizer.encode(piece, SpecialTokenEncoding::Parse).unwrap());
                let (tokens, alignment) = encoder.process_with_alignment(&text).unwrap().into_parts();
                assert_eq!(tokens, pieces.concat());
                assert_eq!(encoder.process(&text), Ok(tokens));

                // Both ends of the annotation are at exactly one boundary between tokens, even if it is empty.
                let token_start = pieces[0].len();
                assert_eq!(alignment.target_boundaries(start), Ok(vec![token_start]));
                assert_eq!(alignment.target_boundaries(end), Ok(vec![token_start + pieces[1].len()]));
            }
        }
    }

    #[test]
    fn test_split_token_encoder_process_with_alignment_nested_annotations() {
        // The annotations `outer` and `inner` start together, and `point` is where `inner` ends. The encoder ignores
        // `part`, whose end is inside the last token.
        //
        //            0 1 2 3 4 5 6
        // Text:      |a|b|a|b|a|b|
        // Outer:     |     |
        // Inner:     |   |
        // Point:         ^
        // Part:            |   |
        // Tokens:    |ab |a|b|ab |
        //            0   1 2 3   4
        let tokenizer = overlapping_tokenizer();
        let mut text = AnnotatedText::new();
        let outer = text.annotate("outer");
        let inner = text.annotate("inner");
        text.push_str("ab");
        text.extend(inner);
        text.annotate("point");
        text.push_str("a");
        text.extend(outer);
        let part = text.annotate("part");
        text.push_str("ba");
        text.extend(part);
        text.push_str("b");

        let encoder =
            SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |label: &&str| *label != "part");
        let (tokens, alignment) = encoder.process_with_alignment(&text).unwrap().into_parts();
        assert_eq!(tokens, [2, 0, 1, 2]);

        let mut builder = AlignmentBuilder::new();
        for (position, range) in [0..2, 2..3, 3..4, 4..6].into_iter().enumerate() {
            builder.add_boundary(range.start, position);
            builder.add_shared(range, position..position + 1);
        }
        builder.add_boundary(6, 4);
        Contributors::new(&builder, 6, 4).assert_matches(&alignment);

        let annotations = text.annotations();
        let projected = annotations.project(&alignment, Projection::Overlapping).unwrap();
        let ranges = projected.groups().iter().map(|((_, label), ranges)| (**label, ranges.clone()));
        assert_eq!(
            ranges.collect::<Vec<_>>(),
            [("inner", vec![0..1]), ("outer", vec![0..2]), ("point", vec![1..1]), ("part", vec![2..4])],
        );
    }

    #[test]
    fn test_split_token_encoder_process_with_alignment_without_exact_alignment() {
        // The encoder splits at `outer`. Only the piece in which `inner` starts has the origin of each token.
        //
        //            0 1 2 3 4 5 6 7 8
        // Text:      |a|a|b|a|a|a|a|b|
        // Outer:         |     |
        // Inner:           |   |
        // Tokens:    |a|a|b|a|a|a|a|b|
        let tokenizer = tokenizer();
        let mut text = AnnotatedText::from("aa");
        let outer = text.annotate("outer");
        text.push_str("b");
        let inner = text.annotate("inner");
        text.push_str("aa");
        text.extend(inner);
        text.extend(outer);
        text.push_str("aab");

        let encoder =
            SplitTokenEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |label: &&str| *label == "outer");
        let exact = encoder.process_with_alignment(&text).unwrap();
        let encoder = encoder.with_exact_alignment(false);
        let (tokens, alignment) = encoder.process_with_alignment(&text).unwrap().into_parts();
        assert_eq!(&tokens, exact.output());
        assert_eq!(encoder.process(&text), Ok(tokens));

        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..2, 0..2);
        for position in 2..5 {
            builder.add_shared(position..position + 1, position..position + 1);
        }
        builder.add_shared(5..8, 5..8);
        for position in [0, 2, 3, 4, 5, 8] {
            builder.add_boundary(position, position);
        }
        Contributors::new(&builder, 8, 8).assert_matches(&alignment);

        // The annotations cover the same tokens as with the exact alignment.
        let annotations = text.annotations();
        for projection in [Projection::Overlapping, Projection::Contained] {
            let projected = annotations.project(&alignment, projection).unwrap();
            assert_eq!(projected.groups(), annotations.project(exact.alignment(), projection).unwrap().groups());
        }
    }

    #[test]
    fn test_split_token_encoder_process_with_alignment_empty_text() {
        // The tokenizer never sees an empty piece, for which its alignment would be invalid.
        let encoder = SplitTokenEncoder::new(&CharacterTokenizer, SpecialTokenEncoding::Literal, |_: &()| true);
        let mut text = AnnotatedText::new();
        text.annotate(());
        text.annotate(());
        let (tokens, alignment) = encoder.process_with_alignment(&text).unwrap().into_parts();
        assert!(tokens.is_empty());
        assert_eq!(alignment.target_boundaries(0), Ok(vec![0]));
    }

    #[test]
    fn test_tokenizer_forwarding() {
        assert_pointer_forwarding(Box::new(tokenizer()), Arc::new(tokenizer()));
    }
}
