//! Encode text as a sequence of [token identifiers](TokenId) and decode it one chunk at a time or all at once.
//!
//! [`Tokenizer::encode`] takes a [`SpecialTokenEncoding`] argument. Use [`SpecialTokenEncoding::Literal`] if you
//! want text spelling of a special token (e.g., the "begin of sequence" token) to be treated ordinary text, and use
//! [`SpecialTokenEncoding::Parse`] to recognize special tokens instead of treating them as ordinary text. Encoding
//! never adds tokens that the text does not contain. If a model expects a token at the start of its input, insert it
//! yourself (e.g., [`HuggingFaceTokenizer::start_token`]). Pass [`SpecialTokenDecoding::Keep`] to [`Tokenizer::decode`]
//! or [`Tokenizer::decoder`] to include special token strings in the decoded text, and pass
//! [`SpecialTokenDecoding::Skip`] to omit them.
//!
//! Use [`Tokenizer::token_bytes`] to inspect a vocabulary entry even when its bytes do not form valid UTF-8.
//! [`Tokenizer::token_ids_for_bytes`] finds every token whose text representation matches those bytes.
//!
//! # Decoding Tokens as They Arrive
//!
//! Each call to [`Tokenizer::decoder`] creates a [`TokenDecoder`] that borrows the tokenizer. Separate streams can
//! share a vocabulary while keeping their own pending bytes. In this example the two bytes of `é` have separate tokens.
//! The first token has the vocabulary spelling `Ã`, which represents the byte `0xc3`. The decoder waits for the second
//! byte before it emits any text.
//!
//! ```rust
//! # use ryft_sequences::{HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, TokenDecoder, Tokenizer};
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
//! assert_eq!(decoder.decode(&tokens[..1], None)?, "");
//! assert_eq!(decoder.decode(&tokens[1..], None)?, "é");
//! assert_eq!(decoder.finish(None), "");
//! # Ok(())
//! # }
//! ```
//!
//! After the last chunk, append the text that [`TokenDecoder::finish`] returns. The result matches
//! [`Tokenizer::decode`] on the entire sequence. Note that, normalization can make the decoded text differ from the
//! original input text.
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
//! To align a stream, pass the same [`AlignmentBuilder`] to every call of its [`TokenDecoder`].
//! Use [`Tokenizer::encoder`] to encode the output of another [`Processor`].

pub mod hugging_face;
pub mod tekken;

mod byte_pair_encoding;

pub use hugging_face::{HuggingFaceTokenDecoder, HuggingFaceTokenizer};
pub use tekken::{TekkenTokenDecoder, TekkenTokenizer};

use std::rc::Rc;
use std::str::from_utf8;
use std::sync::Arc;

use thiserror::Error;

use crate::{AlignmentBuilder, Processed, Processor};

// TODO(eaplatanios): Should we rename this to `TokenizationError`?
/// Error produced when loading a tokenizer definition, encoding text, or decoding tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TokenizerError {
    #[error("failed to read the tokenizer definition from `{path}`: {message}")]
    Io { path: String, message: String },

    // TODO(eaplatanios): Is a tokenizer "definition" a first class concept here or should this be folded into `TokenizerError::Io`?
    #[error("invalid tokenizer definition: {message}")]
    InvalidDefinition { message: String },

    // TODO(eaplatanios): Is a tokenizer "definition" a first class concept here or should this be folded into `TokenizerError::Io`?
    #[error("unsupported tokenizer definition: {message}")]
    UnsupportedDefinition { message: String },

    #[error("failed to encode text: {message}")]
    Encoding { message: String },

    #[error("failed to decode tokens: {message}")]
    Decoding { message: String },
}

// TODO(eaplatanios): What does "axis" mean in this context? This feels a bit out of place and hard to understand.
/// Axis whose positions count the UTF-8 bytes of a text. A position can be inside a character.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Bytes;

// TODO(eaplatanios): What does "axis" mean in this context? This feels a bit out of place and hard to understand.
/// Axis whose positions count the tokens of a sequence, no matter which identifiers they have.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Tokens;

/// Unique identifier of a token in a vocabulary.
pub type TokenId = usize;

// TODO(eaplatanios): Review from here onwards.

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
/// For any tokenizer `T`, `&T`, [`Box<T>`](Box), [`Rc<T>`](Rc) and [`Arc<T>`](Arc) forward each call to `T`.
pub trait Tokenizer {
    /// Returns the number of token identifiers of this tokenizer (i.e., its largest identifier plus one).
    fn vocabulary_size(&self) -> usize;

    /// Returns the identifier of the token whose vocabulary string is `token`, including special tokens, or [`None`] if
    /// the vocabulary has no such token.
    fn token_id(&self, token: &str) -> Option<TokenId>;

    /// Returns every identifier for which [`Self::token_bytes`] returns `Some(bytes)`. Each match appears once, in no
    /// particular order. If no token matches, the iterator is empty. For example, with byte fallback, the tokens `A`
    /// and `<0x41>` can both represent the byte `0x41`.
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

    /// Encodes `text`. With [`SpecialTokenEncoding::Literal`], the result contains no special token identifiers. Use
    /// this when assembling a conversation whose format already specifies where to insert special tokens.
    ///
    /// Each call tokenizes its input independently. For example, a tokenizer that merges `a` and `b` into one token
    /// when encoding `ab` cannot merge them across two calls. If the boundary is arbitrary, join the text before
    /// encoding it.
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

    /// Incremental decoder that [`Self::decoder`] returns, which borrows this tokenizer.
    type Decoder<'o>: TokenDecoder
    where
        Self: 'o;

    /// Encodes `text` like [`Self::encode`] and aligns the tokens with the bytes of `text`.
    ///
    /// In the [`Alignment`](crate::Alignment), a token comes from the bytes that it encodes in the original text. These
    /// bytes can start or end inside a character. Text that the tokenizer drops has no tokens. A boundary between two
    /// tokens corresponds to the end of the bytes of the first token and to the start of the bytes of the second. It
    /// has no counterpart if both tokens encode parts of the same space, which happens when a Unicode vocabulary
    /// replaces spaces with `▁` but only has tokens for the individual bytes of that marker. The start and the end of
    /// the text correspond to the start and the end of the tokens.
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
    ) -> Result<Processed<Bytes, Tokens, Vec<TokenId>>, TokenizerError>;

    /// Returns a [`Processor`] that calls [`Self::encode_with_alignment`] with `special_tokens`.
    #[inline]
    fn encoder(&self, special_tokens: SpecialTokenEncoding) -> TokenEncoder<'_, Self> {
        TokenEncoder { tokenizer: self, special_tokens }
    }

    /// Decodes `tokens` into text.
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
    fn decode(&self, tokens: &[TokenId], special_tokens: SpecialTokenDecoding) -> Result<String, TokenizerError> {
        let mut decoder = self.decoder(special_tokens);
        let mut text = decoder.decode(tokens, None)?;
        text.push_str(&decoder.finish(None));
        Ok(text)
    }

    /// Decodes `tokens` like [`Self::decode`] and aligns the text with the tokens.
    ///
    /// In the [`Alignment`](crate::Alignment), each character comes from all tokens that contribute to it, so the text
    /// of a token never starts or ends inside a character. The same holds for a `U+FFFD` that replaces invalid bytes. A
    /// skipped special token has no text. The boundary between two tokens has no counterpart if it is inside a
    /// character.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Token identifiers to decode.
    ///   - `special_tokens`: Whether to include the strings of special tokens (i.e., [`SpecialTokenDecoding::Keep`])
    ///     or omit them (i.e., [`SpecialTokenDecoding::Skip`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Decoding`] for an identifier that is not in the vocabulary, or if the decoder of this
    /// tokenizer records an invalid alignment.
    fn decode_with_alignment(
        &self,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Result<Processed<Tokens, Bytes, String>, TokenizerError> {
        let mut builder = AlignmentBuilder::new();
        let mut decoder = self.decoder(special_tokens);
        let mut text = decoder.decode(tokens, Some(&mut builder))?;
        text.push_str(&decoder.finish(Some(&mut builder)));
        let (source_extent, target_extent) = (tokens.len(), text.len());
        let alignment = builder
            .build(source_extent, target_extent)
            .map_err(|error| TokenizerError::Decoding { message: format!("the alignment is invalid: {error}") })?;
        Ok(Processed::new(source_extent, target_extent, text, alignment).unwrap())
    }

    /// Starts an incremental decoder, which returns text as chunks of tokens arrive. The decoder applies
    /// `special_tokens` to every chunk as in [`Self::decode`].
    fn decoder(&self, special_tokens: SpecialTokenDecoding) -> Self::Decoder<'_>;
}

/// [`Processor`] that encodes text with a [`Tokenizer`]. Create one with [`Tokenizer::encoder`]. It accepts a [`str`]
/// and any type that refers to one, such as [`String`].
#[derive(Clone, Debug)]
pub struct TokenEncoder<'o, T: ?Sized> {
    /// Tokenizer that encodes the text.
    tokenizer: &'o T,

    /// Interpretation of special token strings in the text.
    special_tokens: SpecialTokenEncoding,
}

impl<Text: AsRef<str> + ?Sized, T: Tokenizer + ?Sized> Processor<Text> for TokenEncoder<'_, T> {
    type Source = Bytes;
    type Target = Tokens;
    type Output = Vec<TokenId>;
    type Error = TokenizerError;

    fn process(&self, text: &Text) -> Result<Processed<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
        self.tokenizer.encode_with_alignment(text.as_ref(), self.special_tokens)
    }
}

/// Incremental text decoder that [`Tokenizer::decoder`] returns. Concatenate the strings returned by [`Self::decode`]
/// and [`Self::finish`] to get the same text as decoding the complete sequence with [`Tokenizer::decode`]. A character
/// may span several tokens, so a chunk can yield no text.
///
/// Both functions can add the origins of their text to an [`AlignmentBuilder`], as described in
/// [`Tokenizer::decode_with_alignment`]. The positions of the tokens and of the text count from the start of the
/// stream. Pass the same builder to every call, or [`None`] to every call. After [`Self::finish`], call
/// [`AlignmentBuilder::build`] with the number of tokens and the number of bytes of the entire stream.
pub trait TokenDecoder {
    /// Consumes the next chunk of `tokens` and returns the text determined so far.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Next token identifiers of the stream.
    ///   - `alignment`: Builder that receives the origins of the returned text, if present.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Decoding`] for an identifier that is not in the vocabulary, leaving the decoder and
    /// `alignment` unchanged.
    fn decode(
        &mut self,
        tokens: &[TokenId],
        alignment: Option<&mut AlignmentBuilder>,
    ) -> Result<String, TokenizerError>;

    /// Returns any remaining text and adds its origins to `alignment`, if present. Bytes that never formed a complete
    /// character yield replacement characters.
    fn finish(self, alignment: Option<&mut AlignmentBuilder>) -> String;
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
            fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
                (**self).token_ids_for_bytes(bytes)
            }

            #[inline]
            fn token(&self, id: TokenId) -> Option<&str> {
                (**self).token(id)
            }

            #[inline]
            fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
                (**self).token_bytes(id)
            }

            #[inline]
            fn encode(&self, text: &str, special_tokens: SpecialTokenEncoding) -> Result<Vec<TokenId>, TokenizerError> {
                (**self).encode(text, special_tokens)
            }

            type Decoder<'o>
                = T::Decoder<'o>
            where
                Self: 'o;

            #[inline]
            fn encode_with_alignment(
                &self,
                text: &str,
                special_tokens: SpecialTokenEncoding,
            ) -> Result<Processed<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
                (**self).encode_with_alignment(text, special_tokens)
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
            ) -> Result<Processed<Tokens, Bytes, String>, TokenizerError> {
                (**self).decode_with_alignment(tokens, special_tokens)
            }

            #[inline]
            fn decoder(&self, special_tokens: SpecialTokenDecoding) -> Self::Decoder<'_> {
                (**self).decoder(special_tokens)
            }
        }
    };
}

impl_tokenizer_for_pointer!(&T);
impl_tokenizer_for_pointer!(Box<T>);
impl_tokenizer_for_pointer!(Rc<T>);
impl_tokenizer_for_pointer!(Arc<T>);

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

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

    /// Checks that a pointer to the test tokenizer forwards the complete [`Tokenizer`] API.
    fn assert_forwarding(tokenizer: impl Tokenizer) {
        assert_eq!(tokenizer.vocabulary_size(), 4);
        assert_eq!(tokenizer.token_id("<s>"), Some(3));
        assert_eq!(tokenizer.token_ids_for_bytes(b"<s>").collect::<Vec<_>>(), vec![3]);
        assert_eq!(tokenizer.token(1), Some("b"));
        assert_eq!(tokenizer.token_bytes(2), Some("Ã".as_bytes()));

        assert_eq!(tokenizer.encode("ab<s>", SpecialTokenEncoding::Parse), Ok(vec![0, 1, 3]));
        let encoded = tokenizer.encode_with_alignment("a<s>", SpecialTokenEncoding::Parse).unwrap();
        assert_eq!(encoded.output(), &[0, 3]);
        assert_eq!(encoded.alignment().sources(&[1..2]), Ok(vec![1..4]));
        assert_eq!(tokenizer.encoder(SpecialTokenEncoding::Parse).process("b<s>").unwrap().output(), &[1, 3]);

        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Skip), Ok("ab".to_string()));
        let decoded = tokenizer.decode_with_alignment(&[3, 0, 1], SpecialTokenDecoding::Skip).unwrap();
        assert_eq!(decoded.output(), "ab");
        assert_eq!(decoded.alignment().sources(&[0..1]), Ok(vec![1..2]));
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.decode(&[3, 0, 2], None), Ok("<s>a".to_string()));
        assert_eq!(decoder.finish(None), "\u{fffd}");
    }

    /// Checks all four pointer implementations without assuming that `T` is sized.
    fn assert_pointer_forwarding<T: Tokenizer + ?Sized>(boxed: Box<T>, local: Rc<T>, shared: Arc<T>) {
        assert_forwarding(boxed.as_ref());
        assert_forwarding(boxed);
        assert_forwarding(local);
        assert_forwarding(shared);
    }

    #[test]
    fn test_tokenizer_error() {
        let error = TokenizerError::Io { path: "tokenizer.json".to_string(), message: "file not found".to_string() };
        assert_eq!(error.to_string(), "failed to read the tokenizer definition from `tokenizer.json`: file not found");

        let error = TokenizerError::InvalidDefinition { message: "missing vocabulary".to_string() };
        assert_eq!(error.to_string(), "invalid tokenizer definition: missing vocabulary");
        let error = TokenizerError::UnsupportedDefinition { message: "unsupported decoder".to_string() };
        assert_eq!(error.to_string(), "unsupported tokenizer definition: unsupported decoder");

        let error = TokenizerError::Encoding { message: "missing byte".to_string() };
        assert_eq!(error.to_string(), "failed to encode text: missing byte");
        let error = TokenizerError::Decoding { message: "unknown token".to_string() };
        assert_eq!(error.to_string(), "failed to decode tokens: unknown token");
    }

    #[test]
    fn test_tokenizer_encoder() {
        let tokenizer = tokenizer();
        let encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        let encoded = encoder.process("ab<s>").unwrap();
        assert_eq!(encoded.output(), &[0, 1, 3]);
        assert_eq!(encoded.alignment().sources(&[2..3]), Ok(vec![2..5]));

        // The encoder also accepts a `String`, and it returns the error of the tokenizer.
        assert_eq!(encoder.process(&"ab".to_string()).unwrap().output(), &[0, 1]);
        assert!(matches!(
            tokenizer.encoder(SpecialTokenEncoding::Literal).process("<s>"),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x3c`",
        ));
    }

    #[test]
    fn test_tokenizer_decode() {
        let tokenizer = tokenizer();
        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Keep), Ok("<s>ab".to_string()));
        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Skip), Ok("ab".to_string()));

        // The incomplete character at the end of the sequence comes from finishing the decoder.
        assert_eq!(tokenizer.decode(&[0, 2], SpecialTokenDecoding::Keep), Ok("a\u{fffd}".to_string()));
        assert_eq!(
            tokenizer.decode(&[0, 4], SpecialTokenDecoding::Keep),
            Err(TokenizerError::Decoding { message: "unknown token identifier 4".to_string() }),
        );
    }

    #[test]
    fn test_tokenizer_decode_with_alignment() {
        let tokenizer = tokenizer();

        // The incomplete character at the end of the sequence comes from finishing the decoder.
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
    fn test_tokenizer_decode_with_alignment_invalid_alignment() {
        /// [`Tokenizer`] and [`TokenDecoder`] that decode every token to `a` without recording its origin.
        struct UnalignedTokenizer;

        impl TokenDecoder for &UnalignedTokenizer {
            fn decode(
                &mut self,
                tokens: &[TokenId],
                _alignment: Option<&mut AlignmentBuilder>,
            ) -> Result<String, TokenizerError> {
                Ok("a".repeat(tokens.len()))
            }

            fn finish(self, _alignment: Option<&mut AlignmentBuilder>) -> String {
                String::new()
            }
        }

        impl Tokenizer for UnalignedTokenizer {
            type Decoder<'o> = &'o UnalignedTokenizer;

            fn vocabulary_size(&self) -> usize {
                1
            }

            fn token_id(&self, token: &str) -> Option<TokenId> {
                (token == "a").then_some(0)
            }

            fn token(&self, id: TokenId) -> Option<&str> {
                (id == 0).then_some("a")
            }

            fn encode_with_alignment(
                &self,
                _text: &str,
                _special_tokens: SpecialTokenEncoding,
            ) -> Result<Processed<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
                unreachable!()
            }

            fn decoder(&self, _special_tokens: SpecialTokenDecoding) -> &UnalignedTokenizer {
                self
            }
        }

        assert_eq!(UnalignedTokenizer.decode(&[0], SpecialTokenDecoding::Keep), Ok("a".to_string()));
        assert!(matches!(
            UnalignedTokenizer.decode_with_alignment(&[0], SpecialTokenDecoding::Keep),
            Err(TokenizerError::Decoding { message }) if message.starts_with("the alignment is invalid: "),
        ));
    }

    #[test]
    fn test_tokenizer_forwarding() {
        assert_pointer_forwarding(Box::new(tokenizer()), Rc::new(tokenizer()), Arc::new(tokenizer()));
    }
}
