#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-tokenizers.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-tokenizers.svg"
)]

//! Encode text as a sequence of [token identifiers](TokenId) and decode it one chunk at a time or all at once. Load a
//! byte pair encoding (BPE) vocabulary and its rules from `tokenizer.json` with [`HuggingFaceTokenizer::from_file`] or
//! from `tekken.json` with [`TekkenTokenizer::from_file`]. Both implement [`Tokenizer`].
//!
//! Use [`Tokenizer::encode_fragment`] for text inside a larger input, such as one message in a conversation. Use
//! [`Tokenizer::encode_sequence`] for a complete input to apply the tokenizer's single-sequence template, if any. Both
//! take a [`SpecialTokenEncoding`] argument. Use [`SpecialTokenEncoding::Literal`] for user input so that text spelling
//! a special token stays ordinary text. Use [`SpecialTokenEncoding::Parse`] to recognize special tokens in trusted
//! text.
//!
//! Pass [`SpecialTokenDecoding::Keep`] to [`Tokenizer::decode`] or [`Tokenizer::decoder`] to include special token
//! strings in the decoded text. Pass [`SpecialTokenDecoding::Skip`] to omit them.
//!
//! Use [`Tokenizer::token_bytes`] to inspect a vocabulary entry even when its bytes do not form valid UTF-8.
//! [`Tokenizer::token_ids_for_bytes`] finds every token with those bytes.
//!
//! # Decoding Tokens as They Arrive
//!
//! Each call to [`Tokenizer::decoder`] creates a [`TokenDecoder`] that borrows the tokenizer. Separate streams can
//! share a vocabulary while keeping their own pending bytes. In this example the two bytes of `é` have separate tokens.
//! The first token has the vocabulary spelling `Ã`, which represents the byte `0xc3`. The decoder waits for the second
//! byte before it emits any text.
//!
//! ```rust
//! use ryft_tokenizers::{HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, TokenDecoder, Tokenizer};
//!
//! # fn main() -> Result<(), ryft_tokenizers::TokenizerError> {
//! let tokenizer = HuggingFaceTokenizer::from_json(r#"{
//!     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
//!     "decoder": {"type": "ByteLevel"},
//!     "model": {"type": "BPE", "vocab": {"Ã": 0, "©": 1}, "merges": []}
//! }"#)?;
//! let tokens = tokenizer.encode_fragment("é", SpecialTokenEncoding::Literal)?;
//! assert_eq!(tokens, [0, 1]);
//! assert_eq!(tokenizer.token_bytes(0), Some("Ã".as_bytes()));
//! assert_eq!(tokenizer.token_ids_for_bytes("Ã".as_bytes()).collect::<Vec<_>>(), vec![0]);
//!
//! let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
//! assert_eq!(decoder.decode(&tokens[..1])?, "");
//! assert_eq!(decoder.decode(&tokens[1..])?, "é");
//! assert_eq!(decoder.finish(), "");
//! # Ok(())
//! # }
//! ```
//!
//! After the last chunk, append the text that [`TokenDecoder::finish`] returns. The result matches
//! [`Tokenizer::decode`] on the entire sequence. Normalization can make the decoded text differ from the input.

pub mod hugging_face;
pub mod tekken;

mod byte_pair_encoding;

pub use hugging_face::{HuggingFaceTokenDecoder, HuggingFaceTokenizer};
pub use tekken::{TekkenTokenDecoder, TekkenTokenizer};

use std::rc::Rc;
use std::str::from_utf8;
use std::sync::Arc;

use thiserror::Error;

/// Error produced when loading a tokenizer definition, encoding text, or decoding tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TokenizerError {
    #[error("failed to read the tokenizer definition from `{path}`: {message}")]
    Io { path: String, message: String },

    #[error("invalid tokenizer definition: {message}")]
    InvalidDefinition { message: String },

    #[error("unsupported tokenizer definition: {message}")]
    UnsupportedDefinition { message: String },

    #[error("failed to encode text: {message}")]
    Encoding { message: String },

    #[error("failed to decode tokens: {message}")]
    Decoding { message: String },
}

/// Index of a token in a vocabulary. Indices may have gaps and are always less than [`Tokenizer::vocabulary_size`].
pub type TokenId = usize;

/// How [`Tokenizer::encode_fragment`] and [`Tokenizer::encode_sequence`] interpret special token strings in the input.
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
    /// Incremental decoder that [`Self::decoder`] returns, which borrows this tokenizer.
    type Decoder<'o>: TokenDecoder
    where
        Self: 'o;

    /// Encodes `text` without applying the tokenizer's sequence template. With [`SpecialTokenEncoding::Literal`], the
    /// result contains no special token identifiers. Use this combination when assembling a conversation whose format
    /// already specifies where to insert special tokens. For a complete input, use [`Self::encode_sequence`].
    ///
    /// Each call tokenizes its input independently. For example, a tokenizer that merges `a` and `b` into one token
    /// when encoding `ab` cannot merge them across two calls. If the boundary is arbitrary, join the text before
    /// encoding it.
    ///
    /// # Parameters
    ///
    ///   - `text`: Text of the fragment.
    ///   - `special_tokens`: Whether occurrences of special token strings in `text` become special tokens (i.e.,
    ///     [`SpecialTokenEncoding::Parse`]) or are encoded as ordinary text (i.e., [`SpecialTokenEncoding::Literal`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Encoding`] if the tokenizer cannot represent `text` (e.g., a byte that has no token).
    fn encode_fragment(&self, text: &str, special_tokens: SpecialTokenEncoding)
    -> Result<Vec<TokenId>, TokenizerError>;

    /// Encodes `text` as a complete input, such as a standalone prompt. If the tokenizer has a single-sequence
    /// template, this function applies it once. For example, if [`Self::encode_fragment`] returns `[5]` and the
    /// template prepends a start token with identifier `9`, this function returns `[9, 5]`.
    ///
    /// The template can insert special tokens even with [`SpecialTokenEncoding::Literal`]. If the input already
    /// contains a start token and [`SpecialTokenEncoding::Parse`] recognizes it, the template can add a second one. Use
    /// [`Self::encode_fragment`] for text whose surrounding tokens you supply yourself.
    ///
    /// The default implementation calls [`Self::encode_fragment`] with the same arguments. Tokenizers with a template
    /// override this function to apply it.
    ///
    /// # Parameters
    ///
    ///   - `text`: Text of the complete sequence.
    ///   - `special_tokens`: Whether occurrences of special token strings in `text` become special tokens (i.e.,
    ///     [`SpecialTokenEncoding::Parse`]) or are encoded as ordinary text (i.e., [`SpecialTokenEncoding::Literal`]).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Encoding`] if the tokenizer cannot represent `text`.
    #[inline]
    fn encode_sequence(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Result<Vec<TokenId>, TokenizerError> {
        self.encode_fragment(text, special_tokens)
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
        let mut text = decoder.decode(tokens)?;
        text.push_str(&decoder.finish());
        Ok(text)
    }

    /// Starts an incremental decoder, which returns text as chunks of tokens arrive. The decoder applies
    /// `special_tokens` to every chunk as in [`Self::decode`].
    fn decoder(&self, special_tokens: SpecialTokenDecoding) -> Self::Decoder<'_>;

    /// Returns the number of token identifiers of this tokenizer (i.e., its largest identifier plus one).
    fn vocabulary_size(&self) -> usize;

    /// Returns the identifier of the token whose vocabulary string is `token`, including special tokens, or [`None`] if
    /// the vocabulary has no such token.
    fn token_id(&self, token: &str) -> Option<TokenId>;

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

    /// Returns every identifier for which [`Self::token_bytes`] returns `Some(bytes)`. Each match appears once, in no
    /// particular order. If no token matches, the iterator is empty. For example, with byte fallback, the tokens `A`
    /// and `<0x41>` can both represent the byte `0x41`.
    ///
    /// The default implementation looks up valid UTF-8 with [`Self::token_id`] and yields at most one identifier.
    #[inline]
    fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
        from_utf8(bytes).ok().and_then(|token| self.token_id(token)).into_iter()
    }

    /// Returns whether `id` identifies a special token. Unknown identifiers return `false`.
    fn is_special(&self, id: TokenId) -> bool;
}

/// Incremental text decoder that [`Tokenizer::decoder`] returns. Concatenate the strings returned by [`Self::decode`]
/// and [`Self::finish`] to get the same text as decoding the complete sequence with [`Tokenizer::decode`]. A character
/// may span several tokens, so a chunk can yield no text.
pub trait TokenDecoder {
    /// Consumes the next chunk of `tokens` and returns the text determined so far.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Decoding`] for an identifier that is not in the vocabulary, leaving the decoder
    /// unchanged.
    fn decode(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError>;

    /// Returns any remaining text. Bytes that never formed a complete character yield replacement characters.
    fn finish(self) -> String;
}

/// Implements [`Tokenizer`] for a pointer to a tokenizer `T` by forwarding every function to that tokenizer.
macro_rules! impl_tokenizer_for_pointer {
    // Accepts the pointer type, which must dereference to `T`.
    ($pointer:ty) => {
        impl<T: Tokenizer + ?Sized> Tokenizer for $pointer {
            type Decoder<'o>
                = T::Decoder<'o>
            where
                Self: 'o;

            #[inline]
            fn encode_fragment(
                &self,
                text: &str,
                special_tokens: SpecialTokenEncoding,
            ) -> Result<Vec<TokenId>, TokenizerError> {
                (**self).encode_fragment(text, special_tokens)
            }

            #[inline]
            fn encode_sequence(
                &self,
                text: &str,
                special_tokens: SpecialTokenEncoding,
            ) -> Result<Vec<TokenId>, TokenizerError> {
                (**self).encode_sequence(text, special_tokens)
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
            fn decoder(&self, special_tokens: SpecialTokenDecoding) -> Self::Decoder<'_> {
                (**self).decoder(special_tokens)
            }

            #[inline]
            fn vocabulary_size(&self) -> usize {
                (**self).vocabulary_size()
            }

            #[inline]
            fn token_id(&self, token: &str) -> Option<TokenId> {
                (**self).token_id(token)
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
            fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
                (**self).token_ids_for_bytes(bytes)
            }

            #[inline]
            fn is_special(&self, id: TokenId) -> bool {
                (**self).is_special(id)
            }
        }
    };
}

impl_tokenizer_for_pointer!(&T);
impl_tokenizer_for_pointer!(Box<T>);
impl_tokenizer_for_pointer!(Rc<T>);
impl_tokenizer_for_pointer!(Arc<T>);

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
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "special_tokens": {"<s>": {"id": "<s>", "ids": [3], "tokens": ["<s>"]}},
            },
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ã": 2}, "merges": []},
        });
        HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap()
    }

    /// Checks that a pointer to the test tokenizer forwards the complete [`Tokenizer`] API.
    fn assert_forwarding(tokenizer: impl Tokenizer) {
        assert_eq!(tokenizer.encode_fragment("ab<s>", SpecialTokenEncoding::Parse), Ok(vec![0, 1, 3]));
        assert_eq!(tokenizer.encode_sequence("ab<s>", SpecialTokenEncoding::Parse), Ok(vec![3, 0, 1, 3]));
        assert_eq!(tokenizer.encode_sequence("ab", SpecialTokenEncoding::Literal), Ok(vec![3, 0, 1]));
        assert_eq!(tokenizer.decode(&[3, 0, 1], SpecialTokenDecoding::Skip), Ok("ab".to_string()));
        assert_eq!(tokenizer.vocabulary_size(), 4);
        assert_eq!(tokenizer.token_id("<s>"), Some(3));
        assert_eq!(tokenizer.token(1), Some("b"));
        assert_eq!(tokenizer.token_bytes(2), Some("Ã".as_bytes()));
        assert_eq!(tokenizer.token_ids_for_bytes(b"<s>").collect::<Vec<_>>(), vec![3]);
        assert!(tokenizer.is_special(3));

        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.decode(&[3, 0, 2]), Ok("<s>a".to_string()));
        assert_eq!(decoder.finish(), "\u{fffd}");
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
    fn test_tokenizer_forwarding() {
        assert_pointer_forwarding(Box::new(tokenizer()), Rc::new(tokenizer()), Arc::new(tokenizer()));
    }
}
