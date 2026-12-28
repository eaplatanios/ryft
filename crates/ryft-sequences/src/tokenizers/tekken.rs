//! Encode and decode text with the vocabulary and splitting pattern that [`TekkenTokenizer`] reads from `tekken.json`.

use std::fs::read_to_string;
use std::path::Path;

use serde_json::{Value, from_str};

use crate::tokenizers::byte_pair_encoding::{
    BYTE_TOKEN_COUNT, BytePairEncodingError, BytePairEncodingTokenizer, BytePairEncodingTokenizerBuilder,
};
use crate::tokenizers::matching::SplitPattern;
use crate::tokenizers::{
    Bytes, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
};
use crate::{AlignedOutput, StreamingProcessor};

// TODO(eaplatanios): Review this module.

/// [`Tokenizer`] for byte pair encoding (BPE) with a Tekken vocabulary of ranked byte strings.
///
/// The first `config.default_num_special_tokens` identifiers belong to special tokens. An ordinary token of rank `r`
/// has identifier `r` plus the number of special tokens. The first 256 ranks are the single bytes in increasing order.
/// Like `mistral-common`, the tokenizer keeps only the tokens that fit in `config.default_vocab_size` and names each
/// unlisted special token `<SPECIAL_n>` after its identifier `n`. Generating these names costs memory even for a small
/// file, so Ryft limits the number of special tokens to 65,536.
///
/// The [`BytePairEncodingTokenizer`] it wraps encodes each match of `config.pattern` independently and drops
/// unmatched text. Use [`SpecialTokenEncoding::Literal`] for the behavior of `mistral-common`. Decoding treats each run
/// of ordinary tokens between special tokens separately, even when skipping special tokens.
#[derive(Clone, Debug)]
pub struct TekkenTokenizer {
    /// Tokenizer built from the effective vocabulary after truncation and reserved name expansion.
    tokenizer: BytePairEncodingTokenizer,
}

impl TekkenTokenizer {
    /// Creates a [`TekkenTokenizer`] from the contents of a `tekken.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Serialization`] if `json` is malformed, omits `special_tokens`, declares more than
    /// 65,536 special tokens or requires a larger matcher than the tokenizer can build.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let definition =
            from_str::<Value>(json).map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;
        Self::from_definition(definition)
    }

    /// Creates a [`TekkenTokenizer`] from the `tekken.json` file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Io`] if reading the file fails or propagates the error of [`Self::from_json`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let json = read_to_string(path)
            .map_err(|error| TokenizerError::Io { path: path.display().to_string(), message: error.to_string() })?;
        Self::from_json(&json)
    }

    /// Creates a [`TekkenTokenizer`] from the parsed contents of a `tekken.json` file.
    fn from_definition(definition: Value) -> Result<Self, TokenizerError> {
        let Value::Object(definition) = definition else {
            return Err(TokenizerError::Serialization {
                message: "the serialized tokenizer must be a JSON object".to_string(),
            });
        };

        let Some(Value::Object(configuration)) = definition.get("config") else {
            return Err(TokenizerError::Serialization { message: "`config` must be an object".to_string() });
        };

        let pattern = match configuration.get("pattern") {
            Some(Value::String(pattern)) => {
                SplitPattern::new(pattern).map_err(|error| TokenizerError::Serialization {
                    message: format!("`config.pattern` is not a valid regular expression: {error}"),
                })?
            }
            _ => {
                return Err(TokenizerError::Serialization { message: "`config.pattern` must be a string".to_string() });
            }
        };

        let mut sizes = [0; 2];
        for (size, key) in sizes.iter_mut().zip(["default_vocab_size", "default_num_special_tokens"]) {
            *size = configuration
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|size| usize::try_from(size).ok())
                .ok_or_else(|| TokenizerError::Serialization {
                    message: format!("`config.{key}` must be a non-negative integer that fits in `usize`"),
                })?;
        }
        let [vocabulary_size, special_token_count] = sizes;

        // Every byte needs an ordinary token, so the vocabulary must leave room for them after the special tokens.
        let ordinary_token_count = vocabulary_size
            .checked_sub(special_token_count)
            .filter(|&count| count >= BYTE_TOKEN_COUNT)
            .ok_or_else(|| TokenizerError::Serialization {
                message: format!(
                    "`config.default_vocab_size` must be at least `{BYTE_TOKEN_COUNT}` more than \
                    `config.default_num_special_tokens` (`{special_token_count}`) but is `{vocabulary_size}`",
                ),
            })?;

        // A small file can declare many more special tokens than it lists.
        if special_token_count > MAXIMUM_SPECIAL_TOKEN_COUNT {
            return Err(TokenizerError::Serialization {
                message: format!(
                    "`config.default_num_special_tokens` must be at most `{MAXIMUM_SPECIAL_TOKEN_COUNT}` but is \
                    `{special_token_count}`",
                ),
            });
        }

        let special_token_entries = match definition.get("special_tokens") {
            None | Some(Value::Null) => {
                return Err(TokenizerError::Serialization {
                    message: "tokenizers without `special_tokens` are not supported".to_string(),
                });
            }
            Some(Value::Array(entries)) => entries,
            Some(_) => {
                return Err(TokenizerError::Serialization { message: "`special_tokens` must be an array".to_string() });
            }
        };

        if special_token_entries.len() > special_token_count {
            return Err(TokenizerError::Serialization {
                message: format!(
                    "`special_tokens` must have at most `{special_token_count}` entries but has `{}`",
                    special_token_entries.len(),
                ),
            });
        }

        let mut special_tokens = Vec::with_capacity(special_token_count);
        for (index, entry) in special_token_entries.iter().enumerate() {
            let Value::Object(entry) = entry else {
                return Err(TokenizerError::Serialization {
                    message: format!("`special_tokens[{index}]` must be an object"),
                });
            };
            let rank = entry.get("rank").unwrap_or(&Value::Null);
            if rank.as_u64() != Some(index as u64) {
                return Err(TokenizerError::Serialization {
                    message: format!("`special_tokens[{index}].rank` must be `{index}` but is `{rank}`"),
                });
            }
            match entry.get("token_str") {
                Some(Value::String(token)) if !token.is_empty() => special_tokens.push(token.clone()),
                _ => {
                    return Err(TokenizerError::Serialization {
                        message: format!("`special_tokens[{index}].token_str` must be a non-empty string"),
                    });
                }
            }
        }

        special_tokens.extend((special_tokens.len()..special_token_count).map(|id| format!("<SPECIAL_{id}>")));

        let serialization_error =
            |error: BytePairEncodingError| TokenizerError::Serialization { message: error.to_string() };
        let mut builder = BytePairEncodingTokenizerBuilder::new(special_tokens).map_err(serialization_error)?;

        let Some(Value::Array(token_entries)) = definition.get("vocab") else {
            return Err(TokenizerError::Serialization { message: "`vocab` must be an array".to_string() });
        };

        if token_entries.len() < ordinary_token_count {
            return Err(TokenizerError::Serialization {
                message: format!(
                    "`vocab` must have at least `{ordinary_token_count}` entries but has `{}`",
                    token_entries.len(),
                ),
            });
        }

        builder.reserve(ordinary_token_count).map_err(serialization_error)?;
        let mut tokens = Vec::with_capacity(ordinary_token_count);
        for (rank, entry) in token_entries[..ordinary_token_count].iter().enumerate() {
            let Value::Object(entry) = entry else {
                return Err(TokenizerError::Serialization { message: format!("`vocab[{rank}]` must be an object") });
            };
            let found_rank = entry.get("rank").unwrap_or(&Value::Null);
            if found_rank.as_u64() != Some(rank as u64) {
                return Err(TokenizerError::Serialization {
                    message: format!("`vocab[{rank}].rank` must be `{rank}` but is `{found_rank}`"),
                });
            }

            let bytes = match entry.get("token_bytes") {
                Some(Value::String(encoded)) => decode_base64(encoded).filter(|bytes| !bytes.is_empty()),
                _ => None,
            }
            .ok_or_else(|| TokenizerError::Serialization {
                message: format!("`vocab[{rank}].token_bytes` must be a non-empty base64 string"),
            })?;
            builder.index(&bytes).map_err(serialization_error)?;
            tokens.push(bytes);
        }

        let tokenizer = builder.build(tokens, pattern, "config.pattern").map_err(serialization_error)?;
        Ok(Self { tokenizer })
    }
}

impl Tokenizer for TekkenTokenizer {
    fn vocabulary_size(&self) -> usize {
        self.tokenizer.vocabulary_size()
    }

    fn token_id(&self, token: &str) -> Option<TokenId> {
        self.tokenizer.token_id(token)
    }

    fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
        self.tokenizer.token_ids_for_bytes(bytes)
    }

    fn token(&self, id: TokenId) -> Option<&str> {
        self.tokenizer.token(id)
    }

    fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        self.tokenizer.token_bytes(id)
    }

    fn encode(&self, text: &str, special_tokens: SpecialTokenEncoding) -> Result<Vec<TokenId>, TokenizerError> {
        self.tokenizer.encode(text, special_tokens)
    }

    fn encode_with_alignment(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
        self.tokenizer.encode_with_alignment(text, special_tokens)
    }

    fn encoder(
        &self,
        special_tokens: SpecialTokenEncoding,
    ) -> impl StreamingProcessor<str, Output = Vec<TokenId>, Error = TokenizerError> + Send {
        self.tokenizer.encoder(special_tokens)
    }

    fn decode(&self, tokens: &[TokenId], special_tokens: SpecialTokenDecoding) -> Result<String, TokenizerError> {
        self.tokenizer.decode(tokens, special_tokens)
    }

    fn decode_with_alignment(
        &self,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
        self.tokenizer.decode_with_alignment(tokens, special_tokens)
    }

    fn decoder(
        &self,
        special_tokens: SpecialTokenDecoding,
    ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> + Send {
        self.tokenizer.decoder(special_tokens)
    }
}

/// Largest supported number of special tokens. Loading names every special token that a file declares without
/// listing, so this bound keeps a malformed count from exhausting memory.
const MAXIMUM_SPECIAL_TOKEN_COUNT: usize = 65_536;

/// Decodes `text` in the standard padded base64 alphabet, returning [`None`] if `text` is not valid base64.
///
/// The bits below the last byte of a padded chunk must be zero, so every byte string has exactly one accepted encoding,
/// as in the canonical encoding of [RFC 4648](https://www.rfc-editor.org/rfc/rfc4648#section-3.5).
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let text = text.as_bytes();
    if !text.len().is_multiple_of(4) {
        return None;
    }

    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    for (index, chunk) in text.chunks(4).enumerate() {
        // Only the last chunk may end with one or two padding characters.
        let last = (index + 1) * 4 == text.len();
        let padding = if last { chunk.iter().rev().take_while(|&&character| character == b'=').count() } else { 0 };
        if padding > 2 {
            return None;
        }

        let mut value = 0u32;
        for &character in &chunk[..4 - padding] {
            let sextet = match character {
                b'A'..=b'Z' => character - b'A',
                b'a'..=b'z' => character - b'a' + 26,
                b'0'..=b'9' => character - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            value = value << 6 | u32::from(sextet);
        }

        // Each padding character leaves two bits of the last sextet without a byte.
        if value & ((1 << (2 * padding)) - 1) != 0 {
            return None;
        }
        value <<= 6 * padding;
        bytes.extend_from_slice(&value.to_be_bytes()[1..4 - padding]);
    }

    Some(bytes)
}

#[cfg(test)]
mod tests {
    use std::fs::write;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    use crate::tokenizers::tests::MISTRAL_5_PATTERN;

    use super::*;

    /// Returns a small synthetic Tekken definition with six special tokens, two of them placeholders, and the 256 byte
    /// tokens followed by eight ordinary tokens, the last of which is beyond the vocabulary size.
    fn definition() -> Value {
        let mut vocabulary = (0..=255u8)
            .map(|byte| json!({"rank": byte, "token_bytes": STANDARD.encode([byte]), "token_str": null}))
            .collect::<Vec<_>>();
        for token in ["bc", "ab", " ab", "é", "12", "34", "345", "zz"] {
            let rank = vocabulary.len();
            vocabulary
                .push(json!({"rank": rank, "token_bytes": STANDARD.encode(token.as_bytes()), "token_str": token}));
        }

        json!({
            "config": {
                "pattern": MISTRAL_5_PATTERN,
                "num_vocab_tokens": 264,
                "default_vocab_size": 269,
                "default_num_special_tokens": 6,
                "version": "v15",
            },
            "vocab": vocabulary,
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
            ],
        })
    }

    /// Returns the [`TekkenTokenizer`] of [`definition`] after applying `modify` to that definition.
    fn modified_tokenizer(modify: impl FnOnce(&mut Value)) -> Result<TekkenTokenizer, TokenizerError> {
        let mut definition = definition();
        modify(&mut definition);
        TekkenTokenizer::from_json(&definition.to_string())
    }

    #[test]
    fn test_tekken_tokenizer_from_json() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 269);
        assert_eq!(tokenizer.token(4), Some("<SPECIAL_4>"));
        assert_eq!(tokenizer.token(5), Some("<SPECIAL_5>"));

        // Entries beyond the vocabulary size are neither validated nor used.
        let tokenizer = modified_tokenizer(|definition| definition["vocab"][263] = json!(1)).unwrap();
        assert_eq!(tokenizer.token_id("zz"), None);
        assert_eq!(tokenizer.encode("zz", SpecialTokenEncoding::Literal), Ok(vec![128, 128]));

        // Fields that encoding does not need are optional.
        let tokenizer = modified_tokenizer(|definition| {
            let configuration = definition["config"].as_object_mut().unwrap();
            configuration.remove("num_vocab_tokens");
            configuration.remove("version");
            definition["vocab"][257].as_object_mut().unwrap().remove("token_str");
            definition["special_tokens"][0].as_object_mut().unwrap().remove("is_control");
        })
        .unwrap();
        assert_eq!(tokenizer.encode("ab", SpecialTokenEncoding::Literal), Ok(vec![263]));
    }

    #[test]
    fn test_tekken_tokenizer_from_json_unsupported_definitions() {
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition.as_object_mut().unwrap().remove("special_tokens");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "tokenizers without `special_tokens` are not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"] = Value::Null),
            Err(TokenizerError::Serialization { message })
                if message == "tokenizers without `special_tokens` are not supported",
        ));

        // The vocabulary still has room for the 263 ordinary tokens, but the special token count exceeds the limit.
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["config"]["default_vocab_size"] = json!(65_800);
                definition["config"]["default_num_special_tokens"] = json!(65_537);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`config.default_num_special_tokens` must be at most `65536` but is `65537`",
        ));
    }

    #[test]
    fn test_tekken_tokenizer_from_json_invalid_definitions() {
        assert!(matches!(
            TekkenTokenizer::from_json("{"),
            Err(TokenizerError::Serialization { message })
                if message == "EOF while parsing an object at line 1 column 1",
        ));
        assert!(matches!(
            TekkenTokenizer::from_json("[]"),
            Err(TokenizerError::Serialization { message })
                if message == "the serialized tokenizer must be a JSON object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"] = json!([])),
            Err(TokenizerError::Serialization { message }) if message == "`config` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["pattern"] = json!(1)),
            Err(TokenizerError::Serialization { message }) if message == "`config.pattern` must be a string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["pattern"] = json!("(")),
            Err(TokenizerError::Serialization { message })
                if message == "`config.pattern` is not a valid regular expression: Parsing error at position 1: \
                    Opening parenthesis without closing parenthesis",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["default_vocab_size"] = json!(-1)),
            Err(TokenizerError::Serialization { message })
                if message == "`config.default_vocab_size` must be a non-negative integer that fits in `usize`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["config"].as_object_mut().unwrap().remove("default_num_special_tokens");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`config.default_num_special_tokens` must be a non-negative integer that fits in `usize`",
        ));

        // The vocabulary must accommodate all 256 bytes even when the special token count exceeds the limit.
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["default_vocab_size"] = json!(261)),
            Err(TokenizerError::Serialization { message })
                if message == "`config.default_vocab_size` must be at least `256` more than \
                    `config.default_num_special_tokens` (`6`) but is `261`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["default_num_special_tokens"] = json!(usize::MAX)),
            Err(TokenizerError::Serialization { message })
                if message == format!(
                    "`config.default_vocab_size` must be at least `256` more than \
                    `config.default_num_special_tokens` (`{}`) but is `269`",
                    usize::MAX,
                ),
        ));

        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"] = json!({})),
            Err(TokenizerError::Serialization { message }) if message == "`special_tokens` must be an array",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["default_num_special_tokens"] = json!(3)),
            Err(TokenizerError::Serialization { message })
                if message == "`special_tokens` must have at most `3` entries but has `4`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"][1] = json!(1)),
            Err(TokenizerError::Serialization { message }) if message == "`special_tokens[1]` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"][1]["rank"] = json!(2)),
            Err(TokenizerError::Serialization { message })
                if message == "`special_tokens[1].rank` must be `1` but is `2`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"][1]["token_str"] = json!("")),
            Err(TokenizerError::Serialization { message })
                if message == "`special_tokens[1].token_str` must be a non-empty string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"][3]["token_str"] = json!("<s>")),
            Err(TokenizerError::Serialization { message })
                if message == "special tokens `1` and `3` share the string `<s>`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["special_tokens"][3]["token_str"] = json!("<SPECIAL_5>")),
            Err(TokenizerError::Serialization { message })
                if message == "special tokens `3` and `5` share the string `<SPECIAL_5>`",
        ));

        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"] = json!({})),
            Err(TokenizerError::Serialization { message }) if message == "`vocab` must be an array",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["config"]["default_vocab_size"] = json!(271)),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab` must have at least `265` entries but has `264`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][3] = json!(1)),
            Err(TokenizerError::Serialization { message }) if message == "`vocab[3]` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["vocab"][3].as_object_mut().unwrap().remove("rank");
            }),
            Err(TokenizerError::Serialization { message }) if message == "`vocab[3].rank` must be `3` but is `null`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][3]["token_bytes"] = json!("A")),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[3].token_bytes` must be a non-empty base64 string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][257]["token_bytes"] = json!("")),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[257].token_bytes` must be a non-empty base64 string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][3]["token_bytes"] = json!(STANDARD.encode([4]))),
            Err(TokenizerError::Serialization { message }) if message == "`vocab[3]` must be the single byte `0x03`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][257]["token_bytes"] = json!(STANDARD.encode(b"bc"))),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[257]` repeats the bytes of `vocab[256]`",
        ));
    }

    #[test]
    fn test_tekken_tokenizer_from_json_validation_order() {
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["special_tokens"][1]["token_str"] = json!("<SPECIAL_5>");
                definition["vocab"] = Value::Null;
            }),
            Err(TokenizerError::Serialization { message })
                if message == "special tokens `1` and `5` share the string `<SPECIAL_5>`",
        ));

        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["vocab"][257]["token_bytes"] = json!(STANDARD.encode(b"bc"));
                definition["vocab"][258] = Value::Null;
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[257]` repeats the bytes of `vocab[256]`",
        ));
    }

    #[test]
    fn test_tekken_tokenizer_from_file() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("tekken.json");
        write(&path, definition().to_string()).unwrap();
        let tokenizer = TekkenTokenizer::from_file(&path).unwrap();
        assert_eq!(tokenizer.encode(" ab", SpecialTokenEncoding::Literal), Ok(vec![264]));
        directory.close().unwrap();

        let error = read_to_string(&path).unwrap_err();
        assert!(matches!(
            TekkenTokenizer::from_file(&path),
            Err(TokenizerError::Io { path: error_path, message })
                if error_path == path.display().to_string() && message == error.to_string(),
        ));
    }

    #[test]
    fn test_tekken_tokenizer_encode_errors() {
        // Patterns that backtrack excessively fail instead of running for an unbounded amount of time.
        let tokenizer =
            modified_tokenizer(|definition| definition["config"]["pattern"] = json!("(?:a(?=a)|a)*c")).unwrap();
        assert!(matches!(
            tokenizer.encode(&"a".repeat(64), SpecialTokenEncoding::Literal),
            Err(TokenizerError::Encoding { message })
                if message == "the `config.pattern` regular expression failed: Error executing regex: Max limit for \
                    backtracking count exceeded",
        ));
    }

    #[test]
    fn test_tekken_tokenizer_forwarding() {
        let tokenizer =
            modified_tokenizer(|definition| definition["special_tokens"][1]["token_str"] = json!("ab")).unwrap();
        assert_eq!(tokenizer.token_bytes(201), Some([0xc3].as_slice()));
        let mut ids = tokenizer.token_ids_for_bytes(b"ab").collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 263]);

        let tokens = [1, 265, 5];
        let text = "abé<SPECIAL_5>";
        let (encoded, alignment) =
            tokenizer.encode_with_alignment(text, SpecialTokenEncoding::Parse).unwrap().into_parts();
        assert_eq!(encoded, tokens);
        assert_eq!(alignment.source_boundaries(2), Ok(vec![4]));
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("abé"), Ok(vec![1]));
        assert_eq!(encoder.finish("<SPECIAL_5>"), Ok(vec![265, 5]));

        assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(text.to_owned()));
        let (decoded, alignment) =
            tokenizer.decode_with_alignment(&tokens, SpecialTokenDecoding::Skip).unwrap().into_parts();
        assert_eq!(decoded, "é");
        assert_eq!(alignment.target_boundaries(2), Ok(vec![2]));
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[1]), Ok("ab".to_owned()));
        assert_eq!(decoder.finish(&[265, 5]), Ok("é<SPECIAL_5>".to_owned()));
    }

    #[test]
    fn test_decode_base64() {
        assert_eq!(decode_base64(""), Some(vec![]));
        assert_eq!(decode_base64("YQ=="), Some(b"a".to_vec()));
        assert_eq!(decode_base64("YWI="), Some(b"ab".to_vec()));
        assert_eq!(decode_base64("YWJj"), Some(b"abc".to_vec()));
        assert_eq!(decode_base64("+/8="), Some(vec![0xfb, 0xff]));

        assert_eq!(decode_base64("YQ="), None);
        assert_eq!(decode_base64("Y==="), None);
        assert_eq!(decode_base64("YQ==YQ=="), None);
        assert_eq!(decode_base64("YQ!="), None);

        // Non-zero bits below the last byte of a padded chunk would give a byte string a second encoding.
        assert_eq!(decode_base64("YR=="), None);
        assert_eq!(decode_base64("YWJ="), None);
    }
}
