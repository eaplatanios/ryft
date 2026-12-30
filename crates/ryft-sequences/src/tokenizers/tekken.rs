use std::fs::read_to_string;
use std::path::Path;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, from_str};

use crate::tokenizers::byte_pair_encoding::{
    BYTE_TOKEN_COUNT, BytePairEncodingTokenizer, BytePairEncodingTokenizerBuilder,
};
use crate::tokenizers::matching::SplitPattern;
use crate::tokenizers::{
    Bytes, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
};
use crate::{AlignedOutput, StreamingProcessor};

/// Largest supported number of special tokens. Loading names every special token that a file declares without
/// listing, so this bound keeps a malformed count from exhausting memory.
const MAXIMUM_SPECIAL_TOKEN_COUNT: usize = 65_536;

/// Special tokens in identifier order for Tekken files that predate explicit special token lists. These spellings
/// follow `Tekkenizer.DEPRECATED_SPECIAL_TOKENS` in `mistral-common`.
const LEGACY_SPECIAL_TOKENS: [&str; 20] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
];

/// [`Tokenizer`] for Byte Pair Encoding (BPE) with a [Tekken] vocabulary of ranked byte strings.
///
/// The first `config.default_num_special_tokens` identifiers belong to special tokens. An ordinary token of rank `r`
/// has identifier `r` plus the number of special tokens. The first 256 ranks are the single bytes in increasing order.
/// The tokenizer keeps only the tokens that fit in `config.default_vocab_size`.
///
/// An explicit `special_tokens` array defines the special tokens for any version. If the array is missing or `null`,
/// versions `v1`, `v2`, `v3` and `v7` use the 20 legacy special tokens from `mistral-common`. In either case, each
/// remaining reserved identifier `n` gets the name `<SPECIAL_n>`. Generating these names costs memory even for a small
/// file, so Ryft limits the number of special tokens to 65,536.
///
/// The [`BytePairEncodingTokenizer`] it wraps encodes each match of `config.pattern` independently and drops unmatched
/// text. Use [`SpecialTokenEncoding::Literal`] for the behavior of `mistral-common`. Decoding treats each run of
/// ordinary tokens between special tokens separately, even when skipping special tokens.
///
/// [Tekken]: https://mistralai.github.io/mistral-common/code_reference/mistral_common/tokens/tokenizers/tekken/
#[derive(Clone, Debug)]
pub struct TekkenTokenizer {
    /// Tokenizer built from the effective vocabulary after truncation and reserved name expansion.
    tokenizer: BytePairEncodingTokenizer,
}

impl TekkenTokenizer {
    /// Creates a [`TekkenTokenizer`] from the contents of a `tekken.json` file.
    ///
    /// Each ordinary token in the configured vocabulary must have a non-empty `token_bytes` string in the standard
    /// base64 alphabet with required padding and zero [pad bits](https://www.rfc-editor.org/rfc/rfc4648#section-3.5).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Serialization`] if `json` is malformed, supplies neither an explicit `special_tokens`
    /// array nor a recognized legacy version, declares more than 65,536 special tokens or requires a larger matcher
    /// than the tokenizer can build.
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

        let mut special_tokens = Vec::with_capacity(special_token_count);
        match definition.get("special_tokens") {
            Some(Value::Array(entries)) => {
                if entries.len() > special_token_count {
                    return Err(TokenizerError::Serialization {
                        message: format!(
                            "`special_tokens` must have at most `{}` entries but has `{}`",
                            special_token_count,
                            entries.len(),
                        ),
                    });
                }

                for (index, entry) in entries.iter().enumerate() {
                    special_tokens.push(parse_special_token(entry, index)?);
                }
            }
            None | Some(Value::Null) => {
                let version = configuration.get("version").and_then(Value::as_str);
                if !matches!(version, Some("v1" | "v2" | "v3" | "v7")) {
                    return Err(TokenizerError::Serialization {
                        message: "`special_tokens` is required unless `config.version` is `v1`, `v2`, `v3` or `v7`"
                            .to_string(),
                    });
                }

                if special_token_count < LEGACY_SPECIAL_TOKENS.len() {
                    return Err(TokenizerError::Serialization {
                        message: format!(
                            "`config.default_num_special_tokens` must be at least `{}` for the legacy special tokens \
                             but is `{}`",
                            LEGACY_SPECIAL_TOKENS.len(),
                            special_token_count,
                        ),
                    });
                }

                special_tokens.extend(LEGACY_SPECIAL_TOKENS.map(str::to_owned));
            }
            Some(_) => {
                return Err(TokenizerError::Serialization { message: "`special_tokens` must be an array".to_string() });
            }
        }

        special_tokens.extend((special_tokens.len()..special_token_count).map(|id| format!("<SPECIAL_{id}>")));

        let mut builder = BytePairEncodingTokenizerBuilder::new(special_tokens)
            .map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;

        let Some(Value::Array(token_entries)) = definition.get("vocab") else {
            return Err(TokenizerError::Serialization { message: "`vocab` must be an array".to_string() });
        };

        if token_entries.len() < ordinary_token_count {
            return Err(TokenizerError::Serialization {
                message: format!(
                    "`vocab` must have at least `{}` entries but has `{}`",
                    ordinary_token_count,
                    token_entries.len(),
                ),
            });
        }

        builder.reserve(ordinary_token_count);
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
                Some(Value::String(encoded)) => STANDARD.decode(encoded).ok().filter(|bytes| !bytes.is_empty()),
                _ => None,
            }
            .ok_or_else(|| TokenizerError::Serialization {
                message: format!("`vocab[{rank}].token_bytes` must be a non-empty base64 string"),
            })?;
            builder.push(bytes).map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;
        }

        let tokenizer = builder
            .build(pattern, "config.pattern")
            .map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;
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

    fn special_token_id(&self, token: &str) -> Option<TokenId> {
        self.tokenizer.special_token_id(token)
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

    fn is_special_token(&self, id: TokenId) -> bool {
        self.tokenizer.is_special_token(id)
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

/// Returns the spelling of an explicit special token after checking that its rank matches its array index.
fn parse_special_token(entry: &Value, index: usize) -> Result<String, TokenizerError> {
    let Value::Object(entry) = entry else {
        return Err(TokenizerError::Serialization { message: format!("`special_tokens[{index}]` must be an object") });
    };

    let rank = entry.get("rank").unwrap_or(&Value::Null);
    if rank.as_u64() != Some(index as u64) {
        return Err(TokenizerError::Serialization {
            message: format!("`special_tokens[{index}].rank` must be `{index}` but is `{rank}`"),
        });
    }

    match entry.get("token_str") {
        Some(Value::String(token)) if !token.is_empty() => Ok(token.clone()),
        _ => Err(TokenizerError::Serialization {
            message: format!("`special_tokens[{index}].token_str` must be a non-empty string"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::fs::write;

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

    /// Checks the vocabulary and sample identifiers shared by Mistral NeMo Instruct 2407 and Mistral Small 3.1
    /// Instruct 2503, recorded with `mistral-common` 1.12.0.
    fn check_legacy_release(directory: &str) {
        let tokenizer = TekkenTokenizer::from_file(Path::new(directory).join("tekken.json")).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 131_072);
        assert_eq!(tokenizer.token(19), Some("[TOOL_CONTENT]"));
        assert_eq!(tokenizer.token(999), Some("<SPECIAL_999>"));
        assert_eq!(tokenizer.token_bytes(1000), Some([0].as_slice()));

        // The reference encodes control strings literally. A caller can also insert their identifiers explicitly.
        let text = "[INST]Hello, 世界![/INST]";
        assert_eq!(
            tokenizer.encode(text, SpecialTokenEncoding::Literal),
            Ok(vec![1091, 3174, 3074, 1093, 22177, 1044, 1032, 29659, 10614, 1047, 3174, 3074, 1093]),
        );

        // In literal mode the token 10614 spans "![", but a control token starts at the bracket in parse mode.
        let tokens = vec![3, 22177, 1044, 1032, 29659, 1033, 4];
        assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(text.to_owned()));
        assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Parse), Ok(tokens));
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
    fn test_tekken_tokenizer_from_json_legacy_special_tokens() {
        let mut definition = definition();
        definition["config"]["default_vocab_size"] = json!(284);
        definition["config"]["default_num_special_tokens"] = json!(21);
        definition.as_object_mut().unwrap().remove("special_tokens");

        // Each version uses the same identifiers. The next reserved identifier gets a placeholder and the ordinary
        // token "ab" has rank 257, offset by all 21 reserved identifiers.
        let text = "<unk><s></s>[INST][/INST][AVAILABLE_TOOLS][/AVAILABLE_TOOLS][TOOL_RESULTS][/TOOL_RESULTS]\
                    [TOOL_CALLS][IMG]<pad>[IMG_BREAK][IMG_END][PREFIX][MIDDLE][SUFFIX][SYSTEM_PROMPT]\
                    [/SYSTEM_PROMPT][TOOL_CONTENT]<SPECIAL_20>ab";
        for version in ["v1", "v2", "v3", "v7"] {
            definition["config"]["version"] = json!(version);
            let tokenizer = TekkenTokenizer::from_json(&definition.to_string()).unwrap();
            assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Parse), Ok((0..=20).chain([278]).collect()));
        }

        // A null list also selects the legacy vocabulary. An explicit empty list reserves only placeholders.
        definition["special_tokens"] = Value::Null;
        definition["config"]["default_vocab_size"] = json!(283);
        definition["config"]["default_num_special_tokens"] = json!(20);
        let tokenizer = TekkenTokenizer::from_json(&definition.to_string()).unwrap();
        assert_eq!(tokenizer.token_id("[TOOL_CONTENT]"), Some(19));

        definition["special_tokens"] = json!([]);
        let tokenizer = TekkenTokenizer::from_json(&definition.to_string()).unwrap();
        assert_eq!(tokenizer.token(0), Some("<SPECIAL_0>"));
        assert_eq!(tokenizer.token_id("[INST]"), None);
    }

    #[test]
    fn test_tekken_tokenizer_from_json_unsupported_definitions() {
        // An absent list needs a known legacy version. A version number below seven alone is insufficient.
        for version in [json!("v15"), json!("v4"), Value::Null] {
            assert!(matches!(
                modified_tokenizer(|definition| {
                    definition["config"]["version"] = version;
                    definition.as_object_mut().unwrap().remove("special_tokens");
                }),
                Err(TokenizerError::Serialization { message })
                    if message == "`special_tokens` is required unless `config.version` is `v1`, `v2`, `v3` or `v7`",
            ));
        }

        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["config"]["version"] = json!("v3");
                definition["config"]["default_vocab_size"] = json!(282);
                definition["config"]["default_num_special_tokens"] = json!(19);
                definition["special_tokens"] = Value::Null;
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`config.default_num_special_tokens` must be at least `20` for the legacy special tokens \
                    but is `19`",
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

        // The canonical encodings of byte 3 and "ab" are "Aw==" and "YWI=". Reject missing padding and nonzero pad bits
        // even when a permissive decoder would return the expected bytes.
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][3]["token_bytes"] = json!("Aw")),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[3].token_bytes` must be a non-empty base64 string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][3]["token_bytes"] = json!("Ax==")),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[3].token_bytes` must be a non-empty base64 string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][257]["token_bytes"] = json!("YWJ=")),
            Err(TokenizerError::Serialization { message })
                if message == "`vocab[257].token_bytes` must be a non-empty base64 string",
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
    #[ignore = "requires the Mistral NeMo Instruct 2407 release directory in `RYFT_MISTRAL_NEMO_RELEASE_DIRECTORY`"]
    fn test_tekken_tokenizer_mistral_nemo_release_parity() {
        check_legacy_release(&var("RYFT_MISTRAL_NEMO_RELEASE_DIRECTORY").unwrap());
    }

    #[test]
    #[ignore = "requires Mistral Small 3.1 Instruct 2503 in `RYFT_MISTRAL_SMALL_3_1_RELEASE_DIRECTORY`"]
    fn test_tekken_tokenizer_mistral_small_3_1_release_parity() {
        check_legacy_release(&var("RYFT_MISTRAL_SMALL_3_1_RELEASE_DIRECTORY").unwrap());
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
        assert_eq!(tokenizer.special_token_id("ab"), Some(1));
        assert!(tokenizer.is_special_token(1));
        assert!(!tokenizer.is_special_token(263));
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
}
