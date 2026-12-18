//! [`HuggingFaceTokenizer`], which implements [`Tokenizer`] for the `tokenizer.json` files of Hugging Face model
//! releases.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use fancy_regex::Regex;
use serde_json::{Map, Value, json};

use crate::tokenizers::{SpecialTokenHandling, TokenId, Tokenizer, TokenizerError};

// TODO(eaplatanios): Review this module.

/// [`Tokenizer`] for the byte pair encoding (BPE) definitions of Inkling 2 and Gemma 4.
///
/// [`Tokenizer::encode`] first matches unnormalized added tokens, then normalized added tokens in the remaining
/// spans. Each pass proceeds from left to right, preferring the longest match at a position. Finally, the model
/// encodes the unmatched text. [`SpecialTokenHandling::Literal`] excludes special tokens from matching,
/// direct vocabulary lookups and merges. Use [`Self::encode_prompt`] for a plain completion prompt and
/// [`Self::decoder`] to decode text as tokens arrive.
///
/// The two supported alphabets define how text becomes the initial symbols of a piece and how to decode the result.
///
///   - **Inkling 2** uses the GPT-2 byte alphabet. An optional sequence of isolated regular expression splits
///     precedes `ByteLevel`, which has both `add_prefix_space` and `use_regex` disabled. A piece found in the
///     vocabulary bypasses merging when `ignore_merges` is set. Decoding replaces invalid UTF-8 as in
///     [`String::from_utf8_lossy`].
///   - **Gemma 4** replaces each space with `▁` and uses Unicode characters, falling back to the tokens of their UTF-8
///     bytes for characters outside the vocabulary. Decoding turns `▁` into a space, so an input containing that
///     character need not round trip. A run of fallback tokens with invalid UTF-8 decodes to `U+FFFD` for each byte.
///
/// Both alphabets merge the adjacent pair with the lowest rank, preferring the leftmost pair on ties. Definitions
/// requiring dropout, truncation, padding or context-dependent added tokens are unsupported.
#[derive(Clone, Debug)]
pub struct HuggingFaceTokenizer {
    /// Alphabet of the initial symbols of each piece.
    alphabet: Alphabet,

    /// Token inserted before a plain prompt by the single-sequence template, if any.
    start_token: Option<TokenId>,

    /// Identifiers of ordinary model tokens, keyed by their vocabulary strings.
    vocabulary: HashMap<String, TokenId>,

    /// Identifiers of the added tokens, keyed by their contents.
    added_token_ids: HashMap<String, TokenId>,

    /// Vocabulary entries keyed by identifier. A sparse definition takes space proportional to the number of tokens.
    entries: HashMap<TokenId, VocabularyEntry>,

    /// One past the largest identifier, or zero for an empty vocabulary.
    vocabulary_size: usize,

    /// Identifier of the token of each single byte, indexed by that byte, or [`None`] if the vocabulary has no such
    /// token.
    byte_tokens: [Option<TokenId>; 256],

    /// BPE merges keyed by the pair of token identifiers that they merge.
    merges: HashMap<(TokenId, TokenId), Merge>,

    /// Whether a piece whose byte level string is a vocabulary token becomes that token without merging.
    ignore_merges: bool,

    /// First pass pattern for added tokens with `normalized: false`, including special tokens.
    unnormalized_pattern: Option<Regex>,

    /// First pass pattern for [`SpecialTokenHandling::Literal`], which excludes special tokens.
    literal_pattern: Option<Regex>,

    /// Second pass pattern for added tokens with `normalized: true`.
    normalized_pattern: Option<Regex>,
}

impl HuggingFaceTokenizer {
    /// Creates a [`HuggingFaceTokenizer`] from the contents of a `tokenizer.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::InvalidDefinition`] for malformed definitions and
    /// [`TokenizerError::UnsupportedDefinition`] for unsupported components or options.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let definition = serde_json::from_str::<Value>(json)
            .map_err(|error| TokenizerError::InvalidDefinition { message: error.to_string() })?;
        Self::from_definition(definition)
    }

    /// Creates a [`HuggingFaceTokenizer`] from the `tokenizer.json` file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Io`] if reading the definition fails or propagates the error of [`Self::from_json`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let json = std::fs::read_to_string(path)
            .map_err(|error| TokenizerError::Io { message: format!("`{}`: {error}", path.display()) })?;
        Self::from_json(&json)
    }

    /// Encodes a plain completion prompt as literal text, prepending the start token when the release template
    /// requests it. For example, the pretrained Gemma 4 models prepend `<bos>`. When rendering a conversation, use
    /// [`Tokenizer::encode`] for its individual fragments so only the renderer inserts control tokens.
    ///
    /// # Errors
    ///
    /// Propagates the error of [`Tokenizer::encode`] if the prompt cannot be encoded.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        let mut tokens = self.encode(text, SpecialTokenHandling::Literal)?;
        if let Some(id) = self.start_token {
            tokens.insert(0, id);
        }
        Ok(tokens)
    }

    /// Starts an incremental decoder. Pass `true` for `skip_special_tokens` to omit special token strings.
    pub fn decoder(&self, skip_special_tokens: bool) -> TokenDecoder<'_> {
        TokenDecoder { tokenizer: self, skip_special_tokens, bytes: Vec::new() }
    }

    /// Creates a [`HuggingFaceTokenizer`] from a parsed `tokenizer.json` definition.
    fn from_definition(definition: Value) -> Result<Self, TokenizerError> {
        let Value::Object(mut definition) = definition else {
            return Err(TokenizerError::InvalidDefinition {
                message: "the tokenizer definition must be a JSON object".to_string(),
            });
        };
        validate_option(&definition, "truncation", &Value::Null, &Value::Null, "truncation")?;
        validate_option(&definition, "padding", &Value::Null, &Value::Null, "padding")?;

        let mut model = definition.remove("model").unwrap_or(Value::Null);
        let (fields, kind) = component(&model, "model")?;
        if kind != "BPE" {
            return Err(unsupported_type("model", kind));
        }
        for key in ["dropout", "continuing_subword_prefix", "end_of_word_suffix"] {
            validate_option(fields, key, &Value::Null, &Value::Null, &format!("model.{key}"))?;
        }
        let alphabet = Alphabet::from_definition(&definition, fields)?;
        let ignore_merges = match model.get("ignore_merges") {
            None => false,
            Some(Value::Bool(ignore_merges)) => *ignore_merges,
            Some(_) => {
                return Err(TokenizerError::InvalidDefinition {
                    message: "`model.ignore_merges` must be a boolean".to_string(),
                });
            }
        };

        let (mut vocabulary, mut entries) = parse_vocabulary(model.get_mut("vocab").map(Value::take))?;
        let mut merges = parse_merges(model.get("merges"), &vocabulary)?;

        let mut added_token_ids = HashMap::new();
        let mut unnormalized_contents = Vec::new();
        let mut literal_contents = Vec::new();
        let mut normalized_contents = Vec::new();
        let added_tokens = match definition.get("added_tokens") {
            None => &Vec::new(),
            Some(Value::Array(added_tokens)) => added_tokens,
            Some(_) => {
                return Err(TokenizerError::InvalidDefinition {
                    message: "`added_tokens` must be an array".to_string(),
                });
            }
        };
        for (index, added_token) in added_tokens.iter().enumerate() {
            let path = format!("added_tokens[{index}]");
            let Value::Object(added_token) = added_token else {
                return Err(TokenizerError::InvalidDefinition { message: format!("`{path}` must be an object") });
            };
            let id = added_token.get("id").and_then(token_id_from_value).ok_or_else(|| {
                TokenizerError::InvalidDefinition { message: format!("`{path}.id` must be a 32-bit unsigned integer") }
            })?;
            let content = match added_token.get("content") {
                Some(Value::String(content)) if !content.is_empty() => content.clone(),
                _ => {
                    return Err(TokenizerError::InvalidDefinition {
                        message: format!("`{path}.content` must be a non-empty string"),
                    });
                }
            };
            let flag = |key: &str, default| match added_token.get(key) {
                None => Ok(default),
                Some(Value::Bool(value)) => Ok(*value),
                Some(_) => {
                    Err(TokenizerError::InvalidDefinition { message: format!("`{path}.{key}` must be a boolean") })
                }
            };
            let special = flag("special", false)?;
            let normalized = flag("normalized", !special)?;
            for key in ["single_word", "lstrip", "rstrip"] {
                validate_option(added_token, key, &Value::Bool(false), &Value::Bool(false), &format!("{path}.{key}"))?;
            }
            if normalized && (special || matches!(alphabet, Alphabet::Unicode)) {
                return Err(TokenizerError::UnsupportedDefinition {
                    message: format!("`{path}.normalized` must be `false` but is `true`"),
                });
            }

            match entries.get(&id) {
                Some(entry) if entry.added => {
                    return Err(TokenizerError::InvalidDefinition {
                        message: format!("`{path}` reuses the identifier {id} of added token `{}`", entry.content),
                    });
                }
                Some(entry) if entry.content != content => {
                    return Err(TokenizerError::InvalidDefinition {
                        message: format!("`{path}` reuses the identifier {id} of model token `{}`", entry.content),
                    });
                }
                _ => {}
            }
            if added_token_ids.insert(content.clone(), id).is_some() {
                return Err(TokenizerError::InvalidDefinition {
                    message: format!("`{path}` repeats the content `{content}` of an earlier added token"),
                });
            }
            if vocabulary.get(&content).is_some_and(|&model_id| model_id != id) {
                return Err(TokenizerError::InvalidDefinition {
                    message: format!("`{path}` conflicts with the identifier of model token `{content}`"),
                });
            }

            if normalized {
                normalized_contents.push(content.clone());
            } else {
                unnormalized_contents.push(content.clone());
                if special {
                    vocabulary.remove(&content);
                } else {
                    literal_contents.push(content.clone());
                }
            }
            entries.insert(id, VocabularyEntry { content, added: true, special });
        }

        // Some releases also list their control tokens in the model vocabulary. Exclude those identifiers from
        // every ordinary encoding path, including merges and the initial symbols of a piece.
        merges.retain(|_, merge| !entries[&merge.id].special);
        let byte_tokens = std::array::from_fn(|byte| match alphabet {
            Alphabet::ByteLevel(_) => vocabulary.get(BYTE_CHARACTERS[byte].encode_utf8(&mut [0u8; 4])).copied(),
            Alphabet::Unicode => vocabulary.get(&format!("<0x{byte:02X}>")).copied(),
        });
        if matches!(alphabet, Alphabet::Unicode) && byte_tokens.contains(&None) {
            return Err(TokenizerError::InvalidDefinition {
                message: "byte fallback requires an ordinary token for every byte".to_string(),
            });
        }
        let start_token = parse_start_token(definition.get("post_processor"), &added_token_ids)?;
        if start_token.is_some_and(|id| !entries[&id].special) {
            return Err(TokenizerError::InvalidDefinition {
                message: "the `<bos>` token of the template must be special".to_string(),
            });
        }

        let vocabulary_size = match entries.keys().max() {
            None => 0,
            Some(&id) => (id as usize).checked_add(1).ok_or_else(|| TokenizerError::InvalidDefinition {
                message: format!("token identifier {id} exceeds the largest supported vocabulary size"),
            })?,
        };

        Ok(Self {
            alphabet,
            start_token,
            vocabulary,
            added_token_ids,
            entries,
            vocabulary_size,
            byte_tokens,
            merges,
            ignore_merges,
            unnormalized_pattern: added_token_pattern(unnormalized_contents)?,
            literal_pattern: added_token_pattern(literal_contents)?,
            normalized_pattern: added_token_pattern(normalized_contents)?,
        })
    }

    /// Matches added tokens in pass order. Only unmatched spans reach the next pass or the BPE model.
    fn encode_added_tokens(
        &self,
        text: &str,
        patterns: &[Option<&Regex>],
        tokens: &mut Vec<TokenId>,
    ) -> Result<(), TokenizerError> {
        let Some((pattern, remaining)) = patterns.split_first() else {
            return self.encode_segment(text, tokens);
        };
        let mut start = 0;
        if let Some(pattern) = pattern {
            for found in pattern.find_iter(text) {
                let found = found.map_err(|error| TokenizerError::Encoding {
                    message: format!("the added token pattern failed: {error}"),
                })?;
                self.encode_added_tokens(&text[start..found.start()], remaining, tokens)?;
                tokens.push(self.added_token_ids[found.as_str()]);
                start = found.end();
            }
        }
        self.encode_added_tokens(&text[start..], remaining, tokens)
    }

    /// Appends the tokens of `segment`, a span of text that contains no added token matches, to `tokens`.
    fn encode_segment(&self, segment: &str, tokens: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        if segment.is_empty() {
            return Ok(());
        }

        let Alphabet::ByteLevel(split_patterns) = &self.alphabet else {
            // Gemma replaces all spaces before splitting on a literal space. The entire segment is one piece.
            let mut symbols = Vec::with_capacity(segment.len());
            for character in segment.chars() {
                let character = if character == ' ' { '▁' } else { character };
                let mut buffer = [0u8; 4];
                let symbol = character.encode_utf8(&mut buffer);
                if let Some(&id) = self.vocabulary.get(&*symbol) {
                    symbols.push(id);
                } else {
                    // Loading verifies that every fallback byte has an ordinary token.
                    symbols.extend(symbol.bytes().map(|byte| self.byte_tokens[byte as usize].unwrap()));
                }
            }
            self.merge(symbols, tokens);
            return Ok(());
        };

        let mut pieces = vec![segment];
        for pattern in split_patterns {
            let mut split_pieces = Vec::with_capacity(pieces.len());
            for piece in pieces {
                let mut start = 0;
                for found in pattern.find_iter(piece) {
                    let found = found.map_err(|error| TokenizerError::Encoding {
                        message: format!("the `Split` pre-tokenizer pattern failed: {error}"),
                    })?;
                    split_pieces.push(&piece[start..found.start()]);
                    split_pieces.push(found.as_str());
                    start = found.end();
                }
                split_pieces.push(&piece[start..]);
            }
            split_pieces.retain(|piece| !piece.is_empty());
            pieces = split_pieces;
        }

        for piece in pieces {
            self.encode_piece(piece, tokens)?;
        }
        Ok(())
    }

    /// Appends the BPE tokens of `piece`, one output of pretokenization, to `tokens`.
    fn encode_piece(&self, piece: &str, tokens: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        if self.ignore_merges {
            let byte_level_piece = piece.bytes().map(|byte| BYTE_CHARACTERS[byte as usize]).collect::<String>();
            if let Some(id) = self.vocabulary.get(&byte_level_piece) {
                tokens.push(*id);
                return Ok(());
            }
        }

        let symbols = piece
            .bytes()
            .map(|byte| {
                self.byte_tokens[byte as usize].ok_or_else(|| TokenizerError::Encoding {
                    message: format!("the vocabulary has no token for the byte `{byte:#04x}`"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        self.merge(symbols, tokens);
        Ok(())
    }

    /// Applies ranked merges to the symbols of a non-empty piece and appends its final identifiers to `tokens`.
    fn merge(&self, mut symbols: Vec<TokenId>, tokens: &mut Vec<TokenId>) {
        // The symbols form a doubly linked list so that merging two of them takes constant time, and a heap orders
        // the candidate merges by rank and then by position. Entries whose pair changed after they were queued are
        // stale and skipped, which is detected by looking the current pair up again.
        let count = symbols.len();
        let mut previous = (0..count).map(|position| position.checked_sub(1)).collect::<Vec<_>>();
        let mut next = (0..count).map(|position| Some(position + 1).filter(|next| *next < count)).collect::<Vec<_>>();
        let mut merged = vec![false; count];
        let mut queue = BinaryHeap::new();
        for position in 1..count {
            if let Some(merge) = self.merges.get(&(symbols[position - 1], symbols[position])) {
                queue.push(Reverse((merge.rank, position - 1, merge.id)));
            }
        }
        while let Some(Reverse((rank, position, id))) = queue.pop() {
            if merged[position] {
                continue;
            }
            let Some(right) = next[position] else {
                continue;
            };
            match self.merges.get(&(symbols[position], symbols[right])) {
                Some(merge) if merge.rank == rank && merge.id == id => {}
                _ => continue,
            }
            symbols[position] = id;
            merged[right] = true;
            next[position] = next[right];
            if let Some(following) = next[right] {
                previous[following] = Some(position);
            }
            if let Some(left) = previous[position]
                && let Some(merge) = self.merges.get(&(symbols[left], symbols[position]))
            {
                queue.push(Reverse((merge.rank, left, merge.id)));
            }
            if let Some(following) = next[position]
                && let Some(merge) = self.merges.get(&(symbols[position], symbols[following]))
            {
                queue.push(Reverse((merge.rank, position, merge.id)));
            }
        }

        // The first symbol is never merged into its left neighbor, so the list always starts at position 0.
        let mut position = Some(0);
        while let Some(current) = position {
            tokens.push(symbols[current]);
            position = next[current];
        }
    }
}

impl Tokenizer for HuggingFaceTokenizer {
    fn encode(&self, text: &str, special_tokens: SpecialTokenHandling) -> Result<Vec<TokenId>, TokenizerError> {
        let unnormalized = match special_tokens {
            SpecialTokenHandling::Parse => self.unnormalized_pattern.as_ref(),
            SpecialTokenHandling::Literal => self.literal_pattern.as_ref(),
        };
        let mut tokens = Vec::new();
        self.encode_added_tokens(text, &[unnormalized, self.normalized_pattern.as_ref()], &mut tokens)?;
        Ok(tokens)
    }

    fn decode(&self, tokens: &[TokenId], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        let mut decoder = self.decoder(skip_special_tokens);
        let mut text = decoder.decode(tokens)?;
        text.push_str(&decoder.finish());
        Ok(text)
    }

    fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    fn token_id(&self, token: &str) -> Option<TokenId> {
        self.added_token_ids.get(token).or_else(|| self.vocabulary.get(token)).copied()
    }

    fn token(&self, id: TokenId) -> Option<&str> {
        self.entries.get(&id).map(|entry| entry.content.as_str())
    }

    fn is_special(&self, id: TokenId) -> bool {
        self.entries.get(&id).is_some_and(|entry| entry.special)
    }
}

/// Incremental text decoder returned by [`HuggingFaceTokenizer::decoder`].
///
/// Concatenate the strings returned by [`Self::decode`] and [`Self::finish`] to get the same text as decoding the
/// complete sequence with [`Tokenizer::decode`]. A character may span several tokens, so a chunk can yield no text.
pub struct TokenDecoder<'o> {
    /// Vocabulary and decoding rules.
    tokenizer: &'o HuggingFaceTokenizer,

    /// Whether to omit special tokens before processing the remaining bytes.
    skip_special_tokens: bool,

    /// Pending UTF-8 sequence or contiguous run of byte fallback tokens.
    bytes: Vec<u8>,
}

impl TokenDecoder<'_> {
    /// Consumes the next chunk and returns the text determined so far. The byte alphabet holds back an incomplete
    /// UTF-8 character. Unicode fallback holds back a run of byte tokens until its end because an invalid byte changes
    /// how the entire run decodes.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Decoding`] for an unknown identifier, leaving the decoder unchanged.
    pub fn decode(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        if let Some(id) = tokens.iter().find(|id| !self.tokenizer.entries.contains_key(id)) {
            return Err(TokenizerError::Decoding { message: format!("unknown token identifier {id}") });
        }

        let mut text = String::new();
        for id in tokens {
            let entry = &self.tokenizer.entries[id];
            if self.skip_special_tokens && entry.special {
                continue;
            }

            match self.tokenizer.alphabet {
                Alphabet::ByteLevel(_) => {
                    // Added tokens can share model IDs. Apply ByteLevel to both, falling back to the entire
                    // UTF-8 spelling if any character is outside the alphabet.
                    let start = self.bytes.len();
                    for character in entry.content.chars() {
                        if let Some(byte) = byte_level_byte(character) {
                            self.bytes.push(byte);
                        } else {
                            self.bytes.truncate(start);
                            self.bytes.extend_from_slice(entry.content.as_bytes());
                            break;
                        }
                    }
                }
                Alphabet::Unicode => {
                    if let Some(byte) = fallback_byte(&entry.content) {
                        self.bytes.push(byte);
                    } else {
                        self.flush(&mut text);
                        text.extend(
                            entry.content.chars().map(|character| if character == '▁' { ' ' } else { character }),
                        );
                    }
                }
            }
        }

        if matches!(self.tokenizer.alphabet, Alphabet::ByteLevel(_)) {
            let mut remaining = self.bytes.as_slice();
            loop {
                match std::str::from_utf8(remaining) {
                    Ok(valid) => {
                        text.push_str(valid);
                        self.bytes.clear();
                        break;
                    }
                    Err(error) => {
                        text.push_str(std::str::from_utf8(&remaining[..error.valid_up_to()]).unwrap());
                        remaining = &remaining[error.valid_up_to()..];
                        let Some(length) = error.error_len() else {
                            self.bytes.drain(..self.bytes.len() - remaining.len());
                            break;
                        };
                        text.push(char::REPLACEMENT_CHARACTER);
                        remaining = &remaining[length..];
                    }
                }
            }
        }
        Ok(text)
    }

    /// Returns any remaining text. Incomplete byte sequences now yield replacement characters.
    pub fn finish(mut self) -> String {
        let mut text = String::new();
        self.flush(&mut text);
        text
    }

    /// Emits a complete run of bytes according to the decoder's invalid UTF-8 policy.
    fn flush(&mut self, text: &mut String) {
        match self.tokenizer.alphabet {
            Alphabet::ByteLevel(_) => text.push_str(&String::from_utf8_lossy(&self.bytes)),
            Alphabet::Unicode => match std::str::from_utf8(&self.bytes) {
                Ok(valid) => text.push_str(valid),
                Err(_) => text.extend(std::iter::repeat_n(char::REPLACEMENT_CHARACTER, self.bytes.len())),
            },
        }
        self.bytes.clear();
    }
}

/// Initial symbols and decoding policy of a BPE definition.
#[derive(Clone, Debug)]
enum Alphabet {
    /// GPT-2 byte alphabet with optional regular expression splits.
    ByteLevel(Vec<Regex>),

    /// Space-normalized Unicode characters with complete byte fallback.
    Unicode,
}

impl Alphabet {
    /// Validates the supported combinations of normalization, pretokenization, model options and decoding.
    fn from_definition(definition: &Map<String, Value>, model: &Map<String, Value>) -> Result<Self, TokenizerError> {
        let pre_tokenizer = definition.get("pre_tokenizer").unwrap_or(&Value::Null);
        let decoder = definition.get("decoder").unwrap_or(&Value::Null);
        if definition.get("normalizer") == Some(&json!({"type": "Replace", "pattern": {"String": " "}, "content": "▁"}))
        {
            let split = json!({
                "type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false
            });
            let sequence = json!({"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]});
            validate_option(definition, "pre_tokenizer", &split, &Value::Null, "pre_tokenizer")?;
            validate_option(definition, "decoder", &sequence, &Value::Null, "decoder")?;
            validate_option(model, "unk_token", &json!("<unk>"), &Value::Null, "model.unk_token")?;
            for key in ["fuse_unk", "byte_fallback"] {
                validate_option(model, key, &Value::Bool(true), &Value::Bool(false), &format!("model.{key}"))?;
            }
            validate_option(model, "ignore_merges", &Value::Bool(false), &Value::Bool(false), "model.ignore_merges")?;
            return Ok(Self::Unicode);
        }

        validate_option(definition, "normalizer", &Value::Null, &Value::Null, "normalizer")?;
        let patterns = parse_pre_tokenizer(pre_tokenizer)?;
        if decoder.is_null() {
            return Err(TokenizerError::UnsupportedDefinition {
                message: "`decoder` must be a `ByteLevel` decoder".to_string(),
            });
        }
        let (_, kind) = component(decoder, "decoder")?;
        if kind != "ByteLevel" {
            return Err(unsupported_type("decoder", kind));
        }

        validate_option(model, "unk_token", &Value::Null, &Value::Null, "model.unk_token")?;
        for key in ["fuse_unk", "byte_fallback"] {
            validate_option(model, key, &Value::Bool(false), &Value::Bool(false), &format!("model.{key}"))?;
        }
        Ok(Self::ByteLevel(patterns))
    }
}

/// Token of a [`HuggingFaceTokenizer`] vocabulary.
#[derive(Clone, Debug)]
struct VocabularyEntry {
    /// Byte level string of a model token, or the content of an added token.
    content: String,

    /// Whether this token is an added token.
    added: bool,

    /// Whether this token is a special added token.
    special: bool,
}

/// BPE merge of a pair of adjacent tokens.
#[derive(Copy, Clone, Debug)]
struct Merge {
    /// Priority of this merge, where lower ranks merge first.
    rank: usize,

    /// Identifier of the token that this merge produces.
    id: TokenId,
}

/// Characters of the GPT-2 byte level alphabet, indexed by the byte that they represent.
const BYTE_CHARACTERS: [char; 256] = byte_characters();

/// Bytes represented by the characters of the GPT-2 byte level alphabet, indexed by character code point.
const CHARACTER_BYTES: [Option<u8>; 324] = character_bytes();

/// Returns the GPT-2 byte level alphabet (i.e., the `bytes_to_unicode` table of GPT-2). The bytes `0x21..=0x7e`,
/// `0xa1..=0xac`, and `0xae..=0xff` represent the Latin-1 characters with the same code points, and the remaining 68
/// bytes map to the characters from `U+0100` onward in increasing byte order.
const fn byte_characters() -> [char; 256] {
    let mut characters = ['\0'; 256];
    let mut next_code_point = 256u32;
    let mut byte = 0usize;
    while byte < 256 {
        let code_point = if matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            byte as u32
        } else {
            next_code_point += 1;
            next_code_point - 1
        };
        characters[byte] = char::from_u32(code_point).unwrap();
        byte += 1;
    }
    characters
}

/// Returns the inverse of [`BYTE_CHARACTERS`], indexed by character code point.
const fn character_bytes() -> [Option<u8>; 324] {
    let mut bytes = [None; 324];
    let mut byte = 0usize;
    while byte < 256 {
        bytes[BYTE_CHARACTERS[byte] as usize] = Some(byte as u8);
        byte += 1;
    }
    bytes
}

/// Returns the start token requested by the single-sequence template. Paired prompts are outside this API.
fn parse_start_token(
    processor: Option<&Value>,
    added_token_ids: &HashMap<String, TokenId>,
) -> Result<Option<TokenId>, TokenizerError> {
    let Some(processor) = processor.filter(|processor| !processor.is_null()) else {
        return Ok(None);
    };
    let (fields, kind) = component(processor, "post_processor")?;
    match kind {
        "ByteLevel" => Ok(None),
        "TemplateProcessing" => {
            let sequence = json!({"Sequence": {"id": "A", "type_id": 0}});
            let start = json!({"SpecialToken": {"id": "<bos>", "type_id": 0}});
            let single = fields.get("single");
            if single == Some(&json!([sequence])) {
                return Ok(None);
            }
            if single != Some(&json!([start, sequence])) {
                return Err(unsupported_type("post_processor", kind));
            }

            let id = added_token_ids.get("<bos>").ok_or_else(|| TokenizerError::InvalidDefinition {
                message: "the template requires `<bos>` in `added_tokens`".to_string(),
            })?;
            let token = json!({"id": "<bos>", "ids": [id], "tokens": ["<bos>"]});
            if processor["special_tokens"]["<bos>"] != token {
                return Err(TokenizerError::InvalidDefinition {
                    message: "the template and vocabulary disagree on the `<bos>` token".to_string(),
                });
            }
            Ok(Some(*id))
        }
        _ => Err(unsupported_type("post_processor", kind)),
    }
}

/// Returns the byte represented by a fallback token such as `<0xC3>`.
fn fallback_byte(content: &str) -> Option<u8> {
    let digits = content.strip_prefix("<0x")?.strip_suffix('>')?;
    if digits.len() == 2 && digits.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        u8::from_str_radix(digits, 16).ok()
    } else {
        None
    }
}

/// Returns the byte that `character` represents in the GPT-2 byte level alphabet, if any.
fn byte_level_byte(character: char) -> Option<u8> {
    CHARACTER_BYTES.get(character as usize).copied().flatten()
}

/// Returns the fields and the `type` of the component `value` at `path` of a tokenizer definition.
fn component<'o>(value: &'o Value, path: &str) -> Result<(&'o Map<String, Value>, &'o str), TokenizerError> {
    match value {
        Value::Object(fields) => match fields.get("type") {
            Some(Value::String(r#type)) => Ok((fields, r#type)),
            _ => Err(TokenizerError::InvalidDefinition { message: format!("`{path}.type` must be a string") }),
        },
        _ => Err(TokenizerError::InvalidDefinition { message: format!("`{path}` must be an object") }),
    }
}

/// Returns the error for the component at `path`, whose type `type` is not supported.
fn unsupported_type(path: &str, r#type: &str) -> TokenizerError {
    TokenizerError::UnsupportedDefinition { message: format!("`{path}` of type `{type}` is not supported") }
}

/// Validates that the option `key` of `object` equals `expected`.
///
/// # Parameters
///
///   - `object`: Component of a tokenizer definition that holds the option.
///   - `key`: Name of the option.
///   - `expected`: Only supported value of the option.
///   - `default`: Value that the option takes when `object` does not specify it.
///   - `path`: Path of the option in the tokenizer definition, used in the error message.
fn validate_option(
    object: &Map<String, Value>,
    key: &str,
    expected: &Value,
    default: &Value,
    path: &str,
) -> Result<(), TokenizerError> {
    let value = object.get(key).unwrap_or(default);
    if value == expected {
        Ok(())
    } else {
        Err(TokenizerError::UnsupportedDefinition {
            message: format!("`{path}` must be `{expected}` but is `{value}`"),
        })
    }
}

/// Returns the token identifier that `value` holds, or [`None`] if it is not a 32-bit unsigned integer.
fn token_id_from_value(value: &Value) -> Option<TokenId> {
    value.as_u64().and_then(|id| TokenId::try_from(id).ok())
}

/// Parses the `pre_tokenizer` component of a tokenizer definition and returns the patterns of its `Split` steps.
fn parse_pre_tokenizer(pre_tokenizer: &Value) -> Result<Vec<Regex>, TokenizerError> {
    let structure_error = || TokenizerError::UnsupportedDefinition {
        message: "`pre_tokenizer` must be a `ByteLevel` pre-tokenizer or a `Sequence` of `Split` pre-tokenizers \
            followed by one `ByteLevel` pre-tokenizer"
            .to_string(),
    };
    if pre_tokenizer.is_null() {
        return Err(structure_error());
    }
    let steps = match component(pre_tokenizer, "pre_tokenizer")? {
        (fields, "Sequence") => match fields.get("pretokenizers") {
            Some(Value::Array(steps)) if !steps.is_empty() => steps
                .iter()
                .enumerate()
                .map(|(index, step)| (step, format!("pre_tokenizer.pretokenizers[{index}]")))
                .collect::<Vec<_>>(),
            Some(Value::Array(_)) => return Err(structure_error()),
            _ => {
                return Err(TokenizerError::InvalidDefinition {
                    message: "`pre_tokenizer.pretokenizers` must be an array".to_string(),
                });
            }
        },
        _ => vec![(pre_tokenizer, "pre_tokenizer".to_string())],
    };
    let mut split_patterns = Vec::new();
    for (index, (step, path)) in steps.iter().enumerate() {
        let last = index + 1 == steps.len();
        match component(step, path)? {
            (fields, "Split") if !last => {
                let pattern = match fields.get("pattern") {
                    Some(Value::Object(pattern)) => match pattern.get("Regex") {
                        Some(Value::String(pattern)) => pattern,
                        _ => {
                            return Err(TokenizerError::UnsupportedDefinition {
                                message: format!("`{path}.pattern` must be a `Regex` pattern"),
                            });
                        }
                    },
                    _ => {
                        return Err(TokenizerError::InvalidDefinition {
                            message: format!("`{path}.pattern` must be an object"),
                        });
                    }
                };
                let isolated = Value::String("Isolated".to_string());
                validate_option(fields, "behavior", &isolated, &Value::Null, &format!("{path}.behavior"))?;
                validate_option(fields, "invert", &Value::Bool(false), &Value::Bool(false), &format!("{path}.invert"))?;
                split_patterns.push(Regex::new(pattern).map_err(|error| TokenizerError::InvalidDefinition {
                    message: format!("`{path}.pattern` is not a valid regular expression: {error}"),
                })?);
            }
            (fields, "ByteLevel") if last => {
                // The reference implementation enables both options by default.
                for key in ["add_prefix_space", "use_regex"] {
                    validate_option(fields, key, &Value::Bool(false), &Value::Bool(true), &format!("{path}.{key}"))?;
                }
            }
            (_, "Split" | "ByteLevel") => return Err(structure_error()),
            (_, r#type) => return Err(unsupported_type(path, r#type)),
        }
    }
    Ok(split_patterns)
}

/// Parses the `model.vocab` field of a tokenizer definition and returns the identifiers of the model tokens keyed by
/// their strings, together with the vocabulary entries indexed by identifier.
fn parse_vocabulary(
    vocabulary: Option<Value>,
) -> Result<(HashMap<String, TokenId>, HashMap<TokenId, VocabularyEntry>), TokenizerError> {
    let Some(Value::Object(vocabulary)) = vocabulary else {
        return Err(TokenizerError::InvalidDefinition { message: "`model.vocab` must be an object".to_string() });
    };
    let mut ids = HashMap::with_capacity(vocabulary.len());
    let mut entries = HashMap::<TokenId, VocabularyEntry>::with_capacity(vocabulary.len());
    for (token, id) in vocabulary {
        let id = token_id_from_value(&id).ok_or_else(|| TokenizerError::InvalidDefinition {
            message: format!("`model.vocab` maps `{token}` to `{id}`, which is not a 32-bit unsigned integer"),
        })?;
        if let Some(entry) = entries.get(&id) {
            return Err(TokenizerError::InvalidDefinition {
                message: format!("`model.vocab` maps both `{}` and `{token}` to {id}", entry.content),
            });
        }
        entries.insert(id, VocabularyEntry { content: token.clone(), added: false, special: false });
        ids.insert(token, id);
    }
    Ok((ids, entries))
}

/// Parses the `model.merges` field of a tokenizer definition and returns the merges keyed by the pair of token
/// identifiers that they merge.
fn parse_merges(
    merges: Option<&Value>,
    vocabulary: &HashMap<String, TokenId>,
) -> Result<HashMap<(TokenId, TokenId), Merge>, TokenizerError> {
    let Some(Value::Array(merges)) = merges else {
        return Err(TokenizerError::InvalidDefinition { message: "`model.merges` must be an array".to_string() });
    };
    let mut parsed_merges = HashMap::with_capacity(merges.len());
    for (rank, merge) in merges.iter().enumerate() {
        let pair = match merge {
            Value::Array(pair) => match pair.as_slice() {
                [Value::String(left), Value::String(right)] => Some((left.as_str(), right.as_str())),
                _ => None,
            },
            Value::String(pair) => pair.split_once(' ').filter(|(_, right)| !right.contains(' ')),
            _ => None,
        };
        let Some((left, right)) = pair else {
            return Err(TokenizerError::InvalidDefinition {
                message: format!("`model.merges[{rank}]` must be a pair of tokens"),
            });
        };
        let token_id = |token: &str| {
            vocabulary.get(token).copied().ok_or_else(|| TokenizerError::InvalidDefinition {
                message: format!("`model.merges[{rank}]` refers to `{token}`, which is not in `model.vocab`"),
            })
        };
        let pair = (token_id(left)?, token_id(right)?);
        let id = token_id(&format!("{left}{right}"))?;

        // Like the reference implementation, a repeated merge keeps the rank of its last occurrence.
        parsed_merges.insert(pair, Merge { rank, id });
    }
    Ok(parsed_merges)
}

/// Returns a pattern that matches any of `contents` at the leftmost possible position, preferring the longest content
/// among those that match at that position, or [`None`] if `contents` is empty.
fn added_token_pattern(mut contents: Vec<String>) -> Result<Option<Regex>, TokenizerError> {
    if contents.is_empty() {
        return Ok(None);
    }

    // Alternations match their first matching alternative, so listing longer contents first prefers them.
    contents.sort_by_key(|content| Reverse(content.len()));
    let pattern = contents.iter().map(|content| fancy_regex::escape(content)).collect::<Vec<_>>().join("|");
    Regex::new(&pattern).map(Some).map_err(|error| TokenizerError::InvalidDefinition {
        message: format!("the contents of `added_tokens` do not form a valid pattern: {error}"),
    })
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use super::*;

    /// Returns a small synthetic tokenizer definition with byte level BPE, three merges, and three added tokens.
    fn definition() -> Value {
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {
                    "id": 15,
                    "content": "<c>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                },
                {
                    "id": 16,
                    "content": "<c>!",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                },
                {
                    "id": 17,
                    "content": "<b>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": true,
                    "special": false,
                },
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": " ?\\p{L}+|\\s+(?!\\S)|\\s+|[^\\s\\p{L}]+" },
                        "behavior": "Isolated",
                        "invert": false,
                    },
                    { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
                ],
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": false,
                "use_regex": true,
            },
            "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": {
                    "a": 0,
                    "b": 1,
                    "c": 2,
                    "Ġ": 3,
                    "!": 4,
                    "<": 5,
                    ">": 6,
                    "ab": 7,
                    "abc": 8,
                    "Ġab": 9,
                    "Ã": 10,
                    "©": 11,
                    "Ã©": 12,
                    "ca": 13,
                    "€": 14,
                },
                "merges": [["a", "b"], ["Ġ", "ab"], ["ab", "c"], "Ã ©"],
            },
        })
    }

    /// Returns the [`HuggingFaceTokenizer`] of [`definition`] after applying `modify` to that definition.
    fn modified_tokenizer(modify: impl FnOnce(&mut Value)) -> Result<HuggingFaceTokenizer, TokenizerError> {
        let mut definition = definition();
        modify(&mut definition);
        HuggingFaceTokenizer::from_json(&definition.to_string())
    }

    /// Returns a Unicode BPE definition with Gemma's byte fallback and a start token for plain completions.
    fn unicode_definition() -> Value {
        let mut vocabulary = json!({"▁": 256, "a": 257, "▁a": 258, "<bos>": 259, "<unk>": 260});
        for byte in 0..=255u8 {
            vocabulary[format!("<0x{byte:02X}>")] = json!(byte);
        }

        json!({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": {
                "type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false,
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "special_tokens": {"<bos>": {"id": "<bos>", "ids": [259], "tokens": ["<bos>"]}},
            },
            "added_tokens": [{"content": "<bos>", "id": 259, "special": true}],
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]},
            "model": {
                "type": "BPE", "vocab": vocabulary, "merges": [["▁", "a"]],
                "byte_fallback": true, "unk_token": "<unk>", "fuse_unk": true,
            },
        })
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 18);
        assert_eq!(tokenizer.encode("abc", SpecialTokenHandling::Parse), Ok(vec![8]));

        // Missing optional components and options take their defaults.
        let tokenizer = modified_tokenizer(|definition| {
            let definition = definition.as_object_mut().unwrap();
            for key in ["truncation", "padding", "normalizer", "post_processor", "added_tokens"] {
                definition.remove(key);
            }
            let model = definition["model"].as_object_mut().unwrap();
            for key in ["dropout", "unk_token", "continuing_subword_prefix", "fuse_unk", "byte_fallback"] {
                model.remove(key);
            }
        })
        .unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 15);
        assert_eq!(tokenizer.encode("<c>", SpecialTokenHandling::Parse), Ok(vec![5, 2, 6]));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_unsupported_definitions() {
        assert!(matches!(
            modified_tokenizer(|definition| definition["normalizer"] = json!({ "type": "Lowercase" })),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`normalizer` must be `null` but is `{\"type\":\"Lowercase\"}`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["truncation"] = json!({ "max_length": 8 })),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`truncation` must be `null` but is `{\"max_length\":8}`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"] = Value::Null),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer` must be a `ByteLevel` pre-tokenizer or a `Sequence` of `Split` \
                    pre-tokenizers followed by one `ByteLevel` pre-tokenizer",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"][1]["type"] = json!("Split")),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer` must be a `ByteLevel` pre-tokenizer or a `Sequence` of `Split` \
                    pre-tokenizers followed by one `ByteLevel` pre-tokenizer",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"] = json!({ "type": "Whitespace" })),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer` of type `Whitespace` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0] = json!({ "type": "Digits" });
            }),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer.pretokenizers[0]` of type `Digits` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({ "String": " " });
            }),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer.pretokenizers[0].pattern` must be a `Regex` pattern",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed");
            }),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer.pretokenizers[0].behavior` must be `\"Isolated\"` but is `\"Removed\"`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"][0]["invert"] = json!(true)),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer.pretokenizers[0].invert` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][1].as_object_mut().unwrap().remove("use_regex");
            }),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`pre_tokenizer.pretokenizers[1].use_regex` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["post_processor"] = json!({ "type": "TemplateProcessing" })),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`post_processor` of type `TemplateProcessing` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["decoder"] = Value::Null),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`decoder` must be a `ByteLevel` decoder",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["decoder"] = json!({ "type": "WordPiece" })),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`decoder` of type `WordPiece` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["type"] = json!("Unigram")),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`model` of type `Unigram` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["dropout"] = json!(0.1)),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`model.dropout` must be `null` but is `0.1`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["continuing_subword_prefix"] = json!("##")),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`model.continuing_subword_prefix` must be `null` but is `\"##\"`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["byte_fallback"] = json!(true)),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`model.byte_fallback` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][0]["lstrip"] = json!(true)),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`added_tokens[0].lstrip` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][0]["normalized"] = json!(true)),
            Err(TokenizerError::UnsupportedDefinition { message })
                if message == "`added_tokens[0].normalized` must be `false` but is `true`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_invalid_definitions() {
        assert!(matches!(
            HuggingFaceTokenizer::from_json("{"),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "EOF while parsing an object at line 1 column 1",
        ));
        assert!(matches!(
            HuggingFaceTokenizer::from_json("[]"),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "the tokenizer definition must be a JSON object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["decoder"] = json!({})),
            Err(TokenizerError::InvalidDefinition { message }) if message == "`decoder.type` must be a string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"] = json!([])),
            Err(TokenizerError::InvalidDefinition { message }) if message == "`model` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("(");
            }),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`pre_tokenizer.pretokenizers[0].pattern` is not a valid regular expression: Parsing \
                    error at position 1: Opening parenthesis without closing parenthesis",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["ignore_merges"] = json!("yes")),
            Err(TokenizerError::InvalidDefinition { message }) if message == "`model.ignore_merges` must be a boolean",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["vocab"]["d"] = json!(-1)),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`model.vocab` maps `d` to `-1`, which is not a 32-bit unsigned integer",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["vocab"]["d"] = json!(0)),
            Err(TokenizerError::InvalidDefinition { message }) if message == "`model.vocab` maps both `a` and `d` to 0",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"] = json!({})),
            Err(TokenizerError::InvalidDefinition { message }) if message == "`model.merges` must be an array",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!("Ã © ©")),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`model.merges[3]` must be a pair of tokens",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!(["c", "a", "b"])),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`model.merges[3]` must be a pair of tokens",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!(["d", "a"])),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`model.merges[3]` refers to `d`, which is not in `model.vocab`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!(["b", "a"])),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`model.merges[3]` refers to `ba`, which is not in `model.vocab`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"] = json!({})),
            Err(TokenizerError::InvalidDefinition { message }) if message == "`added_tokens` must be an array",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["id"] = json!("16")),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1].id` must be a 32-bit unsigned integer",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["content"] = json!("")),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1].content` must be a non-empty string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["special"] = json!(1)),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1].special` must be a boolean",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][2]["normalized"] = json!("false")),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[2].normalized` must be a boolean",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["id"] = json!(15)),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1]` reuses the identifier 15 of added token `<c>`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["id"] = json!(3)),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1]` reuses the identifier 3 of model token `Ġ`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["content"] = json!("<c>")),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1]` repeats the content `<c>` of an earlier added token",
        ));

        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["content"] = json!("ab")),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "`added_tokens[1]` conflicts with the identifier of model token `ab`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_unicode_errors() {
        let mut definition = unicode_definition();
        definition["model"]["vocab"].as_object_mut().unwrap().remove("<0x01>");
        assert!(matches!(
            HuggingFaceTokenizer::from_definition(definition),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "byte fallback requires an ordinary token for every byte",
        ));

        let mut definition = unicode_definition();
        definition["post_processor"]["special_tokens"]["<bos>"]["ids"] = json!([258]);
        assert!(matches!(
            HuggingFaceTokenizer::from_definition(definition),
            Err(TokenizerError::InvalidDefinition { message })
                if message == "the template and vocabulary disagree on the `<bos>` token",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_overlapping_tokens() {
        // An added token may reuse the identifier of the model token with the same content.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][1]["id"] = json!(7);
            definition["added_tokens"][1]["content"] = json!("ab");
        })
        .unwrap();
        assert_eq!(tokenizer.encode("abc", SpecialTokenHandling::Parse), Ok(vec![7, 2]));
        assert_eq!(tokenizer.decode(&[7, 2], true), Ok("c".to_string()));

        // The direct vocabulary shortcut and the merge heap must both exclude the special identifier.
        assert_eq!(tokenizer.encode("ab", SpecialTokenHandling::Literal), Ok(vec![0, 1]));
        assert_eq!(tokenizer.encode("aba", SpecialTokenHandling::Literal), Ok(vec![0, 1, 0]));

        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][1]["id"] = json!(0);
            definition["added_tokens"][1]["content"] = json!("a");
        })
        .unwrap();
        assert!(matches!(
            tokenizer.encode("a", SpecialTokenHandling::Literal),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x61`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_file() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        std::fs::write(&path, definition().to_string()).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(&path).unwrap();
        assert_eq!(tokenizer.encode(" ab", SpecialTokenHandling::Parse), Ok(vec![9]));
        directory.close().unwrap();

        let error = std::fs::read_to_string(&path).unwrap_err();
        assert!(matches!(
            HuggingFaceTokenizer::from_file(&path),
            Err(TokenizerError::Io { message }) if message == format!("`{}`: {error}", path.display()),
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_prompt() {
        let tokenizer = HuggingFaceTokenizer::from_definition(unicode_definition()).unwrap();
        assert_eq!(tokenizer.encode_prompt(" aé"), Ok(vec![259, 258, 0xc3, 0xa9]));
        assert_eq!(tokenizer.encode(" aé", SpecialTokenHandling::Literal), Ok(vec![258, 0xc3, 0xa9]));
        assert_eq!(tokenizer.encode_prompt("<bos>"), Ok(vec![259, 60, 98, 111, 115, 62]));

        // The template can also refer to an added token absent from the model vocabulary.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][0]["content"] = json!("<bos>");
            definition["post_processor"] = unicode_definition()["post_processor"].take();
            definition["post_processor"]["special_tokens"]["<bos>"]["ids"] = json!([15]);
        })
        .unwrap();
        assert_eq!(tokenizer.encode_prompt("a"), Ok(vec![15, 0]));
    }

    #[test]
    fn test_hugging_face_tokenizer_decoder() {
        let tokenizer = HuggingFaceTokenizer::from_definition(unicode_definition()).unwrap();
        assert_eq!(tokenizer.decoder(false).decode(&[259, 257]), Ok("<bos>a".to_string()));
        assert_eq!(tokenizer.decoder(true).decode(&[259, 257]), Ok("a".to_string()));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.encode("", SpecialTokenHandling::Parse), Ok(vec![]));

        // Added tokens split the text before pretokenization, preferring the longest content at a position.
        assert_eq!(tokenizer.encode("abc<c>! ab<b>é", SpecialTokenHandling::Parse), Ok(vec![8, 16, 9, 17, 12]));
        assert_eq!(tokenizer.encode("<c><c>", SpecialTokenHandling::Parse), Ok(vec![15, 15]));

        // Pieces in the vocabulary map directly to their tokens, and the others are merged by rank.
        assert_eq!(tokenizer.encode("ca", SpecialTokenHandling::Parse), Ok(vec![13]));
        assert_eq!(tokenizer.encode(" abc", SpecialTokenHandling::Parse), Ok(vec![9, 2]));
        assert_eq!(tokenizer.encode("ab  !", SpecialTokenHandling::Parse), Ok(vec![7, 3, 3, 4]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_normalized_added_tokens() {
        let tokenizer =
            modified_tokenizer(|definition| definition["added_tokens"][2]["content"] = json!("<c>!a")).unwrap();

        // A longer normalized token cannot cross a match from the first pass.
        assert_eq!(tokenizer.encode("<c>!a", SpecialTokenHandling::Parse), Ok(vec![16, 0]));
        assert_eq!(tokenizer.encode("<c>!a", SpecialTokenHandling::Literal), Ok(vec![17]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_literal_special_tokens() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();

        // Special token contents are tokenized as text, while added tokens that are not special are still matched.
        assert_eq!(
            tokenizer.encode("abc<c>! ab<b>é", SpecialTokenHandling::Literal),
            Ok(vec![8, 5, 2, 6, 4, 9, 17, 12]),
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_without_ignoring_merges() {
        let tokenizer = modified_tokenizer(|definition| definition["model"]["ignore_merges"] = json!(false)).unwrap();
        assert_eq!(tokenizer.encode("ca abc", SpecialTokenHandling::Parse), Ok(vec![2, 0, 9, 2]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_byte_level_pre_tokenizer() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"] = definition["pre_tokenizer"]["pretokenizers"][1].clone();
        })
        .unwrap();
        assert_eq!(tokenizer.encode("ab ab", SpecialTokenHandling::Parse), Ok(vec![7, 9]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_errors() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert!(matches!(
            tokenizer.encode("abx", SpecialTokenHandling::Parse),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x78`",
        ));

        // Patterns that backtrack excessively fail instead of running for an unbounded amount of time.
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("(?:a(?=a)|a)*c");
        })
        .unwrap();
        assert!(matches!(
            tokenizer.encode(&"a".repeat(64), SpecialTokenHandling::Parse),
            Err(TokenizerError::Encoding { message })
                if message == "the `Split` pre-tokenizer pattern failed: Error executing regex: Max limit for \
                    backtracking count exceeded",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_decode() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.decode(&[], false), Ok(String::new()));
        assert_eq!(tokenizer.decode(&[8, 16, 9, 17, 12], false), Ok("abc<c>! ab<b>é".to_string()));
        assert_eq!(tokenizer.decode(&[8, 16, 9, 17, 12], true), Ok("abc ab<b>é".to_string()));

        // Multibyte characters may span tokens, and invalid UTF-8 becomes replacement characters.
        assert_eq!(tokenizer.decode(&[10, 11], false), Ok("é".to_string()));
        assert_eq!(tokenizer.decode(&[10, 15, 11], false), Ok("\u{fffd}<c>\u{fffd}".to_string()));

        // Tokens with characters outside the byte level alphabet contribute their UTF-8 bytes.
        assert_eq!(tokenizer.decode(&[14], false), Ok("€".to_string()));

        assert!(matches!(
            tokenizer.decode(&[0, 18], false),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 18",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_decode_added_byte_tokens() {
        // Adding a token to the matcher does not change how its existing model identifier decodes.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][2] = json!({"id": 3, "content": "Ġ", "special": false});
        })
        .unwrap();
        assert_eq!(tokenizer.decode(&[3, 0], false), Ok(" a".to_string()));
    }

    #[test]
    fn test_hugging_face_tokenizer_vocabulary_size() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 18);
    }

    #[test]
    fn test_hugging_face_tokenizer_vocabulary_size_sparse() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["model"]["vocab"]["d"] = json!(u32::MAX - 2);
            definition["added_tokens"][2]["id"] = json!(u32::MAX - 1);
        })
        .unwrap();
        assert_eq!(tokenizer.vocabulary_size(), u32::MAX as usize);
        assert_eq!(tokenizer.token(u32::MAX - 2), Some("d"));
        assert_eq!(tokenizer.token(u32::MAX - 1), Some("<b>"));
        assert_eq!(tokenizer.token(17), None);
    }

    #[test]
    fn test_hugging_face_tokenizer_token_id() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.token_id("Ġab"), Some(9));
        assert_eq!(tokenizer.token_id("<c>"), Some(15));
        assert_eq!(tokenizer.token_id("<b>"), Some(17));
        assert_eq!(tokenizer.token_id(" ab"), None);
    }

    #[test]
    fn test_hugging_face_tokenizer_token() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.token(9), Some("Ġab"));
        assert_eq!(tokenizer.token(16), Some("<c>!"));
        assert_eq!(tokenizer.token(18), None);
    }

    #[test]
    fn test_hugging_face_tokenizer_is_special() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert!(!tokenizer.is_special(0));
        assert!(tokenizer.is_special(15));
        assert!(!tokenizer.is_special(17));
        assert!(!tokenizer.is_special(18));
    }

    #[test]
    #[ignore = "requires the Inkling 2 release directory in `RYFT_MODELS_INKLING_2_RELEASE_DIRECTORY`"]
    fn test_hugging_face_tokenizer_inkling_2_release_parity() {
        let directory = std::env::var("RYFT_MODELS_INKLING_2_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 200_058);

        // Reference IDs from Hugging Face tokenizers for Inkling 2 Mini at revision
        // ed40e7da625f594fc9c4990f5f66be24873c22d7. Both modes agree for ordinary text.
        let cases: &[(&str, &[TokenId])] = &[
            ("", &[]),
            ("Hello, world!", &[32269, 11, 150770, 0]),
            (" leading and trailing spaces  ", &[154384, 149880, 162610, 279, 156465, 149859]),
            (
                "The quick brown fox jumps over the lazy dog's back; it's 12345 o'clock.",
                &[
                    371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 6, 82, 150387, 26,
                    149921, 6, 82, 220, 70904, 68358, 149896, 6, 4435, 13,
                ],
            ),
            (
                "def f(x):\n    return x ** 2  # squares\n\n\nprint(f(3.14159))\n",
                &[
                    1719, 149983, 7, 87, 8, 25, 198, 149862, 150583, 149924, 197033, 220, 17, 220, 196994, 165839,
                    68019, 1160, 7, 69, 7, 18, 13, 73388, 69022, 8, 8, 198,
                ],
            ),
            (
                "Tabs\tand\r\nCRLF line endings\r\n\r\n",
                &[51, 31029, 197, 276, 68247, 145969, 146283, 150264, 150255, 68607, 70392],
            ),
            (
                "naïve café déjà vu — “quoted” … ellipsis",
                &[1364, 5169, 290, 162389, 154919, 152684, 150220, 150060, 32112, 3791, 23068, 151105, 157916, 107201],
            ),
            (
                "日本語のテキストと中文文本、한국어 텍스트",
                &[
                    90626, 22912, 6084, 2804, 2064, 3527, 3529, 6080, 114903, 18004, 18035, 6433, 91422, 27040, 220,
                    27239, 86274,
                ],
            ),
            (
                "emoji 🙂🚀👩\u{200d}💻 and symbols ±×÷≈∞",
                &[40688, 220, 104523, 108185, 74269, 70363, 111037, 149880, 165269, 154811, 5209, 5177, 26276, 25183],
            ),
            (
                "MixedCASEWords HTTPServer camelCaseIdentifier snake_case_identifier",
                &[33110, 302, 147125, 103634, 198447, 52861, 220, 39907, 4474, 88051, 189771, 62, 1413, 62, 86530],
            ),
            (
                "1234567890 3.14 1e-5 0xDEADBEEF 1,000,000",
                &[
                    70904, 81554, 91927, 15, 220, 18, 13, 68084, 220, 16, 68, 12, 20, 220, 15, 87, 145890, 145903,
                    146053, 146221, 220, 16, 11, 68128, 11, 68128,
                ],
            ),
            (
                "I'm you're we've they'll it'd DON'T",
                &[40, 6, 76, 149941, 6, 261, 149961, 6, 290, 150051, 6, 359, 149921, 6, 67, 199445, 6, 51],
            ),
            ("    \n\n   \t  \n", &[149860, 68014, 149862, 197, 149865]),
            (
                "https://example.com/path?query=1&other=two#fragment",
                &[68713, 25, 145055, 1805, 13, 376, 14, 1448, 30, 35790, 28, 16, 5, 995, 28, 1286, 2, 34694],
            ),
            (
                "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":3}}",
                &[
                    90, 1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1, 70747, 1, 25, 90, 1, 2958, 1, 25, 1, 3967, 1, 11,
                    1, 70095, 1, 25, 18, 92, 92,
                ],
            ),
            (
                concat!(
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa aba",
                    "babababababababababababababababababababababababababababababababababababababab"
                ),
                &[
                    3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642,
                    3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642,
                    3642, 3642, 3642, 150189, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332,
                    332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332,
                    332, 332, 332, 332, 332,
                ],
            ),
            (
                "Ünïcödé ŠŤŘÍŇĞ Ελληνικά кириллица עברית العربية",
                &[
                    5214, 77, 138472, 5176, 68096, 152229, 5287, 5337, 5199, 5321, 5280, 151001, 110549, 5367, 82530,
                    156695, 118272, 111450, 152194, 117966, 168984,
                ],
            ),
        ];
        for &(text, ids) in cases {
            assert_eq!(tokenizer.encode(text, SpecialTokenHandling::Parse), Ok(ids.to_vec()), "{text:?}");
            assert_eq!(tokenizer.encode(text, SpecialTokenHandling::Literal), Ok(ids.to_vec()), "{text:?}");
            assert_eq!(tokenizer.decode(ids, false), Ok(text.to_string()), "{text:?}");
        }

        let text = "<|end_message|> looks like a special token <|unused_200054|>";
        let parsed = [200010, 155974, 150183, 149878, 151035, 152996, 220, 200054];
        let literal = [
            27, 91, 406, 62, 65752, 91, 29, 155974, 150183, 149878, 151035, 152996, 196982, 91, 130041, 62, 68058,
            99363, 91, 29,
        ];
        assert_eq!(tokenizer.encode(text, SpecialTokenHandling::Parse), Ok(parsed.to_vec()));
        assert_eq!(tokenizer.encode(text, SpecialTokenHandling::Literal), Ok(literal.to_vec()));
        assert_eq!(tokenizer.decode(&parsed, false), Ok(text.to_string()));
    }

    #[test]
    #[ignore = "requires the Gemma 4 31B-IT release directory in `RYFT_MODELS_GEMMA_4_RELEASE_DIRECTORY`"]
    fn test_hugging_face_tokenizer_gemma_4_release_parity() {
        // Reference IDs use Hugging Face tokenizers 0.22.2 and google/gemma-4-31B-it at revision
        // 439edf5652646a0d1bd8b46bfdc1d3645761a445, with add_special_tokens=False.
        let directory = std::env::var("RYFT_MODELS_GEMMA_4_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 262_144);
        let prompt = "<bos><|turn>user\nHello, world!<turn|>\n<|turn>model\n";
        let tokens = [2, 105, 2364, 107, 9259, 236764, 1902, 236888, 106, 107, 105, 4368, 107];
        assert_eq!(tokenizer.encode(prompt, SpecialTokenHandling::Parse), Ok(tokens.to_vec()));
        assert_eq!(tokenizer.decode(&tokens, false), Ok(prompt.to_string()));
        assert_eq!(tokenizer.decode(&tokens, true), Ok("user\nHello, world!\nmodel\n".to_string()));
        assert_eq!(
            tokenizer.encode_prompt(prompt),
            Ok(vec![
                236820, 46757, 1798, 236909, 887, 236813, 2364, 107, 9259, 236764, 1902, 200322, 887, 111038, 107,
                236820, 236909, 887, 236813, 4368, 107,
            ]),
        );

        // The literal space and the space marker normalize to the same string.
        let tokens = [9952, 139, 8472, 1492, 255968, 107];
        assert_eq!(tokenizer.encode_prompt(" spaces   here▁now\t\n"), Ok(tokens.to_vec()));
        assert_eq!(tokenizer.decode(&tokens, false), Ok(" spaces   here now\t\n".to_string()));

        // U+10FFFF is absent from the vocabulary and expands to four fallback tokens.
        let tokens = [144626, 155818, 33443, 482, 381, 429, 429];
        let text = "你好 👋 café\u{10ffff}";
        assert_eq!(tokenizer.encode_prompt(text), Ok(tokens.to_vec()));
        assert_eq!(tokenizer.decode(&tokens, false), Ok(text.to_string()));
    }

    #[test]
    fn test_token_decoder_decode() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(true);
        assert_eq!(decoder.decode(&[0, 10]), Ok("a".to_string()));
        assert!(matches!(
            decoder.decode(&[1, 18]),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 18",
        ));
        assert_eq!(decoder.decode(&[15, 11, 2]), Ok("éc".to_string()));

        // The fallback decoder defers even a complete character until it knows the whole run is valid.
        let tokenizer = HuggingFaceTokenizer::from_definition(unicode_definition()).unwrap();
        let mut decoder = tokenizer.decoder(false);
        assert_eq!(decoder.decode(&[0xc3]), Ok(String::new()));
        assert_eq!(decoder.decode(&[0xa9]), Ok(String::new()));
        assert_eq!(decoder.decode(&[256]), Ok("é ".to_string()));
        assert_eq!(decoder.decode(&[0xc3, 0xa9, 0xff, 256]), Ok("��� ".to_string()));
    }

    #[test]
    fn test_token_decoder_finish() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(false);
        assert_eq!(decoder.decode(&[10]), Ok(String::new()));
        assert_eq!(decoder.finish(), "�");

        let tokenizer = HuggingFaceTokenizer::from_definition(unicode_definition()).unwrap();
        let mut decoder = tokenizer.decoder(false);
        assert_eq!(decoder.decode(&[0xc3, 0xa9]), Ok(String::new()));
        assert_eq!(decoder.finish(), "é");
    }
}
