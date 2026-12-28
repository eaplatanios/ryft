//! Encode and decode text with the vocabulary and splitting pattern that [`TekkenTokenizer`] reads from `tekken.json`.

use std::collections::HashMap;
use std::fs::read_to_string;
use std::path::Path;
use std::str::from_utf8;

use serde_json::{Value, from_str};

use crate::tokenizers::byte_pair_encoding::{
    LiteralTokenMatcher, Merge, OriginCursor, PendingBytes, SplitPattern, TokenOrigins, align_text, align_tokens,
    apply_merges,
};
use crate::tokenizers::{
    Bytes, PendingTextEncoder, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
};
use crate::{AlignmentBuilder, Processed, StreamingProcessor};

// TODO(eaplatanios): Review this module.

/// [`Tokenizer`] for byte pair encoding (BPE) with a Tekken vocabulary of ranked byte strings.
///
/// The first `config.default_num_special_tokens` identifiers belong to special tokens. An ordinary token of rank `r`
/// has identifier `r` plus the number of special tokens. The first 256 ranks are the single bytes in increasing order.
/// Like `mistral-common`, the tokenizer keeps only the tokens that fit in `config.default_vocab_size` and names each
/// unlisted special token `<SPECIAL_n>` after its identifier `n`. Generating these names costs memory even for a small
/// file, so Ryft limits the number of special tokens to 65,536.
///
/// [`Tokenizer::encode`] splits text with the regular expression `config.pattern` and drops text outside its
/// matches, as tiktoken does. A piece that is an ordinary token becomes that token. The bytes of any other piece are
/// merged by repeatedly joining the adjacent pair whose concatenation is the ordinary token with the lowest rank,
/// preferring the leftmost pair on ties. [`SpecialTokenEncoding::Parse`] first maps occurrences of special token
/// strings to their identifiers, preferring the longest string at a position. `mistral-common` always encodes text as
/// [`SpecialTokenEncoding::Literal`] does.
///
/// [`Tokenizer::encoder`] holds back text that can still become a special token or that the pattern can still split
/// differently. It holds back all ordinary text up to the next special token if the pattern depends on the text before
/// its matches (e.g., through a look-behind) or has a construct that Ryft cannot analyze (e.g., a backreference). Every
/// chunk goes over the text that is held back again, so prefer larger chunks for such a pattern.
///
/// Decoding replaces invalid UTF-8 as in [`String::from_utf8_lossy`]. Like `mistral-common`, it decodes each run of
/// ordinary tokens between special tokens on its own, even when it skips those special tokens. Use
/// [`Tokenizer::decoder`] to decode text as tokens arrive.
///
/// [`Tokenizer::token_bytes`] returns the original bytes of an ordinary token, even when [`Tokenizer::token`] returns
/// [`None`] because those bytes are invalid UTF-8. If an ordinary token has the same bytes as a special token's string,
/// [`Tokenizer::token_ids_for_bytes`] returns both identifiers and [`Tokenizer::token_id`] prefers the special token.
#[derive(Clone, Debug)]
pub struct TekkenTokenizer {
    /// Regular expression that splits text into the pieces that are merged independently.
    pattern: SplitPattern,

    /// Strings of the special tokens, indexed by identifier.
    special_tokens: Vec<String>,

    /// Identifiers of the special tokens, keyed by their strings.
    special_token_ids: HashMap<String, TokenId>,

    /// Matcher for the special token strings in [`SpecialTokenEncoding::Parse`], or [`None`] if there are none.
    special_token_matcher: Option<LiteralTokenMatcher>,

    /// Bytes of the ordinary tokens, indexed by rank.
    tokens: Vec<Vec<u8>>,

    /// Identifiers of the ordinary tokens, keyed by their bytes.
    token_ids: HashMap<Vec<u8>, TokenId>,

    /// BPE merges keyed by the pair of token identifiers that they merge. Every split of an ordinary token into two
    /// ordinary tokens is a merge with the rank of the joined token.
    merges: HashMap<(TokenId, TokenId), Merge>,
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

        let mut special_token_ids = HashMap::with_capacity(special_token_count);
        for (id, token) in special_tokens.iter().enumerate() {
            if let Some(earlier_id) = special_token_ids.insert(token.clone(), id) {
                return Err(TokenizerError::Serialization {
                    message: format!("special tokens `{earlier_id}` and `{id}` share the string `{token}`"),
                });
            }
        }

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

        let mut tokens = Vec::with_capacity(ordinary_token_count);
        let mut token_ids = HashMap::with_capacity(ordinary_token_count);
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
            if rank < BYTE_TOKEN_COUNT && bytes != [rank as u8] {
                return Err(TokenizerError::Serialization {
                    message: format!("`vocab[{rank}]` must be the single byte `{rank:#04x}`"),
                });
            }

            if let Some(earlier_id) = token_ids.insert(bytes.clone(), special_token_count + rank) {
                return Err(TokenizerError::Serialization {
                    message: format!(
                        "`vocab[{rank}]` repeats the bytes of `vocab[{}]`",
                        earlier_id - special_token_count,
                    ),
                });
            }
            tokens.push(bytes);
        }

        let mut merges = HashMap::new();
        for (rank, bytes) in tokens.iter().enumerate().skip(BYTE_TOKEN_COUNT) {
            for split in 1..bytes.len() {
                if let (Some(&left), Some(&right)) = (token_ids.get(&bytes[..split]), token_ids.get(&bytes[split..])) {
                    merges.insert((left, right), Merge::new(rank, special_token_count + rank));
                }
            }
        }

        Ok(Self {
            pattern,
            special_token_matcher: LiteralTokenMatcher::new(&special_tokens, "special_tokens")?,
            special_tokens,
            special_token_ids,
            tokens,
            token_ids,
            merges,
        })
    }

    /// Encodes `text` and returns the tokens with the number of bytes that they encode. If `finish` is `true`, no more
    /// text follows, and the tokens encode the entire text. Otherwise, they encode the part whose tokens later text
    /// cannot change. If `origins` is present, this function also appends the origin of each token to `origins`.
    fn encode_text(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
        finish: bool,
        mut origins: Option<&mut TokenOrigins>,
    ) -> Result<(Vec<TokenId>, usize), TokenizerError> {
        let (matches, end) = match &self.special_token_matcher {
            Some(matcher) if special_tokens == SpecialTokenEncoding::Parse => matcher.find_matches(text, finish),
            _ => (Vec::new(), text.len()),
        };

        let mut tokens = Vec::new();
        let mut start = 0;
        for found in matches {
            self.encode_segment(&text[start..found.start], start, true, &mut tokens, origins.as_deref_mut())?;

            tokens.push(self.special_token_ids[&text[found.clone()]]);
            start = found.end;
            if let Some(origins) = origins.as_deref_mut() {
                origins.push(found);
            }
        }

        let encoded_length = self.encode_segment(&text[start..end], start, finish, &mut tokens, origins)?;

        Ok((tokens, start + encoded_length))
    }

    /// Appends the ordinary tokens of `segment`, a span of text that contains no parsed special tokens, to `tokens` and
    /// returns the number of bytes that they encode. If `finish` is `false`, later text can continue the segment, as in
    /// [`Self::encode_text`]. If `origins` is present, this function also appends the origin of each token to
    /// `origins`. The segment starts at byte `offset` of the original text.
    fn encode_segment(
        &self,
        segment: &str,
        offset: usize,
        finish: bool,
        tokens: &mut Vec<TokenId>,
        mut origins: Option<&mut TokenOrigins>,
    ) -> Result<usize, TokenizerError> {
        let special_token_count = self.special_tokens.len();
        let (matches, end) = self.pattern.find_matches(segment, finish).map_err(|error| TokenizerError::Encoding {
            message: format!("the `config.pattern` regular expression failed: {error}"),
        })?;
        for found in matches {
            let piece = &segment[found.clone()];

            // An empty match has no bytes to merge.
            if piece.is_empty() {
                continue;
            }

            let start = tokens.len();
            if let Some(&id) = self.token_ids.get(piece.as_bytes()) {
                tokens.push(id);
            } else {
                let symbols = piece.bytes().map(|byte| special_token_count + TokenId::from(byte)).collect();
                apply_merges(&self.merges, symbols, tokens);
            }

            if let Some(origins) = origins.as_deref_mut() {
                let spellings = tokens[start..].iter().map(|id| self.tokens[id - special_token_count].as_slice());
                let mut cursor = OriginCursor::new(piece, offset + found.start, spellings, origins);
                for (position, byte) in piece.bytes().enumerate() {
                    cursor.advance(&[byte], position..position + 1)?;
                }

                cursor.finish()?;
            }
        }

        Ok(end)
    }
}

impl Tokenizer for TekkenTokenizer {
    fn vocabulary_size(&self) -> usize {
        self.special_tokens.len() + self.tokens.len()
    }

    fn token_id(&self, token: &str) -> Option<TokenId> {
        self.special_token_ids.get(token).or_else(|| self.token_ids.get(token.as_bytes())).copied()
    }

    fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
        let special = from_utf8(bytes).ok().and_then(|token| self.special_token_ids.get(token));
        special.into_iter().chain(self.token_ids.get(bytes)).copied()
    }

    fn token(&self, id: TokenId) -> Option<&str> {
        match self.special_tokens.get(id) {
            Some(token) => Some(token),
            None => from_utf8(self.tokens.get(id - self.special_tokens.len())?).ok(),
        }
    }

    fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        match self.special_tokens.get(id) {
            Some(token) => Some(token.as_bytes()),
            None => self.tokens.get(id - self.special_tokens.len()).map(Vec::as_slice),
        }
    }

    fn encode(&self, text: &str, special_tokens: SpecialTokenEncoding) -> Result<Vec<TokenId>, TokenizerError> {
        Ok(self.encode_text(text, special_tokens, true, None)?.0)
    }

    fn encode_with_alignment(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Result<Processed<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
        let mut origins = Vec::new();
        let (tokens, _) = self.encode_text(text, special_tokens, true, Some(&mut origins))?;
        Ok(align_tokens(text, tokens, origins))
    }

    fn encoder(
        &self,
        special_tokens: SpecialTokenEncoding,
    ) -> impl StreamingProcessor<str, Output = Vec<TokenId>, Error = TokenizerError> {
        PendingTextEncoder::new(move |text, finish| self.encode_text(text, special_tokens, finish, None))
    }

    fn decode(&self, tokens: &[TokenId], special_tokens: SpecialTokenDecoding) -> Result<String, TokenizerError> {
        TekkenTokenDecoder::new(self, special_tokens).decode_chunk(tokens, true, None)
    }

    fn decode_with_alignment(
        &self,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Result<Processed<Tokens, Bytes, String>, TokenizerError> {
        let mut builder = AlignmentBuilder::new();
        let mut decoder = TekkenTokenDecoder::new(self, special_tokens);
        let text = decoder.decode_chunk(tokens, true, Some(&mut builder))?;
        Ok(align_text(tokens.len(), text, builder))
    }

    fn decoder(
        &self,
        special_tokens: SpecialTokenDecoding,
    ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> {
        TekkenTokenDecoder::new(self, special_tokens)
    }
}

/// [`StreamingProcessor`] that decodes the tokens of a [`TekkenTokenizer`].
///
/// The decoder holds back an incomplete UTF-8 character at the end of a chunk until later tokens complete it. A special
/// token ends the run of ordinary tokens, so a character that is still incomplete before it decodes to replacement
/// characters.
struct TekkenTokenDecoder<'o> {
    /// Vocabulary of the decoded tokens.
    tokenizer: &'o TekkenTokenizer,

    /// Whether special tokens contribute their strings to the decoded text.
    special_tokens: SpecialTokenDecoding,

    /// Pending bytes of an incomplete UTF-8 character at the end of the current run of ordinary tokens.
    pending: PendingBytes,
}

impl<'o> TekkenTokenDecoder<'o> {
    /// Creates a [`TekkenTokenDecoder`] for a new stream.
    fn new(tokenizer: &'o TekkenTokenizer, special_tokens: SpecialTokenDecoding) -> Self {
        Self { tokenizer, special_tokens, pending: PendingBytes::default() }
    }

    /// Consumes the next chunk of `tokens` and returns the text determined so far. If `finish` is `true`, this is the
    /// last chunk, and no bytes stay pending. If `alignment` is present, this function also adds the origins of the
    /// returned text to it, unless it fails.
    fn decode_chunk(
        &mut self,
        tokens: &[TokenId],
        finish: bool,
        mut alignment: Option<&mut AlignmentBuilder>,
    ) -> Result<String, TokenizerError> {
        let vocabulary_size = self.tokenizer.vocabulary_size();
        if let Some(id) = tokens.iter().find(|&&id| id >= vocabulary_size) {
            return Err(TokenizerError::Decoding { message: format!("unknown token identifier {id}") });
        }

        let special_token_count = self.tokenizer.special_tokens.len();
        let mut text = String::new();
        for &id in tokens {
            match self.tokenizer.special_tokens.get(id) {
                Some(token) => {
                    // A special token ends the run of ordinary tokens, so an incomplete character before it is invalid.
                    self.pending.decode_utf8(true, &mut text, alignment.as_deref_mut());
                    let token = if self.special_tokens == SpecialTokenDecoding::Keep { token } else { "" };
                    text.push_str(token);
                    self.pending.add_text_token(token, alignment.as_deref_mut());
                }
                None => {
                    self.pending.bytes.extend_from_slice(&self.tokenizer.tokens[id - special_token_count]);
                    self.pending.end_token(alignment.is_some());
                }
            }
        }

        self.pending.decode_utf8(finish, &mut text, alignment);
        Ok(text)
    }
}

impl StreamingProcessor<[TokenId]> for TekkenTokenDecoder<'_> {
    type Output = String;
    type Error = TokenizerError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.decode_chunk(tokens, false, None)
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.decode_chunk(tokens, true, None)
    }
}

/// Largest supported number of special tokens. Loading names every special token that a file declares without
/// listing, so this bound keeps a malformed count from exhausting memory.
const MAXIMUM_SPECIAL_TOKEN_COUNT: usize = 65_536;

/// Number of single byte tokens, which take the first ordinary ranks.
const BYTE_TOKEN_COUNT: usize = 256;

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
    use std::ops::Range;

    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    use crate::Projection;
    use crate::tokenizers::tests::assert_streamed_encoding;

    use super::*;

    /// Splitting pattern of the Mistral 5 release, which needs lookahead to group digits in threes from the right.
    const PATTERN: &str = concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    );

    /// Returns the standard padded base64 encoding of `bytes`.
    fn encode_base64(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut text = String::new();
        for chunk in bytes.chunks(3) {
            let mut value = 0u32;
            for (index, byte) in chunk.iter().enumerate() {
                value |= u32::from(*byte) << (16 - 8 * index);
            }
            for index in 0..4 {
                let sextet = (value >> (18 - 6 * index)) & 63;
                text.push(if index <= chunk.len() { char::from(ALPHABET[sextet as usize]) } else { '=' });
            }
        }
        text
    }

    /// Returns a small synthetic Tekken definition with six special tokens, two of them placeholders, and the 256 byte
    /// tokens followed by eight ordinary tokens, the last of which is beyond the vocabulary size.
    fn definition() -> Value {
        let mut vocabulary = (0..=255u8)
            .map(|byte| json!({"rank": byte, "token_bytes": encode_base64(&[byte]), "token_str": null}))
            .collect::<Vec<_>>();
        for token in ["bc", "ab", " ab", "é", "12", "34", "345", "zz"] {
            let rank = vocabulary.len();
            vocabulary.push(json!({"rank": rank, "token_bytes": encode_base64(token.as_bytes()), "token_str": token}));
        }

        json!({
            "config": {
                "pattern": PATTERN,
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

    /// Returns the tokens of `text` with their origins. Checks that neither recording origins nor encoding a stream
    /// with any chunk length changes the tokens.
    #[allow(clippy::single_range_in_vec_init)]
    fn encode_with_origins(
        tokenizer: &TekkenTokenizer,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Vec<(TokenId, Range<usize>)> {
        let (tokens, alignment) = tokenizer.encode_with_alignment(text, special_tokens).unwrap().into_parts();
        assert_eq!(tokenizer.encode(text, special_tokens), Ok(tokens.clone()));
        assert_streamed_encoding(tokenizer, text, special_tokens);
        let origins = (0..tokens.len()).map(|position| alignment.sources(&[position..position + 1]).unwrap().remove(0));
        tokens.into_iter().zip(origins).collect()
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
            modified_tokenizer(|definition| definition["vocab"][3]["token_bytes"] = json!(encode_base64(&[4]))),
            Err(TokenizerError::Serialization { message }) if message == "`vocab[3]` must be the single byte `0x03`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["vocab"][257]["token_bytes"] = json!(encode_base64(b"bc"))),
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
    fn test_tekken_tokenizer_vocabulary_size() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 269);
    }

    #[test]
    fn test_tekken_tokenizer_token_id() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.token_id("<s>"), Some(1));
        assert_eq!(tokenizer.token_id("<SPECIAL_4>"), Some(4));
        assert_eq!(tokenizer.token_id("ab"), Some(263));
        assert_eq!(tokenizer.token_id("é"), Some(265));
        assert_eq!(tokenizer.token_id("zz"), None);
    }

    #[test]
    fn test_tekken_tokenizer_token_ids_for_bytes() {
        let tokenizer =
            modified_tokenizer(|definition| definition["special_tokens"][1]["token_str"] = json!("ab")).unwrap();
        assert_eq!(tokenizer.token_ids_for_bytes(&[0xc3]).collect::<Vec<_>>(), vec![201]);
        assert_eq!(tokenizer.token_ids_for_bytes(b"zz").next(), None);

        // String lookup prefers the special token. Both identifiers have the same bytes.
        let mut ids = tokenizer.token_ids_for_bytes(b"ab").collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 263]);
        assert_eq!(tokenizer.token_id("ab"), Some(1));
    }

    #[test]
    fn test_tekken_tokenizer_token() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.token(1), Some("<s>"));
        assert_eq!(tokenizer.token(263), Some("ab"));
        assert_eq!(tokenizer.token(201), None);
        assert_eq!(tokenizer.token(269), None);
    }

    #[test]
    fn test_tekken_tokenizer_token_bytes() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.token_bytes(1), Some(b"<s>".as_slice()));
        assert_eq!(tokenizer.token_bytes(201), Some([0xc3].as_slice()));
        assert_eq!(tokenizer.token_bytes(265), Some("é".as_bytes()));
        assert_eq!(tokenizer.token_bytes(269), None);
    }

    #[test]
    fn test_tekken_tokenizer_encode() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.encode("", SpecialTokenEncoding::Literal), Ok(vec![]));

        // `bc` has a lower rank than `ab`, so it merges first and leaves `a` alone.
        assert_eq!(tokenizer.encode("abc", SpecialTokenEncoding::Literal), Ok(vec![103, 262]));

        // ` ab` merges from ` ` and `ab`, a split derived from the vocabulary, after `ab` forms.
        assert_eq!(tokenizer.encode(" abab", SpecialTokenEncoding::Literal), Ok(vec![264, 263]));

        // A piece that is a vocabulary token maps to it directly, and other characters fall back to their bytes.
        assert_eq!(tokenizer.encode("é", SpecialTokenEncoding::Literal), Ok(vec![265]));
        assert_eq!(tokenizer.encode("è", SpecialTokenEncoding::Literal), Ok(vec![201, 174]));

        // The pattern groups digits in threes from the right and splits runs of spaces before a word.
        assert_eq!(tokenizer.encode("12345", SpecialTokenEncoding::Literal), Ok(vec![266, 268]));
        assert_eq!(tokenizer.encode("a  b", SpecialTokenEncoding::Literal), Ok(vec![103, 38, 38, 104]));
    }

    #[test]
    fn test_tekken_tokenizer_encode_special_tokens() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.encode("<s>a", SpecialTokenEncoding::Parse), Ok(vec![1, 103]));
        assert_eq!(tokenizer.encode("<SPECIAL_5>", SpecialTokenEncoding::Parse), Ok(vec![5]));

        // Literal handling encodes special token strings as ordinary text, which the pattern splits into `<s` and `>a`.
        assert_eq!(tokenizer.encode("<s>a", SpecialTokenEncoding::Literal), Ok(vec![66, 121, 68, 103]));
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
    fn test_tekken_tokenizer_encode_with_alignment() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(encode_with_origins(&tokenizer, "", SpecialTokenEncoding::Literal), vec![]);

        // A direct match covers its entire piece. The boundary between the byte tokens of `è` is inside the character.
        assert_eq!(encode_with_origins(&tokenizer, "é", SpecialTokenEncoding::Literal), vec![(265, 0..2)]);
        assert_eq!(encode_with_origins(&tokenizer, "è", SpecialTokenEncoding::Literal), vec![(201, 0..1), (174, 1..2)]);

        // A merged token covers the bytes of its symbols, and a repeated piece keeps its own position.
        assert_eq!(
            encode_with_origins(&tokenizer, "abc abab abab", SpecialTokenEncoding::Literal),
            vec![(103, 0..1), (262, 1..3), (264, 3..6), (263, 6..8), (264, 8..11), (263, 11..13)],
        );

        // The pattern groups digits in threes from the right and splits runs of spaces before a word.
        assert_eq!(
            encode_with_origins(&tokenizer, "12345", SpecialTokenEncoding::Literal),
            vec![(266, 0..2), (268, 2..5)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "a  b", SpecialTokenEncoding::Literal),
            vec![(103, 0..1), (38, 1..2), (38, 2..3), (104, 3..4)],
        );
    }

    #[test]
    fn test_tekken_tokenizer_encode_with_alignment_special_tokens() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "<s>é<SPECIAL_5>ab</s>", SpecialTokenEncoding::Parse),
            vec![(1, 0..3), (265, 3..5), (5, 5..16), (263, 16..18), (2, 18..22)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "<s>a", SpecialTokenEncoding::Literal),
            vec![(66, 0..1), (121, 1..2), (68, 2..3), (103, 3..4)],
        );
    }

    #[test]
    fn test_tekken_tokenizer_encode_with_alignment_unmatched_text() {
        // The pattern drops the dashes and also has empty matches next to them.
        let tokenizer = modified_tokenizer(|definition| definition["config"]["pattern"] = json!("[a-z]*")).unwrap();
        assert_eq!(encode_with_origins(&tokenizer, "--", SpecialTokenEncoding::Literal), vec![]);
        assert_eq!(
            encode_with_origins(&tokenizer, "--ab-bc-", SpecialTokenEncoding::Literal),
            vec![(263, 2..4), (262, 5..7)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "-<s>-ab", SpecialTokenEncoding::Parse),
            vec![(1, 1..4), (263, 5..7)],
        );
    }

    #[test]
    fn test_tekken_tokenizer_encoder() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);

        // More text can continue a word, complete a special token and change how the pattern groups digits.
        assert_eq!(encoder.process("abc"), Ok(vec![]));
        assert_eq!(encoder.process(" ab<"), Ok(vec![103, 262]));
        assert_eq!(encoder.process("s>12"), Ok(vec![264, 1]));
        assert_eq!(encoder.process("345"), Ok(vec![]));
        assert_eq!(encoder.process(" "), Ok(vec![266, 268]));
        assert_eq!(encoder.finish(""), Ok(vec![38]));

        for text in ["1234567 12a<s>123", "a  b\n\n <s>é[INST", "<s<s></s>  </s"] {
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Parse);
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Literal);
        }

        // The encoder does not hold back text that the pattern drops.
        let tokenizer = modified_tokenizer(|definition| definition["config"]["pattern"] = json!("[ab]+")).unwrap();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Literal);
        assert_eq!(encoder.process("abcc"), Ok(vec![263]));
        assert_eq!(encoder.finish("ab"), Ok(vec![263]));
    }

    #[test]
    fn test_tekken_tokenizer_decode() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.decode(&[], SpecialTokenDecoding::Keep), Ok(String::new()));
        assert_eq!(tokenizer.decode(&[1, 264, 263, 2], SpecialTokenDecoding::Keep), Ok("<s> abab</s>".to_string()));
        assert_eq!(tokenizer.decode(&[1, 264, 263, 2], SpecialTokenDecoding::Skip), Ok(" abab".to_string()));

        let text = "abc abab 12345\n\téè <s>";
        let tokens = tokenizer.encode(text, SpecialTokenEncoding::Literal).unwrap();
        assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(text.to_string()));

        // Characters may span tokens, but a special token ends a run even when skipped, and invalid UTF-8 becomes
        // replacement characters.
        assert_eq!(tokenizer.decode(&[201, 175], SpecialTokenDecoding::Keep), Ok("é".to_string()));
        assert_eq!(tokenizer.decode(&[201, 1, 175], SpecialTokenDecoding::Keep), Ok("\u{fffd}<s>\u{fffd}".to_string()));
        assert_eq!(tokenizer.decode(&[201, 1, 175], SpecialTokenDecoding::Skip), Ok("\u{fffd}\u{fffd}".to_string()));
        assert_eq!(tokenizer.decode(&[261], SpecialTokenDecoding::Keep), Ok("\u{fffd}".to_string()));

        assert!(matches!(
            tokenizer.decode(&[0, 269], SpecialTokenDecoding::Keep),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 269",
        ));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_tekken_tokenizer_decode_with_alignment() {
        // Tokens 201 and 175 are the bytes of `é`. The special token between 201 and 263 ends the first character.
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        let tokens = [201, 175, 201, 1, 263];
        for (special_tokens, text, special_origins) in [
            (SpecialTokenDecoding::Keep, "é\u{fffd}<s>ab", vec![5..8]),
            (SpecialTokenDecoding::Skip, "é\u{fffd}ab", vec![]),
        ] {
            let (decoded, alignment) = tokenizer.decode_with_alignment(&tokens, special_tokens).unwrap().into_parts();
            assert_eq!(decoded, text);
            assert_eq!(alignment.sources(&[0..2]), Ok(vec![0..2]));
            assert_eq!(alignment.sources(&[2..5]), Ok(vec![2..3]));
            assert_eq!(alignment.targets(&[3..4], Projection::Overlapping), Ok(special_origins));
            assert_eq!(alignment.sources(&[text.len() - 2..text.len()]), Ok(vec![4..5]));
            assert_eq!(alignment.target_boundaries(1), Ok(vec![]));
            assert_eq!(alignment.target_boundaries(3), Ok(vec![5]));
        }
    }

    #[test]
    fn test_tekken_tokenizer_decoder() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.decoder(SpecialTokenDecoding::Keep).process(&[1, 263]), Ok("<s>ab".to_string()));
        assert_eq!(tokenizer.decoder(SpecialTokenDecoding::Skip).process(&[1, 263]), Ok("ab".to_string()));
    }

    #[test]
    fn test_tekken_token_decoder_process() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Skip);
        assert_eq!(decoder.process(&[103, 201]), Ok("a".to_string()));
        assert!(matches!(
            decoder.process(&[175, 269]),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 269",
        ));
        assert_eq!(decoder.process(&[175, 263]), Ok("éab".to_string()));

        // A special token emits the pending incomplete character as a replacement character.
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[201]), Ok(String::new()));
        assert_eq!(decoder.process(&[2]), Ok("\u{fffd}</s>".to_string()));
    }

    #[test]
    fn test_tekken_token_decoder_finish() {
        let tokenizer = TekkenTokenizer::from_json(&definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[103, 201]), Ok("a".to_string()));
        assert_eq!(decoder.finish(&[175, 201]), Ok("é\u{fffd}".to_string()));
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
