use std::array::from_fn;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Formatter, Result as FormattingResult};
use std::fs::read_to_string;
use std::iter::once;
use std::ops::Deref;
use std::panic::catch_unwind;
use std::path::Path;
use std::slice::from_ref;
use std::str::from_utf8;
use std::sync::{Arc, Mutex};

use bitcannon::regexes::{CL100K, GPT2, KIMI_K2, O200K, TEKKEN};
use lru::LruCache;
use serde_json::{Map, Value, from_str, json};
use tk_convert::canonicalize_value;
use tokenizers::{EncodeOptions, Token, Tokenizer as Encoder, from_json as load_encoder};

use crate::tokenizers::alignment::{OriginCursor, TokenOrigins, align_text, align_tokens};
use crate::tokenizers::decoding::PendingBytes;
use crate::tokenizers::matching::{LiteralTokenMatcher, SplitPattern, can_split_natively};
use crate::tokenizers::normalization::NormalizedText;
use crate::tokenizers::{
    Bytes, PendingTextEncoder, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
};
use crate::{AlignedOutput, AlignmentBuilder, StreamingProcessor};

/// A Byte Pair Encoding (BPE) [`Tokenizer`] defined by a Hugging Face `tokenizer.json` file.
///
/// The Hugging Face `tokenizers` crate encodes ordinary text. Ryft preserves the identifiers declared in the file,
/// even when they have gaps or exceed the range of `u32`.
///
/// [`Tokenizer::encode`] first matches unnormalized added tokens, then normalized added tokens in the remaining
/// spans. Each pass proceeds from left to right, preferring the longest match at a position. The tokenizer merges the
/// remaining symbols by rank, preferring the leftmost pair on ties. [`SpecialTokenEncoding::Literal`] excludes special
/// tokens from matching, direct vocabulary lookups and merges.
///
/// The file determines how the tokenizer splits text into symbols and decodes the result:
///
///   - `ByteLevel` represents each byte by a character. Optional `Split` steps isolate regular expression matches
///     before `ByteLevel`, which must disable `add_prefix_space` and `use_regex`. A piece in the vocabulary bypasses
///     merging when `ignore_merges` is set. Decoding replaces invalid UTF-8 as in [`String::from_utf8_lossy`]. An
///     optional `NFC` normalizer first composes the characters of each span between added tokens (e.g., `e` and a
///     combining accent become `é`). Decoding returns the composed characters.
///   - Unicode BPE replaces each space with a single character and falls back to the UTF-8 bytes of characters outside
///     the vocabulary. Decoding replaces the marker with a space before `ByteFallback` and `Fuse`, so the marker itself
///     need not round trip. An invalid run of fallback tokens decodes to one `U+FFFD` per byte.
///
/// With Unicode BPE, the tokenizer can encode parts of a segment together as independent pieces. It starts a new piece
/// at a space only when the model's merge rules guarantee that no token can cross that boundary. This lets the encoder
/// reuse pieces across documents. For inputs that repeat entire segments, [`Self::with_segment_cache`] can also reuse
/// the identifiers of those segments.
///
/// [`Tokenizer::encoder`] holds back text that can still become an added token. With `ByteLevel` encoding, it also
/// holds back the last piece. It holds back all ordinary text up to the next added token if there is no `Split` step,
/// if a pattern depends on the text before its matches (e.g., through a look-behind), or if a pattern has a construct
/// that Ryft cannot analyze (e.g., a backreference). With Unicode BPE, it holds back the last characters for as long
/// as merges can join them with the next ones. With an `NFC` normalizer, it also holds back the last character and the
/// combining characters after it, because the next ones can still change them. It holds back more text in the rare case
/// that a piece ends between characters that normalization replaced together. Every chunk goes over the text that is
/// held back again, so prefer larger chunks for a tokenizer that holds back all ordinary text.
///
/// [`Tokenizer::token_bytes`] preserves the UTF-8 spelling of each vocabulary entry, including space markers.
/// The exception is a Unicode BPE fallback token such as `<0xC3>`, which contributes the single byte `0xc3`.
///
/// Encoding does not apply the `TemplateProcessing` post-processor, which can only prepend one special token to
/// sequence `A` and can follow a `ByteLevel` step in a `Sequence`. Insert [`Self::start_token`] before a complete input
/// yourself. Dropout, truncation, padding and context-dependent added tokens are unsupported, and so are added tokens
/// with `normalized: true` in a file with a normalizer. Each ordinary model token must fit in the encoder's limit of
/// 65,535 bytes.
#[derive(Clone)]
pub struct HuggingFaceTokenizer {
    /// Rules for splitting text into initial symbols and decoding the resulting tokens.
    encoding_scheme: EncodingScheme,

    /// Start token of the single-sequence template, or [`None`] if there is none.
    start_token: Option<TokenId>,

    /// One past the largest identifier, or zero for an empty vocabulary.
    vocabulary_size: usize,

    /// Original identifiers of model and added tokens, keyed by spelling.
    vocabulary: HashMap<String, TokenId>,

    /// Vocabulary entries keyed by identifier. Sparse identifiers take space proportional to the number of tokens.
    entries: HashMap<TokenId, VocabularyEntry>,

    /// First pass matcher for added tokens with `normalized: false`, including special tokens.
    unnormalized_matcher: Option<LiteralTokenMatcher>,

    /// First pass matcher for [`SpecialTokenEncoding::Literal`], which excludes special tokens.
    literal_matcher: Option<LiteralTokenMatcher>,

    /// Second pass matcher for added tokens with `normalized: true`.
    normalized_matcher: Option<LiteralTokenMatcher>,

    /// Hugging Face pipeline for the supported tokenization steps.
    encoder: Encoder,

    /// Original identifiers and byte spellings indexed by the dense identifiers that the encoder emits.
    encoder_vocabulary: EncoderVocabulary,

    /// Optional exact text and token identifier cache shared by clones.
    segment_cache: Option<Arc<Mutex<SegmentCache>>>,
}

impl HuggingFaceTokenizer {
    /// Creates a [`HuggingFaceTokenizer`] from the contents of a `tokenizer.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Serialization`] if `json` is malformed or if the encoder cannot represent the
    /// requested configuration.
    ///
    /// The Hugging Face encoder checks some internal table limits with assertions. For example, a model that merges
    /// every possible pair of bytes exceeds its dense merge table. Ryft maps an unwinding panic during construction
    /// to [`TokenizerError::Serialization`]. A build with `panic = "abort"` cannot recover from that assertion.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let mut fields = from_str::<Map<String, Value>>(json)
            .map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;

        // Inspect the original pre-tokenizer before conversion rewrites its patterns. Keep the template separate
        // because conversion discards token spellings and the encoder only accepts `u32` identifiers.
        let processor = fields.remove("post_processor").unwrap_or_default();
        let mut definition = Value::Object(fields);
        let encoding_scheme = EncodingScheme::from_definition(&definition)?;

        // A legacy merge that begins with `#version` would be mistaken for a header.
        if let Some(merges) = definition["model"]["merges"].as_array_mut() {
            for pair in merges {
                if let Some(text) = pair.as_str().filter(|text| text.starts_with("#version")) {
                    *pair = Value::Array(text.split(' ').map(Value::from).collect());
                }
            }
        }

        canonicalize_value(&mut definition)
            .map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;

        Self::from_definition(definition, encoding_scheme, &processor)
    }

    /// Creates a [`HuggingFaceTokenizer`] from the `tokenizer.json` file at `path`.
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

    /// Adapts the canonical vocabulary and the original template, which can contain identifiers larger than `u32`.
    fn from_definition(
        mut definition: Value,
        mut encoding_scheme: EncodingScheme,
        processor: &Value,
    ) -> Result<Self, TokenizerError> {
        let mut vocabulary = HashMap::new();
        let mut entries = HashMap::new();
        let mut unnormalized = Vec::new();
        let mut literal = Vec::new();
        let mut normalized = Vec::new();

        let normalizes_text = match &encoding_scheme {
            EncodingScheme::ByteLevel(byte_level) => byte_level.nfc,
            EncodingScheme::Unicode(_) => true,
        };

        // The converter has checked the added token array and its entries. Match these tokens separately to preserve
        // their original identifiers and exclude special tokens when encoding literal text.
        let added = definition["added_tokens"].take();
        for (index, token) in added.as_array().into_iter().flatten().enumerate() {
            let path = format!("added_tokens[{index}]");
            let id = token_id_from_value(&token["id"]).ok_or_else(|| TokenizerError::Serialization {
                message: format!("`{path}.id` must be a non-negative integer that fits in `usize`"),
            })?;

            let content = token["content"].as_str().filter(|token| !token.is_empty()).ok_or_else(|| {
                TokenizerError::Serialization { message: format!("`{path}.content` must be a non-empty string") }
            })?;

            let special = parse_boolean(token.get("special"), Some(false), &format!("{path}.special"))?;
            let normalize = parse_boolean(token.get("normalized"), Some(!special), &format!("{path}.normalized"))?;

            for key in ["single_word", "lstrip", "rstrip"] {
                validate_boolean(token.get(key), Some(false), false, &format!("{path}.{key}"))?;
            }

            if normalize && (special || normalizes_text) {
                return Err(TokenizerError::Serialization {
                    message: format!("`{path}.normalized` must be `false` but is `true`"),
                });
            }

            if let Some(entry) = entries.insert(id, VocabularyEntry { content: content.to_string(), special }) {
                return Err(TokenizerError::Serialization {
                    message: format!("`{}` reuses the identifier `{}` of added token `{}`", path, id, entry.content),
                });
            }

            if vocabulary.insert(content.to_string(), id).is_some() {
                return Err(TokenizerError::Serialization {
                    message: format!("`{path}` repeats the content `{content}` of an earlier added token"),
                });
            }

            if normalize {
                normalized.push(content);
            } else {
                unnormalized.push(content);
                if !special {
                    literal.push(content);
                }
            }
        }

        let start_token = parse_start_token(processor, &entries)?;

        let (encoder, encoder_vocabulary) = encoding_scheme.build_encoder(definition, &mut vocabulary, &mut entries)?;

        let vocabulary_size = match entries.keys().max() {
            None => 0,
            Some(&id) => id.checked_add(1).ok_or_else(|| TokenizerError::Serialization {
                message: format!("token identifier `{id}` makes the vocabulary size overflow"),
            })?,
        };

        Ok(Self {
            encoding_scheme,
            start_token,
            vocabulary_size,
            vocabulary,
            entries,
            unnormalized_matcher: LiteralTokenMatcher::new(&unnormalized, "added_tokens")?,
            literal_matcher: LiteralTokenMatcher::new(&literal, "added_tokens")?,
            normalized_matcher: LiteralTokenMatcher::new(&normalized, "added_tokens")?,
            encoder,
            encoder_vocabulary,
            segment_cache: None,
        })
    }

    /// Returns this tokenizer with `tokens` as special tokens, as if its file had flagged them as such. Tokens that are
    /// already special stay special. The identifiers of all tokens stay the same.
    ///
    /// Some releases list the markers of their chat format (e.g., `<think>` and `<tool_call>`) as added tokens that are
    /// not special. [`SpecialTokenEncoding::Literal`] recognizes such tokens, so the content of a message could inject
    /// a marker. Flag these markers before passing the tokenizer to a [`Renderer`](crate::Renderer), which requires
    /// that the tokens of its format are special.
    ///
    /// The tokenizer does not treat every added token as special, because some vocabularies also have added tokens for
    /// ordinary text. For example, those of Gemma 3 include runs of newlines and tabs. Literal text must keep these
    /// tokens, and [`SpecialTokenDecoding::Skip`] must not omit them.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use ryft_sequences::{HuggingFaceTokenizer, SpecialTokenEncoding, Tokenizer, TokenizerError};
    /// # fn main() -> Result<(), TokenizerError> {
    /// let tokenizer = HuggingFaceTokenizer::from_json(r#"{
    ///     "added_tokens": [{"id": 3, "content": "<a>", "special": false}],
    ///     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    ///     "decoder": {"type": "ByteLevel"},
    ///     "model": {"type": "BPE", "vocab": {"<": 0, "a": 1, ">": 2}, "merges": []}
    /// }"#)?;
    /// assert_eq!(tokenizer.encode("<a>", SpecialTokenEncoding::Literal)?, &[3]);
    ///
    /// let tokenizer = tokenizer.with_special_tokens(&["<a>"])?;
    /// assert_eq!(tokenizer.encode("<a>", SpecialTokenEncoding::Literal)?, &[0, 1, 2]);
    /// assert_eq!(tokenizer.encode("<a>", SpecialTokenEncoding::Parse)?, &[3]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::InvalidSpecialToken`] if the vocabulary lacks one of `tokens` or if the BPE model of
    /// the file also has it. Ordinary text could still produce a token of the model, so it must be flagged in the file.
    pub fn with_special_tokens(mut self, tokens: &[&str]) -> Result<Self, TokenizerError> {
        for &token in tokens {
            let error = |message: &str| TokenizerError::InvalidSpecialToken {
                token: token.to_string(),
                message: message.to_string(),
            };

            let id = self.vocabulary.get(token).ok_or_else(|| error("the vocabulary does not contain it"))?;

            // The encoder also has placeholders for the bytes that the model lacks, which have no original identifier.
            let index = self.encoder.token_to_id(token);
            if index.is_some_and(|index| (index as usize) < self.encoder_vocabulary.ids.len()) {
                return Err(error("the BPE model contains it"));
            }

            self.entries.get_mut(id).unwrap().special = true;
        }

        // Like the special tokens of a file, the new ones match in the first pass and only in parsed text.
        let other_contents = |matcher: &Option<LiteralTokenMatcher>| {
            let contents = matcher.iter().flat_map(LiteralTokenMatcher::contents);
            contents.filter(|content| !tokens.contains(&content.as_str())).cloned().collect::<Vec<_>>()
        };

        let mut unnormalized = other_contents(&self.unnormalized_matcher);
        unnormalized.extend(tokens.iter().map(|token| token.to_string()));

        self.unnormalized_matcher = LiteralTokenMatcher::new(&unnormalized, "added_tokens")?;
        self.literal_matcher = LiteralTokenMatcher::new(&other_contents(&self.literal_matcher), "added_tokens")?;
        self.normalized_matcher = LiteralTokenMatcher::new(&other_contents(&self.normalized_matcher), "added_tokens")?;

        Ok(self)
    }

    /// Returns this tokenizer with a new cache for repeated segments of text. The cache is disabled by default.
    /// Set `maximum_bytes` to zero to disable it again.
    ///
    /// Added tokens separate the input into segments of ordinary text. If none match, the whole input is one
    /// segment. The cache stores completed segments of at least 256 bytes and their token identifiers. A stream
    /// can reuse a segment once an added token or the end of the stream closes it. The cache skips entries larger than
    /// `maximum_bytes` and evicts the least recently used entries to keep the total size of the text and identifiers
    /// within this limit. The limit excludes bookkeeping and the underlying encoder's own caches.
    ///
    /// Clones share the cache. Enabling it retains input text until eviction or until the last clone drops the cache.
    /// Leave it disabled for sensitive inputs or when processing documents only once.
    #[must_use]
    #[inline]
    pub fn with_segment_cache(mut self, maximum_bytes: usize) -> Self {
        self.segment_cache = (maximum_bytes > 0).then(|| Arc::new(Mutex::new(SegmentCache::new(maximum_bytes))));
        self
    }

    /// Returns the special token that the `TemplateProcessing` post-processor of the tokenizer prepends to a complete
    /// input, such as a standalone prompt, or [`None`] if it prepends none. [`Tokenizer::encode`] never adds this token
    /// itself. Do not insert it again before text that already spells it if you encode that text with
    /// [`SpecialTokenEncoding::Parse`].
    #[inline]
    pub fn start_token(&self) -> Option<TokenId> {
        self.start_token
    }

    /// Encodes `text`, applying both passes for added tokens, and returns the tokens with the number of bytes that they
    /// encode. If `finish` is `true`, no more text follows, and the tokens encode the entire text. Otherwise, they
    /// encode the part whose tokens later text cannot change. If `origins` is present, this function also appends the
    /// origin of each token to `origins`.
    fn encode_text(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
        finish: bool,
        origins: Option<&mut TokenOrigins>,
    ) -> Result<(Vec<TokenId>, usize), TokenizerError> {
        let unnormalized = match special_tokens {
            SpecialTokenEncoding::Parse => self.unnormalized_matcher.as_ref(),
            SpecialTokenEncoding::Literal => self.literal_matcher.as_ref(),
        };

        let mut tokens = Vec::new();
        let matchers = [unnormalized, self.normalized_matcher.as_ref()];
        let encoded_length = self.encode_added_tokens(text, 0, &matchers, finish, &mut tokens, origins)?;

        Ok((tokens, encoded_length))
    }

    /// Matches added tokens in pass order, appends all tokens of `text` to `tokens` and returns the number of bytes
    /// that they encode. Only unmatched spans reach the next pass or the BPE model. If `finish` is `false`, later text
    /// can continue `text`, as in [`Self::encode_text`]. If `origins` is present, this function also appends the origin
    /// of each token to `origins`. The input `text` starts at byte `offset` of the original text.
    fn encode_added_tokens(
        &self,
        text: &str,
        offset: usize,
        matchers: &[Option<&LiteralTokenMatcher>],
        finish: bool,
        tokens: &mut Vec<TokenId>,
        mut origins: Option<&mut TokenOrigins>,
    ) -> Result<usize, TokenizerError> {
        let Some((matcher, remaining)) = matchers.split_first() else {
            return self.encode_segment(text, offset, finish, tokens, origins);
        };

        let (matches, end) = match matcher {
            Some(matcher) => matcher.find_matches(text, finish),
            None => (Vec::new(), text.len()),
        };

        let mut start = 0;
        for found in matches {
            let segment = &text[start..found.start];

            self.encode_added_tokens(segment, offset + start, remaining, true, tokens, origins.as_deref_mut())?;

            tokens.push(self.vocabulary[&text[found.clone()]]);
            if let Some(origins) = origins.as_deref_mut() {
                origins.push(offset + found.start..offset + found.end);
            }

            start = found.end;
        }

        let segment = &text[start..end];
        Ok(start + self.encode_added_tokens(segment, offset + start, remaining, finish, tokens, origins)?)
    }

    /// Appends the tokens of `segment`, a span of text that contains no added token matches, to `tokens` and returns
    /// the number of bytes that they encode. If `finish` is `false`, later text can continue the segment, as in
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
        let normalized = match &self.encoding_scheme {
            EncodingScheme::ByteLevel(byte_level) if byte_level.nfc => NormalizedText::nfc(segment, finish),
            EncodingScheme::ByteLevel(_) | EncodingScheme::Unicode(_) => NormalizedText::unchanged(segment),
        };

        let origin_count = origins.as_deref().map_or(0, Vec::len);

        // Small segments already benefit from the encoder's own cache. Skip the shared lock for those and never
        // reuse a complete encoding while the next chunk can still change the result.
        let cache = self.segment_cache.as_ref().filter(|_| finish && segment.len() >= 256);

        // Share the cached identifiers so the lock covers only the lookup. Compute origins at the current offset
        // even on a hit, as the same text can follow different added tokens.
        let cached = cache.and_then(|cache| cache.lock().expect("segment cache lock poisoned").get(segment));
        let encoded_length = if let Some(ids) = cached {
            tokens.extend_from_slice(&ids);
            if let Some(origins) = origins.as_deref_mut() {
                self.record_origins(normalized.text(), offset, &ids, origins)?;
            }
            normalized.text().len()
        } else {
            let start = tokens.len();
            let length = self.encode_normalized(&normalized, offset, finish, tokens, origins.as_deref_mut())?;
            if let Some(cache) = cache {
                cache.lock().expect("segment cache lock poisoned").insert(segment, &tokens[start..]);
            }
            length
        };

        if encoded_length == 0 || !normalized.is_changed() {
            return Ok(encoded_length);
        }

        // The origins of the new tokens still refer to the normalized text.
        for origin in origins.into_iter().flat_map(|origins| &mut origins[origin_count..]) {
            let range = normalized.original_range(origin.start - offset..origin.end - offset);
            *origin = offset + range.start..offset + range.end;
        }

        Ok(normalized.original_range(0..encoded_length).end)
    }

    /// Encodes the settled prefix of a normalized segment and records origins in its normalized coordinates.
    fn encode_normalized(
        &self,
        normalized: &NormalizedText<'_>,
        offset: usize,
        finish: bool,
        tokens: &mut Vec<TokenId>,
        origins: Option<&mut TokenOrigins>,
    ) -> Result<usize, TokenizerError> {
        let text = normalized.text();
        let mut pieces = Vec::new();
        let encoded_length = match &self.encoding_scheme {
            EncodingScheme::ByteLevel(byte_level) => byte_level.split(text, finish, &mut pieces)?,
            EncodingScheme::Unicode(_) if finish => text.len(),
            EncodingScheme::Unicode(unicode) => unicode.merge_boundary(&self.encoder, text),
        };

        // The next chunk of a stream normalizes the rest of the original text again, so that rest cannot start between
        // characters that a replacement covers together. Keep the entire segment pending in this rare case.
        if encoded_length == 0 || !normalized.can_split(encoded_length) {
            return Ok(0);
        }

        // The Unicode encoder splits the prepared text itself. Keep the original segment for the origins.
        let segment = &text[..encoded_length];
        let input = if let EncodingScheme::Unicode(unicode) = &self.encoding_scheme
            && let Some(splitter) = &unicode.splitter
        {
            splitter.split(segment)
        } else {
            Cow::Borrowed(segment)
        };

        let input = input.as_ref();
        let pieces = if pieces.is_empty() { from_ref(&input) } else { &pieces };
        let mut encoded = Vec::new();
        for piece in pieces {
            self.encoder
                .encode_into(piece, &EncodeOptions::no_specials(), &mut encoded)
                .map_err(|error| TokenizerError::Encoding { message: error.to_string() })?;
        }

        self.append_tokens(segment, offset, &encoded, tokens, origins)?;
        Ok(encoded_length)
    }

    /// Translates the dense identifiers in `encoded` to the original ones and appends them to `tokens`. When requested,
    /// also records each token's byte range in the original text, where `segment` starts at `offset`.
    // Inlining this into the split and added-token loops spills the vocabulary and output pointers on ARM64.
    #[inline(never)]
    fn append_tokens(
        &self,
        segment: &str,
        offset: usize,
        encoded: &[Token],
        tokens: &mut Vec<TokenId>,
        mut origins: Option<&mut TokenOrigins>,
    ) -> Result<(), TokenizerError> {
        let start = tokens.len();
        tokens.reserve(encoded.len());
        if let Some(origins) = origins.as_deref_mut()
            && matches!(self.encoding_scheme, EncodingScheme::ByteLevel(_))
        {
            // A byte-level merge concatenates the original bytes. Check the actual spelling because two tokens of
            // equal length can cover the same range even when one of them is wrong.
            let mut remaining = segment.as_bytes();
            let mut position = offset;
            let first = origins.len();
            origins.reserve(encoded.len());
            for token in encoded {
                let index = token.id() as usize;
                tokens.push(self.encoder_vocabulary.id(index)?);
                let bytes = self.encoder_vocabulary.spelling(index);
                let Some(rest) = remaining.strip_prefix(bytes) else { break };
                if bytes.is_empty() {
                    break;
                }
                origins.push(position..position + bytes.len());
                position += bytes.len();
                remaining = rest;
            }

            if remaining.is_empty() && origins.len() - first == encoded.len() {
                return Ok(());
            }

            // Recover the precise mismatch position with the symbol cursor. Translate all identifiers first so
            // that a missing byte anywhere in the segment still takes precedence over a spelling mismatch.
            origins.truncate(first);
            tokens.truncate(start);
        }

        // With no placeholders, every dense identifier maps directly to an original identifier.
        if self.encoder_vocabulary.missing_bytes.is_empty() {
            tokens.extend(encoded.iter().map(|token| self.encoder_vocabulary.ids[token.id() as usize]));
        } else {
            for token in encoded {
                tokens.push(self.encoder_vocabulary.id(token.id() as usize)?);
            }
        }

        if let Some(origins) = origins {
            self.record_origins(segment, offset, &tokens[start..], origins)?;
        }

        Ok(())
    }

    /// Appends the origins of `tokens` to `origins`. The tokens encode `segment`, which starts at byte `offset` of the
    /// original text. Splitting a segment into pieces drops no text, so a single cursor covers all of its pieces.
    fn record_origins(
        &self,
        segment: &str,
        offset: usize,
        tokens: &[TokenId],
        origins: &mut TokenOrigins,
    ) -> Result<(), TokenizerError> {
        let spellings = tokens.iter().map(|id| self.entries[id].content.as_bytes());
        let mut cursor = OriginCursor::new(segment, offset, spellings, origins);
        match &self.encoding_scheme {
            EncodingScheme::ByteLevel(_) => {
                for (position, byte) in segment.bytes().enumerate() {
                    let symbol = BYTE_CHARACTERS[byte as usize];
                    cursor.advance(symbol.encode_utf8(&mut [0; 4]).as_bytes(), position..position + 1)?;
                }
            }
            EncodingScheme::Unicode(unicode) => {
                for (position, character) in segment.char_indices() {
                    let mut buffer = [0; 4];
                    let symbol = unicode.symbol(character).encode_utf8(&mut buffer);

                    if unicode.has_symbol(&self.encoder, character, symbol) {
                        cursor.advance(symbol.as_bytes(), position..position + character.len_utf8())?;
                        continue;
                    }

                    // Any other symbol falls back to its UTF-8 bytes, which all come from the same space if the symbol
                    // replaces one.
                    for (index, byte) in symbol.bytes().enumerate() {
                        let start = if character == ' ' { position } else { position + index };
                        cursor.advance(format!("<0x{byte:02X}>").as_bytes(), start..start + 1)?;
                    }
                }
            }
        }

        cursor.finish()
    }
}

impl Debug for HuggingFaceTokenizer {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormattingResult {
        formatter
            .debug_struct("HuggingFaceTokenizer")
            .field("encoding_scheme", &self.encoding_scheme)
            .field("start_token", &self.start_token)
            .field("vocabulary_size", &self.vocabulary_size)
            .finish_non_exhaustive()
    }
}

impl Tokenizer for HuggingFaceTokenizer {
    fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    fn token_id(&self, token: &str) -> Option<TokenId> {
        self.vocabulary.get(token).copied()
    }

    fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
        let byte_fallback = matches!(self.encoding_scheme, EncodingScheme::Unicode(_));
        let literal = from_utf8(bytes)
            .ok()
            .filter(|token| !byte_fallback || fallback_byte(token).is_none())
            .and_then(|token| self.token_id(token));

        // A fallback token matches its single byte, never the six bytes of its spelling.
        let spellings = match bytes {
            [byte] if byte_fallback => Some(fallback_spellings(*byte)),
            _ => None,
        };

        let fallbacks = spellings.into_iter().flatten().filter_map(|token| self.token_id(from_utf8(&token).unwrap()));

        literal.into_iter().chain(fallbacks)
    }

    fn token(&self, id: TokenId) -> Option<&str> {
        self.entries.get(&id).map(|entry| entry.content.as_str())
    }

    fn token_with_special_flag(&self, id: TokenId) -> Option<(&str, bool)> {
        self.entries.get(&id).map(|entry| (entry.content.as_str(), entry.special))
    }

    fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        let token = self.token(id)?;
        if matches!(self.encoding_scheme, EncodingScheme::Unicode(_))
            && let Some(byte) = fallback_byte(token)
        {
            return Some(from_ref(&FALLBACK_BYTES[byte as usize]));
        }
        Some(token.as_bytes())
    }

    fn is_special_token(&self, id: TokenId) -> bool {
        self.entries.get(&id).is_some_and(|entry| entry.special)
    }

    fn encode(&self, text: &str, special_tokens: SpecialTokenEncoding) -> Result<Vec<TokenId>, TokenizerError> {
        Ok(self.encode_text(text, special_tokens, true, None)?.0)
    }

    fn encode_with_alignment(
        &self,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
        let mut origins = Vec::new();
        let (tokens, _) = self.encode_text(text, special_tokens, true, Some(&mut origins))?;
        Ok(align_tokens(text, tokens, origins))
    }

    fn encoder(
        &self,
        special_tokens: SpecialTokenEncoding,
    ) -> impl StreamingProcessor<str, Output = Vec<TokenId>, Error = TokenizerError> + Send {
        PendingTextEncoder::new(move |text, finish| self.encode_text(text, special_tokens, finish, None))
    }

    fn decode(&self, tokens: &[TokenId], special_tokens: SpecialTokenDecoding) -> Result<String, TokenizerError> {
        HuggingFaceTokenDecoder::new(self, special_tokens).decode_chunk(tokens, true, None)
    }

    fn decode_with_alignment(
        &self,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
        let mut builder = AlignmentBuilder::new();
        let mut decoder = HuggingFaceTokenDecoder::new(self, special_tokens);
        let text = decoder.decode_chunk(tokens, true, Some(&mut builder))?;
        Ok(align_text(tokens.len(), text, builder))
    }

    fn decoder(
        &self,
        special_tokens: SpecialTokenDecoding,
    ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> + Send {
        HuggingFaceTokenDecoder::new(self, special_tokens)
    }
}

/// [`StreamingProcessor`] that decodes the tokens of a [`HuggingFaceTokenizer`]. With byte-level encoding, the decoder
/// holds back an incomplete UTF-8 character. Unicode fallback holds back a run of byte tokens until its end because an
/// invalid byte changes how the entire run decodes.
///
/// [`Tokenizer::decoder`] creates a decoder that borrows its tokenizer. Use [`Self::new`] with an [`Arc`] if the
/// decoder has to outlive that borrow, such as when it is part of a request:
///
/// ```rust
/// # use std::sync::Arc;
/// # use ryft_sequences::{HuggingFaceTokenDecoder, HuggingFaceTokenizer, SpecialTokenDecoding, StreamingProcessor};
/// # fn main() -> Result<(), ryft_sequences::TokenizerError> {
/// let tokenizer = Arc::new(HuggingFaceTokenizer::from_json(r#"{
///     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
///     "decoder": {"type": "ByteLevel"},
///     "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}
/// }"#)?);
///
/// let mut decoder = HuggingFaceTokenDecoder::new(tokenizer, SpecialTokenDecoding::Keep);
/// assert_eq!(decoder.process(&[0])?, "a");
/// assert_eq!(decoder.finish(&[1])?, "b");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct HuggingFaceTokenDecoder<T> {
    /// Pointer to the tokenizer, which has the vocabulary and the decoding rules.
    tokenizer: T,

    /// Whether to skip special tokens before decoding the remaining bytes.
    special_tokens: SpecialTokenDecoding,

    /// Pending UTF-8 sequence or contiguous run of byte fallback tokens.
    pending: PendingBytes,
}

impl<T: Deref<Target = HuggingFaceTokenizer>> HuggingFaceTokenDecoder<T> {
    /// Creates a [`HuggingFaceTokenDecoder`] for a new stream.
    ///
    /// # Parameters
    ///
    ///   - `tokenizer`: Reference or other pointer, such as an [`Arc`], to the tokenizer of the stream.
    ///   - `special_tokens`: Whether to include the strings of special tokens (i.e., [`SpecialTokenDecoding::Keep`])
    ///     or omit them (i.e., [`SpecialTokenDecoding::Skip`]).
    #[inline]
    pub fn new(tokenizer: T, special_tokens: SpecialTokenDecoding) -> Self {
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
        let Self { tokenizer, special_tokens, pending } = self;
        if let Some(id) = tokens.iter().find(|id| !tokenizer.entries.contains_key(id)) {
            return Err(TokenizerError::Decoding { message: format!("unknown token identifier {id}") });
        }

        let mut text = String::new();
        for id in tokens {
            let entry = &tokenizer.entries[id];
            if *special_tokens == SpecialTokenDecoding::Skip && entry.special {
                pending.add_byte_token(&[], alignment.is_some());
                continue;
            }

            match &tokenizer.encoding_scheme {
                EncodingScheme::ByteLevel(_) => {
                    // Added tokens can share model identifiers. Apply `ByteLevel` to both, falling back to the entire
                    // UTF-8 spelling if any character is outside the byte level alphabet.
                    let bytes = entry
                        .content
                        .chars()
                        .map(|character| CHARACTER_BYTES.get(character as usize).copied().flatten());
                    pending.add_byte_token_with_fallback(bytes, entry.content.as_bytes(), alignment.is_some());
                }
                EncodingScheme::Unicode(unicode) => {
                    let space_marker = unicode.space_marker;

                    // `Replace` runs before `ByteFallback`. A marker in `<0xHH>` changes it into ordinary text.
                    if let Some(byte) = fallback_byte(&entry.content)
                        && !entry.content.contains(space_marker)
                    {
                        pending.add_byte_token(&[byte], alignment.is_some());
                    } else {
                        tokenizer.encoding_scheme.decode_pending(pending, &mut text, alignment.as_deref_mut());
                        let start = text.len();
                        for character in entry.content.chars() {
                            text.push(if character == space_marker { ' ' } else { character });
                        }
                        pending.add_text_token(&text[start..], alignment.as_deref_mut());
                    }
                }
            }
        }

        if finish {
            tokenizer.encoding_scheme.decode_pending(pending, &mut text, alignment);
        } else if matches!(tokenizer.encoding_scheme, EncodingScheme::ByteLevel(_)) {
            pending.decode_utf8(false, &mut text, alignment);
        }

        Ok(text)
    }
}

impl<T: Deref<Target = HuggingFaceTokenizer>> StreamingProcessor<[TokenId]> for HuggingFaceTokenDecoder<T> {
    type Output = String;
    type Error = TokenizerError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.decode_chunk(tokens, false, None)
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.decode_chunk(tokens, true, None)
    }
}

/// How a BPE tokenizer prepares text, forms initial symbols and decodes tokens.
#[derive(Clone)]
enum EncodingScheme {
    /// GPT-2 byte-level encoding.
    ByteLevel(ByteLevelEncoding),

    /// Unicode characters with a replacement for spaces and complete byte fallback.
    Unicode(Box<UnicodeEncoding>),
}

impl EncodingScheme {
    /// Validates the shared BPE options and selects the encoding scheme from the original normalizer.
    fn from_definition(definition: &Value) -> Result<Self, TokenizerError> {
        let model = &definition["model"];
        validate_component(model, "model", "BPE")?;
        for key in ["truncation", "padding", "piece_normalizer"] {
            validate_disabled(&definition[key], key, "an object", Value::is_object)?;
        }

        validate_disabled(&model["dropout"], "model.dropout", "a number", Value::is_number)?;
        for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
            // An empty string adds nothing to a symbol, like `null`.
            if model[key] != "" {
                validate_disabled(&model[key], &format!("model.{key}"), "a string", Value::is_string)?;
            }
        }

        let normalizer = &definition["normalizer"];
        if normalizer.is_null() || normalizer["type"] == "NFC" {
            Ok(Self::ByteLevel(ByteLevelEncoding::from_definition(definition)?))
        } else {
            Ok(Self::Unicode(Box::new(UnicodeEncoding::from_definition(definition)?)))
        }
    }

    /// Appends the text of all `pending` bytes to `text`, replaces invalid UTF-8 as this scheme requires, and adds the
    /// origins of the text to `alignment`, if present.
    fn decode_pending(
        &self,
        pending: &mut PendingBytes,
        text: &mut String,
        mut alignment: Option<&mut AlignmentBuilder>,
    ) {
        if matches!(self, Self::Unicode(_)) && from_utf8(pending.bytes()).is_err() {
            pending.replace_bytes(text, alignment.as_deref_mut());
        }
        pending.decode_utf8(true, text, alignment);
    }

    /// Builds the ordinary encoder, completes the Unicode tables and maps dense identifiers to the original vocabulary.
    fn build_encoder(
        &mut self,
        mut definition: Value,
        vocabulary: &mut HashMap<String, TokenId>,
        entries: &mut HashMap<TokenId, VocabularyEntry>,
    ) -> Result<(Encoder, EncoderVocabulary), TokenizerError> {
        match self {
            Self::ByteLevel(byte_level) => byte_level.prepare(&mut definition),
            Self::Unicode(unicode) => unicode.prepare(&mut definition, entries),
        }

        let model = &mut definition["model"];

        let Value::Object(mut ordinary) = model["vocab"].take() else {
            return Err(TokenizerError::Serialization { message: "`model.vocab` must be an object".to_string() });
        };

        vocabulary.reserve(ordinary.len());
        entries.reserve(ordinary.len());

        // Keep identifiers dense inside the encoder. Sparse public identifiers must cost space proportional to
        // the number of tokens. Only ordinary tokens can participate in a direct lookup or a merge.
        let byte_level = matches!(self, Self::ByteLevel(_));
        let mut dense = EncoderVocabulary {
            ids: Vec::with_capacity(ordinary.len()),
            missing_bytes: Vec::new(),
            offsets: if byte_level { Vec::with_capacity(ordinary.len() + 1) } else { Vec::new() },
            bytes: Vec::new(),
        };
        let mut excluded = HashMap::new();
        for (token, value) in &mut ordinary {
            let id = token_id_from_value(value).ok_or_else(|| TokenizerError::Serialization {
                message: format!("`model.vocab` maps `{token}` to `{value}`, which does not fit in `usize`"),
            })?;

            if vocabulary.insert(token.clone(), id).is_some_and(|added_id| added_id != id) {
                return Err(TokenizerError::Serialization {
                    message: format!("the added token `{token}` conflicts with its identifier in `model.vocab`"),
                });
            }

            let entry = entries.entry(id).or_insert_with(|| VocabularyEntry { content: token.clone(), special: false });
            if entry.content != *token {
                return Err(TokenizerError::Serialization {
                    message: format!("the vocabulary maps both `{}` and `{}` to `{}`", entry.content, token, id),
                });
            }

            // A spelling outside the byte alphabet would otherwise be interpreted as raw UTF-8 by the encoder.
            if entry.special
                || (byte_level && token.chars().any(|c| !matches!(CHARACTER_BYTES.get(c as usize), Some(Some(_)))))
            {
                excluded.insert(token.clone(), None);
                continue;
            }

            if token.len() > u16::MAX as usize && (!byte_level || token.chars().count() > u16::MAX as usize) {
                return Err(TokenizerError::Serialization {
                    message: format!("model token `{id}` exceeds the encoder limit of 65535 bytes"),
                });
            }

            *value = Value::from(dense.ids.len());
            dense.ids.push(id);

            if byte_level {
                dense.offsets.push(dense.bytes.len());

                // Every character passed the byte alphabet check above.
                dense.bytes.extend(token.chars().map(|character| CHARACTER_BYTES[character as usize].unwrap()));
            }
        }

        if byte_level {
            dense.offsets.push(dense.bytes.len());
            dense.bytes.shrink_to_fit();

            // The encoder silently skips absent bytes. Give each one a private identifier so we can report it at
            // encoding time, even when a special token shares its spelling.
            for (byte, character) in BYTE_CHARACTERS.into_iter().enumerate() {
                let token = character.to_string();
                if !ordinary.contains_key(&token) || excluded.contains_key(&token) {
                    excluded.insert(token, Some(byte as u8));
                }
            }
        }

        // The upstream loader validates ordinary merges. Check the ones we remove against the original vocabulary
        // so that a placeholder for a missing byte cannot make a malformed merge valid.
        if !excluded.is_empty()
            && let Some(merges) = model["merges"].as_array_mut()
        {
            let mut product = String::new();
            for (rank, pair) in merges.iter_mut().enumerate() {
                // The converter has checked that every merge is a pair of strings.
                let left = pair[0].as_str().unwrap();
                let right = pair[1].as_str().unwrap();

                product.clear();
                product.push_str(left);
                product.push_str(right);

                let tokens = [left, right, &product];
                if !tokens.iter().any(|token| excluded.contains_key(*token)) {
                    continue;
                }

                if let Some(token) = tokens.into_iter().find(|token| !ordinary.contains_key(*token)) {
                    return Err(TokenizerError::Serialization {
                        message: format!("`model.merges[{rank}]` refers to `{token}`, which is not in `model.vocab`"),
                    });
                }

                *pair = Value::Null;
            }

            merges.retain(|pair| !pair.is_null());
        }

        for (token, byte) in excluded {
            if let Some(byte) = byte {
                ordinary.insert(token, Value::from(dense.ids.len() + dense.missing_bytes.len()));
                dense.missing_bytes.push(byte);
            } else {
                ordinary.remove(&token);
            }
        }

        if !byte_level {
            if (0..=255u8).any(|byte| !ordinary.contains_key(&format!("<0x{byte:02X}>"))) {
                return Err(TokenizerError::Serialization {
                    message: "byte fallback requires an ordinary token for every byte".to_string(),
                });
            }

            // Complete byte fallback makes the unknown token unreachable, even if it is special.
            model["unk_token"] = Value::Null;
        }

        model["vocab"] = Value::Object(ordinary);

        let json = definition.to_string();

        // Release the parsed vocabulary and merges before the encoder builds its tables.
        drop(definition);

        // Some layouts exceed the encoder's internal table limits, which it checks with assertions.
        let encoder = catch_unwind(|| load_encoder(&json))
            .map_err(|_| TokenizerError::Serialization {
                message: "the Hugging Face encoder could not build its lookup tables".to_string(),
            })?
            .map_err(|error| TokenizerError::Serialization { message: error.to_string() })?;

        if let Self::Unicode(unicode) = self {
            unicode.index_ascii_symbols(&encoder);
        }

        Ok((encoder, dense))
    }
}

impl Debug for EncodingScheme {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormattingResult {
        match self {
            Self::ByteLevel(byte_level) => formatter
                .debug_struct("ByteLevel")
                .field("nfc", &byte_level.nfc)
                .field("split_patterns", &byte_level.split_patterns)
                .field("delegation", &byte_level.delegation)
                .finish(),
            Self::Unicode(unicode) => formatter.debug_tuple("Unicode").field(&unicode.space_marker).finish(),
        }
    }
}

/// Normalization and splitting rules for a byte-level BPE model.
#[derive(Clone)]
struct ByteLevelEncoding {
    /// Whether to normalize the text between added tokens to NFC before splitting it.
    nfc: bool,

    /// Patterns of the `Split` steps, which apply in order.
    split_patterns: Vec<SplitPattern>,

    /// When the encoder can split a complete segment. Streaming still needs the patterns for unsettled text.
    delegation: SplitDelegation,
}

impl ByteLevelEncoding {
    /// Validates the byte-level model and reads the original split patterns before conversion rewrites them.
    fn from_definition(definition: &Value) -> Result<Self, TokenizerError> {
        let model = &definition["model"];
        validate_component(&definition["decoder"], "decoder", "ByteLevel")?;
        validate_disabled(&model["unk_token"], "model.unk_token", "a string", Value::is_string)?;
        validate_boolean(model.get("byte_fallback"), Some(false), false, "model.byte_fallback")?;
        validate_boolean(model.get("fuse_unk"), Some(false), false, "model.fuse_unk")?;
        parse_boolean(model.get("ignore_merges"), Some(false), "model.ignore_merges")?;

        let pre_tokenizer = &definition["pre_tokenizer"];
        let (byte_level, splits, path) = if pre_tokenizer["type"] == "Sequence" {
            let (last, splits) = pre_tokenizer["pretokenizers"]
                .as_array()
                .and_then(|steps| steps.split_last())
                .ok_or_else(|| TokenizerError::Serialization {
                    message: "`pre_tokenizer.pretokenizers` must be a non-empty array".to_string(),
                })?;
            (last, splits, format!("pre_tokenizer.pretokenizers[{}]", splits.len()))
        } else {
            (pre_tokenizer, [].as_slice(), "pre_tokenizer".to_string())
        };

        validate_component(byte_level, &path, "ByteLevel")?;
        for key in ["add_prefix_space", "use_regex"] {
            validate_boolean(byte_level.get(key), Some(true), false, &format!("{path}.{key}"))?;
        }

        let mut split_patterns = Vec::with_capacity(splits.len());
        let mut delegation = SplitDelegation::Never;
        for (index, split) in splits.iter().enumerate() {
            let path = format!("pre_tokenizer.pretokenizers[{index}]");
            let pattern = parse_split(split, &path, "Regex")?;

            // The encoder recognizes several CL100K digit limits but groups digits in threes for all of them except
            // the bare `\p{N}`. Keep two-digit and unbounded runs on Ryft's splitter.
            if splits.len() == 1 {
                if matches!(pattern, GPT2 | CL100K | O200K | TEKKEN | KIMI_K2) {
                    delegation = SplitDelegation::Always;
                } else if definition["version"] != "2.0" && pattern == CL100K.replace(r"\p{N}{1,3}", r"\p{N}") {
                    // Only version 1 (including an omitted version) converts the string to the regex object the
                    // encoder requires. Keep accepting version 2 files with this string on Ryft's path.
                    delegation = SplitDelegation::BoundedWhitespace;
                }
            }

            split_patterns.push(SplitPattern::new(pattern).map_err(|error| TokenizerError::Serialization {
                message: format!("`{path}.pattern` is not a valid regular expression: {error}"),
            })?);
        }

        let nfc = definition["normalizer"]["type"] == "NFC";
        Ok(Self { nfc, split_patterns, delegation })
    }

    /// Disables the steps that Ryft performs before passing text to the encoder.
    fn prepare(&self, definition: &mut Value) {
        // Ryft normalizes the text itself because it has to know where each normalized character comes from.
        definition["normalizer"] = Value::Null;
        if self.delegation == SplitDelegation::Never && !self.split_patterns.is_empty() {
            definition["pre_tokenizer"] = Value::Null;
        }
    }

    /// Returns the number of bytes ready to encode. If the encoder can split the complete segment, `pieces` stays
    /// empty. Otherwise, Ryft appends the pieces that further input cannot change.
    fn split<'t>(&self, segment: &'t str, finish: bool, pieces: &mut Vec<&'t str>) -> Result<usize, TokenizerError> {
        if finish && self.delegation.allows(segment) {
            return Ok(segment.len());
        }

        // An encoder that splits text itself leaves each of these pieces whole. The only lookahead in the patterns
        // that it recognizes is `\s+(?!\S)`, which also matches at the end of a piece.
        Self::split_segment(segment, &self.split_patterns, finish, pieces)
    }

    /// Splits `segment` with `patterns` in order, appends the non-empty pieces to `pieces` and returns the number of
    /// bytes in them. Both the matches of a pattern and the text between them reach the next pattern. If `finish` is
    /// `false`, later text can continue the segment, and this function leaves out the pieces that can still change.
    fn split_segment<'t>(
        segment: &'t str,
        patterns: &[SplitPattern],
        finish: bool,
        pieces: &mut Vec<&'t str>,
    ) -> Result<usize, TokenizerError> {
        let Some((pattern, remaining)) = patterns.split_first() else {
            if !finish || segment.is_empty() {
                return Ok(0);
            }
            pieces.push(segment);
            return Ok(segment.len());
        };

        let (matches, end) = pattern.find_matches(segment, finish).map_err(|error| TokenizerError::Encoding {
            message: format!("the `Split` pre-tokenizer pattern failed: {error}"),
        })?;

        let mut start = 0;
        for found in matches {
            Self::split_segment(&segment[start..found.start], remaining, true, pieces)?;
            Self::split_segment(&segment[found.clone()], remaining, true, pieces)?;
            start = found.end;
        }

        Ok(start + Self::split_segment(&segment[start..end], remaining, finish, pieces)?)
    }
}

/// When the underlying byte-level encoder can replace Ryft's regular expression matcher.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SplitDelegation {
    /// Ryft applies the patterns itself.
    Never,

    /// The encoder already supports this pattern directly.
    Always,

    /// The single-digit CL100K pattern requires preserving the original matcher's backtracking limits.
    BoundedWhitespace,
}

impl SplitDelegation {
    /// Returns whether the encoder can split the complete segment `text`.
    fn allows(self, text: &str) -> bool {
        match self {
            Self::Never => false,
            Self::Always => true,
            Self::BoundedWhitespace => can_split_natively(text),
        }
    }
}

/// Symbols and merge boundaries used to encode Unicode text and recover the original byte ranges of tokens.
#[derive(Clone)]
struct UnicodeEncoding {
    /// Character that replaces each input space.
    space_marker: char,

    /// Whether each ASCII input character has an ordinary Unicode symbol after space replacement.
    ascii_symbols: [bool; 128],

    /// Pairs of adjacent characters joined by a merge. A token cannot span a pair absent from this set.
    merged_characters: HashSet<(char, char)>,

    /// Locates independent pieces when the model permits splitting at spaces.
    splitter: Option<UnicodeSplitter>,
}

impl UnicodeEncoding {
    /// Validates the Unicode model and reads its space marker before conversion. The merge and symbol tables depend
    /// on the canonical model.
    fn from_definition(definition: &Value) -> Result<Self, TokenizerError> {
        let model = &definition["model"];
        let normalizer = &definition["normalizer"];
        let pre_tokenizer = &definition["pre_tokenizer"];
        let decoder = &definition["decoder"];

        validate_component(normalizer, "normalizer", "Replace")?;
        let content = normalizer["content"].as_str().ok_or_else(|| TokenizerError::Serialization {
            message: "`normalizer.content` must be a string".to_string(),
        })?;

        let space_marker =
            content.parse::<char>().ok().filter(|&c| c != ' ').ok_or_else(|| TokenizerError::Serialization {
                message: "`normalizer.content` must be a single character other than a space".to_string(),
            })?;

        if parse_pattern(normalizer, "String", "normalizer")? != " " {
            return Err(TokenizerError::Serialization {
                message: "`normalizer.pattern` must match a literal space".to_string(),
            });
        }

        // After normalization a split on literal spaces has no effect, regardless of its delimiter behavior.
        if !pre_tokenizer.is_null() && parse_split(pre_tokenizer, "pre_tokenizer", "String")? != " " {
            return Err(TokenizerError::Serialization {
                message: "`pre_tokenizer.pattern` must match a literal space".to_string(),
            });
        }

        validate_component(decoder, "decoder", "Sequence")?;
        if !decoder["decoders"].is_array() {
            return Err(TokenizerError::Serialization { message: "`decoder.decoders` must be an array".to_string() });
        }
        let sequence = json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": content}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"}
        ]});
        if decoder != &sequence {
            return Err(TokenizerError::Serialization {
                message: format!("`decoder` must replace `{content}` with a space before `ByteFallback` and `Fuse`"),
            });
        }

        validate_boolean(model.get("byte_fallback"), Some(false), true, "model.byte_fallback")?;

        if model["byte_level"] == true {
            return Err(TokenizerError::Serialization {
                message: "Unicode byte fallback is incompatible with a byte level model".to_string(),
            });
        }

        if !matches!(model["unk_token"], Value::Null | Value::String(_)) {
            return Err(TokenizerError::Serialization {
                message: "`model.unk_token` must be a string or `null`".to_string(),
            });
        }

        parse_boolean(model.get("fuse_unk"), Some(false), "model.fuse_unk")?;
        validate_boolean(model.get("ignore_merges"), Some(false), false, "model.ignore_merges")?;

        Ok(Self { space_marker, ascii_symbols: [false; 128], merged_characters: HashSet::new(), splitter: None })
    }

    /// Finds independent pieces before the encoder removes special tokens and renumbers the ordinary vocabulary.
    fn prepare(&mut self, definition: &mut Value, added: &HashMap<TokenId, VocabularyEntry>) {
        // The converter has checked that every merge is a pair of strings.
        self.merged_characters = definition["model"]["merges"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|pair| {
                pair[0].as_str().unwrap().chars().next_back().zip(pair[1].as_str().unwrap().chars().next())
            })
            .collect();
        self.splitter = UnicodeSplitter::new(definition, self.space_marker, added, &self.merged_characters);
    }

    /// Records which ASCII inputs have symbols in the filtered model. A special token or a spelling in `added_tokens`
    /// alone cannot prevent byte fallback.
    fn index_ascii_symbols(&mut self, encoder: &Encoder) {
        self.ascii_symbols = from_fn(|byte| {
            let symbol = self.symbol(char::from(byte as u8));
            encoder.token_to_id(symbol.encode_utf8(&mut [0; 4])).is_some()
        });
    }

    /// Returns the initial symbol for an input character before byte fallback.
    fn symbol(&self, character: char) -> char {
        if character == ' ' { self.space_marker } else { character }
    }

    /// Returns whether the Unicode model encodes `character` as `symbol` without byte fallback. The ASCII table
    /// includes the result for a space even when its replacement is outside ASCII.
    fn has_symbol(&self, encoder: &Encoder, character: char, symbol: &str) -> bool {
        match self.ascii_symbols.get(character as usize) {
            Some(&present) => present,
            None => encoder.token_to_id(symbol).is_some(),
        }
    }

    /// Returns the last position inside `segment` that no merge of a Unicode BPE can cross, or zero if there is none.
    /// The tokens before this position do not depend on the text after it.
    fn merge_boundary(&self, encoder: &Encoder, segment: &str) -> usize {
        // Returns the first and last characters of the symbols that represent `character`, which are fallback tokens
        // such as `<0xC3>` if the character has no token.
        let symbol_characters = |character: char| {
            let symbol = self.symbol(character);
            if self.has_symbol(encoder, character, symbol.encode_utf8(&mut [0; 4])) {
                (symbol, symbol)
            } else {
                ('<', '>')
            }
        };

        let mut characters = segment.char_indices().rev().map(|(position, character)| {
            let (first, last) = symbol_characters(character);
            (position, first, last)
        });

        let Some(mut next) = characters.next() else {
            return 0;
        };

        for character in characters {
            if !self.merged_characters.contains(&(character.2, next.1)) {
                return next.0;
            }
            next = character;
        }

        0
    }
}

/// Replaces spaces with the model's marker and reuses the now absent ASCII space to delimit independent pieces.
/// The encoder removes the delimiters and processes all pieces in one call. For example, if no merge crosses from
/// `a` to `▁`, the two spaces in `a  b` can start a new piece together:
///
/// ```text
/// Original Text     a  b
/// Encoder Input     a ▁▁b
/// Pieces           [a][▁▁b]
/// ```
#[derive(Clone)]
struct UnicodeSplitter {
    /// Character that replaces each input space.
    marker: char,

    /// Whether a space following this ASCII byte can begin an independent piece.
    split_after: [bool; 128],
}

impl UnicodeSplitter {
    /// Adapts the encoder definition only when the model has a usable split. Otherwise, the original normalizer and
    /// pre-tokenizer still apply, including the encoder's validation of an unrecognized split behavior.
    fn new(
        definition: &mut Value,
        marker: char,
        added: &HashMap<TokenId, VocabularyEntry>,
        merged_characters: &HashSet<(char, char)>,
    ) -> Option<Self> {
        let split = &definition["pre_tokenizer"];
        if !split.is_null()
            && !matches!(
                split["behavior"].as_str(),
                Some("Removed" | "Isolated" | "MergedWithPrevious" | "MergedWithNext" | "Contiguous")
            )
        {
            return None;
        }

        // The first merge across a cut would have to join a token ending in the preceding symbol with one starting
        // in the marker. Restrict the check to ordinary single-character symbols to exclude byte fallback.
        let vocabulary = definition["model"]["vocab"].as_object()?;
        let ordinary = |character: char| {
            let mut buffer = [0; 4];
            let spelling: &str = character.encode_utf8(&mut buffer);
            vocabulary
                .get(spelling)
                .and_then(token_id_from_value)
                .is_some_and(|id| added.get(&id).is_none_or(|entry| !entry.special))
        };

        if !ordinary(marker) {
            return None;
        }

        let mut split_after = [false; 128];

        for (byte, split) in split_after.iter_mut().enumerate() {
            let character = char::from(byte as u8);
            *split = character != ' ' && ordinary(character) && !merged_characters.contains(&(character, marker));
        }

        if !split_after.contains(&true) {
            return None;
        }

        definition["normalizer"] = Value::Null;
        definition["pre_tokenizer"] = json!({"type": "CharDelimiterSplit", "delimiter": " "});

        Some(Self { marker, split_after })
    }

    /// Returns the encoder input for an ordinary segment. The original segment remains the source of byte offsets.
    fn split<'t>(&self, text: &'t str) -> Cow<'t, str> {
        if !text.contains(' ') {
            return Cow::Borrowed(text);
        }

        // Native spans use 32-bit offsets. When adding delimiters could exceed that limit, let the encoder check the
        // length of the original normalized text instead.
        let delimit = text.len() <= u32::MAX as usize / (self.marker.len_utf8() + 1);
        let mut input = String::with_capacity(text.len());
        let mut start = 0;
        for (position, _) in text.match_indices(' ') {
            input.push_str(&text[start..position]);
            if delimit && position > 0 && self.split_after.get(text.as_bytes()[position - 1] as usize) == Some(&true) {
                input.push(' ');
            }
            input.push(self.marker);
            start = position + 1;
        }
        input.push_str(&text[start..]);

        Cow::Owned(input)
    }
}

/// Vocabulary of the ordinary encoder. Missing byte placeholders follow the ordinary identifiers and have no spellings.
/// Unicode token origins depend on the input characters, so only byte-level models store original bytes.
#[derive(Clone)]
struct EncoderVocabulary {
    /// Original identifiers in dense order. Only ordinary tokens have entries here.
    ids: Vec<TokenId>,

    /// At most 256 placeholders, indexed from the end of `ids`. Keeping them separate saves a tag per ordinary token.
    missing_bytes: Vec<u8>,

    /// Start of each byte-level token in `bytes`, followed by the end of the final token.
    offsets: Vec<usize>,

    /// Concatenated byte-level spellings after undoing the GPT-2 byte mapping.
    bytes: Vec<u8>,
}

impl EncoderVocabulary {
    /// Returns the original identifier of the encoder's token at `index`, or reports a missing byte.
    fn id(&self, index: usize) -> Result<TokenId, TokenizerError> {
        self.ids.get(index).copied().ok_or_else(|| {
            let byte = self.missing_bytes[index - self.ids.len()];
            TokenizerError::Encoding { message: format!("the vocabulary has no token for the byte `{byte:#04x}`") }
        })
    }

    /// Returns the bytes of a byte-level token after [`Self::id`] has excluded missing byte placeholders.
    fn spelling(&self, index: usize) -> &[u8] {
        &self.bytes[self.offsets[index]..self.offsets[index + 1]]
    }
}

/// Token of a [`HuggingFaceTokenizer`] vocabulary.
#[derive(Clone, Debug)]
struct VocabularyEntry {
    /// Byte level string of a model token, or the content of an added token.
    content: String,

    /// Whether this token is a special added token.
    special: bool,
}

/// Completed ordinary segments shared by clones of one tokenizer. A cache hit still needs fresh origins because the
/// same segment can start at different offsets.
struct SegmentCache {
    /// Maximum total size of the cached text and identifiers in bytes.
    maximum_bytes: usize,

    /// Total size of the text and identifiers in `entries`, in bytes.
    bytes: usize,

    /// Most recently used segments first.
    entries: LruCache<Box<str>, Arc<[TokenId]>>,
}

impl SegmentCache {
    /// Creates an empty cache with a byte budget rather than a fixed number of entries.
    fn new(maximum_bytes: usize) -> Self {
        Self { maximum_bytes, bytes: 0, entries: LruCache::unbounded() }
    }

    /// Returns the identifiers for an exact hit. Avoid hashing text that cannot fit in this cache.
    fn get(&mut self, text: &str) -> Option<Arc<[TokenId]>> {
        if text.len() > self.maximum_bytes {
            return None;
        }
        self.entries.get(text).cloned()
    }

    /// Adds a completed segment if it fits, evicting the least recently used segments first.
    fn insert(&mut self, text: &str, tokens: &[TokenId]) {
        let bytes = text.len() + size_of_val(tokens);

        // Another worker may have encoded the same text while the lock was released.
        if bytes > self.maximum_bytes || self.entries.contains(text) {
            return;
        }

        while self.bytes > self.maximum_bytes - bytes {
            let (text, tokens) = self.entries.pop_lru().unwrap();
            self.bytes -= text.len() + size_of_val(tokens.as_ref());
        }

        self.entries.put(text.into(), tokens.into());
        self.bytes += bytes;
    }
}

/// GPT-2 maps printable Latin-1 bytes to their own code points and the rest to successive characters from `U+0100`.
const BYTE_CHARACTERS: [char; 256] = {
    let mut characters = ['\0'; 256];
    let mut next_code_point = 256;
    let mut byte = 0;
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
};

/// Inverse of [`BYTE_CHARACTERS`], indexed by character code point.
const CHARACTER_BYTES: [Option<u8>; 324] = {
    let mut bytes = [None; 324];
    let mut byte = 0;
    while byte < 256 {
        bytes[BYTE_CHARACTERS[byte] as usize] = Some(byte as u8);
        byte += 1;
    }
    bytes
};

/// Single bytes that [`Tokenizer::token_bytes`] can borrow for fallback tokens without storing a copy in each entry.
static FALLBACK_BYTES: [u8; 256] = {
    let mut bytes = [0; 256];
    let mut index = 0;
    while index < bytes.len() {
        bytes[index] = index as u8;
        index += 1;
    }
    bytes
};

/// Checks the type tag of the component at `path`.
fn validate_component(value: &Value, path: &str, expected: &str) -> Result<(), TokenizerError> {
    if value.is_null() && expected == "ByteLevel" {
        return Err(TokenizerError::Serialization { message: format!("`{path}` must specify `ByteLevel`") });
    }

    if !value.is_object() {
        return Err(TokenizerError::Serialization { message: format!("`{path}` must be an object") });
    }

    let kind = value["type"]
        .as_str()
        .ok_or_else(|| TokenizerError::Serialization { message: format!("`{path}.type` must be a string") })?;
    if kind != expected {
        return Err(TokenizerError::Serialization { message: format!("`{path}` of type `{kind}` is not supported") });
    }

    Ok(())
}

/// Rejects a non-null option at `path`. A value of the expected type requests an unsupported feature, while any other
/// value is malformed.
fn validate_disabled(
    value: &Value,
    path: &str,
    expected: &str,
    is_valid: fn(&Value) -> bool,
) -> Result<(), TokenizerError> {
    if value.is_null() {
        return Ok(());
    }

    if !is_valid(value) {
        return Err(TokenizerError::Serialization { message: format!("`{path}` must be {expected} or `null`") });
    }

    Err(TokenizerError::Serialization { message: format!("`{path}` must be `null` but is `{value}`") })
}

/// Returns the boolean at `path` or its `default` when absent. A field without a default is required.
fn parse_boolean(value: Option<&Value>, default: Option<bool>, path: &str) -> Result<bool, TokenizerError> {
    match value {
        None => default,
        Some(value) => value.as_bool(),
    }
    .ok_or_else(|| TokenizerError::Serialization { message: format!("`{path}` must be a boolean") })
}

/// Checks that the boolean at `path` has the supported value after applying its `default`.
fn validate_boolean(
    value: Option<&Value>,
    default: Option<bool>,
    expected: bool,
    path: &str,
) -> Result<(), TokenizerError> {
    let value = parse_boolean(value, default, path)?;
    if value != expected {
        return Err(TokenizerError::Serialization {
            message: format!("`{path}` must be `{expected}` but is `{value}`"),
        });
    }
    Ok(())
}

/// Reads an uninverted split. Regular expression matches must form isolated pieces.
fn parse_split<'o>(split: &'o Value, path: &str, kind: &str) -> Result<&'o str, TokenizerError> {
    validate_component(split, path, "Split")?;
    validate_boolean(split.get("invert"), None, false, &format!("{path}.invert"))?;
    let behavior = split["behavior"]
        .as_str()
        .ok_or_else(|| TokenizerError::Serialization { message: format!("`{path}.behavior` must be a string") })?;
    if kind == "Regex" && behavior != "Isolated" {
        return Err(TokenizerError::Serialization {
            message: format!("`{path}.behavior` must be `Isolated` but is `{behavior}`"),
        });
    }
    parse_pattern(split, kind, path)
}

/// Returns the pattern of a `Split` or `Replace` component at `path` when it has the requested `kind`.
fn parse_pattern<'o>(fields: &'o Value, kind: &str, path: &str) -> Result<&'o str, TokenizerError> {
    let Some(Value::Object(pattern)) = fields.get("pattern") else {
        return Err(TokenizerError::Serialization { message: format!("`{path}.pattern` must be an object") });
    };

    let Some((name, Value::String(content))) = pattern.iter().next().filter(|_| pattern.len() == 1) else {
        return Err(TokenizerError::Serialization { message: format!("`{path}.pattern` must contain one string") });
    };

    if name != kind {
        return Err(TokenizerError::Serialization { message: format!("`{path}.pattern` must be a `{kind}` pattern") });
    }

    Ok(content)
}

/// Returns the token identifier that `value` holds, or [`None`] if it cannot be represented as a [`TokenId`].
fn token_id_from_value(value: &Value) -> Option<TokenId> {
    value.as_u64().and_then(|id| TokenId::try_from(id).ok())
}

/// Returns the start token requested by the single-sequence template. Paired sequences are outside this API.
fn parse_start_token(
    processor: &Value,
    entries: &HashMap<TokenId, VocabularyEntry>,
) -> Result<Option<TokenId>, TokenizerError> {
    if processor.is_null() || processor["type"] == "ByteLevel" {
        return Ok(None);
    }

    // `ByteLevel` only changes the offsets of the tokens, which Ryft computes itself.
    let (template, path) = if processor["type"] == "Sequence" {
        match processor["processors"].as_array().map(Vec::as_slice) {
            Some([byte_level, template]) if byte_level["type"] == "ByteLevel" => {
                (template, "post_processor.processors[1]")
            }
            _ => {
                return Err(TokenizerError::Serialization {
                    message: "`post_processor.processors` must be a `ByteLevel` step followed by a \
                        `TemplateProcessing` step"
                        .to_string(),
                });
            }
        }
    } else {
        (processor, "post_processor")
    };

    validate_component(template, path, "TemplateProcessing")?;

    let single = &template["single"];
    let pieces = single
        .as_array()
        .ok_or_else(|| TokenizerError::Serialization { message: format!("`{path}.single` must be an array") })?;
    let sequence = json!({"Sequence": {"id": "A", "type_id": 0}});
    let name = match pieces.as_slice() {
        [only] if only == &sequence => return Ok(None),
        [start, last] if last == &sequence => start["SpecialToken"]["id"]
            .as_str()
            .filter(|name| start == &json!({"SpecialToken": {"id": name, "type_id": 0}})),
        _ => None,
    }
    .ok_or_else(|| TokenizerError::Serialization {
        message: format!(
            "`{path}.single` must be `[Sequence A]` or `[SpecialToken, Sequence A]` with \
            `type_id` `0` but is `{single}`"
        ),
    })?;

    // The template name may differ from the spelling in the added vocabulary.
    let token = &template["special_tokens"][name];
    let mapping = token["ids"].as_array().zip(token["tokens"].as_array());
    let Some((ids, tokens)) = mapping.filter(|(ids, tokens)| {
        token["id"] == name
            && ids.len() == tokens.len()
            && ids.iter().all(|id| token_id_from_value(id).is_some())
            && tokens.iter().all(Value::is_string)
    }) else {
        return Err(TokenizerError::Serialization {
            message: format!("invalid token mapping for `{name}` in `{path}.special_tokens`"),
        });
    };

    let ([id], [Value::String(content)]) = (ids.as_slice(), tokens.as_slice()) else {
        return Err(TokenizerError::Serialization {
            message: format!("the template entry `{name}` must represent exactly one token"),
        });
    };

    let id = token_id_from_value(id).unwrap();
    if !entries.get(&id).is_some_and(|entry| entry.special && entry.content == *content) {
        return Err(TokenizerError::Serialization {
            message: format!("the template requires `{content}` to be a special added token with identifier `{id}`"),
        });
    }

    Ok(Some(id))
}

/// Returns the byte represented by a fallback token such as `<0xC3>`.
fn fallback_byte(content: &str) -> Option<u8> {
    let &[b'<', b'0', b'x', high, low, b'>'] = content.as_bytes() else {
        return None;
    };
    let high = char::from(high).to_digit(16)?;
    let low = char::from(low).to_digit(16)?;
    Some(((high << 4) | low) as u8)
}

/// Returns all spellings that [`fallback_byte`] recognizes for `byte`. Each hexadecimal letter can have either case.
fn fallback_spellings(byte: u8) -> impl Iterator<Item = [u8; 6]> {
    hexadecimal_digits(byte >> 4)
        .flat_map(move |high| hexadecimal_digits(byte & 0x0f).map(move |low| [b'<', b'0', b'x', high, low, b'>']))
}

/// Returns the distinct ASCII spellings of a hexadecimal digit with the given `value`.
fn hexadecimal_digits(value: u8) -> impl Iterator<Item = u8> {
    let digit = b"0123456789ABCDEF"[value as usize];
    once(digit).chain(digit.is_ascii_alphabetic().then(|| digit.to_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::fs::write;
    use std::ops::Range;
    use std::thread::spawn;

    use bitcannon::classify::classify;
    use bitcannon::{Span, bitcannon_qwen};
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use crate::tokenizers::tests::assert_streamed_encoding;

    use super::*;

    /// Returns the byte ranges of the single-digit CL100K splitter used by the encoder.
    fn single_digit_ranges(text: &str) -> Vec<Range<usize>> {
        let mut tags = vec![0; text.len()];
        classify(text.as_bytes(), &mut tags);
        let mut starts = vec![0; text.len().div_ceil(64)];
        let mut flags = vec![0; starts.len()];
        let mut spans = vec![Span::default(); text.len() + 1];
        let count = bitcannon_qwen(text.as_bytes(), &tags, &mut starts, &mut flags, &mut spans);
        spans[..count].iter().map(|span| span.range()).collect()
    }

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

    /// Returns a tokenizer that adds an `NFC` normalizer to [`definition`] and splits text with [`CL100K`]. Each byte
    /// without a token in that definition has a token whose identifier is `256` plus the byte.
    fn nfc_tokenizer() -> HuggingFaceTokenizer {
        modified_tokenizer(|definition| {
            definition["normalizer"] = json!({"type": "NFC"});
            definition["added_tokens"][2]["normalized"] = json!(false);
            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(CL100K);

            let vocabulary = definition["model"]["vocab"].as_object_mut().unwrap();
            for (byte, character) in BYTE_CHARACTERS.into_iter().enumerate() {
                vocabulary.entry(character.to_string()).or_insert(json!(256 + byte));
            }
        })
        .unwrap()
    }

    /// Returns a Unicode BPE definition with complete byte fallback and a start token.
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

    /// Returns the [`HuggingFaceTokenizer`] of [`unicode_definition`] after applying `modify` to that definition.
    fn modified_unicode_tokenizer(modify: impl FnOnce(&mut Value)) -> Result<HuggingFaceTokenizer, TokenizerError> {
        let mut definition = unicode_definition();
        modify(&mut definition);
        HuggingFaceTokenizer::from_json(&definition.to_string())
    }

    /// Returns each token with its range of bytes in the text. Checks that neither recording origins nor encoding a
    /// stream with any chunk length changes the tokens.
    #[allow(clippy::single_range_in_vec_init)]
    fn encode_with_origins(
        tokenizer: &HuggingFaceTokenizer,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Vec<(TokenId, Range<usize>)> {
        let (tokens, alignment) = tokenizer.encode_with_alignment(text, special_tokens).unwrap().into_parts();
        assert_eq!(tokenizer.encode(text, special_tokens), Ok(tokens.clone()));
        assert_streamed_encoding(tokenizer, text, special_tokens);
        let origins = (0..tokens.len()).map(|position| alignment.sources(&[position..position + 1]).unwrap().remove(0));
        tokens.into_iter().zip(origins).collect()
    }

    /// Returns each character of the decoded text with the tokens that it comes from. Checks that neither recording
    /// origins nor decoding a stream with any chunk length changes the text.
    #[allow(clippy::single_range_in_vec_init)]
    fn decode_with_origins(
        tokenizer: &HuggingFaceTokenizer,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Vec<(char, Vec<Range<usize>>)> {
        let (text, alignment) = tokenizer.decode_with_alignment(tokens, special_tokens).unwrap().into_parts();
        assert_eq!(tokenizer.decode(tokens, special_tokens), Ok(text.clone()));
        for chunk_length in 1..=tokens.len() {
            let mut decoder = tokenizer.decoder(special_tokens);
            let mut streamed = String::new();
            for chunk in tokens.chunks(chunk_length) {
                streamed.push_str(&decoder.process(chunk).unwrap());
            }
            streamed.push_str(&decoder.finish(&[]).unwrap());
            assert_eq!(streamed, text);
        }

        let origins = |start: usize, character: char| alignment.sources(&[start..start + character.len_utf8()]);
        text.char_indices()
            .map(|(start, character)| (character, origins(start, character).unwrap()))
            .collect()
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.encode("abc", SpecialTokenEncoding::Parse), Ok(vec![8]));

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
        assert_eq!(tokenizer.encode("<c>", SpecialTokenEncoding::Parse), Ok(vec![5, 2, 6]));

        // An empty prefix or suffix has no effect.
        let tokenizer = modified_tokenizer(|definition| {
            definition["model"]["continuing_subword_prefix"] = json!("");
            definition["model"]["end_of_word_suffix"] = json!("");
        })
        .unwrap();
        assert_eq!(tokenizer.encode("ca abc", SpecialTokenEncoding::Parse), Ok(vec![13, 9, 2]));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_unsupported_definitions() {
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["version"] = json!("2.0");
                definition["piece_normalizer"] = json!({"type": "PrefixSpace"});
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`piece_normalizer` must be `null` but is `{\"type\":\"PrefixSpace\"}`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["vocab"]["a".repeat(65536)] = json!(18)),
            Err(TokenizerError::Serialization { message })
                if message == "model token `18` exceeds the encoder limit of 65535 bytes",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["normalizer"] = json!({ "type": "Lowercase" })),
            Err(TokenizerError::Serialization { message })
                if message == "`normalizer` of type `Lowercase` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["normalizer"] = json!({ "type": "NFC" })),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[2].normalized` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["truncation"] = json!({ "max_length": 8 })),
            Err(TokenizerError::Serialization { message })
                if message == "`truncation` must be `null` but is `{\"max_length\":8}`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"] = Value::Null),
            Err(TokenizerError::Serialization { message }) if message == "`pre_tokenizer` must specify `ByteLevel`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"][1]["type"] = json!("Split")),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[1]` of type `Split` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"] = json!({ "type": "Whitespace" })),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer` of type `Whitespace` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0] = json!({ "type": "Digits" });
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0]` of type `Digits` is not supported",
        ));

        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"] = json!([{ "type": "ByteLevel" }, { "type": "Digits" }]);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[1]` of type `Digits` is not supported",
        ));

        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({ "String": " " });
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].pattern` must be a `Regex` pattern",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].behavior` must be `Isolated` but is `Removed`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"][0]["invert"] = json!(true)),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].invert` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][1].as_object_mut().unwrap().remove("use_regex");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[1].use_regex` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["decoder"] = Value::Null),
            Err(TokenizerError::Serialization { message }) if message == "`decoder` must specify `ByteLevel`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["decoder"] = json!({ "type": "WordPiece" })),
            Err(TokenizerError::Serialization { message })
                if message == "`decoder` of type `WordPiece` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["type"] = json!("Unigram")),
            Err(TokenizerError::Serialization { message }) if message == "`model` of type `Unigram` is not supported",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["dropout"] = json!(0.1)),
            Err(TokenizerError::Serialization { message }) if message == "`model.dropout` must be `null` but is `0.1`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["continuing_subword_prefix"] = json!("##")),
            Err(TokenizerError::Serialization { message })
                if message == "`model.continuing_subword_prefix` must be `null` but is `\"##\"`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["byte_fallback"] = json!(true)),
            Err(TokenizerError::Serialization { message })
                if message == "`model.byte_fallback` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][0]["lstrip"] = json!(true)),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[0].lstrip` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][0]["normalized"] = json!(true)),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[0].normalized` must be `false` but is `true`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_invalid_definitions() {
        assert!(matches!(
            HuggingFaceTokenizer::from_json("{"),
            Err(TokenizerError::Serialization { message })
                if message == "EOF while parsing an object at line 1 column 1",
        ));
        assert!(matches!(
            HuggingFaceTokenizer::from_json("[]"),
            Err(TokenizerError::Serialization { message }) if message.contains("expected a map"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["post_processor"] = json!({ "type": "TemplateProcessing" })),
            Err(TokenizerError::Serialization { message }) if message == "`post_processor.single` must be an array",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["decoder"] = json!({})),
            Err(TokenizerError::Serialization { message }) if message == "`decoder.type` must be a string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"] = json!([])),
            Err(TokenizerError::Serialization { message }) if message == "`model` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"] = json!({})),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers` must be a non-empty array",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!("a")),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].pattern` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("(");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].pattern` is not a valid regular expression: Parsing \
                    error at position 1: Opening parenthesis without closing parenthesis",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!(123)),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].behavior` must be a string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0].as_object_mut().unwrap().remove("invert");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`pre_tokenizer.pretokenizers[0].invert` must be a boolean",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["padding"] = json!(false)),
            Err(TokenizerError::Serialization { message }) if message == "`padding` must be an object or `null`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["dropout"] = json!("none")),
            Err(TokenizerError::Serialization { message }) if message == "`model.dropout` must be a number or `null`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["ignore_merges"] = json!("yes")),
            Err(TokenizerError::Serialization { message }) if message == "`model.ignore_merges` must be a boolean",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["vocab"] = json!([])),
            Err(TokenizerError::Serialization { message }) if message == "`model.vocab` must be an object",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["vocab"]["d"] = json!(-1)),
            Err(TokenizerError::Serialization { message })
                if message == "`model.vocab` maps `d` to `-1`, which does not fit in `usize`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["vocab"]["d"] = json!(0)),
            Err(TokenizerError::Serialization { message }) if message == "the vocabulary maps both `a` and `d` to `0`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"] = json!({})),
            Err(TokenizerError::Serialization { message }) if message.contains("merges"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"] = Value::Null),
            Err(TokenizerError::Serialization { message }) if message.contains("merges"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!("Ã © ©")),
            Err(TokenizerError::Serialization { message }) if message.contains("merge"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!(["c", "a", "b"])),
            Err(TokenizerError::Serialization { message }) if message.contains("merge"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!(["d", "a"])),
            Err(TokenizerError::Serialization { message })
                if message == "`model.merges[3]` refers to `d`, which is not in `model.vocab`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["model"]["merges"][3] = json!(["b", "a"])),
            Err(TokenizerError::Serialization { message }) if message.contains("`ba`"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"] = json!({})),
            Err(TokenizerError::Serialization { message }) if message.contains("`added_tokens`"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][0] = json!(1)),
            Err(TokenizerError::Serialization { message }) if message.contains("added token"),
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["id"] = json!("16")),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[1].id` must be a non-negative integer that fits in `usize`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["content"] = json!("")),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[1].content` must be a non-empty string",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["lstrip"] = json!(123)),
            Err(TokenizerError::Serialization { message }) if message == "`added_tokens[1].lstrip` must be a boolean",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["id"] = json!(15)),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[1]` reuses the identifier `15` of added token `<c>`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["id"] = json!(3)),
            Err(TokenizerError::Serialization { message })
                if message == "the vocabulary maps both `<c>!` and `Ġ` to `3`",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["content"] = json!("<c>")),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[1]` repeats the content `<c>` of an earlier added token",
        ));
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][1]["content"] = json!("ab")),
            Err(TokenizerError::Serialization { message })
                if message == "the added token `ab` conflicts with its identifier in `model.vocab`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_unicode() {
        // The normalizer and decoder agree on the space marker. A split on spaces would have nothing left to match.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["normalizer"]["content"] = json!("_");
            definition["pre_tokenizer"] = Value::Null;
            definition["decoder"]["decoders"][0]["pattern"]["String"] = json!("_");
            definition["model"]["vocab"]["_"] = json!(261);
            definition["model"]["unk_token"] = Value::Null;
            definition["model"]["fuse_unk"] = json!(false);
        })
        .unwrap();
        assert_eq!(tokenizer.encode(" aé", SpecialTokenEncoding::Literal), Ok(vec![261, 257, 0xc3, 0xa9]));
        assert_eq!(tokenizer.decode(&[261, 257, 0xc3, 0xa9], SpecialTokenDecoding::Keep), Ok(" aé".to_string()));

        // Replacement also applies to token strings that would otherwise be fallback bytes.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["normalizer"]["content"] = json!("A");
            definition["decoder"]["decoders"][0]["pattern"]["String"] = json!("A");
            definition["model"]["unk_token"] = json!("[UNK]");
        })
        .unwrap();
        assert_eq!(tokenizer.encode("é", SpecialTokenEncoding::Literal), Ok(vec![0xc3, 0xa9]));
        assert_eq!(tokenizer.decode(&[0xc3, 0xa9], SpecialTokenDecoding::Keep), Ok("\u{fffd}<0x 9>".to_string()));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_unicode_errors() {
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["normalizer"]["pattern"] = json!(7)),
            Err(TokenizerError::Serialization { message }) if message == "`normalizer.pattern` must be an object",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["normalizer"]["content"] = json!("__")),
            Err(TokenizerError::Serialization { message })
                if message == "`normalizer.content` must be a single character other than a space",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["pre_tokenizer"] = json!(false)),
            Err(TokenizerError::Serialization { message }) if message == "`pre_tokenizer` must be an object",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["pre_tokenizer"]["behavior"] = json!("Unknown")),
            Err(TokenizerError::Serialization { message }) if message.contains("unknown split behavior"),
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["decoder"] = json!([])),
            Err(TokenizerError::Serialization { message }) if message == "`decoder` must be an object",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["decoder"]["decoders"] = Value::Null),
            Err(TokenizerError::Serialization { message }) if message == "`decoder.decoders` must be an array",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["normalizer"]["content"] = json!("_")),
            Err(TokenizerError::Serialization { message })
                if message == "`decoder` must replace `_` with a space before `ByteFallback` and `Fuse`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["model"]["unk_token"] = json!(1)),
            Err(TokenizerError::Serialization { message }) if message == "`model.unk_token` must be a string or `null`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["model"]["byte_fallback"] = json!(false)),
            Err(TokenizerError::Serialization { message })
                if message == "`model.byte_fallback` must be `true` but is `false`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["model"]["ignore_merges"] = json!(true)),
            Err(TokenizerError::Serialization { message })
                if message == "`model.ignore_merges` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                let added_token = json!({"content": "a", "id": 257, "normalized": true, "special": false});
                definition["added_tokens"].as_array_mut().unwrap().push(added_token);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`added_tokens[1].normalized` must be `false` but is `true`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                definition["model"]["vocab"].as_object_mut().unwrap().remove("<0x01>");
            }),
            Err(TokenizerError::Serialization { message })
                if message == "byte fallback requires an ordinary token for every byte",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_json_template_errors() {
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                definition["post_processor"]["single"][0]["SpecialToken"]["type_id"] = json!(1);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`post_processor.single` must be `[Sequence A]` or `[SpecialToken, Sequence A]` with \
                    `type_id` `0` but is `[{\"SpecialToken\":{\"id\":\"<bos>\",\"type_id\":1}},\
                    {\"Sequence\":{\"id\":\"A\",\"type_id\":0}}]`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                definition["post_processor"]["special_tokens"]["<bos>"]["tokens"] = json!([]);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "invalid token mapping for `<bos>` in `post_processor.special_tokens`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                let start = &mut definition["post_processor"]["special_tokens"]["<bos>"];
                start["ids"] = json!([259, 259]);
                start["tokens"] = json!(["<bos>", "<bos>"]);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "the template entry `<bos>` must represent exactly one token",
        ));

        // A sequence must have a template after its only `ByteLevel` step.
        for steps in [
            json!(null),
            json!([{"type": "ByteLevel"}]),
            json!([{"type": "TemplateProcessing"}, {"type": "ByteLevel"}]),
        ] {
            assert!(matches!(
                modified_tokenizer(|definition| {
                    definition["post_processor"] = json!({"type": "Sequence", "processors": steps});
                }),
                Err(TokenizerError::Serialization { message })
                    if message == "`post_processor.processors` must be a `ByteLevel` step followed by a \
                        `TemplateProcessing` step",
            ));
        }
        assert!(matches!(
            modified_tokenizer(|definition| {
                let steps = json!([{"type": "ByteLevel"}, {"type": "BertProcessing"}]);
                definition["post_processor"] = json!({"type": "Sequence", "processors": steps});
            }),
            Err(TokenizerError::Serialization { message })
                if message == "`post_processor.processors[1]` of type `BertProcessing` is not supported",
        ));

        assert!(matches!(
            modified_unicode_tokenizer(|definition| definition["added_tokens"] = json!([])),
            Err(TokenizerError::Serialization { message })
                if message == "the template requires `<bos>` to be a special added token with identifier `259`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                let other = json!({"content": "<other>", "id": 261, "special": true});
                definition["added_tokens"].as_array_mut().unwrap().push(other);
                definition["post_processor"]["special_tokens"]["<bos>"]["ids"] = json!([261]);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "the template requires `<bos>` to be a special added token with identifier `261`",
        ));
        assert!(matches!(
            modified_unicode_tokenizer(|definition| {
                definition["added_tokens"][0]["special"] = json!(false);
                definition["added_tokens"][0]["normalized"] = json!(false);
            }),
            Err(TokenizerError::Serialization { message })
                if message == "the template requires `<bos>` to be a special added token with identifier `259`",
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
        assert_eq!(tokenizer.encode("abc", SpecialTokenEncoding::Parse), Ok(vec![7, 2]));
        assert_eq!(tokenizer.decode(&[7, 2], SpecialTokenDecoding::Skip), Ok("c".to_string()));

        // Neither direct vocabulary lookup nor a merge may produce a special identifier in literal mode.
        assert_eq!(tokenizer.encode("ab", SpecialTokenEncoding::Literal), Ok(vec![0, 1]));
        assert_eq!(tokenizer.encode("aba", SpecialTokenEncoding::Literal), Ok(vec![0, 1, 0]));

        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][1]["id"] = json!(0);
            definition["added_tokens"][1]["content"] = json!("a");
        })
        .unwrap();
        assert!(matches!(
            tokenizer.encode("a", SpecialTokenEncoding::Literal),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x61`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_from_file() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        write(&path, definition().to_string()).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(&path).unwrap();
        assert_eq!(tokenizer.encode(" ab", SpecialTokenEncoding::Parse), Ok(vec![9]));
        directory.close().unwrap();

        let error = read_to_string(&path).unwrap_err();
        assert!(matches!(
            HuggingFaceTokenizer::from_file(&path),
            Err(TokenizerError::Io { path: error_path, message })
                if error_path == path.display().to_string() && message == error.to_string(),
        ));
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init)]
    fn test_hugging_face_tokenizer_with_special_tokens() {
        // The first added token stays special, and the others match in different passes until they become special.
        let tokenizer =
            modified_tokenizer(|definition| definition["added_tokens"][1]["special"] = json!(false)).unwrap();
        let text = "abc<c>! ab<b><c>";
        assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Literal), Ok(vec![8, 16, 9, 17, 5, 2, 6]));
        assert_eq!(tokenizer.decode(&[8, 16, 17, 15], SpecialTokenDecoding::Skip), Ok("abc<c>!<b>".to_string()));

        let flagged_tokenizer = tokenizer.clone().with_special_tokens(&["<c>!", "<b>", "<c>"]).unwrap();
        assert_eq!(tokenizer.special_token_id("<b>"), None);
        assert_eq!(flagged_tokenizer.special_token_id("<b>"), Some(17));
        assert_eq!(
            encode_with_origins(&flagged_tokenizer, text, SpecialTokenEncoding::Literal),
            &[
                (8, 0..3),
                (5, 3..4),
                (2, 4..5),
                (6, 5..6),
                (4, 6..7),
                (9, 7..10),
                (5, 10..11),
                (1, 11..12),
                (6, 12..13),
                (5, 13..14),
                (2, 14..15),
                (6, 15..16),
            ],
        );
        assert_eq!(
            encode_with_origins(&flagged_tokenizer, text, SpecialTokenEncoding::Parse),
            &[(8, 0..3), (16, 3..7), (9, 7..10), (17, 10..13), (15, 13..16)],
        );
        assert_eq!(
            decode_with_origins(&flagged_tokenizer, &[7, 16, 17, 15, 2], SpecialTokenDecoding::Skip),
            &[('a', vec![0..1]), ('b', vec![0..1]), ('c', vec![4..5])],
        );
        assert_eq!(
            flagged_tokenizer.decode(&[8, 16, 17, 15], SpecialTokenDecoding::Keep),
            Ok("abc<c>!<b><c>".to_string()),
        );

        // Tokens that are not in the list keep their meaning.
        let tokenizer = tokenizer.with_special_tokens(&["<b>"]).unwrap();
        assert_eq!(tokenizer.encode("<c>!<b>", SpecialTokenEncoding::Literal), Ok(vec![16, 5, 1, 6]));
        assert_eq!(tokenizer.encode("<c><b>", SpecialTokenEncoding::Parse), Ok(vec![15, 17]));

        // An added token can be a character that the model lacks or that the file already flags as special.
        let tokenizer = modified_tokenizer(|definition| {
            let tokens = definition["added_tokens"].as_array_mut().unwrap();
            tokens.push(json!({"content": "z", "id": 18, "special": false}));
            tokens.push(json!({"content": "!", "id": 4, "special": true}));
        })
        .unwrap();
        assert_eq!(tokenizer.encode("z", SpecialTokenEncoding::Literal), Ok(vec![18]));
        let tokenizer = tokenizer.with_special_tokens(&["z", "!"]).unwrap();
        assert_eq!(tokenizer.encode("z!", SpecialTokenEncoding::Parse), Ok(vec![18, 4]));
        assert!(matches!(
            tokenizer.encode("z", SpecialTokenEncoding::Literal),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x7a`",
        ));

        // Unicode BPE follows the same rules.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            let tokens = definition["added_tokens"].as_array_mut().unwrap();
            tokens.push(json!({"content": "<a>", "id": 261, "special": false, "normalized": false}));
        })
        .unwrap();
        assert_eq!(tokenizer.encode("<a> a", SpecialTokenEncoding::Literal), Ok(vec![261, 258]));
        let tokenizer = tokenizer.with_special_tokens(&["<a>"]).unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "<a> a", SpecialTokenEncoding::Literal),
            &[(0x3c, 0..1), (257, 1..2), (0x3e, 2..3), (258, 3..5)],
        );
        assert_eq!(encode_with_origins(&tokenizer, "<a> a", SpecialTokenEncoding::Parse), &[(261, 0..3), (258, 3..5)]);
    }

    #[test]
    fn test_hugging_face_tokenizer_with_special_tokens_errors() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert!(matches!(
            tokenizer.clone().with_special_tokens(&["<b>", "<d>"]),
            Err(TokenizerError::InvalidSpecialToken { token, message })
                if token == "<d>" && message == "the vocabulary does not contain it",
        ));

        // Merges can produce a token of the model, even if it is also an added token.
        assert!(matches!(
            tokenizer.with_special_tokens(&["ab"]),
            Err(TokenizerError::InvalidSpecialToken { token, message })
                if token == "ab" && message == "the BPE model contains it",
        ));
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][2] = json!({"content": "ab", "id": 7, "special": false});
        });
        assert!(matches!(
            tokenizer.unwrap().with_special_tokens(&["ab"]),
            Err(TokenizerError::InvalidSpecialToken { token, message })
                if token == "ab" && message == "the BPE model contains it",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_with_segment_cache() {
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert!(tokenizer.segment_cache.is_none());

        let tokenizer = tokenizer.with_segment_cache(4096);
        let other = tokenizer.clone();
        let text = " a".repeat(128);
        let mode = SpecialTokenEncoding::Parse;
        assert_eq!(other.encode(&text, mode), Ok(vec![258; 128]));
        let cache = tokenizer.segment_cache.as_ref().unwrap();
        assert!(cache.lock().unwrap().entries.contains(text.as_str()));
        assert_eq!(other.encode(" a", mode), Ok(vec![258]));

        // A hit after an added token still needs origins at the new offset.
        let (tokens, alignment) = tokenizer.encode_with_alignment(&format!("<bos>{text}"), mode).unwrap().into_parts();
        assert_eq!(tokens[0], 259);
        assert_eq!(tokens[1..], [258; 128]);
        assert_eq!(alignment.sources(from_ref(&(1..2))).unwrap(), from_ref(&(5..7)));

        // The cached final token of a complete segment must stay pending in an incomplete stream.
        let mut encoder = tokenizer.encoder(mode);
        assert_eq!(encoder.process(&text), Ok(vec![258; 127]));
        assert_eq!(encoder.finish(""), Ok(vec![258]));
        assert_eq!(cache.lock().unwrap().entries.len(), 1);

        assert!(other.with_segment_cache(0).segment_cache.is_none());
        let tokenizer = tokenizer.with_segment_cache(4096);
        assert!(tokenizer.segment_cache.unwrap().lock().unwrap().entries.is_empty());
    }

    #[test]
    fn test_hugging_face_tokenizer_with_segment_cache_nfc() {
        // The keys are the original segments. A decomposed accent spans more input bytes than the composed one.
        let tokenizer = nfc_tokenizer().with_segment_cache(4096);
        let text = "e\u{301}".repeat(128);
        let mode = SpecialTokenEncoding::Literal;
        assert_eq!(tokenizer.encode(&text, mode), Ok(vec![12; 128]));
        let encoded = tokenizer.encode_with_alignment(&text, mode).unwrap();
        assert_eq!(encoded.output(), &[12; 128]);
        assert_eq!(encoded.alignment().sources(from_ref(&(127..128))).unwrap(), from_ref(&(381..384)));
    }

    #[test]
    fn test_hugging_face_tokenizer_start_token() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.start_token(), None);
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(tokenizer.start_token(), Some(259));

        // Encoding never adds the start token itself.
        assert_eq!(tokenizer.encode(" aé", SpecialTokenEncoding::Literal), Ok(vec![258, 0xc3, 0xa9]));
        assert_eq!(tokenizer.encode("<bos>", SpecialTokenEncoding::Parse), Ok(vec![259]));

        // The template can also have no start token.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["post_processor"]["single"] = json!([{"Sequence": {"id": "A", "type_id": 0}}]);
        })
        .unwrap();
        assert_eq!(tokenizer.start_token(), None);

        // A symbolic template key can refer to a token that occurs only in `added_tokens`.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][0]["content"] = json!("<s>");
            definition["post_processor"] = json!({
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "BOS", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "special_tokens": {"BOS": {"id": "BOS", "ids": [15], "tokens": ["<s>"]}},
            });
        })
        .unwrap();
        assert_eq!(tokenizer.start_token(), Some(15));

        // The template can follow a `ByteLevel` step.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            let template = definition["post_processor"].take();
            definition["post_processor"] = json!({"type": "Sequence", "processors": [{"type": "ByteLevel"}, template]});
        })
        .unwrap();
        assert_eq!(tokenizer.start_token(), Some(259));
    }

    #[test]
    fn test_hugging_face_tokenizer_append_tokens_mismatched_spelling() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        let mut encoded = Vec::new();
        tokenizer.encoder.encode_into("!ab", &EncodeOptions::no_specials(), &mut encoded).unwrap();

        // Substitute an equal-width token after an exact match. Replaying the segment must keep earlier origins
        // and record the matching prefix only once, even when the mismatch falls inside a merged token.
        let mut tokens = vec![0, 7];
        let mut origins = vec![0..1, 1..3];
        assert!(matches!(
            tokenizer.append_tokens("!ac", 3, &encoded, &mut tokens, Some(&mut origins)),
            Err(TokenizerError::Encoding { message })
                if message == "the tokens of `!ac` do not match the input at byte `5`",
        ));
        assert_eq!(tokens, vec![0, 7, 4, 7]);
        assert_eq!(origins, vec![0..1, 1..3, 3..4]);

        // Even a later missing byte takes precedence over the mismatch.
        tokenizer.encoder.encode_into("x", &EncodeOptions::no_specials(), &mut encoded).unwrap();
        assert!(matches!(
            tokenizer.append_tokens("!acx", 3, &encoded, &mut Vec::new(), Some(&mut Vec::new())),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x78`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_vocabulary_size() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 18);

        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"] = json!([]);
            definition["model"]["vocab"] = json!({});
            definition["model"]["merges"] = json!([]);
        })
        .unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 0);
    }

    #[test]
    fn test_hugging_face_tokenizer_vocabulary_size_sparse() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["model"]["vocab"]["d"] = json!(TokenId::MAX - 2);
            definition["added_tokens"][2]["id"] = json!(TokenId::MAX - 1);
        })
        .unwrap();
        assert_eq!(tokenizer.vocabulary_size(), usize::MAX);
        assert_eq!(tokenizer.token(TokenId::MAX - 2), Some("d"));
        assert_eq!(tokenizer.token(TokenId::MAX - 1), Some("<b>"));
        assert_eq!(tokenizer.token(17), None);
        assert_eq!(
            tokenizer.encode("d<b>", SpecialTokenEncoding::Literal),
            Ok(vec![TokenId::MAX - 2, TokenId::MAX - 1]),
        );

        // The vocabulary size must be one greater than the largest identifier.
        assert!(matches!(
            modified_tokenizer(|definition| definition["added_tokens"][2]["id"] = json!(TokenId::MAX)),
            Err(TokenizerError::Serialization { message })
                if message == format!("token identifier `{}` makes the vocabulary size overflow", TokenId::MAX),
        ));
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
    fn test_hugging_face_tokenizer_token_ids_for_bytes() {
        let tokenizer = modified_tokenizer(|definition| definition["model"]["vocab"]["<0xC3>"] = json!(18)).unwrap();
        assert_eq!(tokenizer.token_ids_for_bytes("Ġab".as_bytes()).collect::<Vec<_>>(), vec![9]);
        assert_eq!(tokenizer.token_ids_for_bytes(b"<0xC3>").collect::<Vec<_>>(), vec![18]);
        assert_eq!(tokenizer.token_ids_for_bytes(b" ab").next(), None);
        assert_eq!(tokenizer.token_ids_for_bytes(&[0xc3]).next(), None);

        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["model"]["vocab"]["<0xAb>"] = json!(261);
            definition["model"]["vocab"]["<0xaB>"] = json!(262);
            definition["model"]["vocab"]["<0xab>"] = json!(263);
        })
        .unwrap();

        // The letter and its fallback token have the same bytes. The spelling of the fallback token is a string key.
        let mut ids = tokenizer.token_ids_for_bytes(b"a").collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, vec![0x61, 257]);
        assert_eq!(tokenizer.token_ids_for_bytes(b"<0x61>").next(), None);
        assert_eq!(tokenizer.token_id("<0x61>"), Some(0x61));

        // Every combination of upper and lowercase hexadecimal digits can occur in the same vocabulary.
        let mut ids = tokenizer.token_ids_for_bytes(&[0xab]).collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, vec![0xab, 261, 262, 263]);
    }

    #[test]
    fn test_hugging_face_tokenizer_token() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.token(9), Some("Ġab"));
        assert_eq!(tokenizer.token(16), Some("<c>!"));
        assert_eq!(tokenizer.token(18), None);
    }

    #[test]
    fn test_hugging_face_tokenizer_token_with_special_flag() {
        let tokenizer = modified_tokenizer(|definition| definition["added_tokens"][0]["id"] = json!(1000)).unwrap();
        assert_eq!(tokenizer.token_with_special_flag(9), Some(("Ġab", false)));
        assert_eq!(tokenizer.token_with_special_flag(15), None);
        assert_eq!(tokenizer.token_with_special_flag(17), Some(("<b>", false)));
        assert_eq!(tokenizer.token_with_special_flag(1000), Some(("<c>", true)));
    }

    #[test]
    fn test_hugging_face_tokenizer_token_bytes() {
        let tokenizer = modified_tokenizer(|definition| definition["model"]["vocab"]["<0xC3>"] = json!(18)).unwrap();
        assert_eq!(tokenizer.token_bytes(9), Some("Ġab".as_bytes()));
        assert_eq!(tokenizer.token_bytes(18), Some(b"<0xC3>".as_slice()));
        assert_eq!(tokenizer.token_bytes(19), None);

        // Only Unicode BPE interprets fallback tokens as single bytes.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(tokenizer.token_bytes(258), Some("▁a".as_bytes()));
        assert_eq!(tokenizer.token_bytes(259), Some(b"<bos>".as_slice()));
        for byte in 0..=u8::MAX {
            assert_eq!(tokenizer.token_bytes(TokenId::from(byte)), Some([byte].as_slice()));
        }
    }

    #[test]
    fn test_hugging_face_tokenizer_is_special_token() {
        let tokenizer = modified_tokenizer(|definition| definition["added_tokens"][0]["id"] = json!(1000)).unwrap();
        assert!(tokenizer.is_special_token(1000));
        assert!(!tokenizer.is_special_token(15));
        assert!(!tokenizer.is_special_token(17));
        assert!(!tokenizer.is_special_token(TokenId::MAX));

        // Two spellings of the same byte can decode identically even though only the added token is special.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            let special = json!({"id": 261, "content": "<0xff>", "special": true});
            definition["added_tokens"].as_array_mut().unwrap().push(special);
        })
        .unwrap();
        assert_eq!(tokenizer.decode(&[261], SpecialTokenDecoding::Keep), Ok("\u{fffd}".to_string()));
        assert_eq!(tokenizer.decode(&[261], SpecialTokenDecoding::Skip), Ok(String::new()));
        assert!(tokenizer.is_special_token(261));
        assert!(!tokenizer.is_special_token(0xff));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.encode("", SpecialTokenEncoding::Parse), Ok(vec![]));

        // Added tokens split the text before pre-tokenization, preferring the longest content at a position.
        assert_eq!(tokenizer.encode("abc<c>! ab<b>é", SpecialTokenEncoding::Parse), Ok(vec![8, 16, 9, 17, 12]),);
        assert_eq!(tokenizer.encode("<c><c>", SpecialTokenEncoding::Parse), Ok(vec![15, 15]));

        // Pieces in the vocabulary map directly to their tokens, and the others are merged by rank.
        assert_eq!(tokenizer.encode("ca", SpecialTokenEncoding::Parse), Ok(vec![13]));
        assert_eq!(tokenizer.encode(" abc", SpecialTokenEncoding::Parse), Ok(vec![9, 2]));
        assert_eq!(tokenizer.encode("ab  !", SpecialTokenEncoding::Parse), Ok(vec![7, 3, 3, 4]));

        // Unicode BPE matches special tokens before it replaces the spaces of the remaining text.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(tokenizer.encode("<bos> a", SpecialTokenEncoding::Parse), Ok(vec![259, 258]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_normalized_added_tokens() {
        let tokenizer =
            modified_tokenizer(|definition| definition["added_tokens"][2]["content"] = json!("<c>!a")).unwrap();

        // A longer normalized token cannot cross a match from the first pass.
        assert_eq!(tokenizer.encode("<c>!a", SpecialTokenEncoding::Parse), Ok(vec![16, 0]));
        assert_eq!(tokenizer.encode("<c>!a", SpecialTokenEncoding::Literal), Ok(vec![17]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_literal_special_tokens() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();

        // Special token contents are tokenized as text, while added tokens that are not special are still matched.
        assert_eq!(
            tokenizer.encode("abc<c>! ab<b>é", SpecialTokenEncoding::Literal),
            Ok(vec![8, 5, 2, 6, 4, 9, 17, 12]),
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_without_ignoring_merges() {
        let tokenizer = modified_tokenizer(|definition| definition["model"]["ignore_merges"] = json!(false)).unwrap();
        assert_eq!(tokenizer.encode("ca abc", SpecialTokenEncoding::Parse), Ok(vec![2, 0, 9, 2]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_legacy_merges() {
        // `#version` inside a JSON merge list is a token, even though it starts a header in a merges file.
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"] = definition["pre_tokenizer"]["pretokenizers"][1].clone();
            definition["model"]["ignore_merges"] = json!(false);
            definition["model"]["vocab"] = json!({
                "#": 0, "v": 1, "e": 2, "r": 3, "s": 4, "i": 5, "o": 6, "n": 7,
                "#v": 8, "#ve": 9, "#ver": 10, "#vers": 11, "#versi": 12, "#versio": 13,
                "#version": 14, "#versions": 18,
            });
            definition["model"]["merges"] =
                json!(["# v", "#v e", "#ve r", "#ver s", "#vers i", "#versi o", "#versio n", "#version s"]);
        })
        .unwrap();
        assert_eq!(tokenizer.encode("#versions", SpecialTokenEncoding::Literal), Ok(vec![18]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_byte_level_pre_tokenizer() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"] = definition["pre_tokenizer"]["pretokenizers"][1].clone();
        })
        .unwrap();
        assert_eq!(tokenizer.encode("ab ab", SpecialTokenEncoding::Parse), Ok(vec![7, 9]));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_digit_limits() {
        // With direct matches, each group of digits becomes a single token. A custom digit limit must survive even
        // when the rest of the pattern matches a built-in splitter.
        for (version, limit, text, expected, delegated) in [
            ("1.0", "", "111", vec![18, 18, 18], true),
            ("1.0", "{1,2}", "111", vec![19, 18], false),
            ("1.0", "{1,3}", "1111", vec![20, 18], true),
            ("1.0", "+", "1111", vec![21], false),
            ("2.0", "", "111", vec![18, 18, 18], false),
        ] {
            let tokenizer = modified_tokenizer(|definition| {
                definition["version"] = json!(version);
                let split = &mut definition["pre_tokenizer"]["pretokenizers"][0];
                split["pattern"]["Regex"] = json!(CL100K.replace("{1,3}", limit));
                for count in 1..=4 {
                    definition["model"]["vocab"]["1".repeat(count)] = json!(17 + count);
                }
            })
            .unwrap();
            let EncodingScheme::ByteLevel(byte_level) = &tokenizer.encoding_scheme else { unreachable!() };
            let mut pieces = Vec::new();
            assert_eq!(byte_level.split(text, true, &mut pieces), Ok(text.len()));
            assert_eq!(pieces.is_empty(), delegated);
            assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Literal), Ok(expected));
            assert_streamed_encoding(&tokenizer, "11<c>111", SpecialTokenEncoding::Literal);
            assert_streamed_encoding(&tokenizer, "11<c>111", SpecialTokenEncoding::Parse);
        }
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_long_segment() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(CL100K.replace("{1,3}", ""));
        })
        .unwrap();

        // The last " ab" crosses the whitespace check's window boundary. The final chunk completes the word
        // and supplies the added token that closes the segment.
        let text = format!("{}<c>!", " ab".repeat(166_667));
        let (tokens, alignment) =
            tokenizer.encode_with_alignment(&text, SpecialTokenEncoding::Parse).unwrap().into_parts();
        assert_eq!(tokens.len(), 166_668);
        assert!(tokens[..166_667].iter().all(|&id| id == 9));
        assert_eq!(tokens[166_667], 16);
        assert_eq!(alignment.sources(from_ref(&(166_666..166_667))).unwrap(), from_ref(&(499_998..500_001)));
        assert_eq!(alignment.sources(from_ref(&(166_667..166_668))).unwrap(), from_ref(&(500_001..500_005)));

        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        let mut streamed = encoder.process(&text[..500_000]).unwrap();
        streamed.extend(encoder.finish(&text[500_000..]).unwrap());
        assert_eq!(streamed, tokens);
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_long_whitespace() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(CL100K.replace("{1,3}", ""));
        })
        .unwrap();
        for length in [500_000, 500_001] {
            let tokens = tokenizer.encode(&" ".repeat(length), SpecialTokenEncoding::Literal).unwrap();
            assert_eq!(tokens.len(), length);
            assert!(tokens.iter().all(|&id| id == 3));
        }

        // A complete segment can exceed the stack limit even though its individual characters are easy to encode.
        assert!(matches!(
            tokenizer.encode(&" ".repeat(1_000_100), SpecialTokenEncoding::Literal),
            Err(TokenizerError::Encoding { message })
                if message == "the `Split` pre-tokenizer pattern failed: Error executing regex: \
                               Max stack size exceeded for backtracking",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_errors() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert!(matches!(
            tokenizer.encode("abx", SpecialTokenEncoding::Parse),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x78`",
        ));

        // Patterns that backtrack excessively fail instead of running for an unbounded amount of time.
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("(?:a(?=a)|a)*c");
        })
        .unwrap();
        assert!(matches!(
            tokenizer.encode(&"a".repeat(18), SpecialTokenEncoding::Parse),
            Err(TokenizerError::Encoding { message })
                if message == "the `Split` pre-tokenizer pattern failed: Error executing regex: Max limit for \
                    backtracking count exceeded",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_byte_level() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(encode_with_origins(&tokenizer, "", SpecialTokenEncoding::Parse), vec![]);

        // `Ġ` takes two bytes in the vocabulary but one in the text. A repeated piece keeps its own position.
        assert_eq!(
            encode_with_origins(&tokenizer, "ab ab  !é", SpecialTokenEncoding::Parse),
            vec![(7, 0..2), (9, 2..5), (3, 5..6), (3, 6..7), (4, 7..8), (12, 8..10)],
        );

        // Without its merge `é` splits into two bytes, and without direct matches `ca` splits into two characters.
        let tokenizer = modified_tokenizer(|definition| {
            definition["model"]["ignore_merges"] = json!(false);
            definition["model"]["merges"].as_array_mut().unwrap().pop();
        })
        .unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "ca abcé", SpecialTokenEncoding::Parse),
            vec![(2, 0..1), (0, 1..2), (9, 2..5), (2, 5..6), (10, 6..7), (11, 7..8)],
        );

        // The Hugging Face encoder splits the text itself if the pattern is one of its own.
        let tokenizer = modified_tokenizer(|definition| {
            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(CL100K);
        })
        .unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "ab ab!", SpecialTokenEncoding::Parse),
            vec![(7, 0..2), (9, 2..5), (4, 5..6)],
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_added_tokens() {
        // The second pass matches the normalized token `<b>` between the matches of the first.
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "abc<c>! ab<b>é<c>", SpecialTokenEncoding::Parse),
            vec![(8, 0..3), (16, 3..7), (9, 7..10), (17, 10..13), (12, 13..15), (15, 15..18)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "ab<c><b>", SpecialTokenEncoding::Literal),
            vec![(7, 0..2), (5, 2..3), (2, 3..4), (6, 4..5), (17, 5..8)],
        );

        // A longer normalized token only matches if the first pass leaves its text alone.
        let tokenizer =
            modified_tokenizer(|definition| definition["added_tokens"][2]["content"] = json!("<c>!a")).unwrap();
        assert_eq!(encode_with_origins(&tokenizer, "<c>!a", SpecialTokenEncoding::Parse), vec![(16, 0..4), (0, 4..5)],);
        assert_eq!(encode_with_origins(&tokenizer, "<c>!a", SpecialTokenEncoding::Literal), vec![(17, 0..5)],);

        // An added token can share the identifier of a model token that represents text of another length.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][2] = json!({"id": 3, "content": "Ġ", "special": false});
        })
        .unwrap();
        assert_eq!(encode_with_origins(&tokenizer, "Ġ ", SpecialTokenEncoding::Parse), vec![(3, 0..2), (3, 2..3)],);
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_nfc() {
        // The composed `é` comes from `e` and its accent. Unchanged text keeps its own bytes, even inside a character.
        let tokenizer = nfc_tokenizer();
        assert_eq!(
            encode_with_origins(&tokenizer, "abe\u{301} aÅ", SpecialTokenEncoding::Parse),
            vec![(7, 0..2), (12, 2..5), (3, 5..6), (0, 6..7), (10, 7..8), (0x185, 8..9)],
        );

        // If several tokens encode a character that replaces others, each of them comes from all of the others.
        assert_eq!(
            encode_with_origins(&tokenizer, "a\u{212b}", SpecialTokenEncoding::Parse),
            vec![(0, 0..1), (10, 1..4), (0x185, 1..4)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "\u{1100}\u{1161}\u{11a8}a", SpecialTokenEncoding::Parse),
            vec![(0x1ea, 0..9), (0x1b0, 0..9), (0x181, 0..9), (0, 9..10)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "b\u{302}\u{316}b", SpecialTokenEncoding::Parse),
            vec![(1, 0..1), (0x1cc, 1..5), (0x196, 1..5), (0x1cc, 1..5), (0x182, 1..5), (1, 5..6)],
        );

        // Added tokens match the original text, so a mark cannot combine with their last character. In literal text, it
        // combines with `>` to `≯`.
        assert_eq!(
            encode_with_origins(&tokenizer, "e\u{301}<c>\u{338}<b>\u{338}", SpecialTokenEncoding::Parse),
            vec![(12, 0..3), (15, 3..6), (0x1cc, 6..7), (0x1b8, 7..8), (17, 8..11), (0x1cc, 11..12), (0x1b8, 12..13)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "<c>\u{338}", SpecialTokenEncoding::Literal),
            vec![(5, 0..1), (2, 1..2), (0x1e2, 2..5), (0x189, 2..5), (0x1af, 2..5)],
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_sparse_identifiers() {
        let tokenizer = modified_tokenizer(|definition| {
            definition["model"]["vocab"]["d"] = json!(TokenId::MAX - 2);
            definition["added_tokens"][2]["id"] = json!(TokenId::MAX - 1);
        })
        .unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "d<b>", SpecialTokenEncoding::Literal),
            vec![(TokenId::MAX - 2, 0..1), (TokenId::MAX - 1, 1..4)],
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_unicode() {
        // A literal space marker takes three bytes of the text, while a space takes one.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(encode_with_origins(&tokenizer, " a", SpecialTokenEncoding::Literal), vec![(258, 0..2)],);
        assert_eq!(encode_with_origins(&tokenizer, "▁a", SpecialTokenEncoding::Literal), vec![(258, 0..4)],);
        assert_eq!(
            encode_with_origins(&tokenizer, "▁ ", SpecialTokenEncoding::Literal),
            vec![(256, 0..3), (256, 3..4)],
        );

        // Fallback tokens keep the positions of their bytes. Text that spells a fallback token is still ordinary text.
        assert_eq!(
            encode_with_origins(&tokenizer, " aé", SpecialTokenEncoding::Literal),
            vec![(258, 0..2), (0xc3, 2..3), (0xa9, 3..4)],
        );
        assert_eq!(
            encode_with_origins(&tokenizer, "<0xC3>", SpecialTokenEncoding::Literal),
            vec![(60, 0..1), (48, 1..2), (120, 2..3), (67, 3..4), (51, 4..5), (62, 5..6)],
        );

        // With another marker, `▁` is an ordinary character. This marker has no token of its own in the model.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["normalizer"]["content"] = json!("_");
            definition["decoder"]["decoders"][0]["pattern"]["String"] = json!("_");
        })
        .unwrap();
        let EncodingScheme::Unicode(unicode) = &tokenizer.encoding_scheme else { unreachable!() };
        assert!(unicode.splitter.is_none());
        assert_eq!(
            encode_with_origins(&tokenizer, " a▁", SpecialTokenEncoding::Literal),
            vec![(0x5f, 0..1), (257, 1..2), (256, 2..5)],
        );

        // Fallback tokens can merge. The encoder never uses the lowercase alias of a fallback token.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["model"]["vocab"]["<0xC3><0xA9>"] = json!(261);
            definition["model"]["vocab"]["<0xc3>"] = json!(262);
            definition["model"]["merges"].as_array_mut().unwrap().push(json!(["<0xC3>", "<0xA9>"]));
        })
        .unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, "éè", SpecialTokenEncoding::Literal),
            vec![(261, 0..2), (0xc3, 2..3), (0xa8, 3..4)],
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_unicode_model_vocabulary() {
        let remove_space_marker = |definition: &mut Value| {
            let vocabulary = definition["model"]["vocab"].as_object_mut().unwrap();
            vocabulary.remove("▁");
            vocabulary.remove("▁a");
            definition["model"]["merges"] = json!([]);
        };

        // The space marker falls back to three bytes that come from the same space, unlike those of a literal marker.
        let tokenizer = modified_unicode_tokenizer(remove_space_marker).unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, " ▁", SpecialTokenEncoding::Literal),
            vec![(0xe2, 0..1), (0x96, 0..1), (0x81, 0..1), (0xe2, 1..2), (0x96, 2..3), (0x81, 3..4)],
        );

        // An added token matches a literal space marker, but the model cannot use it for a space.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            remove_space_marker(definition);
            let token = json!({"id": 256, "content": "▁", "normalized": false, "special": false});
            definition["added_tokens"].as_array_mut().unwrap().push(token);
        })
        .unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, " ▁", SpecialTokenEncoding::Literal),
            vec![(0xe2, 0..1), (0x96, 0..1), (0x81, 0..1), (256, 1..4)],
        );

        // Merging the last byte of the marker with the next character leaves tokens with overlapping origins.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            remove_space_marker(definition);
            definition["model"]["vocab"]["<0x81>a"] = json!(261);
            definition["model"]["merges"] = json!([["<0x81>", "a"]]);
        })
        .unwrap();
        assert_eq!(
            encode_with_origins(&tokenizer, " a", SpecialTokenEncoding::Literal),
            vec![(0xe2, 0..1), (0x96, 0..1), (261, 0..2)],
        );

        // The model cannot use a special token either, so the literal `a` falls back to its byte.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            let token = json!({"id": 257, "content": "a", "special": true});
            definition["added_tokens"].as_array_mut().unwrap().push(token);
        })
        .unwrap();
        assert_eq!(encode_with_origins(&tokenizer, " a", SpecialTokenEncoding::Parse), vec![(256, 0..1), (257, 1..2)],);
        assert_eq!(
            encode_with_origins(&tokenizer, " a", SpecialTokenEncoding::Literal),
            vec![(256, 0..1), (0x61, 1..2)],
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_encode_with_alignment_errors() {
        // Recording the origins does not hide a missing byte.
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert!(matches!(
            tokenizer.encode_with_alignment("abx", SpecialTokenEncoding::Parse),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x78`",
        ));

        // Excluding a model token that is also special leaves a missing byte in literal text.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][0] = json!({"id": 0, "content": "a", "special": true});
        })
        .unwrap();
        assert_eq!(encode_with_origins(&tokenizer, "a", SpecialTokenEncoding::Parse), vec![(0, 0..1)]);
        assert!(matches!(
            tokenizer.encode_with_alignment("a", SpecialTokenEncoding::Literal),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x61`",
        ));
    }

    #[test]
    fn test_hugging_face_tokenizer_encoder() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);

        // More text can continue a word, turn `<c>` into `<c>!` and complete the normalized token `<b>`.
        assert_eq!(encoder.process("ab"), Ok(vec![]));
        assert_eq!(encoder.process("c ab"), Ok(vec![8]));
        assert_eq!(encoder.process("<c>"), Ok(vec![]));
        assert_eq!(encoder.process("a<b"), Ok(vec![9, 15]));
        assert_eq!(encoder.process(">"), Ok(vec![0, 17]));
        assert_eq!(encoder.finish("ca"), Ok(vec![13]));

        // An error leaves the encoder unchanged.
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("a"), Ok(vec![]));
        assert!(matches!(
            encoder.process("bx "),
            Err(TokenizerError::Encoding { message }) if message == "the vocabulary has no token for the byte `0x78`",
        ));
        assert_eq!(encoder.process("bc "), Ok(vec![8]));
        assert_eq!(encoder.process("x"), Ok(vec![]));
        assert!(encoder.finish("").is_err());

        for text in ["abc<c>! ab<b>é", "<c><c>! <<c", "ab  !ca\n<b", " a <b <b>", "abx a"] {
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Parse);
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Literal);
        }
    }

    #[test]
    fn test_hugging_face_tokenizer_encoder_split_patterns() {
        // Every pattern also splits the matches of the earlier patterns and the text between them.
        let tokenizer = modified_tokenizer(|definition| {
            let steps = definition["pre_tokenizer"]["pretokenizers"].as_array_mut().unwrap();
            let mut split = steps[0].clone();
            split["pattern"]["Regex"] = json!("!+");
            steps.insert(0, split.clone());
            split["pattern"]["Regex"] = json!("b(?=c)");
            steps.insert(2, split);
        })
        .unwrap();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("abc ab"), Ok(vec![0, 1, 2]));
        assert_eq!(encoder.process("! "), Ok(vec![9, 4]));
        assert_eq!(encoder.finish(""), Ok(vec![3]));
        assert_streamed_encoding(&tokenizer, "abc! abc!!ab c", SpecialTokenEncoding::Parse);

        // The encoder applies the patterns that it recognizes to complete text and Ryft applies them to streams.
        for pattern in [GPT2, CL100K, O200K, TEKKEN, KIMI_K2] {
            let tokenizer = modified_tokenizer(|definition| {
                definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(pattern);
            })
            .unwrap();
            let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
            assert_eq!(encoder.process("abc ab"), Ok(vec![8]));
            assert_eq!(encoder.finish(""), Ok(vec![9]));
            assert_streamed_encoding(&tokenizer, "abc  ab!!   ca é", SpecialTokenEncoding::Parse);
        }

        // Without a pattern, or with one that depends on earlier text, only an added token ends a piece.
        for modify in [
            |definition: &mut Value| {
                definition["pre_tokenizer"]["pretokenizers"] = json!([
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
                ])
            },
            |definition: &mut Value| {
                definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("(?<=a)b|c");
            },
        ] {
            let tokenizer = modified_tokenizer(modify).unwrap();
            let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
            assert_eq!(encoder.process("ca ca "), Ok(vec![]));
            assert_streamed_encoding(&tokenizer, "abc ab<c>ab c", SpecialTokenEncoding::Parse);
        }
    }

    #[test]
    fn test_hugging_face_tokenizer_encoder_nfc() {
        // The next chunk can combine with the last character, or with the last character and its accents.
        let tokenizer = nfc_tokenizer();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("ab e"), Ok(vec![7]));
        assert_eq!(encoder.process("\u{301}"), Ok(vec![]));
        assert_eq!(encoder.process(" a"), Ok(vec![3, 12]));
        assert_eq!(encoder.finish(""), Ok(vec![3, 0]));

        // Normalization moves the mark `U+0316` behind `â`, and the pattern splits the text between them. The encoder
        // cannot stop there, because the original mark is between the two characters that compose `â`. It holds back
        // all text until a later chunk ends the last piece somewhere else.
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("ab a\u{316}\u{302}a\u{316}\u{302}a\u{316}\u{302}"), Ok(vec![]));
        assert_eq!(
            encoder.process("! b"),
            Ok(vec![7, 3, 10, 0x1a2, 0x1cc, 0x196, 10, 0x1a2, 0x1cc, 0x196, 10, 0x1a2, 0x1cc, 0x196, 4]),
        );
        assert_eq!(encoder.finish(""), Ok(vec![3, 1]));

        for text in [
            "a\u{316}\u{302}b",
            "ab a\u{316}\u{302}a\u{316}\u{302}!",
            "ab e\u{301}\u{316}!\u{338} ca",
            "<c>\u{338}\u{338}<c",
            "\u{1100}\u{1161}<b>\u{11a8}!",
        ] {
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Parse);
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Literal);
        }
    }

    #[test]
    fn test_hugging_face_tokenizer_encoder_unicode() {
        // `▁` and `a` can merge, so the encoder holds back a space until it knows the next character.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("a "), Ok(vec![257]));
        assert_eq!(encoder.process("a"), Ok(vec![]));
        assert_eq!(encoder.process("é"), Ok(vec![258]));
        assert_eq!(encoder.process("<bos"), Ok(vec![]));
        assert_eq!(encoder.process(">▁"), Ok(vec![0xc3, 0xa9, 259]));
        assert_eq!(encoder.finish(""), Ok(vec![256]));
        for text in ["a a  a▁a", "<bos> a<bos><bo é a", "aé éa\u{10ffff} "] {
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Parse);
            assert_streamed_encoding(&tokenizer, text, SpecialTokenEncoding::Literal);
        }

        // Fallback tokens can also merge, both inside a character and between two characters.
        let tokenizer = modified_unicode_tokenizer(|definition| {
            definition["model"]["vocab"]["<0xA9><0xC3>"] = json!(261);
            definition["model"]["merges"] = json!([["<0xA9>", "<0xC3>"]]);
        })
        .unwrap();
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Parse);
        assert_eq!(encoder.process("aéé"), Ok(vec![257]));
        assert_eq!(encoder.process("a"), Ok(vec![0xc3, 261, 0xa9]));
        assert_eq!(encoder.finish(""), Ok(vec![257]));
    }

    #[test]
    fn test_hugging_face_tokenizer_decode() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(tokenizer.decode(&[], SpecialTokenDecoding::Keep), Ok(String::new()));
        assert_eq!(tokenizer.decode(&[8, 16, 9, 17, 12], SpecialTokenDecoding::Keep), Ok("abc<c>! ab<b>é".to_string()));
        assert_eq!(tokenizer.decode(&[8, 16, 9, 17, 12], SpecialTokenDecoding::Skip), Ok("abc ab<b>é".to_string()));

        // Multibyte characters may span tokens, and invalid UTF-8 becomes replacement characters.
        assert_eq!(tokenizer.decode(&[10, 11], SpecialTokenDecoding::Keep), Ok("é".to_string()));
        assert_eq!(tokenizer.decode(&[10, 15, 11], SpecialTokenDecoding::Keep), Ok("\u{fffd}<c>\u{fffd}".to_string()));

        // Tokens with characters outside the byte level alphabet contribute their UTF-8 bytes.
        assert_eq!(tokenizer.decode(&[14], SpecialTokenDecoding::Keep), Ok("€".to_string()));

        assert!(matches!(
            tokenizer.decode(&[0, 18], SpecialTokenDecoding::Keep),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 18",
        ));

        // Unicode BPE turns `▁` back into a space and keeps special tokens unless asked to skip them.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(tokenizer.decode(&[259, 258], SpecialTokenDecoding::Keep), Ok("<bos> a".to_string()));
        assert_eq!(tokenizer.decode(&[259, 258], SpecialTokenDecoding::Skip), Ok(" a".to_string()));
    }

    #[test]
    fn test_hugging_face_tokenizer_decode_added_byte_tokens() {
        // Adding a token to the matcher does not change how its existing model identifier decodes.
        let tokenizer = modified_tokenizer(|definition| {
            definition["added_tokens"][2] = json!({"id": 3, "content": "Ġ", "special": false});
        })
        .unwrap();
        assert_eq!(tokenizer.decode(&[3, 0], SpecialTokenDecoding::Keep), Ok(" a".to_string()));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_hugging_face_tokenizer_decode_with_alignment() {
        // A skipped special token inside `é` has no text, and all bytes of the character come from the other tokens.
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        assert_eq!(
            decode_with_origins(&tokenizer, &[0, 10, 15, 11, 2], SpecialTokenDecoding::Skip),
            vec![('a', vec![0..1]), ('é', vec![1..2, 3..4]), ('c', vec![4..5])],
        );

        // An incomplete character at the end becomes a replacement character.
        assert_eq!(
            decode_with_origins(&tokenizer, &[0, 10], SpecialTokenDecoding::Keep),
            vec![('a', vec![0..1]), ('\u{fffd}', vec![1..2])],
        );

        // In a valid run, fallback tokens share their characters. In an invalid run, each has its own replacement.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(
            decode_with_origins(&tokenizer, &[259, 258, 0xc3, 0xa9, 256, 0xc3, 0xff], SpecialTokenDecoding::Skip),
            vec![
                (' ', vec![1..2]),
                ('a', vec![1..2]),
                ('é', vec![2..4]),
                (' ', vec![4..5]),
                ('\u{fffd}', vec![5..6]),
                ('\u{fffd}', vec![6..7]),
            ],
        );

        // A skipped special token does not end a run.
        assert_eq!(
            decode_with_origins(&tokenizer, &[0xc3, 259, 0xa9], SpecialTokenDecoding::Skip),
            vec![('é', vec![0..1, 2..3])],
        );
    }

    #[test]
    fn test_hugging_face_tokenizer_decoder() {
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        assert_eq!(tokenizer.decoder(SpecialTokenDecoding::Keep).process(&[259, 257]), Ok("<bos>a".to_string()));
        assert_eq!(tokenizer.decoder(SpecialTokenDecoding::Skip).process(&[259, 257]), Ok("a".to_string()));
    }

    #[test]
    #[ignore = "requires the Inkling 2 release directory in `RYFT_INKLING_2_RELEASE_DIRECTORY`"]
    fn test_hugging_face_tokenizer_inkling_2_release_parity() {
        let directory = var("RYFT_INKLING_2_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 200_058);

        // Reference identifiers from Hugging Face tokenizers for Inkling 2 Mini at revision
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
            assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Parse), Ok(ids.to_vec()), "{text:?}");
            assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Literal), Ok(ids.to_vec()), "{text:?}");
            assert_eq!(tokenizer.decode(ids, SpecialTokenDecoding::Keep), Ok(text.to_string()), "{text:?}");
        }

        let text = "<|end_message|> looks like a special token <|unused_200054|>";
        let parsed = [200010, 155974, 150183, 149878, 151035, 152996, 220, 200054];
        let literal = [
            27, 91, 406, 62, 65752, 91, 29, 155974, 150183, 149878, 151035, 152996, 196982, 91, 130041, 62, 68058,
            99363, 91, 29,
        ];
        assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Parse), Ok(parsed.to_vec()));
        assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Literal), Ok(literal.to_vec()));
        assert_eq!(tokenizer.decode(&parsed, SpecialTokenDecoding::Keep), Ok(text.to_string()));
    }

    #[test]
    #[ignore = "requires the Gemma 4 31B-IT release directory in `RYFT_GEMMA_4_RELEASE_DIRECTORY`"]
    fn test_hugging_face_tokenizer_gemma_4_release_parity() {
        // Reference identifiers use Hugging Face tokenizers 0.22.2 and google/gemma-4-31B-it at revision
        // 439edf5652646a0d1bd8b46bfdc1d3645761a445, with add_special_tokens=False.
        let directory = var("RYFT_GEMMA_4_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.vocabulary_size(), 262_144);

        let prompt = "<bos><|turn>user\nHello, world!<turn|>\n<|turn>model\n";
        let tokens = [2, 105, 2364, 107, 9259, 236764, 1902, 236888, 106, 107, 105, 4368, 107];
        assert_eq!(tokenizer.encode(prompt, SpecialTokenEncoding::Parse), Ok(tokens.to_vec()));
        assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(prompt.to_string()));
        assert_eq!(
            tokenizer.decode(&tokens, SpecialTokenDecoding::Skip),
            Ok("user\nHello, world!\nmodel\n".to_string())
        );
        assert_eq!(
            tokenizer.encode(prompt, SpecialTokenEncoding::Literal),
            Ok(vec![
                236820, 46757, 1798, 236909, 887, 236813, 2364, 107, 9259, 236764, 1902, 200322, 887, 111038, 107,
                236820, 236909, 887, 236813, 4368, 107,
            ]),
        );

        // The literal space and the space marker normalize to the same string.
        let tokens = [9952, 139, 8472, 1492, 255968, 107];
        assert_eq!(tokenizer.encode(" spaces   here▁now\t\n", SpecialTokenEncoding::Literal), Ok(tokens.to_vec()));
        assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(" spaces   here now\t\n".to_string()));

        // U+10FFFF is absent from the vocabulary and expands to four fallback tokens.
        let tokens = [144626, 155818, 33443, 482, 381, 429, 429];
        let text = "你好 👋 café\u{10ffff}";
        assert_eq!(tokenizer.encode(text, SpecialTokenEncoding::Literal), Ok(tokens.to_vec()));
        assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(text.to_string()));
    }

    #[test]
    fn test_hugging_face_token_decoder_new() {
        // A decoder that owns its tokenizer can move to another thread and be the last one to use it.
        let tokenizer = Arc::new(HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap());
        let mut decoder = HuggingFaceTokenDecoder::new(tokenizer, SpecialTokenDecoding::Skip);
        assert_eq!(decoder.process(&[0, 10]), Ok("a".to_string()));
        assert_eq!(spawn(move || decoder.finish(&[15, 11, 2])).join().unwrap(), Ok("éc".to_string()));
    }

    #[test]
    fn test_hugging_face_token_decoder_process() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Skip);
        assert_eq!(decoder.process(&[0, 10]), Ok("a".to_string()));
        assert!(matches!(
            decoder.process(&[1, 18]),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 18",
        ));
        assert_eq!(decoder.process(&[15, 11, 2]), Ok("éc".to_string()));

        // The fallback decoder defers even a complete character until it knows the whole run is valid.
        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[0xc3]), Ok(String::new()));
        assert_eq!(decoder.process(&[0xa9]), Ok(String::new()));
        assert_eq!(decoder.process(&[256]), Ok("é ".to_string()));
        assert_eq!(decoder.process(&[0xc3, 0xa9, 0xff, 256]), Ok("\u{fffd}\u{fffd}\u{fffd} ".to_string()));
    }

    #[test]
    fn test_hugging_face_token_decoder_finish() {
        let tokenizer = HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[10]), Ok(String::new()));
        assert_eq!(decoder.finish(&[]), Ok("\u{fffd}".to_string()));

        let tokenizer = HuggingFaceTokenizer::from_json(&unicode_definition().to_string()).unwrap();
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[0xc3]), Ok(String::new()));
        assert_eq!(decoder.finish(&[0xa9]), Ok("é".to_string()));

        // Every byte of an invalid run becomes a separate replacement character.
        let decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.finish(&[0xe2, 0x82]), Ok("\u{fffd}\u{fffd}".to_string()));
    }

    #[test]
    fn test_byte_level_encoding_from_definition_single_digits() {
        let pattern = CL100K.replace("{1,3}", "");
        let mut original = definition();
        original["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(pattern);
        let mut converted = original.clone();
        canonicalize_value(&mut converted).unwrap();
        let split = &converted["pre_tokenizer"]["pretokenizers"][0];
        assert_eq!(split["pattern"]["Regex"]["pattern"], json!(pattern));

        // A similar spelling or an extra step can change which bytes belong to a piece.
        for other in [
            pattern.replace("(?i:", "(?:"),
            pattern.replace(r"\p{N}", r"\p{Nd}"),
            pattern.replace("'s|'t", "'t|'s"),
            pattern.replace(r"\p{L}+", r"\p{L}{1,2}"),
        ] {
            let mut modified = original.clone();
            modified["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(other);
            let byte_level = ByteLevelEncoding::from_definition(&modified).unwrap();
            assert_eq!(byte_level.delegation, SplitDelegation::Never);
        }

        let steps = original["pre_tokenizer"]["pretokenizers"].as_array_mut().unwrap();
        steps.insert(0, steps[0].clone());
        let byte_level = ByteLevelEncoding::from_definition(&original).unwrap();
        assert_eq!(byte_level.delegation, SplitDelegation::Never);
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_byte_level_encoding_from_definition_single_digit_ranges() {
        let mut definition = definition();
        definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(CL100K.replace("{1,3}", ""));
        let byte_level = ByteLevelEncoding::from_definition(&definition).unwrap();
        assert_eq!(byte_level.delegation, SplitDelegation::BoundedWhitespace);

        let pattern = &byte_level.split_patterns[0];
        for prefix in [0, 62, 63, 64, 65, 127] {
            for digits in 0..=12 {
                let text = format!(
                    "{}{}Ⅳ٢９ we're I'LL 'ſa é中\u{301}!\r\n  \u{2003}a  ",
                    "a".repeat(prefix),
                    "1".repeat(digits),
                );
                let (ranges, end) = pattern.find_matches(&text, true).unwrap();
                assert_eq!(end, text.len());
                assert_eq!(single_digit_ranges(&text), ranges, "{text:?}");

                // In a stream, Ryft passes each settled piece separately to the same splitter.
                for range in ranges {
                    let piece = &text[range];
                    assert_eq!(single_digit_ranges(piece), vec![0..piece.len()], "{piece:?}");
                }
            }
        }
    }

    #[test]
    fn test_unicode_splitter_split() {
        let tokenizer = modified_unicode_tokenizer(|definition| {
            let model = &mut definition["model"];
            model["vocab"]["b"] = json!(261);
            model["vocab"]["▁a▁"] = json!(262);
            model["vocab"]["<0xA9>▁"] = json!(263);
            model["merges"] = json!([["▁", "a"], ["▁a", "▁"], ["<0xA9>", "▁"]]);
        })
        .unwrap();

        // A space after `b` starts a new piece. The marker after `a` can merge with an earlier merge product,
        // and the marker after `é` can merge with the last byte of its fallback.
        let EncodingScheme::Unicode(unicode) = &tokenizer.encoding_scheme else { unreachable!() };
        let splitter = unicode.splitter.as_ref().unwrap();
        assert_eq!(splitter.split("b a é "), "b ▁a▁é▁");
        assert_eq!(splitter.split(" b  ▁"), "▁b ▁▁▁");
        assert_eq!(
            encode_with_origins(&tokenizer, "b a é ", SpecialTokenEncoding::Literal),
            vec![(261, 0..1), (262, 1..4), (0xc3, 4..5), (263, 5..7)],
        );
    }

    #[test]
    fn test_segment_cache_insert() {
        let bytes = 1 + size_of::<TokenId>();
        let mut cache = SegmentCache::new(2 * bytes);
        cache.insert("a", &[1]);
        cache.insert("b", &[2]);

        // A duplicate miss from another worker and a single oversized entry must not evict anything.
        cache.insert("b", &[2]);
        cache.insert("abc", &[1, 2, 3]);
        assert_eq!(cache.bytes, 2 * bytes);
        assert_eq!(cache.get("a").unwrap().as_ref(), &[1]);

        // The last lookup promoted "a". A larger result can displace both remaining entries.
        cache.insert("c", &[3]);
        assert!(!cache.entries.contains("b"));
        assert!(cache.entries.contains("a"));
        cache.insert("ab", &[1, 2]);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.bytes, 2 * bytes);
        assert!(cache.entries.contains("ab"));
    }

    #[test]
    fn test_byte_characters() {
        assert_eq!(BYTE_CHARACTERS[0x00], 'Ā');
        assert_eq!(BYTE_CHARACTERS[b'\n' as usize], 'Ċ');
        assert_eq!(BYTE_CHARACTERS[b' ' as usize], 'Ġ');
        assert_eq!(BYTE_CHARACTERS[b'a' as usize], 'a');
        assert_eq!(BYTE_CHARACTERS[0xad], 'Ń');
        assert_eq!(BYTE_CHARACTERS[0xff], 'ÿ');

        // `CHARACTER_BYTES` inverts the table, which also shows that its 256 characters are distinct.
        for byte in 0..=255u8 {
            assert_eq!(CHARACTER_BYTES[BYTE_CHARACTERS[byte as usize] as usize], Some(byte));
        }
        assert_eq!(CHARACTER_BYTES.iter().flatten().count(), 256);
    }

    #[test]
    fn test_fallback_byte() {
        assert_eq!(fallback_byte("<0xC3>"), Some(0xc3));
        assert_eq!(fallback_byte("<0xc3>"), Some(0xc3));
        assert_eq!(fallback_byte("<0x+1>"), None);
        assert_eq!(fallback_byte("<0x0>"), None);
        assert_eq!(fallback_byte("<0x000>"), None);
        assert_eq!(fallback_byte("<0xGG>"), None);
        assert_eq!(fallback_byte("0xC3"), None);
    }
}
