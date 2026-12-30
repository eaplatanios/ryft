use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::str::from_utf8;

use thiserror::Error;

use crate::tokenizers::alignment::{TokenOrigins, align_text, align_tokens};
use crate::tokenizers::decoding::PendingBytes;
use crate::tokenizers::matching::{LiteralTokenMatcher, SplitPattern};
use crate::tokenizers::{
    Bytes, PendingTextEncoder, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
};
use crate::{AlignedOutput, AlignmentBuilder, StreamingProcessor};

/// Error constructing a [`BytePairEncodingTokenizer`] from ranked byte strings and special tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
#[error("{message}")]
pub struct BytePairEncodingError {
    /// Description of the invalid input, including the rank or special token identifier when applicable.
    message: String,
}

/// Number of single-byte tokens that precede the longer ordinary tokens in rank order.
pub(super) const BYTE_TOKEN_COUNT: usize = 256;

/// A [`Tokenizer`] that merges adjacent bytes according to their ranks in a vocabulary.
///
/// Each special token has its position in the special token list as its identifier. Each ordinary token has its rank
/// plus the number of special tokens as its identifier.
///
/// [`Tokenizer::encode`] encodes each non-empty match of the splitting pattern independently and **drops unmatched
/// text**. A piece in the vocabulary becomes that token directly. Otherwise, the pair of adjacent tokens whose joined
/// bytes have the lowest rank merges first, with ties going to the leftmost pair. [`SpecialTokenEncoding::Parse`]
/// recognizes special tokens before splitting, preferring the longest spelling at the earliest position.
///
/// [`Tokenizer::encoder`] holds back text that can still become a special token or that the pattern can still split
/// differently. It holds back all ordinary text up to the next special token if the pattern depends on the text before
/// its matches (e.g., through a look-behind) or has a construct that Ryft cannot analyze (e.g., a backreference). Every
/// chunk goes over the text that is held back again, so prefer larger chunks for such a pattern.
///
/// [`Tokenizer::decode`] and [`Tokenizer::decoder`] replace invalid UTF-8 as in [`String::from_utf8_lossy`]. A special
/// token ends a run of ordinary bytes even when [`SpecialTokenDecoding::Skip`] omits its spelling.
///
/// [`Tokenizer::token_bytes`] returns the original bytes of an ordinary token, even when [`Tokenizer::token`] returns
/// [`None`] because those bytes are invalid UTF-8. If an ordinary token has the same bytes as a special token's string,
/// [`Tokenizer::token_ids_for_bytes`] returns both identifiers and [`Tokenizer::token_id`] prefers the special token.
#[derive(Clone, Debug)]
pub struct BytePairEncodingTokenizer {
    /// Regular expression that splits text into the pieces that are merged independently.
    pattern: SplitPattern,

    /// Name of the splitting pattern in diagnostics.
    pattern_name: &'static str,

    /// Strings of the special tokens, indexed by identifier.
    special_tokens: Vec<String>,

    /// Identifiers of the special tokens, keyed by their strings.
    special_token_ids: HashMap<String, TokenId>,

    /// Matcher for the special token strings in [`SpecialTokenEncoding::Parse`], or [`None`] if there are none.
    special_token_matcher: Option<LiteralTokenMatcher>,

    /// Ordinary tokens and the merges derived from them.
    model: BytePairEncoding,
}

impl BytePairEncodingTokenizer {
    /// Creates a tokenizer from ordinary tokens in rank order, a regular expression and special strings in identifier
    /// order. The tokenizer takes ownership of both lists and compiles `pattern` once.
    ///
    /// The first 256 entries of `vocabulary` must be single bytes in ascending order. Each remaining entry can be any
    /// distinct non-empty byte string, including invalid UTF-8. The entries of `special_tokens` must be non-empty and
    /// distinct from one another. The list itself can be empty.
    ///
    /// **Text outside the matches of `pattern` is dropped.** Use `(?s).+` to treat a whole run of ordinary text,
    /// including newlines, as a single piece. With the pattern below the tokenizer drops the hyphen. Both sides of the
    /// gap correspond to the token boundary before `<end>`. The special token takes identifier 0, so rank 256 has
    /// identifier 257.
    ///
    /// ```rust
    /// # use ryft_sequences::{BytePairEncodingTokenizer, SpecialTokenEncoding, Tokenizer};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
    /// ranks.push(b"ab".to_vec());
    /// let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, "[a-z]+", vec!["<end>".to_owned()])?;
    ///
    /// let (ids, map) = tokenizer.encode_with_alignment("ab-<end>ab", SpecialTokenEncoding::Parse)?.into_parts();
    /// assert_eq!(ids, [257, 0, 257]);
    /// assert_eq!(map.sources(&[1..2])?, [3..8]);
    /// assert_eq!(map.source_boundaries(1)?, [2, 3]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`BytePairEncodingError`] if the pattern is invalid, the vocabulary violates the requirements above,
    /// the combined size exceeds [`usize::MAX`] or the special token matcher cannot be built.
    pub fn from_ranks(
        vocabulary: Vec<Vec<u8>>,
        pattern: &str,
        special_tokens: Vec<String>,
    ) -> Result<Self, BytePairEncodingError> {
        let pattern = SplitPattern::new(pattern).map_err(|error| BytePairEncodingError {
            message: format!("`pattern` is not a valid regular expression: {error}"),
        })?;
        let builder = BytePairEncodingTokenizerBuilder::from_ranks(vocabulary, special_tokens)?;
        builder.build(pattern, "pattern")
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
        let mut buffer = MergeBuffer::default();
        let mut start = 0;
        for found in matches {
            self.encode_segment(
                &text[start..found.start],
                start,
                true,
                &mut tokens,
                &mut buffer,
                origins.as_deref_mut(),
            )?;

            tokens.push(self.special_token_ids[&text[found.clone()]]);
            start = found.end;
            if let Some(origins) = origins.as_deref_mut() {
                origins.push(found);
            }
        }

        let encoded_length =
            self.encode_segment(&text[start..end], start, finish, &mut tokens, &mut buffer, origins)?;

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
        buffer: &mut MergeBuffer,
        mut origins: Option<&mut TokenOrigins>,
    ) -> Result<usize, TokenizerError> {
        let special_token_count = self.special_tokens.len();
        let (matches, end) = self.pattern.find_matches(segment, finish).map_err(|error| TokenizerError::Encoding {
            message: format!("the `{}` regular expression failed: {}", self.pattern_name, error),
        })?;

        for found in matches {
            let piece = &segment[found.clone()];

            // An empty match has no bytes to merge.
            if piece.is_empty() {
                continue;
            }

            let start = tokens.len();
            self.model.encode_piece(piece.as_bytes(), tokens, buffer);

            if let Some(origins) = origins.as_deref_mut() {
                // Each match starts a new run of raw bytes. A gap in the pattern has no token.
                let mismatch = |position| TokenizerError::Encoding {
                    message: format!("the tokens of `{piece}` do not match the input at byte `{position}`"),
                };

                let mut position = offset + found.start;
                let mut remaining = piece.as_bytes();
                for &id in &tokens[start..] {
                    let bytes = self.model.tokens[id - special_token_count].as_slice();
                    remaining = remaining.strip_prefix(bytes).ok_or_else(|| mismatch(position))?;
                    origins.push(position..position + bytes.len());
                    position += bytes.len();
                }

                if !remaining.is_empty() {
                    return Err(mismatch(position));
                }
            }
        }

        Ok(end)
    }
}

impl Tokenizer for BytePairEncodingTokenizer {
    fn vocabulary_size(&self) -> usize {
        self.special_tokens.len() + self.model.tokens.len()
    }

    fn token_id(&self, token: &str) -> Option<TokenId> {
        self.special_token_id(token).or_else(|| self.model.token_ids.get(token.as_bytes()).copied())
    }

    fn special_token_id(&self, token: &str) -> Option<TokenId> {
        self.special_token_ids.get(token).copied()
    }

    fn token_ids_for_bytes(&self, bytes: &[u8]) -> impl Iterator<Item = TokenId> {
        let special = from_utf8(bytes).ok().and_then(|token| self.special_token_id(token));
        special.into_iter().chain(self.model.token_ids.get(bytes).copied())
    }

    fn token(&self, id: TokenId) -> Option<&str> {
        match self.special_tokens.get(id) {
            Some(token) => Some(token),
            None => from_utf8(self.model.tokens.get(id - self.special_tokens.len())?).ok(),
        }
    }

    fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        match self.special_tokens.get(id) {
            Some(token) => Some(token.as_bytes()),
            None => self.model.tokens.get(id - self.special_tokens.len()).map(Vec::as_slice),
        }
    }

    fn is_special_token(&self, id: TokenId) -> bool {
        id < self.special_tokens.len()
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
        BytePairEncodingTokenDecoder::new(self, special_tokens).decode_chunk(tokens, true, None)
    }

    fn decode_with_alignment(
        &self,
        tokens: &[TokenId],
        special_tokens: SpecialTokenDecoding,
    ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
        let mut builder = AlignmentBuilder::new();
        let mut decoder = BytePairEncodingTokenDecoder::new(self, special_tokens);
        let text = decoder.decode_chunk(tokens, true, Some(&mut builder))?;
        Ok(align_text(tokens.len(), text, builder))
    }

    fn decoder(
        &self,
        special_tokens: SpecialTokenDecoding,
    ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> + Send {
        BytePairEncodingTokenDecoder::new(self, special_tokens)
    }
}

/// [`StreamingProcessor`] that decodes the tokens of a [`BytePairEncodingTokenizer`].
///
/// The decoder holds back an incomplete UTF-8 character at the end of a chunk until later tokens complete it. A special
/// token ends the run of ordinary tokens, so a character that is still incomplete before it decodes to replacement
/// characters.
struct BytePairEncodingTokenDecoder<'o> {
    /// Vocabulary of the decoded tokens.
    tokenizer: &'o BytePairEncodingTokenizer,

    /// Whether special tokens contribute their strings to the decoded text.
    special_tokens: SpecialTokenDecoding,

    /// Pending bytes of an incomplete UTF-8 character at the end of the current run of ordinary tokens.
    pending: PendingBytes,
}

impl<'o> BytePairEncodingTokenDecoder<'o> {
    /// Creates a [`BytePairEncodingTokenDecoder`] for a new stream.
    fn new(tokenizer: &'o BytePairEncodingTokenizer, special_tokens: SpecialTokenDecoding) -> Self {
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
                    let bytes = &self.tokenizer.model.tokens[id - special_token_count];
                    self.pending.add_byte_token(bytes, alignment.is_some());
                }
            }
        }

        self.pending.decode_utf8(finish, &mut text, alignment);

        Ok(text)
    }
}

impl StreamingProcessor<[TokenId]> for BytePairEncodingTokenDecoder<'_> {
    type Output = String;
    type Error = TokenizerError;

    fn process(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.decode_chunk(tokens, false, None)
    }

    fn finish(mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
        self.decode_chunk(tokens, true, None)
    }
}

/// Builds a [`BytePairEncodingTokenizer`] from special tokens and ordinary byte strings in rank order.
/// [`Self::from_ranks`] takes ownership of a complete vocabulary. A loader can use [`Self::new`] and [`Self::push`]
/// to validate each entry before reading the next one.
pub(super) struct BytePairEncodingTokenizerBuilder {
    /// Strings of the special tokens, indexed by identifier.
    special_tokens: Vec<String>,

    /// Identifiers of special tokens by spelling.
    special_token_ids: HashMap<String, TokenId>,

    /// Ordinary byte strings in rank order.
    tokens: Vec<Vec<u8>>,

    /// Ordinary token identifiers by byte string.
    token_ids: HashMap<Vec<u8>, TokenId>,
}

impl BytePairEncodingTokenizerBuilder {
    /// Validates the special strings, including any generated by the file loader.
    pub(super) fn new(special_tokens: Vec<String>) -> Result<Self, BytePairEncodingError> {
        let mut special_token_ids = HashMap::with_capacity(special_tokens.len());
        for (id, token) in special_tokens.iter().enumerate() {
            if token.is_empty() {
                return Err(BytePairEncodingError {
                    message: format!("special token `{id}` must be a non-empty string"),
                });
            }

            if let Some(earlier_id) = special_token_ids.insert(token.clone(), id) {
                return Err(BytePairEncodingError {
                    message: format!("special tokens `{earlier_id}` and `{id}` share the string `{token}`"),
                });
            }
        }

        Ok(Self { special_tokens, special_token_ids, tokens: Vec::new(), token_ids: HashMap::new() })
    }

    /// Creates a builder from a complete ordinary vocabulary in rank order, retaining its allocation for the tokenizer.
    fn from_ranks(tokens: Vec<Vec<u8>>, special_tokens: Vec<String>) -> Result<Self, BytePairEncodingError> {
        let mut builder = Self::new(special_tokens)?;
        let count = tokens.len();
        if count < BYTE_TOKEN_COUNT {
            return Err(BytePairEncodingError {
                message: format!("`vocab` must have at least `{BYTE_TOKEN_COUNT}` entries but has `{count}`"),
            });
        }

        if count.checked_add(builder.special_tokens.len()).is_none() {
            return Err(BytePairEncodingError { message: "the vocabulary size exceeds `usize::MAX`".to_string() });
        }

        builder.token_ids.reserve(count);

        for bytes in &tokens {
            builder.index_token(bytes)?;
        }

        builder.tokens = tokens;

        Ok(builder)
    }

    /// Reserves space for `count` additional ordinary tokens and their identifiers.
    pub(super) fn reserve(&mut self, count: usize) {
        self.tokens.reserve(count);
        self.token_ids.reserve(count);
    }

    /// Validates and stores the next ordinary token in rank order.
    pub(super) fn push(&mut self, bytes: Vec<u8>) -> Result<(), BytePairEncodingError> {
        self.index_token(&bytes)?;
        self.tokens.push(bytes);

        Ok(())
    }

    /// Builds the merge table and special token matcher from the indexed vocabulary.
    pub(super) fn build(
        self,
        pattern: SplitPattern,
        pattern_name: &'static str,
    ) -> Result<BytePairEncodingTokenizer, BytePairEncodingError> {
        let Self { special_tokens, special_token_ids, tokens, token_ids } = self;
        let special_token_matcher =
            LiteralTokenMatcher::from_strings(&special_tokens).map_err(|error| BytePairEncodingError {
                message: format!("failed to build the literal token matcher for `special_tokens`: {error}"),
            })?;
        let model = BytePairEncoding::new(tokens, token_ids, special_tokens.len());

        Ok(BytePairEncodingTokenizer {
            pattern,
            pattern_name,
            special_tokens,
            special_token_ids,
            special_token_matcher,
            model,
        })
    }

    /// Validates a byte string and assigns it the next rank.
    fn index_token(&mut self, bytes: &[u8]) -> Result<(), BytePairEncodingError> {
        let rank = self.token_ids.len();
        let special_token_count = self.special_tokens.len();
        if bytes.is_empty() {
            return Err(BytePairEncodingError { message: format!("`vocab[{rank}]` must be a non-empty byte string") });
        }

        if rank < BYTE_TOKEN_COUNT && bytes != [rank as u8] {
            return Err(BytePairEncodingError {
                message: format!("`vocab[{rank}]` must be the single byte `{rank:#04x}`"),
            });
        }

        if let Some(earlier_id) = self.token_ids.insert(bytes.to_vec(), special_token_count + rank) {
            return Err(BytePairEncodingError {
                message: format!(
                    "`vocab[{}]` repeats the bytes of `vocab[{}]`",
                    rank,
                    earlier_id - special_token_count
                ),
            });
        }

        Ok(())
    }
}

/// The ordinary vocabulary and the pair merges it permits, independent of how text splits into pieces.
#[derive(Clone, Debug)]
struct BytePairEncoding {
    /// Identifier of the ordinary token of rank zero.
    offset: usize,

    /// Bytes of the ordinary tokens, indexed by rank.
    tokens: Vec<Vec<u8>>,

    /// Identifiers of the ordinary tokens, keyed by their bytes.
    token_ids: HashMap<Vec<u8>, TokenId>,

    /// BPE merges keyed by the pair of token identifiers that they merge. Every split of an ordinary token into two
    /// ordinary tokens is a merge with the rank of the joined token.
    merges: HashMap<(TokenId, TokenId), Merge>,
}

impl BytePairEncoding {
    /// Derives a merge for every split of a token into two tokens in the ordinary vocabulary.
    fn new(tokens: Vec<Vec<u8>>, token_ids: HashMap<Vec<u8>, TokenId>, offset: usize) -> Self {
        let mut merges = HashMap::new();
        for (rank, bytes) in tokens.iter().enumerate().skip(BYTE_TOKEN_COUNT) {
            for split in 1..bytes.len() {
                if let (Some(&left), Some(&right)) = (token_ids.get(&bytes[..split]), token_ids.get(&bytes[split..])) {
                    merges.insert((left, right), Merge::new(rank, offset + rank));
                }
            }
        }

        Self { offset, tokens, token_ids, merges }
    }

    /// Appends the identifiers for one piece. A whole token takes precedence even if no pair can produce it.
    fn encode_piece(&self, piece: &[u8], tokens: &mut Vec<TokenId>, buffer: &mut MergeBuffer) {
        if let Some(&id) = self.token_ids.get(piece) {
            tokens.push(id);
            return;
        }

        let symbols = piece.iter().map(|&byte| self.offset + TokenId::from(byte));
        if piece.len() <= SHORT_PIECE_LENGTH {
            // Only the suffix for this piece participates. Earlier pieces and parsed special tokens are final.
            let start = tokens.len();
            tokens.extend(symbols);
            merge_short_piece(&self.merges, tokens, start);
        } else if piece.len() > MAXIMUM_RETAINED_PIECE_LENGTH {
            // Release unusually large buffers immediately, even when the input has many more pieces.
            MergeBuffer::default().apply_merges(&self.merges, symbols, tokens);
        } else {
            buffer.apply_merges(&self.merges, symbols, tokens);
        }
    }
}

/// Maximum piece length in bytes for which a linear scan replaces the heap.
const SHORT_PIECE_LENGTH: usize = 5;

/// Bound on the size of pieces that share temporary storage during one encoding call.
const MAXIMUM_RETAINED_PIECE_LENGTH: usize = 4096;

/// BPE merge of a pair of adjacent tokens.
#[derive(Copy, Clone, Debug)]
struct Merge {
    /// Priority of this merge, where lower ranks merge first.
    rank: usize,

    /// Identifier of the token that this merge produces.
    id: TokenId,
}

impl Merge {
    /// Creates a [`Merge`] with priority `rank` that produces the token with identifier `id`.
    fn new(rank: usize, id: TokenId) -> Self {
        Self { rank, id }
    }
}

/// A surviving token in the linked list for a piece. Positions in the buffer never change.
struct Symbol {
    /// Identifier of this token after the merges so far.
    id: TokenId,

    /// Position of the preceding token, if any.
    previous: Option<usize>,

    /// Position of the next token. A consumed token also has no successor and cannot start another merge.
    next: Option<usize>,
}

/// Temporary storage shared by the pieces of one encoding call.
#[derive(Default)]
struct MergeBuffer {
    /// Doubly linked list of tokens, indexed by their original byte positions.
    symbols: Vec<Symbol>,

    /// Candidate merges ordered by rank and then by the position of the left token.
    queue: BinaryHeap<Reverse<(usize, usize, TokenId)>>,
}

impl MergeBuffer {
    /// Applies the lowest-ranked remaining merge, preferring the leftmost pair on ties, and appends the result.
    fn apply_merges(
        &mut self,
        merges: &HashMap<(TokenId, TokenId), Merge>,
        ids: impl ExactSizeIterator<Item = TokenId>,
        tokens: &mut Vec<TokenId>,
    ) {
        self.symbols.clear();
        self.queue.clear();
        let count = ids.len();
        self.symbols.extend(ids.enumerate().map(|(position, id)| Symbol {
            id,
            previous: position.checked_sub(1),
            next: (position + 1 < count).then_some(position + 1),
        }));

        for (position, pair) in self.symbols.windows(2).enumerate() {
            if let Some(merge) = merges.get(&(pair[0].id, pair[1].id)) {
                self.queue.push(Reverse((merge.rank, position, merge.id)));
            }
        }

        while let Some(Reverse((rank, position, id))) = self.queue.pop() {
            // A neighbor may have changed since the pair was queued, or consumed the left token entirely.
            let Some(right) = self.symbols[position].next else {
                continue;
            };

            match merges.get(&(self.symbols[position].id, self.symbols[right].id)) {
                Some(merge) if merge.rank == rank && merge.id == id => {}
                _ => continue,
            }

            self.symbols[position].id = id;
            let next = self.symbols[right].next.take();
            self.symbols[position].next = next;

            if let Some(following) = next {
                self.symbols[following].previous = Some(position);
                if let Some(merge) = merges.get(&(id, self.symbols[following].id)) {
                    self.queue.push(Reverse((merge.rank, position, merge.id)));
                }
            }

            if let Some(left) = self.symbols[position].previous
                && let Some(merge) = merges.get(&(self.symbols[left].id, id))
            {
                self.queue.push(Reverse((merge.rank, left, merge.id)));
            }
        }

        // Each merge consumes the right token, so the first symbol always survives.
        let mut position = (count > 0).then_some(0);
        while let Some(current) = position {
            tokens.push(self.symbols[current].id);
            position = self.symbols[current].next;
        }
    }
}

/// Merges a short piece in the output buffer. Scanning from the start after each merge also checks both new pairs.
fn merge_short_piece(merges: &HashMap<(TokenId, TokenId), Merge>, tokens: &mut Vec<TokenId>, start: usize) {
    loop {
        let pairs = tokens[start..].windows(2).enumerate();
        let candidates = pairs.filter_map(|(index, pair)| merges.get(&(pair[0], pair[1])).map(|merge| (index, merge)));
        let Some((index, merge)) = candidates.min_by_key(|(_, merge)| merge.rank) else {
            return;
        };
        tokens[start + index] = merge.id;
        tokens.remove(start + index + 1);
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use pretty_assertions::assert_eq;

    use crate::Projection;
    use crate::tokenizers::tests::{MISTRAL_5_PATTERN, assert_streamed_encoding};

    use super::*;

    /// Ordinary byte strings in increasing rank order, including overlapping merges and digit groups.
    fn ranks() -> Vec<Vec<u8>> {
        let mut tokens = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
        tokens.extend(["bc", "ab", " ab", "é", "12", "34", "345"].map(|text| text.as_bytes().to_vec()));
        tokens
    }

    /// Special strings including two reserved spellings, in identifier order.
    fn special_tokens() -> Vec<String> {
        ["<unk>", "<s>", "</s>", "[INST]", "<SPECIAL_4>", "<SPECIAL_5>"].map(String::from).to_vec()
    }

    /// Creates a tokenizer with the standard test vocabulary and the given splitting pattern.
    fn with_pattern(pattern: &str) -> BytePairEncodingTokenizer {
        BytePairEncodingTokenizer::from_ranks(ranks(), pattern, special_tokens()).unwrap()
    }

    /// Returns the tokens of `text` with their origins. Checks that neither recording origins nor encoding a stream
    /// with any chunk length changes the tokens.
    #[allow(clippy::single_range_in_vec_init)]
    fn encode_with_origins(
        tokenizer: &BytePairEncodingTokenizer,
        text: &str,
        special_tokens: SpecialTokenEncoding,
    ) -> Vec<(TokenId, Range<usize>)> {
        let (tokens, alignment) = tokenizer.encode_with_alignment(text, special_tokens).unwrap().into_parts();
        assert_eq!(tokenizer.encode(text, special_tokens), Ok(tokens.clone()));
        assert_streamed_encoding(tokenizer, text, special_tokens);
        let origins = (0..tokens.len()).map(|position| alignment.sources(&[position..position + 1]).unwrap().remove(0));
        tokens.into_iter().zip(origins).collect()
    }

    /// Repeatedly scans adjacent byte ranges and looks up their concatenation in the original vocabulary. This
    /// reference uses neither the derived merge table nor the heap. Identifiers increase with rank.
    fn assert_piece_merges(model: &BytePairEncoding, piece: &[u8], buffer: &mut MergeBuffer) {
        let mut spans = (0..piece.len()).map(|i| i..i + 1).collect::<Vec<_>>();
        loop {
            let mut best = None;
            for (position, pair) in spans.windows(2).enumerate() {
                let bytes = &piece[pair[0].start..pair[1].end];
                if let Some(&id) = model.token_ids.get(bytes)
                    && best.is_none_or(|(rank, _)| id < rank)
                {
                    best = Some((id, position));
                }
            }
            let Some((_, position)) = best else {
                break;
            };
            let right = spans.remove(position + 1);
            spans[position].end = right.end;
        }

        // A preceding token could also merge with the piece, but a match boundary prevents that merge.
        let prefix = model.token_ids[b"a".as_slice()];
        let mut expected = vec![prefix];
        expected.extend(spans.into_iter().map(|span| model.token_ids[&piece[span]]));
        let symbols = piece.iter().map(|byte| model.token_ids[&[*byte][..]]);
        let mut tokens = vec![prefix];
        buffer.apply_merges(&model.merges, symbols.clone(), &mut tokens);
        assert_eq!(tokens, expected, "heap on {piece:?}");

        tokens.truncate(1);
        tokens.extend(symbols);
        merge_short_piece(&model.merges, &mut tokens, 1);
        assert_eq!(tokens, expected, "linear scan on {piece:?}");
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_from_ranks() {
        // No pair in the vocabulary can merge to form `xyz`, but a direct match still wins.
        let mut vocab = ranks();
        vocab.push(b"xyz".to_vec());
        let tokenizer = BytePairEncodingTokenizer::from_ranks(vocab, "(?s).+", Vec::new()).unwrap();
        assert_eq!(tokenizer.token_bytes(0), Some([0].as_slice()));
        assert_eq!(tokenizer.encode("xyz", SpecialTokenEncoding::Parse), Ok(vec![263]));
        assert_eq!(tokenizer.encode("xyz!", SpecialTokenEncoding::Parse), Ok(vec![120, 121, 122, 33]));

        let tokenizer =
            BytePairEncodingTokenizer::from_ranks(ranks(), "(?s).+", vec!["<s>".into(), "<s>!".into()]).unwrap();
        assert_eq!(tokenizer.encode("<s>!<s>", SpecialTokenEncoding::Parse), Ok(vec![1, 0]));
        assert_streamed_encoding(&tokenizer, "<s>!<s>", SpecialTokenEncoding::Parse);
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_from_ranks_errors() {
        let invalid = |vocab, pattern: &str, special| {
            BytePairEncodingTokenizer::from_ranks(vocab, pattern, special).unwrap_err().to_string()
        };
        assert_eq!(
            invalid(ranks(), "(", vec![]),
            "`pattern` is not a valid regular expression: Parsing error at position 1: Opening parenthesis \
            without closing parenthesis"
        );
        assert_eq!(invalid(ranks(), ".", vec![String::new()]), "special token `0` must be a non-empty string");
        assert_eq!(invalid(ranks(), ".", vec!["ab".into(); 2]), "special tokens `0` and `1` share the string `ab`");

        assert_eq!(invalid(Vec::new(), ".", vec![]), "`vocab` must have at least `256` entries but has `0`");
        let mut vocab = ranks();
        vocab.swap(3, 4);
        assert_eq!(invalid(vocab, ".", vec![]), "`vocab[3]` must be the single byte `0x03`");

        let mut vocab = ranks();
        vocab.push(Vec::new());
        assert_eq!(invalid(vocab, ".", vec![]), "`vocab[263]` must be a non-empty byte string");
        let mut vocab = ranks();
        vocab.push(b"ab".to_vec());
        assert_eq!(invalid(vocab, ".", vec![]), "`vocab[263]` repeats the bytes of `vocab[257]`");
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_vocabulary_size() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.vocabulary_size(), 269);
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_token_id() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.token_id("<s>"), Some(1));
        assert_eq!(tokenizer.token_id("<SPECIAL_4>"), Some(4));
        assert_eq!(tokenizer.token_id("ab"), Some(263));
        assert_eq!(tokenizer.token_id("é"), Some(265));
        assert_eq!(tokenizer.token_id("zz"), None);
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_special_token_id() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.special_token_id("<unk>"), Some(0));
        assert_eq!(tokenizer.special_token_id("ab"), None);
        assert_eq!(tokenizer.special_token_id("zz"), None);
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_token_ids_for_bytes() {
        let mut special = special_tokens();
        special[1] = "ab".to_string();
        let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks(), MISTRAL_5_PATTERN, special).unwrap();
        assert_eq!(tokenizer.token_ids_for_bytes(&[0xc3]).collect::<Vec<_>>(), vec![201]);
        assert_eq!(tokenizer.token_ids_for_bytes(b"zz").next(), None);

        // String lookup prefers the special token. Both identifiers have the same bytes.
        let mut ids = tokenizer.token_ids_for_bytes(b"ab").collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 263]);
        assert_eq!(tokenizer.token_id("ab"), Some(1));
        assert_eq!(tokenizer.special_token_id("ab"), Some(1));
        assert!(!tokenizer.is_special_token(263));
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_token() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.token(1), Some("<s>"));
        assert_eq!(tokenizer.token(263), Some("ab"));
        assert_eq!(tokenizer.token(201), None);
        assert_eq!(tokenizer.token(269), None);
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_token_bytes() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.token_bytes(1), Some(b"<s>".as_slice()));
        assert_eq!(tokenizer.token_bytes(201), Some([0xc3].as_slice()));
        assert_eq!(tokenizer.token_bytes(265), Some("é".as_bytes()));
        assert_eq!(tokenizer.token_bytes(269), None);
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_is_special_token() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert!(tokenizer.is_special_token(5));
        assert!(!tokenizer.is_special_token(6));
        assert!(!tokenizer.is_special_token(201));
        assert!(!tokenizer.is_special_token(TokenId::MAX));
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_encode() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
    fn test_byte_pair_encoding_tokenizer_encode_special_tokens() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.encode("<s>a", SpecialTokenEncoding::Parse), Ok(vec![1, 103]));
        assert_eq!(tokenizer.encode("<SPECIAL_5>", SpecialTokenEncoding::Parse), Ok(vec![5]));

        // Literal handling encodes special token strings as ordinary text, which the pattern splits into `<s` and `>a`.
        assert_eq!(tokenizer.encode("<s>a", SpecialTokenEncoding::Literal), Ok(vec![66, 121, 68, 103]));
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_encode_errors() {
        // Patterns that backtrack excessively fail instead of running for an unbounded amount of time.
        let tokenizer = with_pattern("(?:a(?=a)|a)*c");
        assert!(matches!(
            tokenizer.encode(&"a".repeat(64), SpecialTokenEncoding::Literal),
            Err(TokenizerError::Encoding { message })
                if message == "the `pattern` regular expression failed: Error executing regex: Max limit for \
                    backtracking count exceeded",
        ));
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_encode_with_alignment() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
    fn test_byte_pair_encoding_tokenizer_encode_with_alignment_special_tokens() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
    fn test_byte_pair_encoding_tokenizer_encode_with_alignment_unmatched_text() {
        // The pattern drops the dashes and also has empty matches next to them.
        let tokenizer = with_pattern("[a-z]*");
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
    fn test_byte_pair_encoding_tokenizer_encoder() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
        let tokenizer = with_pattern("[ab]+");
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Literal);
        assert_eq!(encoder.process("abcc"), Ok(vec![263]));
        assert_eq!(encoder.finish("ab"), Ok(vec![263]));
    }

    #[test]
    fn test_byte_pair_encoding_tokenizer_decode() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
    fn test_byte_pair_encoding_tokenizer_decode_with_alignment() {
        // Tokens 201 and 175 are the bytes of `é`. The special token between 201 and 263 ends the first character.
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
    fn test_byte_pair_encoding_tokenizer_decoder() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        assert_eq!(tokenizer.decoder(SpecialTokenDecoding::Keep).process(&[1, 263]), Ok("<s>ab".to_string()));
        assert_eq!(tokenizer.decoder(SpecialTokenDecoding::Skip).process(&[1, 263]), Ok("ab".to_string()));
    }

    #[test]
    fn test_byte_pair_encoding_token_decoder_process() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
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
    fn test_byte_pair_encoding_token_decoder_finish() {
        let tokenizer = with_pattern(MISTRAL_5_PATTERN);
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Keep);
        assert_eq!(decoder.process(&[103, 201]), Ok("a".to_string()));
        assert_eq!(decoder.finish(&[175, 201]), Ok("é\u{fffd}".to_string()));
    }

    #[test]
    fn test_byte_pair_encoding_encode_piece_buffer_reuse() {
        let model = with_pattern("(?s).+").model;
        let mut buffer = MergeBuffer::default();
        let mut tokens = Vec::new();
        model.encode_piece(b"ab", &mut tokens, &mut buffer);
        assert_eq!(tokens, vec![263]);
        assert_eq!(buffer.symbols.capacity(), 0);

        // An outlier leaves the buffer for ordinary heap merges intact.
        let count = SHORT_PIECE_LENGTH + 1;
        tokens.clear();
        model.encode_piece(&b"ab".repeat(count), &mut tokens, &mut buffer);
        assert_eq!(tokens, vec![263; count]);
        let capacities = (buffer.symbols.capacity(), buffer.queue.capacity());
        assert!(capacities.0 >= 2 * count && capacities.1 >= count);

        for length in [MAXIMUM_RETAINED_PIECE_LENGTH + 1, 2 * count] {
            let mut piece = b"ab".repeat(length / 2);
            let mut expected = vec![263; length / 2];
            if length % 2 == 1 {
                piece.push(b'a');
                expected.push(103);
            }
            tokens.clear();
            model.encode_piece(&piece, &mut tokens, &mut buffer);
            assert_eq!(tokens, expected);
            assert_eq!((buffer.symbols.capacity(), buffer.queue.capacity()), capacities);
        }
    }

    #[test]
    fn test_merge_buffer_apply_merges() {
        // Tokens 0 and 1 are `a` and `b`. Token 2 is `ab`, token 3 is `aa`, and token 4 is `aab`.
        let merges = HashMap::from([
            ((0, 1), Merge::new(0, 2)),
            ((0, 0), Merge::new(1, 3)),
            ((3, 1), Merge::new(2, 4)),
            ((0, 2), Merge::new(2, 4)),
        ]);

        // A piece of fewer than two symbols has nothing to merge.
        let mut buffer = MergeBuffer::default();
        let mut tokens = Vec::new();
        buffer.apply_merges(&merges, [].into_iter(), &mut tokens);
        buffer.apply_merges(&merges, [0].into_iter(), &mut tokens);
        assert_eq!(tokens, vec![0]);

        // The lowest rank merges first, so `aab` becomes `a ab` and then `aab` through the second split.
        let mut tokens = Vec::new();
        buffer.apply_merges(&merges, [0, 0, 1].into_iter(), &mut tokens);
        assert_eq!(tokens, vec![4]);

        // The leftmost pair wins ties, and merged symbols cannot merge again with a consumed neighbor.
        let mut tokens = vec![7];
        buffer.apply_merges(&merges, [0, 0, 0].into_iter(), &mut tokens);
        assert_eq!(tokens, vec![7, 3, 0]);
    }

    #[test]
    fn test_merge_buffer_apply_merges_exhaustive() {
        // All 65 ordered subsets of the four pairs over the alphabet {a, b}.
        let mut tables = vec![Vec::new()];
        let mut index = 0;
        while index < tables.len() {
            for pair in [b"aa", b"ab", b"ba", b"bb"] {
                if !tables[index].contains(pair) {
                    let mut table = tables[index].clone();
                    table.push(*pair);
                    tables.push(table);
                }
            }
            index += 1;
        }

        let mut buffer = MergeBuffer::default();
        for table in tables {
            let mut vocab = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
            vocab.extend(table.into_iter().map(|pair| pair.to_vec()));
            let tokenizer = BytePairEncodingTokenizer::from_ranks(vocab, ".", special_tokens()).unwrap();
            for length in 0..=6 {
                for mask in 0..1 << length {
                    let piece = (0..length).map(|i| if mask & (1 << i) == 0 { b'a' } else { b'b' }).collect::<Vec<_>>();
                    assert_piece_merges(&tokenizer.model, &piece, &mut buffer);
                }
            }
        }
    }

    #[test]
    fn test_merge_buffer_apply_merges_overlapping_pairs() {
        // Both splits of aaa and aab are legal. Repeated bytes create ties and leave stale candidates in the heap.
        let mut vocab = ranks();
        vocab.extend(["aa", "aaa", "aab", "ba", "bb", "abab", "aabb"].map(|word| word.as_bytes().to_vec()));
        let tokenizer = BytePairEncodingTokenizer::from_ranks(vocab, ".", special_tokens()).unwrap();
        let mut state = 17u32;
        let mut buffer = MergeBuffer::default();
        for length in [SHORT_PIECE_LENGTH - 1, SHORT_PIECE_LENGTH, SHORT_PIECE_LENGTH + 1, 37, 101] {
            for _ in 0..16 {
                let piece = (0..length)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        b'a' + (state >> 31) as u8
                    })
                    .collect::<Vec<_>>();
                assert_piece_merges(&tokenizer.model, &piece, &mut buffer);
            }
        }
    }
}
