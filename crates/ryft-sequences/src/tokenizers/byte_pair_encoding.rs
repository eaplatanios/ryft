//! Match literal token strings, recover the origins of tokens and decode UTF-8 incrementally for both byte pair
//! encoding (BPE) tokenizers. The Tekken tokenizer also uses this module to merge symbols by rank.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::mem::take;
use std::ops::Range;
use std::str::from_utf8;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::tokenizers::{Bytes, TokenId, TokenizerError, Tokens};
use crate::{AlignmentBuilder, Processed};

// TODO(eaplatanios): Review this module.

/// BPE merge of a pair of adjacent tokens.
#[derive(Copy, Clone, Debug)]
pub(super) struct Merge {
    /// Priority of this merge, where lower ranks merge first.
    rank: usize,

    /// Identifier of the token that this merge produces.
    id: TokenId,
}

impl Merge {
    /// Creates a [`Merge`] with priority `rank` that produces the token with identifier `id`.
    pub(super) fn new(rank: usize, id: TokenId) -> Self {
        Self { rank, id }
    }
}

/// Origin of each token, i.e., the range of bytes in the original text that the token comes from.
///
/// An origin can start or end inside a character. If the origins of two neighboring tokens overlap, the tokens split
/// the replacement of one space, and the boundary between them has no position in the original text. Any other boundary
/// corresponds to the end of the first origin and to the start of the second. These positions differ if the tokenizer
/// dropped the text between them.
pub(super) type TokenOrigins = Vec<Range<usize>>;

/// Cursor that recovers the origins of tokens from the symbols that BPE merged into them.
///
/// Merging only concatenates symbols. The spellings of the tokens therefore consume the initial symbols of the text in
/// order, and each token comes from the bytes of its symbols. The cursor reports an error if a token does not consist
/// of whole symbols, or if the tokens and symbols do not end together.
pub(super) struct OriginCursor<'o, I: Iterator<Item = &'o [u8]>> {
    /// Text that the tokens encode, which can be part of the original text.
    text: &'o str,

    /// Position of `text` in the original text.
    offset: usize,

    /// Spellings of the tokens after the current one.
    spellings: I,

    /// Part of the current token's spelling that its next symbols must match. It is empty between tokens.
    remaining: &'o [u8],

    /// Position of the current token's first symbol in the original text.
    start: usize,

    /// Origins of the completed tokens.
    origins: &'o mut TokenOrigins,
}

impl<'o, I: Iterator<Item = &'o [u8]>> OriginCursor<'o, I> {
    /// Creates an [`OriginCursor`] that appends the origins of the tokens with the given `spellings` to `origins`. The
    /// tokens encode `text`, which starts at byte `offset` of the original text.
    pub(super) fn new(text: &'o str, offset: usize, spellings: I, origins: &'o mut TokenOrigins) -> Self {
        Self { text, offset, spellings, remaining: &[], start: offset, origins }
    }

    /// Matches the next initial `symbol`, which comes from the bytes in `range` of the text. Several symbols can come
    /// from the same bytes.
    pub(super) fn advance(&mut self, symbol: &[u8], range: Range<usize>) -> Result<(), TokenizerError> {
        if self.remaining.is_empty() {
            self.remaining = self.spellings.next().unwrap_or_default();
            self.start = self.offset + range.start;
        }

        self.remaining = self.remaining.strip_prefix(symbol).ok_or_else(|| TokenizerError::Encoding {
            message: format!(
                "the tokens of `{}` do not match the input at byte `{}`",
                self.text,
                self.offset + range.start,
            ),
        })?;

        if self.remaining.is_empty() {
            self.origins.push(self.start..self.offset + range.end);
        }

        Ok(())
    }

    /// Checks that the tokens end with the last symbol of the text.
    pub(super) fn finish(mut self) -> Result<(), TokenizerError> {
        if !self.remaining.is_empty() || self.spellings.next().is_some() {
            return Err(TokenizerError::Encoding {
                message: format!(
                    "the tokens of `{}` continue after its end at byte `{}`",
                    self.text,
                    self.offset + self.text.len(),
                ),
            });
        }
        Ok(())
    }
}

/// Aligns `tokens` with the bytes of `text` according to the `origins` of the tokens.
pub(super) fn align_tokens(
    text: &str,
    tokens: Vec<TokenId>,
    origins: TokenOrigins,
) -> Processed<Bytes, Tokens, Vec<TokenId>> {
    let mut builder = AlignmentBuilder::new();
    let mut end = 0;
    for (position, source) in origins.into_iter().enumerate() {
        // Overlapping origins split the replacement of one space, and the text has no boundary there. If the tokenizer
        // dropped the text between two origins, both ends of that text correspond to the boundary between the tokens.
        if end <= source.start {
            builder.add_boundary(end, position);
        }
        if end < source.start {
            builder.add_boundary(source.start, position);
        }

        end = source.end;
        builder.add_shared(source, position..position + 1);
    }

    builder.add_boundary(end, tokens.len());
    builder.add_boundary(text.len(), tokens.len());

    // The encoder records one entry per token, which is a non-empty range of `text`.
    let alignment = builder.build(text.len(), tokens.len()).unwrap();
    Processed::new(text.len(), tokens.len(), tokens, alignment).unwrap()
}

/// Applies `merges`, keyed by the pair of token identifiers that they merge, to the symbols of a piece and appends its
/// final identifiers to `tokens`. The adjacent pair with the lowest rank merges first, and the leftmost pair wins ties.
pub(super) fn apply_merges(
    merges: &HashMap<(TokenId, TokenId), Merge>,
    mut symbols: Vec<TokenId>,
    tokens: &mut Vec<TokenId>,
) {
    // Fewer than two symbols have no pair to merge, which is the common case of a piece that is a single character.
    if symbols.len() < 2 {
        tokens.extend(symbols);
        return;
    }

    // The symbols form a doubly linked list so that merging two of them takes constant time, and a heap orders the
    // candidate merges by rank and then by position. Entries whose pair changed after they were queued are stale and
    // skipped, which is detected by looking the current pair up again.
    let count = symbols.len();
    let mut previous = (0..count).map(|position| position.checked_sub(1)).collect::<Vec<_>>();
    let mut next = (0..count).map(|position| Some(position + 1).filter(|next| *next < count)).collect::<Vec<_>>();
    let mut consumed = vec![false; count];
    let mut queue = BinaryHeap::new();
    for position in 1..count {
        if let Some(merge) = merges.get(&(symbols[position - 1], symbols[position])) {
            queue.push(Reverse((merge.rank, position - 1, merge.id)));
        }
    }

    while let Some(Reverse((rank, position, id))) = queue.pop() {
        if consumed[position] {
            continue;
        }

        let Some(right) = next[position] else {
            continue;
        };

        match merges.get(&(symbols[position], symbols[right])) {
            Some(merge) if merge.rank == rank && merge.id == id => {}
            _ => continue,
        }

        symbols[position] = id;
        consumed[right] = true;
        next[position] = next[right];
        if let Some(following) = next[right] {
            previous[following] = Some(position);
        }

        if let Some(left) = previous[position]
            && let Some(merge) = merges.get(&(symbols[left], symbols[position]))
        {
            queue.push(Reverse((merge.rank, left, merge.id)));
        }

        if let Some(following) = next[position]
            && let Some(merge) = merges.get(&(symbols[position], symbols[following]))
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

/// Bytes that a [`TokenDecoder`](crate::TokenDecoder) received but did not decode yet, together with the positions that
/// align its text with the tokens. All positions count from the start of the stream.
#[derive(Clone, Debug, Default)]
pub(super) struct PendingBytes {
    /// Bytes that are not part of the text yet.
    pub(super) bytes: Vec<u8>,

    /// Positions of the tokens that are not fully decoded yet, each with the number of bytes in the stream up to its
    /// end. This is empty if the decoder does not record an alignment.
    tokens: VecDeque<(usize, usize)>,

    /// Number of tokens that the decoder received.
    token_count: usize,

    /// Number of bytes that were already decoded.
    decoded_count: usize,

    /// Number of bytes of the decoded text.
    text_length: usize,
}

impl PendingBytes {
    /// Ends the next token, whose bytes are the last ones in [`Self::bytes`]. A token without bytes has no text. If
    /// `aligned` is `true`, the token becomes an origin of the text that its bytes decode to.
    #[inline]
    pub(super) fn end_token(&mut self, aligned: bool) {
        if aligned {
            self.tokens.push_back((self.token_count, self.decoded_count + self.bytes.len()));
        }
        self.token_count += 1;
    }

    /// Records the next token, whose entire text is `token_text`. The caller appends that text to the output itself.
    /// There must be no pending bytes.
    #[inline]
    pub(super) fn add_text_token(&mut self, token_text: &str, alignment: Option<&mut AlignmentBuilder>) {
        debug_assert!(self.bytes.is_empty(), "a token with text cannot follow pending bytes");
        if alignment.is_some() {
            self.tokens.push_back((self.token_count, self.decoded_count + token_text.len()));
        }
        self.token_count += 1;
        self.align(token_text.len(), token_text, alignment);
    }

    /// Appends the text of the pending bytes to `text` and adds its origins to `alignment`, if present. Invalid
    /// sequences become `U+FFFD` as in [`String::from_utf8_lossy`]. An incomplete character at the end stays pending
    /// unless `finish` is `true`, so decoding a stream in chunks yields the lossy decoding of all of its bytes.
    pub(super) fn decode_utf8(
        &mut self,
        finish: bool,
        text: &mut String,
        mut alignment: Option<&mut AlignmentBuilder>,
    ) {
        let mut bytes = take(&mut self.bytes);
        let mut remaining = bytes.as_slice();
        loop {
            match from_utf8(remaining) {
                Ok(valid) => {
                    self.push_text(valid.len(), valid, text, alignment);
                    remaining = &[];
                    break;
                }
                Err(error) => {
                    let (valid, invalid) = remaining.split_at(error.valid_up_to());
                    self.push_text(valid.len(), from_utf8(valid).unwrap(), text, alignment.as_deref_mut());
                    remaining = invalid;
                    let length = match error.error_len() {
                        Some(length) => length,
                        None if finish => invalid.len(),
                        None => break,
                    };
                    self.push_text(length, "\u{fffd}", text, alignment.as_deref_mut());
                    remaining = &remaining[length..];
                }
            }
        }

        let decoded = bytes.len() - remaining.len();
        bytes.drain(..decoded);
        self.bytes = bytes;
    }

    /// Appends `decoded`, the text of the next `length` bytes, to `text` and adds its origins to `alignment`, if
    /// present. The caller removes these bytes from [`Self::bytes`].
    #[inline]
    pub(super) fn push_text(
        &mut self,
        length: usize,
        decoded: &str,
        text: &mut String,
        alignment: Option<&mut AlignmentBuilder>,
    ) {
        text.push_str(decoded);
        self.align(length, decoded, alignment);
    }

    /// Advances past the next `length` bytes, which decode to `decoded`, and adds the origins of that text to
    /// `alignment`, if present. `decoded` either equals these bytes or is a single character that replaces them.
    fn align(&mut self, length: usize, decoded: &str, alignment: Option<&mut AlignmentBuilder>) {
        let start = self.decoded_count;
        let text_start = self.text_length;
        self.decoded_count += length;
        self.text_length += decoded.len();
        let Some(alignment) = alignment else {
            self.tokens.clear();
            return;
        };

        if text_start == 0 {
            alignment.add_boundary(0, 0);
        }

        let mut token_start = start;
        while let Some(&(token, token_end)) = self.tokens.front() {
            let end = token_end.min(self.decoded_count);

            // A token contributes to every character that contains one of its bytes.
            let (text_end, is_boundary) = if end == self.decoded_count {
                (decoded.len(), true)
            } else {
                (decoded.ceil_char_boundary(end - start), decoded.is_char_boundary(end - start))
            };
            if token_start < end {
                let origin = decoded.floor_char_boundary(token_start - start);
                alignment.add_shared(token..token + 1, text_start + origin..text_start + text_end);
            }

            // The remaining bytes of the token are not decoded yet.
            if token_end > self.decoded_count {
                break;
            }

            if is_boundary {
                alignment.add_boundary(token + 1, text_start + text_end);
            }
            self.tokens.pop_front();
            token_start = end;
        }
    }
}

/// Builds a matcher for the literal token strings in `contents`, or returns [`None`] for an empty list. Each match
/// identifies the token by its index in `contents`. If construction fails, `path` identifies the field of the tokenizer
/// definition that supplied the strings.
///
/// The tokenizer matches the longest token at the earliest position and applies BPE to the gaps between matches.
/// For example, with tokens `<a>` and `<a>!`, the matcher finds `<a>!` and then `<a>` in `x<a>!<a>`.
pub(super) fn literal_token_matcher(
    contents: &[impl AsRef<str>],
    path: &str,
) -> Result<Option<AhoCorasick>, TokenizerError> {
    if contents.is_empty() {
        return Ok(None);
    }

    AhoCorasick::builder()
        .match_kind(MatchKind::LeftmostLongest)
        .build(contents.iter().map(AsRef::as_ref))
        .map(Some)
        .map_err(|error| TokenizerError::UnsupportedDefinition {
            message: format!("failed to build the literal token matcher for `{path}`: {error}"),
        })
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_origin_cursor_advance() {
        // The text starts at byte 5. The first token covers one byte of `é`, and the second covers the other and `a`.
        let mut origins = vec![0..5];
        let spellings = [b"\xc3".as_slice(), b"\xa9a", b" b"];
        let mut cursor = OriginCursor::new("éa b", 5, spellings.into_iter(), &mut origins);
        for (position, byte) in "éa b".bytes().enumerate() {
            assert_eq!(cursor.advance(&[byte], position..position + 1), Ok(()));
        }
        assert_eq!(cursor.finish(), Ok(()));
        assert_eq!(origins, vec![0..5, 5..6, 6..8, 8..10]);

        // Several symbols can come from the same space, even if they belong to different tokens.
        let mut origins = Vec::new();
        let spellings = [b"<0xE2>".as_slice(), b"<0x96><0x81>a"];
        let mut cursor = OriginCursor::new(" a", 0, spellings.into_iter(), &mut origins);
        for symbol in ["<0xE2>", "<0x96>", "<0x81>"] {
            assert_eq!(cursor.advance(symbol.as_bytes(), 0..1), Ok(()));
        }
        assert_eq!(cursor.advance(b"a", 1..2), Ok(()));
        assert_eq!(cursor.finish(), Ok(()));
        assert_eq!(origins, vec![0..1, 0..2]);
    }

    #[test]
    fn test_origin_cursor_advance_errors() {
        // The second token does not start with the next symbol.
        let mut origins = Vec::new();
        let mut cursor = OriginCursor::new("ab", 3, [b"a".as_slice(), b"c"].into_iter(), &mut origins);
        assert_eq!(cursor.advance(b"a", 0..1), Ok(()));
        assert!(matches!(
            cursor.advance(b"b", 1..2),
            Err(TokenizerError::Encoding { message })
                if message == "the tokens of `ab` do not match the input at byte `4`",
        ));

        // A token cannot end inside a symbol.
        let mut origins = Vec::new();
        let mut cursor = OriginCursor::new("é", 0, [b"<0x".as_slice()].into_iter(), &mut origins);
        assert!(matches!(
            cursor.advance(b"<0xC3>", 0..1),
            Err(TokenizerError::Encoding { message })
                if message == "the tokens of `é` do not match the input at byte `0`",
        ));

        // The tokens end before the symbols do.
        let mut origins = Vec::new();
        let mut cursor = OriginCursor::new("ab", 0, [b"a".as_slice()].into_iter(), &mut origins);
        assert_eq!(cursor.advance(b"a", 0..1), Ok(()));
        assert!(matches!(
            cursor.advance(b"b", 1..2),
            Err(TokenizerError::Encoding { message })
                if message == "the tokens of `ab` do not match the input at byte `1`",
        ));
    }

    #[test]
    fn test_origin_cursor_finish() {
        // The symbols end inside a token.
        let mut origins = Vec::new();
        let mut cursor = OriginCursor::new("a", 3, [b"ab".as_slice()].into_iter(), &mut origins);
        assert_eq!(cursor.advance(b"a", 0..1), Ok(()));
        assert!(matches!(
            cursor.finish(),
            Err(TokenizerError::Encoding { message })
                if message == "the tokens of `a` continue after its end at byte `4`",
        ));

        // The symbols end before another token.
        let mut origins = Vec::new();
        let mut cursor = OriginCursor::new("a", 3, [b"a".as_slice(), b"b"].into_iter(), &mut origins);
        assert_eq!(cursor.advance(b"a", 0..1), Ok(()));
        assert!(matches!(
            cursor.finish(),
            Err(TokenizerError::Encoding { message })
                if message == "the tokens of `a` continue after its end at byte `4`",
        ));
    }

    #[test]
    fn test_align_tokens() {
        // The text consists of a dropped byte, a token, two dropped bytes, two tokens that split the replacement of a
        // space, and a dropped byte.
        let (tokens, alignment) = align_tokens("-ab-- c-", vec![4, 5, 6], vec![1..3, 5..6, 5..7]).into_parts();
        assert_eq!(tokens, vec![4, 5, 6]);
        assert_eq!((alignment.source_extent(), alignment.target_extent()), (8, 3));
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![1..3]));
        assert_eq!(alignment.sources(&[1..2]), Ok(vec![5..6]));
        assert_eq!(alignment.sources(&[2..3]), Ok(vec![5..7]));

        // The boundaries inside a token or inside dropped text have no position between the tokens. Neither does the
        // boundary between the tokens that split the space.
        let boundaries = (0..=8).map(|boundary| alignment.target_boundaries(boundary).unwrap()).collect::<Vec<_>>();
        assert_eq!(boundaries, vec![vec![0], vec![0], vec![], vec![1], vec![], vec![1], vec![], vec![3], vec![3]]);

        // Without tokens, both ends of the text correspond to the only boundary of the output.
        let (tokens, alignment) = align_tokens("--", vec![], vec![]).into_parts();
        assert!(tokens.is_empty());
        assert_eq!(alignment.target_boundaries(0), Ok(vec![0]));
        assert_eq!(alignment.target_boundaries(2), Ok(vec![0]));
    }

    #[test]
    fn test_apply_merges() {
        // Tokens 0 and 1 are `a` and `b`. Token 2 is `ab`, token 3 is `aa`, and token 4 is `aab`.
        let merges = HashMap::from([
            ((0, 1), Merge::new(0, 2)),
            ((0, 0), Merge::new(1, 3)),
            ((3, 1), Merge::new(2, 4)),
            ((0, 2), Merge::new(2, 4)),
        ]);

        // A piece of fewer than two symbols has nothing to merge.
        let mut tokens = Vec::new();
        apply_merges(&merges, Vec::new(), &mut tokens);
        apply_merges(&merges, vec![0], &mut tokens);
        assert_eq!(tokens, vec![0]);

        // The lowest rank merges first, so `aab` becomes `a ab` and then `aab` through the second split.
        let mut tokens = Vec::new();
        apply_merges(&merges, vec![0, 0, 1], &mut tokens);
        assert_eq!(tokens, vec![4]);

        // The leftmost pair wins ties, and merged symbols cannot merge again with a consumed neighbor.
        let mut tokens = vec![7];
        apply_merges(&merges, vec![0, 0, 0], &mut tokens);
        assert_eq!(tokens, vec![7, 3, 0]);
    }

    #[test]
    fn test_pending_bytes_add_text_token() {
        // The first token is skipped, so both boundaries around it correspond to the start of the text.
        let mut pending = PendingBytes::default();
        let mut builder = AlignmentBuilder::new();
        pending.end_token(true);
        pending.add_text_token("é", Some(&mut builder));
        pending.add_text_token("ab", Some(&mut builder));
        let alignment = builder.build::<Tokens, Bytes>(3, 4).unwrap();
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![1..2]));
        assert_eq!(alignment.sources(&[2..4]), Ok(vec![2..3]));
        let boundaries = (0..=3).map(|boundary| alignment.target_boundaries(boundary).unwrap()).collect::<Vec<_>>();
        assert_eq!(boundaries, vec![vec![0], vec![0], vec![2], vec![4]]);
    }

    #[test]
    fn test_pending_bytes_decode_utf8() {
        let mut pending = PendingBytes { bytes: "aé".as_bytes().to_vec(), ..PendingBytes::default() };
        let mut text = String::new();
        pending.decode_utf8(false, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes.as_slice()), ("aé", [].as_slice()));

        // An incomplete trailing character stays pending, and invalid bytes become replacement characters.
        let mut pending = PendingBytes { bytes: vec![b'a', 0xff, b'b', 0xc3], ..PendingBytes::default() };
        let mut text = String::new();
        pending.decode_utf8(false, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes.as_slice()), ("a\u{fffd}b", [0xc3].as_slice()));

        // Complete the pending character and leave the start of the next one for the following chunk.
        pending.bytes.extend_from_slice(&[0xa9, 0xe2]);
        pending.decode_utf8(false, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes.as_slice()), ("a\u{fffd}bé", [0xe2].as_slice()));

        // Finishing the stream replaces the incomplete character.
        pending.decode_utf8(true, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes.as_slice()), ("a\u{fffd}bé\u{fffd}", [].as_slice()));
    }

    #[test]
    fn test_pending_bytes_decode_utf8_with_alignment() {
        // The tokens split `é` and the invalid sequence `0xe2 0x96`. The token without bytes is inside `é`.
        let tokens = [b"a\xc3".as_slice(), b"", b"\xa9b", b"\xe2", b"\x96", b"c"];
        let text = "aéb\u{fffd}c";
        for chunk_length in 1..=tokens.len() {
            let mut pending = PendingBytes::default();
            let mut builder = AlignmentBuilder::new();
            let mut decoded = String::new();
            for chunk in tokens.chunks(chunk_length) {
                for token in chunk {
                    pending.bytes.extend_from_slice(token);
                    pending.end_token(true);
                }
                pending.decode_utf8(false, &mut decoded, Some(&mut builder));
            }
            pending.decode_utf8(true, &mut decoded, Some(&mut builder));
            assert_eq!(decoded, text);

            // Both tokens of a split character are origins of all of its bytes.
            let alignment = builder.build::<Tokens, Bytes>(tokens.len(), text.len()).unwrap();
            let origins = text.char_indices().map(|(start, character)| {
                let bytes = (start..start + character.len_utf8())
                    .map(|byte| alignment.sources(&[byte..byte + 1]).unwrap())
                    .collect::<Vec<_>>();
                assert!(bytes.iter().all(|sources| sources == &bytes[0]));
                bytes[0].clone()
            });
            assert_eq!(
                origins.collect::<Vec<_>>(),
                vec![vec![0..1], vec![0..1, 2..3], vec![2..3], vec![3..5], vec![5..6]],
            );

            // Only the boundaries inside a character have no counterpart.
            let boundaries = (0..=6).map(|boundary| alignment.target_boundaries(boundary).unwrap());
            assert_eq!(
                boundaries.collect::<Vec<_>>(),
                vec![vec![0], vec![], vec![], vec![4], vec![], vec![7], vec![8]],
            );
        }
    }

    #[test]
    fn test_literal_token_matcher() {
        let contents = ["<a>", "<a>!", "[a]", "<|é|>"];
        assert!(matches!(literal_token_matcher(&contents[..0], "tokens"), Ok(None)));

        // The contents match literally, so `[a]` is not a character class and `|` does not separate alternatives.
        let matcher = literal_token_matcher(&contents, "tokens").unwrap().unwrap();
        let text = "x<a>!<a>a[a]<|é|>";
        let matches = matcher
            .find_iter(text)
            .map(|found| (found.pattern().as_usize(), &text[found.range()]))
            .collect::<Vec<_>>();
        assert_eq!(matches, vec![(1, "<a>!"), (0, "<a>"), (2, "[a]"), (3, "<|é|>")]);
    }
}
