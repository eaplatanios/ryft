//! Match literal token strings, recover the origins of tokens and decode UTF-8 incrementally for both byte pair
//! encoding (BPE) tokenizers. The Tekken tokenizer also uses this module to merge symbols by rank.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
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

/// Origin of each token, i.e., the range of bytes in the original text that the token comes from, or [`None`] for a
/// token that a template generates.
///
/// An origin can start or end inside a character. If the origins of two neighboring tokens overlap, the tokens split
/// the replacement of one space, and the boundary between them has no position in the original text. Any other boundary
/// corresponds to the end of the first origin and to the start of the second. These positions differ if the tokenizer
/// dropped the text between them.
pub(super) type TokenOrigins = Vec<Option<Range<usize>>>;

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
            self.origins.push(Some(self.start..self.offset + range.end));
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

/// Aligns `tokens` with the bytes of `text` according to the `origins` of the tokens. Generated tokens must precede all
/// others, so the start of the text corresponds to the boundary after the last generated token.
pub(super) fn align_tokens(
    text: &str,
    tokens: Vec<TokenId>,
    origins: TokenOrigins,
) -> Processed<Bytes, Tokens, Vec<TokenId>> {
    let mut builder = AlignmentBuilder::new();
    let mut end = 0;
    for (position, origin) in origins.into_iter().enumerate() {
        let target = position..position + 1;
        let Some(source) = origin else {
            builder.add_generated(target);
            continue;
        };

        // Overlapping origins split the replacement of one space, and the text has no boundary there. If the tokenizer
        // dropped the text between two origins, both ends of that text correspond to the boundary between the tokens.
        if end <= source.start {
            builder.add_boundary(end, position);
        }
        if end < source.start {
            builder.add_boundary(source.start, position);
        }

        end = source.end;
        builder.add_shared(source, target);
    }

    builder.add_boundary(end, tokens.len());
    builder.add_boundary(text.len(), tokens.len());

    // The encoder records one entry per token, which is either generated or a non-empty range of `text`.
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

/// Appends the text determined by the pending UTF-8 `bytes` to `text` and keeps only a trailing incomplete character in
/// `bytes`. Invalid sequences become `U+FFFD` as in [`String::from_utf8_lossy`], so appending the lossy decoding of the
/// bytes that remain at the end yields the lossy decoding of the entire byte sequence.
pub(super) fn push_complete_utf8(bytes: &mut Vec<u8>, text: &mut String) {
    let mut remaining = bytes.as_slice();
    loop {
        match from_utf8(remaining) {
            Ok(valid) => {
                text.push_str(valid);
                bytes.clear();
                break;
            }
            Err(error) => {
                text.push_str(from_utf8(&remaining[..error.valid_up_to()]).unwrap());
                remaining = &remaining[error.valid_up_to()..];
                let Some(length) = error.error_len() else {
                    bytes.drain(..bytes.len() - remaining.len());
                    break;
                };
                text.push(char::REPLACEMENT_CHARACTER);
                remaining = &remaining[length..];
            }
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
        let mut origins = vec![None, Some(0..5)];
        let spellings = [b"\xc3".as_slice(), b"\xa9a", b" b"];
        let mut cursor = OriginCursor::new("éa b", 5, spellings.into_iter(), &mut origins);
        for (position, byte) in "éa b".bytes().enumerate() {
            assert_eq!(cursor.advance(&[byte], position..position + 1), Ok(()));
        }
        assert_eq!(cursor.finish(), Ok(()));
        assert_eq!(origins, vec![None, Some(0..5), Some(5..6), Some(6..8), Some(8..10)]);

        // Several symbols can come from the same space, even if they belong to different tokens.
        let mut origins = Vec::new();
        let spellings = [b"<0xE2>".as_slice(), b"<0x96><0x81>a"];
        let mut cursor = OriginCursor::new(" a", 0, spellings.into_iter(), &mut origins);
        for symbol in ["<0xE2>", "<0x96>", "<0x81>"] {
            assert_eq!(cursor.advance(symbol.as_bytes(), 0..1), Ok(()));
        }
        assert_eq!(cursor.advance(b"a", 1..2), Ok(()));
        assert_eq!(cursor.finish(), Ok(()));
        assert_eq!(origins, vec![Some(0..1), Some(0..2)]);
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
        // space, and a dropped byte. A template generates the first token.
        let origins = vec![None, Some(1..3), Some(5..6), Some(5..7)];
        let (tokens, alignment) = align_tokens("-ab-- c-", vec![9, 4, 5, 6], origins).into_parts();
        assert_eq!(tokens, vec![9, 4, 5, 6]);
        assert_eq!((alignment.source_extent(), alignment.target_extent()), (8, 4));
        assert_eq!(alignment.has_generated_part(0), Ok(true));
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![]));
        assert_eq!(alignment.sources(&[1..2]), Ok(vec![1..3]));
        assert_eq!(alignment.sources(&[2..3]), Ok(vec![5..6]));
        assert_eq!(alignment.sources(&[3..4]), Ok(vec![5..7]));

        // The boundaries inside a token or inside dropped text have no position between the tokens. Neither does the
        // boundary between the tokens that split the space.
        let boundaries = (0..=8).map(|boundary| alignment.target_boundaries(boundary).unwrap()).collect::<Vec<_>>();
        assert_eq!(boundaries, vec![vec![1], vec![1], vec![], vec![2], vec![], vec![2], vec![], vec![4], vec![4]]);

        // Without tokens, both ends of the text correspond to the end of the output.
        let (tokens, alignment) = align_tokens("--", vec![9], vec![None]).into_parts();
        assert_eq!(tokens, vec![9]);
        assert_eq!(alignment.target_boundaries(0), Ok(vec![1]));
        assert_eq!(alignment.target_boundaries(2), Ok(vec![1]));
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
    fn test_push_complete_utf8() {
        let mut bytes = "aé".as_bytes().to_vec();
        let mut text = String::new();
        push_complete_utf8(&mut bytes, &mut text);
        assert_eq!((text.as_str(), bytes.as_slice()), ("aé", [].as_slice()));

        // An incomplete trailing character stays pending, and invalid bytes become replacement characters.
        let mut bytes = vec![b'a', 0xff, b'b', 0xc3];
        let mut text = String::new();
        push_complete_utf8(&mut bytes, &mut text);
        assert_eq!((text.as_str(), bytes.as_slice()), ("a\u{fffd}b", [0xc3].as_slice()));

        // Complete the pending character and leave the start of the next one for the following chunk.
        bytes.extend_from_slice(&[0xa9, 0xe2]);
        push_complete_utf8(&mut bytes, &mut text);
        assert_eq!((text.as_str(), bytes.as_slice()), ("a\u{fffd}bé", [0xe2].as_slice()));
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
