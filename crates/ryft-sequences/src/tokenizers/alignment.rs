use std::ops::Range;

use crate::tokenizers::{Bytes, TokenId, TokenizerError, Tokens};
use crate::{AlignedOutput, AlignmentBuilder};

/// Origin of each token (i.e., the range of bytes in the original text that the token comes from).
///
/// An origin can start or end inside a character. If the origins of two neighboring tokens overlap, the tokens split
/// a replacement of the same original text (e.g., the marker for a space or a character that NFC composed), and the
/// boundary between them has no position in the original text. Any other boundary corresponds to the end of the first
/// origin and to the start of the second. These positions differ if the tokenizer dropped the text between them.
pub(super) type TokenOrigins = Vec<Range<usize>>;

/// Cursor that recovers the origins of tokens from the symbols that Byte Pair Encoding (BPE) merged into them.
///
/// BPE merges symbols by concatenating their spellings. The cursor matches each token's spelling against the initial
/// symbols in order. It reports an error if a token does not consist of whole symbols or if the tokens and symbols do
/// not end together.
///
/// For example, suppose that `text` is `" ab!"` and starts at byte `offset = 5` of the original text. The tokenizer
/// replaces the space with `▁` and merges the first three symbols into one token. The iterator `spellings` yields the
/// UTF-8 bytes of `"▁ab"` and then of `"!"`. The marker `▁` takes three bytes in the spelling but comes from a single
/// byte of `text`.
///
/// ```text
/// Byte Positions   5       6       7       8       9
/// Text             │       │   a   │   b   │   !   │
/// Symbols          │   ▁   │   a   │   b   │   !   │
/// Tokens           │          ▁ab          │   !   │
/// Origins          │         5..8          │ 8..9  │
/// ```
///
/// Each call to [`Self::advance`] matches one symbol. The first row shows the initial state and each subsequent row
/// shows the state after a call. The input ranges are relative to `text`. The cursor adds `offset` to record each
/// token's range in `origins`.
///
/// ```text
/// Symbol   Range   Spellings      Remaining   Start   Origins
/// ─────────────────────────────────────────────────────────────────
///   -        -     ["▁ab", "!"]      ""         5     []
///   ▁      0..1    ["!"]             "ab"       5     []
///   a      1..2    ["!"]             "b"        5     []
///   b      2..3    ["!"]             ""         5     [5..8]
///   !      3..4    []                ""         8     [5..8, 8..9]
/// ```
pub(super) struct OriginCursor<'o, I: Iterator<Item = &'o [u8]>> {
    /// Segment of text that the tokens encode. The ranges passed to [`Self::advance`] are relative to this segment.
    text: &'o str,

    /// Byte position where `text` starts in the original text.
    offset: usize,

    /// Vocabulary spellings of the tokens that the cursor has yet to start, in token order. Each item is a byte slice.
    spellings: I,

    /// Unmatched suffix of the current token's spelling. Empty between tokens.
    remaining: &'o [u8],

    /// Byte position of the first symbol of the most recently started token in the original text.
    start: usize,

    /// Byte ranges in the original text, with one range appended for each completed token.
    origins: &'o mut TokenOrigins,
}

impl<'o, I: Iterator<Item = &'o [u8]>> OriginCursor<'o, I> {
    /// Creates an [`OriginCursor`] that appends the origins of the tokens with the given `spellings` to `origins`.
    /// The tokens encode `text`, which starts at byte `offset` of the original text.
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

/// Aligns the bytes of `text` with the output `tokens`. Each entry in `origins` gives the range of input bytes that
/// produced the token at the same position.
///
/// For example, suppose that the tokenizer drops the hyphens in `"-ab-- c-"` and replaces the space with `▁`. The
/// last two tokens split the UTF-8 bytes of `▁`, so both origins include the space at byte `5`. The last token also
/// covers `c`.
///
/// ```text
/// Token Position       0       1       2
/// Token ID             4       5       6
/// Byte Origin        1..3    5..6    5..7
///
/// Token Boundary       0       1       2       3
/// Byte Boundaries   [0, 1]  [3, 5]    []    [7, 8]
/// ```
///
/// When neighboring origins meet, their common endpoint corresponds to the boundary between the tokens. Here, the gap
/// `3..5` gives token boundary `1` two corresponding byte boundaries, one on each side of the dropped hyphens. The
/// overlap at `5..6` leaves token boundary `2` without a corresponding byte boundary.
pub(super) fn align_tokens(
    text: &str,
    tokens: Vec<TokenId>,
    origins: TokenOrigins,
) -> AlignedOutput<Bytes, Tokens, Vec<TokenId>> {
    let mut builder = AlignmentBuilder::new();
    let mut end = 0;
    for (position, source) in origins.into_iter().enumerate() {
        // Tokens with overlapping origins split a replacement, and the text has no boundary there. If the tokenizer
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

    AlignedOutput::new(text.len(), tokens.len(), tokens, alignment).unwrap()
}

/// Aligns the `token_count` input tokens with the bytes of the decoded `text`. The decoder has already recorded the
/// origins and exact boundaries in `builder`. The token count includes skipped tokens.
///
/// For example, suppose that the first two tokens supply the UTF-8 bytes `0xC3` and `0xA9` of `é`, the decoder skips a
/// special token, and the last token supplies `!`. The result is `"é!"`.
///
/// ```text
/// Token Position       0       1       2       3
/// Token Bytes         0xC3    0xA9  Skipped   0x21
/// Output Byte Range   0..2    0..2     -      2..3
///
/// Token Boundary       0       1       2       3       4
/// Byte Boundaries     [0]     []      [2]     [2]     [3]
/// ```
///
/// The decoder attributes both bytes of `é` to both tokens. Token boundary `1` falls inside the character, so the
/// decoder records no corresponding byte boundary. The skipped token contributes no text, so token boundaries `2`
/// and `3` both correspond to byte boundary `2`.
pub(super) fn align_text(
    token_count: usize,
    text: String,
    builder: AlignmentBuilder,
) -> AlignedOutput<Tokens, Bytes, String> {
    // The decoder adds the origins in order, and each one is within the tokens and the text.
    let alignment = builder.build(token_count, text.len()).unwrap();
    AlignedOutput::new(token_count, text.len(), text, alignment).unwrap()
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
}
