//! Find literal tokens and regular expression matches. During streaming, leave any suffix whose matches can still
//! change for the next chunk.

use std::ops::Range;
use std::sync::Arc;

use aho_corasick::{AhoCorasick, BuildError, MatchKind};
use bitcannon::classify::classify;
use bitcannon::regexes::TEKKEN;
use bitcannon::{Span, bitcannon_tekken};
use fancy_regex::{Assertion, Error as RegexError, Expr, LookAround, Regex};

use crate::tokenizers::TokenizerError;

// TODO(eaplatanios): Review this module.

/// Matcher for literal token strings.
///
/// The tokenizer matches the longest token at the earliest position and applies BPE to the gaps between matches.
/// For example, with tokens `<a>` and `<a>!`, the matcher finds `<a>!` and then `<a>` in `x<a>!<a>`.
#[derive(Clone, Debug)]
pub(super) struct LiteralTokenMatcher {
    /// Automaton that finds the tokens.
    matcher: AhoCorasick,

    /// Token strings in lexicographic order.
    contents: Vec<String>,

    /// Number of bytes of the longest token.
    maximum_length: usize,
}

impl LiteralTokenMatcher {
    /// Creates a [`LiteralTokenMatcher`] for the token strings in `contents`, or returns [`None`] for an empty list. If
    /// construction fails, `path` identifies the field of the serialized tokenizer that supplied the strings.
    pub(super) fn new(contents: &[impl AsRef<str>], path: &str) -> Result<Option<Self>, TokenizerError> {
        Self::from_strings(contents).map_err(|error| TokenizerError::Serialization {
            message: format!("failed to build the literal token matcher for `{path}`: {error}"),
        })
    }

    /// Builds a matcher directly from the token strings, or returns [`None`] if there are none.
    pub(super) fn from_strings(contents: &[impl AsRef<str>]) -> Result<Option<Self>, BuildError> {
        let Some(maximum_length) = contents.iter().map(|content| content.as_ref().len()).max() else {
            return Ok(None);
        };

        let matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(contents.iter().map(AsRef::as_ref))?;

        let mut contents = contents.iter().map(|content| content.as_ref().to_string()).collect::<Vec<_>>();
        contents.sort_unstable();
        Ok(Some(Self { matcher, contents, maximum_length }))
    }

    /// Returns the token strings in lexicographic order.
    pub(super) fn contents(&self) -> &[String] {
        &self.contents
    }

    /// Returns the ranges of the tokens in `text` from left to right and the position up to which they are final. If
    /// `finish` is `true`, no more text follows, and this position is the end of `text`. Otherwise, later text can
    /// complete a token that starts at this position, but it cannot change anything earlier.
    pub(super) fn find_matches(&self, text: &str, finish: bool) -> (Vec<Range<usize>>, usize) {
        let mut matches = Vec::new();
        let mut end = if finish { text.len() } else { self.unsettled_start(text, 0) };
        for found in self.matcher.find_iter(text).map(|found| found.range()) {
            if found.start >= end {
                break;
            }
            if found.end > end {
                end = self.unsettled_start(text, found.end);
            }
            matches.push(found);
        }
        (matches, end)
    }

    /// Returns the first position at or after `start` where text that follows `text` can complete a token, or the
    /// length of `text` if there is none.
    fn unsettled_start(&self, text: &str, start: usize) -> usize {
        // Only the start of a token that is longer than the rest of `text` can match that rest.
        let start = text.ceil_char_boundary(start.max((text.len() + 1).saturating_sub(self.maximum_length)));
        let is_incomplete = |remaining: &str| {
            let index = self.contents.partition_point(|content| content.as_str() <= remaining);
            self.contents.get(index).is_some_and(|content| content.starts_with(remaining))
        };
        text[start..]
            .char_indices()
            .map(|(offset, _)| start + offset)
            .find(|&position| is_incomplete(&text[position..]))
            .unwrap_or(text.len())
    }
}

/// Regular expression that splits text into the pieces that BPE encodes independently.
#[derive(Clone, Debug)]
pub(super) struct SplitPattern {
    /// Regular expression that matches the pieces.
    pattern: Regex,

    /// Whether complete inputs can use the native Tekken splitter. Mistral 5 uses a different digit rule.
    tekken: bool,

    /// Regular expression that matches from any position where `pattern` can read up to the end of the text, or
    /// [`None`] if Ryft cannot derive it from `pattern`.
    unsettled_pattern: Option<Regex>,
}

impl SplitPattern {
    /// Creates a [`SplitPattern`] from the regular expression `pattern`.
    pub(super) fn new(pattern: &str) -> Result<Self, RegexError> {
        let expression = Expr::parse_tree(pattern).ok().and_then(|tree| Self::read_past_end(&tree.expr));
        let unsettled_pattern = expression.and_then(|expression| {
            let mut pattern = String::new();
            Expr::Concat(vec![expression, Expr::Assertion(Assertion::EndText)]).to_str(&mut pattern, 0);
            Regex::new(&pattern).ok()
        });
        Ok(Self { pattern: Regex::new(pattern)?, tekken: pattern == TEKKEN, unsettled_pattern })
    }

    /// Returns the ranges of the matches in `text` from left to right and the position up to which they are final. If
    /// `finish` is `true`, no more text follows, and this position is the end of `text`. Otherwise, later text can
    /// affect whether and how the pattern matches from this position, but it cannot change anything earlier.
    pub(super) fn find_matches(&self, text: &str, finish: bool) -> Result<(Vec<Range<usize>>, usize), RegexError> {
        if self.tekken && finish && can_split_natively(text) {
            return Ok((tekken_matches(text), text.len()));
        }

        let mut matches = Vec::<Range<usize>>::new();
        let mut end = if finish { text.len() } else { self.unsettled_start(text, 0) };
        for found in self.pattern.find_iter(text) {
            let found = match found {
                Ok(found) => found.range(),
                Err(error) if finish => return Err(error),
                Err(_) => {
                    // The same search can succeed on a longer text.
                    end = matches.last().map_or(0, |found| found.end);
                    break;
                }
            };
            if found.start >= end {
                break;
            }
            if found.end > end {
                end = self.unsettled_start(text, found.end);
            }
            matches.push(found);
        }
        Ok((matches, end))
    }

    /// Returns the first position at or after `start` from which the pattern can read up to the end of `text`, or the
    /// length of `text` if there is none. This function returns `start` if the pattern has a construct that
    /// [`Self::read_past_end`] does not support.
    fn unsettled_start(&self, text: &str, start: usize) -> usize {
        let Some(pattern) = &self.unsettled_pattern else {
            return start;
        };
        match pattern.find_from_pos(text, start) {
            Ok(Some(found)) => found.start(),
            Ok(None) => text.len(),
            Err(_) => start,
        }
    }

    /// Returns an expression in which every character of `expression` can also match the end of the text. Whenever
    /// `expression` reads up to the end of the text, whether it matches or not, the result matches all of that text.
    /// A lookahead reads text without consuming it, so the result either matches the text that it reads or skips it.
    ///
    /// Returns [`None`] if `expression` depends on the text before its match, which is no longer available when
    /// encoding resumes after a piece, or if it has any other construct without an equivalent, such as a backreference.
    fn read_past_end(expression: &Expr) -> Option<Expr> {
        let or_end = |expression| Expr::Alt(vec![expression, Expr::Assertion(Assertion::EndText)]);
        Some(match expression {
            Expr::Empty => Expr::Empty,
            Expr::Any { .. } | Expr::Delegate { .. } => or_end(expression.clone()),
            Expr::Literal { val, casei } => Expr::Concat(
                val.chars()
                    .map(|character| or_end(Expr::Literal { val: character.to_string(), casei: *casei }))
                    .collect(),
            ),
            Expr::Concat(children) => Expr::Concat(children.iter().map(Self::read_past_end).collect::<Option<_>>()?),
            Expr::Alt(children) => Expr::Alt(children.iter().map(Self::read_past_end).collect::<Option<_>>()?),
            // Keep the group around an empty expression, or its quantifier would apply to the previous expression.
            Expr::Group(child) => Expr::Group(Arc::new(Self::read_past_end(child)?)),
            Expr::AtomicGroup(child) => Expr::Group(Arc::new(Self::read_past_end(child)?)),
            Expr::Repeat { child, lo, hi, greedy } => {
                Expr::Repeat { child: Box::new(Self::read_past_end(child)?), lo: *lo, hi: *hi, greedy: *greedy }
            }
            Expr::LookAround(child, LookAround::LookAhead | LookAround::LookAheadNeg) => Expr::Alt(vec![
                Expr::Concat(vec![Self::read_past_end(child)?, Expr::Assertion(Assertion::EndText)]),
                Expr::Empty,
            ]),
            _ => return None,
        })
    }
}

/// Returns whether the native Tekken and single-digit CL100K splitters can process a complete segment without
/// masking a matching error. Their spans use 32-bit byte offsets. In `fancy-regex` 0.21 only `\s+(?!\S)` adds a
/// backtracking branch per character. Bound each whitespace run to half the million stack entries or backtracks,
/// leaving room for the fixed number of branches in the other alternatives and the lookahead.
pub(super) fn can_split_natively(mut text: &str) -> bool {
    const LIMIT: usize = 500_000;
    if text.len() > u32::MAX as usize {
        return false;
    }

    // A whitespace run cannot cross a non-whitespace character. Usually the last character of the window suffices.
    // These windows only bound the runs. The splitter still sees the entire segment, including words across a cut.
    while text.len() > LIMIT {
        let end = text[..text.floor_char_boundary(LIMIT)].trim_end().len();
        if end == 0 {
            return false;
        }
        text = &text[end..];
    }
    true
}

/// Returns the ranges that the exact Tekken pattern matches in a complete segment.
fn tekken_matches(text: &str) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    let mut tags = vec![0; bytes.len()];
    classify(bytes, &mut tags);

    // The splitter needs one bit per byte for each of four streams. The last two share a scratch slice.
    let blocks = bytes.len().div_ceil(64);
    let mut scratch = vec![0; 4 * blocks];
    let (starts, rest) = scratch.split_at_mut(blocks);
    let (flags, later) = rest.split_at_mut(blocks);
    let mut spans = vec![Span::default(); bytes.len()];
    let count = bitcannon_tekken(bytes, &tags, starts, flags, later, &mut spans);
    spans[..count].iter().map(|span| span.range()).collect()
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::tokenizers::tests::MISTRAL_5_PATTERN;

    use super::*;

    #[test]
    fn test_literal_token_matcher_find_matches() {
        let contents = ["<a>", "<a>!", "[a]", "<|é|>"];
        assert!(matches!(LiteralTokenMatcher::new(&contents[..0], "tokens"), Ok(None)));

        // The contents match literally, so `[a]` is not a character class and `|` does not separate alternatives.
        let matcher = LiteralTokenMatcher::new(&contents, "tokens").unwrap().unwrap();
        let text = "x<a>!<a>a[a]<|é|>";
        assert_eq!(matcher.find_matches(text, true), (vec![1..5, 5..8, 9..12, 12..18], text.len()));

        // More text can complete `<|é|>`, or turn `<a>` into `<a>!`. No longer token starts with `[a]`.
        assert_eq!(matcher.find_matches("x[a]", false), (vec![1..4], 4));
        assert_eq!(matcher.find_matches("[a]x<|é", false), (vec![0..3], 4));
        assert_eq!(matcher.find_matches("x<a>", false), (vec![], 1));
        assert_eq!(matcher.find_matches("x<a>[", false), (vec![1..4], 4));

        // The first match contains the start of another token, which can therefore not match.
        let matcher = LiteralTokenMatcher::new(&["ab", "bc"], "tokens").unwrap().unwrap();
        assert_eq!(matcher.find_matches("ab", false), (vec![0..2], 2));
        assert_eq!(matcher.find_matches("abb", false), (vec![0..2], 2));
    }

    #[test]
    fn test_split_pattern_find_matches() {
        let pattern = SplitPattern::new(r" ?\p{L}+|\p{N}{1,2}(?=\p{N}*!)|\s+(?!\S)|\s+").unwrap();
        assert_eq!(pattern.find_matches("ab  cd12!", true).unwrap(), (vec![0..2, 2..3, 3..6, 6..8], 9));

        // More text can continue a word. The first space only depends on the character that follows the spaces, but the
        // pattern reads up to the end of the text if that character is the last one.
        assert_eq!(pattern.find_matches("ab", false).unwrap(), (vec![], 0));
        assert_eq!(pattern.find_matches("ab  c", false).unwrap(), (vec![0..2], 2));
        assert_eq!(pattern.find_matches("ab  cd", false).unwrap(), (vec![0..2, 2..3], 3));

        // The lookahead reads past its match, so the digits depend on whether `!` follows all of them.
        assert_eq!(pattern.find_matches("123", false).unwrap(), (vec![], 0));
        assert_eq!(pattern.find_matches("123! ", false).unwrap(), (vec![0..2, 2..3], 4));
        assert_eq!(pattern.find_matches("123 ", false).unwrap(), (vec![], 3));

        // Every kind of expression that can read past the end of the text.
        for (pattern, text, expected) in [
            ("(?i:a're)|.", "a'x", (vec![0..1, 1..2], 2)),
            ("(?i:a're)|.", "xA'R", (vec![0..1], 1)),
            ("(a(?>bc)?)|b|c", "ab", (vec![], 0)),
            ("(a(?>bc)?)|b|c", "aba", (vec![0..1, 1..2], 2)),
            ("a(){2}bc|.", "ab", (vec![], 0)),
            ("a(?>){2}bc|.", "ab", (vec![], 0)),
            ("a(?>()()){2}bc|.", "abca", (vec![0..3], 3)),
            ("a*+b|a|", "aac", (vec![0..1, 1..2], 3)),
            ("a*+b|a|", "caa", (vec![0..0], 1)),
        ] {
            assert_eq!(
                SplitPattern::new(pattern).unwrap().find_matches(text, false).unwrap(),
                expected,
                "{pattern} {text}"
            );
        }

        // Ryft cannot tell how far these patterns read, or they depend on the text before their matches.
        for pattern in ["(?<=a)b|.", "(?<!a)b|.", "^a|.", r"a\b|.", r"(a)\1|.", r"a\Kb|."] {
            let pattern = SplitPattern::new(pattern).unwrap();
            assert_eq!(pattern.find_matches("xyz", false).unwrap(), (vec![], 0));
            assert_eq!(pattern.find_matches("xyz", true).unwrap(), (vec![0..1, 1..2, 2..3], 3));
        }

        // The search for `c` fails after backtracking too often, but it can succeed once more text arrives. The text
        // that it did not match is not final, even if the pattern does not read up to the end of the text.
        let pattern = SplitPattern::new("b|(?:a(?=a)|a)*c").unwrap();
        for text in [format!("b{}", "a".repeat(64)), format!("b{}x", "a".repeat(64))] {
            assert!(pattern.find_matches(&text, true).is_err());
            assert_eq!(pattern.find_matches(&text, false).unwrap(), (vec![0..1], 1));
        }
        let text = format!("b{}c", "a".repeat(64));
        assert_eq!(pattern.find_matches(&text, true).unwrap(), (vec![0..1, 1..66], 66));
    }

    #[test]
    fn test_split_pattern_find_matches_tekken() {
        let pattern = SplitPattern::new(TEKKEN).unwrap();
        assert!(pattern.tekken);
        let reference = SplitPattern { tekken: false, ..pattern.clone() };

        // Shift the transition from uppercase to lowercase across the splitter's 64-byte blocks. A later lowercase
        // letter can change whether the preceding uncased and uppercase letters belong to the same run.
        for prefix in [0, 61, 62, 63, 64, 65, 127] {
            let text = format!("{}中Qz ʰABC é\u{301}Ⅳ٢９!'s/\r\n  \u{2003}a  ", "A".repeat(prefix));
            let expected = reference.find_matches(&text, true).unwrap();
            assert_eq!(pattern.find_matches(&text, true).unwrap(), expected);
        }

        // A long word can span the window used to check whitespace runs, even inside a multibyte character.
        let text = format!("{}Qz", "中".repeat(166_667));
        assert_eq!(pattern.find_matches(&text, true).unwrap(), reference.find_matches(&text, true).unwrap());

        // The incomplete word may still grow. The native splitter would finalize it immediately.
        assert_eq!(pattern.find_matches("abc", false).unwrap(), (vec![], 0));
        assert_eq!(pattern.find_matches("abc", true).unwrap(), (vec![0..3], 3));
        assert_eq!(pattern.find_matches("", true).unwrap(), (vec![], 0));

        // The Mistral 5 pattern groups digits from the right, whereas Tekken splits every digit.
        let mistral = SplitPattern::new(MISTRAL_5_PATTERN).unwrap();
        assert!(!mistral.tekken);
        assert_eq!(mistral.find_matches("1234", true).unwrap(), (vec![0..1, 1..4], 4));
        assert_eq!(pattern.find_matches("1234", true).unwrap(), (vec![0..1, 1..2, 2..3, 3..4], 4));

        // Preserve the regular expression engine's stack limit on long whitespace runs.
        assert!(pattern.find_matches(&" ".repeat(1_000_100), true).is_err());
    }

    #[test]
    fn test_can_split_natively() {
        assert!(can_split_natively(&" ".repeat(500_000)));
        assert!(can_split_natively(&"中".repeat(400_000)));

        // A run can straddle a window boundary. Vertical tabs and Unicode spaces both match `\s`.
        let prefix = "a".repeat(499_999);
        assert!(can_split_natively(&format!("{prefix}{}b", " ".repeat(499_999))));
        assert!(!can_split_natively(&format!("{prefix}{}b", "\x0b\u{2003}".repeat(250_001))));
    }
}
