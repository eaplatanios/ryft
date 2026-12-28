//! Normalize text to NFC and trace the normalized bytes back to the original text.

use std::borrow::Cow;
use std::iter::once;
use std::ops::Range;
use std::sync::LazyLock;

use unicode_normalization::char::{canonical_combining_class, decompose_canonical};
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

// TODO(eaplatanios): Review this module.

/// Normalized form of an original text, which knows the original bytes that each normalized byte comes from.
///
/// Normalization copies most characters and replaces the others. All characters of a replacement come from all bytes
/// that it replaces. In the following example, NFC composes `e` and the combining accent `U+0301`, shown as `´`. The
/// numbers count bytes, and the vertical lines connect positions that correspond exactly:
///
/// ```text
///                0   1   2   4   5
/// Original:      | n | e | ´ | e |
///                |   |       |   |
/// Normalized:    | n |   é   | e |
///                0   1       3   4
/// ```
///
/// The only replacement turns the original bytes `1..4` into the normalized bytes `1..3`.
pub(super) struct NormalizedText<'o> {
    /// Normalized text, which borrows the original text if nothing can change.
    text: Cow<'o, str>,

    /// Changed parts in the order of the text. Everything between them is copied.
    replacements: Vec<Replacement>,
}

impl<'o> NormalizedText<'o> {
    /// Creates a [`NormalizedText`] that equals its original `text`.
    pub(super) fn unchanged(text: &'o str) -> Self {
        Self { text: Cow::Borrowed(text), replacements: Vec::new() }
    }

    /// Normalizes `original` to NFC. If `finish` is `true`, no more text follows. Otherwise, the result leaves out the
    /// characters at the end of `original` that can still combine with later text.
    pub(super) fn nfc(original: &'o str, finish: bool) -> Self {
        let end = if finish {
            original.len()
        } else {
            original
                .char_indices()
                .rfind(|&(_, character)| starts_group(character))
                .map_or(0, |(start, _)| start)
        };
        let original = &original[..end];

        // NFC never changes characters before `U+0300`, whose UTF-8 encoding starts with the byte `0xcc`. Finding the
        // largest byte is much faster than looking at each character. The check of the characters treats an independent
        // one like an ASCII character, which it handles faster.
        let largest_byte = original.bytes().fold(0, u8::max);
        let characters = original.chars().map(|character| if is_independent(character) { '\0' } else { character });
        if largest_byte < 0xcc || is_nfc_quick(characters) == IsNormalized::Yes {
            return Self::unchanged(original);
        }

        let mut text = String::with_capacity(original.len());
        let mut replacements = Vec::new();
        let mut start = 0;
        let group_starts = original.char_indices().skip(1).filter(|&(_, character)| starts_group(character));
        for end in group_starts.map(|(start, _)| start).chain(once(original.len())) {
            let group = &original[start..end];

            // Most groups are a single character that cannot change.
            if group.chars().all(is_independent) {
                text.push_str(group);
                start = end;
                continue;
            }

            let normalized_start = text.len();
            text.extend(group.nfc());

            // Leave the unchanged characters on both sides out of the replacement.
            let normalized = &text[normalized_start..];
            if normalized != group {
                let prefix = common_length(group.chars(), normalized.chars());
                let suffix = common_length(group[prefix..].chars().rev(), normalized[prefix..].chars().rev());
                replacements.push(Replacement {
                    original: start + prefix..end - suffix,
                    normalized: normalized_start + prefix..text.len() - suffix,
                });
            }

            start = end;
        }

        Self { text: Cow::Owned(text), replacements }
    }

    /// Returns the normalized text.
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Returns whether the normalized text differs from the original text.
    pub(super) fn is_changed(&self) -> bool {
        !self.replacements.is_empty()
    }

    /// Returns the range of original bytes that the bytes in the non-empty `range` of the normalized text come from.
    pub(super) fn original_range(&self, range: Range<usize>) -> Range<usize> {
        self.original_byte(range.start).start..self.original_byte(range.end - 1).end
    }

    /// Returns whether `position` in the normalized text also splits the original text into two parts that can be
    /// normalized separately without changing the result. This is not the case inside a replacement.
    pub(super) fn can_split(&self, position: usize) -> bool {
        let index = self.replacements.partition_point(|replacement| replacement.normalized.end <= position);
        self.replacements.get(index).is_none_or(|replacement| position <= replacement.normalized.start)
    }

    /// Returns the range of original bytes that the byte at `position` in the normalized text comes from.
    fn original_byte(&self, position: usize) -> Range<usize> {
        let index = self.replacements.partition_point(|replacement| replacement.normalized.end <= position);
        if let Some(replacement) = self.replacements.get(index)
            && replacement.normalized.start <= position
        {
            return replacement.original.clone();
        }

        // Count the copied bytes from the end of the previous replacement.
        let start = match self.replacements[..index].last() {
            Some(replacement) => replacement.original.end + position - replacement.normalized.end,
            None => position,
        };
        start..start + 1
    }
}

/// Part of the original text that normalization changed, with the text that replaces it.
struct Replacement {
    /// Range of the changed part in the original text.
    original: Range<usize>,

    /// Range of the text that replaces it in the normalized text.
    normalized: Range<usize>,
}

/// One bit for each character below `U+10000`, which is set if [`is_independent`] returns `true` for the character.
static INDEPENDENT_CHARACTERS: LazyLock<[u64; 1024]> = LazyLock::new(|| {
    let mut words = [0; 1024];
    for character in '\0'..='\u{ffff}' {
        if canonical_combining_class(character) == 0 && is_nfc_quick(once(character)) == IsNormalized::Yes {
            words[character as usize / 64] |= 1 << (character as usize % 64);
        }
    }
    words
});

/// Returns whether NFC neither changes `character` nor combines it with the text before it, no matter what that text
/// is. This function always returns `false` for characters from `U+10000`, which are rare in most text.
fn is_independent(character: char) -> bool {
    let code_point = character as usize;
    INDEPENDENT_CHARACTERS.get(code_point / 64).is_some_and(|word| word >> (code_point % 64) & 1 == 1)
}

/// Returns whether NFC never combines `character` with the text before it. The text before and after the start of such
/// a character can be normalized separately.
fn starts_group(character: char) -> bool {
    if is_independent(character) {
        return true;
    }

    // Only the first character of the decomposition can interact with the text before it.
    let mut first = None;
    decompose_canonical(character, |part| _ = first.get_or_insert(part));
    first.is_some_and(|first| canonical_combining_class(first) == 0 && is_nfc_quick(once(first)) == IsNormalized::Yes)
}

/// Returns the number of UTF-8 bytes in the longest common prefix of `left` and `right`.
fn common_length(left: impl Iterator<Item = char>, right: impl Iterator<Item = char>) -> usize {
    left.zip(right)
        .take_while(|(left, right)| left == right)
        .map(|(character, _)| character.len_utf8())
        .sum()
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns the normalized text and the original and normalized range of each replacement.
    fn normalize(original: &str, finish: bool) -> (String, Vec<(Range<usize>, Range<usize>)>) {
        let NormalizedText { text, replacements } = NormalizedText::nfc(original, finish);
        let replacements = replacements.into_iter().map(|replacement| (replacement.original, replacement.normalized));
        (text.into_owned(), replacements.collect())
    }

    #[test]
    fn test_normalized_text_nfc() {
        // The text is only copied if it has characters that can change.
        for text in ["", "a é", "Привет, 中文 한국어 🙂"] {
            let normalized = NormalizedText::nfc(text, true);
            assert!(matches!(normalized.text, Cow::Borrowed(borrowed) if borrowed == text));
            assert!(!normalized.is_changed());
        }
        assert_eq!(normalize("a\u{915}\u{93c}", true), ("a\u{915}\u{93c}".to_string(), vec![]));

        // Compose characters. The second accent stays, because no character combines `é` with it.
        assert_eq!(normalize("ne\u{301}e", true), ("née".to_string(), vec![(1..4, 1..3)]));
        assert_eq!(normalize("e\u{301}\u{301}", true), ("é\u{301}".to_string(), vec![(0..3, 0..2)]));

        // Reorder combining characters. The letter only belongs to the replacement if it changes too.
        assert_eq!(normalize("x\u{302}\u{316}x", true), ("x\u{316}\u{302}x".to_string(), vec![(1..5, 1..5)]));
        assert_eq!(normalize("a\u{316}\u{302}", true), ("â\u{316}".to_string(), vec![(0..5, 0..4)]));

        // Replace a single character with another one or with several others.
        assert_eq!(normalize("a\u{212b}", true), ("aÅ".to_string(), vec![(1..4, 1..3)]));
        assert_eq!(normalize("\u{958}a", true), ("\u{915}\u{93c}a".to_string(), vec![(0..3, 0..6)]));

        // Compose each Hangul syllable separately, including one whose first two letters are already composed.
        assert_eq!(
            normalize("\u{1100}\u{1161}\u{11a8}가\u{11a8}", true),
            ("각각".to_string(), vec![(0..9, 0..3), (9..15, 3..6)]),
        );
    }

    #[test]
    fn test_normalized_text_nfc_unfinished() {
        // Later text can combine with the last character and with everything that follows it.
        assert_eq!(normalize("", false), (String::new(), vec![]));
        assert_eq!(normalize("ae", false), ("a".to_string(), vec![]));
        assert_eq!(normalize("ae\u{301}", false), ("a".to_string(), vec![]));
        assert_eq!(normalize("ae\u{301}b", false), ("aé".to_string(), vec![(1..4, 1..3)]));
        assert_eq!(normalize("a\u{1100}\u{1161}", false), ("a".to_string(), vec![]));
        assert_eq!(normalize("\u{301}", false), (String::new(), vec![]));
    }

    #[test]
    fn test_normalized_text_original_range() {
        // The normalized text is `aéb한` and has a replacement for `é` and one for `한`.
        let normalized = NormalizedText::nfc("ae\u{301}b\u{1112}\u{1161}\u{11ab}中", true);
        assert_eq!(normalized.text(), "aéb한中");
        assert_eq!(normalized.original_range(0..1), 0..1);
        assert_eq!(normalized.original_range(0..2), 0..4);
        assert_eq!(normalized.original_range(2..4), 1..5);
        assert_eq!(normalized.original_range(5..6), 5..14);
        assert_eq!(normalized.original_range(8..9), 15..16);
        assert_eq!(normalized.original_range(0..10), 0..17);
    }

    #[test]
    fn test_normalized_text_can_split() {
        let normalized = NormalizedText::nfc("ae\u{301}b", true);
        assert_eq!((0..=4).filter(|&position| normalized.can_split(position)).collect::<Vec<_>>(), [0, 1, 3, 4]);

        // Check every text of four characters that can interact. The letters `o` and `ộ` compose with some of the
        // marks, and the marks have different combining classes. The other characters are the letters of a Hangul
        // syllable.
        let characters = ['o', 'ộ', '\u{31b}', '\u{323}', '\u{302}', '\u{1100}', '\u{1161}', '\u{11a8}'];
        for index in 0..characters.len().pow(4) {
            let original = (0..4)
                .map(|place| characters[index / characters.len().pow(place) % characters.len()])
                .collect::<String>();
            let normalized = NormalizedText::nfc(&original, true);
            let text = normalized.text();
            assert_eq!(text, original.nfc().collect::<String>());

            // Normalizing both parts of the original text separately yields both parts of the normalized text.
            for position in text.char_indices().map(|(position, _)| position).skip(1) {
                if normalized.can_split(position) {
                    let (first, second) = original.split_at(normalized.original_range(0..position).end);
                    assert_eq!(first.nfc().collect::<String>(), text[..position], "{original:?}");
                    assert_eq!(second.nfc().collect::<String>(), text[position..], "{original:?}");
                }
            }
        }
    }

    #[test]
    fn test_starts_group() {
        for character in '\0'..=char::MAX {
            // A character that is not the first one of a composed character can combine with the text before it.
            let decomposed = character.nfd().collect::<Vec<_>>();
            if decomposed.len() > 1 && character.nfc().eq(once(character)) {
                assert!(decomposed[1..].iter().all(|&part| !starts_group(part)), "{character:?}");
            }

            // So can a combining character, while all other characters start a group.
            if canonical_combining_class(decomposed[0]) != 0 {
                assert!(!starts_group(character), "{character:?}");
            }
        }
        assert!(['a', 'é', '中', '한', '\u{1100}', '\u{212b}', '\u{958}', '🙂'].into_iter().all(starts_group));
    }
}
