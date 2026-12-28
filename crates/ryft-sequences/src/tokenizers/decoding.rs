//! Decode runs of bytes incrementally and track which tokens contribute to each output character.

use std::collections::VecDeque;
use std::mem::take;
use std::str::from_utf8;

use crate::AlignmentBuilder;

// TODO(eaplatanios): Review this module.

/// Bytes of tokens that are not decoded yet, together with the positions that align the decoded text with the tokens.
/// All positions count from the start of the stream.
#[derive(Clone, Debug, Default)]
pub(super) struct PendingBytes {
    /// Bytes that are not part of the text yet.
    bytes: Vec<u8>,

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
    /// Returns the bytes that have yet to contribute to the text.
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Appends one token's bytes. An empty slice records a skipped token. If `aligned` is `true`, the token becomes
    /// an origin of the text that its bytes decode to.
    #[inline]
    pub(super) fn add_byte_token(&mut self, bytes: &[u8], aligned: bool) {
        self.bytes.extend_from_slice(bytes);
        self.end_token(aligned);
    }

    /// Appends the bytes of one token, using `fallback` for the entire token if any byte is missing.
    pub(super) fn add_byte_token_with_fallback(
        &mut self,
        bytes: impl Iterator<Item = Option<u8>>,
        fallback: &[u8],
        aligned: bool,
    ) {
        let start = self.bytes.len();
        for byte in bytes {
            if let Some(byte) = byte {
                self.bytes.push(byte);
            } else {
                self.bytes.truncate(start);
                self.bytes.extend_from_slice(fallback);
                break;
            }
        }
        self.end_token(aligned);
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

    /// Replaces each pending byte with a separate `U+FFFD`, preserving its origin.
    pub(super) fn replace_bytes(&mut self, text: &mut String, mut alignment: Option<&mut AlignmentBuilder>) {
        for _ in 0..self.bytes.len() {
            self.push_text(1, "\u{fffd}", text, alignment.as_deref_mut());
        }
        self.bytes.clear();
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

    /// Records the end of the token whose bytes were just appended.
    #[inline]
    fn end_token(&mut self, aligned: bool) {
        if aligned {
            self.tokens.push_back((self.token_count, self.decoded_count + self.bytes.len()));
        }
        self.token_count += 1;
    }

    /// Appends `decoded`, the text of the next `length` bytes, to `text` and adds its origins to `alignment`, if
    /// present. The caller removes the consumed bytes from the buffer.
    #[inline]
    fn push_text(&mut self, length: usize, decoded: &str, text: &mut String, alignment: Option<&mut AlignmentBuilder>) {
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

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::tokenizers::{Bytes, Tokens};

    use super::*;

    #[test]
    fn test_pending_bytes_add_byte_token_with_fallback() {
        // Falling back after a partial match replaces the entire token and preserves earlier tokens.
        let mut pending = PendingBytes::default();
        pending.add_byte_token_with_fallback([Some(b'a')].into_iter(), b"x", false);
        pending.add_byte_token_with_fallback([Some(b'b'), None].into_iter(), b"yz", false);
        assert_eq!(pending.bytes(), b"ayz");
    }

    #[test]
    fn test_pending_bytes_add_text_token() {
        // The first token is skipped, so both boundaries around it correspond to the start of the text.
        let mut pending = PendingBytes::default();
        let mut builder = AlignmentBuilder::new();
        pending.add_byte_token(&[], true);
        pending.add_text_token("é", Some(&mut builder));
        pending.add_text_token("ab", Some(&mut builder));
        let alignment = builder.build::<Tokens, Bytes>(3, 4).unwrap();
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![1..2]));
        assert_eq!(alignment.sources(&[2..4]), Ok(vec![2..3]));
        let boundaries = (0..=3).map(|boundary| alignment.target_boundaries(boundary).unwrap()).collect::<Vec<_>>();
        assert_eq!(boundaries, vec![vec![0], vec![0], vec![2], vec![4]]);
    }

    #[test]
    fn test_pending_bytes_replace_bytes() {
        // A replacement for each byte preserves a boundary even inside a multibyte character.
        let mut pending = PendingBytes::default();
        pending.add_byte_token(&[0xc3], true);
        pending.add_byte_token(&[0xa9], true);
        let mut text = String::new();
        let mut builder = AlignmentBuilder::new();
        pending.replace_bytes(&mut text, Some(&mut builder));
        assert_eq!(text, "\u{fffd}\u{fffd}");
        assert!(pending.bytes().is_empty());
        let alignment = builder.build::<Tokens, Bytes>(2, text.len()).unwrap();
        assert_eq!(alignment.source_boundaries(3), Ok(vec![1]));
    }

    #[test]
    fn test_pending_bytes_decode_utf8() {
        let mut pending = PendingBytes::default();
        pending.add_byte_token("aé".as_bytes(), false);
        let mut text = String::new();
        pending.decode_utf8(false, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes()), ("aé", [].as_slice()));

        // An incomplete trailing character stays pending, and invalid bytes become replacement characters.
        let mut pending = PendingBytes::default();
        pending.add_byte_token(&[b'a', 0xff, b'b', 0xc3], false);
        let mut text = String::new();
        pending.decode_utf8(false, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes()), ("a\u{fffd}b", [0xc3].as_slice()));

        // Complete the pending character and leave the start of the next one for the following chunk.
        pending.add_byte_token(&[0xa9, 0xe2], false);
        pending.decode_utf8(false, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes()), ("a\u{fffd}bé", [0xe2].as_slice()));

        // Finishing the stream replaces the incomplete character.
        pending.decode_utf8(true, &mut text, None);
        assert_eq!((text.as_str(), pending.bytes()), ("a\u{fffd}bé\u{fffd}", [].as_slice()));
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
                    pending.add_byte_token(token, true);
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
}
