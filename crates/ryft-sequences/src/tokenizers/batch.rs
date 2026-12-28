//! Encode independent documents into one flat buffer. See [`BatchTokenEncoder`].

use std::collections::TryReserveError;
#[cfg(feature = "parallel")]
use std::num::NonZeroUsize;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use rayon::{ThreadPool, ThreadPoolBuilder};
use thiserror::Error;

use crate::Alignment;
use crate::tokenizers::{Bytes, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens};

// TODO(eaplatanios): Review this module.

/// Failure to encode a batch. A document error identifies the first failing document in input order, indexed from
/// zero. A failed call returns no partial output.
#[derive(Debug, Error)]
pub enum BatchEncodingError {
    #[error("failed to encode document {index}: {source}")]
    Document { index: usize, source: TokenizerError },

    #[error("failed to reserve space for the batch: {0}")]
    Capacity(#[from] TryReserveError),

    #[error("failed to create batch workers: {message}")]
    Workers { message: String },
}

/// Token identifiers of independent documents in input order. The offsets delimit each document in [`Self::tokens`].
///
/// ```text
/// Documents     "abc"     ""    "d"
/// Tokens      | 12  34 |     |  56  |
/// Offsets     0        2     2      3
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBatch {
    /// All documents' token identifiers, without padding or separators.
    tokens: Vec<TokenId>,

    /// Start of each document in `tokens`, followed by the length of `tokens`.
    offsets: Vec<usize>,
}

impl TokenBatch {
    /// Returns the concatenated token identifiers.
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Returns one more offset than there are documents, starting at zero and ending at the token count.
    /// Consecutive equal offsets delimit an empty output. An empty batch has offsets `[0]`.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Returns the tokens of document `index`, or [`None`] if there is no such document.
    pub fn document(&self, index: usize) -> Option<&[TokenId]> {
        let &start = self.offsets.get(index)?;
        let &end = self.offsets.get(index + 1)?;
        Some(&self.tokens[start..end])
    }
}

/// Encodes documents independently with a borrowed [`Tokenizer`]. Use [`Tokenizer::encoder`] when the inputs are
/// chunks of one document. For example, a stream can merge `foot` and `ball` into one token. A batch always keeps
/// them separate.
///
/// ```rust
/// use ryft_sequences::{BatchTokenEncoder, BytePairEncodingTokenizer, SpecialTokenEncoding};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
/// ranks.extend([b"foot".to_vec(), b"ball".to_vec(), b"football".to_vec()]);
/// let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, "(?s).+", Vec::new())?;
/// let encoder = BatchTokenEncoder::new(&tokenizer);
///
/// let texts = ["foot", "", "ball"];
/// let (batch, maps) = encoder.encode_with_alignment(&texts, SpecialTokenEncoding::Literal)?;
/// assert_eq!(batch.tokens(), [256, 257]);
/// assert_eq!(batch.offsets(), [0, 1, 1, 2]);
/// assert_eq!(batch.document(1), Some(&[][..]));
/// assert_eq!(maps[2].sources(&[0..1])?, [0..4]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct BatchTokenEncoder<'t, T: ?Sized> {
    /// Tokenizer that sees each input as a complete document.
    tokenizer: &'t T,
}

impl<'t, T: Tokenizer + ?Sized> BatchTokenEncoder<'t, T> {
    /// Creates a serial encoder. Use this when the caller already distributes work across threads.
    pub fn new(tokenizer: &'t T) -> Self {
        Self { tokenizer }
    }

    /// Starts a private pool for this encoder. Reuse it across batches to amortize worker startup. Requires the
    /// `parallel` feature.
    #[cfg(feature = "parallel")]
    pub fn with_workers(self, count: NonZeroUsize) -> Result<ParallelBatchTokenEncoder<'t, T>, BatchEncodingError> {
        let pool = ThreadPoolBuilder::new()
            .num_threads(count.get())
            .build()
            .map_err(|error| BatchEncodingError::Workers { message: error.to_string() })?;
        Ok(ParallelBatchTokenEncoder { tokenizer: self.tokenizer, pool })
    }

    /// Calls [`Tokenizer::encode`] once per document, stopping at the first error.
    pub fn encode(
        &self,
        documents: &[impl AsRef<str>],
        special_tokens: SpecialTokenEncoding,
    ) -> Result<TokenBatch, BatchEncodingError> {
        let (batch, _) = encode_documents(documents, |text| Ok((self.tokenizer.encode(text, special_tokens)?, ())))?;
        Ok(batch)
    }

    /// Returns the batch and one alignment per document. Byte and token positions in each alignment start at zero.
    /// Add `batch.offsets()[i]` to a local token position in document `i` to find it in the flat buffer.
    pub fn encode_with_alignment(
        &self,
        documents: &[impl AsRef<str>],
        special_tokens: SpecialTokenEncoding,
    ) -> Result<AlignedBatch, BatchEncodingError> {
        encode_documents(documents, |text| Ok(self.tokenizer.encode_with_alignment(text, special_tokens)?.into_parts()))
    }
}

/// A [`BatchTokenEncoder`] with a fixed pool shared across calls. Create it with [`BatchTokenEncoder::with_workers`].
///
/// The pool processes groups of whole documents in parallel. The encoder runs serially when there is too little work
/// outside the largest document. Only the tokenizer's own caches can persist between calls.
/// Dropping the adapter shuts down the pool.
///
/// The tokenizer must support independent, concurrent calls in any order. The result and the first error are always
/// in input order, even when a later document completes first. Other calls already in progress can finish on error.
#[cfg(feature = "parallel")]
#[derive(Debug)]
pub struct ParallelBatchTokenEncoder<'t, T: ?Sized> {
    /// Shared tokenizer for all workers.
    tokenizer: &'t T,

    /// Workers owned by this encoder.
    pool: ThreadPool,
}

#[cfg(feature = "parallel")]
impl<T: Tokenizer + ?Sized> ParallelBatchTokenEncoder<'_, T> {
    /// Encodes independent documents as in [`BatchTokenEncoder::encode`].
    pub fn encode(
        &self,
        documents: &[impl AsRef<str> + Sync],
        special_tokens: SpecialTokenEncoding,
    ) -> Result<TokenBatch, BatchEncodingError> {
        let (batch, _) = self.run(documents, |text| Ok((self.tokenizer.encode(text, special_tokens)?, ())))?;
        Ok(batch)
    }

    /// Returns the tokens and document-local alignments as in [`BatchTokenEncoder::encode_with_alignment`].
    pub fn encode_with_alignment(
        &self,
        documents: &[impl AsRef<str> + Sync],
        special_tokens: SpecialTokenEncoding,
    ) -> Result<AlignedBatch, BatchEncodingError> {
        self.run(documents, |text| Ok(self.tokenizer.encode_with_alignment(text, special_tokens)?.into_parts()))
    }

    /// Schedules contiguous groups by byte count. The largest document must run on one worker, so only count
    /// the remaining bytes when estimating whether there is enough work to distribute.
    fn run<A: Send>(
        &self,
        documents: &[impl AsRef<str> + Sync],
        encode: impl Fn(&str) -> Result<(Vec<TokenId>, A), TokenizerError> + Sync,
    ) -> Result<(TokenBatch, Vec<A>), BatchEncodingError> {
        let workers = self.pool.current_num_threads();
        let mut total = 0usize;
        let mut largest = 0;
        for document in documents {
            let length = document.as_ref().len();
            total = total.saturating_add(length);
            largest = largest.max(length);
        }

        if workers == 1 || total - largest < (32 * 1024).max(workers * 4096) {
            return encode_documents(documents, encode);
        }

        // Aim for four groups per worker so idle workers can pick up extra groups. Give even empty documents a
        // weight for per-call overhead. Keep groups large enough to amortize scheduling.
        let weight = total.saturating_add(documents.len().saturating_mul(128));
        let target = weight.div_ceil(4 * workers).max(16 * 1024);
        let mut groups = Vec::new();
        let mut start = 0;
        let mut size = 0usize;
        for (index, document) in documents.iter().enumerate() {
            size = size.saturating_add(document.as_ref().len()).saturating_add(128);
            if size >= target {
                groups.push(start..index + 1);
                start = index + 1;
                size = 0;
            }
        }
        if start < documents.len() {
            groups.push(start..documents.len());
        }
        if groups.len() == 1 {
            return encode_documents(documents, encode);
        }

        // Only the cutoff is shared. A stale read can do extra work but cannot skip an earlier failure. Collect
        // groups in input order so packing always encounters the earliest error before any canceled document.
        let first_error = AtomicUsize::new(documents.len());
        let results = self.pool.install(|| {
            groups
                .into_par_iter()
                .map(|group| {
                    let mut outputs = Vec::new();
                    if group.start >= first_error.load(Ordering::Relaxed) {
                        return Ok(outputs);
                    }

                    outputs.try_reserve_exact(group.len())?;
                    for index in group {
                        if index >= first_error.load(Ordering::Relaxed) {
                            break;
                        }

                        let result = encode(documents[index].as_ref());
                        if result.is_err() {
                            first_error.fetch_min(index, Ordering::Relaxed);
                        }
                        outputs.push(result);
                    }
                    Ok(outputs)
                })
                .collect::<Result<Vec<_>, TryReserveError>>()
        })?;
        pack(documents.len(), results.into_iter().flatten())
    }
}

/// A batch paired with the alignment of each document in its own coordinates.
type AlignedBatch = (TokenBatch, Vec<Alignment<Bytes, Tokens>>);

/// Encodes one document at a time, releasing each temporary token buffer as soon as it has been packed.
fn encode_documents<A>(
    documents: &[impl AsRef<str>],
    encode: impl Fn(&str) -> Result<(Vec<TokenId>, A), TokenizerError>,
) -> Result<(TokenBatch, Vec<A>), BatchEncodingError> {
    pack(documents.len(), documents.iter().map(|document| encode(document.as_ref())))
}

/// Packs results in document order. For ordinary encoding `A` is `()`, so the vector of alignments allocates nothing.
fn pack<A>(
    count: usize,
    documents: impl Iterator<Item = Result<(Vec<TokenId>, A), TokenizerError>>,
) -> Result<(TokenBatch, Vec<A>), BatchEncodingError> {
    let mut tokens = Vec::new();
    let mut offsets = vec![0];
    let mut alignments = Vec::new();
    offsets.try_reserve_exact(count)?;
    alignments.try_reserve_exact(count)?;

    for (index, document) in documents.enumerate() {
        let (ids, alignment) = document.map_err(|source| BatchEncodingError::Document { index, source })?;
        if tokens.is_empty() {
            tokens = ids;
        } else {
            tokens.try_reserve(ids.len())?;
            tokens.extend(ids);
        }
        offsets.push(tokens.len());
        alignments.push(alignment);
    }

    Ok((TokenBatch { tokens, offsets }, alignments))
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;
    #[cfg(feature = "parallel")]
    use std::thread::scope;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use pretty_assertions::assert_eq;
    use serde_json::json;
    #[cfg(feature = "parallel")]
    use serde_json::to_vec;

    use crate::tokenizers::byte_pair_encoding::BytePairEncodingTokenizer;
    use crate::tokenizers::hugging_face::HuggingFaceTokenizer;
    use crate::tokenizers::tekken::TekkenTokenizer;
    use crate::tokenizers::tests::CharacterTokenizer;

    use super::*;

    /// A ranked tokenizer that can merge `ab`, parse `ba` and drop all other characters.
    fn tokenizer() -> BytePairEncodingTokenizer {
        let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
        ranks.push(b"ab".to_vec());
        BytePairEncodingTokenizer::from_ranks(ranks, "[ab]+", vec!["ba".to_owned()]).unwrap()
    }

    /// Checks both special token modes against independent calls, including the exact boundaries on either side
    /// of text that the tokenizer drops.
    fn assert_aligned_batch(tokenizer: &impl Tokenizer) {
        let texts = ["a", "b", "", "-", "ab", "ba", "--ab-b", "ab"];
        let encoder = BatchTokenEncoder::new(tokenizer);
        for mode in [SpecialTokenEncoding::Literal, SpecialTokenEncoding::Parse] {
            let plain = encoder.encode(&texts, mode).unwrap();
            let (batch, maps) = encoder.encode_with_alignment(&texts, mode).unwrap();
            assert_eq!(batch.tokens(), plain.tokens());
            assert_eq!(batch.offsets(), plain.offsets());
            assert_eq!(maps.len(), texts.len());
            for (index, text) in texts.iter().enumerate() {
                let (ids, expected) = tokenizer.encode_with_alignment(text, mode).unwrap().into_parts();
                assert_eq!(batch.document(index), Some(ids.as_slice()));
                let map = &maps[index];
                assert_eq!(map.source_extent(), text.len());
                assert_eq!(map.target_extent(), ids.len());
                for position in 0..ids.len() {
                    let range = position..position + 1;
                    let token = from_ref(&range);
                    assert_eq!(map.sources(token), expected.sources(token));
                }
                for boundary in 0..=ids.len() {
                    assert_eq!(map.source_boundaries(boundary), expected.source_boundaries(boundary));
                }
            }
        }
    }

    #[test]
    fn test_token_batch_tokens() {
        // A sparse vocabulary can assign an identifier larger than any batch offset.
        let definition = json!({
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": usize::MAX - 1, "b": 0}, "merges": []},
        });
        let tokenizer = HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap();
        let batch = BatchTokenEncoder::new(&tokenizer).encode(&["a", "ba"], SpecialTokenEncoding::Literal).unwrap();
        assert_eq!(batch.tokens(), &[usize::MAX - 1, 0, usize::MAX - 1]);
    }

    #[test]
    fn test_token_batch_offsets() {
        let batch = BatchTokenEncoder::new(&tokenizer())
            .encode(&["", "aa", "", "", "b", ""], SpecialTokenEncoding::Literal)
            .unwrap();
        assert_eq!(batch.offsets(), &[0, 0, 2, 2, 2, 3, 3]);
    }

    #[test]
    fn test_token_batch_document() {
        let batch = BatchTokenEncoder::new(&tokenizer())
            .encode(&["ba", "", "ab"], SpecialTokenEncoding::Literal)
            .unwrap();
        assert_eq!(batch.document(0), Some([99, 98].as_slice()));
        assert_eq!(batch.document(1), Some([].as_slice()));
        assert_eq!(batch.document(2), Some([257].as_slice()));
        assert_eq!(batch.document(3), None);
        assert_eq!(batch.document(usize::MAX), None);
    }

    #[test]
    fn test_batch_token_encoder_new() {
        // Serial encoding accepts a tokenizer that implements only the required functions.
        let tokenizer = CharacterTokenizer;
        let encoder = BatchTokenEncoder::new(&tokenizer);
        let texts: [&str; 0] = [];
        let (batch, maps) = encoder.encode_with_alignment(&texts, SpecialTokenEncoding::Parse).unwrap();
        assert!(batch.tokens().is_empty());
        assert_eq!(batch.offsets(), &[0]);
        assert_eq!(batch.document(0), None);
        assert!(maps.is_empty());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_batch_token_encoder_with_workers() {
        let encoder = BatchTokenEncoder::new(&CharacterTokenizer).with_workers(NonZeroUsize::new(2).unwrap()).unwrap();
        assert_eq!(encoder.pool.current_num_threads(), 2);
    }

    #[test]
    fn test_batch_token_encoder_encode() {
        // Neither the ordinary merge ab nor the parsed special ba crosses a document boundary.
        let texts = ["a", "b", "a", "ab", "ba"].map(String::from);
        let batch = BatchTokenEncoder::new(&tokenizer()).encode(&texts, SpecialTokenEncoding::Parse).unwrap();
        assert_eq!(batch.tokens(), &[98, 99, 98, 257, 0]);
        assert_eq!(batch.offsets(), &[0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_batch_token_encoder_encode_errors() {
        let encoder = BatchTokenEncoder::new(&CharacterTokenizer);
        let texts = ["ok", "abc", "é", "è"];
        let mode = SpecialTokenEncoding::Literal;
        for error in
            [encoder.encode(&texts, mode).unwrap_err(), encoder.encode_with_alignment(&texts, mode).unwrap_err()]
        {
            assert!(matches!(
                error,
                BatchEncodingError::Document { index: 2, source: TokenizerError::Encoding { message } }
                    if message == "`é` is not ASCII",
            ));
        }

        let batch = encoder.encode(&["a"], mode).unwrap();
        assert_eq!(batch.tokens(), &[97]);
        assert_eq!(batch.offsets(), &[0, 1]);
    }

    #[test]
    fn test_batch_token_encoder_encode_with_alignment() {
        let tokenizer = tokenizer();
        let vocab = (1..tokenizer.vocabulary_size())
            .map(|id| json!({"rank": id - 1, "token_bytes": STANDARD.encode(tokenizer.token_bytes(id).unwrap())}))
            .collect::<Vec<_>>();
        let definition = json!({
            "config": {"pattern": "[ab]+", "default_vocab_size": vocab.len() + 1, "default_num_special_tokens": 1},
            "special_tokens": [{"rank": 0, "token_str": "ba"}],
            "vocab": vocab,
        });

        assert_aligned_batch(&tokenizer);
        assert_aligned_batch(&TekkenTokenizer::from_json(&definition.to_string()).unwrap());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_batch_token_encoder_encode() {
        // Even excluding the largest document, there is enough work to distribute among several workers.
        let texts = ["ab".repeat(12_000), "ba".repeat(10_000), "a-b".repeat(6_000)];
        let tokenizer = tokenizer();
        let mode = SpecialTokenEncoding::Parse;
        let expected = BatchTokenEncoder::new(&tokenizer).encode(&texts, mode).unwrap();
        for workers in [1, 2, 4] {
            let encoder = BatchTokenEncoder::new(&tokenizer).with_workers(NonZeroUsize::new(workers).unwrap()).unwrap();
            assert_eq!(encoder.encode(&texts, mode).unwrap(), expected);
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_batch_token_encoder_encode_errors() {
        // The first group processes a long document before failing. A later group can fail immediately.
        let prefix = "a".repeat(16_200);
        let suffix = "b".repeat(32_768);
        let texts = [prefix.as_str(), "é", "è", &suffix, &suffix];
        let mode = SpecialTokenEncoding::Literal;
        let encoder = BatchTokenEncoder::new(&CharacterTokenizer).with_workers(NonZeroUsize::new(2).unwrap()).unwrap();
        for error in
            [encoder.encode(&texts, mode).unwrap_err(), encoder.encode_with_alignment(&texts, mode).unwrap_err()]
        {
            assert!(matches!(
                error,
                BatchEncodingError::Document { index: 1, source: TokenizerError::Encoding { message } }
                    if message == "`é` is not ASCII",
            ));
        }

        let retry = [prefix.as_str(), "x", "y", &suffix, &suffix];
        let expected = BatchTokenEncoder::new(&CharacterTokenizer).encode(&retry, mode).unwrap();
        assert_eq!(encoder.encode(&retry, mode).unwrap(), expected);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_batch_token_encoder_encode_with_alignment() {
        let gap = "-".repeat(20_000);
        let texts = [format!("{gap}ba"), String::new(), format!("ab{gap}b"), gap];
        let mut reversed = texts.each_ref();
        reversed.reverse();

        // Both calls share the pool. Their order, special token policy and document-local origins are independent.
        let tokenizer = tokenizer();
        let encoder = BatchTokenEncoder::new(&tokenizer).with_workers(NonZeroUsize::new(3).unwrap()).unwrap();
        let (plain, (batch, maps)) = scope(|scope| {
            let plain = scope.spawn(|| encoder.encode(&reversed, SpecialTokenEncoding::Literal).unwrap());
            let aligned = encoder.encode_with_alignment(&texts, SpecialTokenEncoding::Parse).unwrap();
            (plain.join().unwrap(), aligned)
        });

        let serial = BatchTokenEncoder::new(&tokenizer);
        assert_eq!(plain, serial.encode(&reversed, SpecialTokenEncoding::Literal).unwrap());
        let (expected, expected_maps) = serial.encode_with_alignment(&texts, SpecialTokenEncoding::Parse).unwrap();
        assert_eq!(batch, expected);
        assert_eq!(to_vec(&maps).unwrap(), to_vec(&expected_maps).unwrap());
    }

    #[test]
    fn test_pack_offset_capacity() {
        let result = pack::<()>(usize::MAX, std::iter::empty());
        assert!(matches!(result, Err(BatchEncodingError::Capacity(_))));
    }
}
