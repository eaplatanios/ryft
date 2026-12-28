//! Join sequences that start with the same tokens into a tree that stores each shared token once.
//!
//! Several sequences can start alike, such as the responses that a model samples for one prompt or the conversations
//! that branch off from one another. A [`TokenTree`] lays them out as a single sequence, so a model processes the
//! shared tokens only once. The tree also provides the position of each token and the blocks that determine which
//! tokens it can attend to. A model that uses both computes the same outputs as for each sequence on its own.
//!
//! Each sequence consists of _segments_, which are runs of tokens with a label that your application chooses (e.g.,
//! the message that the tokens belong to). A [`TokenTreeBuilder`] joins the segments that sequences have in common.
//!
//! # Example
//!
//! The following example joins the sequences `10 11 12 13 14`, `10 11 12 13 15 16` and `10 11 17`. All of them start
//! with the same prompt, and the first two share a question before their answers differ:
//!
//! ```text
//!                                         ┌──▶ `answer` 14
//!                  ┌──▶ `question` 12 13 ─┤
//! `prompt` 10 11 ──┤                      └──▶ `answer` 15 16
//!                  └──▶ `refusal` 17
//! ```
//!
//! ```rust
//! # use ryft_sequences::TokenTreeBuilder;
//! let mut builder = TokenTreeBuilder::new();
//! for sequence in [
//!     vec![("prompt", vec![10, 11]), ("question", vec![12, 13]), ("answer", vec![14])],
//!     vec![("prompt", vec![10, 11]), ("question", vec![12, 13]), ("answer", vec![15, 16])],
//!     vec![("prompt", vec![10, 11]), ("refusal", vec![17])],
//! ] {
//!     // The builder returns the existing segment if a sequence starts like an earlier one.
//!     let mut parent = None;
//!     for (label, tokens) in sequence {
//!         parent = Some(builder.insert(parent, label, tokens)?);
//!     }
//! }
//!
//! // Each segment appears once, followed by everything that continues it. The predecessors are indices.
//! //
//! // Segments:     | Prompt | Question | Answer | Answer | Refusal |
//! // Indices:      |  0   1 |  2   3   |  4     |  5   6 |  7      |
//! // Tokens:       | 10  11 | 12  13   | 14     | 15  16 | 17      |
//! // Positions:    |  0   1 |  2   3   |  4     |  4   5 |  2      |
//! // Predecessors: |  -   0 |  1   2   |  3     |  3   5 |  1      |
//! let tree = builder.build();
//! assert_eq!(tree.tokens(), [10, 11, 12, 13, 14, 15, 16, 17]);
//! assert_eq!(tree.positions(), [0, 1, 2, 3, 4, 4, 5, 2]);
//!
//! // The model predicts the refusal from its output at index 1, which is the end of the prompt.
//! assert_eq!(tree.predecessors()[7], Some(1));
//!
//! // The question is visible to both answers, which are in its subtree, but not to the refusal at index 7.
//! assert_eq!(tree.blocks()[1].tokens(), 2..4);
//! assert_eq!(tree.blocks()[1].subtree(), 2..7);
//!
//! // Labels say which tokens belong to an answer, such as the ones that a model should learn to predict.
//! let answers = tree.segments().entries().iter().filter(|(_, label)| *label == "answer");
//! assert_eq!(answers.map(|(range, _)| range.clone()).collect::<Vec<_>>(), [4..5, 5..7]);
//! # Ok::<(), ryft_sequences::TokenTreeError>(())
//! ```

use std::ops::Range;

use thiserror::Error;

use crate::{Annotations, TokenId, Tokens};

// TODO(eaplatanios): Why are all of our tree data structures specific to tokens? Can we make them generic over the node type?
// TODO(eaplatanios): Can we also similarly add machinery for DAGs, generalizing our trees, similar to Fleet's DAGs?

/// Error returned when adding a segment to a [`TokenTreeBuilder`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TokenTreeError {
    #[error("the parent segment {parent} does not exist in a tree with {segment_count} segments")]
    UnknownParent { parent: usize, segment_count: usize },
}

/// Sequences of tokens that share prefixes, laid out as a single sequence. Create one with a [`TokenTreeBuilder`].
///
/// The _path_ of a token consists of the tokens of its sequence up to and including that token. The layout is in
/// depth-first order, so each segment comes right before everything that continues it. The tokens of a segment are
/// therefore next to each other, but the token before a branch can be further back.
///
/// To process the tree with a model, pass [`Self::positions`] as the positions of the tokens and let each token attend
/// only to the tokens on its path. Refer to [`Self::blocks`] for how to find them. If a layer limits attention to a
/// window, compare the positions of the tokens instead of their indices, because other branches can lie between a
/// token and its path. The [module documentation](crate::trees) has an example.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenTree<T> {
    /// Tokens of all segments in depth-first order.
    tokens: Vec<TokenId>,

    /// Position of each token within its path.
    positions: Vec<usize>,

    /// Index in [`Self::tokens`] of the token before each token on its path, if there is one.
    predecessors: Vec<Option<usize>>,

    /// Labels of the segments with the tokens that they cover.
    segments: Annotations<Tokens, T>,

    /// Longest runs of tokens without a branch in between.
    blocks: Vec<TokenTreeBlock>,

    /// Whether the maximum length left out some segments.
    truncated: bool,
}

impl<T> TokenTree<T> {
    /// Returns the tokens of all segments in depth-first order.
    #[inline]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Returns the number of tokens that precede each token on its path. This is the position of the token in the
    /// sequence that it comes from, so tokens in different branches can have the same position.
    #[inline]
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Returns the index in [`Self::tokens`] of the token that precedes each token on its path, or [`None`] for a token
    /// that starts a sequence. A model predicts a token from its output at the index of this predecessor.
    #[inline]
    pub fn predecessors(&self) -> &[Option<usize>] {
        &self.predecessors
    }

    /// Returns the labels of the segments with the tokens that they cover, in the order of the layout. A segment
    /// without tokens is a point. Its boundary can touch several branches, and the tree does not record which of them
    /// the segment belongs to.
    #[inline]
    pub fn segments(&self) -> &Annotations<Tokens, T> {
        &self.segments
    }

    /// Returns the blocks of this tree in the order of the layout. They cover all tokens without a gap.
    ///
    /// All tokens in a block have the same descendants after the end of the block. The token at index `q` can therefore
    /// attend to the token at index `p` if `p <= q` and the [subtree](TokenTreeBlock::subtree) of the block that
    /// contains `p` also contains `q`.
    #[inline]
    pub fn blocks(&self) -> &[TokenTreeBlock] {
        &self.blocks
    }

    /// Returns whether the [maximum length](TokenTreeBuilder::with_maximum_length) left out some segments.
    #[inline]
    pub fn is_truncated(&self) -> bool {
        self.truncated
    }
}

/// Longest run of tokens in a [`TokenTree`] in which each token except the last has exactly one continuation, which is
/// the token after it. A block can join several segments, because a segment that is the only continuation of another
/// one does not start a branch. A sequence can also end inside a block if another sequence continues it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TokenTreeBlock {
    /// Indices of the tokens in this block.
    tokens: Range<usize>,

    /// End of the tokens in this block and in all blocks that continue it.
    subtree_end: usize,
}

impl TokenTreeBlock {
    /// Returns the indices of the tokens in this block.
    #[inline]
    pub fn tokens(&self) -> Range<usize> {
        self.tokens.clone()
    }

    /// Returns the indices of the tokens in this block and in all blocks that continue it.
    #[inline]
    pub fn subtree(&self) -> Range<usize> {
        self.tokens.start..self.subtree_end
    }
}

/// Identifier of a segment in the [`TokenTreeBuilder`] that returned it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SegmentId(usize);

/// Builder for a [`TokenTree`] that joins equal segments. The [module documentation](crate::trees) has an example.
#[derive(Clone, Debug)]
pub struct TokenTreeBuilder<T> {
    /// Segments in the order in which they were added. The value of a [`SegmentId`] is an index into this vector.
    segments: Vec<Segment<T>>,

    /// Segments that start a sequence.
    roots: Vec<SegmentId>,

    /// Largest number of tokens in the tree.
    maximum_length: usize,
}

impl<T> TokenTreeBuilder<T> {
    /// Creates an empty [`TokenTreeBuilder`]. The tree can have any length unless [`Self::with_maximum_length`] limits
    /// it.
    pub fn new() -> Self {
        Self { segments: Vec::new(), roots: Vec::new(), maximum_length: usize::MAX }
    }

    /// Limits the tree to `maximum_length` tokens.
    ///
    /// The tree leaves out each segment that does not fit after the segments before it, along with everything that
    /// continues it. Later branches that are short enough still become a part of the tree. No segment is ever cut in
    /// two, so the tree is empty if none of the segments that start a sequence fits.
    pub fn with_maximum_length(mut self, maximum_length: usize) -> Self {
        self.maximum_length = maximum_length;
        self
    }

    /// Adds a segment that continues `parent`, or that starts a sequence if `parent` is [`None`]. Segments with the
    /// same parent keep the order in which they were added.
    ///
    /// If the parent already has a continuation with the same label and tokens, this function returns that segment
    /// instead of adding one. Segments with equal tokens but different labels stay separate, so include everything in
    /// the label that distinguishes them.
    ///
    /// # Errors
    ///
    /// Returns [`TokenTreeError::UnknownParent`] if this builder has no segment `parent`. This only happens if the
    /// identifier comes from another builder. The builder cannot detect such an identifier if it has as many segments
    /// itself, so only pass identifiers that this builder returned.
    pub fn insert(
        &mut self,
        parent: Option<SegmentId>,
        label: T,
        tokens: Vec<TokenId>,
    ) -> Result<SegmentId, TokenTreeError>
    where
        T: PartialEq,
    {
        let siblings = match parent {
            None => &self.roots,
            Some(SegmentId(parent)) => match self.segments.get(parent) {
                Some(parent) => &parent.children,
                None => {
                    return Err(TokenTreeError::UnknownParent { parent, segment_count: self.segments.len() });
                }
            },
        };

        let existing = siblings.iter().copied().find(|sibling| {
            let sibling = &self.segments[sibling.0];
            sibling.tokens == tokens && sibling.label == label
        });

        if let Some(existing) = existing {
            return Ok(existing);
        }

        let id = SegmentId(self.segments.len());
        self.segments.push(Segment { label, tokens, children: Vec::new() });
        match parent {
            None => self.roots.push(id),
            Some(parent) => self.segments[parent.0].children.push(id),
        }

        Ok(id)
    }

    /// Builds the [`TokenTree`] from all segments.
    pub fn build(self) -> TokenTree<T> {
        let mut segments = self.segments.into_iter().map(Some).collect::<Vec<_>>();
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut predecessors = Vec::new();
        let mut entries = Vec::new();
        let mut truncated = false;

        // Each pending segment comes with the index of the last token before it. The next one is at the end.
        let mut pending = self.roots.into_iter().rev().map(|root| (root, None)).collect::<Vec<_>>();
        while let Some((id, mut predecessor)) = pending.pop() {
            // Every segment has one parent, so it is only taken once.
            let segment = segments[id.0].take().unwrap();
            if segment.tokens.len() > self.maximum_length - tokens.len() {
                truncated = true;
                continue;
            }

            let start = tokens.len();
            for token in segment.tokens {
                positions.push(predecessor.map_or(0, |predecessor: usize| positions[predecessor] + 1));
                predecessors.push(predecessor);
                predecessor = Some(tokens.len());
                tokens.push(token);
            }

            entries.push((start..tokens.len(), segment.label));
            pending.extend(segment.children.into_iter().rev().map(|child| (child, predecessor)));
        }

        let blocks = blocks(&predecessors);

        // The entries stay in their order, because a segment without tokens starts where the next segment does.
        let segments = Annotations::new(tokens.len(), entries).unwrap();
        TokenTree { tokens, positions, predecessors, segments, blocks, truncated }
    }
}

impl<T> Default for TokenTreeBuilder<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Segment of a [`TokenTreeBuilder`].
#[derive(Clone, Debug)]
struct Segment<T> {
    /// Label of the application.
    label: T,

    /// Tokens of this segment.
    tokens: Vec<TokenId>,

    /// Segments that continue this one, in the order in which they were added.
    children: Vec<SegmentId>,
}

// TODO(eaplatanios): Inline this function.
/// Returns the blocks of the tree whose tokens have the given `predecessors`.
fn blocks(predecessors: &[Option<usize>]) -> Vec<TokenTreeBlock> {
    let mut successor_counts = vec![0usize; predecessors.len()];
    for predecessor in predecessors.iter().flatten() {
        successor_counts[*predecessor] += 1;
    }

    // `path` holds the indices of the blocks that lead to the current token.
    let mut blocks = Vec::<TokenTreeBlock>::new();
    let mut path = Vec::<usize>::new();
    for (index, predecessor) in predecessors.iter().enumerate() {
        // Only a token that directly follows its predecessor can be the only one that continues it.
        if predecessor.is_some_and(|predecessor| successor_counts[predecessor] == 1) {
            blocks.last_mut().unwrap().tokens.end = index + 1;
            continue;
        }

        // The subtree of a block ends at the first token that continues something before the block.
        while let Some(block) =
            path.pop_if(|block| predecessor.is_none_or(|predecessor| predecessor < blocks[*block].tokens.start))
        {
            blocks[block].subtree_end = index;
        }

        path.push(blocks.len());
        blocks.push(TokenTreeBlock { tokens: index..index + 1, subtree_end: predecessors.len() });
    }

    blocks
}

#[cfg(test)]
mod tests {
    use std::iter::successors;

    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns a builder with two segments that start a sequence, `a` and `e`.
    ///
    /// ```text
    ///                     ┌──▶ `c` 5
    /// `a` 1 2 ──▶ `b` 3 4 ┤
    ///                     └──▶ `d` 6 7 8
    ///
    /// `e` 9
    /// ```
    fn builder() -> TokenTreeBuilder<&'static str> {
        let mut builder = TokenTreeBuilder::new();
        let a = builder.insert(None, "a", vec![1, 2]).unwrap();
        let b = builder.insert(Some(a), "b", vec![3, 4]).unwrap();
        builder.insert(Some(b), "c", vec![5]).unwrap();
        builder.insert(Some(b), "d", vec![6, 7, 8]).unwrap();
        builder.insert(None, "e", vec![9]).unwrap();
        builder
    }

    #[test]
    fn test_token_tree_error() {
        let error = TokenTreeError::UnknownParent { parent: 3, segment_count: 2 };
        assert_eq!(error.to_string(), "the parent segment 3 does not exist in a tree with 2 segments");
    }

    #[test]
    fn test_token_tree_tokens() {
        assert_eq!(builder().build().tokens(), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_token_tree_positions() {
        assert_eq!(builder().build().positions(), [0, 1, 2, 3, 4, 4, 5, 6, 0]);
    }

    #[test]
    fn test_token_tree_predecessors() {
        let expected = [None, Some(0), Some(1), Some(2), Some(3), Some(3), Some(5), Some(6), None];
        assert_eq!(builder().build().predecessors(), expected);
    }

    #[test]
    fn test_token_tree_segments() {
        let tree = builder().build();
        assert_eq!(tree.segments().extent(), 9);
        assert_eq!(tree.segments().entries(), [(0..2, "a"), (2..4, "b"), (4..5, "c"), (5..8, "d"), (8..9, "e")]);
    }

    #[test]
    fn test_token_tree_blocks() {
        // The segment `b` is the only continuation of `a`, so both are in the same block.
        let tree = builder().build();
        let blocks = tree.blocks().iter().map(|block| (block.tokens(), block.subtree())).collect::<Vec<_>>();
        assert_eq!(blocks, [(0..4, 0..8), (4..5, 4..5), (5..8, 5..8), (8..9, 8..9)]);
    }

    #[test]
    fn test_token_tree_blocks_nested_branches() {
        // The subtrees of the tokens 2 and 4 end at the same index, because the token after them continues the token 1.
        let mut builder = TokenTreeBuilder::new();
        let root = builder.insert(None, (), vec![1]).unwrap();
        let branch = builder.insert(Some(root), (), vec![2]).unwrap();
        builder.insert(Some(branch), (), vec![3]).unwrap();
        builder.insert(Some(branch), (), vec![4]).unwrap();
        builder.insert(Some(root), (), vec![5, 6]).unwrap();
        let tree = builder.build();
        let blocks = tree.blocks().iter().map(|block| (block.tokens(), block.subtree())).collect::<Vec<_>>();
        assert_eq!(blocks, [(0..1, 0..6), (1..2, 1..4), (2..3, 2..3), (3..4, 3..4), (4..6, 4..6)]);

        // Each token sees exactly the tokens that following the predecessors leads to.
        for index in 0..tree.tokens().len() {
            let visible = tree.blocks().iter().filter(|block| block.subtree().contains(&index));
            let visible = visible.flat_map(|block| block.tokens()).filter(|token| *token <= index);
            let mut path = successors(Some(index), |token| tree.predecessors()[*token]).collect::<Vec<_>>();
            path.reverse();
            assert_eq!(visible.collect::<Vec<_>>(), path);
        }
    }

    #[test]
    fn test_token_tree_is_truncated() {
        assert!(!builder().with_maximum_length(9).build().is_truncated());
        assert!(builder().with_maximum_length(8).build().is_truncated());
    }

    #[test]
    fn test_token_tree_block_tokens() {
        assert_eq!(TokenTreeBlock { tokens: 2..4, subtree_end: 7 }.tokens(), 2..4);
    }

    #[test]
    fn test_token_tree_block_subtree() {
        assert_eq!(TokenTreeBlock { tokens: 2..4, subtree_end: 7 }.subtree(), 2..7);
    }

    #[test]
    fn test_token_tree_builder_new() {
        let tree = TokenTreeBuilder::<()>::new().build();
        assert!(tree.tokens().is_empty());
        assert!(tree.segments().entries().is_empty());
        assert!(tree.blocks().is_empty());
        assert!(!tree.is_truncated());
        assert_eq!(TokenTreeBuilder::<()>::default().build(), tree);
    }

    #[test]
    fn test_token_tree_builder_with_maximum_length() {
        // The segment `d` does not fit after `c`, but `e` still does.
        let tree = builder().with_maximum_length(7).build();
        assert_eq!(tree.tokens(), [1, 2, 3, 4, 5, 9]);
        assert_eq!(tree.segments().entries(), [(0..2, "a"), (2..4, "b"), (4..5, "c"), (5..6, "e")]);

        // The segments `c` and `d` continue `b`, so the tree leaves them out along with it.
        let tree = builder().with_maximum_length(3).build();
        assert_eq!(tree.tokens(), [1, 2, 9]);
        assert_eq!(tree.positions(), [0, 1, 0]);

        let tree = builder().with_maximum_length(0).build();
        assert!(tree.tokens().is_empty());
        assert!(tree.is_truncated());
    }

    #[test]
    fn test_token_tree_builder_insert() {
        let mut builder = TokenTreeBuilder::new();
        let question = builder.insert(None, "question", vec![1, 2]).unwrap();
        let answer = builder.insert(Some(question), "answer", vec![3]).unwrap();

        // Equal segments with the same parent are the same segment.
        assert_eq!(builder.insert(None, "question", vec![1, 2]), Ok(question));
        assert_eq!(builder.insert(Some(question), "answer", vec![3]), Ok(answer));

        // A different label, different tokens or a different parent makes a separate segment.
        assert_ne!(builder.insert(Some(question), "refusal", vec![3]), Ok(answer));
        assert_ne!(builder.insert(Some(question), "answer", vec![4]), Ok(answer));
        assert_ne!(builder.insert(Some(answer), "answer", vec![3]), Ok(answer));
        assert_eq!(builder.build().tokens(), [1, 2, 3, 3, 3, 4]);
    }

    #[test]
    fn test_token_tree_builder_insert_without_tokens() {
        // A segment without tokens keeps its label, and the segments after it continue the tokens before it.
        let mut builder = TokenTreeBuilder::new();
        let start = builder.insert(None, "start", Vec::new()).unwrap();
        let question = builder.insert(Some(start), "question", vec![1, 2]).unwrap();
        let end = builder.insert(Some(question), "end", Vec::new()).unwrap();
        builder.insert(Some(end), "answer", vec![3]).unwrap();
        let tree = builder.build();
        assert_eq!(tree.predecessors(), [None, Some(0), Some(1)]);
        assert_eq!(tree.segments().entries(), [(0..0, "start"), (0..2, "question"), (2..2, "end"), (2..3, "answer")]);
        assert_eq!(tree.blocks(), [TokenTreeBlock { tokens: 0..3, subtree_end: 3 }]);
    }

    #[test]
    fn test_token_tree_builder_insert_without_tokens_at_branch() {
        // `prompt` has two continuations. The one without tokens branches again, so three tokens continue `prompt`.
        let mut builder = TokenTreeBuilder::new();
        let prompt = builder.insert(None, "prompt", vec![1]).unwrap();
        builder.insert(Some(prompt), "refusal", vec![2]).unwrap();
        let start = builder.insert(Some(prompt), "start", Vec::new()).unwrap();
        builder.insert(Some(start), "first", vec![3]).unwrap();
        builder.insert(Some(start), "second", vec![4]).unwrap();
        let tree = builder.build();
        assert_eq!(tree.predecessors(), [None, Some(0), Some(0), Some(0)]);
        let blocks = tree.blocks().iter().map(|block| (block.tokens(), block.subtree())).collect::<Vec<_>>();
        assert_eq!(blocks, [(0..1, 0..4), (1..2, 1..2), (2..3, 2..3), (3..4, 3..4)]);
    }

    #[test]
    fn test_token_tree_builder_insert_errors() {
        let mut other = TokenTreeBuilder::new();
        let parent = other.insert(None, "question", vec![1]).unwrap();
        assert_eq!(
            TokenTreeBuilder::new().insert(Some(parent), "answer", vec![2]),
            Err(TokenTreeError::UnknownParent { parent: 0, segment_count: 0 }),
        );
    }

    #[test]
    fn test_token_tree_builder_build() {
        // Segments of a branch come before later segments of its parent, no matter when the builder received them.
        let mut builder = TokenTreeBuilder::new();
        let prompt = builder.insert(None, "prompt", vec![1]).unwrap();
        let first = builder.insert(Some(prompt), "first", vec![2]).unwrap();
        let second = builder.insert(Some(prompt), "second", vec![3]).unwrap();
        builder.insert(Some(second), "second end", vec![4]).unwrap();
        builder.insert(Some(first), "first end", vec![5]).unwrap();
        let tree = builder.build();
        assert_eq!(tree.tokens(), [1, 2, 5, 3, 4]);
        assert_eq!(tree.positions(), [0, 1, 2, 1, 2]);
    }
}
