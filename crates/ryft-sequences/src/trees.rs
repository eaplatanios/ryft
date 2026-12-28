//! Join sequences that start alike into a tree that stores what they share once.
//!
//! A [`Tree`] holds values of any type and joins equal ones, so sequences with the same start share its nodes. If the
//! values are [`Segment`]s of tokens, a [`TokenTree`] prepares them for a model.
//!
//! # Trees of Tokens
//!
//! Several sequences can start alike, such as the responses that a model samples for one prompt or the conversations
//! that branch off from one another. A [`TokenTree`] lays them out as a single sequence, so a model processes the
//! shared tokens only once. The tree also provides the position of each token and the blocks that determine which
//! tokens it can attend to. A model that uses both computes the same outputs as for each sequence on its own.
//!
//! Each sequence consists of _segments_, which are runs of tokens with a label that your application chooses (e.g.,
//! the message that the tokens belong to). Add the segments to a [`Tree`] and pass it to [`TokenTree::new`].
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
//! # use ryft_sequences::{Segment, TokenTree, Tree};
//! let mut tree = Tree::new();
//! for sequence in [
//!     vec![("prompt", vec![10, 11]), ("question", vec![12, 13]), ("answer", vec![14])],
//!     vec![("prompt", vec![10, 11]), ("question", vec![12, 13]), ("answer", vec![15, 16])],
//!     vec![("prompt", vec![10, 11]), ("refusal", vec![17])],
//! ] {
//!     // The tree returns the existing node if a sequence starts like an earlier one.
//!     let mut parent = None;
//!     for (label, tokens) in sequence {
//!         parent = Some(tree.insert(parent, Segment::new(label, tokens))?);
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
//! let tree = TokenTree::new(tree, None);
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
//! # Ok::<(), ryft_sequences::TreeError>(())
//! ```

use std::ops::Range;

use thiserror::Error;

use crate::{Annotations, TokenId, Tokens};

// TODO(eaplatanios): Can we also similarly add machinery for DAGs, generalizing our trees, similar to Fleet's DAGs?

/// Error returned when adding a node to a [`Tree`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TreeError {
    #[error("the parent node {parent} does not exist in a tree with {node_count} nodes")]
    UnknownParent { parent: usize, node_count: usize },
}

/// Identifier of a node in the [`Tree`] that returned it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);

/// Node of a [`Tree`].
#[derive(Clone, Debug, PartialEq)]
pub struct TreeNode<N> {
    /// Value of the application.
    value: N,

    /// Nodes that continue this one, in the order in which they were added.
    children: Vec<NodeId>,
}

impl<N> TreeNode<N> {
    /// Returns the value of this node.
    #[inline]
    pub fn value(&self) -> &N {
        &self.value
    }

    /// Returns the nodes that continue this one, in the order in which they were added.
    #[inline]
    pub fn children(&self) -> &[NodeId] {
        &self.children
    }
}

/// Sequences of values that share the nodes of their common starts. The tree can have several roots, because sequences
/// can also differ from the start.
///
/// ```rust
/// # use ryft_sequences::Tree;
/// let mut tree = Tree::new();
/// for sequence in [["Hello", "Alice"], ["Hello", "Bob"]] {
///     let mut parent = None;
///     for word in sequence {
///         parent = Some(tree.insert(parent, word)?);
///     }
/// }
///
/// // Both sequences start with the same node.
/// let root = tree.node(tree.roots()[0]).unwrap();
/// let children = root.children().iter().map(|child| *tree.node(*child).unwrap().value());
/// assert_eq!(*root.value(), "Hello");
/// assert_eq!(children.collect::<Vec<_>>(), ["Alice", "Bob"]);
/// # Ok::<(), ryft_sequences::TreeError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Tree<N> {
    /// Nodes in the order in which they were added. The value of a [`NodeId`] is an index into this vector.
    nodes: Vec<TreeNode<N>>,

    /// Nodes that start a sequence.
    roots: Vec<NodeId>,
}

impl<N> Tree<N> {
    /// Creates an empty [`Tree`].
    #[inline]
    pub fn new() -> Self {
        Self { nodes: Vec::new(), roots: Vec::new() }
    }

    /// Returns the nodes that start a sequence, in the order in which they were added.
    #[inline]
    pub fn roots(&self) -> &[NodeId] {
        &self.roots
    }

    /// Returns the node `id`, or [`None`] if this tree does not have it.
    #[inline]
    pub fn node(&self, id: NodeId) -> Option<&TreeNode<N>> {
        self.nodes.get(id.0)
    }

    /// Adds a node that continues `parent`, or that starts a sequence if `parent` is [`None`]. Nodes with the same
    /// parent keep the order in which they were added.
    ///
    /// If the parent already has a child with an equal value, this function returns that child instead of adding one.
    /// Include everything in the value that distinguishes nodes which must stay separate.
    ///
    /// # Errors
    ///
    /// Returns [`TreeError::UnknownParent`] if this tree has no node `parent`. This only happens if the identifier
    /// comes from another tree. This function cannot detect such an identifier if this tree has as many nodes itself,
    /// so only pass identifiers that this tree returned.
    pub fn insert(&mut self, parent: Option<NodeId>, value: N) -> Result<NodeId, TreeError>
    where
        N: PartialEq,
    {
        let siblings = match parent {
            None => &self.roots,
            Some(NodeId(parent)) => match self.nodes.get(parent) {
                Some(parent) => &parent.children,
                None => return Err(TreeError::UnknownParent { parent, node_count: self.nodes.len() }),
            },
        };

        if let Some(existing) = siblings.iter().find(|sibling| self.nodes[sibling.0].value == value) {
            return Ok(*existing);
        }

        let id = NodeId(self.nodes.len());
        self.nodes.push(TreeNode { value, children: Vec::new() });
        match parent {
            None => self.roots.push(id),
            Some(parent) => self.nodes[parent.0].children.push(id),
        }

        Ok(id)
    }
}

impl<N> Default for Tree<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Run of tokens with a label that your application chooses. Two segments are equal if both their labels and their
/// tokens are.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Segment<T> {
    /// Label of the application.
    label: T,

    /// Tokens of this segment.
    tokens: Vec<TokenId>,
}

impl<T> Segment<T> {
    /// Creates a segment with the given `label` and `tokens`.
    #[inline]
    pub fn new(label: T, tokens: Vec<TokenId>) -> Self {
        Self { label, tokens }
    }

    /// Returns the label of this segment.
    #[inline]
    pub fn label(&self) -> &T {
        &self.label
    }

    /// Returns the tokens of this segment.
    #[inline]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }
}

/// Sequences of tokens that share prefixes, laid out as a single sequence. Create one from a [`Tree`] of segments.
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
    /// Lays out the segments of `tree` as a single sequence, which has at most `maximum_length` tokens if there is one.
    ///
    /// The layout leaves out each segment that does not fit after the segments before it, along with everything that
    /// continues it. Later branches that are short enough still become a part of it. No segment is ever cut in two, so
    /// the layout is empty if none of the segments that start a sequence fits.
    pub fn new(tree: Tree<Segment<T>>, maximum_length: Option<usize>) -> Self {
        let maximum_length = maximum_length.unwrap_or(usize::MAX);
        let mut nodes = tree.nodes.into_iter().map(Some).collect::<Vec<_>>();
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut predecessors = Vec::new();
        let mut successor_counts = Vec::<usize>::new();
        let mut entries = Vec::new();
        let mut truncated = false;

        // Each pending node comes with the index of the last token before it. The next one is at the end.
        let mut pending = tree.roots.into_iter().rev().map(|root| (root, None)).collect::<Vec<_>>();
        while let Some((id, mut predecessor)) = pending.pop() {
            // Every node has one parent, so it is only taken once.
            let TreeNode { value: segment, children } = nodes[id.0].take().unwrap();
            if segment.tokens.len() > maximum_length - tokens.len() {
                truncated = true;
                continue;
            }

            let start = tokens.len();
            for token in segment.tokens {
                if let Some(predecessor) = predecessor {
                    successor_counts[predecessor] += 1;
                }

                positions.push(predecessor.map_or(0, |predecessor: usize| positions[predecessor] + 1));
                predecessors.push(predecessor);
                successor_counts.push(0);
                predecessor = Some(tokens.len());
                tokens.push(token);
            }

            entries.push((start..tokens.len(), segment.label));
            pending.extend(children.into_iter().rev().map(|child| (child, predecessor)));
        }

        // Only the complete layout shows where the branches are, because segments can be left out or have no tokens.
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
            blocks.push(TokenTreeBlock { tokens: index..index + 1, subtree_end: tokens.len() });
        }

        // The entries stay in their order, because a segment without tokens starts where the next segment does.
        let segments = Annotations::new(tokens.len(), entries).unwrap();
        Self { tokens, positions, predecessors, segments, blocks, truncated }
    }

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

    /// Returns whether the [maximum length](Self::new) left out some segments.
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

#[cfg(test)]
mod tests {
    use std::iter::successors;

    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns a tree with two segments that start a sequence, `a` and `e`.
    ///
    /// ```text
    ///                     ┌──▶ `c` 5
    /// `a` 1 2 ──▶ `b` 3 4 ┤
    ///                     └──▶ `d` 6 7 8
    ///
    /// `e` 9
    /// ```
    fn example_tree() -> Tree<Segment<&'static str>> {
        let mut tree = Tree::new();
        let a = tree.insert(None, Segment::new("a", vec![1, 2])).unwrap();
        let b = tree.insert(Some(a), Segment::new("b", vec![3, 4])).unwrap();
        tree.insert(Some(b), Segment::new("c", vec![5])).unwrap();
        tree.insert(Some(b), Segment::new("d", vec![6, 7, 8])).unwrap();
        tree.insert(None, Segment::new("e", vec![9])).unwrap();
        tree
    }

    #[test]
    fn test_tree_error() {
        let error = TreeError::UnknownParent { parent: 3, node_count: 2 };
        assert_eq!(error.to_string(), "the parent node 3 does not exist in a tree with 2 nodes");
    }

    #[test]
    fn test_tree_new() {
        let tree = Tree::<i32>::new();
        assert!(tree.roots().is_empty());
        assert_eq!(Tree::default(), tree);
    }

    #[test]
    fn test_tree_insert() {
        let mut tree = Tree::new();
        let question = tree.insert(None, "question").unwrap();
        let answer = tree.insert(Some(question), "answer").unwrap();

        // Equal values with the same parent are the same node.
        assert_eq!(tree.insert(None, "question"), Ok(question));
        assert_eq!(tree.insert(Some(question), "answer"), Ok(answer));

        // A different value or a different parent makes a separate node.
        let refusal = tree.insert(Some(question), "refusal").unwrap();
        let repetition = tree.insert(Some(answer), "answer").unwrap();
        let start = tree.insert(None, "answer").unwrap();
        assert_eq!(tree.roots(), [question, start]);
        assert_eq!(tree.node(question).unwrap().children(), [answer, refusal]);
        assert_eq!(tree.node(answer).unwrap().children(), [repetition]);
        assert_eq!(*tree.node(repetition).unwrap().value(), "answer");
    }

    #[test]
    fn test_tree_insert_errors() {
        let parent = Tree::new().insert(None, "question").unwrap();
        let mut tree = Tree::new();
        assert_eq!(tree.node(parent), None);
        assert_eq!(tree.insert(Some(parent), "answer"), Err(TreeError::UnknownParent { parent: 0, node_count: 0 }));
    }

    #[test]
    fn test_segment_new() {
        let segment = Segment::new("answer", vec![1, 2]);
        assert_eq!((*segment.label(), segment.tokens()), ("answer", [1, 2].as_slice()));

        // Segments with equal tokens but different labels stay separate, and the other way around.
        assert_ne!(segment, Segment::new("refusal", vec![1, 2]));
        assert_ne!(segment, Segment::new("answer", vec![1]));
    }

    #[test]
    fn test_token_tree_new() {
        // Segments of a branch come before later segments of its parent, no matter when the tree received them.
        let mut tree = Tree::new();
        let prompt = tree.insert(None, Segment::new("prompt", vec![1])).unwrap();
        let first = tree.insert(Some(prompt), Segment::new("first", vec![2])).unwrap();
        let second = tree.insert(Some(prompt), Segment::new("second", vec![3])).unwrap();
        tree.insert(Some(second), Segment::new("second end", vec![4])).unwrap();
        tree.insert(Some(first), Segment::new("first end", vec![5])).unwrap();
        let tree = TokenTree::new(tree, None);
        assert_eq!(tree.tokens(), [1, 2, 5, 3, 4]);
        assert_eq!(tree.positions(), [0, 1, 2, 1, 2]);

        let tree = TokenTree::<()>::new(Tree::new(), None);
        assert!(tree.tokens().is_empty());
        assert!(tree.segments().entries().is_empty());
        assert!(tree.blocks().is_empty());
        assert!(!tree.is_truncated());
    }

    #[test]
    fn test_token_tree_new_with_empty_segments() {
        // A segment without tokens keeps its label, and the segments after it continue the tokens before it.
        let mut tree = Tree::new();
        let start = tree.insert(None, Segment::new("start", Vec::new())).unwrap();
        let question = tree.insert(Some(start), Segment::new("question", vec![1, 2])).unwrap();
        let end = tree.insert(Some(question), Segment::new("end", Vec::new())).unwrap();
        tree.insert(Some(end), Segment::new("answer", vec![3])).unwrap();
        let tree = TokenTree::new(tree, None);
        assert_eq!(tree.predecessors(), [None, Some(0), Some(1)]);
        assert_eq!(tree.segments().entries(), [(0..0, "start"), (0..2, "question"), (2..2, "end"), (2..3, "answer")]);
        assert_eq!(tree.blocks(), [TokenTreeBlock { tokens: 0..3, subtree_end: 3 }]);
    }

    #[test]
    fn test_token_tree_new_with_empty_segment_at_branch() {
        // `prompt` has two continuations. The one without tokens branches again, so three tokens continue `prompt`.
        let mut tree = Tree::new();
        let prompt = tree.insert(None, Segment::new("prompt", vec![1])).unwrap();
        tree.insert(Some(prompt), Segment::new("refusal", vec![2])).unwrap();
        let start = tree.insert(Some(prompt), Segment::new("start", Vec::new())).unwrap();
        tree.insert(Some(start), Segment::new("first", vec![3])).unwrap();
        tree.insert(Some(start), Segment::new("second", vec![4])).unwrap();
        let tree = TokenTree::new(tree, None);
        assert_eq!(tree.predecessors(), [None, Some(0), Some(0), Some(0)]);
        let blocks = tree.blocks().iter().map(|block| (block.tokens(), block.subtree())).collect::<Vec<_>>();
        assert_eq!(blocks, [(0..1, 0..4), (1..2, 1..2), (2..3, 2..3), (3..4, 3..4)]);
    }

    #[test]
    fn test_token_tree_new_with_maximum_length() {
        // The segment `d` does not fit after `c`, but `e` still does.
        let tree = TokenTree::new(example_tree(), Some(7));
        assert_eq!(tree.tokens(), [1, 2, 3, 4, 5, 9]);
        assert_eq!(tree.segments().entries(), [(0..2, "a"), (2..4, "b"), (4..5, "c"), (5..6, "e")]);

        // The segments `c` and `d` continue `b`, so the tree leaves them out along with it.
        let tree = TokenTree::new(example_tree(), Some(3));
        assert_eq!(tree.tokens(), [1, 2, 9]);
        assert_eq!(tree.positions(), [0, 1, 0]);

        let tree = TokenTree::new(example_tree(), Some(0));
        assert!(tree.tokens().is_empty());
        assert!(tree.is_truncated());
    }

    #[test]
    fn test_token_tree_tokens() {
        assert_eq!(TokenTree::new(example_tree(), None).tokens(), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_token_tree_positions() {
        assert_eq!(TokenTree::new(example_tree(), None).positions(), [0, 1, 2, 3, 4, 4, 5, 6, 0]);
    }

    #[test]
    fn test_token_tree_predecessors() {
        let expected = [None, Some(0), Some(1), Some(2), Some(3), Some(3), Some(5), Some(6), None];
        assert_eq!(TokenTree::new(example_tree(), None).predecessors(), expected);
    }

    #[test]
    fn test_token_tree_segments() {
        let tree = TokenTree::new(example_tree(), None);
        assert_eq!(tree.segments().extent(), 9);
        assert_eq!(tree.segments().entries(), [(0..2, "a"), (2..4, "b"), (4..5, "c"), (5..8, "d"), (8..9, "e")]);
    }

    #[test]
    fn test_token_tree_blocks() {
        // The segment `b` is the only continuation of `a`, so both are in the same block.
        let tree = TokenTree::new(example_tree(), None);
        let blocks = tree.blocks().iter().map(|block| (block.tokens(), block.subtree())).collect::<Vec<_>>();
        assert_eq!(blocks, [(0..4, 0..8), (4..5, 4..5), (5..8, 5..8), (8..9, 8..9)]);
    }

    #[test]
    fn test_token_tree_blocks_nested_branches() {
        // The subtrees of the tokens 2 and 4 end at the same index, because the token after them continues the token 1.
        let mut tree = Tree::new();
        let root = tree.insert(None, Segment::new((), vec![1])).unwrap();
        let branch = tree.insert(Some(root), Segment::new((), vec![2])).unwrap();
        tree.insert(Some(branch), Segment::new((), vec![3])).unwrap();
        tree.insert(Some(branch), Segment::new((), vec![4])).unwrap();
        tree.insert(Some(root), Segment::new((), vec![5, 6])).unwrap();
        let tree = TokenTree::new(tree, None);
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
        assert!(!TokenTree::new(example_tree(), Some(9)).is_truncated());
        assert!(TokenTree::new(example_tree(), Some(8)).is_truncated());
    }

    #[test]
    fn test_token_tree_block_tokens() {
        assert_eq!(TokenTreeBlock { tokens: 2..4, subtree_end: 7 }.tokens(), 2..4);
    }

    #[test]
    fn test_token_tree_block_subtree() {
        assert_eq!(TokenTreeBlock { tokens: 2..4, subtree_end: 7 }.subtree(), 2..7);
    }
}
