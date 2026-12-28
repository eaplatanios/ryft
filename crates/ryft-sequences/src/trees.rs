//! Join sequences that start alike into a tree that stores what they share once.
//!
//! Several sequences can start alike, such as the responses that a model samples for one prompt or the conversations
//! that branch off from one another. A [`Tree`] holds values of any type and joins equal ones, so sequences with the
//! same start share its nodes. [`Tree::layout`] then places the nodes one after another, so that the whole tree forms
//! a single sequence. If sequences also join again after they differ, start with a [`Graph`](crate::Graph).
//!
//! # Trees of Tokens
//!
//! A model can process such a layout instead of each sequence on its own, and it then processes shared tokens only
//! once. Let every node hold a run of tokens. The layout provides the position of each token and the blocks that
//! determine which tokens it can attend to. A model that uses both computes the same outputs as for each sequence on
//! its own.
//!
//! The following example joins the sequences `10 11 12 13 14`, `10 11 12 13 15 16`, and `10 11 17`. All of them start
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
//! # use ryft_sequences::Tree;
//! let mut tree = Tree::new();
//! for sequence in [
//!     vec![("prompt", vec![10, 11]), ("question", vec![12, 13]), ("answer", vec![14])],
//!     vec![("prompt", vec![10, 11]), ("question", vec![12, 13]), ("answer", vec![15, 16])],
//!     vec![("prompt", vec![10, 11]), ("refusal", vec![17])],
//! ] {
//!     // The tree returns the existing node if a sequence starts like an earlier one.
//!     let mut parent = None;
//!     for node in sequence {
//!         parent = Some(tree.insert(parent, node)?);
//!     }
//! }
//!
//! // Each node appears once, followed by everything that continues it. The predecessors are indices.
//! //
//! // Nodes:        | Prompt | Question | Answer | Answer | Refusal |
//! // Indices:      |  0   1 |  2   3   |  4     |  5   6 |  7      |
//! // Tokens:       | 10  11 | 12  13   | 14     | 15  16 | 17      |
//! // Positions:    |  0   1 |  2   3   |  4     |  4   5 |  2      |
//! // Predecessors: |  -   0 |  1   2   |  3     |  3   5 |  1      |
//! let layout = tree.layout(None, |(_, tokens)| tokens.len());
//! let tokens = layout.nodes().iter().flat_map(|(_, (_, tokens))| tokens.iter().copied());
//! assert_eq!(tokens.collect::<Vec<_>>(), [10, 11, 12, 13, 14, 15, 16, 17]);
//! assert_eq!(layout.positions(), [0, 1, 2, 3, 4, 4, 5, 2]);
//!
//! // The model predicts the refusal from its output at index 1, which is the end of the prompt.
//! assert_eq!(layout.predecessors()[7], Some(1));
//!
//! // The question is visible to both answers, which are in its subtree, but not to the refusal at index 7.
//! assert_eq!(layout.blocks()[1].range(), 2..4);
//! assert_eq!(layout.blocks()[1].subtree(), 2..7);
//!
//! // The nodes say which tokens belong to an answer, such as the ones that a model should learn to predict.
//! let answers = layout.nodes().iter().filter(|(_, (label, _))| *label == "answer");
//! assert_eq!(answers.map(|(range, _)| range.clone()).collect::<Vec<_>>(), [4..5, 5..7]);
//! # Ok::<(), ryft_sequences::TreeError>(())
//! ```

use std::ops::Range;

use thiserror::Error;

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

        Ok(self.append(parent, value))
    }

    /// Adds a node even if there is an equal one with the same `parent`, which this tree must have.
    pub(crate) fn append(&mut self, parent: Option<NodeId>, value: N) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(TreeNode { value, children: Vec::new() });
        match parent {
            None => self.roots.push(id),
            Some(parent) => self.nodes[parent.0].children.push(id),
        }
        id
    }

    /// Returns the value and the indices of the children of each node, in the order in which they were added.
    pub(crate) fn into_parts(self) -> impl Iterator<Item = (N, Vec<usize>)> {
        self.nodes
            .into_iter()
            .map(|node| (node.value, node.children.into_iter().map(|child| child.0).collect()))
    }

    /// Joins each chain of nodes into a single one that holds their values in order. A chain ends at a node that has no
    /// children or several of them. The nodes of the result are in depth-first order.
    ///
    /// ```text
    ///             ┌──▶ c ──▶ d                    ┌──▶ [c, d]
    /// a ──▶ b ────┤               ───▶   [a, b] ──┤
    ///             └──▶ e                          └──▶ [e]
    /// ```
    ///
    /// The [blocks](TreeLayout::blocks) of a layout already describe such chains, so you do not need this function to
    /// process a tree with a model.
    pub fn collapse_chains(self) -> Tree<Vec<N>> {
        let mut nodes = self.nodes.into_iter().map(Some).collect::<Vec<_>>();
        let mut tree = Tree::new();
        let mut pending = self.roots.into_iter().rev().map(|root| (root, None)).collect::<Vec<_>>();
        while let Some((id, parent)) = pending.pop() {
            // Each node has at most one parent, so this function takes it only once.
            let mut node = nodes[id.0].take().unwrap();
            let mut chain = vec![node.value];
            while let [child] = node.children[..] {
                node = nodes[child.0].take().unwrap();
                chain.push(node.value);
            }

            let id = tree.append(parent, chain);
            pending.extend(node.children.into_iter().rev().map(|child| (child, Some(id))));
        }

        tree
    }

    /// Lays out this tree as a single sequence, in which each node covers `length(node)` consecutive elements. An
    /// element is whatever the nodes consist of, such as tokens. The sequence has at most `maximum_length` elements if
    /// there is such a limit.
    ///
    /// The layout leaves out each node that does not fit after the nodes before it, along with everything that
    /// continues it. Later branches that are short enough still become a part of it. No node is ever cut in two,
    /// so the layout is empty if none of the roots fits. The [module documentation](crate::trees) has an example.
    pub fn layout<F: Fn(&N) -> usize>(&self, maximum_length: Option<usize>, length: F) -> TreeLayout<'_, N> {
        let maximum_length = maximum_length.unwrap_or(usize::MAX);
        let mut nodes = Vec::new();
        let mut positions = Vec::new();
        let mut predecessors = Vec::new();
        let mut successor_counts = Vec::<usize>::new();
        let mut truncated = false;

        // Each pending node comes with the index of the last element before it. The next one is at the end.
        let mut pending = self.roots.iter().rev().map(|root| (*root, None)).collect::<Vec<_>>();
        while let Some((id, mut predecessor)) = pending.pop() {
            let TreeNode { value, children } = &self.nodes[id.0];
            let start = positions.len();
            let length = length(value);
            if length > maximum_length - start {
                truncated = true;
                continue;
            }

            for index in start..start + length {
                if let Some(predecessor) = predecessor {
                    successor_counts[predecessor] += 1;
                }

                positions.push(predecessor.map_or(0, |predecessor: usize| positions[predecessor] + 1));
                predecessors.push(predecessor);
                successor_counts.push(0);

                predecessor = Some(index);
            }

            nodes.push((start..start + length, value));
            pending.extend(children.iter().rev().map(|child| (*child, predecessor)));
        }

        // Only the complete layout shows where the branches are, because nodes can be left out or have no elements.
        // `path` holds the indices of the blocks that lead to the current element.
        let mut blocks = Vec::<TreeBlock>::new();
        let mut path = Vec::<usize>::new();
        for (index, predecessor) in predecessors.iter().enumerate() {
            // Only an element that directly follows its predecessor can be the only one that continues it.
            if predecessor.is_some_and(|predecessor| successor_counts[predecessor] == 1) {
                blocks.last_mut().unwrap().range.end = index + 1;
                continue;
            }

            // The subtree of a block ends at the first element that continues something before the block.
            while let Some(block) =
                path.pop_if(|block| predecessor.is_none_or(|predecessor| predecessor < blocks[*block].range.start))
            {
                blocks[block].subtree_end = index;
            }

            path.push(blocks.len());
            blocks.push(TreeBlock { range: index..index + 1, subtree_end: predecessors.len() });
        }

        TreeLayout { nodes, positions, predecessors, blocks, truncated }
    }
}

impl<N> Default for Tree<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Nodes of a [`Tree`] laid out as a single sequence of elements. Call [`Tree::layout`] to create it.
///
/// The _path_ of an element consists of the elements of its sequence up to and including that element. The layout is
/// in depth-first order, so each node comes right before everything that continues it. The elements of a node are
/// therefore next to each other, but the element before a branch can be further back.
///
/// To process a tree of tokens with a model, pass [`Self::positions`] as the positions of the tokens and let each token
/// attend only to the tokens on its path. Refer to [`Self::blocks`] for how to find them. If a layer limits attention
/// to a window, compare the positions of the tokens instead of their indices, because other branches can lie between a
/// token and its path.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeLayout<'o, N> {
    /// Values of the nodes with the elements that they cover.
    nodes: Vec<(Range<usize>, &'o N)>,

    /// Position of each element within its path.
    positions: Vec<usize>,

    /// Index of the element before each element on its path, if there is one.
    predecessors: Vec<Option<usize>>,

    /// Longest runs of elements without a branch in between.
    blocks: Vec<TreeBlock>,

    /// Whether the maximum length left out some nodes.
    truncated: bool,
}

impl<'o, N> TreeLayout<'o, N> {
    /// Returns the values of the nodes with the indices of the elements that they cover, in the order of the layout.
    /// The ranges cover all elements without a gap. A node without elements has an empty range.
    #[inline]
    pub fn nodes(&self) -> &[(Range<usize>, &'o N)] {
        &self.nodes
    }

    /// Returns the number of elements that precede each element on its path. This is the position of the element in the
    /// sequence that it comes from, so elements in different branches can have the same position.
    #[inline]
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Returns the index of the element that precedes each element on its path, or [`None`] for an element that starts
    /// a sequence. A model predicts a token from its output at the index of this predecessor.
    #[inline]
    pub fn predecessors(&self) -> &[Option<usize>] {
        &self.predecessors
    }

    /// Returns the blocks of this layout in order. They cover all elements without a gap.
    ///
    /// All elements in a block have the same descendants after the end of the block. The element at index `p` is
    /// therefore on the path of the one at index `q` if `p <= q` and the [subtree](TreeBlock::subtree) of the block
    /// that contains `p` also contains `q`. In a tree of tokens, `q` can then attend to `p`.
    #[inline]
    pub fn blocks(&self) -> &[TreeBlock] {
        &self.blocks
    }

    /// Returns whether the maximum length passed to [`Tree::layout`] left out some nodes.
    #[inline]
    pub fn is_truncated(&self) -> bool {
        self.truncated
    }
}

/// Longest run of elements in a [`TreeLayout`] in which each element except the last has exactly one continuation,
/// which is the element after it. A block can join several nodes, because a node that is the only continuation of
/// another one does not start a branch. A sequence can also end inside a block if another sequence continues it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TreeBlock {
    /// Indices of the elements in this block.
    range: Range<usize>,

    /// End of the elements in this block and in all blocks that continue it.
    subtree_end: usize,
}

impl TreeBlock {
    /// Returns the indices of the elements in this block.
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    /// Returns the indices of the elements in this block and in all blocks that continue it.
    #[inline]
    pub fn subtree(&self) -> Range<usize> {
        self.range.start..self.subtree_end
    }
}

#[cfg(test)]
mod tests {
    use std::iter::successors;

    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns a tree with two roots, `a` and `e`. The numbers are the indices of the elements in the layout, and the
    /// value of a node includes how many it has.
    ///
    /// ```text
    ///                     ┌──▶ `c` 4
    /// `a` 0 1 ──▶ `b` 2 3 ┤
    ///                     └──▶ `d` 5 6 7
    ///
    /// `e` 8
    /// ```
    fn example_tree() -> Tree<(&'static str, usize)> {
        let mut tree = Tree::new();
        let a = tree.insert(None, ("a", 2)).unwrap();
        let b = tree.insert(Some(a), ("b", 2)).unwrap();
        tree.insert(Some(b), ("c", 1)).unwrap();
        tree.insert(Some(b), ("d", 3)).unwrap();
        tree.insert(None, ("e", 1)).unwrap();
        tree
    }

    /// Returns the layout of `tree`, whose values include the number of elements.
    fn layout<'o>(
        tree: &'o Tree<(&'static str, usize)>,
        maximum_length: Option<usize>,
    ) -> TreeLayout<'o, (&'static str, usize)> {
        tree.layout(maximum_length, |(_, length)| *length)
    }

    /// Returns the names of the nodes in `layout` with the elements that they cover.
    fn names(layout: &TreeLayout<'_, (&'static str, usize)>) -> Vec<(Range<usize>, &'static str)> {
        layout.nodes().iter().map(|(range, (name, _))| (range.clone(), *name)).collect()
    }

    /// Returns the ranges and the subtrees of the blocks in `layout`.
    fn blocks<N>(layout: &TreeLayout<'_, N>) -> Vec<(Range<usize>, Range<usize>)> {
        layout.blocks().iter().map(|block| (block.range(), block.subtree())).collect()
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
    fn test_tree_collapse_chains() {
        // The nodes `a` and `b` form a chain. Those after the branch and the other root stay separate.
        let tree = example_tree().collapse_chains();
        let chains = tree.layout(None, Vec::len);
        let names = chains.nodes().iter().map(|(_, chain)| chain.iter().map(|(name, _)| *name).collect::<String>());
        assert_eq!(names.collect::<Vec<_>>(), ["ab", "c", "d", "e"]);
        assert_eq!(chains.predecessors(), [None, Some(0), Some(1), Some(1), None]);
        assert!(Tree::<char>::new().collapse_chains().roots().is_empty());
    }

    #[test]
    fn test_tree_layout() {
        // Children of a node come before its later siblings, no matter when the tree received them.
        let mut tree = Tree::new();
        let prompt = tree.insert(None, ("prompt", 1)).unwrap();
        let first = tree.insert(Some(prompt), ("first", 1)).unwrap();
        let second = tree.insert(Some(prompt), ("second", 1)).unwrap();
        tree.insert(Some(second), ("second end", 1)).unwrap();
        tree.insert(Some(first), ("first end", 1)).unwrap();
        assert_eq!(
            names(&layout(&tree, None)),
            [(0..1, "prompt"), (1..2, "first"), (2..3, "first end"), (3..4, "second"), (4..5, "second end")],
        );

        let tree = Tree::new();
        let layout = layout(&tree, None);
        assert!(layout.nodes().is_empty());
        assert!(layout.positions().is_empty());
        assert!(layout.blocks().is_empty());
        assert!(!layout.is_truncated());
    }

    #[test]
    fn test_tree_layout_with_empty_nodes() {
        // The nodes after one without elements continue the elements before it.
        let mut tree = Tree::new();
        let start = tree.insert(None, ("start", 0)).unwrap();
        let question = tree.insert(Some(start), ("question", 2)).unwrap();
        let end = tree.insert(Some(question), ("end", 0)).unwrap();
        tree.insert(Some(end), ("answer", 1)).unwrap();
        let layout = layout(&tree, None);
        assert_eq!(layout.predecessors(), [None, Some(0), Some(1)]);
        assert_eq!(names(&layout), [(0..0, "start"), (0..2, "question"), (2..2, "end"), (2..3, "answer")]);
        assert_eq!(blocks(&layout), [(0..3, 0..3)]);
    }

    #[test]
    fn test_tree_layout_with_empty_node_at_branch() {
        // `prompt` has two children. The one without elements branches again, so three elements continue `prompt`.
        let mut tree = Tree::new();
        let prompt = tree.insert(None, ("prompt", 1)).unwrap();
        tree.insert(Some(prompt), ("refusal", 1)).unwrap();
        let start = tree.insert(Some(prompt), ("start", 0)).unwrap();
        tree.insert(Some(start), ("first", 1)).unwrap();
        tree.insert(Some(start), ("second", 1)).unwrap();
        let layout = layout(&tree, None);
        assert_eq!(layout.predecessors(), [None, Some(0), Some(0), Some(0)]);
        assert_eq!(blocks(&layout), [(0..1, 0..4), (1..2, 1..2), (2..3, 2..3), (3..4, 3..4)]);
    }

    #[test]
    fn test_tree_layout_with_maximum_length() {
        // The node `d` does not fit after `c`, but `e` still does.
        let tree = example_tree();
        assert_eq!(names(&layout(&tree, Some(7))), [(0..2, "a"), (2..4, "b"), (4..5, "c"), (5..6, "e")]);

        // The nodes `c` and `d` continue `b`, so the layout leaves them out along with it.
        let short = layout(&tree, Some(3));
        assert_eq!(names(&short), [(0..2, "a"), (2..3, "e")]);
        assert_eq!(short.positions(), [0, 1, 0]);

        assert!(layout(&tree, Some(0)).nodes().is_empty());
    }

    #[test]
    fn test_tree_layout_nodes() {
        let expected = [(0..2, "a"), (2..4, "b"), (4..5, "c"), (5..8, "d"), (8..9, "e")];
        assert_eq!(names(&layout(&example_tree(), None)), expected);
    }

    #[test]
    fn test_tree_layout_positions() {
        assert_eq!(layout(&example_tree(), None).positions(), [0, 1, 2, 3, 4, 4, 5, 6, 0]);
    }

    #[test]
    fn test_tree_layout_predecessors() {
        let expected = [None, Some(0), Some(1), Some(2), Some(3), Some(3), Some(5), Some(6), None];
        assert_eq!(layout(&example_tree(), None).predecessors(), expected);
    }

    #[test]
    fn test_tree_layout_blocks() {
        // The node `b` is the only child of `a`, so both are in the same block.
        let expected = [(0..4, 0..8), (4..5, 4..5), (5..8, 5..8), (8..9, 8..9)];
        assert_eq!(blocks(&layout(&example_tree(), None)), expected);
    }

    #[test]
    fn test_tree_layout_blocks_nested_branches() {
        // Every node is one element. The subtrees of `b` and `d` end at the same index, because `e` continues `a`.
        let mut tree = Tree::new();
        let a = tree.insert(None, "a").unwrap();
        let b = tree.insert(Some(a), "b").unwrap();
        tree.insert(Some(b), "c").unwrap();
        tree.insert(Some(b), "d").unwrap();
        let e = tree.insert(Some(a), "e").unwrap();
        tree.insert(Some(e), "f").unwrap();
        let layout = tree.layout(None, |_| 1);
        assert_eq!(blocks(&layout), [(0..1, 0..6), (1..2, 1..4), (2..3, 2..3), (3..4, 3..4), (4..6, 4..6)]);

        // The path of each element is the same as the one that following the predecessors leads to.
        for index in 0..layout.positions().len() {
            let ancestors = layout.blocks().iter().filter(|block| block.subtree().contains(&index));
            let elements = ancestors.flat_map(|block| block.range()).filter(|element| *element <= index);
            let mut path = successors(Some(index), |element| layout.predecessors()[*element]).collect::<Vec<_>>();
            path.reverse();
            assert_eq!(elements.collect::<Vec<_>>(), path);
        }
    }

    #[test]
    fn test_tree_layout_is_truncated() {
        assert!(!layout(&example_tree(), Some(9)).is_truncated());
        assert!(layout(&example_tree(), Some(8)).is_truncated());
    }

    #[test]
    fn test_tree_block_range() {
        assert_eq!(TreeBlock { range: 2..4, subtree_end: 7 }.range(), 2..4);
    }

    #[test]
    fn test_tree_block_subtree() {
        assert_eq!(TreeBlock { range: 2..4, subtree_end: 7 }.subtree(), 2..7);
    }
}
