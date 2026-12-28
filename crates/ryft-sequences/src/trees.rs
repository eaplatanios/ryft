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
//!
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
//!
//! # Trees of Processed Paths
//!
//! The tokens of a node can depend on the nodes before it. For example, a chat format may only write a header where the
//! speaker changes. A [`Processor`](crate::Processor) for such a format needs whole sequences instead of single nodes.
//! Pass its output for a sequence to [`Tree::insert_path`], which uses the [`Alignment`](crate::Alignment) of the
//! output to find the node that each token comes from. It then cuts the output into nodes and joins equal starts.
//!
//! In the following conversation, the model can think before its answer. The format writes `>` where the model starts
//! to speak, so the tokens of the answer depend on whether a thought comes before it. The tree has a node for each of
//! the two versions. In the diagram of the tree, the text of each node follows its name:
//!
//! ```text
//! Graph:
//!            ┌──▶ thought ──┐
//! question ──┤              ▼
//!            └─────────▶ answer
//!
//! Tree:
//!                   ┌──▶ `thought` >think ──▶ `answer` because
//! `question` why ───┤
//!                   └──▶ `answer` >because
//! ```
//!
//! The example turns each path through the graph into tokens in two steps. The first one renders the
//! messages as an [`AnnotatedText`](crate::AnnotatedText) with an annotation for each message. The second one is a
//! [`SplitEncoder`](crate::SplitEncoder), which keeps the tokens of different messages apart. Both paths start with the
//! question, so the example processes it only once and inserts the rest of each path below it:
//!
//! ```rust
//! # use ryft_sequences::{
//! #     AlignmentBuilder, AlignmentError, AnnotatedText, BytePairEncodingTokenizer, Bytes, Graph, GraphNodeId, Nodes,
//! #     Processed, Processor, SpecialTokenEncoding, SplitEncoder, Tree,
//! # };
//!
//! /// Renders the messages on a path through a graph, which pairs the speaker of each message with its text.
//! struct Render<'o>(&'o Graph<(&'static str, &'static str)>);
//!
//! impl Processor<[GraphNodeId]> for Render<'_> {
//!     type Source = Nodes;
//!     type Target = Bytes;
//!     type Output = AnnotatedText<GraphNodeId>;
//!     type Error = AlignmentError;
//!
//!     fn process_with_alignment(
//!         &self,
//!         path: &[GraphNodeId],
//!     ) -> Result<Processed<Nodes, Bytes, AnnotatedText<GraphNodeId>>, AlignmentError> {
//!         let mut text = AnnotatedText::new();
//!         let mut builder = AlignmentBuilder::new();
//!         let mut last_speaker = "user";
//!         for (index, node) in path.iter().enumerate() {
//!             let (speaker, message) = *self.0.node(*node).unwrap().value();
//!             if speaker != last_speaker {
//!                 let start = text.text().len();
//!                 text.push_str(">");
//!                 builder.add_generated(start..text.text().len());
//!                 last_speaker = speaker;
//!             }
//!
//!             // The bytes of the message come from the node at `index` on the path.
//!             let start = text.text().len();
//!             let annotation = text.annotate(*node);
//!             text.push_str(message);
//!             text.extend(annotation);
//!             builder.add_shared(index..index + 1, start..text.text().len());
//!         }
//!
//!         let extent = text.text().len();
//!         let alignment = builder.build(path.len(), extent)?;
//!         Processed::new(path.len(), extent, text, alignment)
//!     }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut graph = Graph::new();
//! let question = graph.insert(&[], ("user", "why"))?;
//! let thought = graph.insert(&[question], ("model", "think"))?;
//! let answer = graph.insert(&[thought, question], ("model", "because"))?;
//!
//! // The first 256 tokens each represent a single byte, such as 62 for `>`.
//! let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
//! ranks.extend([b"why".to_vec(), b"think".to_vec(), b"because".to_vec()]);
//! let tokenizer = BytePairEncodingTokenizer::from_ranks(ranks, r"\w+|\W", vec![])?;
//!
//! // Process the question once, and then the rest of each path. `Render` starts with the user as the speaker,
//! // so it renders the rest as it would after the question.
//! let encoder = SplitEncoder::new(&tokenizer, SpecialTokenEncoding::Literal, |_: &GraphNodeId| true);
//! let processor = Render(&graph).then(encoder);
//! let mut tree = Tree::new();
//! let start = &[question][..];
//! let parent = tree.insert_path(None, start, processor.process_with_alignment(start)?)?;
//! for path in graph.paths() {
//!     let rest = &path[1..];
//!     tree.insert_path(parent, rest, processor.process_with_alignment(rest)?)?;
//! }
//!
//! // Nodes:     | Question | Thought  | Answer | Answer   |
//! // Indices:   |  0       |  1    2  |  3     |  4    5  |
//! // Tokens:    | 256      | 62   257 | 258    | 62   258 |
//! // Positions: |  0       |  1    2  |  3     |  1    2  |
//! let layout = tree.layout(None, |node| node.elements().len());
//! let tokens = layout.nodes().iter().flat_map(|(_, node)| node.elements().iter().copied());
//! assert_eq!(tokens.collect::<Vec<_>>(), [256, 62, 257, 258, 62, 258]);
//! assert_eq!(layout.positions(), [0, 1, 2, 3, 1, 2]);
//!
//! // Find the tokens of the answers themselves, without the `>` that the format adds before the second one.
//! let answers = layout.nodes().iter().filter(|(_, node)| *node.node() == answer);
//! let content = answers.map(|(range, node)| {
//!     let content = node.content_range();
//!     range.start + content.start..range.start + content.end
//! });
//! assert_eq!(content.collect::<Vec<_>>(), [3..4, 5..6]);
//! # Ok(())
//! # }
//! ```

use std::ops::Range;
use std::slice::from_ref;

use thiserror::Error;

use crate::{AlignmentError, Processed, Projection};

/// Error returned when adding nodes to a [`Tree`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TreeError {
    #[error("the parent node {parent} does not exist in a tree with {node_count} nodes")]
    UnknownParent { parent: usize, node_count: usize },

    #[error(transparent)]
    Alignment(#[from] AlignmentError),
}

// TODO(eaplatanios): Should this be moved to the beginning of `graphs.rs`?
/// Unit of positions that count the nodes on a path, such as one of [`Graph::paths`](crate::Graph::paths).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Nodes;

// TODO(eaplatanios): Should this be moved to the beginning of `graphs.rs`?
/// Value of a node that [`Tree::insert_path`] adds. It pairs a node on a path with the elements (e.g., tokens) that a
/// [`Processor`](crate::Processor) produced for it.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessedNode<N, T> {
    /// Original node on the path.
    node: N,

    /// Elements of the node, including those that the processor generated next to them.
    elements: Vec<T>,

    /// Range from the first to the last of `elements` that comes from the node.
    content_range: Range<usize>,
}

// TODO(eaplatanios): Should this be moved to the beginning of `graphs.rs`?
impl<N, T> ProcessedNode<N, T> {
    /// Returns the original node on the path.
    #[inline]
    pub fn node(&self) -> &N {
        &self.node
    }

    /// Returns the elements of the node, including those that the processor generated next to them, such as the header
    /// of a message.
    #[inline]
    pub fn elements(&self) -> &[T] {
        &self.elements
    }

    /// Returns the range of [`Self::elements`] from the first to the last one that comes from the node. This leaves out
    /// the elements that the processor generated before and after them, but not those in between. The range is empty if
    /// none comes from the node.
    #[inline]
    pub fn content_range(&self) -> Range<usize> {
        self.content_range.clone()
    }
}

// TODO(eaplatanios): Should this be renamed to `TreeNodeId`? Or moved to `graphs.rs` and kept as `NodeId`?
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
        let siblings = self.children_of(parent)?;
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

    /// Returns the nodes that continue `parent`, or those that start a sequence if `parent` is [`None`].
    ///
    /// # Errors
    ///
    /// Returns [`TreeError::UnknownParent`] if this tree has no node `parent`.
    fn children_of(&self, parent: Option<NodeId>) -> Result<&[NodeId], TreeError> {
        match parent {
            None => Ok(&self.roots),
            Some(NodeId(parent)) => match self.nodes.get(parent) {
                Some(parent) => Ok(&parent.children),
                None => Err(TreeError::UnknownParent { parent, node_count: self.nodes.len() }),
            },
        }
    }
}

impl<N: Clone + PartialEq, T: PartialEq> Tree<ProcessedNode<N, T>> {
    /// Adds the nodes of `path` with their elements in `output`, which a [`Processor`](crate::Processor) returned
    /// for that path. The first node continues `parent`, or starts a sequence if `parent` is [`None`]. This function
    /// returns the last node, or `parent` if the path is empty. The [module documentation](crate::trees) has an
    /// example.
    ///
    /// This function cuts the output where the node that its elements come from changes, and adds each part as
    /// [`Self::insert`] does. Paths therefore share nodes up to the first one that differs. A node has several copies
    /// in the tree if it continues different nodes or if its elements differ between the paths.
    ///
    /// If many paths start with the same long context, insert the context once and pass the node that this function
    /// returns as the `parent` of the rest of each path. The processor then does not repeat the context for every path,
    /// but it also does not see the context when it processes the rest.
    ///
    /// The nodes for a path have all elements of its output in the same order. The following rules determine where the
    /// elements and the nodes belong:
    ///
    ///   - An element that comes from several nodes belongs to the first of them on the path.
    ///   - Generated elements belong to the next node in the output, because they can depend on it. Those at the end of
    ///     the output belong to the node that comes last in the tree, even if it has no other elements.
    ///   - If the processor reorders the nodes, the tree has them in the order of the output. A node appears several
    ///     times if elements of other nodes separate its own.
    ///   - A node without elements comes right after the node before it on the path, or at the start if there is none.
    ///     If the node before it appears several times, it comes after the last one.
    ///
    /// In the following example, the processor moves `c` to the start, returns nothing for `b`, and generates
    /// `<` and `>`:
    ///
    /// ```text
    /// Path:    `a` ──▶ `b` ──▶ `c`
    /// Output:  < c1 a1 a2 >
    /// Tree:    `c` < c1 ──▶ `a` a1 a2 ──▶ `b` >
    /// ```
    ///
    /// An empty path adds nothing, even if its output has generated elements.
    ///
    /// # Errors
    ///
    /// Returns [`TreeError::UnknownParent`] if this tree has no node `parent`, as [`Self::insert`] does, and
    /// [`TreeError::Alignment`] if the alignment of `output` is for another number of nodes or elements. The tree does
    /// not change in either case.
    pub fn insert_path<Target>(
        &mut self,
        mut parent: Option<NodeId>,
        path: &[N],
        output: Processed<Nodes, Target, Vec<T>>,
    ) -> Result<Option<NodeId>, TreeError> {
        // Find all errors before adding the first node. The output can have another extent than its alignment,
        // because `Processed` relies on the extent that its creator states.
        self.children_of(parent)?;
        let (elements, alignment) = output.into_parts();
        let (elements, alignment) = Processed::new(path.len(), elements.len(), elements, alignment)?.into_parts();

        // Find the node that each element belongs to. Going backwards lets the first node of a shared element replace
        // the others.
        let mut sources = vec![None; elements.len()];
        for node in (0..path.len()).rev() {
            for range in alignment.targets(from_ref(&(node..node + 1)), Projection::Overlapping).unwrap() {
                sources[range].fill(Some(node));
            }
        }

        // Each run has the index of a node on the path and the range from its first to its last element. `ends` has the
        // end of the last run of each node.
        let mut runs = Vec::<(usize, Range<usize>)>::new();
        let mut ends = vec![None; path.len()];
        for (position, node) in sources.into_iter().enumerate() {
            let Some(node) = node else { continue };
            ends[node] = Some(position + 1);
            match runs.last_mut() {
                Some((last, range)) if *last == node => range.end = position + 1,
                _ => runs.push((node, position..position + 1)),
            }
        }

        // Insert the nodes without elements after the last run of the node before them. `empty_runs` returns those from
        // the node at `first` up to the next one with elements.
        let empty_runs = |first: usize, position: usize| {
            let nodes = (first..path.len()).take_while(|node| ends[*node].is_none());
            nodes.map(move |node| (node, position..position))
        };

        let mut nodes = empty_runs(0, 0).collect::<Vec<_>>();
        for (node, range) in runs {
            let end = range.end;
            nodes.push((node, range));
            if ends[node] == Some(end) {
                nodes.extend(empty_runs(node + 1, end));
            }
        }

        // Each node also takes the generated elements before its range, and the last one takes the rest.
        let node_count = nodes.len();
        let mut elements = elements.into_iter();
        let mut start = 0;
        for (index, (node, range)) in nodes.into_iter().enumerate() {
            let length = if index + 1 == node_count { elements.len() } else { range.end - start };
            let node = ProcessedNode {
                node: path[node].clone(),
                elements: elements.by_ref().take(length).collect(),
                content_range: range.start - start..range.end - start,
            };

            start = range.end;
            parent = Some(self.insert(parent, node)?);
        }

        Ok(parent)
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

    use crate::{AlignmentBuilder, Tokens};

    use super::*;

    /// Returns the output of a processor for a path of `node_count` nodes. Each element comes with the positions of the
    /// nodes that it comes from. An element without any is generated.
    fn processed(node_count: usize, elements: &[(char, &[usize])]) -> Processed<Nodes, Tokens, Vec<char>> {
        let mut builder = AlignmentBuilder::new();
        for (position, (_, nodes)) in elements.iter().enumerate() {
            if nodes.is_empty() {
                builder.add_generated(position..position + 1);
            }
            nodes.iter().for_each(|node| builder.add_shared(*node..*node + 1, position..position + 1));
        }

        let alignment = builder.build(node_count, elements.len()).unwrap();
        let output = elements.iter().map(|(element, _)| *element).collect();
        Processed::new(node_count, elements.len(), output, alignment).unwrap()
    }

    /// Returns the nodes of `tree` in depth-first order, each with its elements and the range of those that come from
    /// the original node.
    fn processed_nodes(tree: &Tree<ProcessedNode<&'static str, char>>) -> Vec<(&'static str, String, Range<usize>)> {
        let layout = tree.layout(None, |node| node.elements().len());
        let nodes = layout.nodes().iter().map(|(_, node)| node);
        nodes.map(|node| (*node.node(), node.elements().iter().collect(), node.content_range())).collect()
    }

    /// Returns the nodes of the tree for a single `path` whose output has the given `elements`.
    fn process_path(path: &[&'static str], elements: &[(char, &[usize])]) -> Vec<(&'static str, String, Range<usize>)> {
        let mut tree = Tree::new();
        tree.insert_path(None, path, processed(path.len(), elements)).unwrap();
        processed_nodes(&tree)
    }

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
    fn test_processed_node_node() {
        assert_eq!(*ProcessedNode { node: "a", elements: vec![1, 2, 3], content_range: 1..3 }.node(), "a");
    }

    #[test]
    fn test_processed_node_elements() {
        assert_eq!(ProcessedNode { node: "a", elements: vec![1, 2, 3], content_range: 1..3 }.elements(), [1, 2, 3]);
    }

    #[test]
    fn test_processed_node_content_range() {
        assert_eq!(ProcessedNode { node: "a", elements: vec![1, 2, 3], content_range: 1..3 }.content_range(), 1..3);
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
    fn test_tree_insert_path() {
        // The processor writes `>` before the node that follows `q`, which is the parent of the first two paths.
        let mut tree = Tree::new();
        let q = tree.insert_path(None, &["q"], processed(1, &[('q', &[0])])).unwrap();
        let x_y = processed(2, &[('>', &[]), ('x', &[0]), ('y', &[1])]);
        let x_y = tree.insert_path(q, &["x", "y"], x_y).unwrap();
        let y = tree.insert_path(q, &["y"], processed(1, &[('>', &[]), ('y', &[0])])).unwrap();

        // A path from the root shares the nodes of the other paths, and a repeated path adds nothing.
        let q_x_z = processed(3, &[('q', &[0]), ('>', &[]), ('x', &[1]), ('z', &[2])]);
        let q_x_z = tree.insert_path(None, &["q", "x", "z"], q_x_z).unwrap();
        assert_eq!(tree.insert_path(q, &["y"], processed(1, &[('>', &[]), ('y', &[0])])), Ok(y));

        let names = [q, x_y, y, q_x_z].map(|id| *tree.node(id.unwrap()).unwrap().value().node());
        assert_eq!(names, ["q", "y", "y", "z"]);
        let expected = [("q", "q", 0..1), ("x", ">x", 1..2), ("y", "y", 0..1), ("z", "z", 0..1), ("y", ">y", 1..2)];
        assert_eq!(processed_nodes(&tree), expected.map(|(node, elements, range)| (node, elements.to_string(), range)));
        let layout = tree.layout(None, |node| node.elements().len());
        assert_eq!(layout.predecessors(), [None, Some(0), Some(1), Some(2), Some(2), Some(0), Some(5)]);
    }

    #[test]
    fn test_tree_insert_path_different_elements() {
        // The processor ends each path with `.`, so `b` has other elements at the end of a path than before `c`.
        let mut tree = Tree::new();
        tree.insert_path(None, &["a", "b"], processed(2, &[('a', &[0]), ('b', &[1]), ('.', &[])])).unwrap();
        let output = processed(3, &[('a', &[0]), ('b', &[1]), ('c', &[2]), ('.', &[])]);
        tree.insert_path(None, &["a", "b", "c"], output).unwrap();
        let expected = [("a", "a", 0..1), ("b", "b.", 0..1), ("b", "b", 0..1), ("c", "c.", 0..1)];
        assert_eq!(processed_nodes(&tree), expected.map(|(node, elements, range)| (node, elements.to_string(), range)));
    }

    #[test]
    fn test_tree_insert_path_empty_path() {
        // An empty path has no node that could hold the elements of its output.
        let mut tree = Tree::new();
        assert_eq!(tree.insert_path(None, &[], processed(0, &[('<', &[])])), Ok(None));
        assert!(tree.roots().is_empty());

        let parent = tree.insert_path(None, &["a"], processed(1, &[('a', &[0])])).unwrap();
        assert_eq!(tree.insert_path(parent, &[], processed(0, &[('<', &[])])), Ok(parent));
        assert_eq!(processed_nodes(&tree), [("a", "a".to_string(), 0..1)]);
    }

    #[test]
    fn test_tree_insert_path_generated_elements() {
        // Generated elements belong to the next node that has elements, and those at the end to the last one.
        let output: [(char, &[usize]); 7] =
            [('<', &[]), ('a', &[0]), ('-', &[]), ('a', &[0]), (',', &[]), ('b', &[1]), ('>', &[])];
        assert_eq!(
            process_path(&["a", "b"], &output),
            [("a", "<a-a".to_string(), 1..4), ("b", ",b>".to_string(), 1..2)],
        );

        // All elements are at the end of the output if none of them comes from a node.
        assert_eq!(
            process_path(&["a", "b"], &[('<', &[]), ('>', &[])]),
            [("a", String::new(), 0..0), ("b", "<>".to_string(), 0..0)],
        );
    }

    #[test]
    fn test_tree_insert_path_shared_elements() {
        // An element that comes from several nodes belongs to the first of them, which leaves none for `c`.
        assert_eq!(
            process_path(&["a", "b", "c"], &[('x', &[1, 0]), ('y', &[1]), ('z', &[1, 2])]),
            [("a", "x".to_string(), 0..1), ("b", "yz".to_string(), 0..2), ("c", String::new(), 0..0)],
        );
    }

    #[test]
    fn test_tree_insert_path_nodes_without_elements() {
        // The generated elements come after the empty nodes that follow `c`.
        assert_eq!(
            process_path(&["a", "b", "c", "d", "e"], &[('c', &[2]), (',', &[]), ('e', &[4])]),
            [
                ("a", String::new(), 0..0),
                ("b", String::new(), 0..0),
                ("c", "c".to_string(), 0..1),
                ("d", String::new(), 0..0),
                ("e", ",e".to_string(), 1..2),
            ],
        );

        // The last node takes the generated elements at the end, even if it has no others.
        assert_eq!(
            process_path(&["a", "b"], &[('a', &[0]), ('>', &[])]),
            [("a", "a".to_string(), 0..1), ("b", ">".to_string(), 0..0)],
        );

        // An empty output still gives a node for each node on the path.
        assert_eq!(process_path(&["a", "b"], &[]), [("a", String::new(), 0..0), ("b", String::new(), 0..0)]);
    }

    #[test]
    fn test_tree_insert_path_reordered_nodes() {
        // The empty nodes `b` and `d` stay after `a` and `c`, wherever the processor moves these.
        assert_eq!(
            process_path(&["a", "b", "c", "d"], &[('<', &[]), ('c', &[2]), ('a', &[0]), ('>', &[])]),
            [
                ("c", "<c".to_string(), 1..2),
                ("d", String::new(), 0..0),
                ("a", "a".to_string(), 0..1),
                ("b", ">".to_string(), 0..0),
            ],
        );

        // The node `a` has two runs, and the empty node after it on the path comes after the second one.
        assert_eq!(
            process_path(&["a", "b", "c"], &[('a', &[0]), ('c', &[2]), ('a', &[0])]),
            [
                ("a", "a".to_string(), 0..1),
                ("c", "c".to_string(), 0..1),
                ("a", "a".to_string(), 0..1),
                ("b", String::new(), 0..0),
            ],
        );
    }

    #[test]
    fn test_tree_insert_path_complete_output() {
        // Try every output of four elements with these origins. The tree always has the whole output and all nodes.
        let origins: [&[usize]; 5] = [&[], &[0], &[1], &[2], &[0, 2]];
        for index in 0..origins.len().pow(4) {
            let digits = (0..4).map(|digit| index / origins.len().pow(digit) % origins.len());
            let output = "wxyz".chars().zip(digits.map(|digit| origins[digit])).collect::<Vec<_>>();
            let nodes = process_path(&["a", "b", "c"], &output);
            assert_eq!(nodes.iter().map(|(_, elements, _)| elements.as_str()).collect::<String>(), "wxyz");
            assert!(["a", "b", "c"].iter().all(|name| nodes.iter().any(|(node, ..)| node == name)), "{output:?}");
        }
    }

    #[test]
    fn test_tree_insert_path_errors() {
        let mut tree = Tree::new();
        let parent = tree.insert_path(None, &["a"], processed(1, &[('a', &[0])])).unwrap();
        let original = tree.clone();

        // An empty path also needs a parent that exists.
        let unknown = Some(NodeId(1));
        let error = TreeError::UnknownParent { parent: 1, node_count: 1 };
        assert_eq!(tree.insert_path(unknown, &["b"], processed(1, &[('b', &[0])])), Err(error.clone()));
        assert_eq!(tree.insert_path(unknown, &[], processed(0, &[])), Err(error));

        // The first alignment is for two nodes instead of one, and the second one is for no elements instead of one.
        let error = TreeError::Alignment(AlignmentError::ExtentMismatch { expected: 1, actual: 2 });
        assert_eq!(tree.insert_path(parent, &["b"], processed(2, &[('b', &[0])])), Err(error));
        let alignment = AlignmentBuilder::new().build(1, 0).unwrap();
        let output = Processed::<_, Tokens, _>::new(1, 0, vec!['b'], alignment).unwrap();
        let error = TreeError::Alignment(AlignmentError::ExtentMismatch { expected: 1, actual: 0 });
        assert_eq!(tree.insert_path(parent, &["b"], output), Err(error));

        assert_eq!(tree, original);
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
