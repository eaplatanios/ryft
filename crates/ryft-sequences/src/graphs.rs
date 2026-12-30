//! Represent sequences that branch and join again as a graph, and turn it into a tree for a model.
//!
//! A [`Graph`] is a directed acyclic graph. Each path from one of its roots to a leaf is a sequence, such as one way in
//! which a conversation could have gone. In contrast to a [`Tree`], several branches can lead to the same node, so the
//! graph also stores what sequences share after they differ.
//!
//! An element of a sequence can only have one position and one history when a model processes it. A node that several
//! paths lead to has more than one. [`Graph::unfold`] therefore copies it once for each path, and [`Tree::layout`]
//! places the resulting tree in a single sequence. If the elements of a node also depend on the nodes before it,
//! process each of the [`Graph::paths`] as a whole and add the output with [`Tree::insert_path`] instead.
//!
//! # Example
//!
//! In the following conversation, an instruction can precede the answer, which is the same in both cases:
//!
//! ```text
//!            ┌──▶ instruction ──┐          unfold                 ┌──▶ instruction ──▶ answer
//! question ──┤                  ▼           ───▶       question ──┤
//!            └──────────────▶ answer                              └──▶ answer
//! ```
//!
//! ```rust
//! # use ryft_sequences::Graph;
//! let mut graph = Graph::new();
//! let question = graph.insert(&[], "question")?;
//! let instruction = graph.insert(&[question], "instruction")?;
//! let answer = graph.insert(&[instruction, question], "answer")?;
//! assert_eq!(graph.node(answer).unwrap().parents(), [instruction, question]);
//!
//! // The tree has two copies of the answer. Each node also has the identifier of its original in the graph.
//! let tree = graph.unfold();
//! let layout = tree.layout(None, |_| 1);
//! let values = layout.nodes().iter().map(|(_, (_, value))| **value);
//! assert_eq!(values.collect::<Vec<_>>(), ["question", "instruction", "answer", "answer"]);
//! assert_eq!(layout.positions(), [0, 1, 2, 1]);
//! # Ok::<(), ryft_sequences::GraphError>(())
//! ```

use std::collections::HashSet;

use thiserror::Error;

use crate::trees::Tree;

/// Error returned when creating or changing a [`Graph`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum GraphError {
    #[error("the node {node} does not exist in a graph with {node_count} nodes")]
    UnknownNode { node: usize, node_count: usize },

    #[error("there are {edge_list_count} lists of edges for {node_count} nodes")]
    EdgeListCountMismatch { edge_list_count: usize, node_count: usize },

    #[error("the edges form a cycle")]
    Cycle,
}

/// Identifier of a node in the [`Graph`] that returned it. Identifiers are ordered by when their nodes were added.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GraphNodeId(usize);

impl GraphNodeId {
    /// Returns the index of the node in the order in which the nodes were added. This is also the index of the node in
    /// the lists that [`Graph::from_edges`] receives.
    #[inline]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Node of a [`Graph`].
#[derive(Clone, Debug, PartialEq)]
pub struct GraphNode<N> {
    /// Value of the application.
    value: N,

    /// Nodes that this one continues, in the order in which the edges were added.
    parents: Vec<GraphNodeId>,

    /// Nodes that continue this one, in the order in which the edges were added.
    children: Vec<GraphNodeId>,
}

impl<N> GraphNode<N> {
    /// Returns the value of this node.
    #[inline]
    pub fn value(&self) -> &N {
        &self.value
    }

    /// Returns the nodes that this one continues, in the order in which the edges were added.
    #[inline]
    pub fn parents(&self) -> &[GraphNodeId] {
        &self.parents
    }

    /// Returns the nodes that continue this one, in the order in which the edges were added.
    #[inline]
    pub fn children(&self) -> &[GraphNodeId] {
        &self.children
    }
}

/// Directed acyclic graph with a value in each node. Refer to the [module documentation](crate::graphs) for an example.
///
/// Nodes with equal values stay separate, because they can have different parents. There can also be several edges
/// between the same two nodes, and each of them counts as a path of its own.
///
/// Identifiers are only valid for the graph that returned them. A graph cannot detect an identifier of another graph
/// if it has as many nodes itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph<N> {
    /// Nodes in the order in which they were added. The value of a [`GraphNodeId`] is an index into this vector.
    nodes: Vec<GraphNode<N>>,
}

impl<N> Graph<N> {
    /// Creates an empty [`Graph`].
    #[inline]
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Creates a [`Graph`] with the provided `values`. `children[i]` has the indices of the nodes that continue the one
    /// with `values[i]`. Use this function for a graph that is stored as lists, because its nodes can be in any order.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::EdgeListCountMismatch`] if the lists have different lengths, [`GraphError::UnknownNode`]
    /// if an index is out of bounds, and [`GraphError::Cycle`] if a node leads back to itself.
    pub fn from_edges(values: Vec<N>, children: &[Vec<usize>]) -> Result<Self, GraphError> {
        let node_count = values.len();
        if children.len() != node_count {
            return Err(GraphError::EdgeListCountMismatch { edge_list_count: children.len(), node_count });
        }

        let nodes = values.into_iter().map(|value| GraphNode { value, parents: Vec::new(), children: Vec::new() });
        let mut graph = Self { nodes: nodes.collect() };
        for (parent, children) in children.iter().enumerate() {
            for &child in children {
                graph.check(GraphNodeId(child))?;
                graph.add_edge(GraphNodeId(parent), GraphNodeId(child));
            }
        }

        // Visit each node after all of its parents. This never reaches the nodes of a cycle.
        let mut parent_counts = graph.nodes.iter().map(|node| node.parents.len()).collect::<Vec<_>>();
        let mut pending = graph.roots().collect::<Vec<_>>();
        let mut visited_count = 0;
        while let Some(id) = pending.pop() {
            visited_count += 1;
            for child in &graph.nodes[id.0].children {
                parent_counts[child.0] -= 1;
                if parent_counts[child.0] == 0 {
                    pending.push(*child);
                }
            }
        }

        if visited_count == node_count { Ok(graph) } else { Err(GraphError::Cycle) }
    }

    /// Returns the nodes with their identifiers, in the order in which they were added.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = (GraphNodeId, &GraphNode<N>)> {
        self.nodes.iter().enumerate().map(|(index, node)| (GraphNodeId(index), node))
    }

    /// Returns the node `id`, or [`None`] if this graph does not have it.
    #[inline]
    pub fn node(&self, id: GraphNodeId) -> Option<&GraphNode<N>> {
        self.nodes.get(id.0)
    }

    /// Returns the nodes without parents, in the order in which they were added.
    #[inline]
    pub fn roots(&self) -> impl Iterator<Item = GraphNodeId> {
        self.nodes().filter(|(_, node)| node.parents.is_empty()).map(|(id, _)| id)
    }

    /// Adds a node that continues each of the `parents`, or a root if there are none. It becomes the last child of its
    /// parents.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownNode`] and leaves this graph unchanged if it does not have one of the `parents`.
    pub fn insert(&mut self, parents: &[GraphNodeId], value: N) -> Result<GraphNodeId, GraphError> {
        parents.iter().try_for_each(|parent| self.check(*parent))?;
        let id = GraphNodeId(self.nodes.len());
        self.nodes.push(GraphNode { value, parents: Vec::new(), children: Vec::new() });
        parents.iter().for_each(|parent| self.add_edge(*parent, id));
        Ok(id)
    }

    /// Adds an edge, after which `child` also continues `parent`. It becomes the last child of `parent`. This function
    /// may visit all descendants of `child`, so prefer [`Self::insert`] if you know the parents of a new node.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownNode`] if this graph does not have one of the nodes, and [`GraphError::Cycle`]
    /// if `child` already leads to `parent` or is the same node. This graph stays unchanged in both cases.
    pub fn connect(&mut self, parent: GraphNodeId, child: GraphNodeId) -> Result<(), GraphError> {
        self.check(parent)?;
        self.check(child)?;
        if self.descendants([child]).contains(&parent) {
            return Err(GraphError::Cycle);
        }
        self.add_edge(parent, child);
        Ok(())
    }

    /// Removes all edges from `parent` to `child` and returns whether there were any. The nodes stay in this graph,
    /// so `child` becomes a root if it has no other parents.
    pub fn disconnect(&mut self, parent: GraphNodeId, child: GraphNodeId) -> bool {
        if self.node(parent).is_none_or(|node| !node.children.contains(&child)) {
            return false;
        }
        self.nodes[parent.0].children.retain(|id| *id != child);
        self.nodes[child.0].parents.retain(|id| *id != parent);
        true
    }

    /// Moves the nodes of `other` into this graph, without connecting them to the existing ones. Returns their new
    /// identifiers in the order in which `other` had them. Existing identifiers of this graph stay valid.
    pub fn merge(&mut self, other: Self) -> Vec<GraphNodeId> {
        let offset = self.nodes.len();
        let shift = |ids: Vec<GraphNodeId>| ids.into_iter().map(|id| GraphNodeId(id.0 + offset)).collect();
        self.nodes.extend(other.nodes.into_iter().map(|GraphNode { value, parents, children }| GraphNode {
            value,
            parents: shift(parents),
            children: shift(children),
        }));
        (offset..self.nodes.len()).map(GraphNodeId).collect()
    }

    /// Replaces each value with the result of `function`. The nodes keep their identifiers and edges.
    pub fn map<M, F: FnMut(GraphNodeId, N) -> M>(self, mut function: F) -> Graph<M> {
        let nodes = self.nodes.into_iter().enumerate().map(|(index, GraphNode { value, parents, children })| {
            GraphNode { value: function(GraphNodeId(index), value), parents, children }
        });
        Graph { nodes: nodes.collect() }
    }

    /// Removes the nodes for which `predicate` returns `false`, along with **everything that only they lead to**.
    ///
    /// A node stays if a path from one of the roots of this graph leads to it without a removed node. The children of
    /// a removed node therefore never become roots, which would give them a history that lacks its start:
    ///
    /// ```text
    ///      ┌──▶ b ──▶ c                          a ──▶ d
    /// a ───┤    │            without `b`  ───▶
    ///      └──▶ d ◀┘                             `c` is gone too, because only `b` leads to it.
    /// ```
    ///
    /// The nodes that stay keep their order but get **new identifiers**. The function calls `predicate` at most once
    /// for each node, and not at all for those that it removes because of others.
    pub fn filter<F: FnMut(GraphNodeId, &N) -> bool>(self, mut predicate: F) -> Self {
        let mut visited = vec![false; self.nodes.len()];
        let mut kept = vec![false; self.nodes.len()];
        let mut pending = self.roots().collect::<Vec<_>>();
        while let Some(id) = pending.pop() {
            let node = &self.nodes[id.0];
            if !visited[id.0] {
                visited[id.0] = true;
                kept[id.0] = predicate(id, &node.value);
                if kept[id.0] {
                    pending.extend(&node.children);
                }
            }
        }

        let mut kept_count = 0;
        let new_ids = kept.into_iter().map(|kept| {
            kept.then(|| {
                kept_count += 1;
                GraphNodeId(kept_count - 1)
            })
        });
        let new_ids = new_ids.collect::<Vec<_>>();

        let update = |ids: Vec<GraphNodeId>| ids.into_iter().filter_map(|id| new_ids[id.0]).collect();

        let nodes = self.nodes.into_iter().zip(&new_ids).filter(|(_, id)| id.is_some());
        let nodes = nodes.map(|(GraphNode { value, parents, children }, _)| GraphNode {
            value,
            parents: update(parents),
            children: update(children),
        });

        Self { nodes: nodes.collect() }
    }

    /// Returns all nodes that one of the `starts` leads to, including the `starts` themselves. Skips those that this
    /// graph does not have.
    #[inline]
    pub fn descendants<I: IntoIterator<Item = GraphNodeId>>(&self, starts: I) -> HashSet<GraphNodeId> {
        self.reachable(starts, |node| &node.children)
    }

    /// Returns all nodes that lead to one of the `ends`, including the `ends` themselves. Skips those that this graph
    /// does not have.
    #[inline]
    pub fn ancestors<I: IntoIterator<Item = GraphNodeId>>(&self, ends: I) -> HashSet<GraphNodeId> {
        self.reachable(ends, |node| &node.parents)
    }

    /// Returns a path from a root to the node `id`, which is its last element, or [`None`] if this graph does not have
    /// the node. If a node on the path has several parents, the path goes through the one that was added first.
    pub fn path_to(&self, id: GraphNodeId) -> Option<Vec<GraphNodeId>> {
        let mut path = vec![id];
        let mut node = self.node(id)?;
        while let Some(parent) = node.parents.iter().min() {
            path.push(*parent);
            node = &self.nodes[parent.0];
        }
        path.reverse();
        Some(path)
    }

    /// Returns every path from a root to a node without children, in depth-first order. The iterator finds one path at
    /// a time. As for [`Self::unfold`], their number can grow exponentially with the size of this graph.
    pub fn paths(&self) -> impl Iterator<Item = Vec<GraphNodeId>> {
        // `path` has the current nodes and `pending` has the remaining children of each of them.
        let mut roots = self.roots();
        let mut path = Vec::new();
        let mut pending = Vec::new();
        std::iter::from_fn(move || {
            loop {
                let next = match pending.last_mut() {
                    None => Some(roots.next()?),
                    Some(children) => Iterator::next(children),
                };

                let Some(id) = next else {
                    path.pop();
                    pending.pop();
                    continue;
                };

                path.push(id);
                let children = &self.nodes[id.0].children;
                if children.is_empty() {
                    let result = path.clone();
                    path.pop();
                    return Some(result);
                }

                pending.push(children.iter().copied());
            }
        })
    }

    /// Returns a tree with the same paths as this graph. Each node of the tree has the identifier and the value of its
    /// original in this graph. The copies of a node share the identifier. The nodes are in depth-first order.
    ///
    /// The tree has one copy of a node for each path that leads to it. **Its size can therefore grow exponentially**
    /// with the number of times that branches join again. This graph has `3 * n + 1` nodes for `n` such joins, and its
    /// tree has `2^n` copies of the last node:
    ///
    /// ```text
    ///    ┌──▶ b ──┐    ┌──▶ e ──┐
    /// a ─┤        ├▶ d ┤        ├▶ g  ...
    ///    └──▶ c ──┘    └──▶ f ──┘
    /// ```
    ///
    /// There is no limit on the size, so remove the branches that you do not need with [`Self::filter`] first.
    /// To collapse chains of nodes into one, call [`Tree::collapse_chains`] on the result.
    pub fn unfold(&self) -> Tree<(GraphNodeId, &N)> {
        let mut tree = Tree::new();
        let mut pending = self.roots().map(|root| (root, None)).collect::<Vec<_>>();
        pending.reverse();
        while let Some((id, parent)) = pending.pop() {
            let GraphNode { value, children, .. } = &self.nodes[id.0];
            let copy = tree.append(parent, (id, value));
            pending.extend(children.iter().rev().map(|child| (*child, Some(copy))));
        }

        tree
    }

    /// Returns an error if this graph does not have the node `id`.
    fn check(&self, id: GraphNodeId) -> Result<(), GraphError> {
        let node_count = self.nodes.len();
        if id.0 < node_count { Ok(()) } else { Err(GraphError::UnknownNode { node: id.0, node_count }) }
    }

    /// Adds an edge between two nodes of this graph without checking for cycles.
    fn add_edge(&mut self, parent: GraphNodeId, child: GraphNodeId) {
        self.nodes[parent.0].children.push(child);
        self.nodes[child.0].parents.push(parent);
    }

    /// Returns `starts` and all nodes that following `neighbors` from them leads to.
    fn reachable<I: IntoIterator<Item = GraphNodeId>, F: Fn(&GraphNode<N>) -> &[GraphNodeId]>(
        &self,
        starts: I,
        neighbors: F,
    ) -> HashSet<GraphNodeId> {
        let mut reachable = HashSet::new();
        let mut pending = starts.into_iter().collect::<Vec<_>>();
        while let Some(id) = pending.pop() {
            if let Some(node) = self.node(id)
                && reachable.insert(id)
            {
                pending.extend(neighbors(node));
            }
        }
        reachable
    }
}

impl<N> Default for Graph<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<N> From<Tree<N>> for Graph<N> {
    /// Creates a graph with the nodes and edges of `tree`, in the order in which the tree received the nodes.
    /// Use this to change the edges of an unfolded graph.
    fn from(tree: Tree<N>) -> Self {
        let (values, children): (Vec<_>, Vec<_>) = tree.into_parts().unzip();
        let nodes = values.into_iter().map(|value| GraphNode { value, parents: Vec::new(), children: Vec::new() });
        let mut graph = Self { nodes: nodes.collect() };
        for (parent, children) in children.into_iter().enumerate() {
            children.into_iter().for_each(|child| graph.add_edge(GraphNodeId(parent), GraphNodeId(child)));
        }
        graph
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns a graph with the roots `a` and `f`, in which two branches join at `d`. The identifiers follow the
    /// alphabet.
    ///
    /// ```text
    ///    ┌──▶ b ──┐
    /// a ─┤        ├▶ d ──▶ e
    ///    └──▶ c ──┘
    ///
    /// f
    /// ```
    fn example_graph() -> Graph<char> {
        let children = [vec![1, 2], vec![3], vec![3], vec![4], vec![], vec![]];
        Graph::from_edges("abcdef".chars().collect(), &children).unwrap()
    }

    /// Returns the values of the nodes `ids` in their order.
    fn values<I: IntoIterator<Item = GraphNodeId>>(graph: &Graph<char>, ids: I) -> String {
        ids.into_iter().map(|id| *graph.node(id).unwrap().value()).collect()
    }

    /// Returns the values of the nodes on each path.
    fn paths(graph: &Graph<char>) -> Vec<String> {
        graph.paths().map(|path| values(graph, path)).collect()
    }

    /// Returns the values of `ids` in alphabetical order.
    fn sorted(graph: &Graph<char>, ids: HashSet<GraphNodeId>) -> String {
        let mut ids = ids.into_iter().collect::<Vec<_>>();
        ids.sort();
        values(graph, ids)
    }

    #[test]
    fn test_graph_error() {
        for (error, message) in [
            (GraphError::UnknownNode { node: 3, node_count: 2 }, "the node 3 does not exist in a graph with 2 nodes"),
            (
                GraphError::EdgeListCountMismatch { edge_list_count: 1, node_count: 2 },
                "there are 1 lists of edges for 2 nodes",
            ),
            (GraphError::Cycle, "the edges form a cycle"),
        ] {
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn test_graph_node_id_index() {
        let indices = example_graph().nodes().map(|(id, _)| id.index()).collect::<Vec<_>>();
        assert_eq!(indices, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_graph_new() {
        let graph = Graph::<char>::new();
        assert_eq!(graph.nodes().len(), 0);
        assert_eq!(graph.roots().count(), 0);
        assert_eq!(graph.paths().count(), 0);
        assert!(graph.unfold().roots().is_empty());
        assert_eq!(graph, Graph::default());
    }

    #[test]
    fn test_graph_from_edges() {
        let mut graph = Graph::new();
        let a = graph.insert(&[], 'a').unwrap();
        let b = graph.insert(&[a], 'b').unwrap();
        let c = graph.insert(&[a], 'c').unwrap();
        let d = graph.insert(&[b, c], 'd').unwrap();
        graph.insert(&[d], 'e').unwrap();
        graph.insert(&[], 'f').unwrap();
        assert_eq!(example_graph(), graph);

        // A child can come before its parent.
        let graph = Graph::from_edges(vec!['b', 'a'], &[vec![], vec![0]]).unwrap();
        assert_eq!(paths(&graph), ["ab"]);
    }

    #[test]
    fn test_graph_from_edges_errors() {
        for (children, error) in [
            (vec![vec![]], GraphError::EdgeListCountMismatch { edge_list_count: 1, node_count: 3 }),
            (vec![vec![1], vec![3], vec![]], GraphError::UnknownNode { node: 3, node_count: 3 }),
            (vec![vec![0], vec![], vec![]], GraphError::Cycle),
            (vec![vec![1], vec![2], vec![1]], GraphError::Cycle),
        ] {
            assert_eq!(Graph::from_edges(vec!['a', 'b', 'c'], &children), Err(error));
        }
    }

    #[test]
    fn test_graph_node() {
        let graph = example_graph();
        let node = graph.node(GraphNodeId(3)).unwrap();
        assert_eq!(*node.value(), 'd');
        assert_eq!(node.parents(), [GraphNodeId(1), GraphNodeId(2)]);
        assert_eq!(node.children(), [GraphNodeId(4)]);
        assert_eq!(graph.node(GraphNodeId(6)), None);
    }

    #[test]
    fn test_graph_roots() {
        let graph = example_graph();
        assert_eq!(values(&graph, graph.roots()), "af");
    }

    #[test]
    fn test_graph_insert() {
        // Equal values stay separate, and each edge to the same parent is a path of its own.
        let mut graph = Graph::new();
        let a = graph.insert(&[], 'a').unwrap();
        let first = graph.insert(&[a], 'b').unwrap();
        let second = graph.insert(&[a, a], 'b').unwrap();
        assert_ne!(first, second);
        assert_eq!(graph.node(a).unwrap().children(), [first, second, second]);
        assert_eq!(paths(&graph), ["ab", "ab", "ab"]);

        // An error does not leave a part of the node behind.
        let expected = graph.clone();
        let error = GraphError::UnknownNode { node: 7, node_count: 3 };
        assert_eq!(graph.insert(&[a, GraphNodeId(7)], 'c'), Err(error));
        assert_eq!(graph, expected);
    }

    #[test]
    fn test_graph_connect() {
        let mut graph = example_graph();
        graph.connect(GraphNodeId(5), GraphNodeId(3)).unwrap();
        assert_eq!(paths(&graph), ["abde", "acde", "fde"]);

        let expected = graph.clone();
        assert_eq!(graph.connect(GraphNodeId(4), GraphNodeId(5)), Err(GraphError::Cycle));
        assert_eq!(graph.connect(GraphNodeId(0), GraphNodeId(0)), Err(GraphError::Cycle));
        let error = GraphError::UnknownNode { node: 6, node_count: 6 };
        assert_eq!(graph.connect(GraphNodeId(6), GraphNodeId(0)), Err(error.clone()));
        assert_eq!(graph.connect(GraphNodeId(0), GraphNodeId(6)), Err(error));
        assert_eq!(graph, expected);
    }

    #[test]
    fn test_graph_disconnect() {
        let mut graph = example_graph();
        assert!(graph.disconnect(GraphNodeId(1), GraphNodeId(3)));
        assert_eq!(paths(&graph), ["ab", "acde", "f"]);
        assert!(graph.disconnect(GraphNodeId(2), GraphNodeId(3)));
        assert_eq!(paths(&graph), ["ab", "ac", "de", "f"]);

        assert!(!graph.disconnect(GraphNodeId(2), GraphNodeId(3)));
        assert!(!graph.disconnect(GraphNodeId(6), GraphNodeId(3)));
    }

    #[test]
    fn test_graph_merge() {
        let mut graph = Graph::from_edges(vec!['x', 'y'], &[vec![1], vec![]]).unwrap();
        let ids = graph.merge(example_graph());
        assert_eq!(values(&graph, ids), "abcdef");
        assert_eq!(values(&graph, graph.roots()), "xaf");
        assert_eq!(paths(&graph), ["xy", "abde", "acde", "f"]);
        assert_eq!(graph.node(GraphNodeId(5)).unwrap().parents(), [GraphNodeId(3), GraphNodeId(4)]);
    }

    #[test]
    fn test_graph_map() {
        let graph = example_graph().map(|id, value| format!("{value}{}", id.index()));
        assert_eq!(
            graph.nodes().map(|(_, node)| node.value().as_str()).collect::<Vec<_>>(),
            ["a0", "b1", "c2", "d3", "e4", "f5"]
        );
        assert_eq!(graph.map(|_, value| value.chars().next().unwrap()), example_graph());
    }

    #[test]
    fn test_graph_filter() {
        // The node `d` stays, because `c` also leads to it. Its remaining parent has a new identifier.
        let graph = example_graph().filter(|_, value| *value != 'b');
        assert_eq!(paths(&graph), ["acde", "f"]);
        assert_eq!(graph.node(GraphNodeId(2)).unwrap().parents(), [GraphNodeId(1)]);

        // Nothing else leads to `d` and `e`, so they do not become roots.
        let graph = example_graph().filter(|_, value| !['b', 'c'].contains(value));
        assert_eq!(paths(&graph), ["a", "f"]);

        // Removing a root removes everything after it, without calling the predicate for the rest.
        let mut visited = Vec::new();
        let graph = example_graph().filter(|id, value| {
            visited.push(id.index());
            *value != 'a'
        });
        assert_eq!(paths(&graph), ["f"]);
        visited.sort();
        assert_eq!(visited, [0, 5]);
    }

    #[test]
    fn test_graph_descendants() {
        let graph = example_graph();
        assert_eq!(sorted(&graph, graph.descendants([GraphNodeId(1)])), "bde");
        assert_eq!(sorted(&graph, graph.descendants([GraphNodeId(4), GraphNodeId(5), GraphNodeId(6)])), "ef");
    }

    #[test]
    fn test_graph_ancestors() {
        let graph = example_graph();
        assert_eq!(sorted(&graph, graph.ancestors([GraphNodeId(3)])), "abcd");
        assert_eq!(sorted(&graph, graph.ancestors([GraphNodeId(1), GraphNodeId(5), GraphNodeId(6)])), "abf");
    }

    #[test]
    fn test_graph_path_to() {
        let graph = example_graph();
        assert_eq!(values(&graph, graph.path_to(GraphNodeId(4)).unwrap()), "abde");
        assert_eq!(values(&graph, graph.path_to(GraphNodeId(5)).unwrap()), "f");
        assert_eq!(graph.path_to(GraphNodeId(6)), None);

        // The order in which the nodes were added decides, and not the one of the edges.
        let mut graph = Graph::new();
        let a = graph.insert(&[], 'a').unwrap();
        let b = graph.insert(&[], 'b').unwrap();
        let c = graph.insert(&[b, a], 'c').unwrap();
        assert_eq!(graph.path_to(c), Some(vec![a, c]));
    }

    #[test]
    fn test_graph_paths() {
        assert_eq!(paths(&example_graph()), ["abde", "acde", "f"]);
    }

    #[test]
    fn test_graph_paths_lazily() {
        // Each step has two edges to the next one, so there are far too many paths to find all of them.
        let step_count = 100;
        let children = (1..step_count).map(|next| vec![next; 2]).chain([vec![]]).collect::<Vec<_>>();
        let graph = Graph::from_edges(vec!['a'; step_count], &children).unwrap();
        assert!(graph.paths().take(3).all(|path| path.len() == step_count));
    }

    #[test]
    fn test_graph_unfold() {
        // Both copies of `d` have the same identifier.
        let graph = example_graph();
        let tree = graph.unfold();
        let layout = tree.layout(None, |_| 1);
        let nodes = layout.nodes().iter().map(|(_, (id, value))| (id.index(), **value)).collect::<Vec<_>>();
        assert_eq!(nodes, [(0, 'a'), (1, 'b'), (3, 'd'), (4, 'e'), (2, 'c'), (3, 'd'), (4, 'e'), (5, 'f')]);
        assert_eq!(layout.predecessors(), [None, Some(0), Some(1), Some(2), Some(0), Some(4), Some(5), None]);

        // Copies with the same parent also stay separate.
        let graph = Graph::from_edges(vec!['a', 'b'], &[vec![1, 1], vec![]]).unwrap();
        let tree = graph.unfold();
        assert_eq!(tree.node(tree.roots()[0]).unwrap().children().len(), 2);
    }

    #[test]
    fn test_graph_from_tree() {
        let graph = example_graph();
        let tree = Graph::from(graph.unfold()).map(|_, (_, value)| *value);
        assert_eq!(paths(&tree), paths(&graph));
        assert_eq!(values(&tree, tree.nodes().map(|(id, _)| id)), "abdecdef");
        assert!(tree.nodes().all(|(_, node)| node.parents().len() <= 1));
    }
}
