//! Attach typed labels to the elements of a sequence, or to the boundaries between them, and find the labels of the
//! corresponding elements after the sequence was transformed.
//!
//! [`Annotations`] keeps its labels apart from the sequence, so a caller can label borrowed text or tokens without
//! copying them, and several collections can label the same sequence. A non-empty range is a _span_ that labels the
//! elements in it. An empty range `p..p` is a _point_ that labels the boundary before the element at position `p`,
//! or the end of the sequence. Entries can nest, overlap, coincide or leave gaps.
//!
//! Use [`AnnotatedText`] to label a text while you write it, instead of computing the ranges yourself.
//!
//! # Example
//!
//! The text `football` consists of 8 bytes. In the following example, one label covers the word, two cover its halves
//! and one marks a point. In the diagrams, numbers mark the boundaries:
//!
//! ```rust
//! # use ryft_sequences::{Alignment, AlignmentBuilder, Annotations, Bytes, Projection, Tokens};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! //              0 1 2 3 4 5 6 7 8
//! // Bytes:       |f|o|o|t|b|a|l|l|
//! // Spans:       |     word      |
//! //              |prefix |suffix |
//! // Point:               ^ omitted action
//! let labels = [(0..8, "word"), (0..4, "prefix"), (4..4, "omitted action"), (4..8, "suffix")];
//! let annotations = Annotations::<Bytes, _>::new(8, labels)?;
//!
//! // Two spans contain the `b`, which is the element at position 4. The point is at the boundary before it.
//! assert_eq!(annotations.spans_at(4)?.map(|(_, label)| *label).collect::<Vec<_>>(), ["word", "suffix"]);
//! assert_eq!(annotations.points_at(4)?.map(|(_, label)| *label).collect::<Vec<_>>(), ["omitted action"]);
//!
//! // A tokenizer merges the 8 bytes into a single token. Vertical lines connect boundaries that correspond exactly.
//! //
//! //              0 1 2 3 4 5 6 7 8
//! // Bytes:       |f|o|o|t|b|a|l|l|
//! //              |               |
//! // Tokens:      |   football    |
//! //              0               1
//! let mut builder = AlignmentBuilder::new();
//! builder.add_shared(0..8, 0..1);
//! builder.add_boundary(0, 0);
//! builder.add_boundary(8, 1);
//! let alignment: Alignment<Bytes, Tokens> = builder.build(8, 1)?;
//!
//! // All three spans overlap the token, so each of them labels it.
//! //
//! // Tokens:      |   football    |
//! // Spans:       |     word      |
//! //              |    prefix     |
//! //              |    suffix     |
//! let overlapping = annotations.project(&alignment, Projection::Overlapping)?;
//! assert_eq!(overlapping.indexed().spans_at(0)?.count(), 3);
//!
//! // Only the word contains all bytes of the token.
//! //
//! // Tokens:      |   football    |
//! // Spans:       |     word      |
//! let contained = annotations.project(&alignment, Projection::Contained)?;
//! assert_eq!(contained.indexed().spans_at(0)?.map(|(_, (_, label))| *label).collect::<Vec<_>>(), ["word"]);
//!
//! // The point at the boundary 4 is inside the token, so it has no position in the output.
//! assert_eq!(overlapping.groups()[2], (&(4..4, "omitted action"), vec![]));
//! # Ok(())
//! # }
//! ```

use std::iter::successors;
use std::marker::PhantomData;
use std::ops::Range;
use std::slice::from_ref;

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::{Alignment, Bytes, Projection};

/// Error produced when constructing, querying or projecting [`Annotations`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum AnnotationError {
    #[error("range `{range:?}` is invalid for a sequence of extent {extent}")]
    InvalidRange { range: Range<usize>, extent: usize },

    #[error("position {position} is out of bounds for a sequence of extent {extent}")]
    InvalidPosition { position: usize, extent: usize },

    #[error("boundary {boundary} is out of bounds for a sequence of extent {extent}")]
    InvalidBoundary { boundary: usize, extent: usize },

    #[error("expected an alignment with source extent {expected} but got {actual}")]
    ExtentMismatch { expected: usize, actual: usize },
}

/// Labels of type `A` on spans and points of a sequence. `Unit` says what the positions of the sequence count
/// (e.g., [`Bytes`]).
///
/// Each entry pairs a range of positions with its label. The collection orders its entries by start, then by end and
/// then by insertion, and every query returns them in that order with their original ranges. Queries take time
/// logarithmic in the number of entries for each result, even if long spans enclose many short ones.
///
/// If `Unit` is your own type, derive [`Clone`], [`Debug`] and [`PartialEq`] for it to use them for the annotations.
///
/// The annotations can be serialized if their labels can, without requirements on `Unit`. The serialized form does not
/// record the unit. Deserialization checks the ranges like [`Self::new`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Annotations<Unit, A> {
    /// Number of elements in the annotated sequence.
    extent: usize,

    /// Spans and points with their labels.
    entries: IntervalIndex<A>,

    /// [`PhantomData`] marker tying this collection to the unit of the annotated sequence.
    #[serde(skip)]
    marker: PhantomData<fn() -> Unit>,
}

impl<Unit, A> Annotations<Unit, A> {
    /// Creates [`Annotations`] from `entries` in any order for a sequence of `extent` elements.
    ///
    /// # Errors
    ///
    /// Returns [`AnnotationError::InvalidRange`] if a range starts after its end or ends after `extent`.
    pub fn new<I: IntoIterator<Item = (Range<usize>, A)>>(extent: usize, entries: I) -> Result<Self, AnnotationError> {
        let entries = entries.into_iter().collect::<Vec<_>>();
        for (range, _) in &entries {
            validate_range(range, extent)?;
        }
        Ok(Self { extent, entries: IntervalIndex::new(entries), marker: PhantomData })
    }

    /// Returns the number of elements in the annotated sequence.
    #[inline]
    pub fn extent(&self) -> usize {
        self.extent
    }

    /// Returns all spans and points with their labels.
    #[inline]
    pub fn entries(&self) -> &[(Range<usize>, A)] {
        self.entries.entries()
    }

    /// Returns the spans that contain the element at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`AnnotationError::InvalidPosition`] if the sequence has no such element.
    pub fn spans_at(&self, position: usize) -> Result<impl Iterator<Item = &(Range<usize>, A)>, AnnotationError> {
        if position >= self.extent {
            return Err(AnnotationError::InvalidPosition { position, extent: self.extent });
        }
        Ok(self.entries.overlapping(position..position + 1))
    }

    /// Returns the spans that share at least one element with `range`. An empty range shares none.
    ///
    /// # Errors
    ///
    /// Returns [`AnnotationError::InvalidRange`] if `range` starts after its end or ends after the sequence.
    pub fn overlapping(
        &self,
        range: Range<usize>,
    ) -> Result<impl Iterator<Item = &(Range<usize>, A)>, AnnotationError> {
        validate_range(&range, self.extent)?;
        Ok(self.entries.overlapping(range))
    }

    /// Returns the points at `boundary`, which can be the end of the sequence.
    ///
    /// # Errors
    ///
    /// Returns [`AnnotationError::InvalidBoundary`] if `boundary` is after the end of the sequence.
    pub fn points_at(&self, boundary: usize) -> Result<impl Iterator<Item = &(Range<usize>, A)>, AnnotationError> {
        if boundary > self.extent {
            return Err(AnnotationError::InvalidBoundary { boundary, extent: self.extent });
        }

        // The order of the entries puts equal points next to each other and before the spans with the same start.
        let entries = self.entries();
        let start = entries.partition_point(|(range, _)| (range.start, range.end) < (boundary, boundary));
        Ok(entries[start..].iter().take_while(move |(range, _)| *range == (boundary..boundary)))
    }

    /// Projects each entry on its own to the output of `alignment`.
    ///
    /// `projection` decides which elements of the output belong to a span, as in [`Alignment::targets`]. A point only
    /// projects to the boundaries that correspond to it exactly, as in [`Alignment::target_boundaries`]. An entry can
    /// therefore have several ranges in the output or none at all.
    ///
    /// # Errors
    ///
    /// Returns [`AnnotationError::ExtentMismatch`] if the input of `alignment` has another extent than this sequence.
    pub fn project<Target>(
        &self,
        alignment: &Alignment<Unit, Target>,
        projection: Projection,
    ) -> Result<ProjectedAnnotations<'_, Target, A>, AnnotationError> {
        if alignment.source_extent() != self.extent {
            return Err(AnnotationError::ExtentMismatch { expected: self.extent, actual: alignment.source_extent() });
        }

        // The entries are in bounds for the alignment because both have the same extent.
        let groups = self.entries().iter().map(|entry| {
            let range = &entry.0;
            let ranges = if range.is_empty() {
                let boundaries = alignment.target_boundaries(range.start).unwrap();
                boundaries.into_iter().map(|boundary| boundary..boundary).collect()
            } else {
                alignment.targets(from_ref(range), projection).unwrap()
            };
            (entry, ranges)
        });

        Ok(ProjectedAnnotations { extent: alignment.target_extent(), groups: groups.collect(), marker: PhantomData })
    }
}

impl<'de, Unit, A: Deserialize<'de>> Deserialize<'de> for Annotations<Unit, A> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Annotations")]
        struct Fields<A> {
            extent: usize,
            entries: Vec<(Range<usize>, A)>,
        }

        let Fields { extent, entries } = Fields::deserialize(deserializer)?;
        Self::new(extent, entries).map_err(serde::de::Error::custom)
    }
}

/// Result of [`Annotations::project`], which pairs each original entry with its ranges in the transformed sequence.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProjectedAnnotations<'o, Unit, A> {
    /// Number of elements in the transformed sequence.
    extent: usize,

    /// Original entries in their order, each with its ranges in the transformed sequence.
    groups: Vec<(&'o (Range<usize>, A), Vec<Range<usize>>)>,

    /// [`PhantomData`] marker tying the ranges to the unit of the transformed sequence.
    #[serde(skip)]
    marker: PhantomData<fn() -> Unit>,
}

impl<'o, Unit, A> ProjectedAnnotations<'o, Unit, A> {
    /// Returns the number of elements in the transformed sequence.
    #[inline]
    pub fn extent(&self) -> usize {
        self.extent
    }

    /// Returns one group per original entry, in the order of the entries. A group pairs the entry with its ranges in
    /// the transformed sequence. The ranges of a span are sorted and disjoint, and those of a point are sorted points.
    /// An entry without a counterpart in the transformed sequence has no ranges.
    #[inline]
    pub fn groups(&self) -> &[(&'o (Range<usize>, A), Vec<Range<usize>>)] {
        &self.groups
    }

    /// Returns the projected ranges as [`Annotations`] of the transformed sequence. Each range is labeled with a
    /// reference to its original entry, which distinguishes entries with equal ranges and labels.
    pub fn indexed(&self) -> Annotations<Unit, &'o (Range<usize>, A)> {
        let entries = self.groups.iter().flat_map(|(entry, ranges)| ranges.iter().map(|range| (range.clone(), *entry)));
        Annotations { extent: self.extent, entries: IntervalIndex::new(entries.collect()), marker: PhantomData }
    }
}

/// Identifier of an annotation in the [`AnnotatedText`] that returned it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AnnotationId(usize);

/// Text that a renderer writes from start to end, with labels of type `A` on parts of it.
///
/// [`Self::annotate`] starts an annotation at the current end of the text. After writing the text that belongs to it,
/// call [`Self::extend`] to move its end to the new end of the text. Annotations can nest, and none of them ever starts
/// or ends inside a character. An annotation that is never extended stays empty and marks a point, such as the place of
/// an action that the text leaves out.
///
/// To start from existing text, convert a [`str`] or a [`String`], which gives a text without annotations. Use a
/// [`SplitEncoder`](crate::SplitEncoder) to encode the text such that no token crosses the start or the end of the
/// annotations that you select.
///
/// # Example
///
/// In the following example, a turn contains a reply and a call that the text leaves out:
///
/// ```rust
/// # use ryft_sequences::AnnotatedText;
/// //                0 1 2 3 4 5 6 7
/// // Text:          |b|o|t|:|h|i|.|
/// // Turn:          |             |
/// // Reply:                 |   |
/// // Omitted call:              ^
/// let mut text = AnnotatedText::new();
/// let turn = text.annotate("turn");
/// text.push_str("bot:");
///
/// let reply = text.annotate("reply");
/// text.push_str("hi");
/// text.extend(reply);
/// text.annotate("omitted call");
///
/// // The turn also covers the period, which comes after everything else in it.
/// text.push_str(".");
/// text.extend(turn);
///
/// assert_eq!(text.text(), "bot:hi.");
/// assert_eq!(text.annotations().entries(), [(0..7, &"turn"), (4..6, &"reply"), (6..6, &"omitted call")]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AnnotatedText<A> {
    /// Text written so far.
    text: String,

    /// Annotations with the ranges of bytes that they cover, in the order in which they were added. The value of an
    /// [`AnnotationId`] is an index into this vector.
    annotations: Vec<(Range<usize>, A)>,
}

impl<A> AnnotatedText<A> {
    /// Creates an empty [`AnnotatedText`].
    #[inline]
    pub fn new() -> Self {
        Self::from(String::new())
    }

    /// Returns the text without its annotations.
    #[inline]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the annotations of the bytes of the text. Each call sorts them, so keep the result to query it
    /// repeatedly.
    pub fn annotations(&self) -> Annotations<Bytes, &A> {
        let entries = self.annotations.iter().map(|(range, annotation)| (range.clone(), annotation));
        Annotations { extent: self.text.len(), entries: IntervalIndex::new(entries.collect()), marker: PhantomData }
    }

    /// Adds `text` at the end. This does not change any annotation.
    #[inline]
    pub fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Adds `other` at the end, along with its annotations. The identifiers that `other` returned are not valid for
    /// this text, so extend the annotations of `other` before this call.
    pub fn append(&mut self, other: Self) {
        let offset = self.text.len();
        self.text.push_str(&other.text);
        let annotations = other.annotations.into_iter();
        self.annotations
            .extend(annotations.map(|(range, annotation)| (range.start + offset..range.end + offset, annotation)));
    }

    /// Starts an annotation at the current end of the text. It stays empty until [`Self::extend`] moves its end.
    pub fn annotate(&mut self, annotation: A) -> AnnotationId {
        let id = AnnotationId(self.annotations.len());
        self.annotations.push((self.text.len()..self.text.len(), annotation));
        id
    }

    /// Moves the end of the annotation `id` to the current end of the text. A later call can extend the same annotation
    /// again, which then also covers everything that was written in between.
    ///
    /// # Panics
    ///
    /// Panics if this text has no annotation `id`. This only happens if the identifier comes from another text. This
    /// function cannot detect such an identifier if this text has as many annotations itself, so only pass identifiers
    /// that this text returned.
    #[inline]
    pub fn extend(&mut self, id: AnnotationId) {
        self.annotations[id.0].0.end = self.text.len();
    }
}

impl<A> Default for AnnotatedText<A> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<A> From<&str> for AnnotatedText<A> {
    #[inline]
    fn from(text: &str) -> Self {
        Self::from(text.to_string())
    }
}

impl<A> From<String> for AnnotatedText<A> {
    #[inline]
    fn from(text: String) -> Self {
        Self { text, annotations: Vec::new() }
    }
}

/// Values on ranges of positions, ordered by start, end and insertion, with an index for overlap queries.
///
/// The entries form a balanced binary tree. The middle entry of a slice is the root of its tree, and the entries before
/// and after it form the two subtrees. Storing the largest end in every subtree lets a query skip all subtrees that end
/// too early, while still finding a long range that starts far before the query.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub(crate) struct IntervalIndex<T> {
    /// Ranges with their values.
    entries: Vec<(Range<usize>, T)>,

    /// Largest end of the non-empty ranges in the subtree of each entry, or zero if there are none.
    #[serde(skip)]
    maximum_ends: Vec<usize>,
}

impl<T> IntervalIndex<T> {
    /// Creates an [`IntervalIndex`] over `entries`. Sorting takes linear time if they are already in order.
    pub(crate) fn new(mut entries: Vec<(Range<usize>, T)>) -> Self {
        entries.sort_by_key(|(range, _)| (range.start, range.end));
        let mut maximum_ends = vec![0; entries.len()];
        Self::fill_maximum_ends(&entries, &mut maximum_ends);
        Self { entries, maximum_ends }
    }

    /// Returns all entries in order.
    #[inline]
    pub(crate) fn entries(&self) -> &[(Range<usize>, T)] {
        &self.entries
    }

    /// Returns the entries that share at least one position with `range`, in order.
    pub(crate) fn overlapping(&self, range: Range<usize>) -> impl Iterator<Item = &(Range<usize>, T)> {
        let find = move |first: usize| {
            // Neighboring entries often overlap the same range, so try the next entry before searching the tree.
            let next = self.entries.get(first).filter(|(next, _)| !next.is_empty() && next.end > range.start);
            next.map(|_| first)
                .or_else(|| self.find(0..self.entries.len(), first, range.start))
                .filter(|index| !range.is_empty() && self.entries[*index].0.start < range.end)
        };

        successors(find(0), move |index| find(index + 1)).map(|index| &self.entries[index])
    }

    /// Returns the first index at or after `first` in the subtree over `indices` whose non-empty range ends after
    /// `position`.
    fn find(&self, indices: Range<usize>, first: usize, position: usize) -> Option<usize> {
        if indices.is_empty() || indices.end <= first {
            return None;
        }

        let middle = indices.start + indices.len() / 2;
        if self.maximum_ends[middle] <= position {
            return None;
        }

        let range = &self.entries[middle].0;
        let matches = middle >= first && !range.is_empty() && range.end > position;
        self.find(indices.start..middle, first, position)
            .or_else(|| matches.then_some(middle))
            .or_else(|| self.find(middle + 1..indices.end, first, position))
    }

    /// Fills `maximum_ends` for the tree over `entries` and returns the largest end in it.
    fn fill_maximum_ends(entries: &[(Range<usize>, T)], maximum_ends: &mut [usize]) -> usize {
        if entries.is_empty() {
            return 0;
        }

        let middle = entries.len() / 2;
        let range = &entries[middle].0;
        let before = Self::fill_maximum_ends(&entries[..middle], &mut maximum_ends[..middle]);
        let after = Self::fill_maximum_ends(&entries[middle + 1..], &mut maximum_ends[middle + 1..]);
        maximum_ends[middle] = if range.is_empty() { 0 } else { range.end }.max(before).max(after);

        maximum_ends[middle]
    }
}

/// Checks that `range` belongs to a sequence of `extent` elements.
fn validate_range(range: &Range<usize>, extent: usize) -> Result<(), AnnotationError> {
    if range.start > range.end || range.end > extent {
        return Err(AnnotationError::InvalidRange { range: range.clone(), extent });
    }
    Ok(())
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::{from_value, json, to_value};

    use crate::{AlignmentBuilder, Tokens};

    use super::*;

    /// Returns labels on the 8 bytes of `football`, some of which share a range.
    fn annotations() -> Annotations<Bytes, &'static str> {
        let entries = [
            (4..8, "suffix"),
            (4..4, "first point"),
            (0..8, "word"),
            (0..4, "prefix"),
            (8..8, "end"),
            (4..4, "second point"),
            (0..8, "noun"),
        ];
        Annotations::new(8, entries).unwrap()
    }

    /// Compares every query in a sequence of `extent` elements with a scan over all entries.
    fn assert_matches_scan(extent: usize, ranges: Vec<Range<usize>>) {
        let index = IntervalIndex::new(ranges.into_iter().enumerate().map(|(id, range)| (range, id)).collect());
        for start in 0..=extent {
            for end in start..=extent {
                let expected = index.entries().iter().filter(|(range, _)| range.start.max(start) < range.end.min(end));
                assert_eq!(index.overlapping(start..end).collect::<Vec<_>>(), expected.collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn test_annotation_error() {
        let error = AnnotationError::InvalidRange { range: 3..9, extent: 8 };
        assert_eq!(error.to_string(), "range `3..9` is invalid for a sequence of extent 8");
        let error = AnnotationError::InvalidPosition { position: 8, extent: 8 };
        assert_eq!(error.to_string(), "position 8 is out of bounds for a sequence of extent 8");
        let error = AnnotationError::InvalidBoundary { boundary: 9, extent: 8 };
        assert_eq!(error.to_string(), "boundary 9 is out of bounds for a sequence of extent 8");
        let error = AnnotationError::ExtentMismatch { expected: 8, actual: 7 };
        assert_eq!(error.to_string(), "expected an alignment with source extent 8 but got 7");
    }

    #[test]
    fn test_annotations_new() {
        // Entries with equal ranges keep their insertion order.
        let annotations = annotations();
        assert_eq!(
            annotations.entries(),
            &[
                (0..4, "prefix"),
                (0..8, "word"),
                (0..8, "noun"),
                (4..4, "first point"),
                (4..4, "second point"),
                (4..8, "suffix"),
                (8..8, "end"),
            ],
        );

        // An empty sequence still has one boundary.
        let annotations = Annotations::<Bytes, _>::new(0, [(0..0, "point")]).unwrap();
        assert_eq!(annotations.entries(), &[(0..0, "point")]);
    }

    #[test]
    fn test_annotations_new_errors() {
        for range in [Range { start: 4, end: 3 }, 0..9, 9..9, usize::MAX..usize::MAX] {
            assert_eq!(
                Annotations::<Bytes, _>::new(8, [(0..8, "word"), (range.clone(), "invalid")]),
                Err(AnnotationError::InvalidRange { range, extent: 8 }),
            );
        }
    }

    #[test]
    fn test_annotations_extent() {
        assert_eq!(annotations().extent(), 8);
    }

    #[test]
    fn test_annotations_entries() {
        let annotations = Annotations::<Bytes, _>::new(4, [(2..4, "span"), (0..0, "point")]).unwrap();
        assert_eq!(annotations.entries(), &[(0..0, "point"), (2..4, "span")]);
    }

    #[test]
    fn test_annotations_spans_at() {
        let annotations = annotations();
        assert_eq!(
            annotations.spans_at(3).unwrap().collect::<Vec<_>>(),
            vec![&(0..4, "prefix"), &(0..8, "word"), &(0..8, "noun")],
        );
        assert_eq!(
            annotations.spans_at(4).unwrap().collect::<Vec<_>>(),
            vec![&(0..8, "word"), &(0..8, "noun"), &(4..8, "suffix")],
        );
        assert_eq!(
            annotations.spans_at(8).map(Iterator::count),
            Err(AnnotationError::InvalidPosition { position: 8, extent: 8 }),
        );
    }

    #[test]
    fn test_annotations_overlapping() {
        let annotations = annotations();
        assert_eq!(
            annotations.overlapping(3..5).unwrap().collect::<Vec<_>>(),
            vec![&(0..4, "prefix"), &(0..8, "word"), &(0..8, "noun"), &(4..8, "suffix")],
        );

        // Spans that only touch the query share no element with it, and neither does any span with an empty query.
        assert_eq!(
            annotations.overlapping(0..4).unwrap().collect::<Vec<_>>(),
            vec![&(0..4, "prefix"), &(0..8, "word"), &(0..8, "noun")],
        );
        assert_eq!(annotations.overlapping(4..4).unwrap().count(), 0);

        for range in [Range { start: 4, end: 3 }, 8..9] {
            assert_eq!(
                annotations.overlapping(range.clone()).map(Iterator::count),
                Err(AnnotationError::InvalidRange { range, extent: 8 }),
            );
        }
    }

    #[test]
    fn test_annotations_points_at() {
        let annotations = annotations();
        assert_eq!(annotations.points_at(0).unwrap().count(), 0);
        assert_eq!(
            annotations.points_at(4).unwrap().collect::<Vec<_>>(),
            vec![&(4..4, "first point"), &(4..4, "second point")],
        );
        assert_eq!(annotations.points_at(8).unwrap().collect::<Vec<_>>(), vec![&(8..8, "end")]);
        assert_eq!(
            annotations.points_at(9).map(Iterator::count),
            Err(AnnotationError::InvalidBoundary { boundary: 9, extent: 8 }),
        );
    }

    #[test]
    fn test_annotations_project() {
        // This label does not implement `Clone`.
        #[derive(Debug, PartialEq)]
        struct Label(usize);

        // The first two inputs share an output, the third appears twice, and the last does not appear at all.
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..2, 0..1);
        builder.add_consecutive(2, 1..2);
        builder.add_generated(2..3);
        builder.add_consecutive(2, 3..4);
        builder.add_generated(4..5);
        let alignment: Alignment<Bytes, Tokens> = builder.build(4, 5).unwrap();
        let ranges = [0..1, 0..2, 2..2, 2..3, 3..4, 4..4];
        let labels = ranges.into_iter().enumerate().map(|(index, range)| (range, Label(index)));
        let annotations = Annotations::new(4, labels).unwrap();
        let entries = annotations.entries();

        // Entries without a counterpart in the output keep an empty group.
        let projected = annotations.project(&alignment, Projection::Overlapping).unwrap();
        assert_eq!(
            projected.groups(),
            &[
                (&entries[0], vec![0..1]),
                (&entries[1], vec![0..1]),
                (&entries[2], vec![1..1, 3..3]),
                (&entries[3], vec![1..2, 3..4]),
                (&entries[4], vec![]),
                (&entries[5], vec![]),
            ],
        );

        // This projection drops the first span, which only covers a part of an output. The points stay the same.
        let projected = annotations.project(&alignment, Projection::Contained).unwrap();
        assert_eq!(
            projected.groups(),
            &[
                (&entries[0], vec![]),
                (&entries[1], vec![0..1]),
                (&entries[2], vec![1..1, 3..3]),
                (&entries[3], vec![1..2, 3..4]),
                (&entries[4], vec![]),
                (&entries[5], vec![]),
            ],
        );
    }

    #[test]
    fn test_annotations_project_errors() {
        assert_eq!(
            annotations().project(&Alignment::identity(7), Projection::Overlapping),
            Err(AnnotationError::ExtentMismatch { expected: 8, actual: 7 }),
        );
    }

    #[test]
    fn test_annotations_serialization() {
        let annotations = Annotations::<Bytes, _>::new(4, [(2..4, "span".to_string()), (4..4, "end".to_string())]);
        let annotations = annotations.unwrap();
        let serialized = json!({
            "extent": 4,
            "entries": [[{"start": 2, "end": 4}, "span"], [{"start": 4, "end": 4}, "end"]],
        });
        assert_eq!(to_value(&annotations).unwrap(), serialized);
        assert_eq!(from_value::<Annotations<Bytes, String>>(serialized).unwrap(), annotations);

        // Deserialization sorts the entries and rejects invalid ranges.
        let unordered = json!({"extent": 4, "entries": [[{"start": 2, "end": 4}, 1], [{"start": 0, "end": 1}, 0]]});
        let annotations = from_value::<Annotations<Bytes, usize>>(unordered).unwrap();
        assert_eq!(annotations, Annotations::new(4, [(0..1, 0), (2..4, 1)]).unwrap());
        let invalid = json!({"extent": 4, "entries": [[{"start": 2, "end": 5}, 0]]});
        assert_eq!(
            from_value::<Annotations<Bytes, usize>>(invalid).unwrap_err().to_string(),
            "range `2..5` is invalid for a sequence of extent 4",
        );
    }

    #[test]
    fn test_projected_annotations_serialization() {
        let annotations = Annotations::new(2, [(1..2, "span")]).unwrap();
        let projected = annotations.project(&Alignment::<Bytes, Bytes>::identity(2), Projection::Overlapping).unwrap();
        assert_eq!(
            to_value(&projected).unwrap(),
            json!({"extent": 2, "groups": [[[{"start": 1, "end": 2}, "span"], [{"start": 1, "end": 2}]]]}),
        );
    }

    #[test]
    fn test_projected_annotations_extent() {
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..8, 0..1);
        let alignment: Alignment<Bytes, Tokens> = builder.build(8, 1).unwrap();
        assert_eq!(annotations().project(&alignment, Projection::Overlapping).unwrap().extent(), 1);
    }

    #[test]
    fn test_projected_annotations_groups() {
        let annotations = Annotations::new(2, [(1..2, "span"), (0..0, "point")]).unwrap();
        let projected = annotations.project(&Alignment::<Bytes, Bytes>::identity(2), Projection::Overlapping).unwrap();
        assert_eq!(projected.groups(), &[(&(0..0, "point"), vec![0..0]), (&(1..2, "span"), vec![1..2])]);
    }

    #[test]
    fn test_projected_annotations_indexed() {
        // Swapping the halves of the text splits the word and changes the order of the entries. The boundary 4 becomes
        // both the start and the end of the output.
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(4, 0..4);
        builder.add_consecutive(0, 4..8);
        let alignment: Alignment<Bytes, Bytes> = builder.build(8, 8).unwrap();
        let annotations = Annotations::new(8, [(0..4, "half"), (2..6, "middle"), (4..4, "point"), (4..8, "half")]);
        let annotations = annotations.unwrap();
        let entries = annotations.entries();
        let indexed = annotations.project(&alignment, Projection::Contained).unwrap().indexed();
        assert_eq!(
            indexed.entries(),
            &[
                (0..0, &entries[2]),
                (0..2, &entries[1]),
                (0..4, &entries[3]),
                (4..8, &entries[0]),
                (6..8, &entries[1]),
                (8..8, &entries[2]),
            ],
        );

        // Queries on the output agree with a scan over the projected entries.
        for position in 0..indexed.extent() {
            let expected = indexed.entries().iter().filter(|(range, _)| range.contains(&position));
            assert_eq!(indexed.spans_at(position).unwrap().collect::<Vec<_>>(), expected.collect::<Vec<_>>());
        }
        for boundary in 0..=indexed.extent() {
            let expected = indexed.entries().iter().filter(|(range, _)| *range == (boundary..boundary));
            assert_eq!(indexed.points_at(boundary).unwrap().collect::<Vec<_>>(), expected.collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_annotated_text_new() {
        let text = AnnotatedText::<&str>::new();
        assert_eq!(text.text(), "");
        assert_eq!(text.annotations(), Annotations::new(0, []).unwrap());
        assert_eq!(text, AnnotatedText::default());
    }

    #[test]
    fn test_annotated_text_text() {
        let mut text = AnnotatedText::from("foot");
        text.annotate("point");
        assert_eq!(text.text(), "foot");
    }

    #[test]
    fn test_annotated_text_annotations() {
        // The annotations are in the order of their ranges, and not in the order in which the text received them.
        let mut text = AnnotatedText::new();
        let word = text.annotate("word");
        let prefix = text.annotate("prefix");
        text.push_str("foot");
        text.extend(prefix);
        text.annotate("middle");
        text.push_str("ball");
        text.extend(word);
        let expected = [(0..4, &"prefix"), (0..8, &"word"), (4..4, &"middle")];
        assert_eq!(text.annotations(), Annotations::new(8, expected).unwrap());
    }

    #[test]
    fn test_annotated_text_push_str() {
        let mut text = AnnotatedText::from("foot");
        text.annotate("point");
        text.push_str("ball");
        assert_eq!(text.text(), "football");
        assert_eq!(text.annotations().entries(), [(4..4, &"point")]);
    }

    #[test]
    fn test_annotated_text_append() {
        let mut other = AnnotatedText::new();
        let suffix = other.annotate("suffix");
        other.push_str("ball");
        other.extend(suffix);
        other.annotate("end");

        // The annotations of both texts stay separate, and the ones of this text can still grow.
        let mut text = AnnotatedText::new();
        let word = text.annotate("word");
        text.push_str("foot");
        text.append(other);
        text.extend(word);
        let start = text.annotate("start");
        text.push_str("!");
        text.extend(start);
        assert_eq!(text.text(), "football!");
        assert_eq!(
            text.annotations().entries(),
            [(0..8, &"word"), (4..8, &"suffix"), (8..8, &"end"), (8..9, &"start")],
        );
    }

    #[test]
    fn test_annotated_text_annotate() {
        // Annotations at the same place stay separate, even if they are equal.
        let mut text = AnnotatedText::from("é");
        assert_ne!(text.annotate("point"), text.annotate("point"));
        assert_eq!(text.annotations().entries(), [(2..2, &"point"), (2..2, &"point")]);
    }

    #[test]
    fn test_annotated_text_extend() {
        let mut text = AnnotatedText::new();
        let action = text.annotate("action");
        text.push_str("foot");
        text.extend(action);
        text.push_str("ball");
        assert_eq!(text.annotations().entries(), [(0..4, &"action")]);

        // The annotation also covers the text since the last call.
        text.push_str("!");
        text.extend(action);
        assert_eq!(text.annotations().entries(), [(0..9, &"action")]);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn test_annotated_text_extend_unknown_annotation() {
        let id = AnnotatedText::new().annotate("action");
        AnnotatedText::<&str>::new().extend(id);
    }

    #[test]
    fn test_annotated_text_from() {
        let text = AnnotatedText::<&str>::from("foot");
        assert_eq!(text, AnnotatedText { text: "foot".to_string(), annotations: Vec::new() });
        assert_eq!(text, AnnotatedText::from("foot".to_string()));
    }

    #[test]
    fn test_interval_index_overlapping() {
        // Use every set of spans and points in a sequence of three elements. Insert the last range first.
        let ranges = (0..=3).flat_map(|start| (start..=3).map(move |end| start..end)).collect::<Vec<_>>();
        for subset in 0..1usize << ranges.len() {
            let selected = (0..ranges.len()).rev().filter(|index| subset >> index & 1 == 1);
            assert_matches_scan(3, selected.map(|index| ranges[index].clone()).collect());
        }

        // Combine nested spans, repeated points and equal spans with a long gap between the short spans.
        let nested = (0..20).map(|depth| depth..40 - depth);
        let points = vec![10..10; 5].into_iter().chain(vec![40..40; 5]);
        let short = [0..1, 1..2, 37..38, 37..38, 39..40];
        assert_matches_scan(40, nested.chain(points).chain(short).collect());
    }
}
