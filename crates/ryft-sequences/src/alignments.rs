//! Relate the positions of a transformed sequence to the positions of the sequence that it was made from.
//!
//! An [`Alignment`] records the origins of each output position. An output position can come from one or more input
//! positions (e.g., a token that merges several bytes), it can be generated (e.g., text that a template adds), or it
//! can combine both. Input positions can be omitted, repeated and reordered. A transformation records these origins
//! with an [`AlignmentBuilder`] while it produces its output.
//!
//! [`Alignment::sources`] traces a selection of output positions back to the input, [`Alignment::targets`] finds the
//! output of a selection of input positions, and [`Alignment::then`] joins the alignments of two consecutive
//! transformations.
//!
//! # Boundaries
//!
//! The boundary `p` of a sequence precedes the element at position `p`, and the largest boundary is the end of the
//! sequence. The origins of the output elements do not say where an input boundary ends up. A token that merges the
//! bytes `0..8` contains the boundary 4, while the boundaries 0 and 8 correspond exactly to its start and its end.
//! An alignment therefore also records pairs of input and output boundaries that correspond exactly.
//! [`Alignment::target_boundaries`] and [`Alignment::source_boundaries`] only use these pairs and
//! never round a boundary to a nearby one.
//!
//! # Example
//!
//! Three messages contain `foot`, `ball` and `!`. A chat template adds a start token before them, and a tokenizer
//! merges the first two messages into one token. In the following diagram, numbers mark the boundaries, and the
//! element at position `p` is between the boundaries `p` and `p + 1`. Vertical lines connect boundaries that
//! correspond exactly.
//!
//! ```rust
//! # use ryft_sequences::{Alignment, AlignmentBuilder, AlignmentError, Projection, Tokens};
//! #
//! struct Messages;
//!
//! # fn main() -> Result<(), AlignmentError> {
//! //                         0      1      2   3
//! // Messages (input):       | foot | ball | ! |
//! //                         |             |   |
//! // Tokens (output):  | <s> |  football   | ! |
//! //                   0     1             2   3
//! let mut builder = AlignmentBuilder::new();
//!
//! // `<s>` does not come from any message.
//! builder.add_generated(0..1);
//!
//! // `football` comes from both `foot` and `ball`. Only its start needs to be recorded as an exact boundary,
//! // because its end is also the start of `!`.
//! builder.add_shared(0..2, 1..2);
//! builder.add_boundary(0, 1);
//!
//! // `!` is a copy of the last message, which also records the boundaries on both of its sides.
//! builder.add_consecutive(2, 2..3);
//!
//! let alignment: Alignment<Messages, Tokens> = builder.build(3, 3)?;
//!
//! // Trace each token back to its messages.
//! assert!(alignment.sources(&[0..1])?.is_empty()); // `<s>`      <- generated
//! assert!(alignment.has_generated_part(0)?);
//! assert_eq!(alignment.sources(&[1..2])?, [0..2]); // `football` <- `foot`, `ball`
//! assert_eq!(alignment.sources(&[2..3])?, [2..3]); // `!`        <- `!`
//!
//! // Find the tokens of `ball`. The message overlaps `football`, but it does not contain all of that token.
//! assert_eq!(alignment.targets(&[1..2], Projection::Overlapping)?, [1..2]);
//! assert!(alignment.targets(&[1..2], Projection::Contained)?.is_empty());
//!
//! // `foot` and `ball` together contain all of `football`.
//! assert_eq!(alignment.targets(&[0..2], Projection::Contained)?, [1..2]);
//!
//! // Follow the vertical lines. The boundary between `foot` and `ball` has none, because it is inside `football`.
//! assert_eq!(alignment.target_boundaries(0)?, [1]);
//! assert!(alignment.target_boundaries(1)?.is_empty());
//! assert_eq!(alignment.target_boundaries(2)?, [2]);
//! assert_eq!(alignment.target_boundaries(3)?, [3]);
//! # Ok(())
//! # }
//! ```

use std::marker::PhantomData;
use std::ops::Range;
use std::slice::from_ref;
use std::sync::OnceLock;

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::annotations::IntervalIndex;

/// Error produced when constructing, querying or composing [`Alignment`]s.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum AlignmentError {
    #[error("range `{range:?}` is invalid for a sequence of extent {extent}")]
    InvalidRange { range: Range<usize>, extent: usize },

    #[error("position {position} is out of bounds for a sequence of extent {extent}")]
    InvalidPosition { position: usize, extent: usize },

    #[error("boundary {boundary} is out of bounds for a sequence of extent {extent}")]
    InvalidBoundary { boundary: usize, extent: usize },

    #[error("the boundaries of {length} elements starting at position {start} overflow `usize`")]
    Overflow { start: usize, length: usize },

    #[error("output positions `{range:?}` have no origin")]
    MissingOrigin { range: Range<usize> },

    #[error("expected an alignment for a sequence of extent {expected} but got {actual}")]
    ExtentMismatch { expected: usize, actual: usize },
}

/// How [`Alignment::targets`] treats an output position that comes from several input positions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Projection {
    /// Select an output position if any of its input positions is in the selection.
    Overlapping,

    /// Select an output position if it has input positions, all of them are in the selection and no part of it was
    /// generated.
    Contained,
}

/// Builder for an [`Alignment`] that collects the origins and boundaries of an output sequence.
///
/// Call the `add_*` functions in any order. [`Self::build`] validates everything that they recorded. Several origins
/// can cover the same output position, which then comes from all of them.
///
/// # Example
///
/// The normalizer in the following example drops the spaces around `b` and appends a period. In the diagram, `_` is
/// a space, numbers mark the boundaries, and vertical lines connect boundaries that correspond exactly. The output
/// boundary 1 appears twice because both sides of the first space correspond to it:
///
/// ```rust
/// # use ryft_sequences::{Alignment, AlignmentBuilder, AlignmentError, Bytes};
/// # fn main() -> Result<(), AlignmentError> {
/// //           0   1   2   3   4
/// // Input:    | a | _ | b | _ |
/// //           |   |   |   |
/// // Output:   | a |   | b | . |
/// //           0   1   1   2   3
/// let (input, output) = ("a b ", "ab.");
/// let mut builder = AlignmentBuilder::new();
///
/// // `a` and `b` are copies, which also records the boundaries on both of their sides.
/// builder.add_consecutive(0, 0..1);
/// builder.add_consecutive(2, 1..2);
///
/// // `.` does not come from the input. The spaces have no output, so there is nothing to record for them.
/// builder.add_generated(2..3);
///
/// let alignment: Alignment<Bytes, Bytes> = builder.build(input.len(), output.len())?;
///
/// // Trace each output byte back to the input.
/// assert_eq!(alignment.sources(&[0..1])?, [0..1]); // `a` <- `a`
/// assert_eq!(alignment.sources(&[1..2])?, [2..3]); // `b` <- `b`
/// assert!(alignment.sources(&[2..3])?.is_empty()); // `.` <- generated
///
/// // Follow the vertical lines from both sides of the first space. The end of the input has no line, because the
/// // builder did not record where it belongs.
/// assert_eq!(alignment.target_boundaries(1)?, [1]);
/// assert_eq!(alignment.target_boundaries(2)?, [1]);
/// assert!(alignment.target_boundaries(4)?.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Default)]
pub struct AlignmentBuilder {
    /// Origins of ranges of output positions, in the order in which they were added.
    ///
    /// The example of the [`AlignmentBuilder`] documentation records the following origins:
    ///
    /// ```text
    /// (0..1, Consecutive(0))  // `a` <- `a`
    /// (1..2, Consecutive(2))  // `b` <- `b`
    /// (2..3, Generated)       // `.` <- generated
    /// ```
    origins: Vec<(Range<usize>, Origin)>,

    /// Exact correspondence between input and output boundaries, in the order in which it was added. The ranges contain
    /// output boundaries, and the origins refer to input boundaries.
    ///
    /// The example of the [`AlignmentBuilder`] documentation records the following boundaries, all of them in
    /// [`Self::add_consecutive`]:
    ///
    /// ```text
    /// (0..2, Consecutive(0))  // Input boundaries 0 and 1 <-> output boundaries 0 and 1
    /// (1..3, Consecutive(2))  // Input boundaries 2 and 3 <-> output boundaries 1 and 2
    /// ```
    ///
    /// Calling `builder.add_boundary(4, 3)` would add `(3..4, Consecutive(4))`, which connects the ends of both
    /// sequences.
    boundaries: Vec<(Range<usize>, Origin)>,
}

impl AlignmentBuilder {
    /// Creates an [`AlignmentBuilder`] without any origins.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that the output positions in `target` come from consecutive input positions starting at `source`, such
    /// as copied text. Each output position comes from one input position. The boundaries of the copied elements,
    /// including the outer ones, correspond to each other exactly.
    #[inline]
    pub fn add_consecutive(&mut self, source: usize, target: Range<usize>) {
        self.boundaries.push((target.start..target.end.saturating_add(1), Origin::Consecutive(source)));
        self.origins.push((target, Origin::Consecutive(source)));
    }

    /// Records that every output position in `target` comes from all input positions in `source`, such as a token that
    /// merges several bytes or the bytes that one message contributes to a text. This function records no boundaries.
    /// Call [`Self::add_boundary`] for each end of `source` that corresponds exactly to an end of `target`.
    #[inline]
    pub fn add_shared(&mut self, source: Range<usize>, target: Range<usize>) {
        self.origins.push((target, Origin::Shared(source)));
    }

    /// Records that the transformation generated the output positions in `target`. If another origin covers one of
    /// these positions, only a part of that output element was generated.
    #[inline]
    pub fn add_generated(&mut self, target: Range<usize>) {
        self.origins.push((target, Origin::Generated));
    }

    /// Records that the input boundary `source` corresponds exactly to the output boundary `target`.
    #[inline]
    pub fn add_boundary(&mut self, source: usize, target: usize) {
        self.boundaries.push((target..target.saturating_add(1), Origin::Consecutive(source)));
    }

    /// Records all origins and boundaries of `alignment`, whose input starts at the position `source_offset` and whose
    /// output starts at the position `target_offset`. Use this to join the alignments of parts that were processed
    /// separately. The builder does not check that all parts have the same units.
    ///
    /// # Example
    ///
    /// The following example encodes `foot` and `ball` separately, so that no token contains bytes of both:
    ///
    /// ```rust
    /// # use ryft_sequences::{Alignment, AlignmentBuilder, AlignmentError, Bytes, Tokens};
    /// # fn main() -> Result<(), AlignmentError> {
    /// //           0 1 2 3 4 5 6 7 8
    /// // Bytes:    |f|o|o|t|b|a|l|l|
    /// //           |       |       |
    /// // Tokens:   | foot  | ball  |
    /// //           0       1       2
    /// let mut builder = AlignmentBuilder::new();
    /// builder.add_shared(0..4, 0..1);
    /// builder.add_boundary(0, 0);
    /// builder.add_boundary(4, 1);
    ///
    /// // Both parts have four bytes and one token, so they have the same alignment.
    /// let part: Alignment<Bytes, Tokens> = builder.build(4, 1)?;
    /// let mut builder = AlignmentBuilder::new();
    /// builder.add_alignment(&part, 0, 0);
    /// builder.add_alignment(&part, 4, 1);
    /// let alignment: Alignment<Bytes, Tokens> = builder.build(8, 2)?;
    ///
    /// assert_eq!(alignment.sources(&[1..2])?, [4..8]);
    /// assert_eq!(alignment.target_boundaries(4)?, [1]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn add_alignment<Source, Target>(
        &mut self,
        alignment: &Alignment<Source, Target>,
        source_offset: usize,
        target_offset: usize,
    ) {
        // Positions that do not fit in a `usize` become `usize::MAX`, which `build` rejects for every extent.
        let shift =
            |range: &Range<usize>, offset: usize| range.start.saturating_add(offset)..range.end.saturating_add(offset);

        let shift_row = |(target, origin): &(Range<usize>, Origin)| {
            let origin = match origin {
                Origin::Consecutive(start) => Origin::Consecutive(start.saturating_add(source_offset)),
                Origin::Shared(source) => Origin::Shared(shift(source, source_offset)),
                Origin::Generated => Origin::Generated,
            };
            (shift(target, target_offset), origin)
        };

        self.origins.extend(alignment.origins.rows.entries().iter().map(shift_row));
        self.boundaries.extend(alignment.boundaries.rows.entries().iter().map(shift_row));
    }

    /// Builds the [`Alignment`] from a sequence of `source_extent` elements to a sequence of `target_extent` elements.
    ///
    /// The extents are explicit because the recorded origins do not determine them. Omitted input leaves no record, and
    /// a missing origin at the end of the output can only be detected if the length of the output is known.
    ///
    /// # Errors
    ///
    /// Returns one of the following errors:
    ///
    ///   - [`AlignmentError::InvalidRange`] if a range starts after its end or is out of bounds, or if the source of a
    ///     shared origin is empty.
    ///   - [`AlignmentError::InvalidBoundary`] if a boundary is out of bounds.
    ///   - [`AlignmentError::Overflow`] if the end of a consecutive origin or the number of boundaries of a sequence
    ///     does not fit in a `usize`.
    ///   - [`AlignmentError::MissingOrigin`] if no origin covers an output position.
    pub fn build<Source, Target>(
        self,
        source_extent: usize,
        target_extent: usize,
    ) -> Result<Alignment<Source, Target>, AlignmentError> {
        Alignment::new(source_extent, target_extent, self.origins, self.boundaries)
    }
}

/// Relation between the positions of an input sequence and the positions of the output made from it.
///
/// `Source` and `Target` are the units of the positions in the input and the output. A unit is a zero-sized type that
/// says what the positions count (e.g., [`Bytes`](crate::Bytes) or [`Tokens`](crate::Tokens)). Define your own type
/// for another kind of sequence, and derive [`Clone`] and [`Debug`] for it if you need them for the alignment. The
/// alignment stores copied runs as ranges, so its size depends on the number of recorded origins and boundaries instead
/// of the number of elements.
///
/// Create an alignment with an [`AlignmentBuilder`] or with [`Self::identity`]. An alignment can always be serialized,
/// without requirements on `Source` and `Target`. The serialized form does not record these units. Deserialization
/// makes the same checks as [`AlignmentBuilder::build`].
///
/// # Example
///
/// The tokenizer in the following example adds a start token and splits `the cat` into two more tokens. In the diagram,
/// `_` is a space, numbers mark the boundaries, and vertical lines connect boundaries that correspond exactly:
///
/// ```rust
/// # use ryft_sequences::{Alignment, AlignmentBuilder, AlignmentError, Bytes, Projection, Tokens};
/// # fn main() -> Result<(), AlignmentError> {
/// //                 0 1 2 3 4 5 6 7
/// // Bytes:          |t|h|e|_|c|a|t|
/// //                 |     |       |
/// // Tokens:   | <s> | the | _cat  |
/// //           0     1     2       3
/// let mut builder = AlignmentBuilder::new();
/// builder.add_generated(0..1);
/// builder.add_shared(0..3, 1..2);
/// builder.add_shared(3..7, 2..3);
/// builder.add_boundary(0, 1);
/// builder.add_boundary(3, 2);
/// builder.add_boundary(7, 3);
/// let alignment: Alignment<Bytes, Tokens> = builder.build(7, 3)?;
/// assert_eq!(alignment.source_extent(), 7);
/// assert_eq!(alignment.target_extent(), 3);
///
/// // The last token comes from the bytes of ` cat`, and the bytes of `cat` are a part of that token.
/// assert_eq!(alignment.sources(&[2..3])?, [3..7]);
/// assert_eq!(alignment.targets(&[4..7], Projection::Overlapping)?, [2..3]);
///
/// // The end of `the` is a token boundary, but the start of `cat` is inside the last token.
/// assert_eq!(alignment.target_boundaries(3)?, [2]);
/// assert!(alignment.target_boundaries(4)?.is_empty());
/// assert_eq!(alignment.source_boundaries(2)?, [3]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Serialize)]
pub struct Alignment<Source, Target> {
    /// Number of elements in the input. This is `7` in the example of the [`Alignment`] documentation.
    source_extent: usize,

    /// Number of elements in the output. This is `3` in the example of the [`Alignment`] documentation.
    target_extent: usize,

    /// Origins of the output positions. Every output position has at least one.
    ///
    /// This has the following rows in the example of the [`Alignment`] documentation:
    ///
    /// ```text
    /// (0..1, Generated)     // `<s>`  <- generated
    /// (1..2, Shared(0..3))  // `the`  <- `the`
    /// (2..3, Shared(3..7))  // ` cat` <- ` cat`
    /// ```
    origins: Relation,

    /// Exact correspondence between input and output boundaries. The positions of this relation are boundaries, so it
    /// has one more on each side than there are elements.
    ///
    /// This has the following rows in the example of the [`Alignment`] documentation. The ranges contain output
    /// boundaries, and the origins refer to input boundaries:
    ///
    /// ```text
    /// (1..2, Consecutive(0))  // Input boundary 0 <-> output boundary 1
    /// (2..3, Consecutive(3))  // Input boundary 3 <-> output boundary 2
    /// (3..4, Consecutive(7))  // Input boundary 7 <-> output boundary 3
    /// ```
    ///
    /// Output boundary 0 has no row, because it does not correspond to any input boundary.
    boundaries: Relation,

    /// [`PhantomData`] marker tying this alignment to the units of its input and output.
    #[serde(skip)]
    marker: PhantomData<fn() -> (Source, Target)>,
}

impl<Unit> Alignment<Unit, Unit> {
    /// Creates the [`Alignment`] of a sequence of `extent` elements with itself, such as the result of a normalizer
    /// that changes nothing.
    ///
    /// # Panics
    ///
    /// Panics if `extent` is [`usize::MAX`].
    pub fn identity(extent: usize) -> Self {
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(0, 0..extent);
        builder.build(extent, extent).expect("the extent of a sequence should be less than `usize::MAX`")
    }
}

impl<Source, Target> Alignment<Source, Target> {
    /// Creates an [`Alignment`] after checking that all rows are in bounds and that every output position has an
    /// origin. The rows in `boundaries` relate boundaries instead of elements.
    fn new(
        source_extent: usize,
        target_extent: usize,
        origins: Vec<(Range<usize>, Origin)>,
        boundaries: Vec<(Range<usize>, Origin)>,
    ) -> Result<Self, AlignmentError> {
        // A sequence has one more boundary than elements, and that number must also fit in a `usize`.
        for extent in [source_extent, target_extent] {
            if extent == usize::MAX {
                return Err(AlignmentError::Overflow { start: 0, length: extent });
            }
        }

        validate_rows(&origins, source_extent, target_extent)?;

        // Report the boundary itself if a row relates only one pair, instead of a range of boundaries.
        for (target, origin) in &boundaries {
            if let (0..=1, Origin::Consecutive(source)) = (target.len(), origin) {
                validate_boundary(*source, source_extent)?;
                validate_boundary(target.start, target_extent)?;
            }
        }

        validate_rows(&boundaries, source_extent + 1, target_extent + 1)?;

        let origins = Relation::new(origins);
        let mut covered = 0;
        for (target, _) in origins.rows.entries() {
            if target.start > covered {
                return Err(AlignmentError::MissingOrigin { range: covered..target.start });
            }
            covered = covered.max(target.end);
        }

        if covered < target_extent {
            return Err(AlignmentError::MissingOrigin { range: covered..target_extent });
        }

        Ok(Self { source_extent, target_extent, origins, boundaries: Relation::new(boundaries), marker: PhantomData })
    }

    /// Returns the number of elements in the input.
    #[inline]
    pub fn source_extent(&self) -> usize {
        self.source_extent
    }

    /// Returns the number of elements in the output.
    #[inline]
    pub fn target_extent(&self) -> usize {
        self.target_extent
    }

    /// Returns the input positions that the output positions in `ranges` come from, as sorted ranges with gaps between
    /// them. For example, `[1..3]` contains the input positions 1 and 2. The result is empty if the selected output was
    /// generated entirely. An empty range selects nothing. Use [`Self::source_boundaries`] to trace a boundary.
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::InvalidRange`] if a range starts after its end or ends after the output.
    pub fn sources(&self, ranges: &[Range<usize>]) -> Result<Vec<Range<usize>>, AlignmentError> {
        for range in ranges {
            validate_range(range, self.target_extent)?;
        }
        Ok(union(ranges.iter().flat_map(|range| self.origins.sources(range.clone()).0).collect()))
    }

    /// Returns the sorted input boundaries that correspond exactly to the output boundary `boundary`. The result is
    /// empty if the boundary falls inside generated output or if the transformation did not record where it comes from.
    /// It has several boundaries if the transformation dropped the input between them.
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::InvalidBoundary`] if `boundary` is after the end of the output.
    pub fn source_boundaries(&self, boundary: usize) -> Result<Vec<usize>, AlignmentError> {
        validate_boundary(boundary, self.target_extent)?;
        Ok(self.boundaries.sources(boundary..boundary + 1).0.into_iter().flatten().collect())
    }

    /// Returns whether the output element at `position` was generated, at least in part. Such an element can also have
    /// [`Self::sources`].
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::InvalidPosition`] if the output has no such element.
    pub fn has_generated_part(&self, position: usize) -> Result<bool, AlignmentError> {
        self.validate_target_position(position)?;
        Ok(self.origins.overlapping(position..position + 1).any(|(_, origin)| origin == Origin::Generated))
    }

    /// Returns the output positions that come from the input positions in `ranges`, as sorted ranges with gaps between
    /// them. The result is empty if the transformation omitted the selected input positions.
    ///
    /// The `ranges` form a single selection, which matters for [`Projection::Contained`]. If the input positions 0 and
    /// 1 share an output position, that projection returns the output position only if `ranges` covers both. An empty
    /// range selects nothing. Use [`Self::target_boundaries`] to follow a boundary.
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::InvalidRange`] if a range starts after its end or ends after the input.
    pub fn targets(
        &self,
        ranges: &[Range<usize>],
        projection: Projection,
    ) -> Result<Vec<Range<usize>>, AlignmentError> {
        for range in ranges {
            validate_range(range, self.source_extent)?;
        }
        let selection = union(ranges.to_vec());
        Ok(match projection {
            Projection::Overlapping => self.origins.project_overlapping(&selection),
            Projection::Contained => self.origins.project_contained(&selection),
        })
    }

    /// Returns the sorted output boundaries that correspond exactly to the input boundary `boundary`. The result is
    /// empty if the boundary falls inside an output element or if the transformation did not record where it belongs.
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::InvalidBoundary`] if `boundary` is after the end of the input.
    pub fn target_boundaries(&self, boundary: usize) -> Result<Vec<usize>, AlignmentError> {
        validate_boundary(boundary, self.source_extent)?;
        Ok(self
            .boundaries
            .project_overlapping(from_ref(&(boundary..boundary + 1)))
            .into_iter()
            .flatten()
            .collect())
    }

    /// Joins this [`Alignment`] with that of the `next` transformation, whose input is the output of this one.
    ///
    /// An output position of the result comes from the sources of all its intermediate positions, and it has a
    /// generated origin if either transformation generated a part of it. Two boundaries correspond exactly if they
    /// share an intermediate boundary that corresponds exactly to both.
    ///
    /// # Errors
    ///
    /// Returns [`AlignmentError::ExtentMismatch`] if the input of `next` has another extent than the output of this
    /// alignment. Equal extents do not prove that both alignments refer to the same intermediate sequence.
    pub fn then<Next>(&self, next: &Alignment<Target, Next>) -> Result<Alignment<Source, Next>, AlignmentError> {
        if next.source_extent != self.target_extent {
            return Err(AlignmentError::ExtentMismatch { expected: self.target_extent, actual: next.source_extent });
        }
        Ok(Alignment {
            source_extent: self.source_extent,
            target_extent: next.target_extent,
            origins: self.origins.then(&next.origins),
            boundaries: self.boundaries.then(&next.boundaries),
            marker: PhantomData,
        })
    }

    /// Checks that the output has an element at `position`.
    fn validate_target_position(&self, position: usize) -> Result<(), AlignmentError> {
        if position >= self.target_extent {
            return Err(AlignmentError::InvalidPosition { position, extent: self.target_extent });
        }
        Ok(())
    }
}

impl<'de, Source, Target> Deserialize<'de> for Alignment<Source, Target> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Alignment")]
        struct Fields {
            source_extent: usize,
            target_extent: usize,
            origins: Vec<(Range<usize>, Origin)>,
            boundaries: Vec<(Range<usize>, Origin)>,
        }

        let Fields { source_extent, target_extent, origins, boundaries } = Fields::deserialize(deserializer)?;
        Self::new(source_extent, target_extent, origins, boundaries).map_err(serde::de::Error::custom)
    }
}

/// Origin of a range of output positions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum Origin {
    /// The first output position comes from this input position, and each further one from the next input position.
    Consecutive(usize),

    /// Every output position comes from all input positions in this non-empty range.
    Shared(Range<usize>),

    /// The output positions do not come from the input.
    Generated,
}

impl Origin {
    /// Returns the input positions that `length` output positions with this origin come from, or [`None`] if the
    /// transformation generated them.
    fn sources(&self, length: usize) -> Option<Range<usize>> {
        match self {
            Self::Consecutive(start) => Some(*start..*start + length),
            Self::Shared(source) => Some(source.clone()),
            Self::Generated => None,
        }
    }

    /// Returns the first input position if `length` output positions with this origin come from consecutive input
    /// positions, one each. This includes a [`Self::Shared`] origin of one output position and one input position.
    fn consecutive_start(&self, length: usize) -> Option<usize> {
        match self {
            Self::Consecutive(start) => Some(*start),
            Self::Shared(source) if length == 1 && source.len() == 1 => Some(source.start),
            Self::Shared(_) | Self::Generated => None,
        }
    }
}

/// Many-to-many relation between input and output positions, stored as [`Origin`]s of ranges of output positions.
#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
struct Relation {
    /// Origins of non-empty ranges of output positions. The ranges can overlap and leave gaps.
    rows: IntervalIndex<Origin>,

    /// Index of each row by the input positions that it comes from, built when a projection first needs it.
    #[serde(skip)]
    rows_by_source: OnceLock<IntervalIndex<usize>>,
}

impl Relation {
    /// Creates a [`Relation`] from `rows` in any order. Combines rows that follow each other in the order of the output
    /// if one row has the same meaning for every position. A run therefore takes constant space even if many rows
    /// describe it, unless rows with other origins overlap it.
    fn new(mut rows: Vec<(Range<usize>, Origin)>) -> Self {
        rows.retain(|(target, _)| !target.is_empty());
        rows.sort_by_key(|(target, _)| (target.start, target.end));
        rows.dedup_by(|(target, origin), (last_target, last_origin)| {
            if target.start > last_target.end {
                return false;
            }

            // Two runs combine if the second one continues the first one or repeats a part of it. Rows with equal
            // shared or generated origins also combine, because every output position in them has that origin.
            let start = origin.consecutive_start(target.len());
            let last_start = last_origin.consecutive_start(last_target.len());
            match (last_start, start) {
                (Some(last_start), Some(start)) if last_start + (target.start - last_target.start) == start => {
                    *last_origin = Origin::Consecutive(last_start);
                }
                _ if origin == last_origin && !matches!(origin, Origin::Consecutive(_)) => {}
                _ => return false,
            }

            last_target.end = last_target.end.max(target.end);
            true
        });

        Self { rows: IntervalIndex::new(rows), rows_by_source: OnceLock::new() }
    }

    /// Joins this relation with the `next` one through their common positions.
    fn then(&self, next: &Self) -> Self {
        let mut rows = Vec::new();
        for (target, origin) in next.rows.entries() {
            match origin {
                Origin::Consecutive(start) => {
                    let intermediate = *start..*start + target.len();
                    rows.extend(
                        self.overlapping(intermediate)
                            .map(|(part, origin)| (translate(&part, *start, target.start), origin)),
                    );
                }
                Origin::Shared(intermediate) => {
                    let (sources, generated) = self.sources(intermediate.clone());
                    rows.extend(sources.into_iter().map(|source| (target.clone(), Origin::Shared(source))));
                    if generated {
                        rows.push((target.clone(), Origin::Generated));
                    }
                }
                Origin::Generated => rows.push((target.clone(), Origin::Generated)),
            }
        }

        Self::new(rows)
    }

    /// Returns the union of the input positions of all output positions in `range`, and whether any of them has a
    /// generated origin.
    fn sources(&self, range: Range<usize>) -> (Vec<Range<usize>>, bool) {
        let mut sources = Vec::new();
        let mut generated = false;
        for (target, origin) in self.overlapping(range) {
            match origin.sources(target.len()) {
                Some(source) => sources.push(source),
                None => generated = true,
            }
        }

        (union(sources), generated)
    }

    /// Returns the output positions that come from any position in `selection`.
    fn project_overlapping(&self, selection: &[Range<usize>]) -> Vec<Range<usize>> {
        let rows_by_source = self.rows_by_source.get_or_init(|| {
            let rows = self.rows.entries().iter().enumerate();
            let rows = rows.filter_map(|(index, (target, origin))| Some((origin.sources(target.len())?, index)));
            IntervalIndex::new(rows.collect())
        });

        let mut targets = Vec::new();
        for selected in selection {
            for (source, index) in rows_by_source.overlapping(selected.clone()) {
                let (target, origin) = &self.rows.entries()[*index];
                targets.push(match origin {
                    Origin::Consecutive(start) => {
                        let part = intersection(source, selected);
                        translate(&part, *start, target.start)
                    }
                    Origin::Shared(_) | Origin::Generated => target.clone(),
                });
            }
        }

        union(targets)
    }

    /// Returns the output positions that come only from positions in `selection`, which is sorted and disjoint.
    fn project_contained(&self, selection: &[Range<usize>]) -> Vec<Range<usize>> {
        let overlapping = self.project_overlapping(selection);
        let mut excluded = Vec::new();
        for candidate in &overlapping {
            for (target, origin) in self.overlapping(candidate.clone()) {
                let Some(source) = origin.sources(target.len()) else {
                    excluded.push(target);
                    continue;
                };

                let unselected = difference(&source, selection);
                match origin {
                    Origin::Consecutive(start) => {
                        excluded.extend(unselected.iter().map(|part| translate(part, start, target.start)))
                    }
                    Origin::Shared(_) | Origin::Generated => {
                        if !unselected.is_empty() {
                            excluded.push(target);
                        }
                    }
                }
            }
        }

        let excluded = union(excluded);
        overlapping.iter().flat_map(|candidate| difference(candidate, &excluded)).collect()
    }

    /// Returns the parts of the rows on the output positions in `range`.
    fn overlapping(&self, range: Range<usize>) -> impl Iterator<Item = (Range<usize>, Origin)> {
        self.rows.overlapping(range.clone()).map(move |(target, origin)| {
            let part = intersection(target, &range);
            let origin = match origin {
                Origin::Consecutive(start) => Origin::Consecutive(start + (part.start - target.start)),
                Origin::Shared(_) | Origin::Generated => origin.clone(),
            };
            (part, origin)
        })
    }
}

/// Checks that `range` belongs to a sequence of `extent` elements.
fn validate_range(range: &Range<usize>, extent: usize) -> Result<(), AlignmentError> {
    if range.start > range.end || range.end > extent {
        return Err(AlignmentError::InvalidRange { range: range.clone(), extent });
    }
    Ok(())
}

/// Checks that `rows` relate positions of sequences with the given extents and that shared origins are not empty.
fn validate_rows(
    rows: &[(Range<usize>, Origin)],
    source_extent: usize,
    target_extent: usize,
) -> Result<(), AlignmentError> {
    for (target, origin) in rows {
        validate_range(target, target_extent)?;
        match origin {
            Origin::Consecutive(start) => {
                let length = target.len();
                let end = start.checked_add(length).ok_or(AlignmentError::Overflow { start: *start, length })?;
                validate_range(&(*start..end), source_extent)?;
            }
            Origin::Shared(source) => {
                if source.is_empty() {
                    return Err(AlignmentError::InvalidRange { range: source.clone(), extent: source_extent });
                }
                validate_range(source, source_extent)?;
            }
            Origin::Generated => {}
        }
    }
    Ok(())
}

/// Checks that `boundary` belongs to a sequence of `extent` elements.
fn validate_boundary(boundary: usize, extent: usize) -> Result<(), AlignmentError> {
    if boundary > extent {
        return Err(AlignmentError::InvalidBoundary { boundary, extent });
    }
    Ok(())
}

/// Returns the positions that two overlapping ranges share.
fn intersection(left: &Range<usize>, right: &Range<usize>) -> Range<usize> {
    left.start.max(right.start)..left.end.min(right.end)
}

/// Moves `range` by the distance from the position `from` to the position `to`. The range must not start before `from`.
fn translate(range: &Range<usize>, from: usize, to: usize) -> Range<usize> {
    range.start - from + to..range.end - from + to
}

/// Returns the positions in any of `ranges` as the fewest possible ranges in increasing order.
fn union(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.retain(|range| !range.is_empty());
    ranges.sort_by_key(|range| range.start);
    ranges.dedup_by(|range, last| {
        let adjacent = range.start <= last.end;
        if adjacent {
            last.end = last.end.max(range.end);
        }
        adjacent
    });
    ranges
}

/// Returns the positions of `range` outside `ranges`, which must be a result of [`union`].
fn difference(range: &Range<usize>, ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let mut start = range.start;
    let first = ranges.partition_point(|other| other.end <= range.start);
    for other in ranges[first..].iter().take_while(|other| other.start < range.end) {
        if start < other.start {
            parts.push(start..other.start);
        }
        start = other.end;
    }

    if start < range.end {
        parts.push(start..range.end);
    }

    parts
}

#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeSet;

    use pretty_assertions::assert_eq;
    use serde_json::{from_value, json, to_value};

    use crate::Bytes;

    use super::*;

    /// Reference implementation of an [`Alignment`] that lists every contributor of every output position.
    pub(crate) struct Contributors {
        /// Number of elements in the input.
        source_extent: usize,

        /// Input positions of each output position, and whether a part of it was generated.
        origins: Vec<(BTreeSet<usize>, bool)>,

        /// Pairs of input and output boundaries that correspond exactly.
        boundaries: BTreeSet<(usize, usize)>,
    }

    impl Contributors {
        /// Lists the contributors that `builder` records for sequences with the given extents.
        pub(crate) fn new(builder: &AlignmentBuilder, source_extent: usize, target_extent: usize) -> Self {
            let mut origins = vec![(BTreeSet::new(), false); target_extent];
            let mut boundaries = BTreeSet::new();
            for (target, origin) in &builder.boundaries {
                if let Origin::Consecutive(start) = origin {
                    boundaries.extend(target.clone().enumerate().map(|(offset, target)| (start + offset, target)));
                }
            }

            for (target, origin) in &builder.origins {
                for (offset, position) in target.clone().enumerate() {
                    match origin {
                        Origin::Consecutive(start) => origins[position].0.extend([start + offset]),
                        Origin::Shared(source) => origins[position].0.extend(source.clone()),
                        Origin::Generated => origins[position].1 = true,
                    }
                }
            }

            Self { source_extent, origins, boundaries }
        }

        /// Joins the contributors of this transformation with those of the `next` one.
        pub(crate) fn then(&self, next: &Self) -> Self {
            let mut origins = Vec::new();
            for (intermediates, next_generated) in &next.origins {
                let mut sources = BTreeSet::new();
                let mut generated = *next_generated;
                for intermediate in intermediates {
                    sources.extend(&self.origins[*intermediate].0);
                    generated |= self.origins[*intermediate].1;
                }
                origins.push((sources, generated));
            }

            let mut boundaries = BTreeSet::new();
            for (source, intermediate) in &self.boundaries {
                for (next_intermediate, target) in &next.boundaries {
                    if intermediate == next_intermediate {
                        boundaries.insert((*source, *target));
                    }
                }
            }

            Self { source_extent: self.source_extent, origins, boundaries }
        }

        /// Checks every query of `alignment`, including those for all sets of input positions and output positions.
        pub(crate) fn assert_matches<Source, Target>(&self, alignment: &Alignment<Source, Target>) {
            assert_eq!(alignment.source_extent(), self.source_extent);
            assert_eq!(alignment.target_extent(), self.origins.len());
            for (position, (_, generated)) in self.origins.iter().enumerate() {
                assert_eq!(alignment.has_generated_part(position), Ok(*generated));
            }

            for subset in 0..1usize << self.origins.len() {
                let selected = (0..self.origins.len()).filter(|target| subset >> target & 1 == 1);
                let selection = selected.clone().rev().map(|target| target..target + 1).collect::<Vec<_>>();
                let sources = selected.flat_map(|target| &self.origins[target].0).copied().collect::<BTreeSet<_>>();
                assert_eq!(alignment.sources(&selection), Ok(maximal_ranges(sources.into_iter())));
            }

            for subset in 0..1usize << self.source_extent {
                let selected = (0..self.source_extent).filter(|source| subset >> source & 1 == 1);
                let selected = selected.collect::<BTreeSet<_>>();
                let selection = selected.iter().rev().map(|source| *source..source + 1).collect::<Vec<_>>();
                let overlapping =
                    (0..self.origins.len()).filter(|target| !self.origins[*target].0.is_disjoint(&selected));
                let contained = overlapping
                    .clone()
                    .filter(|target| !self.origins[*target].1 && self.origins[*target].0.is_subset(&selected));
                assert_eq!(alignment.targets(&selection, Projection::Overlapping), Ok(maximal_ranges(overlapping)));
                assert_eq!(alignment.targets(&selection, Projection::Contained), Ok(maximal_ranges(contained)));
            }

            for boundary in 0..=self.source_extent {
                let targets = self.boundaries.iter().filter(|(source, _)| *source == boundary);
                let targets = targets.map(|(_, target)| *target).collect::<Vec<_>>();
                assert_eq!(alignment.target_boundaries(boundary), Ok(targets));
            }

            for boundary in 0..=self.origins.len() {
                let sources = self.boundaries.iter().filter(|(_, target)| *target == boundary);
                let sources = sources.map(|(source, _)| *source).collect::<Vec<_>>();
                assert_eq!(alignment.source_boundaries(boundary), Ok(sources));
            }
        }
    }

    /// Returns increasing `positions` as ranges with gaps between them.
    fn maximal_ranges(positions: impl Iterator<Item = usize>) -> Vec<Range<usize>> {
        let mut ranges = Vec::<Range<usize>>::new();
        for position in positions {
            match ranges.last_mut() {
                Some(range) if range.end == position => range.end += 1,
                _ => ranges.push(position..position + 1),
            }
        }

        ranges
    }

    /// Returns transformations of four elements into four others that combine all kinds of origins.
    fn builders() -> Vec<AlignmentBuilder> {
        let mut identity = AlignmentBuilder::new();
        identity.add_consecutive(0, 0..4);

        // The first two elements merge, and the third splits into three.
        let mut merged_and_split = AlignmentBuilder::new();
        merged_and_split.add_shared(0..2, 0..1);
        merged_and_split.add_shared(2..3, 1..4);
        merged_and_split.add_boundary(0, 0);
        merged_and_split.add_boundary(2, 1);
        merged_and_split.add_boundary(3, 4);

        // The halves trade places.
        let mut reordered = AlignmentBuilder::new();
        reordered.add_consecutive(2, 0..2);
        reordered.add_consecutive(0, 2..4);

        // The middle elements appear twice, and the outer ones do not appear.
        let mut repeated = AlignmentBuilder::new();
        repeated.add_consecutive(1, 0..2);
        repeated.add_consecutive(1, 2..4);
        repeated.add_boundary(0, 0);
        repeated.add_boundary(4, 4);

        // The first output also contains generated text, and the last one is generated entirely.
        let mut generated = AlignmentBuilder::new();
        generated.add_shared(0..1, 0..1);
        generated.add_generated(0..1);
        generated.add_consecutive(2, 1..3);
        generated.add_generated(3..4);

        // The outer elements also contribute to two outputs in the middle of a copied run.
        let mut overlapping = AlignmentBuilder::new();
        overlapping.add_consecutive(0, 0..4);
        overlapping.add_shared(0..1, 1..3);
        overlapping.add_shared(3..4, 1..3);
        overlapping.add_boundary(1, 3);

        vec![identity, merged_and_split, reordered, repeated, generated, overlapping]
    }

    #[test]
    fn test_alignment_error() {
        let error = AlignmentError::InvalidRange { range: 3..9, extent: 8 };
        assert_eq!(error.to_string(), "range `3..9` is invalid for a sequence of extent 8");
        let error = AlignmentError::InvalidPosition { position: 8, extent: 8 };
        assert_eq!(error.to_string(), "position 8 is out of bounds for a sequence of extent 8");
        let error = AlignmentError::InvalidBoundary { boundary: 9, extent: 8 };
        assert_eq!(error.to_string(), "boundary 9 is out of bounds for a sequence of extent 8");
        let error = AlignmentError::Overflow { start: 1, length: usize::MAX };
        assert_eq!(
            error.to_string(),
            format!("the boundaries of {} elements starting at position 1 overflow `usize`", usize::MAX),
        );
        let error = AlignmentError::MissingOrigin { range: 2..4 };
        assert_eq!(error.to_string(), "output positions `2..4` have no origin");
        let error = AlignmentError::ExtentMismatch { expected: 8, actual: 7 };
        assert_eq!(error.to_string(), "expected an alignment for a sequence of extent 8 but got 7");
    }

    #[test]
    fn test_alignment_builder_add_consecutive() {
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(1, 0..2);
        let alignment = builder.build::<Bytes, Bytes>(3, 2).unwrap();
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![1..2]));
        assert_eq!(alignment.sources(&[1..2]), Ok(vec![2..3]));

        // Both outer boundaries of the run correspond to each other as well.
        assert_eq!(alignment.target_boundaries(0), Ok(vec![]));
        assert_eq!(alignment.target_boundaries(1), Ok(vec![0]));
        assert_eq!(alignment.target_boundaries(2), Ok(vec![1]));
        assert_eq!(alignment.target_boundaries(3), Ok(vec![2]));
    }

    #[test]
    fn test_alignment_builder_add_shared() {
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(1..3, 0..2);
        let alignment = builder.build::<Bytes, Bytes>(3, 2).unwrap();
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![1..3]));
        assert_eq!(alignment.sources(&[1..2]), Ok(vec![1..3]));
        assert_eq!(alignment.target_boundaries(1), Ok(vec![]));
        assert_eq!(alignment.target_boundaries(3), Ok(vec![]));
    }

    #[test]
    fn test_alignment_builder_add_generated() {
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..1, 0..1);
        builder.add_generated(0..2);
        let alignment = builder.build::<Bytes, Bytes>(1, 2).unwrap();
        assert_eq!((alignment.sources(&[0..1]), alignment.has_generated_part(0)), (Ok(vec![0..1]), Ok(true)));
        assert_eq!((alignment.sources(&[1..2]), alignment.has_generated_part(1)), (Ok(vec![]), Ok(true)));
    }

    #[test]
    fn test_alignment_builder_add_boundary() {
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..2, 0..1);
        builder.add_boundary(2, 1);
        let alignment = builder.build::<Bytes, Bytes>(2, 1).unwrap();
        assert_eq!(alignment.target_boundaries(0), Ok(vec![]));
        assert_eq!(alignment.target_boundaries(2), Ok(vec![1]));
    }

    #[test]
    fn test_alignment_builder_add_alignment() {
        // An alignment does not change without an offset. The last one has consecutive origins without boundaries.
        let mut shared = AlignmentBuilder::new();
        shared.add_shared(0..1, 0..1);
        shared.add_shared(1..2, 1..2);
        shared.add_generated(2..4);
        let mut builders = builders();
        builders.push(shared);
        for builder in &builders {
            let alignment = builder.clone().build::<Bytes, Bytes>(4, 4).unwrap();
            let mut copy = AlignmentBuilder::new();
            copy.add_alignment(&alignment, 0, 0);
            let copy = copy.build::<Bytes, Bytes>(4, 4).unwrap();
            assert_eq!(to_value(&copy).unwrap(), to_value(&alignment).unwrap());
        }

        // Join parts that are adjacent, that overlap, and whose inputs are in the opposite order.
        for (source_offsets, target_offsets) in [([0, 4], [0, 4]), ([0, 2], [0, 3]), ([4, 0], [0, 4])] {
            for first in &builders {
                for second in &builders {
                    let mut builder = AlignmentBuilder::new();
                    let mut expected = Contributors {
                        source_extent: 8,
                        origins: vec![(BTreeSet::new(), false); target_offsets[1] + 4],
                        boundaries: BTreeSet::new(),
                    };
                    for (index, part) in [first, second].into_iter().enumerate() {
                        let (source_offset, target_offset) = (source_offsets[index], target_offsets[index]);
                        let alignment = part.clone().build::<Bytes, Bytes>(4, 4).unwrap();
                        builder.add_alignment(&alignment, source_offset, target_offset);
                        let part = Contributors::new(part, 4, 4);
                        for (position, (sources, generated)) in part.origins.into_iter().enumerate() {
                            let origin = &mut expected.origins[target_offset + position];
                            origin.0.extend(sources.into_iter().map(|source| source + source_offset));
                            origin.1 |= generated;
                        }
                        let boundaries = part.boundaries.into_iter();
                        expected.boundaries.extend(
                            boundaries.map(|(source, target)| (source + source_offset, target + target_offset)),
                        );
                    }
                    expected.assert_matches(&builder.build::<Bytes, Bytes>(8, target_offsets[1] + 4).unwrap());
                }
            }
        }
    }

    #[test]
    fn test_alignment_builder_add_alignment_errors() {
        let mut shared = AlignmentBuilder::new();
        shared.add_shared(0..2, 0..2);
        let shared = shared.build::<Bytes, Bytes>(2, 2).unwrap();
        for (alignment, source_offset, target_offset, expected) in [
            (&shared, 1, 0, AlignmentError::InvalidRange { range: 1..3, extent: 2 }),
            (&shared, 0, 1, AlignmentError::InvalidRange { range: 1..3, extent: 2 }),
            (&shared, usize::MAX, 0, AlignmentError::InvalidRange { range: usize::MAX..usize::MAX, extent: 2 }),
            (&shared, 0, usize::MAX, AlignmentError::InvalidRange { range: usize::MAX..usize::MAX, extent: 2 }),
            (&Alignment::identity(2), usize::MAX, 0, AlignmentError::Overflow { start: usize::MAX, length: 2 }),
        ] {
            let mut builder = AlignmentBuilder::new();
            builder.add_alignment(alignment, source_offset, target_offset);
            assert_eq!(builder.build::<Bytes, Bytes>(2, 2).unwrap_err(), expected);
        }
    }

    #[test]
    fn test_alignment_builder_build() {
        for builder in builders() {
            let contributors = Contributors::new(&builder, 4, 4);
            contributors.assert_matches(&builder.build::<Bytes, Bytes>(4, 4).unwrap());
        }

        // An empty output needs no origins, and the output for an empty input can be generated.
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(2, 0..0);
        Contributors::new(&builder, 2, 0).assert_matches(&builder.build::<Bytes, Bytes>(2, 0).unwrap());
        let mut builder = AlignmentBuilder::new();
        builder.add_generated(0..2);
        Contributors::new(&builder, 0, 2).assert_matches(&builder.build::<Bytes, Bytes>(0, 2).unwrap());
    }

    #[test]
    fn test_alignment_builder_build_errors() {
        let build = |record: fn(&mut AlignmentBuilder)| {
            let mut builder = AlignmentBuilder::new();
            builder.add_generated(0..4);
            record(&mut builder);
            builder.build::<Bytes, Bytes>(3, 4).unwrap_err()
        };

        assert_eq!(
            build(|builder| builder.add_generated(3..5)),
            AlignmentError::InvalidRange { range: 3..5, extent: 4 },
        );
        assert_eq!(
            build(|builder| builder.add_generated(Range { start: 3, end: 2 })),
            AlignmentError::InvalidRange { range: Range { start: 3, end: 2 }, extent: 4 },
        );
        assert_eq!(
            build(|builder| builder.add_consecutive(1, 0..3)),
            AlignmentError::InvalidRange { range: 1..4, extent: 3 },
        );
        assert_eq!(
            build(|builder| builder.add_shared(1..1, 0..1)),
            AlignmentError::InvalidRange { range: 1..1, extent: 3 },
        );

        // An invalid source is an error even if it contributes to no output.
        assert_eq!(
            build(|builder| builder.add_consecutive(4, 0..0)),
            AlignmentError::InvalidRange { range: 4..4, extent: 3 },
        );
        assert_eq!(
            build(|builder| builder.add_shared(2..4, 0..0)),
            AlignmentError::InvalidRange { range: 2..4, extent: 3 },
        );

        assert_eq!(
            build(|builder| builder.add_boundary(4, 0)),
            AlignmentError::InvalidBoundary { boundary: 4, extent: 3 },
        );
        assert_eq!(
            build(|builder| builder.add_boundary(0, 5)),
            AlignmentError::InvalidBoundary { boundary: 5, extent: 4 },
        );
        assert_eq!(
            build(|builder| builder.add_consecutive(usize::MAX, 0..2)),
            AlignmentError::Overflow { start: usize::MAX, length: 2 },
        );

        // The number of boundaries of the longest sequences does not fit in a `usize`.
        let overflow = AlignmentError::Overflow { start: 0, length: usize::MAX };
        assert_eq!(AlignmentBuilder::new().build::<Bytes, Bytes>(usize::MAX, 0).unwrap_err(), overflow);
        assert_eq!(AlignmentBuilder::new().build::<Bytes, Bytes>(0, usize::MAX).unwrap_err(), overflow);
    }

    #[test]
    fn test_alignment_builder_build_missing_origin() {
        let build = |targets: &[Range<usize>]| {
            let mut builder = AlignmentBuilder::new();
            for target in targets {
                builder.add_generated(target.clone());
            }
            builder.build::<Bytes, Bytes>(0, 4).unwrap_err()
        };
        assert_eq!(build(&[]), AlignmentError::MissingOrigin { range: 0..4 });
        assert_eq!(build(&[1..4]), AlignmentError::MissingOrigin { range: 0..1 });
        assert_eq!(build(&[0..1, 3..4]), AlignmentError::MissingOrigin { range: 1..3 });
        assert_eq!(build(&[0..3, 0..1]), AlignmentError::MissingOrigin { range: 3..4 });
    }

    #[test]
    fn test_alignment_identity() {
        // The only boundary of an empty sequence corresponds to itself.
        assert_eq!(Alignment::<Bytes, Bytes>::identity(0).target_boundaries(0), Ok(vec![0]));

        // A long identity takes a single row, also after a join.
        let identity = Alignment::<Bytes, Bytes>::identity(1_000_000);
        for alignment in [identity.clone(), identity.then(&identity).unwrap()] {
            assert_eq!(alignment.origins.rows.entries(), &[(0..1_000_000, Origin::Consecutive(0))]);
            assert_eq!(alignment.boundaries.rows.entries(), &[(0..1_000_001, Origin::Consecutive(0))]);
        }
        assert_eq!(identity.sources(&[999_999..1_000_000]), Ok(vec![999_999..1_000_000]));
        assert_eq!(identity.targets(&[10..20], Projection::Contained), Ok(vec![10..20]));
    }

    #[test]
    #[should_panic(expected = "the extent of a sequence should be less than `usize::MAX`")]
    fn test_alignment_identity_overflow() {
        Alignment::<Bytes, Bytes>::identity(usize::MAX);
    }

    #[test]
    fn test_alignment_source_extent() {
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..2, 0..1);
        assert_eq!(builder.build::<Bytes, Bytes>(2, 1).unwrap().source_extent(), 2);
    }

    #[test]
    fn test_alignment_target_extent() {
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(0..2, 0..1);
        assert_eq!(builder.build::<Bytes, Bytes>(2, 1).unwrap().target_extent(), 1);
    }

    #[test]
    fn test_alignment_sources() {
        // The first output comes from three inputs with a gap between them. One of the inputs is recorded twice.
        let mut builder = AlignmentBuilder::new();
        builder.add_shared(3..4, 0..1);
        builder.add_shared(0..2, 0..1);
        builder.add_consecutive(1, 0..1);
        builder.add_generated(1..2);
        let alignment = builder.build::<Bytes, Bytes>(4, 2).unwrap();
        assert_eq!(alignment.sources(&[0..1]), Ok(vec![0..2, 3..4]));
        assert_eq!(alignment.sources(&[1..2]), Ok(vec![]));

        // The ranges can overlap and have any order, and an empty range selects nothing.
        assert_eq!(alignment.sources(&[1..2, 0..2, 2..2]), Ok(vec![0..2, 3..4]));
        assert_eq!(alignment.sources(&[]), Ok(vec![]));
        assert_eq!(alignment.sources(&[0..0]), Ok(vec![]));

        for range in [Range { start: 2, end: 1 }, 1..3] {
            assert_eq!(
                alignment.sources(&[0..1, range.clone()]),
                Err(AlignmentError::InvalidRange { range, extent: 2 }),
            );
        }
    }

    #[test]
    fn test_alignment_source_boundaries() {
        // The element between two copies was dropped, and the output ends with generated elements.
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(0, 0..1);
        builder.add_consecutive(2, 1..2);
        builder.add_generated(2..4);
        builder.add_boundary(3, 4);
        let alignment = builder.build::<Bytes, Bytes>(3, 4).unwrap();
        assert_eq!(alignment.source_boundaries(0), Ok(vec![0]));
        assert_eq!(alignment.source_boundaries(1), Ok(vec![1, 2]));
        assert_eq!(alignment.source_boundaries(2), Ok(vec![3]));
        assert_eq!(alignment.source_boundaries(3), Ok(vec![]));
        assert_eq!(alignment.source_boundaries(4), Ok(vec![3]));
        assert_eq!(alignment.source_boundaries(5), Err(AlignmentError::InvalidBoundary { boundary: 5, extent: 4 }));
    }

    #[test]
    fn test_alignment_has_generated_part() {
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(0, 0..2);
        builder.add_generated(1..3);
        let alignment = builder.build::<Bytes, Bytes>(2, 3).unwrap();
        assert_eq!(alignment.has_generated_part(0), Ok(false));
        assert_eq!(alignment.has_generated_part(1), Ok(true));
        assert_eq!(alignment.has_generated_part(2), Ok(true));
        assert_eq!(alignment.has_generated_part(3), Err(AlignmentError::InvalidPosition { position: 3, extent: 3 }));
    }

    #[test]
    fn test_alignment_targets() {
        // Two inputs share the second output. The last input is copied to both ends of the output.
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(3, 0..1);
        builder.add_shared(1..3, 1..2);
        builder.add_generated(2..3);
        builder.add_consecutive(3, 3..4);
        let alignment = builder.build::<Bytes, Bytes>(4, 4).unwrap();
        assert_eq!(alignment.targets(&[1..2], Projection::Overlapping), Ok(vec![1..2]));
        assert_eq!(alignment.targets(&[1..2], Projection::Contained), Ok(vec![]));
        assert_eq!(alignment.targets(&[3..4], Projection::Contained), Ok(vec![0..1, 3..4]));

        // The ranges form one selection, no matter how they are ordered or split.
        for selection in [vec![1..3], vec![2..3, 1..2], vec![1..3, 2..3, 0..0]] {
            assert_eq!(alignment.targets(&selection, Projection::Contained), Ok(vec![1..2]));
        }

        // An omitted input and an empty range have no output.
        for selection in [vec![], vec![0..1], vec![2..2]] {
            assert_eq!(alignment.targets(&selection, Projection::Overlapping), Ok(vec![]));
            assert_eq!(alignment.targets(&selection, Projection::Contained), Ok(vec![]));
        }

        for range in [Range { start: 2, end: 1 }, 3..5] {
            assert_eq!(
                alignment.targets(&[0..1, range.clone()], Projection::Overlapping),
                Err(AlignmentError::InvalidRange { range, extent: 4 }),
            );
        }
    }

    #[test]
    fn test_alignment_target_boundaries() {
        // The run repeats the input. The boundary inside the shared origin was not recorded.
        let mut builder = AlignmentBuilder::new();
        builder.add_consecutive(0, 0..2);
        builder.add_consecutive(0, 2..4);
        builder.add_shared(2..4, 4..5);
        builder.add_boundary(4, 5);
        let alignment = builder.build::<Bytes, Bytes>(4, 5).unwrap();
        assert_eq!(alignment.target_boundaries(0), Ok(vec![0, 2]));
        assert_eq!(alignment.target_boundaries(1), Ok(vec![1, 3]));
        assert_eq!(alignment.target_boundaries(2), Ok(vec![2, 4]));
        assert_eq!(alignment.target_boundaries(3), Ok(vec![]));
        assert_eq!(alignment.target_boundaries(4), Ok(vec![5]));
        assert_eq!(alignment.target_boundaries(5), Err(AlignmentError::InvalidBoundary { boundary: 5, extent: 4 }));
    }

    #[test]
    fn test_alignment_then() {
        // The identity is one of the transformations, so the triples also cover it on both sides of every pair.
        let builders = builders();
        for first in &builders {
            for second in &builders {
                for third in &builders {
                    let [first, second, third] = [first, second, third].map(|builder| {
                        (Contributors::new(builder, 4, 4), builder.clone().build::<Bytes, Bytes>(4, 4).unwrap())
                    });
                    let expected = first.0.then(&second.0).then(&third.0);
                    expected.assert_matches(&first.1.then(&second.1).unwrap().then(&third.1).unwrap());
                    expected.assert_matches(&first.1.then(&second.1.then(&third.1).unwrap()).unwrap());
                }
            }
        }
    }

    #[test]
    fn test_alignment_then_errors() {
        assert_eq!(
            Alignment::<Bytes, Bytes>::identity(4).then(&Alignment::<Bytes, Bytes>::identity(3)).unwrap_err(),
            AlignmentError::ExtentMismatch { expected: 4, actual: 3 },
        );
    }

    #[test]
    fn test_alignment_serialization() {
        let mut builder = AlignmentBuilder::new();
        builder.add_generated(0..1);
        builder.add_shared(0..3, 1..2);
        builder.add_consecutive(3, 2..4);
        let alignment = builder.build::<Bytes, Bytes>(5, 4).unwrap();
        let serialized = json!({
            "source_extent": 5,
            "target_extent": 4,
            "origins": [
                [{"start": 0, "end": 1}, "Generated"],
                [{"start": 1, "end": 2}, {"Shared": {"start": 0, "end": 3}}],
                [{"start": 2, "end": 4}, {"Consecutive": 3}],
            ],
            "boundaries": [[{"start": 2, "end": 5}, {"Consecutive": 3}]],
        });
        assert_eq!(to_value(&alignment).unwrap(), serialized);

        // Every query gives the same result after a roundtrip, also for joined alignments.
        for first in builders() {
            for second in builders() {
                let expected = Contributors::new(&first, 4, 4).then(&Contributors::new(&second, 4, 4));
                let first = first.clone().build::<Bytes, Bytes>(4, 4).unwrap();
                let alignment = first.then(&second.build::<Bytes, Bytes>(4, 4).unwrap()).unwrap();
                expected.assert_matches::<Bytes, Bytes>(&from_value(to_value(&alignment).unwrap()).unwrap());
            }
        }

        // Deserialization makes the same checks as the builder.
        for (field, value, message) in [
            ("source_extent", json!(4), "range `3..5` is invalid for a sequence of extent 4"),
            ("target_extent", json!(5), "output positions `4..5` have no origin"),
            ("origins", json!([]), "output positions `0..4` have no origin"),
            (
                "boundaries",
                json!([[{"start": 4, "end": 6}, {"Consecutive": 0}]]),
                "range `4..6` is invalid for a sequence of extent 5",
            ),
        ] {
            let mut serialized = serialized.clone();
            serialized[field] = value;
            assert_eq!(from_value::<Alignment<Bytes, Bytes>>(serialized).unwrap_err().to_string(), message);
        }
    }

    #[test]
    fn test_relation_new() {
        // Rows that map consecutive outputs to consecutive inputs form one run, even if they overlap or are shared
        // origins with a single source.
        let relation = Relation::new(vec![
            (2..5, Origin::Consecutive(7)),
            (0..1, Origin::Shared(5..6)),
            (1..2, Origin::Shared(6..7)),
            (3..4, Origin::Consecutive(8)),
        ]);
        assert_eq!(relation.rows.entries(), &[(0..5, Origin::Consecutive(5))]);

        // Neighbors with the same shared or generated origin combine, and empty rows disappear.
        let relation = Relation::new(vec![
            (0..2, Origin::Shared(1..3)),
            (1..4, Origin::Shared(1..3)),
            (4..4, Origin::Consecutive(0)),
            (4..5, Origin::Generated),
            (5..6, Origin::Generated),
        ]);
        assert_eq!(relation.rows.entries(), &[(0..4, Origin::Shared(1..3)), (4..6, Origin::Generated)]);

        // The same source for two outputs is not a run. Different shared sources and rows with a gap stay apart.
        let separate = vec![
            (0..2, Origin::Shared(4..5)),
            (2..3, Origin::Consecutive(5)),
            (3..4, Origin::Shared(0..2)),
            (4..5, Origin::Shared(2..4)),
            (6..7, Origin::Shared(2..4)),
            (8..9, Origin::Consecutive(1)),
        ];
        assert_eq!(Relation::new(separate.clone()).rows.entries(), separate);
        let repeated = vec![(0..1, Origin::Shared(4..5)), (1..2, Origin::Consecutive(4))];
        assert_eq!(Relation::new(repeated.clone()).rows.entries(), repeated);
    }
}
