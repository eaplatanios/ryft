//! Logical kernel grids, which determine the programs that one kernel call runs.
//!
//! A [`Grid`] has an ordered list of logical axes. Each [`GridAxis`] has an extent, an optional name, and a
//! [`GridExecution`] policy. A grid point has one coordinate per axis. The kernel body runs once per point, and the
//! block mappings of its parameters turn those coordinates into the windows the program accesses. A compiler chooses
//! the physical launch dimensions independently of the logical grid axes.
//!
//! # Extents and Names
//!
//! Each extent is a [`Dimension`], which is either static or a [`DimensionVariable`] with bounds that execution binds
//! to a concrete value. [`Grid::new`] requires every dynamic extent to have a finite upper bound, every extent to fit
//! within [`MAX_DIMENSION_EXTENT`], and the product of the non-zero static extents to fit in a `usize`, so the number
//! of programs is always bounded. Axes whose extents share a dimension variable must receive the same extent, but
//! their coordinates vary independently. A rank-0 grid contains exactly one program, and a grid with any zero extent
//! contains none.
//!
//! [`GridAxis::with_prefetch`] selects a scalar prefetch input as the extent of an axis. Specializing the input binds
//! every axis with the same dimension variable. This allows batch items to run different numbers of programs over
//! arrays with the same shape.
//!
//! [`Grid::axis_index_by_name`] resolves an axis name to its position. Names must be non-empty and unique within a
//! grid, and they do not affect which programs run or in which order.
//!
//! # Execution Order
//!
//! Programs at different coordinates of a [`GridExecution::Parallel`] axis may run concurrently, and the coordinates of
//! a [`GridExecution::Sequential`] axis run in increasing order within each fixed tuple of the other coordinates. Two
//! grid points are therefore ordered only when they agree on every parallel coordinate and all of their differing
//! sequential coordinates move in the same direction. Points that move in opposite directions along two sequential axes
//! are incomparable, because serial host replay alone does not establish a semantic order between them. The
//! [initialization analysis](crate::initialization) uses this partial order to reject overlapping mutable windows of
//! unordered programs unless all accesses to the parameter are atomic accumulations.
//!
//! # Enumeration and Specialization
//!
//! [`Grid::points`] binds concrete extents and returns [`GridPoints`], which enumerates the grid points in row-major
//! order (i.e., the coordinate along the last axis varies fastest). That order is deterministic, but it implies no
//! execution order for parallel axes. Binding extents through [`Grid::points`] leaves the grid unchanged, whereas
//! [`Grid::specialize`] returns a new grid whose dynamic extents are replaced by the bound static extents and which
//! therefore has its own semantic identity. [`Grid::rename_type_identities`] renames the dimension variables of a grid
//! together with the surrounding program.

use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::iter::FusedIterator;
use std::ops::Index;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};
use thiserror::Error;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, deserialize_bounded_optional_string,
};
use ryft_core::{
    Axis, AxisError, Dimension, DimensionError, DimensionVariable, MAX_DIMENSION_EXTENT, Parameter, SemanticKeyEncoder,
    SerializedDimension, TypeError, TypeIdentityRenaming,
};
use ryft_macros::Parameter;

use crate::calls::KernelError;
use crate::serialization::KernelSerializationError;

/// Error produced when constructing a [`Grid`], resolving one of its axes, or binding its runtime extents.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum GridError {
    #[error(transparent)]
    Dimension(#[from] DimensionError),

    #[error(transparent)]
    Axis(#[from] AxisError),

    #[error("kernel grid expects {expected} extents but received {actual}")]
    RankMismatch { expected: usize, actual: usize },

    #[error("kernel grid axis {axis} expected extent {expected} but received {actual}")]
    ExtentMismatch { axis: usize, expected: usize, actual: usize },

    #[error("kernel grid program count exceeds the host index range")]
    ProgramCountOverflow,
}

/// Ordering semantics of one grid axis.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Parameter, Serialize, Deserialize)]
pub enum GridExecution {
    /// Programs at different coordinates may execute concurrently.
    #[default]
    Parallel,

    /// Coordinates execute in increasing order within each fixed tuple of other coordinates.
    Sequential,
}

impl Display for GridExecution {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Parallel => "parallel",
            Self::Sequential => "sequential",
        })
    }
}

/// One logical grid axis, including its optional name and ordering contract.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameter)]
pub struct GridAxis {
    /// Canonical extent and symbolic identity.
    extent: Dimension,

    /// Optional label that [`Grid::axis_index_by_name`] resolves to the position of this axis.
    name: Option<String>,

    /// Whether distinct coordinates may execute concurrently.
    execution: GridExecution,

    /// Position of the scalar prefetch input that supplies the extent.
    prefetch: Option<usize>,
}

impl GridAxis {
    /// Creates an unnamed axis. [`Grid::new`] validates finite bounds before the axis is used.
    #[inline]
    pub fn new(extent: impl Into<Dimension>, execution: GridExecution) -> Self {
        Self { extent: extent.into(), name: None, execution, prefetch: None }
    }

    /// Creates an unnamed [`GridExecution::Parallel`] axis. [`Grid::new`] validates its extent.
    #[inline]
    pub fn parallel(extent: impl Into<Dimension>) -> Self {
        Self::new(extent, GridExecution::Parallel)
    }

    /// Creates an unnamed [`GridExecution::Sequential`] axis. [`Grid::new`] validates its extent.
    #[inline]
    pub fn sequential(extent: impl Into<Dimension>) -> Self {
        Self::new(extent, GridExecution::Sequential)
    }

    /// Returns this axis with the given extent. [`Grid::new`] validates its bounds.
    #[inline]
    pub fn with_extent(mut self, extent: impl Into<Dimension>) -> Self {
        self.extent = extent.into();
        self
    }

    /// Names this axis. Names must be non-empty and unique within a [`Grid`].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Axis`] wrapping [`AxisError::EmptyAxisName`] when `name` is empty.
    #[inline]
    pub fn with_name(mut self, name: impl Into<String>) -> Result<Self, GridError> {
        let name = name.into();
        if name.is_empty() {
            return Err(AxisError::EmptyAxisName.into());
        }

        self.name = Some(name);
        Ok(self)
    }

    /// Returns this axis with `execution` as its ordering semantics.
    #[inline]
    pub fn with_execution(mut self, execution: GridExecution) -> Self {
        self.execution = execution;
        self
    }

    /// Binds this extent to the scalar at zero-based `index` among the
    /// [prefetch inputs](crate::KernelCallOperation::prefetch_types). The call checks the index at construction.
    /// [Specialization](crate::KernelDefinition::specialize_prefetch) checks the value against the extent and
    /// any other bindings of its dimension variable. A static extent (including one fixed by [`Grid::specialize`])
    /// requires an equal value.
    #[inline]
    pub fn with_prefetch(mut self, index: usize) -> Self {
        self.prefetch = Some(index);
        self
    }

    /// Returns the canonical axis extent.
    #[inline]
    pub fn extent(&self) -> &Dimension {
        &self.extent
    }

    /// Returns the optional name of this axis.
    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns the ordering semantics of this axis.
    #[inline]
    pub fn execution(&self) -> GridExecution {
        self.execution
    }

    /// Returns the position of the scalar prefetch input that supplies this extent, if any.
    #[inline]
    pub fn prefetch(&self) -> Option<usize> {
        self.prefetch
    }
}

impl Display for GridAxis {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(name) = &self.name {
            write!(formatter, "{name:?}=")?;
        }

        if let Some(index) = self.prefetch {
            write!(formatter, "prefetch_{index}=")?;
        }

        match &self.extent {
            Dimension::Static(extent) => write!(formatter, "{extent}:{}", self.execution),
            Dimension::Dynamic(variable) => {
                write!(formatter, "{} ∈ {}:{}", variable, variable.bounds(), self.execution)
            }
        }
    }
}

/// Validated logical grid. Symbolic extents remain unspecialized until execution binds their concrete values.
/// [`Grid::empty`] and [`Grid::default`] construct the rank-0 grid, which executes a single program at the empty
/// coordinate tuple.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Parameter)]
pub struct Grid {
    /// Axes in logical order, independent of a backend's physical launch dimensions.
    axes: Vec<GridAxis>,
}

impl Grid {
    /// Creates a grid with finite portable extents and unique axis names.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Dimension`] when a dynamic extent has no finite upper bound or when a static extent or the
    /// largest value of a dynamic extent exceeds [`MAX_DIMENSION_EXTENT`], [`GridError::Axis`] when two axes have the
    /// same name, and [`GridError::ProgramCountOverflow`] when the product of the non-zero static extents
    /// overflows `usize`.
    pub fn new(axes: Vec<GridAxis>) -> Result<Self, GridError> {
        let mut names = HashSet::new();

        for axis in &axes {
            let maximum = match axis.extent() {
                Dimension::Static(extent) => *extent,
                Dimension::Dynamic(variable) => {
                    variable
                        .bounds()
                        .upper()
                        .ok_or_else(|| DimensionError::Unbounded { dimension: variable.name().to_owned() })?
                        - 1
                }
            };

            if maximum > MAX_DIMENSION_EXTENT {
                return Err(DimensionError::ExtentExceedsBackendWidth {
                    value: maximum,
                    maximum: MAX_DIMENSION_EXTENT,
                }
                .into());
            }

            if let Some(name) = axis.name()
                && !names.insert(name)
            {
                return Err(AxisError::DuplicateAxisName { name: name.to_owned() }.into());
            }
        }

        axes.iter()
            .filter_map(|axis| match axis.extent() {
                Dimension::Static(extent) => Some(*extent),
                Dimension::Dynamic(_) => None,
            })
            .try_fold(1usize, |count, extent| if extent == 0 { Some(count) } else { count.checked_mul(extent) })
            .ok_or(GridError::ProgramCountOverflow)?;

        Ok(Self { axes })
    }

    /// Creates the rank-0 grid, which executes a single program at the empty coordinate tuple.
    #[inline]
    pub const fn empty() -> Self {
        Self { axes: Vec::new() }
    }

    /// Returns the axes in logical order.
    #[inline]
    pub fn axes(&self) -> &[GridAxis] {
        &self.axes
    }

    /// Returns the number of axes in this grid.
    #[inline]
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    /// Returns the static extent of every axis in logical order, or [`None`] when any extent is dynamic.
    pub fn static_extents(&self) -> Option<Vec<usize>> {
        self.axes.iter().map(|axis| axis.extent().value()).collect()
    }

    /// Returns the number of parallel coordinate tuples in this grid, or [`None`] when any axis is dynamic. An empty
    /// axis, including a sequential one, gives a count of zero, and a rank-0 grid has a count of one.
    pub fn parallel_count(&self) -> Option<usize> {
        let mut empty = false;
        let mut count = 1usize;
        for axis in &self.axes {
            let extent = axis.extent().value()?;
            empty |= extent == 0;
            if axis.execution() == GridExecution::Parallel && extent > 0 {
                // `Grid::new` checked that the product of all non-zero static extents fits in `usize`.
                count *= extent;
            }
        }

        Some(if empty { 0 } else { count })
    }

    /// Returns the grid axis at `index`. Negative indices count from the end according to the [`Axis`] rules.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Axis`] when `index` lies outside the rank of this grid.
    #[inline]
    pub fn axis(&self, index: impl Into<Axis>) -> Result<&GridAxis, GridError> {
        Ok(&self.axes[index.into().normalize(self.rank())?])
    }

    /// Returns the position of the axis named `name`, or [`None`] if no axis has that name.
    #[inline]
    pub fn axis_index_by_name(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|axis| axis.name() == Some(name))
    }

    /// Binds concrete extents and enumerates grid points without changing the grid's specialization identity. Axes that
    /// share a dimension variable must receive identical extents. Static extents must match, and dynamic extents must
    /// satisfy their declared bounds. The product of the non-zero extents and the total program count are checked
    /// before iteration begins.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::RankMismatch`] when `extents.len()` differs from [`Self::rank`],
    /// [`GridError::ExtentMismatch`] when a bound value differs from a static axis extent, [`GridError::Dimension`]
    /// when a dynamic binding lies outside its declared bounds or disagrees across axes that share a
    /// [`DimensionVariable`], and [`GridError::ProgramCountOverflow`] when the product of the non-zero extents
    /// overflows `usize`.
    pub fn points(&self, extents: &[usize]) -> Result<GridPoints, GridError> {
        if extents.len() != self.rank() {
            return Err(GridError::RankMismatch { expected: self.rank(), actual: extents.len() });
        }

        self.bindings(extents.iter().copied().map(Some))?;

        let non_zero_product = extents
            .iter()
            .try_fold(1usize, |count, &extent| if extent == 0 { Some(count) } else { count.checked_mul(extent) })
            .ok_or(GridError::ProgramCountOverflow)?;
        let remaining = if extents.contains(&0) { 0 } else { non_zero_product };

        Ok(GridPoints { extents: extents.to_vec(), coordinate: vec![0; extents.len()], remaining })
    }

    /// Specializes bounded symbolic extents to checked concrete values. Names and execution semantics are retained, and
    /// repeated symbolic identities must receive the same extent. The original grid remains unchanged. A specialized
    /// grid has its own semantic identity, unlike merely enumerating runtime bindings with [`Self::points`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::points`] when `extents` does not match the rank, static extents, dynamic
    /// bounds, shared variable identities, or host program-count range of this grid.
    pub fn specialize(&self, extents: &[usize]) -> Result<Self, GridError> {
        self.points(extents)?;
        Ok(Self {
            axes: self
                .axes
                .iter()
                .zip(extents)
                .map(|(axis, &extent)| GridAxis { extent: Dimension::Static(extent), ..axis.clone() })
                .collect(),
        })
    }

    /// Resolves the prefetch positions validated by the call. Shared variables also bind axes without an explicit
    /// input. Unrelated variables remain available for later specialization.
    pub(crate) fn specialize_prefetch(&self, values: &[usize]) -> Result<Self, GridError> {
        let bindings = self.bindings(self.axes.iter().map(|axis| axis.prefetch.map(|index| values[index])))?;
        let mut axes = self.axes.clone();
        for axis in &mut axes {
            if let Dimension::Dynamic(variable) = &axis.extent
                && let Some(&extent) = bindings.get(variable)
            {
                axis.extent = Dimension::Static(extent);
            }
            axis.prefetch = None;
        }
        Self::new(axes)
    }

    /// Renames symbolic extents with the surrounding program and revalidates their finite bounds. Names and execution
    /// semantics are preserved, and no concrete runtime extent is added to the specialization metadata.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when `renaming` rejects a dimension variable replacement (e.g., when the target variable
    /// has wider bounds) or when a renamed extent violates [`Self::new`].
    pub fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<DimensionVariable>,
    ) -> Result<Self, TypeError> {
        Self::new(
            self.axes
                .iter()
                .map(|axis| {
                    let extent = match &axis.extent {
                        Dimension::Static(extent) => Dimension::Static(*extent),
                        Dimension::Dynamic(variable) => Dimension::Dynamic(variable.renamed(renaming)?),
                    };
                    Ok(GridAxis { extent, ..axis.clone() })
                })
                .collect::<Result<Vec<_>, TypeError>>()?,
        )
        .map_err(|error| match error {
            GridError::Dimension(error) => TypeError::from(error),
            error => TypeError::custom(error),
        })
    }

    /// Returns whether two validated coordinates are ordered by the sequential axes. Parallel coordinates must agree,
    /// and all changing sequential coordinates must move in the same direction. Opposite moves along two sequential
    /// axes are incomparable, because serial host replay alone does not establish a semantic ordering.
    pub(crate) fn points_are_ordered(&self, first: &[usize], second: &[usize]) -> bool {
        assert_eq!(first.len(), self.rank(), "grid coordinate rank must match grid rank");
        assert_eq!(second.len(), self.rank(), "grid coordinate rank must match grid rank");
        let mut increasing = false;
        let mut decreasing = false;

        for ((axis, first), second) in self.axes.iter().zip(first).zip(second) {
            if first != second && axis.execution() == GridExecution::Parallel {
                return false;
            }
            increasing |= first < second;
            decreasing |= first > second;
        }
        !increasing || !decreasing
    }

    /// Encodes the semantic key records of this [`Grid`] using `encoder`. They are its [`SerializedGridAxis`] records
    /// without the axis names, which are diagnostic.
    pub(crate) fn encode_key(
        &self,
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<Vec<SerializedGridAxis>, SerializationError> {
        self.axes
            .iter()
            .map(|axis| {
                let extent = axis.extent().encode(encoder.encoder())?;
                Ok(SerializedGridAxis { extent, name: None, execution: axis.execution(), prefetch: axis.prefetch() })
            })
            .collect()
    }

    /// Encodes this [`Grid`] into [`SerializedGridAxis`] wire records using `encoder`, validating the byte lengths of
    /// axis names.
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<Vec<SerializedGridAxis>, SerializationError> {
        encoder.reserve_records(self.rank())?;
        self.axes
            .iter()
            .map(|axis| {
                let extent = axis.extent().encode(encoder)?;
                let name = axis.name().map(|name| encoder.validate_string(name).map(|()| name.to_owned()));
                Ok(SerializedGridAxis {
                    extent,
                    name: name.transpose()?,
                    execution: axis.execution(),
                    prefetch: axis.prefetch(),
                })
            })
            .collect()
    }

    /// Reconstructs and validates a [`Grid`] from its [`SerializedGridAxis`] wire records using `decoder`.
    pub(crate) fn decode(
        wire: Vec<SerializedGridAxis>,
        decoder: &SerializationDecoder,
    ) -> Result<Self, KernelSerializationError> {
        decoder.reserve_records(wire.len())?;
        let axes = wire
            .into_iter()
            .map(|axis| {
                let mut result = GridAxis::new(Dimension::decode(axis.extent, decoder)?, axis.execution);
                result.prefetch = axis.prefetch;
                if let Some(name) = axis.name {
                    result = result.with_name(name).map_err(KernelError::from)?;
                }
                Ok(result)
            })
            .collect::<Result<Vec<_>, KernelSerializationError>>()?;

        Ok(Self::new(axes).map_err(KernelError::from)?)
    }

    /// Checks supplied extents and records one binding per dimension variable. Scalar prefetch may bind only some axes,
    /// whereas explicit grid specialization supplies every extent.
    fn bindings(
        &self,
        extents: impl Iterator<Item = Option<usize>>,
    ) -> Result<HashMap<&DimensionVariable, usize>, GridError> {
        let mut bindings = HashMap::<&DimensionVariable, usize>::new();
        for (index, (axis, actual)) in self.axes.iter().zip(extents).enumerate() {
            let Some(actual) = actual else { continue };

            match axis.extent() {
                Dimension::Static(expected) if *expected != actual => {
                    return Err(GridError::ExtentMismatch { axis: index, expected: *expected, actual });
                }
                Dimension::Dynamic(variable) => {
                    if !variable.bounds().contains(actual) {
                        return Err(DimensionError::BindingOutOfBounds {
                            variable: variable.name().to_owned(),
                            value: actual,
                            bounds: variable.bounds(),
                        }
                        .into());
                    }

                    if let Some(expected) = bindings.insert(variable, actual)
                        && expected != actual
                    {
                        return Err(DimensionError::InputDimensionMismatch {
                            dimension: variable.name().to_owned(),
                            expected,
                            actual,
                        }
                        .into());
                    }
                }
                _ => {}
            }
        }

        Ok(bindings)
    }
}

impl Display for Grid {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("[")?;

        for (index, axis) in self.axes.iter().enumerate() {
            if index != 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{axis}")?;
        }
        formatter.write_str("]")
    }
}

impl Index<usize> for Grid {
    type Output = GridAxis;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.axes[index]
    }
}

impl IntoIterator for Grid {
    type Item = GridAxis;
    type IntoIter = std::vec::IntoIter<GridAxis>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.axes.into_iter()
    }
}

impl<'o> IntoIterator for &'o Grid {
    type Item = &'o GridAxis;
    type IntoIter = std::slice::Iter<'o, GridAxis>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.axes.iter()
    }
}

/// Checked row-major enumeration returned by [`Grid::points`]. It allocates only one coordinate per yielded program.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GridPoints {
    /// Runtime extents checked against the originating grid.
    extents: Vec<usize>,

    /// Next logical coordinate.
    coordinate: Vec<usize>,

    /// Number of coordinates remaining.
    remaining: usize,
}

impl Iterator for GridPoints {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }

        let coordinate = self.coordinate.clone();
        self.remaining -= 1;
        if self.remaining != 0 {
            for axis in (0..self.extents.len()).rev() {
                self.coordinate[axis] += 1;
                if self.coordinate[axis] < self.extents[axis] {
                    break;
                }
                self.coordinate[axis] = 0;
            }
        }

        Some(coordinate)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }

    #[inline]
    fn count(self) -> usize {
        self.remaining
    }
}

impl ExactSizeIterator for GridPoints {}

impl FusedIterator for GridPoints {}

/// Wire representation of one [`GridAxis`] in a serialized [`Grid`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SerializedGridAxis {
    /// Extent of the axis.
    extent: SerializedDimension,

    /// Optional diagnostic name of the axis, which is [`None`] in semantic keys.
    #[serde(deserialize_with = "deserialize_bounded_optional_string")]
    name: Option<String>,

    /// Execution ordering of the axis.
    execution: GridExecution,

    /// Position among the scalar prefetch inputs, absent from older sources.
    #[serde(default)]
    prefetch: Option<usize>,
}

impl Serialize for SerializedGridAxis {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Keep existing JSON sources and semantic keys unchanged for unbound axes. Positional formats need
        // the optional field even when it is empty.
        let include_prefetch = self.prefetch.is_some() || !serializer.is_human_readable();
        let mut axis = serializer.serialize_struct("SerializedGridAxis", 3 + usize::from(include_prefetch))?;
        axis.serialize_field("extent", &self.extent)?;
        axis.serialize_field("name", &self.name)?;
        axis.serialize_field("execution", &self.execution)?;
        if include_prefetch {
            axis.serialize_field("prefetch", &self.prefetch)?;
        }
        axis.end()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use ryft_core::programs::serialization::{MAXIMUM_SERIALIZED_RECORDS, MAXIMUM_SERIALIZED_STRING_BYTES};
    use ryft_core::{DimensionBounds, SerializedDimensionVariable};

    use super::*;

    #[test]
    fn test_grid_error() {
        let dimension_error = GridError::from(DimensionError::ExtentExceedsBackendWidth { value: 5, maximum: 4 });
        assert_eq!(dimension_error.to_string(), "dimension extent 5 exceeds backend maximum 4");
        assert_eq!(
            GridError::from(DimensionError::Unbounded { dimension: "count".to_owned() }).to_string(),
            "dimension `count` must have a finite upper bound",
        );
        assert_eq!(
            GridError::from(AxisError::OutOfBounds { axis: Axis::from(1), rank: 1 }).to_string(),
            "axis 1 is out of bounds for rank 1",
        );
        assert_eq!(GridError::from(AxisError::EmptyAxisName).to_string(), "axis name cannot be empty");
        assert_eq!(
            GridError::from(AxisError::DuplicateAxisName { name: "row".to_owned() }).to_string(),
            "axes contain duplicate axis name `row`",
        );
        assert_eq!(
            GridError::RankMismatch { expected: 2, actual: 1 }.to_string(),
            "kernel grid expects 2 extents but received 1",
        );
        assert_eq!(
            GridError::ExtentMismatch { axis: 0, expected: 2, actual: 3 }.to_string(),
            "kernel grid axis 0 expected extent 2 but received 3",
        );
        assert_eq!(
            GridError::ProgramCountOverflow.to_string(),
            "kernel grid program count exceeds the host index range",
        );

        let entries = HashMap::from([(dimension_error.clone(), "dimension")]);
        assert_eq!(entries.get(&dimension_error), Some(&"dimension"));
        assert_eq!(entries.get(&GridError::ProgramCountOverflow), None);
    }

    #[test]
    fn test_grid_execution() {
        assert_eq!(GridExecution::default(), GridExecution::Parallel);
        assert_eq!(GridExecution::Parallel.to_string(), "parallel");
        assert_eq!(GridExecution::Sequential.to_string(), "sequential");
        assert_eq!(format!("{:?}", GridExecution::Parallel), "Parallel");
        assert_eq!(format!("{:?}", GridExecution::Sequential), "Sequential");
        assert!(GridExecution::Parallel < GridExecution::Sequential);

        let entries = HashMap::from([(GridExecution::Parallel, 0), (GridExecution::Sequential, 1)]);
        assert_eq!(entries.get(&GridExecution::Parallel), Some(&0));
        assert_eq!(entries.get(&GridExecution::Sequential), Some(&1));

        for (execution, json) in
            [(GridExecution::Parallel, r#""Parallel""#), (GridExecution::Sequential, r#""Sequential""#)]
        {
            let encoded = serde_json::to_string(&execution).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<GridExecution>(&encoded).unwrap(), execution);
        }
    }

    #[test]
    fn test_grid_axis_new() {
        let axis = GridAxis::new(Dimension::Static(3), GridExecution::Parallel);
        assert_eq!(
            format!("{axis:?}"),
            "GridAxis { extent: Static(3), name: None, execution: Parallel, prefetch: None }"
        );
        assert_eq!(axis.clone(), axis);
        assert_eq!(GridAxis::new(3, GridExecution::Parallel), axis);
        assert_ne!(axis, GridAxis::new(4, GridExecution::Parallel));
        assert_ne!(axis, axis.clone().with_name("row").unwrap());
        assert_ne!(axis, GridAxis::new(3, GridExecution::Sequential));

        let entries = HashMap::from([(axis.clone(), "axis")]);
        assert_eq!(entries.get(&GridAxis::new(3, GridExecution::Parallel)), Some(&"axis"));
        assert_eq!(entries.get(&GridAxis::new(3, GridExecution::Sequential)), None);

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5)).unwrap());
        let dynamic = GridAxis::new(variable.clone(), GridExecution::Parallel);
        assert_eq!(dynamic, GridAxis::new(Dimension::Dynamic(variable), GridExecution::Parallel));
    }

    #[test]
    fn test_grid_axis_parallel() {
        assert_eq!(GridAxis::parallel(3), GridAxis::new(Dimension::Static(3), GridExecution::Parallel));

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5)).unwrap());
        assert_eq!(
            GridAxis::parallel(variable.clone()),
            GridAxis::new(Dimension::Dynamic(variable), GridExecution::Parallel),
        );
    }

    #[test]
    fn test_grid_axis_sequential() {
        assert_eq!(GridAxis::sequential(3), GridAxis::new(Dimension::Static(3), GridExecution::Sequential));

        let variable = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(5)).unwrap());
        assert_eq!(
            GridAxis::sequential(variable.clone()),
            GridAxis::new(Dimension::Dynamic(variable), GridExecution::Sequential),
        );
    }

    #[test]
    fn test_grid_axis_with_extent() {
        let axis = GridAxis::sequential(3).with_name("row").unwrap().with_extent(5);
        assert_eq!(axis.extent(), &Dimension::Static(5));
        assert_eq!(axis.name(), Some("row"));
        assert_eq!(axis.execution(), GridExecution::Sequential);

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic = axis.with_extent(variable.clone());
        assert_eq!(dynamic.extent(), &Dimension::Dynamic(variable));
    }

    #[test]
    fn test_grid_axis_with_name() {
        let axis = GridAxis::parallel(3).with_name("row").unwrap();
        assert_eq!(axis.name(), Some("row"));
        assert_eq!(axis.clone().with_name(String::from("column")).unwrap().name(), Some("column"));
        assert_eq!(axis.with_name(""), Err(GridError::Axis(AxisError::EmptyAxisName)));
    }

    #[test]
    fn test_grid_axis_with_execution() {
        let axis = GridAxis::parallel(3).with_name("row").unwrap().with_execution(GridExecution::Sequential);
        assert_eq!(axis.extent(), &Dimension::Static(3));
        assert_eq!(axis.name(), Some("row"));
        assert_eq!(axis.execution(), GridExecution::Sequential);
    }

    #[test]
    fn test_grid_axis_with_prefetch() {
        let extent = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let axis = GridAxis::parallel(extent);
        assert_eq!(axis.prefetch(), None);
        let axis = axis.with_prefetch(1);
        assert_eq!(axis.prefetch(), Some(1));
        assert_eq!(axis.to_string(), "prefetch_1=count ∈ [0, 4):parallel");
    }

    #[test]
    fn test_grid_axis_extent() {
        assert_eq!(GridAxis::parallel(3).extent(), &Dimension::Static(3));
    }

    #[test]
    fn test_grid_axis_name() {
        assert_eq!(GridAxis::parallel(3).name(), None);
        assert_eq!(GridAxis::parallel(3).with_name("row").unwrap().name(), Some("row"));
    }

    #[test]
    fn test_grid_axis_execution() {
        assert_eq!(GridAxis::parallel(3).execution(), GridExecution::Parallel);
        assert_eq!(GridAxis::sequential(3).execution(), GridExecution::Sequential);
    }

    #[test]
    fn test_grid_axis_display() {
        assert_eq!(GridAxis::parallel(3).to_string(), "3:parallel");
        assert_eq!(GridAxis::sequential(3).to_string(), "3:sequential");
        assert_eq!(GridAxis::parallel(3).with_name("row").unwrap().to_string(), "\"row\"=3:parallel");
        assert_eq!(GridAxis::parallel(3).with_name("row\nnext").unwrap().to_string(), "\"row\\nnext\"=3:parallel");

        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5)).unwrap());
        assert_eq!(GridAxis::parallel(rows).to_string(), "rows ∈ [0, 5):parallel");

        let steps = DimensionVariable::new("steps", DimensionBounds::new(1, Some(5)).unwrap());
        assert_eq!(
            GridAxis::sequential(steps).with_name("step").unwrap().to_string(),
            "\"step\"=steps ∈ [1, 5):sequential",
        );
    }

    #[test]
    fn test_grid_new() {
        let axis = GridAxis::parallel(3).with_name("row").unwrap();
        let grid = Grid::new(vec![axis.clone()]).unwrap();
        assert_eq!(
            format!("{grid:?}"),
            "Grid { axes: [GridAxis { extent: Static(3), name: Some(\"row\"), execution: Parallel, prefetch: None }] }",
        );
        assert_eq!(grid.clone(), grid);

        let entries = HashMap::from([(grid.clone(), 7)]);
        assert_eq!(entries.get(&Grid::new(vec![axis.clone()]).unwrap()), Some(&7));
        assert_eq!(entries.get(&Grid::empty()), None);
        assert_ne!(grid, Grid::empty());

        // Multiple unnamed axes and extents right at `MAX_DIMENSION_EXTENT` are admitted.
        assert!(Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3)]).is_ok());
        assert!(Grid::new(vec![GridAxis::parallel(MAX_DIMENSION_EXTENT)]).is_ok());

        let widest =
            DimensionVariable::new("widest", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT + 1)).unwrap());
        assert!(Grid::new(vec![GridAxis::parallel(widest)]).is_ok());

        // Duplicate axis names, unbounded variables, and extents beyond `MAX_DIMENSION_EXTENT` are rejected.
        assert_eq!(
            Grid::new(vec![axis.clone(), axis]),
            Err(GridError::Axis(AxisError::DuplicateAxisName { name: "row".into() })),
        );

        let unbounded = DimensionVariable::new("count", DimensionBounds::unbounded());
        assert_eq!(
            Grid::new(vec![GridAxis::parallel(unbounded)]),
            Err(GridError::Dimension(DimensionError::Unbounded { dimension: "count".into() })),
        );
        assert_eq!(
            Grid::new(vec![GridAxis::parallel(MAX_DIMENSION_EXTENT + 1)]),
            Err(GridError::Dimension(DimensionError::ExtentExceedsBackendWidth {
                value: MAX_DIMENSION_EXTENT + 1,
                maximum: MAX_DIMENSION_EXTENT,
            })),
        );

        let too_wide =
            DimensionVariable::new("wide", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT + 2)).unwrap());
        assert_eq!(
            Grid::new(vec![GridAxis::parallel(too_wide)]),
            Err(GridError::Dimension(DimensionError::ExtentExceedsBackendWidth {
                value: MAX_DIMENSION_EXTENT + 1,
                maximum: MAX_DIMENSION_EXTENT,
            })),
        );
    }

    #[test]
    fn test_grid_new_program_count_overflow() {
        assert_eq!(
            Grid::new(vec![GridAxis::parallel(MAX_DIMENSION_EXTENT), GridAxis::parallel(3)]),
            Err(GridError::ProgramCountOverflow),
        );
        assert_eq!(
            Grid::new(vec![GridAxis::parallel(0), GridAxis::parallel(MAX_DIMENSION_EXTENT), GridAxis::parallel(3)]),
            Err(GridError::ProgramCountOverflow),
        );
    }

    #[test]
    fn test_grid_empty() {
        let empty = Grid::empty();
        assert_eq!(empty, Grid::default());
        assert_eq!(empty, Grid::new(Vec::new()).unwrap());
        assert_eq!(empty.axes(), &[]);
        assert_eq!(empty.rank(), 0);
    }

    #[test]
    fn test_grid_axes() {
        let axes = vec![GridAxis::parallel(2).with_name("row").unwrap(), GridAxis::sequential(3)];
        assert_eq!(Grid::new(axes.clone()).unwrap().axes(), axes);
    }

    #[test]
    fn test_grid_rank() {
        assert_eq!(Grid::empty().rank(), 0);
        assert_eq!(Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3)]).unwrap().rank(), 2);
    }

    #[test]
    fn test_grid_static_extents() {
        assert_eq!(Grid::empty().static_extents(), Some(Vec::new()));

        let static_grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(0)]).unwrap();
        assert_eq!(static_grid.static_extents(), Some(vec![2, 0]));

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let dynamic_grid = Grid::new(vec![GridAxis::parallel(variable), GridAxis::parallel(3)]).unwrap();
        assert_eq!(dynamic_grid.static_extents(), None);
    }

    #[test]
    fn test_grid_parallel_count() {
        assert_eq!(Grid::empty().parallel_count(), Some(1));

        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3), GridAxis::parallel(4)]).unwrap();
        assert_eq!(grid.parallel_count(), Some(8));

        // Both parallel and sequential empty axes yield zero programs, even after a large parallel prefix.
        for empty in [GridAxis::parallel(0), GridAxis::sequential(0)] {
            let grid = Grid::new(vec![GridAxis::parallel(32_768), GridAxis::parallel(65_536), empty]).unwrap();
            assert_eq!(grid.parallel_count(), Some(0));
        }
        let dynamic = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![GridAxis::parallel(0), GridAxis::parallel(dynamic)]).unwrap();
        assert_eq!(grid.parallel_count(), None);
    }

    #[test]
    fn test_grid_axis() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3)]).unwrap();
        assert_eq!(grid.axis(0), Ok(&GridAxis::parallel(2)));
        assert_eq!(grid.axis(1), Ok(&GridAxis::sequential(3)));
        assert_eq!(grid.axis(-1), Ok(&GridAxis::sequential(3)));
        assert_eq!(grid.axis(-2), Ok(&GridAxis::parallel(2)));
        assert_eq!(grid.axis(2), Err(GridError::Axis(AxisError::OutOfBounds { axis: Axis::from(2), rank: 2 })));
        assert_eq!(grid.axis(-3), Err(GridError::Axis(AxisError::OutOfBounds { axis: Axis::from(-3), rank: 2 })));
        assert_eq!(
            Grid::empty().axis(0),
            Err(GridError::Axis(AxisError::OutOfBounds { axis: Axis::from(0), rank: 0 })),
        );
    }

    #[test]
    fn test_grid_axis_index_by_name() {
        let grid = Grid::new(vec![
            GridAxis::parallel(2).with_name("row").unwrap(),
            GridAxis::parallel(4),
            GridAxis::sequential(3).with_name("column").unwrap(),
        ])
        .unwrap();

        assert_eq!(grid.axis_index_by_name("row"), Some(0));
        assert_eq!(grid.axis_index_by_name("column"), Some(2));
        assert_eq!(grid.axis_index_by_name("missing"), None);
        assert_eq!(grid.axis_index_by_name(""), None);
    }

    #[test]
    fn test_grid_points() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3)]).unwrap();
        assert_eq!(
            grid.points(&[2, 3]).unwrap().collect::<Vec<_>>(),
            vec![vec![0, 0], vec![0, 1], vec![0, 2], vec![1, 0], vec![1, 1], vec![1, 2]],
        );
        assert_eq!(Grid::empty().points(&[]).unwrap().collect::<Vec<_>>(), vec![Vec::<usize>::new()]);

        assert_eq!(grid.points(&[3, 3]), Err(GridError::ExtentMismatch { axis: 0, expected: 2, actual: 3 }));
        assert_eq!(grid.points(&[2, 4]), Err(GridError::ExtentMismatch { axis: 1, expected: 3, actual: 4 }));
        assert_eq!(grid.points(&[2]), Err(GridError::RankMismatch { expected: 2, actual: 1 }));
    }

    #[test]
    fn test_grid_points_dynamic_identity_and_bounds() {
        let bounds = DimensionBounds::new(1, Some(4)).unwrap();
        let shared = DimensionVariable::new("count", bounds);
        let grid = Grid::new(vec![GridAxis::parallel(shared.clone()), GridAxis::parallel(shared)]).unwrap();

        assert_eq!(grid.points(&[2, 2]).unwrap().count(), 4);
        assert_eq!(
            grid.points(&[2, 3]),
            Err(GridError::Dimension(DimensionError::InputDimensionMismatch {
                dimension: "count".into(),
                expected: 2,
                actual: 3,
            })),
        );
        assert_eq!(
            grid.points(&[0, 0]),
            Err(GridError::Dimension(DimensionError::BindingOutOfBounds {
                variable: "count".into(),
                value: 0,
                bounds,
            })),
        );
        assert_eq!(
            grid.points(&[4, 4]),
            Err(GridError::Dimension(DimensionError::BindingOutOfBounds {
                variable: "count".into(),
                value: 4,
                bounds,
            })),
        );

        // Distinct variables with the same diagnostic name have independent identities and may bind different extents.
        let independent = Grid::new(vec![
            GridAxis::parallel(DimensionVariable::new("count", bounds)),
            GridAxis::parallel(DimensionVariable::new("count", bounds)),
        ])
        .unwrap();
        assert_eq!(independent.points(&[1, 3]).unwrap().count(), 3);
    }

    #[test]
    fn test_grid_points_overflow_and_empty() {
        let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid =
            Grid::new(vec![GridAxis::parallel(MAX_DIMENSION_EXTENT), GridAxis::parallel(count.clone())]).unwrap();
        assert_eq!(grid.points(&[MAX_DIMENSION_EXTENT, 3]), Err(GridError::ProgramCountOverflow));

        let empty = DimensionVariable::new("empty", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid_with_zero_axis = Grid::new(vec![
            GridAxis::parallel(empty),
            GridAxis::parallel(MAX_DIMENSION_EXTENT),
            GridAxis::parallel(count),
        ])
        .unwrap();

        assert_eq!(grid_with_zero_axis.points(&[0, MAX_DIMENSION_EXTENT, 3]), Err(GridError::ProgramCountOverflow));

        let zero_grid = Grid::new(vec![GridAxis::parallel(0), GridAxis::parallel(MAX_DIMENSION_EXTENT)]).unwrap();
        assert_eq!(zero_grid.points(&[0, MAX_DIMENSION_EXTENT]).unwrap().collect::<Vec<_>>(), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn test_grid_specialize() {
        let variable = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![
            GridAxis::sequential(variable.clone()).with_name("rows").unwrap(),
            GridAxis::parallel(variable.clone()),
            GridAxis::parallel(3),
        ])
        .unwrap();

        let specialized = grid.specialize(&[2, 2, 3]).unwrap();
        assert_eq!(specialized.static_extents(), Some(vec![2, 2, 3]));
        assert_eq!(specialized.axes()[0].extent(), &Dimension::Static(2));
        assert_eq!(specialized.axes()[0].execution(), GridExecution::Sequential);
        assert_eq!(specialized.axes()[0].name(), Some("rows"));
        assert_eq!(specialized.axes()[1].extent(), &Dimension::Static(2));
        assert_eq!(specialized.axes()[1].execution(), GridExecution::Parallel);
        assert_eq!(specialized.axes()[2], GridAxis::parallel(3));
        assert_eq!(grid.static_extents(), None);
        assert_eq!(grid.axes()[0].extent(), &Dimension::Dynamic(variable));
        assert_eq!(grid.specialize(&[0, 0, 3]).unwrap().points(&[0, 0, 3]).unwrap().count(), 0);
        assert_eq!(Grid::empty().specialize(&[]), Ok(Grid::empty()));
    }

    #[test]
    fn test_grid_specialize_checks_bounds_and_identity() {
        let variable = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![GridAxis::parallel(variable.clone()), GridAxis::parallel(variable.clone())]).unwrap();
        assert_eq!(grid.specialize(&[2]), Err(GridError::RankMismatch { expected: 2, actual: 1 }));
        assert_eq!(
            grid.specialize(&[2, 3]),
            Err(GridError::Dimension(DimensionError::InputDimensionMismatch {
                dimension: "count".to_owned(),
                expected: 2,
                actual: 3,
            })),
        );
        assert_eq!(
            grid.specialize(&[4, 4]),
            Err(GridError::Dimension(DimensionError::BindingOutOfBounds {
                variable: "count".to_owned(),
                value: 4,
                bounds: variable.bounds(),
            })),
        );

        let static_grid = grid.specialize(&[2, 2]).unwrap();
        assert_eq!(static_grid.specialize(&[3, 3]), Err(GridError::ExtentMismatch { axis: 0, expected: 2, actual: 3 }));

        let empty = DimensionVariable::new("empty", DimensionBounds::non_negative(Some(4)).unwrap());
        let overflow_grid = Grid::new(vec![
            GridAxis::parallel(empty),
            GridAxis::parallel(MAX_DIMENSION_EXTENT),
            GridAxis::parallel(variable),
        ])
        .unwrap();

        assert_eq!(overflow_grid.specialize(&[0, MAX_DIMENSION_EXTENT, 3]), Err(GridError::ProgramCountOverflow));
    }

    #[test]
    fn test_grid_rename_type_identities() {
        let source = DimensionVariable::new("source", DimensionBounds::non_negative(Some(4)).unwrap());
        let untouched = DimensionVariable::new("untouched", DimensionBounds::non_negative(Some(6)).unwrap());
        let target = DimensionVariable::new("target", DimensionBounds::non_negative(Some(3)).unwrap());
        let grid = Grid::new(vec![
            GridAxis::parallel(source.clone()).with_prefetch(1).with_name("row").unwrap(),
            GridAxis::sequential(untouched.clone()),
            GridAxis::parallel(5),
        ])
        .unwrap();

        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(source.clone(), target.clone()).unwrap();
        let renamed = grid.rename_type_identities(&renaming).unwrap();
        assert_eq!(renamed.axes()[0].extent(), &Dimension::Dynamic(target));
        assert_eq!(renamed.axes()[0].prefetch(), Some(1));
        assert_eq!(renamed.axes()[0].name(), Some("row"));
        assert_eq!(renamed.axes()[0].execution(), GridExecution::Parallel);
        assert_eq!(renamed.axes()[1], GridAxis::sequential(untouched));
        assert_eq!(renamed.axes()[2], GridAxis::parallel(5));
        assert_eq!(grid.axes()[0].extent(), &Dimension::Dynamic(source.clone()));

        let mut unbounded = TypeIdentityRenaming::new();
        unbounded
            .insert(source.clone(), DimensionVariable::new("unbounded", DimensionBounds::unbounded()))
            .unwrap();

        assert_eq!(
            grid.rename_type_identities(&unbounded),
            Err(TypeError::invalid(
                "cannot rename dimension variable source with bounds [0, 4) to unbounded with bounds [0, ∞)",
            )),
        );

        let mut wider = TypeIdentityRenaming::new();
        wider
            .insert(source, DimensionVariable::new("wider", DimensionBounds::non_negative(Some(5)).unwrap()))
            .unwrap();

        assert_eq!(
            grid.rename_type_identities(&wider),
            Err(TypeError::invalid(
                "cannot rename dimension variable source with bounds [0, 4) to wider with bounds [0, 5)",
            )),
        );
    }

    #[test]
    fn test_grid_points_are_ordered() {
        assert!(Grid::empty().points_are_ordered(&[], &[]));

        let sequential = Grid::new(vec![GridAxis::sequential(2), GridAxis::sequential(2)]).unwrap();
        assert!(sequential.points_are_ordered(&[0, 0], &[1, 1]));
        assert!(sequential.points_are_ordered(&[1, 1], &[0, 0]));
        assert!(sequential.points_are_ordered(&[0, 1], &[0, 1]));
        assert!(!sequential.points_are_ordered(&[0, 1], &[1, 0]));
        assert!(!sequential.points_are_ordered(&[1, 0], &[0, 1]));

        let mixed = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(2)]).unwrap();
        assert!(mixed.points_are_ordered(&[1, 0], &[1, 0]));
        assert!(mixed.points_are_ordered(&[0, 0], &[0, 1]));
        assert!(!mixed.points_are_ordered(&[0, 1], &[1, 1]));
        assert!(!mixed.points_are_ordered(&[0, 0], &[1, 1]));
    }

    #[test]
    #[should_panic(expected = "grid coordinate rank must match grid rank")]
    fn test_grid_points_are_ordered_panics_on_first_rank_mismatch() {
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let _ = grid.points_are_ordered(&[0, 1], &[0]);
    }

    #[test]
    #[should_panic(expected = "grid coordinate rank must match grid rank")]
    fn test_grid_points_are_ordered_panics_on_second_rank_mismatch() {
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let _ = grid.points_are_ordered(&[0], &[0, 1]);
    }

    #[test]
    fn test_grid_encode_key() {
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let rows = DimensionVariable::new("rows", bounds);
        let grid = Grid::new(vec![
            GridAxis::parallel(rows.clone()).with_name("row").unwrap(),
            GridAxis::sequential(3),
            GridAxis::parallel(rows),
        ])
        .unwrap();

        // Semantic keys strip axis and variable names while preserving variable sharing and execution orderings.
        let mut encoder = SemanticKeyEncoder::new();
        let key = grid.encode_key(&mut encoder).unwrap();
        assert_eq!(
            key,
            vec![
                SerializedGridAxis {
                    extent: SerializedDimension::Dynamic(0),
                    name: None,
                    execution: GridExecution::Parallel,
                    prefetch: None,
                },
                SerializedGridAxis {
                    extent: SerializedDimension::Static(3),
                    name: None,
                    execution: GridExecution::Sequential,
                    prefetch: None,
                },
                SerializedGridAxis {
                    extent: SerializedDimension::Dynamic(0),
                    name: None,
                    execution: GridExecution::Parallel,
                    prefetch: None,
                },
            ],
        );

        let renamed_rows = DimensionVariable::new("other_rows", bounds);
        let renamed_grid = Grid::new(vec![
            GridAxis::parallel(renamed_rows.clone()).with_name("other_axis").unwrap(),
            GridAxis::sequential(3).with_name("step").unwrap(),
            GridAxis::parallel(renamed_rows),
        ])
        .unwrap();
        let mut renamed_encoder = SemanticKeyEncoder::new();

        assert_eq!(renamed_grid.encode_key(&mut renamed_encoder).unwrap(), key);
        assert_eq!(renamed_encoder.into_variables(), encoder.into_variables());

        // Semantic keys ignore portable string length budgets.
        let oversized = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1);
        let oversized_grid = Grid::new(vec![GridAxis::parallel(2).with_name(oversized).unwrap()]).unwrap();
        assert_eq!(oversized_grid.encode_key(&mut SemanticKeyEncoder::new()).unwrap()[0].name, None);
    }

    #[test]
    fn test_grid_encode() {
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![
            GridAxis::parallel(rows.clone()).with_name("row").unwrap(),
            GridAxis::sequential(3),
            GridAxis::parallel(rows),
        ])
        .unwrap();

        // Transport encoding preserves axis names, variable sharing, and execution orderings.
        let mut encoder = SerializationEncoder::new();
        let wire = grid.encode(&mut encoder).unwrap();
        assert_eq!(
            serde_json::to_value(&wire).unwrap(),
            serde_json::json!([
                { "extent": { "Dynamic": 0 }, "name": "row", "execution": "Parallel" },
                { "extent": { "Static": 3 }, "name": null, "execution": "Sequential" },
                { "extent": { "Dynamic": 0 }, "name": null, "execution": "Parallel" },
            ]),
        );
        assert_eq!(encoder.variables(), &[SerializedDimensionVariable::new("rows", 0, Some(4))]);

        // Transport encoding enforces both the record count budget and the axis name byte budget.
        let mut exhausted = SerializationEncoder::new();
        exhausted.reserve_records(MAXIMUM_SERIALIZED_RECORDS).unwrap();
        assert_eq!(
            grid.encode(&mut exhausted),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        let oversized = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1);
        let oversized_grid = Grid::new(vec![GridAxis::parallel(2).with_name(oversized.clone()).unwrap()]).unwrap();
        assert_eq!(
            oversized_grid.encode(&mut SerializationEncoder::new()),
            Err(SerializationError::unsupported(format!(
                "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                oversized.len(),
            ))),
        );
    }

    #[test]
    fn test_grid_decode() {
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![
            GridAxis::parallel(rows.clone()).with_name("row").unwrap(),
            GridAxis::sequential(3),
            GridAxis::parallel(rows.clone()),
        ])
        .unwrap();

        let mut encoder = SerializationEncoder::new();
        let wire = grid.encode(&mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = Grid::decode(wire.clone(), &decoder).unwrap();

        assert_eq!(decoded.axes()[0].name(), Some("row"));
        assert_eq!(decoded.axes()[0].execution(), GridExecution::Parallel);
        assert_eq!(decoded.axes()[0].extent().variable().unwrap().name(), "rows");
        assert_eq!(decoded.axes()[0].extent().variable().unwrap().bounds(), rows.bounds());
        assert_ne!(decoded.axes()[0].extent(), &Dimension::Dynamic(rows));
        assert_eq!(decoded.axes()[0].extent(), decoded.axes()[2].extent());
        assert_eq!(decoded.axes()[1], GridAxis::sequential(3));

        // Decoding enforces the record count budget, variable table bounds, axis name rules, and grid invariants.
        let exhausted = SerializationDecoder::new(Vec::new());
        exhausted.reserve_records(MAXIMUM_SERIALIZED_RECORDS).unwrap();
        assert_eq!(
            Grid::decode(wire.clone(), &exhausted),
            Err(KernelSerializationError::Invalid {
                message: format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"),
            }),
        );

        assert_eq!(
            Grid::decode(wire, &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Invalid { message: "dimension identity 0 is out of bounds".to_owned() }),
        );

        let empty_name = vec![SerializedGridAxis {
            extent: SerializedDimension::Static(2),
            name: Some(String::new()),
            execution: GridExecution::Parallel,
            prefetch: None,
        }];

        assert_eq!(
            Grid::decode(empty_name, &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Kernel(KernelError::Grid(GridError::Axis(AxisError::EmptyAxisName)))),
        );

        let duplicate_names = vec![
            SerializedGridAxis {
                extent: SerializedDimension::Static(2),
                name: Some("row".to_owned()),
                execution: GridExecution::Parallel,
                prefetch: None,
            },
            SerializedGridAxis {
                extent: SerializedDimension::Static(3),
                name: Some("row".to_owned()),
                execution: GridExecution::Sequential,
                prefetch: None,
            },
        ];

        assert_eq!(
            Grid::decode(duplicate_names, &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Kernel(KernelError::Grid(GridError::Axis(AxisError::DuplicateAxisName {
                name: "row".to_owned(),
            })))),
        );

        let overflow = vec![
            SerializedGridAxis {
                extent: SerializedDimension::Static(MAX_DIMENSION_EXTENT),
                name: None,
                execution: GridExecution::Parallel,
                prefetch: None,
            },
            SerializedGridAxis {
                extent: SerializedDimension::Static(3),
                name: None,
                execution: GridExecution::Parallel,
                prefetch: None,
            },
        ];

        assert_eq!(
            Grid::decode(overflow, &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Kernel(KernelError::Grid(GridError::ProgramCountOverflow))),
        );
    }

    #[test]
    fn test_grid_display() {
        assert_eq!(Grid::empty().to_string(), "[]");
        assert_eq!(
            Grid::new(vec![GridAxis::parallel(3).with_name("row").unwrap()]).unwrap().to_string(),
            "[\"row\"=3:parallel]",
        );

        let steps = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(4)).unwrap());
        let multi =
            Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(steps).with_name("step").unwrap()]).unwrap();
        assert_eq!(multi.to_string(), "[2:parallel, \"step\"=steps ∈ [0, 4):sequential]");
    }

    #[test]
    fn test_grid_index() {
        let first = GridAxis::parallel(2).with_name("row").unwrap();
        let second = GridAxis::sequential(3);
        let grid = Grid::new(vec![first.clone(), second.clone()]).unwrap();
        assert_eq!(grid[0], first);
        assert_eq!(grid[1], second);
    }

    #[test]
    fn test_grid_into_iterator() {
        let axes = vec![GridAxis::parallel(2).with_name("row").unwrap(), GridAxis::sequential(3)];
        let grid = Grid::new(axes.clone()).unwrap();
        let borrowed = (&grid).into_iter();
        assert_eq!(borrowed.len(), 2);
        assert_eq!(borrowed.cloned().collect::<Vec<_>>(), axes);

        let owned = grid.into_iter();
        assert_eq!(owned.len(), 2);
        assert_eq!(owned.collect::<Vec<_>>(), axes);
        assert_eq!(Grid::empty().into_iter().collect::<Vec<_>>(), Vec::new());
    }

    #[test]
    fn test_grid_points_iterator() {
        // A middle axis of extent 1 exercises carry propagation across more than one trailing axis.
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(1), GridAxis::parallel(2)]).unwrap();
        let mut points = grid.points(&[2, 1, 2]).unwrap();
        assert_eq!(format!("{points:?}"), "GridPoints { extents: [2, 1, 2], coordinate: [0, 0, 0], remaining: 4 }");
        assert_eq!(points.clone(), grid.points(&[2, 1, 2]).unwrap());

        let entries = HashMap::from([(points.clone(), 11)]);
        assert_eq!(entries.get(&grid.points(&[2, 1, 2]).unwrap()), Some(&11));
        assert_eq!(points.clone().count(), 4);
        assert_eq!(points.size_hint(), (4, Some(4)));
        assert_eq!(points.len(), 4);

        assert_eq!(points.next(), Some(vec![0, 0, 0]));
        assert_ne!(points, grid.points(&[2, 1, 2]).unwrap());
        assert_eq!(entries.get(&points), None);
        assert_eq!(points.clone().count(), 3);
        assert_eq!(points.size_hint(), (3, Some(3)));
        assert_eq!(points.len(), 3);
        assert_eq!(points.by_ref().collect::<Vec<_>>(), vec![vec![0, 0, 1], vec![1, 0, 0], vec![1, 0, 1]]);
        assert_eq!(points.len(), 0);
        assert_eq!(points.next(), None);
        assert_eq!(points.next(), None);

        // `GridPoints::count` returns the remaining coordinate count in O(1) without advancing `MAX_DIMENSION_EXTENT`
        // coordinates.
        let large_grid = Grid::new(vec![GridAxis::parallel(MAX_DIMENSION_EXTENT)]).unwrap();
        assert_eq!(large_grid.points(&[MAX_DIMENSION_EXTENT]).unwrap().count(), MAX_DIMENSION_EXTENT);

        let zero_grid = Grid::new(vec![GridAxis::parallel(0), GridAxis::parallel(MAX_DIMENSION_EXTENT)]).unwrap();
        let mut empty_points = zero_grid.points(&[0, MAX_DIMENSION_EXTENT]).unwrap();
        assert_eq!(empty_points.len(), 0);
        assert_eq!(empty_points.next(), None);
        assert_eq!(empty_points.next(), None);
    }

    #[test]
    fn test_serialized_grid_axis() {
        let named = SerializedGridAxis {
            extent: SerializedDimension::Dynamic(0),
            name: Some("row".to_owned()),
            execution: GridExecution::Parallel,
            prefetch: None,
        };

        assert_eq!(named.clone(), named);
        assert!(!format!("{named:?}").is_empty());

        let json = serde_json::to_string(&named).unwrap();
        assert_eq!(json, r#"{"extent":{"Dynamic":0},"name":"row","execution":"Parallel"}"#);
        assert_eq!(serde_json::from_str::<SerializedGridAxis>(&json).unwrap(), named);

        let unnamed = SerializedGridAxis {
            extent: SerializedDimension::Static(4),
            name: None,
            execution: GridExecution::Sequential,
            prefetch: None,
        };
        let unnamed_json = serde_json::to_string(&unnamed).unwrap();

        assert_eq!(unnamed_json, r#"{"extent":{"Static":4},"name":null,"execution":"Sequential"}"#);
        assert_eq!(serde_json::from_str::<SerializedGridAxis>(&unnamed_json).unwrap(), unnamed);

        // Positional formats include the prefetch field even for an unbound extent.
        for prefetch in [None, Some(1)] {
            let fields = (&named.extent, &named.name, named.execution, prefetch);
            let record = serde_json::to_string(&fields).unwrap();
            assert_eq!(
                serde_json::from_str::<SerializedGridAxis>(&record).unwrap(),
                SerializedGridAxis { prefetch, ..named.clone() },
            );
        }

        // Deserialization enforces the string byte budget on axis names and rejects unknown fields.
        let oversized_json = format!(
            r#"{{"extent":{{"Static":2}},"name":"{}","execution":"Parallel"}}"#,
            "a".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1),
        );

        assert!(
            serde_json::from_str::<SerializedGridAxis>(&oversized_json)
                .unwrap_err()
                .to_string()
                .starts_with(&format!("serialized string exceeds {MAXIMUM_SERIALIZED_STRING_BYTES} bytes")),
        );
        assert!(
            serde_json::from_str::<SerializedGridAxis>(
                r#"{"extent":{"Static":2},"name":null,"execution":"Parallel","extra":true}"#,
            )
            .unwrap_err()
            .to_string()
            .starts_with("unknown field `extra`"),
        );
    }
}
