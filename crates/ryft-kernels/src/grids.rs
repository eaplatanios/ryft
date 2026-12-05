//! Logical kernel grids, which determine the programs that one kernel call runs.
//!
//! A [`Grid`] is an ordered list of [`GridDimension`]s, each with an extent, an optional name, and a [`GridExecution`].
//! A kernel body runs once per grid point (i.e., once per tuple with one coordinate per dimension), and the block
//! mappings of its parameters turn that tuple into the windows the program accesses. The grid is logical, so its
//! dimensions are independent of the physical launch dimensions that a compiler adapter chooses.
//!
//! # Extents and Names
//!
//! Each extent is a [`Dimension`], which is either static or a [`DimensionVariable`] with bounds that execution binds
//! to a concrete value. [`Grid::new`] requires every dynamic extent to have a finite upper bound, every extent to fit
//! within [`MAX_DIMENSION_EXTENT`], and the product of the nonzero static extents to fit in a `usize`, so the number
//! of programs is always bounded. Dimensions that share a variable share its identity and must therefore receive
//! identical extents. A rank-0 grid contains exactly one program, and a grid with any zero extent contains none.
//!
//! Names are optional labels that [`Grid::named_axis`] resolves to positions. They must be non-empty and unique within
//! a grid, and they do not affect which programs run or in which order.
//!
//! # Execution Order
//!
//! Programs at different coordinates of a [`GridExecution::Parallel`] dimension may run concurrently, and the
//! coordinates of a [`GridExecution::Sequential`] dimension run in increasing order within each fixed tuple of the
//! other coordinates. Two grid points are therefore ordered only when they agree on every parallel coordinate and all
//! of their differing sequential coordinates move in the same direction. Points that move in opposite directions along
//! two sequential dimensions are incomparable, because serial host replay alone does not establish a semantic order
//! between them. [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization) uses this
//! partial order and requires the mutable windows of every two unordered programs to be disjoint.
//!
//! # Enumeration and Specialization
//!
//! [`Grid::points`] binds concrete extents and returns [`GridPoints`], which enumerates the grid points in row-major
//! order (i.e., the last dimension varies fastest). That order is deterministic, but it implies no execution order
//! for parallel dimensions. Binding extents through [`Grid::points`] leaves the grid unchanged, whereas
//! [`Grid::specialize`] returns a new grid whose dynamic extents are replaced by the bound static extents and which
//! therefore has its own semantic identity. [`Grid::rename_type_identities`] renames the dimension variables of a grid
//! together with the surrounding program.

use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::iter::FusedIterator;
use std::ops::Index;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, deserialize_bounded_optional_string,
};
use ryft_core::{
    Axis, AxisError, Dimension, DimensionError, DimensionVariable, MAX_DIMENSION_EXTENT, Parameter, SemanticKeyEncoder,
    SerializedDimension, TypeError, TypeIdentityRenaming,
};
use ryft_macros::Parameter;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::calls::KernelError;
use crate::serialization::KernelSerializationError;

// TODO(eaplatanios): Review this module.

/// Error produced when constructing a [`Grid`], resolving one of its dimensions, or binding its runtime extents.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum GridError {
    #[error(transparent)]
    Dimension(#[from] DimensionError),

    #[error(transparent)]
    Axis(#[from] AxisError),

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error("kernel grid dimension {axis} must have a finite upper bound")]
    UnboundedDimension { axis: usize },

    #[error("kernel grid axis name `{name}` is repeated")]
    DuplicateName { name: String },

    #[error("kernel grid axis name cannot be empty")]
    EmptyName,

    #[error("kernel grid expects {expected} extents but received {actual}")]
    RankMismatch { expected: usize, actual: usize },

    #[error("kernel grid dimension {axis} expected extent {expected} but received {actual}")]
    ExtentMismatch { axis: usize, expected: usize, actual: usize },

    #[error("kernel grid program count exceeds the host index range")]
    ProgramCountOverflow,
}

/// Ordering semantics of one grid dimension.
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

/// One logical grid dimension, including its optional name and ordering contract.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameter)]
pub struct GridDimension {
    /// Canonical extent and symbolic identity.
    extent: Dimension,

    /// Optional label that [`Grid::named_axis`] resolves to the position of this dimension.
    name: Option<String>,

    /// Whether distinct coordinates may execute concurrently.
    execution: GridExecution,
}

impl GridDimension {
    /// Creates an unnamed dimension. [`Grid::new`] validates finite bounds before the dimension is used.
    #[inline]
    pub fn new(extent: impl Into<Dimension>, execution: GridExecution) -> Self {
        Self { extent: extent.into(), name: None, execution }
    }

    /// Creates an unnamed [`GridExecution::Parallel`] dimension. [`Grid::new`] validates finite bounds before the
    /// dimension is used.
    #[inline]
    pub fn parallel(extent: impl Into<Dimension>) -> Self {
        Self::new(extent, GridExecution::Parallel)
    }

    /// Creates an unnamed [`GridExecution::Sequential`] dimension. [`Grid::new`] validates finite bounds before the
    /// dimension is used.
    #[inline]
    pub fn sequential(extent: impl Into<Dimension>) -> Self {
        Self::new(extent, GridExecution::Sequential)
    }

    /// Returns this dimension with `extent` as its extent. [`Grid::new`] validates finite bounds before the dimension
    /// is used.
    #[inline]
    pub fn with_extent(mut self, extent: impl Into<Dimension>) -> Self {
        self.extent = extent.into();
        self
    }

    /// Names this dimension. Names must be non-empty and unique within a [`Grid`].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::EmptyName`] when `name` is empty.
    #[inline]
    pub fn with_name(mut self, name: impl Into<String>) -> Result<Self, GridError> {
        let name = name.into();
        if name.is_empty() {
            return Err(GridError::EmptyName);
        }
        self.name = Some(name);
        Ok(self)
    }

    /// Returns this dimension with `execution` as its ordering semantics.
    #[inline]
    pub fn with_execution(mut self, execution: GridExecution) -> Self {
        self.execution = execution;
        self
    }

    /// Returns the canonical dimension extent.
    #[inline]
    pub fn extent(&self) -> &Dimension {
        &self.extent
    }

    /// Returns this dimension's name, when one was supplied.
    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns the ordering semantics of this dimension.
    #[inline]
    pub fn execution(&self) -> GridExecution {
        self.execution
    }
}

impl Display for GridDimension {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(name) = &self.name {
            write!(formatter, "{name:?}=")?;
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
///
/// [`Grid::empty`] and [`Grid::default`] construct the rank-0 grid, which executes a single program at the empty
/// coordinate tuple.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Parameter)]
pub struct Grid {
    /// Dimensions in logical order, independent of a backend's physical launch dimensions.
    dimensions: Vec<GridDimension>,
}

impl Grid {
    /// Creates a grid with finite portable extents and unique dimension names.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::UnboundedDimension`] when a dynamic extent has no finite upper bound,
    /// [`GridError::Dimension`] when a static extent or the largest value of a dynamic extent exceeds
    /// [`MAX_DIMENSION_EXTENT`], [`GridError::DuplicateName`] when two dimensions have the same name, and
    /// [`GridError::ProgramCountOverflow`] when the product of the nonzero static extents overflows `usize`.
    pub fn new(dimensions: Vec<GridDimension>) -> Result<Self, GridError> {
        let mut names = HashSet::new();
        for (axis, dimension) in dimensions.iter().enumerate() {
            let maximum = match dimension.extent() {
                Dimension::Static(extent) => *extent,
                Dimension::Dynamic(variable) => {
                    variable.bounds().upper().ok_or(GridError::UnboundedDimension { axis })? - 1
                }
            };
            if maximum > MAX_DIMENSION_EXTENT {
                return Err(DimensionError::ExtentExceedsBackendWidth {
                    value: maximum,
                    maximum: MAX_DIMENSION_EXTENT,
                }
                .into());
            }
            if let Some(name) = dimension.name()
                && !names.insert(name)
            {
                return Err(GridError::DuplicateName { name: name.to_owned() });
            }
        }
        dimensions
            .iter()
            .filter_map(|dimension| match dimension.extent() {
                Dimension::Static(extent) => Some(*extent),
                Dimension::Dynamic(_) => None,
            })
            .try_fold(1usize, |count, extent| if extent == 0 { Some(count) } else { count.checked_mul(extent) })
            .ok_or(GridError::ProgramCountOverflow)?;
        Ok(Self { dimensions })
    }

    /// Creates the rank-0 grid, which executes a single program at the empty coordinate tuple.
    #[inline]
    pub const fn empty() -> Self {
        Self { dimensions: Vec::new() }
    }

    /// Reconstructs and validates a [`Grid`] from its [`SerializedGridDimension`] wire records using `decoder`.
    pub(crate) fn decode(
        wire: Vec<SerializedGridDimension>,
        decoder: &SerializationDecoder,
    ) -> Result<Self, KernelSerializationError> {
        decoder.validate_records(wire.len())?;
        let dimensions = wire
            .into_iter()
            .map(|dimension| {
                let mut result = GridDimension::new(Dimension::decode(dimension.extent, decoder)?, dimension.execution);
                if let Some(name) = dimension.name {
                    result = result.with_name(name).map_err(KernelError::from)?;
                }
                Ok(result)
            })
            .collect::<Result<Vec<_>, KernelSerializationError>>()?;
        Ok(Self::new(dimensions).map_err(KernelError::from)?)
    }

    /// Returns the dimensions in logical order.
    #[inline]
    pub fn dimensions(&self) -> &[GridDimension] {
        &self.dimensions
    }

    /// Returns the number of dimensions in this grid.
    #[inline]
    pub fn rank(&self) -> usize {
        self.dimensions.len()
    }

    /// Returns the static extent of every dimension in logical order, or `None` when any dimension has a dynamic
    /// extent.
    pub fn static_extents(&self) -> Option<Vec<usize>> {
        self.dimensions.iter().map(|dimension| dimension.extent().value()).collect()
    }

    /// Resolves a positional axis, including negative indices, using the canonical [`Axis`] rules.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Axis`] when `axis` lies outside the rank of this grid.
    #[inline]
    pub fn dimension(&self, axis: impl Into<Axis>) -> Result<&GridDimension, GridError> {
        Ok(&self.dimensions[axis.into().normalize(self.dimensions.len())?])
    }

    /// Returns the positional index of a named grid dimension.
    #[inline]
    pub fn named_axis(&self, name: &str) -> Option<usize> {
        self.dimensions.iter().position(|dimension| dimension.name() == Some(name))
    }

    /// Binds concrete extents and enumerates coordinates without changing the grid's specialization identity.
    /// Repeated symbolic dimensions must receive identical extents. Static extents must match exactly, and dynamic
    /// extents must satisfy their declared bounds. The product of the nonzero extents and the total program count are
    /// checked before iteration begins.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::RankMismatch`] when `extents.len()` differs from [`Self::rank`],
    /// [`GridError::ExtentMismatch`] when a bound value differs from a static dimension extent,
    /// [`GridError::Dimension`] when a dynamic binding lies outside its declared bounds or disagrees across dimensions
    /// that share a [`DimensionVariable`], and [`GridError::ProgramCountOverflow`] when the product of the nonzero
    /// extents overflows `usize`.
    pub fn points(&self, extents: &[usize]) -> Result<GridPoints, GridError> {
        if extents.len() != self.dimensions.len() {
            return Err(GridError::RankMismatch { expected: self.dimensions.len(), actual: extents.len() });
        }
        let mut bindings = HashMap::<&DimensionVariable, usize>::new();
        for (axis, (dimension, actual)) in self.dimensions.iter().zip(extents).enumerate() {
            match dimension.extent() {
                Dimension::Static(expected) if expected != actual => {
                    return Err(GridError::ExtentMismatch { axis, expected: *expected, actual: *actual });
                }
                Dimension::Dynamic(variable) => {
                    if !variable.bounds().contains(*actual) {
                        return Err(DimensionError::BindingOutOfBounds {
                            variable: variable.name().to_owned(),
                            value: *actual,
                            bounds: variable.bounds(),
                        }
                        .into());
                    }
                    if let Some(expected) = bindings.insert(variable, *actual)
                        && expected != *actual
                    {
                        return Err(DimensionError::InputDimensionMismatch {
                            dimension: variable.name().to_owned(),
                            expected,
                            actual: *actual,
                        }
                        .into());
                    }
                }
                _ => {}
            }
        }
        let nonzero_product = extents
            .iter()
            .try_fold(1usize, |count, &extent| if extent == 0 { Some(count) } else { count.checked_mul(extent) })
            .ok_or(GridError::ProgramCountOverflow)?;
        let remaining = if extents.contains(&0) { 0 } else { nonzero_product };
        Ok(GridPoints { extents: extents.to_vec(), coordinate: vec![0; extents.len()], remaining })
    }

    /// Specializes bounded symbolic extents to checked concrete values. Names and execution semantics are retained,
    /// and repeated symbolic identities must receive the same extent. The original grid remains unchanged. A
    /// specialized grid has its own semantic identity, unlike merely enumerating runtime bindings with
    /// [`Self::points`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::points`] when `extents` does not match the rank, static extents, dynamic
    /// bounds, shared variable identities, or host program-count range of this grid.
    pub fn specialize(&self, extents: &[usize]) -> Result<Self, GridError> {
        self.points(extents)?;
        Ok(Self {
            dimensions: self
                .dimensions
                .iter()
                .zip(extents)
                .map(|(dimension, &extent)| GridDimension { extent: Dimension::Static(extent), ..dimension.clone() })
                .collect(),
        })
    }

    /// Renames symbolic extents with the surrounding program and revalidates their finite bounds. Names and
    /// execution semantics are preserved, and no concrete runtime extent is added to the specialization metadata.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Type`] when `renaming` rejects a dimension variable replacement (e.g., when the target
    /// variable has wider bounds), and otherwise the errors of [`Self::new`] when a renamed extent is unbounded or
    /// exceeds [`MAX_DIMENSION_EXTENT`].
    pub fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<DimensionVariable>,
    ) -> Result<Self, GridError> {
        Self::new(
            self.dimensions
                .iter()
                .map(|dimension| {
                    let extent = match &dimension.extent {
                        Dimension::Static(extent) => Dimension::Static(*extent),
                        Dimension::Dynamic(variable) => Dimension::Dynamic(variable.renamed(renaming)?),
                    };
                    Ok(GridDimension { extent, name: dimension.name.clone(), execution: dimension.execution })
                })
                .collect::<Result<Vec<_>, TypeError>>()?,
        )
    }

    /// Returns whether two validated coordinates are ordered by the sequential axes. Parallel coordinates must
    /// agree, and all changing sequential coordinates must move in the same direction. Opposite moves along two
    /// sequential axes are incomparable, because serial host replay alone does not establish a semantic ordering.
    pub(crate) fn points_are_ordered(&self, first: &[usize], second: &[usize]) -> bool {
        assert_eq!(first.len(), self.dimensions.len(), "grid coordinate rank must match grid rank");
        assert_eq!(second.len(), self.dimensions.len(), "grid coordinate rank must match grid rank");
        let mut increasing = false;
        let mut decreasing = false;
        for ((dimension, first), second) in self.dimensions.iter().zip(first).zip(second) {
            if first != second && dimension.execution() == GridExecution::Parallel {
                return false;
            }
            increasing |= first < second;
            decreasing |= first > second;
        }
        !increasing || !decreasing
    }

    /// Encodes this [`Grid`] into [`SerializedGridDimension`] wire records using `encoder`, validating the byte
    /// lengths of axis names.
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<Vec<SerializedGridDimension>, SerializationError> {
        encoder.validate_records(self.dimensions.len())?;
        self.dimensions
            .iter()
            .map(|dimension| {
                let extent = dimension.extent().encode(encoder)?;
                let name = dimension.name().map(|name| encoder.validate_string(name).map(|()| name.to_owned()));
                Ok(SerializedGridDimension { extent, name: name.transpose()?, execution: dimension.execution() })
            })
            .collect()
    }

    /// Encodes the semantic key records of this [`Grid`] using `encoder`. They are its [`SerializedGridDimension`]
    /// records without the axis names, which are diagnostic.
    pub(crate) fn encode_key(
        &self,
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<Vec<SerializedGridDimension>, SerializationError> {
        self.dimensions
            .iter()
            .map(|dimension| {
                let extent = dimension.extent().encode(encoder.encoder())?;
                Ok(SerializedGridDimension { extent, name: None, execution: dimension.execution() })
            })
            .collect()
    }
}

impl Display for Grid {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("[")?;
        for (index, dimension) in self.dimensions.iter().enumerate() {
            if index != 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{dimension}")?;
        }
        formatter.write_str("]")
    }
}

impl Index<usize> for Grid {
    type Output = GridDimension;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.dimensions[index]
    }
}

impl IntoIterator for Grid {
    type Item = GridDimension;
    type IntoIter = std::vec::IntoIter<GridDimension>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.dimensions.into_iter()
    }
}

impl<'o> IntoIterator for &'o Grid {
    type Item = &'o GridDimension;
    type IntoIter = std::slice::Iter<'o, GridDimension>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.dimensions.iter()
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

/// Wire representation of one [`GridDimension`] in a serialized [`Grid`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerializedGridDimension {
    /// Extent of the dimension.
    extent: SerializedDimension,

    /// Optional diagnostic name of the dimension, which is [`None`] in semantic keys.
    #[serde(deserialize_with = "deserialize_bounded_optional_string")]
    name: Option<String>,

    /// Execution ordering of the dimension.
    execution: GridExecution,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use ryft_core::DimensionBounds;
    use ryft_core::programs::serialization::MAXIMUM_SERIALIZED_STRING_BYTES;

    use super::*;

    #[test]
    fn test_grid_error() {
        assert_eq!(
            GridError::Dimension(DimensionError::ExtentExceedsBackendWidth { value: 5, maximum: 4 }).to_string(),
            "dimension extent 5 exceeds backend maximum 4",
        );
        assert_eq!(
            GridError::Axis(AxisError::OutOfBounds { axis: Axis::from(1), rank: 1 }).to_string(),
            "axis 1 is out of bounds for rank 1",
        );
        assert_eq!(GridError::Type(TypeError::invalid("invalid renaming")).to_string(), "invalid renaming");
        assert_eq!(
            GridError::UnboundedDimension { axis: 1 }.to_string(),
            "kernel grid dimension 1 must have a finite upper bound",
        );
        assert_eq!(
            GridError::DuplicateName { name: "row".to_owned() }.to_string(),
            "kernel grid axis name `row` is repeated",
        );
        assert_eq!(GridError::EmptyName.to_string(), "kernel grid axis name cannot be empty");
        assert_eq!(
            GridError::RankMismatch { expected: 2, actual: 1 }.to_string(),
            "kernel grid expects 2 extents but received 1",
        );
        assert_eq!(
            GridError::ExtentMismatch { axis: 0, expected: 2, actual: 3 }.to_string(),
            "kernel grid dimension 0 expected extent 2 but received 3",
        );
        assert_eq!(
            GridError::ProgramCountOverflow.to_string(),
            "kernel grid program count exceeds the host index range",
        );
    }

    #[test]
    fn test_grid_execution() {
        assert_eq!(GridExecution::default(), GridExecution::Parallel);
        assert_eq!(GridExecution::Parallel.to_string(), "parallel");
        assert_eq!(GridExecution::Sequential.to_string(), "sequential");
        assert_eq!(format!("{:?}", GridExecution::Parallel), "Parallel");
        assert_eq!(format!("{:?}", GridExecution::Sequential), "Sequential");
        assert!(GridExecution::Parallel < GridExecution::Sequential);
        for execution in [GridExecution::Parallel, GridExecution::Sequential] {
            let encoded = serde_json::to_string(&execution).unwrap();
            assert_eq!(serde_json::from_str::<GridExecution>(&encoded).unwrap(), execution);
        }
    }

    #[test]
    fn test_grid_dimension_new() {
        let dimension = GridDimension::new(Dimension::Static(3), GridExecution::Parallel);
        assert_eq!(dimension.to_string(), "3:parallel");
        assert_eq!(format!("{dimension:?}"), "GridDimension { extent: Static(3), name: None, execution: Parallel }");
        assert_eq!(dimension.clone(), dimension);
        assert_eq!(GridDimension::new(3, GridExecution::Parallel), dimension);

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5)).unwrap());
        let dynamic = GridDimension::new(variable.clone(), GridExecution::Parallel);
        assert_eq!(dynamic, GridDimension::new(Dimension::Dynamic(variable), GridExecution::Parallel));
        assert_eq!(dynamic.to_string(), "rows ∈ [0, 5):parallel");
    }

    #[test]
    fn test_grid_dimension_parallel() {
        assert_eq!(GridDimension::parallel(3), GridDimension::new(Dimension::Static(3), GridExecution::Parallel));
        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5)).unwrap());
        assert_eq!(
            GridDimension::parallel(variable.clone()),
            GridDimension::new(Dimension::Dynamic(variable), GridExecution::Parallel),
        );
    }

    #[test]
    fn test_grid_dimension_sequential() {
        assert_eq!(GridDimension::sequential(3), GridDimension::new(Dimension::Static(3), GridExecution::Sequential));
        let variable = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(5)).unwrap());
        assert_eq!(
            GridDimension::sequential(variable.clone()),
            GridDimension::new(Dimension::Dynamic(variable), GridExecution::Sequential),
        );
    }

    #[test]
    fn test_grid_dimension_with_extent() {
        let dimension = GridDimension::sequential(3).with_name("row").unwrap().with_extent(5);
        assert_eq!(dimension.extent(), &Dimension::Static(5));
        assert_eq!(dimension.name(), Some("row"));
        assert_eq!(dimension.execution(), GridExecution::Sequential);

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic = dimension.with_extent(variable.clone());
        assert_eq!(dynamic.extent(), &Dimension::Dynamic(variable));
    }

    #[test]
    fn test_grid_dimension_with_name() {
        let dimension = GridDimension::parallel(3).with_name("row").unwrap();
        assert_eq!(dimension.name(), Some("row"));
        assert_eq!(dimension.to_string(), "\"row\"=3:parallel");
        assert_eq!(dimension.clone().with_name("row\nnext").unwrap().to_string(), "\"row\\nnext\"=3:parallel");
        assert_eq!(dimension.with_name(""), Err(GridError::EmptyName));
    }

    #[test]
    fn test_grid_dimension_with_execution() {
        let dimension = GridDimension::parallel(3).with_name("row").unwrap().with_execution(GridExecution::Sequential);
        assert_eq!(dimension.extent(), &Dimension::Static(3));
        assert_eq!(dimension.name(), Some("row"));
        assert_eq!(dimension.execution(), GridExecution::Sequential);
    }

    #[test]
    fn test_grid_dimension_extent() {
        assert_eq!(GridDimension::parallel(3).extent(), &Dimension::Static(3));
    }

    #[test]
    fn test_grid_dimension_name() {
        assert_eq!(GridDimension::parallel(3).name(), None);
    }

    #[test]
    fn test_grid_dimension_execution() {
        assert_eq!(GridDimension::sequential(3).execution(), GridExecution::Sequential);
    }

    #[test]
    fn test_grid_new() {
        let dimension = GridDimension::parallel(3).with_name("row").unwrap();
        let grid = Grid::new(vec![dimension.clone()]).unwrap();
        assert_eq!(grid.to_string(), "[\"row\"=3:parallel]");
        assert_eq!(
            format!("{grid:?}"),
            "Grid { dimensions: [GridDimension { extent: Static(3), name: Some(\"row\"), execution: Parallel }] }",
        );
        assert_eq!(HashMap::from([(grid.clone(), 7)])[&grid], 7);
        assert_ne!(grid, Grid::empty());
        assert_eq!(Grid::new(vec![dimension.clone(), dimension]), Err(GridError::DuplicateName { name: "row".into() }));

        let unbounded = DimensionVariable::new("count", DimensionBounds::unbounded());
        assert_eq!(Grid::new(vec![GridDimension::parallel(unbounded)]), Err(GridError::UnboundedDimension { axis: 0 }),);
        assert_eq!(
            Grid::new(vec![GridDimension::parallel(MAX_DIMENSION_EXTENT + 1)]),
            Err(GridError::Dimension(DimensionError::ExtentExceedsBackendWidth {
                value: MAX_DIMENSION_EXTENT + 1,
                maximum: MAX_DIMENSION_EXTENT,
            })),
        );
        let too_wide =
            DimensionVariable::new("wide", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT + 2)).unwrap());
        assert_eq!(
            Grid::new(vec![GridDimension::parallel(too_wide)]),
            Err(GridError::Dimension(DimensionError::ExtentExceedsBackendWidth {
                value: MAX_DIMENSION_EXTENT + 1,
                maximum: MAX_DIMENSION_EXTENT,
            })),
        );
    }

    #[test]
    fn test_grid_new_program_count_overflow() {
        assert_eq!(
            Grid::new(vec![GridDimension::parallel(MAX_DIMENSION_EXTENT), GridDimension::parallel(3)]),
            Err(GridError::ProgramCountOverflow),
        );
        assert_eq!(
            Grid::new(vec![
                GridDimension::parallel(0),
                GridDimension::parallel(MAX_DIMENSION_EXTENT),
                GridDimension::parallel(3),
            ]),
            Err(GridError::ProgramCountOverflow),
        );
    }

    #[test]
    fn test_grid_empty() {
        let empty = Grid::empty();
        assert_eq!(empty, Grid::default());
        assert_eq!(empty, Grid::new(vec![]).unwrap());
        assert_eq!(empty.dimensions(), &[]);
        assert_eq!(empty.rank(), 0);
        assert_eq!(empty.to_string(), "[]");
    }

    #[test]
    fn test_grid_dimensions() {
        let dimensions = vec![GridDimension::parallel(2)];
        assert_eq!(Grid::new(dimensions.clone()).unwrap().dimensions(), dimensions);
    }

    #[test]
    fn test_grid_rank() {
        assert_eq!(Grid::empty().rank(), 0);
        assert_eq!(Grid::new(vec![GridDimension::parallel(2), GridDimension::sequential(3)]).unwrap().rank(), 2);
    }

    #[test]
    fn test_grid_static_extents() {
        assert_eq!(Grid::empty().static_extents(), Some(vec![]));
        let static_grid = Grid::new(vec![GridDimension::parallel(2), GridDimension::sequential(0)]).unwrap();
        assert_eq!(static_grid.static_extents(), Some(vec![2, 0]));

        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let dynamic_grid = Grid::new(vec![GridDimension::parallel(variable), GridDimension::parallel(3)]).unwrap();
        assert_eq!(dynamic_grid.static_extents(), None);
    }

    #[test]
    fn test_grid_dimension() {
        let grid = Grid::new(vec![GridDimension::parallel(2)]).unwrap();
        assert_eq!(grid.dimension(-1), Ok(&grid.dimensions()[0]));
        assert_eq!(grid.dimension(1), Err(GridError::Axis(AxisError::OutOfBounds { axis: Axis::from(1), rank: 1 })));
    }

    #[test]
    fn test_grid_named_axis() {
        let grid = Grid::new(vec![GridDimension::parallel(2).with_name("row").unwrap()]).unwrap();
        assert_eq!(grid.named_axis("row"), Some(0));
        assert_eq!(grid.named_axis("column"), None);
    }

    #[test]
    fn test_grid_points() {
        let grid = Grid::new(vec![GridDimension::parallel(2), GridDimension::sequential(3)]).unwrap();
        let mut points = grid.points(&[2, 3]).unwrap();
        assert_eq!(format!("{points:?}"), "GridPoints { extents: [2, 3], coordinate: [0, 0], remaining: 6 }");
        assert_eq!(points.clone(), grid.points(&[2, 3]).unwrap());
        assert_eq!(HashMap::from([(points.clone(), 11)])[&points], 11);
        assert_eq!(points.clone().count(), 6);
        assert_eq!(points.size_hint(), (6, Some(6)));
        assert_eq!(points.next(), Some(vec![0, 0]));
        assert_ne!(points, grid.points(&[2, 3]).unwrap());
        assert_eq!(points.clone().count(), 5);
        assert_eq!(points.len(), 5);
        assert_eq!(points.collect::<Vec<_>>(), vec![vec![0, 1], vec![0, 2], vec![1, 0], vec![1, 1], vec![1, 2]]);
        assert_eq!(Grid::empty().points(&[]).unwrap().collect::<Vec<_>>(), vec![Vec::<usize>::new()]);

        // `GridPoints::count` returns the remaining coordinate count in O(1) without advancing `MAX_DIMENSION_EXTENT`
        // coordinates.
        let large_grid = Grid::new(vec![GridDimension::parallel(MAX_DIMENSION_EXTENT)]).unwrap();
        assert_eq!(large_grid.points(&[MAX_DIMENSION_EXTENT]).unwrap().count(), MAX_DIMENSION_EXTENT);

        assert_eq!(grid.points(&[3, 3]), Err(GridError::ExtentMismatch { axis: 0, expected: 2, actual: 3 }));
        assert_eq!(grid.points(&[2]), Err(GridError::RankMismatch { expected: 2, actual: 1 }));
    }

    #[test]
    fn test_grid_points_dynamic_identity_and_bounds() {
        let variable = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid =
            Grid::new(vec![GridDimension::parallel(variable.clone()), GridDimension::parallel(variable)]).unwrap();
        assert_eq!(grid.points(&[0, 0]).unwrap().count(), 0);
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
            grid.points(&[4, 4]),
            Err(GridError::Dimension(DimensionError::BindingOutOfBounds {
                variable: "count".into(),
                value: 4,
                bounds: DimensionBounds::non_negative(Some(4)).unwrap(),
            })),
        );
    }

    #[test]
    fn test_grid_points_overflow_and_empty() {
        let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid =
            Grid::new(vec![GridDimension::parallel(MAX_DIMENSION_EXTENT), GridDimension::parallel(count.clone())])
                .unwrap();
        assert_eq!(grid.points(&[MAX_DIMENSION_EXTENT, 3]), Err(GridError::ProgramCountOverflow));

        let empty = DimensionVariable::new("empty", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid_with_zero_axis = Grid::new(vec![
            GridDimension::parallel(empty),
            GridDimension::parallel(MAX_DIMENSION_EXTENT),
            GridDimension::parallel(count),
        ])
        .unwrap();
        assert_eq!(grid_with_zero_axis.points(&[0, MAX_DIMENSION_EXTENT, 3]), Err(GridError::ProgramCountOverflow));
        assert_eq!(grid_with_zero_axis.specialize(&[0, MAX_DIMENSION_EXTENT, 3]), Err(GridError::ProgramCountOverflow));

        let grid = Grid::new(vec![GridDimension::parallel(0), GridDimension::parallel(MAX_DIMENSION_EXTENT)]).unwrap();
        let mut points = grid.points(&[0, MAX_DIMENSION_EXTENT]).unwrap();
        assert_eq!(points.next(), None);
        assert_eq!(points.next(), None);
        assert_eq!(points.len(), 0);
    }

    #[test]
    fn test_grid_specialize() {
        let variable = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid = Grid::new(vec![
            GridDimension::sequential(variable.clone()).with_name("rows").unwrap(),
            GridDimension::parallel(variable.clone()),
        ])
        .unwrap();
        let specialized = grid.specialize(&[2, 2]).unwrap();
        assert_eq!(specialized.dimensions()[0].extent(), &Dimension::Static(2));
        assert_eq!(specialized.dimensions()[0].execution(), GridExecution::Sequential);
        assert_eq!(specialized.dimensions()[0].name(), Some("rows"));
        assert_eq!(specialized.dimensions()[1].extent(), &Dimension::Static(2));
        assert_eq!(specialized.dimensions()[1].execution(), GridExecution::Parallel);
        assert_eq!(grid.dimensions()[0].extent(), &Dimension::Dynamic(variable));
        assert_eq!(grid.specialize(&[0, 0]).unwrap().points(&[0, 0]).unwrap().count(), 0);
        assert_eq!(Grid::empty().specialize(&[]), Ok(Grid::empty()));
    }

    #[test]
    fn test_grid_specialize_checks_bounds_and_identity() {
        let variable = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid =
            Grid::new(vec![GridDimension::parallel(variable.clone()), GridDimension::parallel(variable.clone())])
                .unwrap();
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
    }

    #[test]
    fn test_grid_rename_type_identities() {
        let source = DimensionVariable::new("source", DimensionBounds::non_negative(Some(4)).unwrap());
        let target = DimensionVariable::new("target", DimensionBounds::non_negative(Some(3)).unwrap());
        let grid = Grid::new(vec![GridDimension::parallel(source.clone()).with_name("row").unwrap()]).unwrap();
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(source.clone(), target.clone()).unwrap();
        let renamed = grid.rename_type_identities(&renaming).unwrap();
        assert_eq!(renamed.dimensions()[0].extent(), &Dimension::Dynamic(target));
        assert_eq!(renamed.dimensions()[0].name(), Some("row"));
        assert_eq!(grid.dimensions()[0].extent(), &Dimension::Dynamic(source.clone()));
        let mut invalid = TypeIdentityRenaming::new();
        invalid
            .insert(source.clone(), DimensionVariable::new("unbounded", DimensionBounds::unbounded()))
            .unwrap();
        assert_eq!(
            grid.rename_type_identities(&invalid),
            Err(GridError::Type(TypeError::invalid(
                "cannot rename dimension variable source with bounds [0, 4) to unbounded with bounds [0, ∞)",
            ))),
        );
        let mut wider = TypeIdentityRenaming::new();
        wider
            .insert(source, DimensionVariable::new("wider", DimensionBounds::non_negative(Some(5)).unwrap()))
            .unwrap();
        assert_eq!(
            grid.rename_type_identities(&wider),
            Err(GridError::Type(TypeError::invalid(
                "cannot rename dimension variable source with bounds [0, 4) to wider with bounds [0, 5)",
            ))),
        );
    }

    #[test]
    fn test_grid_points_are_ordered() {
        let sequential = Grid::new(vec![GridDimension::sequential(2), GridDimension::sequential(2)]).unwrap();
        assert!(sequential.points_are_ordered(&[0, 0], &[1, 1]));
        assert!(sequential.points_are_ordered(&[1, 1], &[0, 0]));
        assert!(sequential.points_are_ordered(&[0, 1], &[0, 1]));
        assert!(!sequential.points_are_ordered(&[0, 1], &[1, 0]));
        let mixed = Grid::new(vec![GridDimension::parallel(2), GridDimension::sequential(2)]).unwrap();
        assert!(mixed.points_are_ordered(&[0, 0], &[0, 1]));
        assert!(!mixed.points_are_ordered(&[0, 0], &[1, 1]));
    }

    #[test]
    #[should_panic(expected = "grid coordinate rank must match grid rank")]
    fn test_grid_points_are_ordered_panics_on_rank_mismatch() {
        let grid = Grid::new(vec![GridDimension::sequential(2)]).unwrap();
        let _ = grid.points_are_ordered(&[0], &[0, 1]);
    }

    #[test]
    fn test_grid_index() {
        let first = GridDimension::parallel(2).with_name("row").unwrap();
        let second = GridDimension::sequential(3);
        let grid = Grid::new(vec![first.clone(), second.clone()]).unwrap();
        assert_eq!(grid[0], first);
        assert_eq!(grid[1], second);
    }

    #[test]
    fn test_grid_into_iterator() {
        let dimensions = vec![GridDimension::parallel(2).with_name("row").unwrap(), GridDimension::sequential(3)];
        let grid = Grid::new(dimensions.clone()).unwrap();
        assert_eq!((&grid).into_iter().cloned().collect::<Vec<_>>(), dimensions);
        assert_eq!(grid.into_iter().collect::<Vec<_>>(), dimensions);
    }

    #[test]
    fn test_grid_encode_and_decode() {
        let variable = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let grid =
            Grid::new(vec![GridDimension::parallel(variable).with_name("row").unwrap(), GridDimension::sequential(3)])
                .unwrap();

        // The wire form preserves axis names and reconstructs the grid with a fresh dynamic variable.
        let mut encoder = SerializationEncoder::new();
        let wire = grid.encode(&mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = Grid::decode(wire, &decoder).unwrap();
        assert_eq!(decoded.dimensions()[0].name(), Some("row"));
        assert_eq!(decoded.dimensions()[0].execution(), GridExecution::Parallel);
        assert_eq!(decoded.dimensions()[1], GridDimension::sequential(3));

        // Semantic keys project out axis names and keep everything else.
        let key = grid.encode_key(&mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            key,
            vec![
                SerializedGridDimension {
                    extent: SerializedDimension::Dynamic(0),
                    name: None,
                    execution: GridExecution::Parallel,
                },
                SerializedGridDimension {
                    extent: SerializedDimension::Static(3),
                    name: None,
                    execution: GridExecution::Sequential,
                },
            ],
        );

        // The wire form validates axis name byte lengths, whereas semantic keys have no budget.
        let oversized = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1);
        let oversized_grid = Grid::new(vec![GridDimension::parallel(2).with_name(oversized.clone()).unwrap()]).unwrap();
        assert_eq!(
            oversized_grid.encode(&mut SerializationEncoder::new()),
            Err(SerializationError::unsupported(format!(
                "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                oversized.len(),
            ))),
        );
        assert_eq!(oversized_grid.encode_key(&mut SemanticKeyEncoder::new()).unwrap()[0].name, None);

        // Decoding rejects empty axis names through `GridDimension::with_name`.
        let malformed = vec![SerializedGridDimension {
            extent: SerializedDimension::Static(2),
            name: Some(String::new()),
            execution: GridExecution::Parallel,
        }];
        assert_eq!(
            Grid::decode(malformed, &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Kernel(KernelError::Grid(GridError::EmptyName))),
        );
    }
}
