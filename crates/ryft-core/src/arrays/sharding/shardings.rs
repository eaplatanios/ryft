use std::collections::{BTreeSet, HashSet};
use std::fmt::{Display, Formatter};

use serde::{Deserialize, Serialize};

use ryft_macros::Parameter;

use crate::arrays::sharding::ShardingError;
use crate::arrays::sharding::meshes::{LogicalMesh, MeshAxisType, render_mesh_axis_name};
use crate::parameters::Parameter;
use crate::programs::serialization::{deserialize_bounded_records, deserialize_bounded_strings};

/// Describes how a single dimension of an array/tensor is distributed across [`LogicalMesh`] axes.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ShardingDimension {
    /// Dimension that is replicated across the devices in a mesh instead of being sharded/partitioned.
    Replicated,

    /// Dimension that is sharded/partitioned by the mesh axes with the specified names. The dimension is sharded along
    /// the product of the specified axes, in major to minor order. For example, with a `4x2` mesh with `"data"` and
    /// `"model"` axes and `Sharded(["data", "model"])`, a dimension of size `24` is split into `4 * 2 = 8` partitions.
    Sharded(#[serde(deserialize_with = "deserialize_bounded_strings")] Vec<String>),

    /// Dimension that is unconstrained when it comes to sharding, meaning that the compiler is free to decide
    /// if and how to shard it.
    Unconstrained,
}

impl ShardingDimension {
    /// Creates a new [`Self::Replicated`].
    #[inline]
    pub fn replicated() -> Self {
        Self::Replicated
    }

    /// Creates a new [`Self::Sharded`].
    #[inline]
    pub fn sharded<N: Into<String>, I: IntoIterator<Item = N>>(axis_names: I) -> Self {
        Self::Sharded(axis_names.into_iter().map(Into::into).collect())
    }

    /// Creates a new [`Self::Unconstrained`].
    #[inline]
    pub fn unconstrained() -> Self {
        Self::Unconstrained
    }

    /// Returns the [`MeshAxisType::Manual`] axes of `mesh` that this [`ShardingDimension`] partitions along.
    pub fn manual_axes(&self, mesh: &LogicalMesh) -> Vec<String> {
        match self {
            Self::Sharded(axis_names) => axis_names
                .iter()
                .filter(|name| mesh.axis_type(name) == Some(MeshAxisType::Manual))
                .cloned()
                .collect(),
            Self::Replicated | Self::Unconstrained => Vec::new(),
        }
    }

    /// Returns whether this [`ShardingDimension`] partitions along at least one [`MeshAxisType::Explicit`] axis
    /// of `mesh`. Axis types are resolved in the supplied mesh because a sharded dimension stores only axis names.
    /// Replicated and unconstrained dimensions return `false`, as do dimensions partitioned only along manual or
    /// automatic axes. Names absent from the mesh do not count as explicit axes; this function does not validate
    /// that the sharding dimension is valid for the mesh.
    #[inline]
    pub fn has_explicit_axis(&self, mesh: &LogicalMesh) -> bool {
        matches!(self, Self::Sharded(axis_names)
            if axis_names.iter().any(|name| mesh.axis_type(name) == Some(MeshAxisType::Explicit)))
    }
}

impl Display for ShardingDimension {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Replicated => write!(formatter, "{{}}"),
            Self::Unconstrained => write!(formatter, "{{?}}"),
            Self::Sharded(axis_names) => {
                write!(formatter, "{{")?;
                if let Some((first_axis_name, remaining_axis_names)) = axis_names.split_first() {
                    write!(formatter, "{}", render_mesh_axis_name(first_axis_name))?;
                    for axis_name in remaining_axis_names {
                        write!(formatter, ", {}", render_mesh_axis_name(axis_name))?;
                    }
                }
                write!(formatter, "}}")
            }
        }
    }
}

/// [`LogicalMesh`]-bound sharding for a logical array value. This is the primary user-facing sharding type for
/// compilation-time annotations. It owns the [`LogicalMesh`] together with the per-dimension [`ShardingDimension`]
/// assignments and any additional state needed to model partial reductions and [`MeshAxisType::Manual`] mesh axes.
///
/// # Example
///
/// Consider the following [`Sharding`]:
///
/// ```ignore
/// Sharding {
///     mesh,
///     dimensions: vec![
///         ShardingDimension::sharded(["data"]),
///         ShardingDimension::replicated(),
///     ],
///     unreduced_axes: std::collections::BTreeSet::from(["model".to_string()]),
///     unreduced_kind: UnreducedKind::Sum,
///     reduced_axes: std::collections::BTreeSet::new(),
///     varying_manual_axes: std::collections::BTreeSet::new(),
/// };
/// ```
///
/// In this case, the `"data"` [`MeshAxis`](crate::arrays::MeshAxis) shards array dimension `0`, while `"model"` does
/// not shard any ranked dimension and instead marks the value as still unreduced along the mesh axis `"model"`. Without
/// `unreduced_axes`, that unused mesh axis would be indistinguishable from a truly replicated axis.
///
/// # References
///
/// For more information on the approach Ryft takes to sharding, you can refer to the relevant JAX documentation that
/// inspired it. The following pages are particularly relevant:
///
/// - [Distributed Arrays and Automatic Parallelization](
///   https://docs.jax.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)
/// - [Explicit Sharding](https://docs.jax.dev/en/latest/notebooks/explicit-sharding.html)
/// - [Manual Parallelism with `shard_map`](https://docs.jax.dev/en/latest/notebooks/shard_map.html#so-let-s-see-a-shard-map).
/// - [Memories and Host Offloading](https://docs.jax.dev/en/latest/notebooks/host-offloading.html)
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameter, Serialize, Deserialize)]
#[serde(try_from = "UncheckedSharding")]
pub struct Sharding {
    /// Refer to the documentation of [`Self::mesh`] for information on this field.
    mesh: LogicalMesh,

    /// Refer to the documentation of [`Self::dimensions`] for information on this field.
    dimensions: Vec<ShardingDimension>,

    /// Refer to the documentation of [`Self::unreduced_axes`] for information on this field.
    unreduced_axes: BTreeSet<String>,

    /// Refer to the documentation of [`Self::unreduced_kind`] for information on this field. It is always
    /// [`UnreducedKind::Sum`] when [`Self::unreduced_axes`] is empty, so that equal shardings compare equal.
    unreduced_kind: UnreducedKind,

    /// Refer to the documentation of [`Self::reduced_axes`] for information on this field.
    reduced_axes: BTreeSet<String>,

    /// Refer to the documentation of [`Self::varying_manual_axes`] for information on this field.
    varying_manual_axes: BTreeSet<String>,
}

impl Sharding {
    /// Creates a new [`Sharding`] from a [`LogicalMesh`] and a per-dimension list of [`ShardingDimension`]s.
    /// Use [`Self::with_unreduced_axes`], [`Self::with_reduced_axes`], or [`Self::with_varying_manual_axes`] to
    /// configure the corresponding optional axis sets.
    pub fn new(mesh: LogicalMesh, dimensions: Vec<ShardingDimension>) -> Result<Self, ShardingError> {
        let sharding = Self {
            mesh,
            dimensions,
            unreduced_axes: BTreeSet::new(),
            unreduced_kind: UnreducedKind::Sum,
            reduced_axes: BTreeSet::new(),
            varying_manual_axes: BTreeSet::new(),
        };

        let mut used_axis_names = HashSet::new();
        for (dimension, partition_dimension) in sharding.dimensions.iter().enumerate() {
            if let ShardingDimension::Sharded(axis_names) = partition_dimension {
                if axis_names.is_empty() {
                    return Err(ShardingError::EmptySharding { dimension });
                }

                let mut seen_axis_names = HashSet::new();
                for axis_name in axis_names {
                    if sharding.mesh.axis_index(axis_name).is_none() {
                        return Err(ShardingError::UnknownMeshAxisName { name: axis_name.clone() });
                    }

                    if !seen_axis_names.insert(axis_name.clone()) || !used_axis_names.insert(axis_name.clone()) {
                        return Err(ShardingError::DuplicateMeshAxisName { name: axis_name.clone() });
                    }
                }
            }
        }

        Ok(sharding)
    }

    /// Creates a new _fully-replicated_ [`Sharding`] for an array with rank `rank`. All dimensions in the resulting
    /// sharding are going to be [`ShardingDimension::Replicated`], meaning that a copy of the full array will be
    /// present on every device.
    #[inline]
    pub fn replicated(mesh: LogicalMesh, rank: usize) -> Self {
        Self {
            mesh,
            dimensions: vec![ShardingDimension::Replicated; rank],
            unreduced_axes: BTreeSet::new(),
            unreduced_kind: UnreducedKind::Sum,
            reduced_axes: BTreeSet::new(),
            varying_manual_axes: BTreeSet::new(),
        }
    }

    /// Returns the sharding of a scalar coefficient applied to a value with this sharding. The coefficient shares
    /// the value's manual variation and is reduced over every reduction axis, so it can scale partial sums without
    /// contributing a partial sum of its own.
    #[inline]
    pub fn scalar_coefficient(&self) -> Self {
        Self {
            reduced_axes: &self.reduced_axes | &self.unreduced_axes,
            varying_manual_axes: self.varying_manual_axes.clone(),
            ..Self::replicated(self.mesh.clone(), 0)
        }
    }

    /// Creates a new [`Sharding`] for an array with rank `rank` whose dimension `dimension` is sharded along the mesh
    /// axis named `axis_name` and whose other dimensions are all [`ShardingDimension::Replicated`]. When `dimension`
    /// is [`None`], the result is the _fully-replicated_ sharding that [`Self::replicated`] creates.
    ///
    /// # Errors
    ///
    /// Returns [`ShardingError::DimensionOutOfBounds`] when `dimension` is not smaller than `rank`, and the errors
    /// of [`Self::new`] otherwise (e.g., when `mesh` has no axis named `axis_name`).
    pub fn along(
        mesh: LogicalMesh,
        axis_name: &str,
        dimension: Option<usize>,
        rank: usize,
    ) -> Result<Self, ShardingError> {
        let mut dimensions = vec![ShardingDimension::Replicated; rank];
        if let Some(dimension) = dimension {
            *dimensions.get_mut(dimension).ok_or(ShardingError::DimensionOutOfBounds { dimension, rank })? =
                ShardingDimension::sharded([axis_name]);
        }
        Self::new(mesh, dimensions)
    }

    /// Returns the [`LogicalMesh`] that describes the device topology underlying this [`Sharding`] and gives meaning
    /// to every [`MeshAxis`](crate::arrays::MeshAxis) name stored in it. This is effectively the coordinate system for
    /// the rest of this struct. Every axis name mentioned in [`Self::dimensions`], [`Self::unreduced_axes`],
    /// [`Self::reduced_axes`], and [`Self::varying_manual_axes`] is resolved against this mesh.
    #[inline]
    pub fn mesh(&self) -> &LogicalMesh {
        &self.mesh
    }

    /// Returns the ranked per-array dimension [`Sharding`] partition assignments. This is the array-rank-indexed part
    /// of this sharding: `dimensions[i]` describes how the logical array dimension `i` is partitioned across the mesh.
    /// For example, on a mesh with axes `("data", "model")`, the [`dimensions`](Self::dimensions) assignment
    /// `[ShardingDimension::sharded(["data"]), ShardingDimension::replicated()]` means that the first array dimension
    /// is split across `"data"` while the second array dimension is replicated on every device. This field
    /// intentionally does not try to encode every mesh-related fact about the value. Mesh axes that matter
    /// semantically but do not correspond to a ranked array dimension are stored separately in
    /// [`Self::unreduced_axes`], [`Self::reduced_axes`], and [`Self::varying_manual_axes`].
    #[inline]
    pub fn dimensions(&self) -> &[ShardingDimension] {
        &self.dimensions
    }

    /// Returns the mesh axes along which values carry per-device partial results. This is the "a cross-device reduction
    /// still needs to happen" marker. An axis can disappear from [`Self::dimensions`] after a local computation
    /// reduces over the corresponding array dimension, but the value may still not be truly replicated; each shard can
    /// still hold a different partial result that must later be combined across that mesh axis. Concretely, imagine a
    /// mesh with axes `("data", "model")` and a value whose first tensor dimension is sharded by `"data"`. If a local
    /// computation then sums over a `"model"`-partitioned feature dimension, the resulting value may have no ranked
    /// dimension left that mentions `"model"`, yet each `"model"` shard still owns a different partial sum. Setting
    /// `unreduced_axes` to `["model"]` preserves that fact. This is why this field is needed even though the mesh axis
    /// no longer appears in [`Self::dimensions`]; without it, an axis that is absent from ranked dimensions would be
    /// indistinguishable from ordinary replication.
    #[inline]
    pub fn unreduced_axes(&self) -> &BTreeSet<String> {
        &self.unreduced_axes
    }

    /// Returns the [`UnreducedKind`] that combines the per-device values along [`Self::unreduced_axes`] into the
    /// logical value (e.g., [`UnreducedKind::Max`] for a value whose logical value is the maximum of the values that
    /// the devices along those axes hold). One kind covers every unreduced axis, as in JAX's
    /// [`PartitionSpec`](https://docs.jax.dev/en/latest/jax.sharding.html#jax.sharding.PartitionSpec), and it is
    /// [`UnreducedKind::Sum`] for a sharding without unreduced axes.
    #[inline]
    pub fn unreduced_kind(&self) -> UnreducedKind {
        self.unreduced_kind
    }

    /// Returns the mesh axes across which values are known to have already been reduced. This is the dual of
    /// [`Self::unreduced_axes`]. A reduced axis is computationally indistinguishable from a replicated one (every
    /// device holds the same data along it), and the marker records that the value was produced by a reduction across
    /// that axis, even though that fact no longer has a direct ranked-dimension representation. The two sets are also
    /// duals under transposition (i.e., the cotangent of a value that is unreduced along an axis is reduced along that
    /// axis, and vice versa), mirroring how [JAX's `PartitionSpec`](
    /// https://docs.jax.dev/en/latest/jax.sharding.html#jax.sharding.PartitionSpec) pairs `unreduced` with `reduced`.
    /// For [`MeshAxisType::Manual`] axes, the marker records that a manual mesh axis has already been consumed by a
    /// reduction inside a `shard_map` body: a concrete example is an output that is replicated in [`Self::dimensions`]
    /// but was produced by first summing across the active manual axis `"data"` inside the mapped computation, where
    /// `reduced_axes` being set to `["data"]` distinguishes "this value is already reduced across `data`" from both
    /// "this value is still unreduced across `data`" and "this axis was never relevant to the value".
    #[inline]
    pub fn reduced_axes(&self) -> &BTreeSet<String> {
        &self.reduced_axes
    }

    /// Returns the [`MeshAxisType::Manual`] mesh axes for which `shard_map` values are known to vary along. Unlike
    /// [`Self::dimensions`], this is not a placement description. It answers a typing question used while tracing
    /// `shard_map`: if we compared two otherwise identical devices that differ only along one of these axes, could this
    /// local value still be different? A concrete nested-`shard_map` example is an outer map that is manual over `"y"`
    /// and an inner map whose input sharding specifications additionally shard the value over manual axis `"x"`. Inside
    /// the inner body, the local array can still have the same rank and local shape as before, but it now semantically
    /// varies across both manual axes, and so the trace has `varying_manual_axes` set to `["y", "x"]`. This is needed
    /// because neither ranked sharding nor reduction-state fields can say whether a local value is uniform across the
    /// active manual shards. For example, constants created inside `shard_map` preserve [`Self::unreduced_axes`] and
    /// [`Self::reduced_axes`] but clear [`Self::varying_manual_axes`], because a constant does not vary from shard to
    /// shard even when it is traced under manual axes.
    #[inline]
    pub fn varying_manual_axes(&self) -> &BTreeSet<String> {
        &self.varying_manual_axes
    }

    /// Returns the rank (i.e., number of dimensions) of this [`Sharding`].
    #[inline]
    pub fn rank(&self) -> usize {
        self.dimensions.len()
    }

    /// Returns whether this [`Sharding`] references any [`MeshAxisType::Auto`] mesh axis, either in one
    /// of its dimension placements or in one of its reduction-state sets (i.e., [`Self::unreduced_axes`] and
    /// [`Self::reduced_axes`]). Operations that accept explicitly requested output shardings use this function to
    /// reject requests that constrain auto axes, whose placement is owned by the partitioner.
    pub fn references_auto_axis(&self) -> bool {
        let placement_auto = self.dimensions.iter().any(|dimension| {
            matches!(dimension, ShardingDimension::Sharded(axis_names)
                if axis_names.iter().any(|name| self.mesh.axis_type(name) == Some(MeshAxisType::Auto)))
        });
        let set_auto =
            |axes: &BTreeSet<String>| axes.iter().any(|name| self.mesh.axis_type(name) == Some(MeshAxisType::Auto));
        placement_auto || set_auto(&self.unreduced_axes) || set_auto(&self.reduced_axes)
    }

    /// Returns whether this [`Sharding`] places a full copy of the array on every device of its mesh and carries no
    /// auxiliary axis state, meaning that every entry of [`Self::dimensions`] is [`ShardingDimension::Replicated`] and
    /// [`Self::unreduced_axes`], [`Self::reduced_axes`], and [`Self::varying_manual_axes`] are all empty. Shardings
    /// that carry reduction or manual-axis metadata are deliberately _not_ replicated even when all of their ranked
    /// dimensions are. Those markers record cross-device facts (i.e., a pending reduction, a completed one, or
    /// per-shard variation under `shard_map`) that a partitioner still has to act on, so treating them as plain
    /// replication would silently drop that obligation. [`ShardingDimension::Unconstrained`] is likewise not
    /// replicated, because it defers the placement decision to the partitioner instead of fixing it to replication.
    #[inline]
    pub fn is_replicated(&self) -> bool {
        self.dimensions.iter().all(|dimension| matches!(dimension, ShardingDimension::Replicated))
            && self.unreduced_axes.is_empty()
            && self.reduced_axes.is_empty()
            && self.varying_manual_axes.is_empty()
    }

    /// Returns the names of explicit and manual mesh axes that count as replicated for placement, in mesh order.
    /// This list excludes axes assigned to a dimension and axes marked as reduced or unreduced. Manual variation is
    /// a typing fact, so a varying manual axis remains in the list when it has no dimension assignment or reduction
    /// marker. See [`Self::distinguishes_shards_along`] for the roles that distinguish shard contributions.
    pub fn replicated_axes(&self) -> Vec<&str> {
        let mut used_axes = HashSet::new();
        for dimension in &self.dimensions {
            if let ShardingDimension::Sharded(axis_names) = dimension {
                used_axes.extend(axis_names.iter().map(String::as_str));
            }
        }
        used_axes.extend(self.unreduced_axes.iter().map(String::as_str));
        used_axes.extend(self.reduced_axes.iter().map(String::as_str));
        self.mesh
            .axes()
            .iter()
            .filter_map(|axis| {
                let axis_name = axis.name();
                (matches!(self.mesh.axis_type(axis_name), Some(MeshAxisType::Explicit | MeshAxisType::Manual))
                    && !used_axes.contains(axis_name))
                .then_some(axis_name)
            })
            .collect()
    }

    /// Returns whether any dimension of this [`Sharding`] is sharded along the mesh axis named `axis_name`, including
    /// when that axis has size one. Use [`Self::distinguishes_shards_along`] to also include pending reductions and
    /// manual variation.
    #[inline]
    pub fn splits_along(&self, axis_name: &str) -> bool {
        self.dimensions.iter().any(|dimension| match dimension {
            ShardingDimension::Sharded(axis_names) => axis_names.iter().any(|name| name == axis_name),
            ShardingDimension::Replicated | ShardingDimension::Unconstrained => false,
        })
    }

    /// Returns whether this [`Sharding`] describes one logical value per slice. Any unreduced axis retains pending
    /// reduction state, even if it has size one. A varying manual axis can give a slice multiple values only if it has
    /// more than one coordinate and does not split a dimension.
    #[inline]
    pub fn holds_one_value_per_slice(&self) -> bool {
        self.unreduced_axes.is_empty()
            && self
                .varying_manual_axes
                .iter()
                .all(|axis| self.mesh.axis_size(axis).unwrap_or(1) == 1 || self.splits_along(axis))
    }

    /// Returns whether this [`Sharding`] distinguishes shards along the mesh axis named `axis_name`. A dimension split,
    /// an unreduced axis, or manual variation declares a distinction, including along a size-one axis. An axis marked
    /// only as reduced holds replicas of the completed contribution with the other coordinates fixed.
    #[inline]
    pub fn distinguishes_shards_along(&self, axis_name: &str) -> bool {
        self.splits_along(axis_name)
            || self.unreduced_axes.contains(axis_name)
            || self.varying_manual_axes.contains(axis_name)
    }

    /// Returns the partition index for the provided array dimension that is owned by the device at the provided
    /// mesh coordinates. Each dimension of a sharded array is partitioned independently; a device's full shard is the
    /// intersection of its per-dimension partitions. For example, with sharding `[Sharded(["x"]), Sharded(["y"])]` on
    /// a `2×2` mesh, the device at `(x=1, y=0)` owns partition `1` of dimension `0` (i.e., the second row-band) and
    /// partition `0` of dimension `1` (i.e., the first column-band). Together these identify the rectangular tile that
    /// device holds.
    ///
    /// The returned index is computed as follows:
    ///   - [`ShardingDimension::Replicated`] and [`ShardingDimension::Unconstrained`] always have partition index `0`,
    ///     since every device holds the full extent of that dimension.
    ///   - [`ShardingDimension::Sharded`] results in the row-major linearization of the device's mesh coordinates along
    ///     the sharding axes. For example, given `Sharded(["data", "model"])` where `data` has size `4` and `model` has
    ///     size `2`, a device at mesh coordinates `(data=2, model=1)` maps to partition index `2 * 2 + 1 = 5`.
    pub fn partition_index(&self, dimension: usize, device_mesh_coordinates: &[usize]) -> Result<usize, ShardingError> {
        let sharding_dimension = self
            .dimensions
            .get(dimension)
            .ok_or(ShardingError::DimensionOutOfBounds { dimension, rank: self.rank() })?;
        match sharding_dimension {
            ShardingDimension::Replicated | ShardingDimension::Unconstrained => Ok(0),
            ShardingDimension::Sharded(axis_names) => axis_names.iter().try_fold(0usize, |index, axis_name| {
                let axis_index = self
                    .mesh
                    .axis_index(axis_name)
                    .ok_or_else(|| ShardingError::UnknownMeshAxisName { name: axis_name.clone() })?;
                Ok(index * self.mesh.axes()[axis_index].size() + device_mesh_coordinates[axis_index])
            }),
        }
    }

    /// Returns the local placement inside a region binding `manual_axes`. Dimension assignments over those axes
    /// become variation facts, while outer placements and reduction state remain unchanged. Shapes must be localized
    /// separately by the region boundary. This function does not move data or change dimension sizes.
    pub fn local_sharding(&self, manual_axes: &[String]) -> Result<Self, ShardingError> {
        for axis in manual_axes {
            if self.mesh.axis_type(axis) != Some(MeshAxisType::Manual) {
                return Err(ShardingError::ExpectedManualMeshAxis { name: axis.clone() });
            }
        }

        let mut varying = self.varying_manual_axes.clone();
        let dimensions = self
            .dimensions
            .iter()
            .map(|dimension| match dimension {
                ShardingDimension::Sharded(axes) => {
                    let remaining = axes
                        .iter()
                        .filter(|axis| {
                            if manual_axes.contains(axis) {
                                varying.insert((*axis).clone());
                                false
                            } else {
                                true
                            }
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    if remaining.is_empty() {
                        ShardingDimension::Replicated
                    } else {
                        ShardingDimension::Sharded(remaining)
                    }
                }
                dimension => dimension.clone(),
            })
            .collect();

        self.with_dimensions(dimensions)?.with_varying_manual_axes(varying)
    }

    /// Returns this [`Sharding`] over its mesh without the mesh axes `axis_names`, which are also removed from its
    /// dimension placements, reduction state, and manual variation. A dimension that is split only along removed axes
    /// becomes replicated, and a pending reduction keeps its kind unless all of its axes are removed. Names that are
    /// not axes of the mesh are ignored. This is the sharding as it reads where something else owns those axes (e.g.,
    /// a constraint inside a region that binds them as manual axes).
    pub fn without_mesh_axes(&self, axis_names: &[String]) -> Result<Self, ShardingError> {
        let retain = |name: &String| !axis_names.contains(name);
        let mesh = LogicalMesh::new(
            self.mesh
                .axes()
                .iter()
                .filter(|axis| !axis_names.iter().any(|name| name == axis.name()))
                .cloned()
                .collect(),
        )?;
        let dimensions = self
            .dimensions
            .iter()
            .map(|dimension| match dimension {
                ShardingDimension::Sharded(names) => {
                    let names = names.iter().filter(|name| retain(name)).cloned().collect::<Vec<_>>();
                    if names.is_empty() { ShardingDimension::Replicated } else { ShardingDimension::Sharded(names) }
                }
                dimension => dimension.clone(),
            })
            .collect();
        let sharding = Self::new(mesh, dimensions)?
            .with_unreduced_axes(self.unreduced_axes.iter().filter(|name| retain(name)).cloned())?;
        let unreduced_kind = if sharding.unreduced_axes.is_empty() { UnreducedKind::Sum } else { self.unreduced_kind };
        sharding
            .with_unreduced_kind(unreduced_kind)?
            .with_reduced_axes(self.reduced_axes.iter().filter(|name| retain(name)).cloned())?
            .with_varying_manual_axes(self.varying_manual_axes.iter().filter(|name| retain(name)).cloned())
    }

    /// Returns this [`Sharding`] re-expressed over `mesh`, which must have the same topology as [`Self::mesh`] (refer
    /// to [`LogicalMesh::has_same_topology`]), with the same placement, reduction state, and manual variation, which
    /// are then interpreted with the axis types of `mesh` and revalidated against them (e.g., manual variation is only
    /// valid along axes that `mesh` types as [`Manual`](MeshAxisType::Manual)). Since the devices of a topology do not
    /// depend on axis types, a value placed by this sharding is placed by the returned one too.
    pub fn with_mesh(&self, mesh: LogicalMesh) -> Result<Self, ShardingError> {
        if !self.mesh.has_same_topology(&mesh) {
            return Err(ShardingError::MeshMismatch { expected: self.mesh.clone(), actual: mesh });
        }
        Self::new(mesh, self.dimensions.clone())?
            .with_unreduced_axes(self.unreduced_axes.clone())?
            .with_unreduced_kind(self.unreduced_kind)?
            .with_reduced_axes(self.reduced_axes.clone())?
            .with_varying_manual_axes(self.varying_manual_axes.clone())
    }

    /// Returns this [`Sharding`] re-expressed over `mesh`, which must have the axes of [`Self::mesh`] in the same
    /// order with the same names and types, some of which may have another size (e.g., a mesh restricted to some of
    /// its devices), with the same placement, reduction state, and manual variation. Unlike [`Self::with_mesh`], which
    /// requires the same topology, this changes the shards of a dimension that is split along a resized axis. A value
    /// placed by this sharding is therefore placed by the returned one only where no dimension is split along such an
    /// axis.
    pub fn with_resized_mesh(&self, mesh: LogicalMesh) -> Result<Self, ShardingError> {
        let has_same_axes = self.mesh.axes().len() == mesh.axes().len()
            && self
                .mesh
                .axes()
                .iter()
                .zip(mesh.axes())
                .all(|(left, right)| left.name() == right.name() && left.r#type() == right.r#type());
        if !has_same_axes {
            return Err(ShardingError::MeshMismatch { expected: self.mesh.clone(), actual: mesh });
        }
        Self::new(mesh, self.dimensions.clone())?
            .with_unreduced_axes(self.unreduced_axes.clone())?
            .with_unreduced_kind(self.unreduced_kind)?
            .with_reduced_axes(self.reduced_axes.clone())?
            .with_varying_manual_axes(self.varying_manual_axes.clone())
    }

    /// Returns this [`Sharding`] with its per-array dimension assignments replaced by `dimensions`, while preserving
    /// its mesh and auxiliary axis state. The resulting sharding is revalidated against all preserved axis sets.
    pub fn with_dimensions(&self, dimensions: Vec<ShardingDimension>) -> Result<Self, ShardingError> {
        let mut sharding = Self::new(self.mesh.clone(), dimensions)?;
        for axis_name in self.unreduced_axes.iter().chain(&self.reduced_axes) {
            if sharding.splits_along(axis_name) {
                return Err(ShardingError::DuplicateMeshAxisName { name: axis_name.clone() });
            }
        }
        sharding.unreduced_axes = self.unreduced_axes.clone();
        sharding.unreduced_kind = self.unreduced_kind;
        sharding.reduced_axes = self.reduced_axes.clone();
        sharding.varying_manual_axes = self.varying_manual_axes.clone();
        Ok(sharding)
    }

    /// Returns this [`Sharding`] with its [`Unconstrained`](ShardingDimension::Unconstrained) dimensions replicated
    /// (refer to [`Self::dimensions_with_unconstrained_replicated`]). This is the sharding of a value that is stored
    /// with this sharding, because a placement reads an unconstrained dimension as replicated.
    #[inline]
    pub fn with_unconstrained_dimensions_replicated(&self) -> Self {
        Self { dimensions: self.dimensions_with_unconstrained_replicated(), ..self.clone() }
    }

    /// Returns the [`Self::dimensions`] of this [`Sharding`] with every
    /// [`Unconstrained`](ShardingDimension::Unconstrained) dimension replaced by a
    /// [`Replicated`](ShardingDimension::Replicated) one.
    #[inline]
    pub fn dimensions_with_unconstrained_replicated(&self) -> Vec<ShardingDimension> {
        self.dimensions
            .iter()
            .map(|dimension| match dimension {
                ShardingDimension::Unconstrained => ShardingDimension::Replicated,
                dimension => dimension.clone(),
            })
            .collect()
    }

    /// Returns this [`Sharding`] with its unreduced mesh axes replaced by `unreduced_axes`. Use this when the
    /// sharding carries partial results along mesh axes that still need cross-device reduction. The
    /// [`Self::unreduced_kind`] is kept, unless `unreduced_axes` is empty, in which case it becomes
    /// [`UnreducedKind::Sum`].
    pub fn with_unreduced_axes<A: Into<String>, I: IntoIterator<Item = A>>(
        mut self,
        unreduced_axes: I,
    ) -> Result<Self, ShardingError> {
        let unreduced_axes = unreduced_axes.into_iter().map(Into::into).collect::<BTreeSet<_>>();
        for axis_name in &unreduced_axes {
            if self.mesh.axis_index(axis_name).is_none() {
                return Err(ShardingError::UnknownMeshAxisName { name: axis_name.clone() });
            }
            if self.splits_along(axis_name) || self.reduced_axes.contains(axis_name) {
                return Err(ShardingError::DuplicateMeshAxisName { name: axis_name.clone() });
            }
            if self.varying_manual_axes.contains(axis_name) {
                return Err(ShardingError::ConflictingVaryingAndUnreducedMeshAxis { name: axis_name.clone() });
            }
        }
        if unreduced_axes.is_empty() {
            self.unreduced_kind = UnreducedKind::Sum;
        }
        self.unreduced_axes = unreduced_axes;
        Ok(self)
    }

    /// Returns this [`Sharding`] with its [`Self::unreduced_kind`] replaced by `unreduced_kind`. Set the unreduced
    /// axes first (e.g., with [`Self::with_unreduced_axes`]), because a sharding without unreduced axes only admits
    /// [`UnreducedKind::Sum`] and this function returns [`ShardingError::UnreducedKindWithoutUnreducedAxes`] otherwise.
    pub fn with_unreduced_kind(mut self, unreduced_kind: UnreducedKind) -> Result<Self, ShardingError> {
        if self.unreduced_axes.is_empty() && unreduced_kind != UnreducedKind::Sum {
            return Err(ShardingError::UnreducedKindWithoutUnreducedAxes { kind: unreduced_kind });
        }
        self.unreduced_kind = unreduced_kind;
        Ok(self)
    }

    /// Returns this [`Sharding`] with its reduced mesh axes replaced by `reduced_axes`.
    pub fn with_reduced_axes<A: Into<String>, I: IntoIterator<Item = A>>(
        mut self,
        reduced_axes: I,
    ) -> Result<Self, ShardingError> {
        let reduced_axes = reduced_axes.into_iter().map(Into::into).collect::<BTreeSet<_>>();
        for axis_name in &reduced_axes {
            if self.mesh.axis_index(axis_name).is_none() {
                return Err(ShardingError::UnknownMeshAxisName { name: axis_name.clone() });
            }
            if self.splits_along(axis_name) || self.unreduced_axes.contains(axis_name) {
                return Err(ShardingError::DuplicateMeshAxisName { name: axis_name.clone() });
            }
            if self.varying_manual_axes.contains(axis_name) {
                return Err(ShardingError::ConflictingVaryingAndReducedMeshAxis { name: axis_name.clone() });
            }
        }
        self.reduced_axes = reduced_axes;
        Ok(self)
    }

    /// Returns this [`Sharding`] with its varying manual mesh axes replaced by `varying_manual_axes`.
    pub fn with_varying_manual_axes<A: Into<String>, I: IntoIterator<Item = A>>(
        mut self,
        varying_manual_axes: I,
    ) -> Result<Self, ShardingError> {
        self.set_varying_manual_axes(varying_manual_axes)?;
        Ok(self)
    }

    /// Replaces this [`Sharding`]'s varying manual mesh axes with `varying_manual_axes` after validating the
    /// replacement. If validation fails, this sharding remains unchanged.
    pub fn set_varying_manual_axes<A: Into<String>, I: IntoIterator<Item = A>>(
        &mut self,
        varying_manual_axes: I,
    ) -> Result<(), ShardingError> {
        let varying_manual_axes = varying_manual_axes.into_iter().map(Into::into).collect::<BTreeSet<_>>();
        for axis_name in &varying_manual_axes {
            self.validate_varying_manual_axis(axis_name)?;
        }
        self.varying_manual_axes = varying_manual_axes;
        Ok(())
    }

    /// Adds `varying_manual_axes` to this [`Sharding`]'s varying manual mesh axes after validating every addition.
    /// If validation fails, this sharding remains unchanged.
    pub fn extend_varying_manual_axes<A: Into<String>, I: IntoIterator<Item = A>>(
        &mut self,
        varying_manual_axes: I,
    ) -> Result<(), ShardingError> {
        let varying_manual_axes = varying_manual_axes.into_iter().map(Into::into).collect::<Vec<_>>();
        for axis_name in &varying_manual_axes {
            if !self.varying_manual_axes.contains(axis_name) {
                self.validate_varying_manual_axis(axis_name)?;
            }
        }
        self.varying_manual_axes.extend(varying_manual_axes);
        Ok(())
    }

    /// Clears this [`Sharding`]'s varying manual mesh axes.
    #[inline]
    pub fn clear_varying_manual_axes(&mut self) {
        self.varying_manual_axes.clear();
    }

    /// Returns the [`Sharding`] that reverse mode cotangents of values sharded like this one carry. It swaps
    /// [`Self::unreduced_axes`] with [`Self::reduced_axes`] and keeps all other state unchanged. The cotangent of a
    /// value that still carries per-device partial results along an axis is the same value on every device along that
    /// axis (i.e., marked reduced), while the cotangent of an already-reduced value carries per-device partial results
    /// that still need a reduction (i.e., marked unreduced). The swap is an **involution**, so that
    /// `sharding.cotangent()?.cotangent()?` recovers `sharding`.
    ///
    /// Only sums have this duality, so the cotangent of a sharding whose [`Self::unreduced_kind`] is not
    /// [`UnreducedKind::Sum`] is undefined and this function returns [`ShardingError::UndefinedUnreducedCotangent`]
    /// for it, as JAX's `PartitionSpec.to_ct_spec` does. The unreduced axes of a cotangent are always sums.
    #[inline]
    pub fn cotangent(&self) -> Result<Self, ShardingError> {
        if self.unreduced_kind != UnreducedKind::Sum {
            return Err(ShardingError::UndefinedUnreducedCotangent { kind: self.unreduced_kind });
        }
        Ok(Self {
            unreduced_axes: self.reduced_axes.clone(),
            reduced_axes: self.unreduced_axes.clone(),
            ..self.clone()
        })
    }

    /// Returns a [`Sharding`] with all of its [`MeshAxisType::Auto`] mesh axes removed.
    pub fn without_auto_axes(&self) -> Self {
        let dimensions = self
            .dimensions
            .iter()
            .map(|dimension| match dimension {
                ShardingDimension::Replicated => ShardingDimension::Replicated,
                ShardingDimension::Unconstrained => ShardingDimension::Unconstrained,
                ShardingDimension::Sharded(axis_names) => {
                    let axis_names = axis_names
                        .iter()
                        .filter(|name| {
                            matches!(self.mesh.axis_type(name), Some(MeshAxisType::Explicit | MeshAxisType::Manual))
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    if axis_names.is_empty() {
                        ShardingDimension::Replicated
                    } else {
                        ShardingDimension::Sharded(axis_names)
                    }
                }
            })
            .collect();
        let unreduced_axes = self
            .unreduced_axes
            .iter()
            .filter(|name| matches!(self.mesh.axis_type(name), Some(MeshAxisType::Explicit | MeshAxisType::Manual)))
            .cloned()
            .collect();
        let reduced_axes = self
            .reduced_axes
            .iter()
            .filter(|name| matches!(self.mesh.axis_type(name), Some(MeshAxisType::Explicit | MeshAxisType::Manual)))
            .cloned()
            .collect();
        Self { dimensions, unreduced_axes, reduced_axes, ..self.clone() }.with_canonical_unreduced_kind()
    }

    /// Returns a [`Sharding`] with every [`MeshAxisType::Manual`] mesh axis removed from its reduction state (i.e.,
    /// from [`Self::unreduced_axes`] and [`Self::reduced_axes`]), keeping its dimension placements and varying manual
    /// axes unchanged. A [`Reshard`](crate::Reshard) target may only name [`MeshAxisType::Explicit`] mesh axes, and
    /// resharding carries the manual reduction state of its input over to its output rather than taking it from the
    /// target. Code that reshards a value onto the full type of another value therefore requests this projection of
    /// that type's sharding: the manual reduction state it drops is already carried by the value being resharded,
    /// while any remaining state is a genuine redistribution request.
    pub fn without_manual_reduction_axes(&self) -> Self {
        let is_not_manual = |name: &&String| self.mesh.axis_type(name) != Some(MeshAxisType::Manual);
        let unreduced_axes = self.unreduced_axes.iter().filter(is_not_manual).cloned().collect();
        let reduced_axes = self.reduced_axes.iter().filter(is_not_manual).cloned().collect();
        Self { unreduced_axes, reduced_axes, ..self.clone() }.with_canonical_unreduced_kind()
    }

    /// Returns a [`Sharding`] with every [`MeshAxisType::Auto`] mesh axis removed from its reduction state (i.e.,
    /// from [`Self::unreduced_axes`] and [`Self::reduced_axes`]), keeping its dimension placements, including their
    /// splits along auto mesh axes, and its varying manual axes unchanged, unlike [`Self::without_auto_axes`], which
    /// also drops those splits. Types never record reduction state over auto mesh axes, so no value of a program
    /// carries it: a backend completes such a pending reduction where an argument enters its entry function, and a
    /// completed-reduction marker states nothing about the buffers. This is therefore the sharding with which the body
    /// of a function holds an input that arrives with this sharding (e.g., with an input sharding override), and with
    /// which every output that returns that input holds it.
    pub fn without_auto_reduction_axes(&self) -> Self {
        let is_not_auto = |name: &&String| self.mesh.axis_type(name) != Some(MeshAxisType::Auto);
        let unreduced_axes = self.unreduced_axes.iter().filter(is_not_auto).cloned().collect();
        let reduced_axes = self.reduced_axes.iter().filter(is_not_auto).cloned().collect();
        Self { unreduced_axes, reduced_axes, ..self.clone() }.with_canonical_unreduced_kind()
    }

    /// Returns a [`Sharding`] with the provided [`ShardingDimension`] inserted at dimension `index`, shifting all
    /// subsequent dimensions one position to the right. Batching rules use this to extend an explicit output sharding
    /// with an entry for a newly introduced batch dimension. The resulting sharding is revalidated, and so inserting
    /// a [`ShardingDimension::Sharded`] entry that references unknown or already-used mesh axes fails. Batching rules
    /// insert batch dimensions through [`Self::batched`], which reports [`BatchingError`](crate::BatchingError)s.
    pub fn with_inserted_dimension(&self, index: usize, dimension: ShardingDimension) -> Result<Self, ShardingError> {
        if index > self.dimensions.len() {
            return Err(ShardingError::DimensionOutOfBounds { dimension: index, rank: self.rank() });
        }
        let mut dimensions = self.dimensions.clone();
        dimensions.insert(index, dimension);
        Self::new(self.mesh.clone(), dimensions)?
            .with_unreduced_axes(self.unreduced_axes.clone())?
            .with_unreduced_kind(self.unreduced_kind)?
            .with_reduced_axes(self.reduced_axes.clone())?
            .with_varying_manual_axes(self.varying_manual_axes.clone())
    }

    /// Returns a [`Sharding`] projected through an array broadcast. Each input dimension `i` is moved to output
    /// dimension `output_dimensions[i]`, while every output dimension not named by the mapping is replicated.
    /// The mesh and the unreduced, reduced, and varying-manual axis sets are preserved.
    ///
    /// # Parameters
    ///
    ///   - `output_rank`: Rank of the broadcast output.
    ///   - `output_dimensions`: Output dimension corresponding to each input dimension. Its length must equal this
    ///     sharding's rank, and its entries must be distinct and less than `output_rank`.
    pub fn with_broadcasted_dimensions(
        &self,
        output_rank: usize,
        output_dimensions: &[usize],
    ) -> Result<Self, ShardingError> {
        if output_dimensions.len() != self.rank() {
            return Err(ShardingError::BroadcastAxisCountMismatch {
                expected: self.rank(),
                actual: output_dimensions.len(),
            });
        }
        let mut dimensions = vec![ShardingDimension::Replicated; output_rank];
        let mut mapped = vec![false; output_rank];
        for (input_dimension, output_dimension) in output_dimensions.iter().copied().enumerate() {
            if output_dimension >= output_rank {
                return Err(ShardingError::BroadcastDimensionOutOfBounds {
                    dimension: output_dimension,
                    rank: output_rank,
                });
            }
            if mapped[output_dimension] {
                return Err(ShardingError::DuplicateBroadcastDimension { dimension: output_dimension });
            }
            mapped[output_dimension] = true;
            dimensions[output_dimension] = self.dimensions[input_dimension].clone();
        }
        Self::new(self.mesh.clone(), dimensions)?
            .with_unreduced_axes(self.unreduced_axes.clone())?
            .with_unreduced_kind(self.unreduced_kind)?
            .with_reduced_axes(self.reduced_axes.clone())?
            .with_varying_manual_axes(self.varying_manual_axes.clone())
    }

    /// Returns a [`Sharding`] with its `index`-th dimension removed, shifting subsequent dimensions one position to the
    /// left. This is the sharding analogue of [`ArrayType::without_dimension`](crate::ArrayType::without_dimension).
    /// The reduction axis sets and the manual variation are unchanged. A dimension sharded over
    /// [`MeshAxisType::Manual`] axes is dropped together with that placement, which adds no variation: a dimension can
    /// only name a manual axis where no enclosing manual region binds it (a local dimension of such a region cannot
    /// name it), and there the axis only describes how the value is distributed, as for a batch placement (refer to
    /// [`Sharding::batched`]). A dimension sharded over a non-manual (e.g., a [`MeshAxisType::Explicit`]) axis cannot
    /// be dropped structurally (that would silently discard an explicit placement that only a reduction or collective
    /// can remove), and yields a [`ShardingError::NonManualShardedDimensionRemoval`]. [`ShardingDimension::Replicated`]
    /// and [`ShardingDimension::Unconstrained`] entries are dropped without any further effect.
    pub fn without_dimension(&self, index: usize) -> Result<Self, ShardingError> {
        if index >= self.dimensions.len() {
            return Err(ShardingError::DimensionOutOfBounds { dimension: index, rank: self.rank() });
        }
        let mut dimensions = self.dimensions.clone();
        if let ShardingDimension::Sharded(axis_names) = dimensions.remove(index)
            && let Some(axis_name) = axis_names
                .into_iter()
                .find(|axis_name| self.mesh.axis_type(axis_name) != Some(MeshAxisType::Manual))
        {
            return Err(ShardingError::NonManualShardedDimensionRemoval { dimension: index, name: axis_name });
        }
        Self::new(self.mesh.clone(), dimensions)?
            .with_unreduced_axes(self.unreduced_axes.clone())?
            .with_unreduced_kind(self.unreduced_kind)?
            .with_reduced_axes(self.reduced_axes.clone())?
            .with_varying_manual_axes(self.varying_manual_axes.clone())
    }

    /// Returns `true` if this [`Sharding`] and `other`, which must share this sharding's mesh, disagree on any state
    /// that involves an [`Explicit`](MeshAxisType::Explicit) mesh axis: a per-dimension placement entry that differs
    /// while either side shards that dimension over an explicit axis, or an [`unreduced`](Self::unreduced_axes) /
    /// [`reduced`](Self::reduced_axes) axis set whose symmetric difference contains an explicit axis. Differences
    /// confined to [`Manual`](MeshAxisType::Manual) axes, [`Auto`](MeshAxisType::Auto) axes, and any
    /// [`varying_manual_axes`](Self::varying_manual_axes) differences are ignored. This function is used by the
    /// operations that need to determine whether explicit-axis state conflicts (e.g., dynamic slice updating).
    pub fn conflicts_on_explicit_axes_with(&self, other: &Sharding) -> bool {
        if self.dimensions.len() != other.dimensions.len() {
            return true;
        }
        for (left, right) in self.dimensions.iter().zip(&other.dimensions) {
            if left != right && (left.has_explicit_axis(&self.mesh) || right.has_explicit_axis(&self.mesh)) {
                return true;
            }
        }
        let symmetric_difference_contains_explicit = |left: &BTreeSet<String>, right: &BTreeSet<String>| {
            left.symmetric_difference(right)
                .any(|name| self.mesh.axis_type(name) == Some(MeshAxisType::Explicit))
        };
        let is_explicit = |name: &String| self.mesh.axis_type(name) == Some(MeshAxisType::Explicit);
        symmetric_difference_contains_explicit(&self.unreduced_axes, &other.unreduced_axes)
            || symmetric_difference_contains_explicit(&self.reduced_axes, &other.reduced_axes)
            || (self.unreduced_kind != other.unreduced_kind
                && self.unreduced_axes.iter().chain(&other.unreduced_axes).any(is_explicit))
    }

    /// Returns this [`Sharding`] with its [`Self::unreduced_kind`] reset to [`UnreducedKind::Sum`] when it has no
    /// unreduced axes, which keeps the kind canonical after a projection removes unreduced axes.
    fn with_canonical_unreduced_kind(mut self) -> Self {
        if self.unreduced_axes.is_empty() {
            self.unreduced_kind = UnreducedKind::Sum;
        }
        self
    }

    /// Validates that `axis_name` can be used as a varying manual mesh axis in this [`Sharding`].
    fn validate_varying_manual_axis(&self, axis_name: &str) -> Result<(), ShardingError> {
        if self.mesh.axis_index(axis_name).is_none() {
            return Err(ShardingError::UnknownMeshAxisName { name: axis_name.to_string() });
        }
        if self.mesh.axis_type(axis_name) != Some(MeshAxisType::Manual) {
            return Err(ShardingError::ExpectedManualMeshAxis { name: axis_name.to_string() });
        }
        if self.unreduced_axes.contains(axis_name) {
            return Err(ShardingError::ConflictingVaryingAndUnreducedMeshAxis { name: axis_name.to_string() });
        }
        if self.reduced_axes.contains(axis_name) {
            return Err(ShardingError::ConflictingVaryingAndReducedMeshAxis { name: axis_name.to_string() });
        }
        Ok(())
    }

    /// Returns the number of sequence records nested inside this [`Sharding`] in its serialized form.
    pub(crate) fn record_count(&self) -> usize {
        let sharded_axis_records = self
            .dimensions
            .iter()
            .map(|dimension| match dimension {
                ShardingDimension::Sharded(axes) => axes.len(),
                ShardingDimension::Replicated | ShardingDimension::Unconstrained => 0,
            })
            .sum::<usize>();
        self.mesh.axes().len()
            + self.dimensions.len()
            + sharded_axis_records
            + self.unreduced_axes.len()
            + self.reduced_axes.len()
            + self.varying_manual_axes.len()
    }
}

impl Display for Sharding {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        fn write_names<I, S>(formatter: &mut Formatter<'_>, names: I) -> std::fmt::Result
        where
            I: IntoIterator<Item = S>,
            S: AsRef<str>,
        {
            write!(formatter, "{{")?;
            write!(
                formatter,
                "{}",
                names.into_iter().map(|name| render_mesh_axis_name(name.as_ref())).collect::<Vec<_>>().join(", ")
            )?;
            write!(formatter, "}}")
        }

        write!(formatter, "{{mesh<{}>", self.mesh)?;

        write!(formatter, ", [")?;
        write!(formatter, "{}", self.dimensions.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "))?;
        write!(formatter, "]")?;

        if !self.unreduced_axes.is_empty() {
            write!(formatter, ", unreduced=")?;
            write_names(formatter, self.unreduced_axes.iter())?;
            if self.unreduced_kind != UnreducedKind::Sum {
                write!(formatter, ", unreduced_kind={}", self.unreduced_kind)?;
            }
        }

        if !self.reduced_axes.is_empty() {
            write!(formatter, ", reduced=")?;
            write_names(formatter, self.reduced_axes.iter())?;
        }

        if !self.varying_manual_axes.is_empty() {
            write!(formatter, ", varying_manual=")?;
            write_names(formatter, self.varying_manual_axes.iter())?;
        }

        write!(formatter, "}}")
    }
}

impl TryFrom<UncheckedSharding> for Sharding {
    type Error = ShardingError;

    #[inline]
    fn try_from(sharding: UncheckedSharding) -> Result<Self, Self::Error> {
        Self::new(sharding.mesh, sharding.dimensions)?
            .with_unreduced_axes(sharding.unreduced_axes)?
            .with_unreduced_kind(sharding.unreduced_kind)?
            .with_reduced_axes(sharding.reduced_axes)?
            .with_varying_manual_axes(sharding.varying_manual_axes)
    }
}

/// Unvalidated deserialization helper for [`Sharding`] that enforces [`Sharding::new`] and reduction-axis invariants.
/// A separate shadow struct is needed because [`Sharding`] validates axis membership, axis types, and mutual
/// disjointness across `mesh`, `dimensions`, and all three axis sets together while converting bounded `Vec<String>`
/// wire sequences into [`BTreeSet`]s.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UncheckedSharding {
    /// Logical device mesh.
    mesh: LogicalMesh,

    /// Placement of each array dimension, in dimension order.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    dimensions: Vec<ShardingDimension>,

    /// Mesh axes along which values remain unreduced.
    #[serde(deserialize_with = "deserialize_bounded_strings")]
    unreduced_axes: Vec<String>,

    /// Combination kind of the values along `unreduced_axes`.
    unreduced_kind: UnreducedKind,

    /// Mesh axes along which values are already reduced.
    #[serde(deserialize_with = "deserialize_bounded_strings")]
    reduced_axes: Vec<String>,

    /// Manual mesh axes along which values vary across devices.
    #[serde(deserialize_with = "deserialize_bounded_strings")]
    varying_manual_axes: Vec<String>,
}

/// Kind of reduction state that a [`Sharding`] records along a mesh axis. Besides placing dimensions, a sharding
/// records two sets of mesh axes along which the devices hold a value in a particular relation to its logical value:
/// [`Sharding::unreduced_axes`] and [`Sharding::reduced_axes`]. Code that treats both sets alike uses this enum to say
/// which one it refers to, and diagnostics display it as `unreduced` or `reduced` (e.g., a single
/// [`ShardMapError::ReductionStateMismatch`](crate::ShardMapError::ReductionStateMismatch) variant
/// reports a mismatch in either set).
///
/// For example, consider a scalar on a mesh with a single axis `x` of size `2`, inside a `shard_map` over `x`:
///
///   - If each device computes a partial sum over its own shard of some data, and those partial sums are `1` and `2`,
///     the scalar is _unreduced_ along `x`. Its logical value is `3`, which no single device holds.
///   - If the devices then add their partial sums together, both hold `3`, and the scalar is _reduced_ along `x`. Every
///     device holds the logical value, but the sharding still records that it came from a reduction along `x`, because
///     its cotangent is unreduced along `x` (i.e., [`Sharding::cotangent`] swaps the two sets).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReductionStateKind {
    /// State along the [`Sharding::unreduced_axes`] of a sharding, along which the devices hold summands of the value.
    Unreduced,

    /// State along the [`Sharding::reduced_axes`] of a sharding, along which the value is replicated but its cotangent
    /// is unreduced.
    Reduced,
}

impl Display for ReductionStateKind {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreduced => write!(formatter, "unreduced"),
            Self::Reduced => write!(formatter, "reduced"),
        }
    }
}

/// Reduction kind that combines the values that the devices hold along the [`Sharding::unreduced_axes`] of a sharding
/// into its logical value, mirroring JAX's [`UnreducedKind`](
/// https://docs.jax.dev/en/latest/jax.sharding.html#jax.sharding.PartitionSpec) and Shardy's reduction operation of
/// unreduced axes. For example, a scalar on a mesh with one axis `x` of size `2` whose devices hold `1` and `5` has
/// the logical value `6` when it is unreduced along `x` with kind [`Self::Sum`], and `5` with kind [`Self::Max`].
///
/// Only [`Self::Sum`] is linear, so operations follow JAX's rules for the other kinds: an operation that is linear in
/// its unreduced inputs (e.g., an addition or a multiplication by a value reduced along the same axes) accepts only
/// sums, an operation that commutes with the kind's reduction accepts that kind (e.g., a maximum of two values
/// unreduced with kind [`Self::Max`]), and structural operations (e.g., reshaping or slicing) keep any kind.
/// Reverse mode differentiation only supports sums. Refer to [`Sharding::cotangent`] for more information.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnreducedKind {
    /// The logical value is the sum of the values along the unreduced axes. This is the default kind.
    #[default]
    Sum,

    /// The logical value is the elementwise maximum of the values along the unreduced axes.
    Max,

    /// The logical value is the elementwise minimum of the values along the unreduced axes.
    Min,
}

impl Display for UnreducedKind {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sum => write!(formatter, "sum"),
            Self::Max => write!(formatter, "max"),
            Self::Min => write!(formatter, "min"),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::arrays::sharding::meshes::MeshAxis;

    use super::*;

    #[test]
    fn test_sharding_dimension() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("data", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        assert_eq!(ShardingDimension::replicated().to_string(), "{}");
        assert_eq!(ShardingDimension::unconstrained().to_string(), "{?}");
        assert_eq!(ShardingDimension::sharded(["x"]).to_string(), "{'x'}");
        assert_eq!(ShardingDimension::sharded(["x", "y"]).to_string(), "{'x', 'y'}");
        assert_eq!(ShardingDimension::sharded([r"path\to", "x'y"]).to_string(), r"{'path\\to', 'x\'y'}");
        assert_eq!(ShardingDimension::sharded(["x", "data"]).manual_axes(&mesh), vec!["x".to_string()]);
        assert!(ShardingDimension::sharded(["data"]).manual_axes(&mesh).is_empty());
        assert!(ShardingDimension::replicated().manual_axes(&mesh).is_empty());
        assert!(ShardingDimension::unconstrained().manual_axes(&mesh).is_empty());
    }

    #[test]
    fn test_sharding_dimension_has_explicit_axis() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        assert!(ShardingDimension::sharded(["x"]).has_explicit_axis(&mesh));
        assert!(ShardingDimension::sharded(["m", "x"]).has_explicit_axis(&mesh));
        assert!(!ShardingDimension::sharded(["m"]).has_explicit_axis(&mesh));
        assert!(!ShardingDimension::sharded(["a"]).has_explicit_axis(&mesh));
        assert!(!ShardingDimension::Replicated.has_explicit_axis(&mesh));
        assert!(!ShardingDimension::Unconstrained.has_explicit_axis(&mesh));
        assert!(!ShardingDimension::sharded(["unknown"]).has_explicit_axis(&mesh));
    }

    #[test]
    fn test_sharding_dimension_serialization() {
        for (dimension, json) in [
            (ShardingDimension::Replicated, r#""Replicated""#),
            (ShardingDimension::sharded(["x", "y"]), r#"{"Sharded":["x","y"]}"#),
            (ShardingDimension::Unconstrained, r#""Unconstrained""#),
        ] {
            let encoded = serde_json::to_string(&dimension).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<ShardingDimension>(&encoded).unwrap(), dimension);
        }
    }

    #[test]
    fn test_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("manual", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();

        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["data"]), ShardingDimension::replicated()])
                .unwrap()
                .with_reduced_axes(["manual"])
                .unwrap();
        assert_eq!(sharding.mesh, mesh.clone());
        assert_eq!(sharding.dimensions, vec![ShardingDimension::sharded(["data"]), ShardingDimension::replicated()]);
        assert_eq!(sharding.unreduced_axes, BTreeSet::new());
        assert_eq!(sharding.reduced_axes, BTreeSet::from(["manual".to_string()]));
        assert_eq!(sharding.varying_manual_axes, BTreeSet::new());
        assert_eq!(sharding.rank(), 2);
        assert_eq!(sharding.partition_index(0, &[0, 0]), Ok(0));
        assert_eq!(sharding.partition_index(0, &[2, 1]), Ok(2));
        assert_eq!(sharding.partition_index(0, &[3, 0]), Ok(3));
        assert_eq!(sharding.partition_index(1, &[0, 0]), Ok(0));
        assert_eq!(sharding.partition_index(1, &[3, 1]), Ok(0));
        assert_eq!(
            sharding.partition_index(2, &[0, 0]),
            Err(ShardingError::DimensionOutOfBounds { dimension: 2, rank: 2 })
        );
        assert_eq!(sharding.replicated_axes(), Vec::<&str>::new());
        assert!(!sharding.is_replicated());
        assert_eq!(
            sharding.to_string(),
            "{mesh<['data'=4:explicit, 'manual'=2:manual]>, [{'data'}, {}], reduced={'manual'}}",
        );

        let auto = Sharding::replicated(
            LogicalMesh::new(vec![MeshAxis::new("data", 4, MeshAxisType::Auto).unwrap()]).unwrap(),
            1,
        );
        let explicit = Sharding::replicated(
            LogicalMesh::new(vec![MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap()]).unwrap(),
            1,
        );
        assert_ne!(auto.to_string(), explicit.to_string());

        let replicated = Sharding::replicated(mesh.clone(), 3);
        assert_eq!(replicated.mesh, mesh);
        assert_eq!(
            replicated.dimensions,
            vec![ShardingDimension::replicated(), ShardingDimension::replicated(), ShardingDimension::replicated(),]
        );
        assert_eq!(replicated.unreduced_axes, BTreeSet::new());
        assert_eq!(replicated.reduced_axes, BTreeSet::new());
        assert_eq!(replicated.varying_manual_axes, BTreeSet::new());
        assert_eq!(replicated.rank(), 3);
        assert_eq!(replicated.partition_index(0, &[0, 0]), Ok(0));
        assert_eq!(replicated.partition_index(1, &[3, 1]), Ok(0));
        assert_eq!(replicated.partition_index(2, &[2, 0]), Ok(0));
        assert_eq!(
            replicated.partition_index(3, &[0, 0]),
            Err(ShardingError::DimensionOutOfBounds { dimension: 3, rank: 3 })
        );
        assert_eq!(replicated.replicated_axes(), Vec::from(["data", "manual"]));
        assert!(replicated.is_replicated());
        assert_eq!(replicated.to_string(), "{mesh<['data'=4:explicit, 'manual'=2:manual]>, [{}, {}, {}]}");

        assert!(Sharding::replicated(mesh.clone(), 0).is_replicated());
        assert!(Sharding::replicated(mesh.clone(), 2).is_replicated());
        assert!(!Sharding::new(mesh.clone(), vec![ShardingDimension::unconstrained()]).unwrap().is_replicated());

        // Reduction and manual-axis markers record cross-device obligations that a partitioner still has to act on,
        // so they are deliberately not replicated even though every ranked dimension is.
        assert!(!Sharding::replicated(mesh.clone(), 2).with_unreduced_axes(["data"]).unwrap().is_replicated());
        assert!(!Sharding::replicated(mesh.clone(), 2).with_reduced_axes(["data"]).unwrap().is_replicated());
        assert!(!Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["manual"]).unwrap().is_replicated());

        assert!(matches!(
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["z"])]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "z",
        ));
        assert!(matches!(
            Sharding::new(mesh.clone(), vec![ShardingDimension::Sharded(Vec::new())]),
            Err(ShardingError::EmptySharding { dimension }) if dimension == 0,
        ));
    }

    #[test]
    fn test_sharding_scalar_coefficient() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("batch", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("z", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let input = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["batch"])])
            .unwrap()
            .with_unreduced_axes(["x"])
            .unwrap()
            .with_reduced_axes(["y"])
            .unwrap()
            .with_varying_manual_axes(["z"])
            .unwrap();
        let expected = Sharding::replicated(mesh, 0)
            .with_reduced_axes(["x", "y"])
            .unwrap()
            .with_varying_manual_axes(["z"])
            .unwrap();
        assert_eq!(input.scalar_coefficient(), expected);
    }

    #[test]
    fn test_sharding_along() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap()]).unwrap();
        assert_eq!(
            Sharding::along(mesh.clone(), "data", Some(1), 2),
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["data"])]),
        );
        assert_eq!(Sharding::along(mesh.clone(), "data", None, 2), Ok(Sharding::replicated(mesh.clone(), 2)));
        assert_eq!(
            Sharding::along(mesh.clone(), "data", Some(2), 2),
            Err(ShardingError::DimensionOutOfBounds { dimension: 2, rank: 2 }),
        );
        assert_eq!(
            Sharding::along(mesh, "model", Some(0), 1),
            Err(ShardingError::UnknownMeshAxisName { name: "model".to_string() }),
        );
    }

    #[test]
    fn test_sharding_replicated_axes() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("reduced", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("varying", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::replicated(mesh, 1)
            .with_reduced_axes(["reduced"])
            .unwrap()
            .with_varying_manual_axes(["varying"])
            .unwrap();
        assert_eq!(sharding.replicated_axes(), vec!["varying"]);
    }

    #[test]
    fn test_sharding_holds_one_value_per_slice() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("unit", 1, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("tiles", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        assert!(replicated.holds_one_value_per_slice());
        assert!(replicated.clone().with_varying_manual_axes(["unit"]).unwrap().holds_one_value_per_slice());
        assert!(!replicated.clone().with_unreduced_axes(["unit"]).unwrap().holds_one_value_per_slice());
        assert!(!replicated.with_varying_manual_axes(["tiles"]).unwrap().holds_one_value_per_slice());

        let tiled = Sharding::along(mesh, "tiles", Some(0), 1).unwrap();
        assert!(tiled.with_varying_manual_axes(["unit", "tiles"]).unwrap().holds_one_value_per_slice());
    }

    #[test]
    fn test_sharding_distinguishes_shards_along() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("split", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("pending", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("completed", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("replica", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("manual", 1, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::along(mesh, "split", Some(0), 1)
            .unwrap()
            .with_unreduced_axes(["pending"])
            .unwrap()
            .with_reduced_axes(["completed"])
            .unwrap()
            .with_varying_manual_axes(["manual"])
            .unwrap();
        assert!(sharding.distinguishes_shards_along("split"));
        assert!(sharding.distinguishes_shards_along("pending"));
        assert!(sharding.distinguishes_shards_along("manual"));
        assert!(!sharding.distinguishes_shards_along("completed"));
        assert!(!sharding.distinguishes_shards_along("replica"));
        assert!(!sharding.distinguishes_shards_along("missing"));
    }

    #[test]
    fn test_sharding_local_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("outer", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::sharded(["x", "m"]), ShardingDimension::sharded(["outer"])],
        )
        .unwrap()
        .with_unreduced_axes(["r"])
        .unwrap();
        let local = sharding.local_sharding(&["m".to_string()]).unwrap();
        assert_eq!(
            local,
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["outer"]),])
                .unwrap()
                .with_unreduced_axes(["r"])
                .unwrap()
                .with_varying_manual_axes(["m"])
                .unwrap()
        );
        assert_eq!(local.local_sharding(&["m".to_string()]), Ok(local.clone()));
        assert_eq!(sharding.local_sharding(&[]), Ok(sharding.clone()));
        assert_eq!(
            sharding.local_sharding(&["x".to_string()]),
            Err(ShardingError::ExpectedManualMeshAxis { name: "x".to_string() })
        );
    }

    #[test]
    fn test_sharding_without_mesh_axes() {
        let axis = |name: &str, r#type: MeshAxisType| MeshAxis::new(name, 2, r#type).unwrap();
        let mesh = LogicalMesh::new(vec![
            axis("x", MeshAxisType::Explicit),
            axis("m", MeshAxisType::Manual),
            axis("n", MeshAxisType::Manual),
            axis("r", MeshAxisType::Manual),
        ])
        .unwrap();
        let sharding = Sharding::new(
            mesh.clone(),
            vec![
                ShardingDimension::sharded(["x", "m"]),
                ShardingDimension::sharded(["n"]),
                ShardingDimension::Unconstrained,
            ],
        )
        .unwrap()
        .with_unreduced_axes(["r"])
        .unwrap()
        .with_unreduced_kind(UnreducedKind::Max)
        .unwrap();

        // Removing axes removes them from the mesh and from every dimension, and a dimension that was split only
        // along them becomes replicated. The pending reduction along another axis keeps its kind.
        let remaining =
            LogicalMesh::new(vec![axis("x", MeshAxisType::Explicit), axis("r", MeshAxisType::Manual)]).unwrap();
        assert_eq!(
            sharding.without_mesh_axes(&["m".to_string(), "n".to_string()]),
            Ok(Sharding::new(
                remaining,
                vec![
                    ShardingDimension::sharded(["x"]),
                    ShardingDimension::Replicated,
                    ShardingDimension::Unconstrained
                ],
            )
            .unwrap()
            .with_unreduced_axes(["r"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap())
        );

        // Removing every axis of the pending reduction leaves the canonical kind of a sharding without one.
        let remaining = LogicalMesh::new(vec![
            axis("x", MeshAxisType::Explicit),
            axis("m", MeshAxisType::Manual),
            axis("n", MeshAxisType::Manual),
        ])
        .unwrap();
        assert_eq!(
            sharding.without_mesh_axes(&["r".to_string()]),
            Ok(Sharding::new(
                remaining,
                vec![
                    ShardingDimension::sharded(["x", "m"]),
                    ShardingDimension::sharded(["n"]),
                    ShardingDimension::Unconstrained
                ],
            )
            .unwrap())
        );

        // Manual variation along a removed axis is removed too, and unknown names are ignored.
        let varying = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let remaining = LogicalMesh::new(vec![
            axis("x", MeshAxisType::Explicit),
            axis("n", MeshAxisType::Manual),
            axis("r", MeshAxisType::Manual),
        ])
        .unwrap();
        assert_eq!(varying.without_mesh_axes(&["m".to_string()]), Ok(Sharding::replicated(remaining, 1)));
        assert_eq!(sharding.without_mesh_axes(&["unknown".to_string()]), Ok(sharding.clone()));
        assert_eq!(sharding.without_mesh_axes(&[]), Ok(sharding.clone()));
    }

    #[test]
    fn test_sharding_with_resized_mesh() {
        let mesh = |x: usize, r#type: MeshAxisType| {
            LogicalMesh::new(vec![MeshAxis::new("x", x, r#type).unwrap(), MeshAxis::new("y", 2, r#type).unwrap()])
                .unwrap()
        };
        let sharding = |mesh: LogicalMesh| {
            Sharding::new(mesh, vec![ShardingDimension::sharded(["y"])])
                .unwrap()
                .with_unreduced_axes(["x"])
                .unwrap()
                .with_unreduced_kind(UnreducedKind::Max)
                .unwrap()
        };

        // The placement and the reduction state carry over to a mesh whose axes only differ in size, which
        // `with_mesh` rejects.
        let wide = sharding(mesh(2, MeshAxisType::Auto));
        let narrow = mesh(1, MeshAxisType::Auto);
        assert_eq!(wide.with_resized_mesh(narrow.clone()), Ok(sharding(narrow.clone())));
        assert_eq!(
            wide.with_mesh(narrow.clone()),
            Err(ShardingError::MeshMismatch { expected: wide.mesh().clone(), actual: narrow })
        );

        // Axes with other names, another order, or other types are another mesh.
        let retyped = mesh(1, MeshAxisType::Explicit);
        assert_eq!(
            wide.with_resized_mesh(retyped.clone()),
            Err(ShardingError::MeshMismatch { expected: wide.mesh().clone(), actual: retyped })
        );
        let shorter = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        assert_eq!(
            wide.with_resized_mesh(shorter.clone()),
            Err(ShardingError::MeshMismatch { expected: wide.mesh().clone(), actual: shorter })
        );
    }

    #[test]
    fn test_sharding_with_unconstrained_dimensions_replicated() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained, ShardingDimension::Replicated],
        )
        .unwrap();
        let dimensions =
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated, ShardingDimension::Replicated];
        assert_eq!(sharding.dimensions_with_unconstrained_replicated(), dimensions);
        let replicated = sharding.with_unconstrained_dimensions_replicated();
        assert_eq!(replicated, Sharding::new(mesh, dimensions).unwrap());
        assert_eq!(replicated.with_unconstrained_dimensions_replicated(), replicated);
    }

    #[test]
    fn test_sharding_with_dimensions() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("z", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                .unwrap()
                .with_unreduced_axes(["y"])
                .unwrap()
                .with_reduced_axes(["z"])
                .unwrap()
                .with_varying_manual_axes(["m"])
                .unwrap();
        assert_eq!(
            sharding.with_dimensions(vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"]),]),
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])])
                .unwrap()
                .with_unreduced_axes(["y"])
                .unwrap()
                .with_reduced_axes(["z"])
                .unwrap()
                .with_varying_manual_axes(["m"]),
        );
        assert_eq!(sharding.dimensions(), &[ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]);
        assert!(matches!(
            sharding.with_dimensions(vec![ShardingDimension::sharded(["unknown"])]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "unknown",
        ));
        assert!(matches!(
            sharding.with_dimensions(vec![
                ShardingDimension::sharded(["x"]),
                ShardingDimension::sharded(["x"]),
            ]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "x",
        ));
        assert!(matches!(
            sharding.with_dimensions(vec![ShardingDimension::sharded(["y"])]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "y",
        ));
        assert!(matches!(
            sharding.with_dimensions(vec![ShardingDimension::sharded(["z"])]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "z",
        ));
        assert_eq!(sharding.mesh(), &mesh);
        assert_eq!(sharding.unreduced_axes(), &BTreeSet::from(["y".to_string()]));
        assert_eq!(sharding.reduced_axes(), &BTreeSet::from(["z".to_string()]));
        assert_eq!(sharding.varying_manual_axes(), &BTreeSet::from(["m".to_string()]));
    }

    #[test]
    fn test_sharding_axis_setters() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("n", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();

        let unreduced = sharding.clone().with_unreduced_axes(["y"]).unwrap().with_unreduced_axes(["m"]).unwrap();
        assert_eq!(unreduced.unreduced_axes(), &BTreeSet::from(["m".to_string()]));
        assert!(unreduced.reduced_axes().is_empty());
        assert!(unreduced.varying_manual_axes().is_empty());

        let reduced = sharding.clone().with_reduced_axes(["y"]).unwrap().with_reduced_axes(["m"]).unwrap();
        assert_eq!(reduced.reduced_axes(), &BTreeSet::from(["m".to_string()]));
        assert!(reduced.unreduced_axes().is_empty());
        assert!(reduced.varying_manual_axes().is_empty());

        let varying =
            sharding.clone().with_varying_manual_axes(["m"]).unwrap().with_varying_manual_axes(["n"]).unwrap();
        assert_eq!(varying.varying_manual_axes(), &BTreeSet::from(["n".to_string()]));
        assert!(varying.unreduced_axes().is_empty());
        assert!(varying.reduced_axes().is_empty());

        let mut varying_in_place = sharding.clone();
        assert_eq!(varying_in_place.set_varying_manual_axes(["m"]), Ok(()));
        assert_eq!(varying_in_place.varying_manual_axes(), &BTreeSet::from(["m".to_string()]));
        assert_eq!(varying_in_place.extend_varying_manual_axes(["n", "m"]), Ok(()));
        assert_eq!(varying_in_place.varying_manual_axes(), &BTreeSet::from(["m".to_string(), "n".to_string()]));
        varying_in_place.clear_varying_manual_axes();
        assert!(varying_in_place.varying_manual_axes().is_empty());

        assert!(sharding.unreduced_axes().is_empty());
        assert!(sharding.reduced_axes().is_empty());
        assert!(sharding.varying_manual_axes().is_empty());
    }

    #[test]
    fn test_sharding_axis_setters_validate_replacements() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("n", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();

        assert!(matches!(
            sharding.clone().with_unreduced_axes(["unknown"]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "unknown",
        ));
        assert!(matches!(
            sharding.clone().with_unreduced_axes(["x"]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "x",
        ));
        assert!(matches!(
            sharding.clone().with_reduced_axes(["y"]).unwrap().with_unreduced_axes(["y"]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "y",
        ));
        assert!(matches!(
            sharding.clone().with_varying_manual_axes(["m"]).unwrap().with_unreduced_axes(["m"]),
            Err(ShardingError::ConflictingVaryingAndUnreducedMeshAxis { name }) if name == "m",
        ));

        assert!(matches!(
            sharding.clone().with_reduced_axes(["unknown"]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "unknown",
        ));
        assert!(matches!(
            sharding.clone().with_reduced_axes(["x"]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "x",
        ));
        assert!(matches!(
            sharding.clone().with_unreduced_axes(["y"]).unwrap().with_reduced_axes(["y"]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "y",
        ));
        assert!(matches!(
            sharding.clone().with_varying_manual_axes(["m"]).unwrap().with_reduced_axes(["m"]),
            Err(ShardingError::ConflictingVaryingAndReducedMeshAxis { name }) if name == "m",
        ));

        assert!(matches!(
            sharding.clone().with_varying_manual_axes(["unknown"]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "unknown",
        ));
        assert!(matches!(
            sharding.clone().with_varying_manual_axes(["y"]),
            Err(ShardingError::ExpectedManualMeshAxis { name }) if name == "y",
        ));
        assert!(matches!(
            sharding.clone().with_unreduced_axes(["m"]).unwrap().with_varying_manual_axes(["m"]),
            Err(ShardingError::ConflictingVaryingAndUnreducedMeshAxis { name }) if name == "m",
        ));
        assert!(matches!(
            sharding.clone().with_reduced_axes(["m"]).unwrap().with_varying_manual_axes(["m"]),
            Err(ShardingError::ConflictingVaryingAndReducedMeshAxis { name }) if name == "m",
        ));

        let mut varying = sharding.with_varying_manual_axes(["m"]).unwrap();
        assert!(matches!(
            varying.set_varying_manual_axes(["n", "unknown"]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "unknown",
        ));
        assert_eq!(varying.varying_manual_axes(), &BTreeSet::from(["m".to_string()]));
        assert!(matches!(
            varying.extend_varying_manual_axes(["n", "unknown"]),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "unknown",
        ));
        assert_eq!(varying.varying_manual_axes(), &BTreeSet::from(["m".to_string()]));
        assert_eq!(varying.extend_varying_manual_axes(["m", "n"]), Ok(()));
        assert_eq!(varying.varying_manual_axes(), &BTreeSet::from(["m".to_string(), "n".to_string()]),);
        assert!(matches!(
            varying.set_varying_manual_axes(["y"]),
            Err(ShardingError::ExpectedManualMeshAxis { name }) if name == "y",
        ));
        assert_eq!(varying.varying_manual_axes(), &BTreeSet::from(["m".to_string(), "n".to_string()]),);
    }

    #[test]
    fn test_sharding_without_auto_axes() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("model", 4, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("batch", 8, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("hidden", 16, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("reduction", 16, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("carry", 32, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(
            mesh.clone(),
            vec![
                ShardingDimension::sharded(["data", "model", "batch"]),
                ShardingDimension::sharded(["hidden"]),
                ShardingDimension::replicated(),
            ],
        )
        .unwrap()
        .with_unreduced_axes(["reduction", "carry"])
        .unwrap();
        assert_eq!(
            sharding.without_auto_axes(),
            Sharding::new(
                mesh,
                vec![
                    ShardingDimension::sharded(["data", "batch"]),
                    ShardingDimension::replicated(),
                    ShardingDimension::replicated(),
                ],
            )
            .unwrap()
            .with_unreduced_axes(["carry"])
            .unwrap(),
        );

        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("z", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("w", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y", "z"])])
            .unwrap()
            .with_unreduced_axes(["w"])
            .unwrap()
            .without_auto_axes();
        assert_eq!(sharding, Sharding::new(mesh, vec![ShardingDimension::sharded(["x", "z"])]).unwrap(),);
        assert!(sharding.replicated_axes().is_empty());
        assert!(sharding.unreduced_axes.is_empty());

        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("z", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::replicated()])
            .unwrap()
            .with_reduced_axes(BTreeSet::from(["y".to_string(), "z".to_string()]))
            .unwrap()
            .with_varying_manual_axes(BTreeSet::from(["x".to_string()]))
            .unwrap();
        assert_eq!(
            sharding.without_auto_axes(),
            Sharding::new(mesh, vec![ShardingDimension::replicated()])
                .unwrap()
                .with_reduced_axes(["z"])
                .unwrap()
                .with_varying_manual_axes(["x"])
                .unwrap(),
        );
    }

    #[test]
    fn test_sharding_without_manual_reduction_axes() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("manual", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("outer", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("explicit", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("placement", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("auto", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("varying", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["placement"])])
            .unwrap()
            .with_unreduced_axes(["manual", "explicit"])
            .unwrap()
            .with_reduced_axes(["outer", "auto"])
            .unwrap()
            .with_varying_manual_axes(["varying"])
            .unwrap();

        // Manual reduction state is removed; explicit and auto reduction state, placement, and variation are kept.
        assert_eq!(
            sharding.without_manual_reduction_axes(),
            Sharding::new(mesh, vec![ShardingDimension::sharded(["placement"])])
                .unwrap()
                .with_unreduced_axes(["explicit"])
                .unwrap()
                .with_reduced_axes(["auto"])
                .unwrap()
                .with_varying_manual_axes(["varying"])
                .unwrap(),
        );
        let explicit = sharding.without_manual_reduction_axes();
        assert_eq!(explicit.without_manual_reduction_axes(), explicit);
    }

    #[test]
    fn test_sharding_without_auto_reduction_axes() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("pending", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("completed", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("split", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("explicit", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("manual", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("varying", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["split"])])
            .unwrap()
            .with_unreduced_axes(["pending", "explicit"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap()
            .with_reduced_axes(["completed", "manual"])
            .unwrap()
            .with_varying_manual_axes(["varying"])
            .unwrap();

        // Auto reduction state is removed, while explicit and manual reduction state, the kind of the pending
        // reduction that remains, the split along an auto axis, and variation are kept.
        assert_eq!(
            sharding.without_auto_reduction_axes(),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["split"])])
                .unwrap()
                .with_unreduced_axes(["explicit"])
                .unwrap()
                .with_unreduced_kind(UnreducedKind::Max)
                .unwrap()
                .with_reduced_axes(["manual"])
                .unwrap()
                .with_varying_manual_axes(["varying"])
                .unwrap(),
        );

        // The kind of the pending reduction is the canonical one once no pending reduction remains, and a sharding
        // without reduction state over auto mesh axes is unchanged.
        let pending = Sharding::replicated(mesh.clone(), 1)
            .with_unreduced_axes(["pending"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();
        assert_eq!(pending.without_auto_reduction_axes(), Sharding::replicated(mesh, 1));
        let unchanged = sharding.without_auto_reduction_axes();
        assert_eq!(unchanged.without_auto_reduction_axes(), unchanged);
    }

    #[test]
    fn test_sharding_with_inserted_dimension() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("model", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["data"])]).unwrap();

        assert_eq!(
            sharding.with_inserted_dimension(0, ShardingDimension::replicated()),
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["data"])],),
        );
        assert_eq!(
            sharding.with_inserted_dimension(1, ShardingDimension::sharded(["model"])),
            Sharding::new(
                mesh.clone(),
                vec![ShardingDimension::sharded(["data"]), ShardingDimension::sharded(["model"])],
            ),
        );
        assert!(matches!(
            sharding.with_inserted_dimension(2, ShardingDimension::replicated()),
            Err(ShardingError::DimensionOutOfBounds { dimension: 2, rank: 1 }),
        ));

        // The resulting sharding is revalidated, so reusing an already-used axis fails.
        assert!(matches!(
            sharding.with_inserted_dimension(0, ShardingDimension::sharded(["data"])),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "data",
        ));
    }

    #[test]
    fn test_sharding_with_broadcasted_dimensions() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("model", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("reduction", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::sharded(["data"]), ShardingDimension::sharded(["model"])],
        )
        .unwrap()
        .with_unreduced_axes(["reduction"])
        .unwrap()
        .with_varying_manual_axes(["model"])
        .unwrap();

        // Input dimensions can be reordered while newly introduced output dimensions remain replicated.
        // Non-ranked reduction and manual-axis state follows the projected sharding unchanged.
        assert_eq!(
            sharding.with_broadcasted_dimensions(3, &[2, 0]),
            Sharding::new(
                mesh,
                vec![
                    ShardingDimension::sharded(["model"]),
                    ShardingDimension::replicated(),
                    ShardingDimension::sharded(["data"]),
                ],
            )
            .unwrap()
            .with_unreduced_axes(["reduction"])
            .unwrap()
            .with_varying_manual_axes(["model"]),
        );

        // Malformed mappings fail before constructing an invalid projected sharding.
        assert!(matches!(
            sharding.with_broadcasted_dimensions(3, &[0]),
            Err(ShardingError::BroadcastAxisCountMismatch { expected: 2, actual: 1 }),
        ));
        assert!(matches!(
            sharding.with_broadcasted_dimensions(2, &[0, 2]),
            Err(ShardingError::BroadcastDimensionOutOfBounds { dimension: 2, rank: 2 }),
        ));
        assert!(matches!(
            sharding.with_broadcasted_dimensions(2, &[1, 1]),
            Err(ShardingError::DuplicateBroadcastDimension { dimension: 1 }),
        ));
    }

    #[test]
    fn test_sharding_without_dimension() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("model", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["data"])])
                .unwrap();

        // Dropping a replicated dimension removes it cleanly and shifts the remaining dimensions one position left.
        assert_eq!(
            sharding.without_dimension(0),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["data"])]),
        );

        // A dimension sharded over a non-manual axis cannot be dropped structurally, since only a reduction or
        // collective can remove that explicit placement.
        assert!(matches!(
            sharding.without_dimension(1),
            Err(ShardingError::NonManualShardedDimensionRemoval { dimension: 1, name }) if name == "data",
        ));
        assert!(matches!(
            sharding.without_dimension(2),
            Err(ShardingError::DimensionOutOfBounds { dimension: 2, rank: 2 }),
        ));

        // Dropping a dimension sharded over a manual axis drops that placement and keeps the variation unchanged.
        let manual = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["model"])]).unwrap();
        assert_eq!(manual.without_dimension(0), Sharding::new(mesh.clone(), vec![]));
    }

    #[test]
    fn test_sharding_conflicts_on_explicit_axes_with() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("manual", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("auto", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let with_first_dimension = |dimension: ShardingDimension| {
            Sharding::new(mesh.clone(), vec![dimension, ShardingDimension::replicated()]).unwrap()
        };
        let with_reduction_axes = |unreduced: Vec<&str>, reduced: Vec<&str>, varying: Vec<&str>| {
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::replicated()])
                .unwrap()
                .with_unreduced_axes(unreduced)
                .unwrap()
                .with_reduced_axes(reduced)
                .unwrap()
                .with_varying_manual_axes(varying)
                .unwrap()
        };
        let replicated = with_first_dimension(ShardingDimension::replicated());

        // A sharding never conflicts with itself or with an equal sharding.
        let sharded_over_x = with_first_dimension(ShardingDimension::sharded(["x"]));
        assert!(!sharded_over_x.conflicts_on_explicit_axes_with(&sharded_over_x));
        assert!(!replicated.conflicts_on_explicit_axes_with(&replicated));

        // A rank mismatch is always a conflict, regardless of the axis types involved.
        let rank_one = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        assert!(sharded_over_x.conflicts_on_explicit_axes_with(&rank_one));

        // A per-dimension placement difference that touches an explicit axis is a conflict, whether that axis is
        // dropped or swapped for another explicit axis.
        let sharded_over_y = with_first_dimension(ShardingDimension::sharded(["y"]));
        assert!(sharded_over_x.conflicts_on_explicit_axes_with(&replicated));
        assert!(sharded_over_x.conflicts_on_explicit_axes_with(&sharded_over_y));

        // A per-dimension placement difference confined to manual or auto axes is tolerated.
        let sharded_over_manual = with_first_dimension(ShardingDimension::sharded(["manual"]));
        let sharded_over_auto = with_first_dimension(ShardingDimension::sharded(["auto"]));
        assert!(!sharded_over_manual.conflicts_on_explicit_axes_with(&replicated));
        assert!(!sharded_over_auto.conflicts_on_explicit_axes_with(&replicated));

        // A reduction-state difference is a conflict only when its symmetric difference contains an explicit axis.
        // Both the unreduced and reduced sets are checked, while manual/auto differences are tolerated.
        assert!(with_reduction_axes(vec!["x"], vec![], vec![]).conflicts_on_explicit_axes_with(&replicated));
        assert!(with_reduction_axes(vec![], vec!["y"], vec![]).conflicts_on_explicit_axes_with(&replicated));
        assert!(!with_reduction_axes(vec!["manual"], vec![], vec![]).conflicts_on_explicit_axes_with(&replicated));

        // A difference confined to the varying-manual-axis set is ignored entirely.
        assert!(!with_reduction_axes(vec![], vec![], vec!["manual"]).conflicts_on_explicit_axes_with(&replicated));

        // A kind difference is a conflict only when either side is unreduced along an explicit axis.
        let explicit_sum = with_reduction_axes(vec!["x"], vec![], vec![]);
        let explicit_max = explicit_sum.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        let manual_sum = with_reduction_axes(vec!["manual"], vec![], vec![]);
        let manual_max = manual_sum.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        assert!(explicit_max.conflicts_on_explicit_axes_with(&explicit_sum));
        assert!(!manual_max.conflicts_on_explicit_axes_with(&manual_sum));
    }

    #[test]
    fn test_sharding_serialization() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let complex = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained])
            .unwrap()
            .with_unreduced_axes(["y"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap()
            .with_varying_manual_axes(["m"])
            .unwrap();

        // A runtime placement may name auto mesh axes, which keep their type.
        let placement = Sharding::new(
            LogicalMesh::new(vec![
                MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
                MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            ])
            .unwrap(),
            vec![ShardingDimension::sharded(["a"]), ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        for (sharding, json) in [
            (
                replicated,
                concat!(
                    r#"{"mesh":[{"name":"x","size":2,"type":"Explicit"},{"name":"y","size":2,"type":"Explicit"},"#,
                    r#"{"name":"m","size":2,"type":"Manual"}],"dimensions":["Replicated"],"unreduced_axes":[],"#,
                    r#""unreduced_kind":"Sum","reduced_axes":[],"varying_manual_axes":[]}"#,
                ),
            ),
            (
                complex,
                concat!(
                    r#"{"mesh":[{"name":"x","size":2,"type":"Explicit"},{"name":"y","size":2,"type":"Explicit"},"#,
                    r#"{"name":"m","size":2,"type":"Manual"}],"dimensions":[{"Sharded":["x"]},"Unconstrained"],"#,
                    r#""unreduced_axes":["y"],"unreduced_kind":"Max","reduced_axes":[],"varying_manual_axes":["m"]}"#,
                ),
            ),
            (
                placement,
                concat!(
                    r#"{"mesh":[{"name":"a","size":2,"type":"Auto"},{"name":"x","size":2,"type":"Explicit"}],"#,
                    r#""dimensions":[{"Sharded":["a"]},{"Sharded":["x"]}],"unreduced_axes":[],"#,
                    r#""unreduced_kind":"Sum","reduced_axes":[],"varying_manual_axes":[]}"#,
                ),
            ),
        ] {
            let encoded = serde_json::to_string(&sharding).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<Sharding>(&encoded).unwrap(), sharding);
        }

        // Deserialization enforces the invariants of the checked constructors and reports their messages.
        let mesh = r#"[{"name":"x","size":2,"type":"Explicit"},{"name":"m","size":2,"type":"Manual"}]"#;
        for (dimensions, unreduced_axes, unreduced_kind, reduced_axes, varying_manual_axes, message) in [
            (r#"[{"Sharded":[]}]"#, "[]", "Sum", "[]", "[]", "sharding dimension #0 has no axes"),
            (r#"[{"Sharded":["z"]}]"#, "[]", "Sum", "[]", "[]", "unknown mesh axis name: `z`"),
            (
                r#"[{"Sharded":["x"]},{"Sharded":["x"]}]"#,
                "[]",
                "Sum",
                "[]",
                "[]",
                "mesh axis name `x` appears more than once",
            ),
            (
                r#"["Replicated"]"#,
                "[]",
                "Max",
                "[]",
                "[]",
                "unreduced kind `max` requires at least one unreduced mesh axis",
            ),
            (r#"["Replicated"]"#, "[]", "Sum", "[]", r#"["x"]"#, "mesh axis `x` must have type `manual`"),
            (
                r#"["Replicated"]"#,
                r#"["m"]"#,
                "Sum",
                "[]",
                r#"["m"]"#,
                "manual axis `m` cannot be both varying and unreduced",
            ),
            (
                r#"["Replicated"]"#,
                "[]",
                "Sum",
                r#"["m"]"#,
                r#"["m"]"#,
                "manual axis `m` cannot be both varying and reduced",
            ),
        ] {
            let json = format!(
                concat!(
                    r#"{{"mesh":{},"dimensions":{},"unreduced_axes":{},"unreduced_kind":"{}","#,
                    r#""reduced_axes":{},"varying_manual_axes":{}}}"#,
                ),
                mesh, dimensions, unreduced_axes, unreduced_kind, reduced_axes, varying_manual_axes,
            );
            assert_eq!(serde_json::from_str::<Sharding>(&json).unwrap_err().to_string(), message);
        }
    }

    #[test]
    fn test_sharding_unreduced_kind() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let unreduced = replicated.clone().with_unreduced_axes(["y", "m"]).unwrap();

        // Every sharding starts with kind `sum`, and a kind other than a sum requires unreduced axes.
        assert_eq!(UnreducedKind::default(), UnreducedKind::Sum);
        assert_eq!(replicated.unreduced_kind(), UnreducedKind::Sum);
        assert_eq!(unreduced.unreduced_kind(), UnreducedKind::Sum);
        assert_eq!(replicated.clone().with_unreduced_kind(UnreducedKind::Sum), Ok(replicated.clone()));
        assert_eq!(
            replicated.clone().with_unreduced_kind(UnreducedKind::Max),
            Err(ShardingError::UnreducedKindWithoutUnreducedAxes { kind: UnreducedKind::Max }),
        );

        // The kind renders after the unreduced axes unless it is a sum, and it distinguishes otherwise equal shardings.
        let maximum = unreduced.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        let minimum = unreduced.clone().with_unreduced_kind(UnreducedKind::Min).unwrap();
        assert_eq!(maximum.unreduced_kind(), UnreducedKind::Max);
        assert_eq!(
            unreduced.to_string(),
            "{mesh<['x'=2:explicit, 'y'=2:explicit, 'm'=2:manual]>, [{}], unreduced={'m', 'y'}}",
        );
        assert_eq!(
            maximum.to_string(),
            "{mesh<['x'=2:explicit, 'y'=2:explicit, 'm'=2:manual]>, [{}], unreduced={'m', 'y'}, unreduced_kind=max}",
        );
        assert_eq!(
            minimum.to_string(),
            "{mesh<['x'=2:explicit, 'y'=2:explicit, 'm'=2:manual]>, [{}], unreduced={'m', 'y'}, unreduced_kind=min}",
        );
        assert_ne!(maximum, unreduced);
        assert_ne!(maximum, minimum);

        // Structural derivations keep the kind, and replacing the unreduced axes keeps it unless none remain.
        let dimensions = vec![ShardingDimension::sharded(["x"])];
        assert_eq!(maximum.with_dimensions(dimensions.clone()).unwrap().unreduced_kind(), UnreducedKind::Max);
        assert_eq!(
            maximum.with_inserted_dimension(0, ShardingDimension::sharded(["x"])).unwrap().unreduced_kind(),
            UnreducedKind::Max,
        );
        assert_eq!(maximum.with_broadcasted_dimensions(2, &[1]).unwrap().unreduced_kind(), UnreducedKind::Max);
        assert_eq!(maximum.without_dimension(0).unwrap().unreduced_kind(), UnreducedKind::Max);
        assert_eq!(maximum.local_sharding(&["m".to_string()]).unwrap().unreduced_kind(), UnreducedKind::Max);
        assert_eq!(maximum.clone().with_unreduced_axes(["y"]).unwrap().unreduced_kind(), UnreducedKind::Max);
        assert_eq!(maximum.clone().with_unreduced_axes(Vec::<String>::new()).unwrap(), replicated);

        // Projections that remove every unreduced axis reset the kind to a sum, so the result equals the sharding
        // that never had unreduced axes.
        let manual_maximum = replicated
            .clone()
            .with_unreduced_axes(["m"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();
        assert_eq!(manual_maximum.without_manual_reduction_axes(), replicated);
        assert_eq!(maximum.without_manual_reduction_axes().unreduced_kind(), UnreducedKind::Max);

        // Only sums have cotangents, whose unreduced axes are always sums.
        assert_eq!(maximum.cotangent(), Err(ShardingError::UndefinedUnreducedCotangent { kind: UnreducedKind::Max }));
        assert_eq!(minimum.cotangent(), Err(ShardingError::UndefinedUnreducedCotangent { kind: UnreducedKind::Min }));
        assert_eq!(unreduced.cotangent().unwrap().unreduced_kind(), UnreducedKind::Sum);
        assert_eq!(
            ShardingError::UndefinedUnreducedCotangent { kind: UnreducedKind::Max }.to_string(),
            "a value that is unreduced with kind `max` has no cotangent, because reverse mode supports only `sum` \
             unreduced axes",
        );
        assert_eq!(UnreducedKind::Sum.to_string(), "sum");
        assert_eq!(UnreducedKind::Min.to_string(), "min");
    }

    #[test]
    fn test_unreduced_kind_serialization() {
        for (kind, json) in
            [(UnreducedKind::Sum, r#""Sum""#), (UnreducedKind::Max, r#""Max""#), (UnreducedKind::Min, r#""Min""#)]
        {
            let encoded = serde_json::to_string(&kind).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<UnreducedKind>(&encoded).unwrap(), kind);
        }
    }
}
