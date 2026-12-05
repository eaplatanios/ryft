use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Display};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use ryft_macros::Parameter;

use crate::arrays::sharding::ShardingError;
use crate::parameters::Parameter;
use crate::programs::serialization::{deserialize_bounded_records, deserialize_bounded_string};

/// [`MeshAxis`] type which controls sharding constraint propagation. Each axis in a [`LogicalMesh`] can be tagged with
/// a [`MeshAxisType`] that tells the compiler (e.g., Shardy or [GSPMD](https://arxiv.org/abs/2105.04663)) how to treat
/// shardings along that axis during sharding constraint propagation. This type corresponds to
/// [`jax.sharding.AxisType`](https://docs.jax.dev/en/latest/jax.sharding.html#jax.sharding.AxisType).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshAxisType {
    /// Used for mesh axes whose sharding information is inferred automatically by the compiler
    /// (for example, by Shardy or [GSPMD](https://arxiv.org/abs/2105.04663)).
    #[default]
    Auto,

    /// Used for mesh axes whose sharding information is represented explicitly as part of the
    /// type-level sharding metadata and propagated before compilation.
    Explicit,

    /// Used for mesh axes for which the user manages all device communication explicitly (e.g., inside the body of a
    /// [`ShardMapOperation`](crate::ShardMapOperation) staged by [`shard_map`](fn@crate::shard_map), which is analogous
    /// to JAX's [`shard_map`](https://docs.jax.dev/en/latest/notebooks/shard_map.html)).
    Manual,
}

impl Display for MeshAxisType {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(formatter, "auto"),
            Self::Explicit => write!(formatter, "explicit"),
            Self::Manual => write!(formatter, "manual"),
        }
    }
}

/// Named axis in a [`LogicalMesh`]. Each axis represents one dimension of the device grid with a human-readable name,
/// a size (i.e., the number of devices along that dimension), and a [`MeshAxisType`] that controls sharding propagation
/// behavior for that axis.
///
/// Note that deserialization enforces the invariants of [`MeshAxis::new`] on each field, namely that the name is not
/// empty and that the size is positive.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshAxis {
    /// Name of this [`MeshAxis`].
    #[serde(deserialize_with = "deserialize_mesh_axis_name")]
    name: String,

    /// Number of devices along this [`MeshAxis`].
    #[serde(deserialize_with = "deserialize_mesh_axis_size")]
    size: usize,

    /// Type of this [`MeshAxis`], controlling sharding propagation behavior.
    r#type: MeshAxisType,
}

impl MeshAxis {
    /// Creates a new [`MeshAxis`].
    #[inline]
    pub fn new<N: Into<String>>(name: N, size: usize, r#type: MeshAxisType) -> Result<Self, ShardingError> {
        let name = name.into();
        if name.is_empty() {
            Err(ShardingError::EmptyMeshAxisName)
        } else if size == 0 {
            Err(ShardingError::EmptyMeshAxis { name })
        } else {
            Ok(Self { name, size, r#type })
        }
    }

    /// Returns the name of this [`MeshAxis`].
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the number of devices along this [`MeshAxis`].
    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Returns the type of this [`MeshAxis`], controlling sharding propagation behavior.
    #[inline]
    pub fn r#type(&self) -> MeshAxisType {
        self.r#type
    }
}

impl Display for MeshAxis {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}={}:{}", render_mesh_axis_name(&self.name), self.size, self.r#type)
    }
}

/// Key used to intern [`LogicalMesh`] instances.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LogicalMeshKey {
    axes: Vec<MeshAxis>,
}

/// Interned immutable payload of a [`LogicalMesh`].
#[derive(Debug, PartialEq, Eq)]
struct LogicalMeshPayload {
    /// Named and sized axes that define this logical mesh topology.
    axes: Vec<MeshAxis>,

    /// Mapping from [`MeshAxis`] names to their indices/positions in [`Self::axes`].
    axis_indices: HashMap<String, usize>,
}

/// Table of interned [`LogicalMesh`] payloads. The table holds weak handles, so it never keeps a mesh alive, and it
/// removes the entries of dropped meshes whenever it has doubled in size since it last did so. Its size therefore
/// stays proportional to the number of live meshes, even when a process decodes many distinct meshes from untrusted
/// documents and drops them again.
struct LogicalMeshInterner {
    /// Weak handles to the payloads of the interned meshes, some of which may have been dropped.
    meshes: HashMap<LogicalMeshKey, Weak<LogicalMeshPayload>>,

    /// Number of entries at which the next [`Self::intern`] call first removes the entries of dropped meshes.
    sweep_threshold: usize,
}

impl LogicalMeshInterner {
    /// Smallest number of entries at which [`Self::intern`] removes the entries of dropped meshes.
    const MINIMUM_SWEEP_THRESHOLD: usize = 64;

    /// Creates a new empty [`LogicalMeshInterner`].
    #[inline]
    fn new() -> Self {
        Self { meshes: HashMap::new(), sweep_threshold: Self::MINIMUM_SWEEP_THRESHOLD }
    }

    /// Returns the shared payload of the mesh with the provided `axes`, creating it from `axes` and `axis_indices`
    /// when no live mesh has the same axes.
    fn intern(&mut self, axes: Vec<MeshAxis>, axis_indices: HashMap<String, usize>) -> Arc<LogicalMeshPayload> {
        if self.meshes.len() >= self.sweep_threshold {
            self.meshes.retain(|_, mesh| mesh.strong_count() > 0);
            self.sweep_threshold = (2 * self.meshes.len()).max(Self::MINIMUM_SWEEP_THRESHOLD);
        }

        match self.meshes.entry(LogicalMeshKey { axes }) {
            Entry::Occupied(mut occupied) => {
                if let Some(mesh) = occupied.get().upgrade() {
                    mesh
                } else {
                    let mesh = Arc::new(LogicalMeshPayload { axes: occupied.key().axes.clone(), axis_indices });
                    occupied.insert(Arc::downgrade(&mesh));
                    mesh
                }
            }
            Entry::Vacant(vacant) => {
                let mesh = Arc::new(LogicalMeshPayload { axes: vacant.key().axes.clone(), axis_indices });
                vacant.insert(Arc::downgrade(&mesh));
                mesh
            }
        }
    }
}

/// Returns the process-wide [`LogicalMeshInterner`].
#[inline]
fn interned_logical_meshes() -> &'static Mutex<LogicalMeshInterner> {
    static INTERNER: OnceLock<Mutex<LogicalMeshInterner>> = OnceLock::new();
    INTERNER.get_or_init(|| Mutex::new(LogicalMeshInterner::new()))
}

/// Logical mesh that represent a device topology that is to be used for sharding. A [`LogicalMesh`] captures the mesh
/// axis names, sizes, and types of a device mesh without binding to physical devices. This is the compilation-time view
/// of a mesh: it provides enough information to validate partition specifications and generate sharding-related code
/// (e.g., [Shardy](https://openxla.org/shardy) MLIR attributes), but it does not carry any device-specific information.
/// Note that equivalent meshes are interned within the process and so repeated constructions share immutable storage.
///
/// Every [`LogicalMesh`] has a device count (i.e., the product of its axis sizes) that fits `usize`, because
/// [`Self::new`] is the only way to construct one, and it rejects other meshes. The product of the sizes of any subset
/// of the axes of one mesh therefore also fits `usize`, so code that multiplies the sizes of axes of one mesh needs
/// no overflow checks.
#[derive(Clone, PartialEq, Eq)]
pub struct LogicalMesh(Arc<LogicalMeshPayload>);

impl LogicalMesh {
    /// Creates a new [`LogicalMesh`].
    ///
    /// # Errors
    ///
    /// Returns [`ShardingError::DuplicateMeshAxisName`] when two axes share a name, and
    /// [`ShardingError::MeshDeviceCountOverflow`] when the product of the axis sizes does not fit `usize`.
    #[inline]
    pub fn new(axes: Vec<MeshAxis>) -> Result<Self, ShardingError> {
        let mut axis_indices = HashMap::with_capacity(axes.len());
        for (axis_index, axis) in axes.iter().enumerate() {
            if axis_indices.insert(axis.name.clone(), axis_index).is_some() {
                return Err(ShardingError::DuplicateMeshAxisName { name: axis.name.clone() });
            }
        }

        if axes.iter().try_fold(1usize, |count, axis| count.checked_mul(axis.size)).is_none() {
            return Err(ShardingError::MeshDeviceCountOverflow { sizes: axes.iter().map(|axis| axis.size).collect() });
        }

        let mut interner = interned_logical_meshes().lock().expect("poisoned logical mesh interner mutex");
        Ok(Self(interner.intern(axes, axis_indices)))
    }

    /// Returns the canonical [`LogicalMesh`] of a single device, which has one [`MeshAxisType::Auto`] axis
    /// named `device` of size 1. A value that is gathered from several devices onto one device (e.g., by a
    /// [`PlaceOperation`](crate::PlaceOperation) with a [`PlacementRequest::Device`](crate::PlacementRequest::Device)
    /// target) lives on this mesh at runtime. Backends also use this mesh for a value that they place
    /// on a device without a configured mesh (e.g., a host value uploaded to the default device). An
    /// [`ArrayType`](crate::ArrayType) derived from either placement carries no sharding. A named
    /// mesh can carry sharding information even when it contains a single device.
    #[inline]
    pub fn single_device() -> Self {
        // The only axis has a valid name and size, and a mesh with one axis has neither duplicate axis names
        // nor a device count that overflows.
        static SINGLE_DEVICE: OnceLock<LogicalMesh> = OnceLock::new();
        SINGLE_DEVICE
            .get_or_init(|| Self::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap())
            .clone()
    }

    /// Returns this [`LogicalMesh`] with the axes named `axis_names` retyped as `r#type`, keeping the names, sizes, and
    /// order of all axes and the types of the other axes, so that the result has the same topology as this mesh (refer
    /// to [`Self::has_same_topology`]). This is the analogue of JAX's `AbstractMesh.update_axis_types`, which
    /// [`auto_axes`](crate::auto_axes) and [`explicit_axes`](crate::explicit_axes) use to switch axis types.
    ///
    /// # Errors
    ///
    /// Returns [`ShardingError::UnknownMeshAxisName`] when a name in `axis_names` is not an axis of this mesh.
    pub fn with_axis_types<S: AsRef<str>, I: IntoIterator<Item = S>>(
        &self,
        axis_names: I,
        r#type: MeshAxisType,
    ) -> Result<Self, ShardingError> {
        let mut axes = self.0.axes.clone();
        for axis_name in axis_names {
            let axis_name = axis_name.as_ref();
            let axis_index = self
                .axis_index(axis_name)
                .ok_or_else(|| ShardingError::UnknownMeshAxisName { name: axis_name.to_string() })?;
            axes[axis_index].r#type = r#type;
        }
        Self::new(axes)
    }

    /// Returns the rank (i.e., number of axes) of this [`LogicalMesh`].
    #[inline]
    pub fn rank(&self) -> usize {
        self.0.axes.len()
    }

    /// Returns the named and sized axes that define this logical mesh topology.
    #[inline]
    pub fn axes(&self) -> &[MeshAxis] {
        &self.0.axes
    }

    /// Returns the index of the [`MeshAxis`] with the provided name, if such an axis exists.
    #[inline]
    pub fn axis_index<S: AsRef<str>>(&self, axis_name: S) -> Option<usize> {
        self.0.axis_indices.get(axis_name.as_ref()).copied()
    }

    /// Returns the size of the [`MeshAxis`] in this [`LogicalMesh`] with the provided name, if such an axis exists.
    #[inline]
    pub fn axis_size<S: AsRef<str>>(&self, axis_name: S) -> Option<usize> {
        self.0.axis_indices.get(axis_name.as_ref()).map(|axis_index| self.0.axes[*axis_index].size)
    }

    /// Returns the type of the [`MeshAxis`] in this [`LogicalMesh`] with the provided name, if such an axis exists.
    #[inline]
    pub fn axis_type<S: AsRef<str>>(&self, axis_name: S) -> Option<MeshAxisType> {
        self.0.axis_indices.get(axis_name.as_ref()).map(|axis_index| self.0.axes[*axis_index].r#type)
    }

    /// Returns the total number of devices that the topology defined by this [`LogicalMesh`] contains (i.e., the
    /// product of its axis sizes). This product never overflows, because [`Self::new`] rejects meshes whose device
    /// count does not fit `usize`.
    #[inline]
    pub fn device_count(&self) -> usize {
        self.0.axes.iter().map(|axis| axis.size).product()
    }

    /// Returns whether this is a named mesh. The canonical [`LogicalMesh::single_device`] mesh and a mesh with no axes
    /// are anonymous, analogous to a device selected without a mesh. A function compiled for a named mesh runs there
    /// whenever a backend applies it eagerly, and it commits its results.
    #[inline]
    pub fn is_named(&self) -> bool {
        !self.axes().is_empty() && *self != Self::single_device()
    }

    /// Returns `true` when this [`LogicalMesh`] and `other` define the same topology (i.e., the same axes, with the
    /// same names and sizes in the same order, irrespective of their [`MeshAxisType`]s). Axis types describe how values
    /// are typed over the mesh rather than which devices it arranges (e.g., the mesh of a `shard_map` types the axes
    /// that it makes manual as [`Manual`](MeshAxisType::Manual), while its callers may type them as
    /// [`Explicit`](MeshAxisType::Explicit)), so values whose meshes differ only in axis types
    /// share device placements.
    #[inline]
    pub fn has_same_topology(&self, other: &Self) -> bool {
        self.axes().len() == other.axes().len()
            && self
                .axes()
                .iter()
                .zip(other.axes())
                .all(|(left, right)| left.name == right.name && left.size == right.size)
    }

    /// Returns `true` when this [`LogicalMesh`] and `other` define the same topology (i.e., computed via
    /// [`Self::has_same_topology`]) and type the same axes as [`Manual`](MeshAxisType::Manual), so that they describe
    /// the same manual region while possibly typing its free axes differently (e.g., the mesh of a `shard_map` body and
    /// that mesh with a free axis switched by [`auto_axes`](crate::auto_axes)). Collectives over manual axes accept
    /// inputs over any such mesh, as JAX's do inside `auto_axes` and `explicit_axes`, which retype its context mesh.
    #[inline]
    pub fn has_same_manual_axes(&self, other: &Self) -> bool {
        self.has_same_topology(other)
            && self
                .axes()
                .iter()
                .zip(other.axes())
                .all(|(left, right)| (left.r#type == MeshAxisType::Manual) == (right.r#type == MeshAxisType::Manual))
    }

    /// Returns whether this mesh has an [`Auto`](MeshAxisType::Auto) axis larger than one. Array types do not record
    /// placement along auto axes (refer to [`ArrayType::with_sharding`](crate::ArrayType::with_sharding)), so a backend
    /// compiler has a choice of placement along any such axis.
    #[inline]
    pub fn has_untracked_auto_axes(&self) -> bool {
        self.axes().iter().any(|axis| axis.r#type() == MeshAxisType::Auto && axis.size() > 1)
    }
}

impl Display for LogicalMesh {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Renders the bracketed axis list (e.g., `['x'=2:manual, 'y'=4:explicit]`) that operation renderings embed
        // as a field and that sharding renderings wrap as `mesh<...>`.
        write!(formatter, "[{}]", self.0.axes.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "))
    }
}

impl Debug for LogicalMesh {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The `axis_indices` lookup table is omitted because it is fully determined by `axes` and its `HashMap`
        // iteration order varies across processes, while this rendering feeds process-independent keys (e.g.,
        // kernel semantic keys).
        formatter.debug_struct("LogicalMesh").field("axes", &self.0.axes).finish()
    }
}

impl Hash for LogicalMesh {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.axes.hash(state);
    }
}

impl Serialize for LogicalMesh {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.axes().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for LogicalMesh {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let axes = deserialize_bounded_records::<_, MeshAxis>(deserializer)?;
        Self::new(axes).map_err(serde::de::Error::custom)
    }
}

/// Type alias used to represent [`Device`] IDs, which are unique among devices of the same type (e.g., CPUs, GPUs)
/// and, on multi-host environments, are also unique across all devices and all hosts.
pub type DeviceId = usize;

/// Type alias used to represent process indices in multi-process/multi-host environments.
pub type ProcessIndex = usize;

/// Device that belongs to a mesh topology. This type separates global device identity that is described by a
/// [`DeviceId`], from host/process ownership, that is described by a [`ProcessIndex`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Parameter)]
pub struct Device {
    /// Globally (i.e., across all hosts/processes) unique [`DeviceId`].
    id: DeviceId,

    /// Index of the process that owns this device. In single-host setups, this will always be set to `0`. In multi-host
    /// setups it determines _addressability_. That is, a _shard_ of an array that is located on some device `d` is
    /// _addressable_ from a process with index `p` if and only if `d.process_index == p`.
    process_index: ProcessIndex,
}

impl Device {
    /// Creates a new [`Device`].
    #[inline]
    pub fn new(id: DeviceId, process_index: ProcessIndex) -> Self {
        Self { id, process_index }
    }

    /// Returns globally (i.e., across all hosts/processes) unique [`DeviceId`] of this [`Device`].
    #[inline]
    pub fn id(&self) -> DeviceId {
        self.id
    }

    /// Returns the index of the process that owns this device. In single-host setups, this will always be set to `0`.
    /// In multi-host setups it determines _addressability_. That is, a _shard_ of an array that is located on some
    /// device `d` is _addressable_ from a process with index `p` if and only if `d.process_index == p`.
    #[inline]
    pub fn process_index(&self) -> ProcessIndex {
        self.process_index
    }
}

impl Display for Device {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Renders a `Device` as its `DeviceId`, followed by `@` and its `ProcessIndex` when that index is not 0 (e.g.,
        // `5` for device 5 of process 0 and `5@1` for device 5 of process 1). This is the one rendering of a device,
        // which every rendering of a device or a list of devices uses (e.g., that of a `Placement` and that of a device
        // request of `PlaceOperation`), so that two devices that differ only in their process never render alike, as
        // the contract of `Operation::render` requires. The renderings of single-process programs, whose devices all
        // belong to process 0, show device IDs alone.
        match self.process_index {
            0 => write!(formatter, "{}", self.id),
            process_index => write!(formatter, "{}@{}", self.id, process_index),
        }
    }
}

/// Mesh of devices used by sharding layouts. A [`DeviceMesh`] organizes a set of [`Device`]s into a [`LogicalMesh`].
/// Devices are stored in **row-major order** with respect to the [`MeshAxis`] list (e.g., for a two-dimensional mesh
/// with axes `("data"=4, "model"=2)`, the device at mesh coordinate `(i, j)` has linear index `i * 2 + j`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceMesh {
    /// Logical mesh topology that defines the names, sizes, and types of the mesh axes.
    logical_mesh: LogicalMesh,

    /// Physical devices laid out in row-major order with respect to [`Self::logical_mesh`]. They are shared so that
    /// cloning a [`DeviceMesh`] costs the same whatever the number of devices is (e.g., one placement request is
    /// cloned for each parameter of a structure that is placed as a whole).
    devices: Arc<[Device]>,
}

impl DeviceMesh {
    /// Creates a new [`DeviceMesh`].
    #[inline]
    pub fn new(logical_mesh: LogicalMesh, devices: Vec<Device>) -> Result<Self, ShardingError> {
        let expected_device_count = logical_mesh.device_count();
        if devices.len() != expected_device_count {
            return Err(ShardingError::DeviceCountMismatch { expected: expected_device_count, actual: devices.len() });
        }

        let mut seen_device_ids = HashSet::with_capacity(devices.len());
        for device in &devices {
            if !seen_device_ids.insert(device.id) {
                return Err(ShardingError::DuplicateDeviceId { id: device.id });
            }
        }

        Ok(Self { logical_mesh, devices: devices.into() })
    }

    /// Returns the logical mesh topology that defines the names, sizes, and types of the mesh axes.
    #[inline]
    pub fn logical_mesh(&self) -> &LogicalMesh {
        &self.logical_mesh
    }

    /// Returns the physical devices laid out in row-major order with respect to [`Self::logical_mesh`].
    #[inline]
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// Returns the rank (i.e., number of axes) of this [`DeviceMesh`].
    #[inline]
    pub fn rank(&self) -> usize {
        self.logical_mesh.rank()
    }

    /// Returns the size of the [`MeshAxis`] in this [`DeviceMesh`] with the provided name, if such an axis exists.
    #[inline]
    pub fn axis_size<S: AsRef<str>>(&self, axis_name: S) -> Option<usize> {
        self.logical_mesh.axis_size(axis_name)
    }

    /// Returns the type of the [`MeshAxis`] in this [`DeviceMesh`] with the provided name, if such an axis exists.
    #[inline]
    pub fn axis_type<S: AsRef<str>>(&self, axis_name: S) -> Option<MeshAxisType> {
        self.logical_mesh.axis_type(axis_name)
    }

    /// Returns the total number of devices that the topology defined by this [`DeviceMesh`] contains.
    #[inline]
    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    /// Returns the mesh coordinates of the [`Device`] at the provided index, if valid.
    #[inline]
    pub fn device_coordinates(&self, device_index: usize) -> Option<Vec<usize>> {
        (device_index < self.devices.len()).then(|| {
            let axis_sizes = self.logical_mesh.axes().iter().map(|axis| axis.size()).collect::<Vec<_>>();
            let mut coordinates = vec![0usize; axis_sizes.len()];
            let mut index = device_index;
            for (axis_index, axis_size) in axis_sizes.iter().enumerate().rev() {
                coordinates[axis_index] = index % axis_size;
                index /= axis_size;
            }
            coordinates
        })
    }

    /// Returns a mesh containing the devices at coordinate zero along the axes in `axis_indices`, in their original
    /// order. The selected axes have size one in the returned mesh, and all axis names and types are preserved.
    /// Repeated indices select the same axis. An empty list or a list of axes already of size one returns an
    /// equivalent mesh.
    ///
    /// # Errors
    ///
    /// Returns [`ShardingError::MeshAxisIndexOutOfBounds`] if an index is greater than or equal to the rank of this
    /// mesh.
    pub fn at_coordinate_zero(&self, axis_indices: &[usize]) -> Result<Self, ShardingError> {
        let rank = self.rank();
        if let Some(index) = axis_indices.iter().copied().find(|&index| index >= rank) {
            return Err(ShardingError::MeshAxisIndexOutOfBounds { index, rank });
        }

        let axes = self
            .logical_mesh()
            .axes()
            .iter()
            .enumerate()
            .map(|(index, axis)| {
                if axis_indices.contains(&index) {
                    MeshAxis::new(axis.name(), 1, axis.r#type())
                } else {
                    Ok(axis.clone())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        let devices = self
            .devices()
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                self.device_coordinates(*index)
                    .is_some_and(|coordinates| axis_indices.iter().all(|&axis| coordinates[axis] == 0))
            })
            .map(|(_, device)| *device)
            .collect();

        Self::new(LogicalMesh::new(axes)?, devices)
    }
}

/// Renders a [`MeshAxis`] name inside single quotes, escaping it with Rust's character escaping. [`MeshAxis::new`] only
/// rejects empty names, so a name may contain quotes, backslashes, or control characters. Escaping all of them, rather
/// than only the quotes, keeps every rendering that embeds axis names injective: a name ending in a backslash cannot
/// turn its closing quote into an escaped one and thereby imitate the separator between two names.
pub(crate) fn render_mesh_axis_name(name: &str) -> String {
    format!("'{}'", name.chars().flat_map(char::escape_debug).collect::<String>())
}

/// Deserializes the name of a [`MeshAxis`], which must not be empty and must fit the serialized string limit.
fn deserialize_mesh_axis_name<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let name = deserialize_bounded_string(deserializer)?;
    if name.is_empty() {
        return Err(serde::de::Error::custom(ShardingError::EmptyMeshAxisName));
    }
    Ok(name)
}

/// Deserializes the size of a [`MeshAxis`], which must be positive.
fn deserialize_mesh_axis_size<'de, D: Deserializer<'de>>(deserializer: D) -> Result<usize, D::Error> {
    let size = usize::deserialize(deserializer)?;
    if size == 0 {
        return Err(serde::de::Error::custom("mesh axes must have size > 0"));
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_mesh_axis_type() {
        assert_eq!(MeshAxisType::default(), MeshAxisType::Auto);
    }

    #[test]
    fn test_mesh_axis_type_serialization() {
        for (axis_type, json) in [
            (MeshAxisType::Auto, r#""Auto""#),
            (MeshAxisType::Explicit, r#""Explicit""#),
            (MeshAxisType::Manual, r#""Manual""#),
        ] {
            let encoded = serde_json::to_string(&axis_type).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<MeshAxisType>(&encoded).unwrap(), axis_type);
        }
    }

    #[test]
    fn test_mesh_axis() {
        let axis = MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap();
        assert_eq!(axis.name, "x");
        assert_eq!(axis.size, 2);
        assert_eq!(axis.r#type, MeshAxisType::Auto);

        let axis = MeshAxis::new("y", 3, MeshAxisType::Manual).unwrap();
        assert_eq!(axis.name, "y");
        assert_eq!(axis.size, 3);
        assert_eq!(axis.r#type, MeshAxisType::Manual);

        assert_eq!(axis.to_string(), "'y'=3:manual");
        assert_eq!(MeshAxis::new("a'b", 2, MeshAxisType::Explicit).unwrap().to_string(), "'a\\'b'=2:explicit");

        assert!(matches!(MeshAxis::new("", 4, MeshAxisType::Auto), Err(ShardingError::EmptyMeshAxisName)));
        assert!(matches!(
            MeshAxis::new("x", 0, MeshAxisType::Auto),
            Err(ShardingError::EmptyMeshAxis { name }) if name == "x",
        ));
    }

    #[test]
    fn test_mesh_axis_serialization() {
        for (axis, json) in [
            (MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(), r#"{"name":"x","size":2,"type":"Auto"}"#),
            (
                MeshAxis::new("model", 4, MeshAxisType::Explicit).unwrap(),
                r#"{"name":"model","size":4,"type":"Explicit"}"#,
            ),
        ] {
            let encoded = serde_json::to_string(&axis).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<MeshAxis>(&encoded).unwrap(), axis);
        }
        assert_eq!(
            serde_json::from_str::<MeshAxis>(r#"{"name":"","size":2,"type":"Auto"}"#).unwrap_err().to_string(),
            "mesh axis names must not be empty at line 1 column 10",
        );
        assert_eq!(
            serde_json::from_str::<MeshAxis>(r#"{"name":"x","size":0,"type":"Auto"}"#).unwrap_err().to_string(),
            "mesh axes must have size > 0 at line 1 column 20",
        );
        assert!(serde_json::from_str::<MeshAxis>(r#"{"name":"x","size":2,"type":"Auto","extra":0}"#).is_err());
    }

    #[test]
    fn test_logical_mesh_interner_intern() {
        let axes = |name: String| vec![MeshAxis::new(name, 2, MeshAxisType::Explicit).unwrap()];
        let indices = |name: String| HashMap::from([(name, 0)]);
        let mut interner = LogicalMeshInterner::new();

        // A live mesh is shared by every request for the same axes.
        let live = interner.intern(axes("live".to_owned()), indices("live".to_owned()));
        assert!(Arc::ptr_eq(&interner.intern(axes("live".to_owned()), indices("live".to_owned())), &live));
        assert_eq!(interner.meshes.len(), 1);

        // Dropped meshes are removed once the table has doubled, so the table does not grow with the number
        // of distinct meshes that were ever interned. The live mesh survives every sweep.
        for index in 0..1000 {
            drop(interner.intern(axes(format!("axis_{index}")), indices(format!("axis_{index}"))));
        }
        assert_eq!(interner.meshes.len(), 56);
        assert_eq!(interner.sweep_threshold, 64);
        assert!(Arc::ptr_eq(&interner.intern(axes("live".to_owned()), indices("live".to_owned())), &live));
    }

    #[test]
    fn test_logical_mesh() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 3, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("z", 1, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        assert_eq!(mesh.axes().iter().map(|axis| axis.name.as_str()).collect::<Vec<_>>(), vec!["x", "y", "z"]);
        assert_eq!(mesh.axes().iter().map(|axis| axis.size).collect::<Vec<_>>(), vec![2, 3, 1]);
        assert_eq!(
            mesh.axes().iter().map(|axis| axis.r#type).collect::<Vec<_>>(),
            vec![MeshAxisType::Auto, MeshAxisType::Manual, MeshAxisType::Explicit]
        );
        assert_eq!(mesh.axis_index("x"), Some(0));
        assert_eq!(mesh.axis_index("y"), Some(1));
        assert_eq!(mesh.axis_index("z"), Some(2));
        assert_eq!(mesh.axis_index("w"), None);
        assert_eq!(mesh.rank(), 3);
        assert_eq!(mesh.axis_size("x"), Some(2));
        assert_eq!(mesh.axis_size("y"), Some(3));
        assert_eq!(mesh.axis_size("z"), Some(1));
        assert_eq!(mesh.axis_size("w"), None);
        assert_eq!(mesh.axis_type("x"), Some(MeshAxisType::Auto));
        assert_eq!(mesh.axis_type("y"), Some(MeshAxisType::Manual));
        assert_eq!(mesh.axis_type("z"), Some(MeshAxisType::Explicit));
        assert_eq!(mesh.axis_type("w"), None);
        assert_eq!(mesh.device_count(), 6);
        let retyped = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 3, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("z", 1, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let reordered = LogicalMesh::new(vec![
            MeshAxis::new("y", 3, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("z", 1, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        assert!(mesh.has_same_topology(&retyped));
        assert!(!mesh.has_same_topology(&reordered));
        assert!(!mesh.has_same_topology(&LogicalMesh::new(Vec::new()).unwrap()));
        assert_eq!(mesh.to_string(), "['x'=2:auto, 'y'=3:manual, 'z'=1:explicit]");
        assert_eq!(LogicalMesh::new(Vec::new()).unwrap().to_string(), "[]");
        assert_eq!(
            format!("{mesh:?}"),
            concat!(
                "LogicalMesh { axes: [MeshAxis { name: \"x\", size: 2, type: Auto }, ",
                "MeshAxis { name: \"y\", size: 3, type: Manual }, MeshAxis { name: \"z\", size: 1, type: Explicit }] }",
            ),
        );

        // A quote, backslash, or control character inside a name cannot imitate the separator between two names.
        let render = |names: &[&str]| {
            LogicalMesh::new(names.iter().map(|name| MeshAxis::new(*name, 2, MeshAxisType::Manual).unwrap()).collect())
                .unwrap()
                .to_string()
        };
        assert_ne!(render(&["a", "b"]), render(&["a'=2:manual, 'b"]));
        assert_ne!(render(&["a\\", "b"]), render(&["a\\'=2:manual, 'b"]));
        assert_ne!(render(&["a\nb"]), render(&["a\\nb"]));
        assert_eq!(render(&["a'b", "c\\d", "e\nf"]), r"['a\'b'=2:manual, 'c\\d'=2:manual, 'e\nf'=2:manual]");

        assert!(matches!(
            LogicalMesh::new(vec![
                MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
                MeshAxis::new("x", 3, MeshAxisType::Auto).unwrap(),
            ]),
            Err(ShardingError::DuplicateMeshAxisName { name }) if name == "x",
        ));

        // Axis sizes that each fit `usize` are rejected when their product (i.e., the device count) does not.
        let largest_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", usize::MAX / 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        assert_eq!(largest_mesh.device_count(), usize::MAX - 1);
        let overflowing_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", usize::MAX / 2 + 1, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ]);
        assert_eq!(
            overflowing_mesh,
            Err(ShardingError::MeshDeviceCountOverflow { sizes: vec![usize::MAX / 2 + 1, 2] }),
        );
        assert_eq!(
            overflowing_mesh.unwrap_err().to_string(),
            format!("mesh with axis sizes [{}, 2] has a device count that does not fit `usize`", usize::MAX / 2 + 1),
        );

        let mesh_0 = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 3, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let mesh_1 = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 3, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let mesh_2 = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 4, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        assert!(Arc::ptr_eq(&mesh_0.0, &mesh_1.0));
        assert!(!Arc::ptr_eq(&mesh_0.0, &mesh_2.0));
    }

    #[test]
    fn test_logical_mesh_single_device() {
        let mesh = LogicalMesh::single_device();
        assert_eq!(mesh, LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap());
        assert_eq!(mesh.device_count(), 1);
        assert_eq!(mesh.to_string(), "['device'=1:auto]");
        assert!(Arc::ptr_eq(&mesh.0, &LogicalMesh::single_device().0));
    }

    #[test]
    fn test_logical_mesh_with_axis_types() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 3, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("z", 1, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();

        // Only the named axes change type, and the result keeps the topology (and is interned like any other mesh).
        let retyped = mesh.with_axis_types(["x", "z"], MeshAxisType::Auto).unwrap();
        assert_eq!(retyped.to_string(), "['x'=2:auto, 'y'=3:manual, 'z'=1:auto]");
        assert!(retyped.has_same_topology(&mesh));
        assert_eq!(retyped.with_axis_types(["x", "z"], MeshAxisType::Explicit).unwrap(), mesh);
        assert!(Arc::ptr_eq(&retyped.with_axis_types(["x", "z"], MeshAxisType::Explicit).unwrap().0, &mesh.0));
        assert_eq!(mesh.with_axis_types(Vec::<String>::new(), MeshAxisType::Auto).unwrap(), mesh);
        assert_eq!(mesh.with_axis_types(["x"], MeshAxisType::Explicit).unwrap(), mesh);

        assert!(matches!(
            mesh.with_axis_types(["x", "w"], MeshAxisType::Auto),
            Err(ShardingError::UnknownMeshAxisName { name }) if name == "w",
        ));
    }

    #[test]
    fn test_logical_mesh_is_named() {
        // A mesh with axes is named, whatever their sizes and types.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        assert!(mesh.is_named());
        let explicit = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        assert!(explicit.is_named());

        // The canonical mesh of a single device and a mesh without axes are anonymous.
        assert!(!LogicalMesh::single_device().is_named());
        assert!(!LogicalMesh::new(Vec::new()).unwrap().is_named());
    }

    #[test]
    fn test_logical_mesh_has_untracked_auto_axes() {
        let mesh = |r#type: MeshAxisType, size: usize| {
            LogicalMesh::new(vec![MeshAxis::new("x", size, r#type).unwrap()]).unwrap()
        };
        assert!(mesh(MeshAxisType::Auto, 2).has_untracked_auto_axes());

        // An auto axis of size one leaves the compiler no choice, and types record placement along other axes.
        assert!(!mesh(MeshAxisType::Auto, 1).has_untracked_auto_axes());
        assert!(!mesh(MeshAxisType::Explicit, 2).has_untracked_auto_axes());
        assert!(!mesh(MeshAxisType::Manual, 2).has_untracked_auto_axes());
        assert!(!LogicalMesh::new(Vec::new()).unwrap().has_untracked_auto_axes());

        // One such axis among others is enough.
        let mixed = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ]);
        assert!(mixed.unwrap().has_untracked_auto_axes());
    }

    #[test]
    fn test_logical_mesh_serialization() {
        let empty = LogicalMesh::new(Vec::new()).unwrap();
        assert_eq!(serde_json::to_string(&empty).unwrap(), "[]");
        assert_eq!(serde_json::from_str::<LogicalMesh>("[]").unwrap(), empty);

        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 4, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let encoded = serde_json::to_string(&mesh).unwrap();
        assert_eq!(encoded, r#"[{"name":"x","size":2,"type":"Explicit"},{"name":"y","size":4,"type":"Manual"}]"#);
        assert_eq!(serde_json::from_str::<LogicalMesh>(&encoded).unwrap(), mesh);
        assert_eq!(
            serde_json::from_str::<LogicalMesh>(
                r#"[{"name":"x","size":2,"type":"Auto"},{"name":"x","size":2,"type":"Auto"}]"#,
            )
            .unwrap_err()
            .to_string(),
            "mesh axis name `x` appears more than once",
        );
    }

    #[test]
    fn test_device() {
        let device = Device::new(5, 1);
        assert_eq!(device.id(), 5);
        assert_eq!(device.process_index(), 1);

        // A device of process 0 renders as its ID alone, and a device of another process also renders its process, so
        // that two devices that differ only in their process render differently.
        assert_eq!(Device::new(5, 0).to_string(), "5");
        assert_eq!(device.to_string(), "5@1");
        assert_ne!(Device::new(5, 0), device);
    }

    #[test]
    fn test_device_mesh() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let devices = vec![Device::new(0, 0), Device::new(1, 0), Device::new(2, 1), Device::new(3, 1)];
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices.clone()).unwrap();
        assert_eq!(&mesh.logical_mesh, &logical_mesh);
        assert_eq!(mesh.devices(), &devices);
        assert_eq!(mesh.rank(), 2);
        assert_eq!(mesh.axis_size("x"), Some(2));
        assert_eq!(mesh.axis_size("y"), Some(2));
        assert_eq!(mesh.axis_size("z"), None);
        assert_eq!(mesh.axis_type("x"), Some(MeshAxisType::Auto));
        assert_eq!(mesh.axis_type("y"), Some(MeshAxisType::Manual));
        assert_eq!(mesh.axis_type("z"), None);
        assert_eq!(mesh.device_count(), 4);
        assert_eq!(mesh.device_coordinates(0), Some(vec![0, 0]));
        assert_eq!(mesh.device_coordinates(1), Some(vec![0, 1]));
        assert_eq!(mesh.device_coordinates(2), Some(vec![1, 0]));
        assert_eq!(mesh.device_coordinates(3), Some(vec![1, 1]));
        assert_eq!(mesh.device_coordinates(4), None);

        assert!(matches!(
            DeviceMesh::new(logical_mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0), Device::new(2, 1)],),
            Err(ShardingError::DeviceCountMismatch { expected: 4, actual: 3 }),
        ));
        assert!(matches!(
            DeviceMesh::new(
                logical_mesh.clone(),
                vec![Device::new(0, 0), Device::new(0, 0), Device::new(1, 1), Device::new(2, 1)],
            ),
            Err(ShardingError::DuplicateDeviceId { id }) if id == 0,
        ));
    }

    #[test]
    fn test_device_mesh_at_coordinate_zero() {
        let x = |size| MeshAxis::new("x", size, MeshAxisType::Explicit).unwrap();
        let y = |size| MeshAxis::new("y", size, MeshAxisType::Manual).unwrap();
        let devices = [Device::new(3, 0), Device::new(2, 0), Device::new(1, 1), Device::new(0, 1)];
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![x(2), y(2)]).unwrap(), devices.to_vec()).unwrap();

        assert_eq!(
            mesh.at_coordinate_zero(&[0]),
            DeviceMesh::new(LogicalMesh::new(vec![x(1), y(2)]).unwrap(), vec![devices[0], devices[1]]),
        );
        assert_eq!(
            mesh.at_coordinate_zero(&[1]),
            DeviceMesh::new(LogicalMesh::new(vec![x(2), y(1)]).unwrap(), vec![devices[0], devices[2]]),
        );
        let single_device = DeviceMesh::new(LogicalMesh::new(vec![x(1), y(1)]).unwrap(), vec![devices[0]]);
        assert_eq!(mesh.at_coordinate_zero(&[0, 1]), single_device);
        assert_eq!(mesh.at_coordinate_zero(&[1, 0, 1]), single_device);
        assert_eq!(mesh.at_coordinate_zero(&[]), Ok(mesh.clone()));
    }

    #[test]
    fn test_device_mesh_at_coordinate_zero_rejects_out_of_bounds_axes() {
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let error = ShardingError::MeshAxisIndexOutOfBounds { index: 1, rank: 1 };
        assert_eq!(mesh.at_coordinate_zero(&[0, 1]), Err(error.clone()));
        assert_eq!(error.to_string(), "mesh axis index 1 is out of bounds for a mesh of rank 1");
    }
}
