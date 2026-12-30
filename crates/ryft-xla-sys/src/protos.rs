use std::collections::HashMap;

use prost::{Enumeration, Message, Oneof};
use prost_types::{Any as ProtoAny, Duration};

/// Topology of a set of PJRT devices.
///
/// This type corresponds to `PjRtTopologyDescriptionProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "5 to 8")]
pub struct Topology {
    /// ID that identifies the platform of this topology.
    #[prost(uint64, tag = "1")]
    pub platform_id: u64,

    /// Name that identifies the platform of this topology (e.g., `"cpu"`, `"gpu"`, `"tpu"`, etc.).
    #[prost(string, tag = "2")]
    pub platform_name: String,

    /// String that contains human-readable, platform-specific, version information for this topology
    /// (e.g., the CUDA version for GPU topologies or the `libtpu` version for TPU topologies).
    #[prost(string, tag = "3")]
    pub platform_version: String,

    /// Boolean flag that indicates whether the topology represents a subslice.
    #[prost(bool, tag = "4")]
    pub is_subslice_topology: bool,

    /// Platform-specific Protobuf representation of the topology that may contain additional information.
    #[prost(message, optional, tag = "9")]
    pub platform_specific_topology: Option<ProtoAny>,
}

/// Topology of CPU devices.
///
/// This type corresponds to `CpuTopologyProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "4")]
pub struct CpuTopology {
    /// CPU devices that belong to this topology.
    #[prost(message, repeated, tag = "1")]
    pub cpu_devices: Vec<CpuTopologyDevice>,

    /// Target machine configuration shared by the CPU devices in this topology.
    #[prost(message, optional, tag = "5")]
    pub target_machine_options: Option<CpuTargetMachineOptions>,
}

/// CPU target triple, processor model, and enabled features used for native compilation.
///
/// This type corresponds to `xla.cpu.TargetMachineOptionsProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct CpuTargetMachineOptions {
    /// Target triple identifying the architecture, vendor, operating system, and environment.
    #[prost(string, tag = "1")]
    pub triple: String,

    /// Processor model used for code generation.
    #[prost(string, tag = "2")]
    pub cpu: String,

    /// Target feature string passed to the native compiler.
    #[prost(string, tag = "3")]
    pub features: String,
}

/// Description of a CPU device in [`CpuTopology`].
///
/// This type corresponds to `CpuTopologyProto.CpuDevice` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct CpuTopologyDevice {
    /// Process index to which this device belongs.
    #[prost(int32, tag = "2")]
    pub process_index: i32,

    /// Local hardware identifier of this device within its process.
    #[prost(int32, tag = "3")]
    pub local_hardware_id: i32,
}

/// Topology of GPU devices.
///
/// This type corresponds to `GpuTopologyProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "1, 2, 7")]
pub struct GpuTopology {
    /// GPU platform version (e.g., `"NVIDIA A100-SXM4-40GB"`).
    #[prost(string, tag = "3")]
    pub platform_version: String,

    /// Number of partitions in this topology.
    #[prost(int32, tag = "4")]
    pub num_partitions: i32,

    /// Number of hosts per partition.
    #[prost(int32, tag = "5")]
    pub num_hosts_per_partition: i32,

    /// Number of devices per host.
    #[prost(int32, tag = "6")]
    pub num_devices_per_host: i32,

    /// GPU target configuration.
    #[prost(message, optional, tag = "8")]
    pub gpu_target_config: Option<GpuTargetConfiguration>,

    /// Target machine configuration used for host code generation.
    #[prost(message, optional, tag = "9")]
    pub host_target_machine_options: Option<CpuTargetMachineOptions>,

    /// Number of devices per process. This can be smaller than the number of devices per host (e.g., when a host
    /// contains multiple processes). If not set, it defaults to the number of devices per host.
    #[prost(int32, optional, tag = "10")]
    pub num_devices_per_process: Option<i32>,
}

/// Represents the type of data that can be stored in PJRT buffers. Specifically, this represents the type
/// of individual elements/values that can be held in rectangular multidimensional arrays.
///
/// This type corresponds to `PrimitiveType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum BufferType {
    /// Invalid [`BufferType`] that serves as a default.
    Invalid = 0,

    /// [`BufferType`] that represents token values that are threaded between side-effecting operations.
    /// This type is only used for buffers that contain a single value (i.e., that represent scalar values).
    Token = 17,

    /// Predicate [`BufferType`] that represents the `true` and `false` values.
    Predicate = 1,

    /// [`BufferType`] that represents signed 1-bit integer values. Note that this type is not supported in PJRT.
    I1 = 30,

    /// [`BufferType`] that represents signed 2-bit integer values.
    I2 = 26,

    /// [`BufferType`] that represents signed 4-bit integer values.
    I4 = 21,

    /// [`BufferType`] that represents signed 8-bit integer values.
    I8 = 2,

    /// [`BufferType`] that represents signed 16-bit integer values.
    I16 = 3,

    /// [`BufferType`] that represents signed 32-bit integer values.
    I32 = 4,

    /// [`BufferType`] that represents signed 64-bit integer values.
    I64 = 5,

    /// [`BufferType`] that represents unsigned 1-bit integer values. Note that this type is not supported in PJRT.
    U1 = 31,

    /// [`BufferType`] that represents unsigned 2-bit integer values.
    U2 = 27,

    /// [`BufferType`] that represents unsigned 4-bit integer values.
    U4 = 22,

    /// [`BufferType`] that represents unsigned 8-bit integer values.
    U8 = 6,

    /// [`BufferType`] that represents unsigned 16-bit integer values.
    U16 = 7,

    /// [`BufferType`] that represents unsigned 32-bit integer values.
    U32 = 8,

    /// [`BufferType`] that represents unsigned 64-bit integer values.
    U64 = 9,

    /// [`BufferType`] that represents 4-bit floating-point values that are represented using a
    /// [microscaling](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
    /// format with 2 exponent bits and 1 mantissa bit. Only finite values are supported (thus the `FN` suffix).
    /// Unlike IEEE floating-point types, infinity and NaN values are not supported.
    F4E2M1FN = 32,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2209.05433) with 3 exponent bits and 4 mantissa bits, and with support for
    /// representing infinity and NaN values similar to existing IEEE floating-point types.
    F8E3M4 = 29,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2209.05433) with 4 exponent bits and 3 mantissa bits, and with support for
    /// representing infinity and NaN values similar to existing IEEE floating-point types.
    F8E4M3 = 28,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2209.05433) with 4 exponent bits and 3 mantissa bits, and without support for
    /// representing infinity values, unlike existing IEEE floating-point types (thus the `FN` suffix). NaN values are
    /// represented with the exponent and mantissa bits all set to `1`. All other bit configurations represent finite
    /// values.
    F8E4M3FN = 20,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2206.02915) with 4 exponent bits and 3 mantissa bits, and without support for
    /// representing infinity values, unlike existing IEEE floating-point types (thus the `FN` suffix). NaN values are
    /// represented with the exponent and mantissa bits all set to `0` and the sign bit is set to `1`. All other bit
    /// configurations represent finite values. Zero values are unsigned (thus the `UZ` suffix).
    ///
    /// The difference between this type and [`BufferType::F8E4M3FN`] is that there is an additional exponent value
    /// available. To keep the same dynamic range as an IEEE-like 8-bit floating-point type, the exponent is biased one
    /// more than would be expected given the number of exponent bits (i.e., bias set to `8`).
    F8E4M3FNUZ = 25,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2209.05433) with 4 exponent bits and 3 mantissa bits and a bias of `11`, and
    /// without support for representing infinity values, unlike existing IEEE floating-point types (thus the `FN`
    /// suffix). NaN values are represented with the exponent and mantissa bits all set to `0` and the sign bit is set
    /// to `1`. All other bit configurations represent finite values. Zero values are unsigned (thus the `UZ` suffix).
    F8E4M3B11FNUZ = 23,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2209.05433) with 5 exponent bits and 2 mantissa bits, and with support for
    /// representing infinity and NaN values similar to existing IEEE floating-point types.
    F8E5M2 = 19,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using the format described in
    /// [this paper](https://arxiv.org/abs/2206.02915) with 5 exponent bits and 2 mantissa bits, and without support for
    /// representing infinity values, unlike existing IEEE floating-point types (thus the `FN` suffix). NaN values are
    /// represented with the exponent and mantissa bits all set to `0` and the sign bit is set to `1`. All other bit
    /// configurations represent finite values. Zero values are unsigned (thus the `UZ` suffix).
    ///
    /// The difference between this type and [`BufferType::F8E5M2`] is that there is an additional exponent value
    /// available. To keep the same dynamic range as an IEEE-like 8-bit floating-point type, the exponent is biased one
    /// more than would be expected given the number of exponent bits (i.e., bias set to `16`).
    F8E5M2FNUZ = 24,

    /// Unsigned 8-bit floating-point format with 5 exponent bits, 3 mantissa bits, and an exponent bias of 15.
    /// An all-ones encoding represents NaN. All other encodings represent finite, non-negative values.
    F8E5M3FNU = 37,

    /// [`BufferType`] that represents 8-bit floating-point values that are represented using a
    /// [microscaling](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
    /// format with 8 exponent bits and no mantissa or sign bits. Only unsigned finite values are supported
    /// (thus the `FNU` suffix). Unlike IEEE floating-point types, infinity and NaN values are not supported.
    F8E8M0FNU = 33,

    /// [`BufferType`] that represents 6-bit floating-point values that are represented using a
    /// [microscaling](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
    /// format with 3 exponent bits and 2 mantissa bits. Only finite values are supported (thus the `FN` suffix).
    /// Unlike IEEE floating-point types, infinity and NaN values are not supported.
    F6E3M2FN = 35,

    /// [`BufferType`] that represents 6-bit floating-point values that are represented using a
    /// [microscaling](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
    /// format with 2 exponent bits and 3 mantissa bits. Only finite values are supported (thus the `FN` suffix).
    /// Unlike IEEE floating-point types, infinity and NaN values are not supported.
    F6E2M3FN = 36,

    /// [`BufferType`] that represents 16-bit floating-point values with 8 exponent bits, 7 mantissa bits, and 1 sign
    /// bit. This type offers a larger dynamic range than [`BufferType::F16`] at the cost of lower precision.
    BF16 = 16,

    /// [`BufferType`] that represents 16-bit floating-point values with 5 exponent bits, 10 mantissa bits, and 1 sign
    /// bit, using the standard IEEE floating-point representation.
    F16 = 10,

    /// [`BufferType`] that represents 32-bit floating-point values with 8 exponent bits, 24 mantissa bits, and 1 sign
    /// bit, using the standard IEEE floating-point representation.
    F32 = 11,

    /// [`BufferType`] that represents 64-bit floating-point values with 11 exponent bits, 53 mantissa bits, and 1 sign
    /// bit, using the standard IEEE floating-point representation.
    F64 = 12,

    /// [`BufferType`] that represents 64-bit complex-valued floating-point values as pairs of
    /// 32-bit real floating-point values.
    C64 = 15,

    /// [`BufferType`] that represents 128-bit complex-valued floating-point values as pairs of
    /// 64-bit real floating-point values.
    C128 = 18,

    /// [`BufferType`] that represents heterogeneous (i.e., polymorphic) sequences of values. This is used for things
    /// like returning multiple values from a computation and representing them as a single buffer. Note that this type
    /// is not supported in PJRT.
    Tuple = 13,

    /// [`BufferType`] that represents opaque data and which is used for passing context-specific data to custom
    /// operations. Note that this type is not supported in PJRT.
    OpaqueType = 14,

    /// [`BufferType`] that represents a buffer of values. [`Shape`]s that have this as their [`Shape::element_type`]
    /// have the underlying value types specified in [`Shape::tuple_shapes`].
    Buffer = 34,
}

/// Shape of an array that describes the number of dimensions in the array, the size of each dimension,
/// and the type of the elements in the array.
///
/// Tuple shapes are represented as rank zero [`Shape`]s with populated [`Shape::tuple_shapes`].
///
/// Refer to [the official XLA documentation](https://openxla.org/xla/shapes) for more information on shapes.
///
/// This type corresponds to `ShapeProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct Shape {
    /// [`BufferType`] of the array elements.
    #[prost(enumeration = "BufferType", tag = "2")]
    pub element_type: i32,

    /// Size (i.e., number of elements) for each dimension in this shape, or an upper bound on the size if the
    /// corresponding dimension is dynamically-sized. In XLA, dimensions are numbered from `0` to `N - 1` for
    /// `N`-dimensional arrays. The first element of this vector corresponds to the size of dimension `0`, the second
    /// corresponds to the size of dimension `1`, etc. An empty vector indicates that this is the [`Shape`] of a scalar
    /// value. Each element in this list must be non-negative. `0` is considered a valid dimension size.
    #[prost(int64, repeated, tag = "3")]
    pub dimensions: Vec<i64>,

    /// Boolean value indicating whether each dimension of this [`Shape`] is dynamically-sized. This vector has the same
    /// size as [`Shape::dimensions`] and if a value is `true`, that means that the corresponding value in `dimensions`
    /// is an upper-bound on the size of that dimension, rather than the actual size.
    #[prost(bool, repeated, tag = "6")]
    pub is_dynamic_dimension: Vec<bool>,

    /// This is only used for [`Shape`]s of tuples and contains the [`Shape`] of each value in the tuple. If this vector
    /// is non-empty, then [`Shape::dimensions`] and [`Shape::is_dynamic_dimension`] must be empty. Similarly, if those
    /// two vectors are non-empty, then this vector must be empty (i.e., they are _mutually exclusive_).
    #[prost(message, repeated, tag = "4")]
    pub tuple_shapes: Vec<Shape>,

    /// [`Layout`] that is used to back this shape and that represents how the values in the corresponding array
    /// are laid out in memory.
    #[prost(message, optional, boxed, tag = "5")]
    pub layout: Option<Box<Layout>>,
}

/// Describes the encoding type of a "level" in a sparse [`Layout`]. XLA uses "dimension" to refer to the axes of the
/// semantic tensor, and "level" to refer to the axes of the actual storage format (i.e., the operational representation
/// of the sparse tensor in memory). The number of dimensions is usually the same as the number of levels, such as in
/// the compressed sparse row (CSR) storage format. However, the encoding can also map dimensions to higher-order
/// levels, such as in the block-sparse row (BSR) storage format, or to lower-order levels, such as when linearizing
/// dimensions as a single level in the storage. For more information on the different encoding types, refer to
/// [this page](https://developers.google.com/mlir-sparsifier/guides/encode).
///
/// This type corresponds to `DimLevelType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum DimensionLevel {
    /// The level is dense (i.e., all entries along this level are stored).
    Dense = 0,

    /// The level is compressed (i.e., only non-zero entries along this level are stored). For a compressed level,
    /// each position (i.e., offset into the storage format) interval is represented compactly with a lower bound,
    /// `position(i)`, and an upper bound, `position(i + 1) - 1`, which implies that successive intervals must appear
    /// in order, without any "holes" between them.
    Compressed = 1,

    /// The corresponding dimension is compressed, but with potential trailing zeros. This level type relaxes the
    /// constraints of the [`DimensionLevel::Compressed`] level type by representing each position interval with
    /// a lower bound, `low(i)`, and an upper bound, `high(i)`, which allows intervals to appear in arbitrary order and
    /// with "elbow" room between them.
    LooseCompressed = 3,

    /// The level is a variant of [`DimensionLevel::Compressed`] that contains a single coordinate (i.e., an index
    /// that is stored explicitly), with no sibling elements for each parent.
    Singleton = 2,
}

/// Tile used in a tiling-based [`Layout`]. For more information refer to
/// [this page](https://openxla.org/xla/tiled_layout).
///
/// This type corresponds to `TileProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct Tile {
    /// Number of elements in each dimension of the [`Tile`], ordered from the most major dimension of the tile to the
    /// most minor dimension of the tile. The dimensions of a tile correspond to a suffix of the dimensions of the
    /// [`Shape`] that is being tiled.
    #[prost(int64, repeated, tag = "1")]
    pub dimensions: Vec<i64>,
}

/// Describes how data is split between different memory spaces. Each [`DimensionSplit`] instance
/// represents a split along one dimension of an array.
///
/// This type corresponds to `SplitConfigProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct DimensionSplit {
    /// Dimension along which an array is split. This refers to a physical dimension such that `0` is the most major
    /// dimension and `rank - 1` is the most minor dimension.
    #[prost(int64, tag = "1")]
    pub dimension: i64,

    /// Indices which specify the points where the splits occur. For example, if the size of the dimension being split
    /// is `1024`, a `split_indices` value of `[512]` indicates that that dimension is split in two equal parts right
    /// in the middle.
    #[prost(int64, repeated, tag = "2")]
    pub split_indices: Vec<i64>,
}

/// Describes how an array is laid out in memory.
///
/// Refer to [the official XLA documentation](https://openxla.org/xla/shapes) for more information on layouts.
///
/// This type corresponds to `LayoutProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct Layout {
    /// Sequence of dimension numbers ordered from the most minor (i.e., the one with the fastest varying index) to the
    /// most major (i.e., the one with the slowest varying index).
    #[prost(int64, repeated, tag = "1")]
    pub minor_to_major: Vec<i64>,

    /// Sparse dimension encoding levels. Refer to the documentation of [`DimensionLevel`] for more information.
    /// This is only relevant for sparse [`Layout`]s.
    #[prost(enumeration = "DimensionLevel", repeated, tag = "9")]
    pub dimension_levels: Vec<i32>,

    /// Boolean value for each dimension level that indicates if that dimension level is "unique". This vector is
    /// either parallel to [`Layout::dimension_levels`] or empty (in which case all dimension levels are assumed to be
    /// unique). A dimension level is "unique" if there are no duplicate coordinates (i.e., indices that are stored
    /// explicitly) in the storage. This is only relevant for sparse [`Layout`]s.
    #[prost(bool, repeated, tag = "13")]
    pub is_dimension_level_unique: Vec<bool>,

    /// Boolean value for each dimension level that indicates if that dimension level is "ordered". This vector is
    /// either parallel to [`Layout::dimension_levels`] or empty (in which case all dimension levels are assumed to be
    /// ordered). A dimension level is "ordered" if the coordinates (i.e., indices that are stored explicitly) are
    /// sorted in the storage and can thus not appear in an arbitrary order. This is only relevant for sparse
    /// [`Layout`]s.
    #[prost(bool, repeated, tag = "14")]
    pub is_dimension_level_ordered: Vec<bool>,

    /// Sequence of [`Tile`]s that are used in this layout. The tiles are nested with the outermost tiling being the
    /// first tiling in the sequence. For more information on tiling-based [`Layout`]s refer to
    /// [this page](https://openxla.org/xla/tiled_layout).
    #[prost(message, repeated, tag = "6")]
    pub tiles: Vec<Tile>,

    /// [`DimensionSplit`]s specify how the underlying data is split between different memory spaces.
    #[prost(message, repeated, tag = "17")]
    pub splits: Vec<DimensionSplit>,

    /// The array is padded at the end so that its total number of elements is a multiple of this number. Tiling
    /// effectively pads, reshapes, and transposes the shape of an array to another shape. This alignment additionally
    /// pads the resulting array so that its total number of elements is a multiple of the specified number. This is
    /// useful in cases where we want a layout that does not tile the data but still requires it to be padded to a
    /// certain number of elements. If omitted or set to `0`, it will be treated as `1`.
    #[prost(int64, optional, tag = "16")]
    pub alignment: Option<i64>,

    /// Number of bits of each element.
    #[prost(int64, optional, tag = "7")]
    pub element_size_in_bits: Option<i64>,

    /// Memory space in which the array resides. The integer value is interpreted in a backend-specific manner.
    #[prost(int64, optional, tag = "8")]
    pub memory_space: Option<i64>,

    /// [`BufferType`] used for indices into a sparse array. This must be set to one of the unsigned integer types
    /// (i.e., [`BufferType::U1`], [`BufferType::U2`], [`BufferType::U4`], [`BufferType::U8`], [`BufferType::U16`],
    /// [`BufferType::U32`], or [`BufferType::U64`]). If not provided, then the XLA compiler will use the largest
    /// unsigned integer that is naturally supported by the target device. This is only relevant for sparse [`Layout`]s.
    #[prost(enumeration = "BufferType", optional, tag = "11")]
    pub index_type: Option<i32>,

    /// [`BufferType`] used for pointers into a sparse array. This must be set to one of the unsigned integer types
    /// (i.e., [`BufferType::U1`], [`BufferType::U2`], [`BufferType::U4`], [`BufferType::U8`], [`BufferType::U16`],
    /// [`BufferType::U32`], or [`BufferType::U64`]). If not provided, then the XLA compiler will use the largest
    /// unsigned integer that is naturally supported by the target device. This is only relevant for sparse [`Layout`]s.
    #[prost(enumeration = "BufferType", optional, tag = "12")]
    pub pointer_type: Option<i32>,

    /// Optional physical, on-device, dense [`Shape`] used to represent the shape this sparse [`Layout`] belongs to.
    /// This is only relevant for sparse [`Layout`]s.
    #[prost(message, optional, boxed, tag = "10")]
    pub physical_shape: Option<Box<Shape>>,

    /// Size of the dynamic shape metadata that is in front of the shape data in bytes. This field may be non-zero for
    /// a static shape whose associated buffer is for a dynamic shape (e.g., as a result of the `SliceToDynamic`
    /// operation).
    #[prost(int64, optional, tag = "15")]
    pub dynamic_shape_metadata_prefix_size_in_bytes: Option<i64>,
}

/// Type of optimization profile that can be associated with an operation.
///
/// This type corresponds to `ProfileType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ProfileType {
    /// Invalid profile type (default).
    Invalid = 0,

    /// Window-based profile.
    Window = 1,

    /// Flag-style profile.
    Flag = 2,

    /// Integer-valued profile.
    Integer = 3,
}

/// Source of the optimization profile associated with an operation.
///
/// This type corresponds to `ProfileSource` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ProfileSource {
    /// Unknown profile source.
    UnknownSource = 0,

    /// Profile is embedded in the executable.
    Embedded = 1,

    /// Profile is retrieved remotely.
    Remote = 2,
}

/// Compilation event that triggered profile usage.
///
/// This type corresponds to `CompilationEvent` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CompilationEvent {
    /// Unknown compilation event.
    UnknownEvent = 0,

    /// First compilation of a program.
    FirstCompilation = 1,

    /// Recompilation of a program.
    Recompilation = 2,
}

/// Strategy used to generate an optimization profile.
///
/// This type corresponds to `ProfileGenerationStrategy` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ProfileGenerationStrategy {
    /// Unknown profile generation strategy.
    Unknown = 0,

    /// Genetic algorithm profile search.
    Ga = 1,

    /// FANTA profile search.
    Fanta = 2,

    /// CFO profile search.
    Cfo = 3,

    /// Exhaustive profile search.
    Exhaustive = 4,

    /// Learned cost-model profile search using a Graph Neural Network.
    LcmGnn = 5,

    /// Learned cost-model profile search using a Mixture-of-Experts model.
    LcmMoe = 6,
}

/// Profile details associated with an [`OpMetadata`] instance.
///
/// This type corresponds to `OpMetadata.ProfileInfo` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct OpMetadataProfileInfo {
    /// Types of optimization profiles that apply to the operation.
    #[prost(enumeration = "ProfileType", repeated, tag = "1")]
    pub profile_type: Vec<i32>,

    /// Relative speedup of the tuned configuration compared to the default configuration.
    #[prost(double, tag = "2")]
    pub relative_speedup: f64,

    /// Source of the profile information.
    #[prost(enumeration = "ProfileSource", tag = "3")]
    pub profile_source: i32,

    /// Compilation event that triggered usage of this profile.
    #[prost(enumeration = "CompilationEvent", tag = "4")]
    pub compilation_event: i32,

    /// Strategy used to produce this profile.
    #[prost(enumeration = "ProfileGenerationStrategy", tag = "5")]
    pub profile_generation_strategy: i32,
}

/// Source of the data carried by a [`Payload`].
///
/// This type corresponds to `Payload.payload_source` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Oneof)]
pub enum PayloadSource {
    /// Inlined payload value.
    #[prost(bytes, tag = "1")]
    Value(Vec<u8>),

    /// Reference to an entry in the `HloModuleProto.payloads` list.
    #[prost(int64, tag = "2")]
    Id(i64),
}

/// String payload that can be either stored inline (when small) or interned in the owning module's payloads list
/// (when large).
///
/// This type corresponds to `Payload` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct Payload {
    /// Source of the data carried by this payload.
    #[prost(oneof = "PayloadSource", tags = "1, 2")]
    pub payload_source: Option<PayloadSource>,
}

/// Symbolization metadata attached to an HLO operation.
///
/// This type corresponds to `OpMetadata` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "6, 7, 11, 13, 14")]
pub struct OpMetadata {
    /// Framework operation type that generated this XLA operation.
    #[prost(string, tag = "1")]
    pub op_type: String,

    /// User-visible operation name.
    #[prost(string, tag = "2")]
    pub op_name: String,

    /// Source file associated with this operation.
    #[prost(string, tag = "3")]
    pub source_file: String,

    /// Source line number associated with this operation.
    #[prost(int32, tag = "4")]
    pub source_line: i32,

    /// Ending source line number associated with this operation.
    #[prost(int32, tag = "17")]
    pub source_end_line: i32,

    /// Source column number associated with this operation.
    #[prost(int32, tag = "18")]
    pub source_column: i32,

    /// Ending source column number associated with this operation.
    #[prost(int32, tag = "19")]
    pub source_end_column: i32,

    /// Deprecated profile type annotations.
    #[deprecated]
    #[prost(enumeration = "ProfileType", repeated, tag = "5")]
    pub profile_type: Vec<i32>,

    /// Size of generated code for this operation (in bytes).
    #[prost(int64, tag = "8")]
    pub size_of_generated_code_in_bytes: i64,

    /// Size of the operation working set in fast device memory (in bytes).
    #[prost(int64, tag = "9")]
    pub size_of_memory_working_set_in_bytes: i64,

    /// Profile information associated with this operation.
    #[prost(message, optional, tag = "10")]
    pub profile_info: Option<OpMetadataProfileInfo>,

    /// Deduplicated operation name used for grouping equivalent operations.
    #[prost(string, tag = "12")]
    pub deduplicated_name: String,

    /// 1-based stack frame index associated with this operation.
    #[prost(int32, tag = "15")]
    pub stack_frame_id: i32,

    /// Scheduled instruction name for this operation.
    #[prost(string, tag = "16")]
    pub scheduling_name: String,

    /// Metadata payload that may be stored inline as a value or by ID into the `HloModuleProto.payloads` list
    /// during module serialization.
    #[prost(message, optional, tag = "20")]
    pub metadata_payload: Option<Payload>,

    /// Estimated instruction latency in microseconds used by the latency hiding scheduler when
    /// [cost model statistics](DebugOptions::xla_gpu_collect_cost_model_stats) are enabled.
    #[prost(float, tag = "21")]
    pub scheduler_cost_us: f32,

    /// Name of the estimator that supplied [the scheduler's latency estimate](Self::scheduler_cost_us).
    #[prost(string, tag = "22")]
    pub scheduler_cost_source: String,
}

/// Axis in a device [`Mesh`].
///
/// This type corresponds to `MeshProto.MeshAxis` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct MeshAxis {
    /// Axis name.
    #[prost(string, tag = "1")]
    pub name: String,

    /// Axis size.
    #[prost(int64, tag = "2")]
    pub size: i64,
}

/// Transform applied to iota-generated device IDs to produce the device ordering of a [`Mesh`].
///
/// This type corresponds to `MeshProto.IotaTransform` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct MeshIotaTransform {
    /// Dimensions used to reshape the iota-generated device IDs.
    #[prost(int64, repeated, tag = "1")]
    pub reshape_dims: Vec<i64>,

    /// Permutation applied after reshaping the iota-generated device IDs.
    #[prost(int64, repeated, tag = "2")]
    pub transpose_perm: Vec<i64>,
}

/// Logical mesh used by named shardings.
///
/// This type corresponds to `MeshProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct Mesh {
    /// Mesh axes.
    #[prost(message, repeated, tag = "1")]
    pub axes: Vec<MeshAxis>,

    /// Optional explicit device ordering for the mesh.
    #[prost(int64, repeated, tag = "2")]
    pub device_ids: Vec<i64>,

    /// Optional transform applied to iota-generated device IDs to produce the device ordering of the mesh.
    #[prost(message, optional, tag = "3")]
    pub iota_transform: Option<MeshIotaTransform>,
}

/// Sub-axis reference for a split mesh axis.
///
/// This type corresponds to `AxisRefProto.SubAxis` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct AxisReferenceSubAxis {
    /// Product of axis sizes to the left of the sub-axis.
    #[prost(int64, tag = "1")]
    pub pre_size: i64,

    /// Size of the referenced sub-axis.
    #[prost(int64, tag = "2")]
    pub size: i64,
}

/// Reference to a full mesh axis or a split sub-axis.
///
/// This type corresponds to `AxisRefProto` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct AxisReference {
    /// Index into [`Mesh::axes`].
    #[prost(int64, tag = "1")]
    pub mesh_axis_index: i64,

    /// Optional split sub-axis descriptor.
    #[prost(message, optional, tag = "2")]
    pub sub_axis_info: Option<AxisReferenceSubAxis>,
}

/// Sharding of a single logical tensor dimension in a [`NamedSharding`].
///
/// This type corresponds to `NamedShardingProto.DimensionSharding` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct NamedShardingDimension {
    /// Ordered mesh axes used to shard this dimension from major to minor.
    #[prost(message, repeated, tag = "1")]
    pub axes: Vec<AxisReference>,

    /// If `true`, this dimension is closed and cannot be further sharded.
    #[prost(bool, tag = "2")]
    pub is_closed: bool,
}

/// Reduction operation applied along the unreduced axes of a [`NamedSharding`].
///
/// This type corresponds to `NamedShardingProto.ReductionOpProto` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ReductionOperation {
    /// Sum reduction.
    Sum = 0,

    /// Maximum reduction.
    Max = 1,

    /// Minimum reduction.
    Min = 2,
}

/// Named sharding representation bound to a specific [`Mesh`].
///
/// This type corresponds to `NamedShardingProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "1")]
pub struct NamedSharding {
    /// Mesh used by this named sharding.
    #[prost(message, optional, tag = "2")]
    pub mesh: Option<Mesh>,

    /// Per-dimension sharding assignments.
    #[prost(message, repeated, tag = "3")]
    pub dim_shardings: Vec<NamedShardingDimension>,

    /// Explicitly replicated mesh axes.
    #[prost(message, repeated, tag = "4")]
    pub replicated_axes: Vec<AxisReference>,

    /// Mesh axes along which values are unreduced.
    #[prost(message, repeated, tag = "5")]
    pub unreduced_axes: Vec<AxisReference>,

    /// Reduction operation applied along the unreduced axes.
    #[prost(enumeration = "ReductionOperation", tag = "8")]
    pub reduction_op: i32,

    /// Metadata that records the origin of this sharding.
    #[prost(message, repeated, tag = "6")]
    pub metadata: Vec<OpMetadata>,

    /// Mesh axes that are user-controlled.
    #[prost(message, repeated, tag = "7")]
    pub manual_axes: Vec<AxisReference>,
}

/// Type of an [`OpSharding`].
///
/// This type corresponds to `OpSharding.Type` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum OpShardingType {
    /// Replicated across all devices.
    Replicated = 0,

    /// Maximal sharding (single device executes the operation).
    Maximal = 1,

    /// Tuple sharding where only [`OpSharding::tuple_shardings`] is meaningful.
    Tuple = 2,

    /// Tiled sharding described by tile shape and assignments.
    Other = 3,

    /// Manually sharded operation.
    Manual = 4,

    /// Placeholder sharding with lowest precedence.
    Unknown = 5,

    /// Unreduced sharding where outputs are not all-reduced.
    Unreduced = 6,
}

/// Grouping behavior for shard groups.
///
/// This type corresponds to `OpSharding.ShardGroupType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ShardGroupType {
    /// Hard restriction where an operation must match another operation's sharding exactly.
    As = 0,

    /// Soft restriction where an operation prefers matching shardings with the group.
    Like = 1,
}

/// Describes how an operation is partitioned across devices.
///
/// This type corresponds to `OpSharding` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct OpSharding {
    /// Kind of sharding represented by this message.
    #[prost(enumeration = "OpShardingType", tag = "1")]
    pub r#type: i32,

    /// Shape of each sharded tile.
    #[prost(message, optional, tag = "2")]
    pub tile_shape: Option<Shape>,

    /// Shape of the tile-assignment tensor.
    #[prost(int64, repeated, tag = "3")]
    pub tile_assignment_dimensions: Vec<i64>,

    /// Flattened list of assigned device IDs.
    #[prost(int64, repeated, tag = "4")]
    pub tile_assignment_devices: Vec<i64>,

    /// Flattened tuple element shardings for tuple-shaped values. Under named sharding, each element is a leaf with
    /// only its [named sharding](Self::named_sharding) populated.
    #[prost(message, repeated, tag = "5")]
    pub tuple_shardings: Vec<OpSharding>,

    /// If `true`, replicate across the final tile-assignment dimension.
    #[prost(bool, tag = "6")]
    pub replicate_on_last_tile_dim: bool,

    /// Metadata that records the origin of this sharding.
    #[prost(message, repeated, tag = "7")]
    pub metadata: Vec<OpMetadata>,

    /// Sharding type for each trailing tile-assignment subgroup dimension.
    #[prost(enumeration = "OpShardingType", repeated, tag = "8")]
    pub last_tile_dims: Vec<i32>,

    /// Dimensions used to reshape iota-generated device IDs.
    #[prost(int64, repeated, tag = "9")]
    pub iota_reshape_dims: Vec<i64>,

    /// Permutation applied after reshaping iota-generated device IDs.
    #[prost(int32, repeated, tag = "10")]
    pub iota_transpose_perm: Vec<i32>,

    /// If `true`, this operation participates in a shard group.
    #[prost(bool, tag = "11")]
    pub is_shard_group: bool,

    /// Unique identifier for the shard group.
    #[prost(int64, tag = "12")]
    pub shard_group_id: i64,

    /// Grouping behavior for shard-group propagation.
    #[prost(enumeration = "ShardGroupType", tag = "13")]
    pub shard_group_type: i32,

    /// Optional named sharding representation. When populated, legacy fields are ignored.
    #[prost(message, optional, tag = "14")]
    pub named_sharding: Option<NamedSharding>,
}

/// Contains a list of compilation environments. Currently [`DebugOptions`] contains a collection of flags that are
/// the union of flags for multiple different compilation environments. Eventually, those flags will be moved to the
/// specific compilation environments that they apply to.
///
/// This type corresponds to `CompilationEnvironmentsProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct CompilationEnvironments {
    /// List that contains compilation environments.
    #[prost(message, repeated, tag = "1")]
    pub environments: Vec<ProtoAny>,
}

/// Contains flags which affect compilation for GPU environments. This is currently empty but will eventually contain
/// GPU-related flags that are currently in [`DebugOptions`] and will be moved here.
///
/// This type corresponds to `GpuCompilationEnvironment` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct GpuCompilationEnvironment {
    /// Temporary dummy flag that will eventually be replaced with actual compilation flags for the GPU backend.
    #[prost(int64, tag = "1")]
    pub dummy_flag: i64,
}

/// Represent a range of contiguous integer numbers.
///
/// This type corresponds to `IntRangeInclusive` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct Range {
    /// First integer value in the range (inclusive).
    #[prost(int64, tag = "1")]
    pub first: i64,

    /// Last integer value in the range (inclusive).
    #[prost(int64, tag = "2")]
    pub last: i64,
}

/// Set of filters for limiting the thunk buffer debug instrumentation to specific thunks. This is only meaningful in
/// combination with either [`DebugOptions::xla_gpu_experimental_enable_checksum_tracing_on_thunks`].
///
/// This type corresponds to `ThunkBufferDebugFilter` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct ThunkBufferDebugFilter {
    /// Only thunk IDs matching one or more of these ranges will be included.
    #[prost(message, repeated, tag = "1")]
    pub thunk_id_ranges: Vec<Range>,

    /// Only thunks with profile annotations matching one or more of these regular expressions will be included.
    #[prost(string, repeated, tag = "2")]
    pub profile_annotation_regexes: Vec<String>,
}

/// Filter that allows enabling NCCL symmetric buffers for a subset of collective operations based on their type,
/// size, and operand type.
///
/// This type corresponds to `DebugOptions.CollectiveFilter` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct CollectiveFilter {
    /// Type of collective operation to which this filter applies.
    #[prost(enumeration = "CollectiveOperationType", tag = "1")]
    pub collective: i32,

    /// If set, only collective operations with size less than or equal to this value in bytes will be enabled.
    #[prost(int64, optional, tag = "2")]
    pub max_size_bytes: Option<i64>,

    /// If set, only collective operations with this operand type will be enabled.
    #[prost(enumeration = "BufferType", optional, tag = "3")]
    pub op_type: Option<i32>,
}

/// Code generation backends eligible for auto-tuning during compilation.
///
/// This type corresponds to `xla.autotuner.Backend` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum AutoTuneBackend {
    /// No specific backend is selected.
    Unspecified = 0,

    /// NVIDIA cuDNN library operations.
    Cudnn = 1,

    /// Triton compiler-generated kernels.
    Triton = 2,

    /// NVIDIA cuBLASLt library operations.
    Cublaslt = 4,

    /// AMD hipBLASLt library operations.
    Hipblaslt = 6,

    /// AMD MIOpen library operations.
    Miopen = 7,

    /// Custom GPU kernels.
    CustomKernel = 8,

    /// Block-level GPU fusion emitter.
    BlockLevelEmitter = 9,

    /// Native code generation emitter.
    NativeEmitter = 10,

    /// LLVM kernel emitter.
    LlvmKernelEmitter = 11,

    /// NVIDIA cuBLASLt operations with fission.
    CublasltFission = 13,

    /// Custom kernels with fission.
    CustomKernelFission = 14,

    /// AMD hipBLASLt operations with fission.
    HipblasltFission = 16,

    /// YNNPACK CPU operations.
    Ynnpack = 17,

    /// Block-level CPU fusion emitter.
    BlockLevelEmitterCpu = 18,

    /// TensorIR CUDA Tile fusion emitter.
    TensorIr = 19,

    /// cuDNN fusion code generation based on fission into library operations.
    CudnnFission = 20,
}

/// Controls the behavior of the auto-tuning results cache. Auto-tuning can be expensive and so XLA supports caching the
/// results. This enum controls whether the cache is read-only, updated with new results, or unspecified.
///
/// This type corresponds to `DebugOptions.AutotuneCacheMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum AutoTuneCacheMode {
    /// Unspecified cache mode (default behavior).
    Unspecified = 0,

    /// Load cached results if present, otherwise run auto-tuner and save results.
    Update = 1,

    /// Read-only access to cached auto-tuning results without writing new entries.
    Read = 2,

    /// Write auto-tuning results without reading cached entries.
    WriteOnly = 3,
}

/// Collective operations eligible for custom GPU collective kernels.
///
/// This type corresponds to `DebugOptions.CollectiveKernelType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CollectiveKernelType {
    /// No custom collective kernel.
    Invalid = 0,

    /// All-reduce kernel.
    AllReduce = 1,

    /// All-gather kernel.
    AllGather = 2,

    /// Reduce-scatter kernel.
    ReduceScatter = 3,

    /// All-to-all kernel.
    AllToAll = 4,

    /// All supported collective kernels.
    AllCollectives = 8,
}

/// Controls whether a collective operation is pipelined.
///
/// This type corresponds to `DebugOptions.CollectivePipeliningMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CollectivePipeliningMode {
    /// Select pipelining based on optimization effort.
    Default = 0,

    /// Disable collective pipelining.
    Off = 1,

    /// Enable collective pipelining.
    On = 2,

    /// Pipeline only collectives with a true `is_pipelineable` frontend attribute.
    Explicit = 3,
}

/// Type of collective communication operation supported by XLA. Collective operations are communication primitives
/// used in distributed computing where multiple devices or processes participate in a coordinated data exchange.
///
/// This type corresponds to `DebugOptions.CollectiveOpType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CollectiveOperationType {
    /// No operation (placeholder).
    NoOp = 0,

    /// Combines values from all participants and distributes the result to all participants.
    AllReduce = 1,

    /// Gathers data from all participants and distributes the concatenated result to all participants.
    AllGather = 2,

    /// Reduces data across participants and scatters different portions to each participant.
    ReduceScatter = 3,

    /// Sends data from one participant to all other participants.
    CollectiveBroadcast = 4,

    /// Each participant sends distinct data to every other participant.
    AllToAll = 5,

    /// Routes data between participants according to a permutation pattern.
    CollectivePermute = 6,

    /// [`Self::AllToAll`] variant where each participant can send/receive different amounts of data.
    RaggedAllToAll = 7,

    /// Matches all collective operation types.
    AllCollectives = 8,
}

/// Memory mode for XLA GPU collective operations.
///
/// This type corresponds to `DebugOptions.CollectivesMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CollectivesMode {
    /// Invalid or unrecognized collective memory mode.
    Invalid = 0,

    /// Collective operations use per-device private memory.
    PrivateMemory = 1,

    /// Collective operations use symmetric device memory across participating ranks.
    SymmetricMemory = 2,

    /// Collective operations use peer memory access directly.
    PeerMemory = 3,
}

/// GPU command types for command buffer recording and execution. Command buffers allow batching multiple GPU operations
/// together for more efficient execution. This enum identifies the type of command being recorded.
///
/// This type corresponds to `DebugOptions.CommandBufferCmdType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CommandBufferCommandType {
    /// Invalid or unrecognized command type.
    Invalid = 0,

    /// Fusion kernel (i.e., multiple operations fused into a single kernel).
    Fusion = 1,

    /// NVIDIA cuBLAS library call.
    Cublas = 2,

    /// NVIDIA cuBLASLt library call.
    Cublaslt = 8,

    /// NVIDIA cuDNN library call.
    Cudnn = 3,

    /// Collective communication operations.
    Collectives = 4,

    /// Conditional control flow (i.e., if/else branches) constructs.
    Conditional = 5,

    /// While loop control flow constructs.
    While = 6,

    /// Custom call operations (user-defined or external library calls).
    CustomCall = 7,

    /// Dynamic slice fusion (i.e., fusion with dynamic indexing) operation.
    DynamicSliceFusion = 9,

    /// Convolution operation.
    Convolution = 11,

    /// Host execution command.
    HostExecute = 12,

    /// Collective communication implemented by a custom kernel.
    CollectivesKernel = 13,
}

/// Controls whether the GPU backend may use deviceless CUB calls during compilation.
///
/// This type corresponds to `DebugOptions.DevicelessCubMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum DevicelessCubMode {
    /// Deviceless CUB behavior is unspecified.
    Unset = 0,

    /// Deviceless CUB is disabled.
    Disabled = 1,

    /// Deviceless CUB is enabled with fallback behavior.
    WithFallback = 2,

    /// Deviceless CUB is enabled without fallback behavior.
    NoFallback = 3,

    /// Deviceless CUB is forced on without fallback behavior.
    ForceOnNoFallback = 4,
}

/// Controls the execution scheduling strategy within GPU command buffers. This enum determines how operations within a
/// command buffer are scheduled for execution, affecting parallelism and performance.
///
/// This type corresponds to `DebugOptions.CommandBufferSchedulingMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CommandBufferSchedulingMode {
    /// Sequential command execution (i.e., no overlap between operations).
    Serialize = 0,

    /// Identify concurrent operations via data dependency analysis and executes them in parallel.
    Concurrent = 1,

    /// Use the latency-hiding scheduler strategy to overlap independent operations.
    LatencyHidingScheduler = 2,

    /// Allow concurrent execution within latency-bound command-buffer regions.
    ConcurrentRegions = 3,
}

/// Controls when cuDNN fusions are compiled in "deviceless" mode, meaning driven purely by the device description
/// without a live cuDNN handle. Deviceless compilation requires cuDNN version 9.23 or newer.
///
/// This type corresponds to `DebugOptions.CudnnDevicelessCompilationMode` in
/// [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CudnnDevicelessCompilationMode {
    /// Deviceless cuDNN compilation behavior is unspecified.
    Unset = 0,

    /// Never use deviceless compilation; always require a live device.
    Disabled = 1,

    /// Use deviceless compilation only when no live device is available (e.g., ahead-of-time compilation);
    /// use the device-dependent path otherwise.
    Auto = 2,

    /// Always use deviceless compilation, even when a live device is available. This provides a testing path
    /// toward deprecating the device-dependent path.
    Always = 3,
}

/// Controls how runtime verification checks behave when issues are detected. This enum is used by various detection
/// mechanisms to specify whether to ignore issues, warn about them, or fail compilation/execution.
///
/// This type corresponds to `DebugOptions.DetectionMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum DetectionMode {
    /// No checks enabled, meaning that issues are ignored.
    None = 0,

    /// Log warnings when issues are detected, but continue execution.
    Warning = 1,

    /// Halt compilation or execution when issues are detected.
    Fail = 2,

    /// Dump information about detected issues, while continuing execution.
    Dump = 3,
}

/// Experimental features available to XLA's tiled emitters.
///
/// This type corresponds to `DebugOptions.ExperimentalTilingOption` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ExperimentalTilingOption {
    /// No feature specified.
    Unspecified = 0,

    /// Enable all experimental tiling features.
    All = 1,

    /// Allow padding before the first element of a dimension.
    LowPadding = 2,

    /// Read the tiling configuration relative to an anchor instruction.
    NewConfig = 3,

    /// Tile gather operations.
    Gather = 4,

    /// Tile windowed reductions.
    ReduceWindow = 5,

    /// Tile scatter operations.
    Scatter = 6,

    /// Allow a tile to span multiple concatenated operands in an existing fusion.
    UnalignedConcatenate = 7,
}

/// Controls the usage of the `libnvjitlink` library for PTX linking on NVIDIA GPUs. `libnvjitlink` is NVIDIA's library
/// for just-in-time linking of PTX code. This enum controls whether XLA uses it for linking GPU kernels.
///
/// This type corresponds to `DebugOptions.LibNvJitLinkMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum LibNvJitLinkMode {
    /// Automatically use the library if available, avoiding known buggy versions.
    Auto = 0,

    /// Never use the library; always use alternative linking methods.
    Disabled = 1,

    /// Always use the library; fail the compilation if the library is unavailable.
    Enabled = 2,
}

/// Specifies the type of operation pattern for CPU library fusion. The XLA CPU backend can fuse certain operation
/// patterns into optimized library calls. This enum identifies the fusion pattern type.
///
/// This type corresponds to `DebugOptions.LibraryFusionType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum LibraryFusionType {
    /// Invalid or unrecognized fusion type.
    Invalid = 0,

    /// Matrix multiplication (i.e., dot product) fused with surrounding element-wise operations.
    Dot = 1,

    /// Fused element-wise operations.
    Elementwise = 2,

    /// Fused reduction operations.
    Reduce = 3,

    /// Standalone matrix multiplication (i.e., dot product) operation (i.e., not fused with surrounding operations).
    IndividualDot = 4,

    /// Standalone convolution operation (i.e., not fused with surrounding operations).
    IndividualConvolution = 5,
}

/// Represents the type of algorithm to use for automatic buffer partitioning assignment in
/// _Single Program Multiple Data (SPMD)_ partitioning. These algorithms determine how to assign partitioning strategies
/// to operations when using automatic SPMD partitioning.
///
/// This type corresponds to `DebugOptions.PartitioningAlgorithm` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum PartitioningAlgorithm {
    /// No automatic partitioning (i.e., use manual sharding annotations).
    Noop = 0,

    /// Experimental partitioning algorithm variant 0.
    Exp0 = 1,

    /// Experimental partitioning algorithm variant 1.
    Exp1 = 2,

    /// Experimental partitioning algorithm variant 2.
    Exp2 = 3,
}

/// Controls GPU pipeline parallelism optimizations for _Single Program Multiple Data (SPMD)_-partitioned programs.
/// Pipeline parallelism overlaps computation and communication to improve throughput in distributed training scenarios.
///
/// This type corresponds to `DebugOptions.PipelineParallelismOptLevel` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum PipelineParallelismOptLevel {
    /// Disable pipeline parallelism optimizations.
    Disable = 0,

    /// Enable pipeline parallelism optimizations, including collective-permute decomposition
    /// for overlapping send/receive operations.
    Enable = 1,
}

/// Controls the strictness level for Profile-Guided Latency Estimator (PGLE) validation. PGLE uses Feedback-Directed
/// Optimization (FDO) profiles to estimate operation latencies. This enum controls how strictly the compiler validates
/// that the profile matches the current program.
///
/// This type corresponds to `DebugOptions.PGLEStrictnessLevel` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum PgleStrictnessLevel {
    /// No validation (i.e., mismatches between profile and program are ignored).
    Off = 0,

    /// Log warnings when instructions in the program are missing from the profile.
    Warning = 1,

    /// Halt compilation when the profile does not match the program.
    Error = 2,
}

/// Implementation of ragged all-to-all on GPUs.
///
/// This type corresponds to `DebugOptions.RaggedAllToAllImpl` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum RaggedAllToAllImplementation {
    /// Use the one-shot kernel and decompose transfers between hosts.
    OneShot = 0,

    /// Use the NCCL device kernel for both local and remote peers.
    DeviceKernel = 1,

    /// Submit NCCL transfers from the host.
    NcclFallback = 2,

    /// Pad the operands and use a dense all-to-all for debugging.
    ReferenceDecomposer = 3,

    /// Use the GXL backend for testing.
    Gxl = 4,
}

/// Controls runtime shape validation policies for XLA programs. Shape checking verifies that tensor shapes at runtime
/// match the expected shapes from compilation. This enum controls when and how this verification occurs.
///
/// This type corresponds to `DebugOptions.ShapeChecks` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ShapeChecks {
    /// No shape verification (i.e., outputs may contain garbage if shapes mismatch at runtime).
    Ignore = 0,

    /// Validate shapes at runtime. This may add some synchronization overhead.
    Runtime = 1,

    /// Reject programs at compile time unless shapes can be proven correct statically.
    Compilation = 2,
}

/// Specifies where training step markers are emitted in XLA programs. Step markers are used for profiling and
/// performance analysis to identify training step boundaries. This enum controls where in the program structure
/// these markers are placed.
///
/// This type corresponds to `DebugOptions.StepMarkerLocation` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum StepMarkerLocation {
    /// Emit step markers at program entry (default).
    StepMarkAtEntry = 0,

    /// Emit step markers at each iteration of the top-level while loop (typically the training loop).
    StepMarkAtTopLevelWhileLoop = 1,

    /// Emit step markers at each iteration of the second-level (nested) while loop.
    StepMarkAtSecondLevelWhileLoop = 3,

    /// Do not emit any step markers.
    StepMarkNone = 2,
}

/// Controls while loop unrolling strategies in XLA. Loop unrolling can improve performance by reducing loop overhead
/// and enabling better optimization opportunities, but increases code size and compilation time.
///
/// This type corresponds to `DebugOptions.WhileLoopUnrolling` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum WhileLoopUnrolling {
    /// Do not unroll while loops.
    NoUnroll = 0,

    /// Use a double-buffering strategy where we unroll by a factor of 2 to overlap computation with communication.
    DoubleBuffer = 1,

    /// Completely unroll the loop using the double-buffering technique.
    FullUnroll = 2,

    /// Automatically decide whether to unroll based on the presence of collective operations (i.e., loop unrolling
    /// is enabled if we have at least one collective operation in the loop body).
    AutoUnroll = 3,

    /// Unroll only loops that are annotated with the `_xla_loop_unroll_strategy` attribute.
    ManualUnroll = 4,
}

/// Controls XNNPACK graph fusion strategies for the XLA CPU backend. [XNNPACK](https://github.com/google/XNNPACK) is
/// an optimized library for neural network inference on CPUs. This enum controls how aggressively XLA fuses operations
/// into XNNPACK subgraphs.
///
/// This type corresponds to `DebugOptions.XnnGraphFusionMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum XnnGraphFusionMode {
    /// Disable XNNPACK graph fusion.
    Disabled = 0,

    /// Use greedy fusion strategy (i.e., fuse operations when beneficial according to a cost model).
    Greedy = 1,

    /// Enhanced [`Self::Greedy`] fusion approach with additional heuristics.
    GreedySlinky = 2,

    /// Bypass the cost model and always fuse when possible.
    BypassCostModel = 3,
}

/// CPU optimization preset.
///
/// This type corresponds to `DebugOptions.CpuOptPreset` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CpuOptimizationPreset {
    /// Use the default optimization preset.
    Default = 0,

    /// Favor executable runtime performance.
    FastRuntime = 1,

    /// Favor compilation speed.
    FastCompile = 2,
}

/// CPU scheduling policy.
///
/// This type corresponds to `DebugOptions.CpuSchedulerType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CpuSchedulerType {
    /// Balance memory consumption and concurrency.
    Default = 0,

    /// Minimize memory consumption.
    MemoryOptimized = 1,

    /// Maximize concurrency, potentially increasing memory use.
    ConcurrencyOptimized = 2,
}

/// Virtual address remapping policy for GPU command buffers.
///
/// This type corresponds to `DebugOptions.CommandBufferUpdateMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CommandBufferUpdateMode {
    /// Use dynamic addresses and update commands when addresses change.
    AlwaysUpdate = 0,

    /// Give preallocated temporary buffers fixed virtual addresses.
    SkipTemp = 1,

    /// Give temporary buffers and buffers with profiled stable addresses fixed virtual addresses.
    SkipProfiled = 2,
}

/// Controls whether temporary GPU buffers may share output allocations. Isolating temporaries avoids command buffer
/// updates when output addresses change between executions and can increase peak device memory use.
///
/// This type corresponds to `DebugOptions.TempBufferMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum TempBufferMode {
    /// Use the compiler's default buffer assignment policy.
    Unspecified = 0,

    /// Allow temporary buffers to share output allocations.
    TempsMayShareOutputs = 1,

    /// Keep temporary buffers out of all output allocations, including those aliased with input parameters.
    IsolateTempsFromAllOutputs = 2,

    /// Allow sharing only with donated output allocations. Declining donation at runtime can still change addresses.
    IsolateTempsFromNonDonatedOutputs = 3,
}

/// Triton policy when deterministic GPU operations are requested.
///
/// This type corresponds to `DebugOptions.DeterministicOpsTritonMode` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum DeterministicOperationsTritonMode {
    /// Use the default policy.
    Unset = 0,

    /// Disable Triton.
    Off = 1,

    /// Allow Triton without checking its determinism.
    Unchecked = 2,
}

/// Compilation stage at which an executable may return its HLO early.
///
/// This type corresponds to `DebugOptions.EarlyExitPoint` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum EarlyExitPoint {
    /// Compile through the normal pipeline.
    Unset = 0,

    /// Exit after configuration assignment.
    AfterConfigAssignment = 1,
}

/// Debugging options for XLA compilation and execution. These options control various aspects of the XLA compiler and
/// runtime, including optimizations, debugging features, and backend-specific settings. Many of these options are
/// experimental or internal and may change without notice.
///
/// We use the following naming convention for these options:
///
///   - **Backend-Agnostic Options:** `xla_$flag_name`
///   - **Backend-Specific Options:** `xla_$backend_$flag_name`
///
/// The flags are grouped by backend and are sorted alphabetically by the flag name within each group.
///
/// For more information, refer to the [official XLA documentation](https://openxla.org/xla/flags_guidance).
///
/// This type corresponds to `DebugOptions` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(
    reserved = "5, 63, 80, 93, 94, 98, 117, 130, 133, 134, 139, 141, 143, 152, 156, 158, 160, 161, 162, 165, 167, 168, 169, 171, 172, 173, 176, 177, 178, 179, 180, 183, 184, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 204, 206, 207, 211, 214, 217, 218, 220, 221, 226, 227, 229, 230, 231, 233, 234, 235, 238, 239, 241, 242, 243, 249, 263, 264, 266, 270, 271, 275, 276, 278, 279, 281, 282, 286, 292, 295, 298, 299, 300, 302, 303, 309, 313, 314, 316, 319, 320, 325, 326, 332, 334, 346, 352, 354, 355, 358, 361, 367, 369, 371, 376, 385, 388, 389, 394, 396, 398, 402, 413, 420, 423, 430, 434, 435, 442, 443, 445, 446, 450, 456, 458, 464, 475, 477, 480"
)]
pub struct DebugOptions {
    /// If `true`, host-to-host copies will be allowed even when automatic host compute offloading is disabled.
    #[prost(bool, optional, tag = "439")]
    pub xla_allow_h2h_copy_when_automatic_host_compute_offload_disabled: Option<bool>,

    /// If `true`, then an error will be raised whenever the host offloader would have otherwise automatically
    /// offloaded some computation to the host.
    #[prost(bool, optional, tag = "408")]
    pub xla_disable_automatic_host_compute_offload: Option<bool>,

    /// If `true`, get-tuple-element instructions will be compacted when printing HLO.
    #[prost(bool, optional, tag = "495")]
    pub xla_dump_compact_gte: Option<bool>,

    /// If `false` some timers will be disabled. This is useful during auto-tuning to avoid timer overhead.
    #[prost(bool, optional, tag = "436")]
    pub xla_enable_scoped_logging_timers: Option<bool>,

    /// If `true`, hash-based cycle detection will be performed in fixed-point loops during compilation.
    #[prost(bool, optional, tag = "370")]
    pub xla_hlo_pass_fix_detect_cycles: Option<bool>,

    /// If `true`, shardings will be kept after _Single Program Multiple Data (SPMD)_ partitioning.
    #[prost(bool, optional, tag = "419")]
    pub xla_keep_shardings_after_spmd: Option<bool>,

    /// If `true`, compilation will fail if the HLO fixing pass cannot converge after a fixed number of iterations.
    #[prost(bool, optional, tag = "363")]
    pub xla_unsupported_crash_on_hlo_pass_fix_max_iterations: Option<bool>,

    /// If `true`, compilation will fail if a pass reports that it changed the HLO, but in fact it did not.
    #[prost(bool, optional, tag = "379")]
    pub xla_unsupported_crash_on_hlo_pass_noop_change: Option<bool>,

    /// If `true`, compilation will fail if a pass reports that it did not change the HLO, but in fact it did.
    #[prost(bool, optional, tag = "380")]
    pub xla_unsupported_crash_on_hlo_pass_silent_hlo_change: Option<bool>,

    /// Number of seconds to wait before terminating a rendezvous call.
    #[prost(int32, optional, tag = "417")]
    pub xla_cpu_collective_call_terminate_timeout_seconds: Option<i32>,

    /// Number of seconds to wait before warning about a stuck rendezvous call.
    #[prost(int32, optional, tag = "418")]
    pub xla_cpu_collective_call_warn_stuck_seconds: Option<i32>,

    /// Number of seconds to wait before terminating a collective operation.
    #[prost(int32, optional, tag = "438")]
    pub xla_cpu_collective_timeout_seconds: Option<i32>,

    /// Legacy option for using region analysis during copy insertion. The compiler always uses region analysis.
    #[deprecated = "Copy insertion always uses region analysis."]
    #[prost(bool, optional, tag = "337")]
    pub xla_cpu_copy_insertion_use_region_analysis: Option<bool>,

    /// Sets how often the compiler verifies the emitted modules. Higher levels mean more frequent verification.
    /// Currently, only the values `0` and `1` are supported.
    #[prost(int32, optional, tag = "395")]
    pub xla_cpu_emitter_verification_level: Option<i32>,

    /// If `true`, the HLO module scheduler will be optimized for extracting concurrency at extra memory cost.
    /// The live ranges of temporaries will be extended to allow XLA runtime to schedule independent operations
    /// in parallel on separate threads.
    #[prost(bool, optional, tag = "307")]
    pub xla_cpu_enable_concurrency_optimized_scheduler: Option<bool>,

    /// If `true`, unsafe mathematical optimizations will be enabled, including precision reduction
    /// and NaN/infinity-related assumptions.
    #[prost(bool, optional, tag = "99")]
    pub xla_cpu_enable_fast_math: Option<bool>,

    /// If `false`, the compiler will lower `minimum` and `maximum` HLOs to always propagate NaNs.
    #[prost(bool, optional, tag = "140")]
    pub xla_cpu_enable_fast_min_max: Option<bool>,

    /// If `true`, operations that use calculations producing platform-dependent results will be allowed.
    #[prost(bool, optional, tag = "425")]
    pub xla_cpu_enable_platform_dependent_math: Option<bool>,

    /// If `true`, experimental tiling propagation will be enabled in CPU compiler passes.
    #[prost(bool, optional, tag = "489")]
    pub xla_cpu_experimental_enable_tiling_propagation: Option<bool>,

    /// If `true`, oneDNN custom call thunks will be called in the CPU backend.
    #[prost(bool, optional, tag = "412")]
    pub xla_cpu_experimental_onednn_custom_call: Option<bool>,

    /// Fusion types enabled for oneDNN in the library rewriter pass.
    #[prost(enumeration = "LibraryFusionType", repeated, tag = "399")]
    pub xla_cpu_experimental_onednn_fusion_type: Vec<i32>,

    /// Fusion types enabled for XNNPACK in the library rewriter pass.
    #[prost(enumeration = "LibraryFusionType", repeated, tag = "400")]
    pub xla_cpu_experimental_xnn_fusion_type: Vec<i32>,

    /// Controls the XNN graph fusion HLO pass.
    #[prost(enumeration = "XnnGraphFusionMode", optional, tag = "365")]
    pub xla_cpu_experimental_xnn_graph_fusion_mode: Option<i32>,

    /// Fusion types enabled for YNNPACK in the library rewriter pass, or individual operations.
    #[prost(enumeration = "LibraryFusionType", repeated, tag = "422")]
    pub xla_cpu_experimental_ynn_fusion_type: Vec<i32>,

    /// If `true` and fast math is enabled, reciprocal usage will be forbidden and division will be used instead.
    #[prost(bool, optional, tag = "126")]
    pub xla_cpu_fast_math_honor_division: Option<bool>,

    /// If `true` and fast math is enabled, approximating calculations for functions will be forbidden.
    #[prost(bool, optional, tag = "129")]
    pub xla_cpu_fast_math_honor_functions: Option<bool>,

    /// If `true` and fast math is enabled, operations will be allowed to produce infinite values.
    #[prost(bool, optional, tag = "121")]
    pub xla_cpu_fast_math_honor_infs: Option<bool>,

    /// If `true` and fast math is enabled, operations will be allowed to produce NaN values.
    #[prost(bool, optional, tag = "120")]
    pub xla_cpu_fast_math_honor_nans: Option<bool>,

    /// If `true`, flush-to-zero semantics will be enabled in the CPU backend, meaning that denormal floating-point
    /// values will be flushed to zero. Defaults to `true` for backwards compatibility.
    #[prost(bool, optional, tag = "493")]
    pub xla_cpu_ftz: Option<bool>,

    /// If `true`, LLVM kernel entry points will be prefixed with the module name and converted to C-style names.
    /// This is useful for AOT compilation to avoid symbol collisions.
    #[prost(bool, optional, tag = "372")]
    pub xla_cpu_generate_unique_c_style_kernel_entry_points: Option<bool>,

    /// When set, the XLA CPU backend will only generate code up to the specified ISA (Instruction Set Architecture),
    /// preventing the use of newer ISA extensions.
    #[prost(string, optional, tag = "333")]
    pub xla_cpu_max_isa: Option<String>,

    /// Number of parts to split the LLVM module into before code generation, enabling parallel compilation.
    #[prost(int32, optional, tag = "323")]
    pub xla_cpu_parallel_codegen_split_count: Option<i32>,

    /// Preferred vector width value passed to the LLVM backend. Defaults to `256`.
    #[prost(int32, optional, tag = "308")]
    pub xla_cpu_prefer_vector_width: Option<i32>,

    /// If `true`, the XLA CPU backend will use XNNPACK to execute supported operations.
    #[prost(bool, optional, tag = "359")]
    pub xla_cpu_use_xnnpack: Option<bool>,

    /// If `true`, optimizations that ignore the possibility of NaN values will be enabled.
    #[prost(bool, optional, tag = "335")]
    pub xla_enable_fast_math: Option<bool>,

    /// If `true`, RGV3 materialization will be enabled.
    #[prost(bool, optional, tag = "479")]
    pub xla_enable_rgv3_materialization: Option<bool>,

    /// Controls when cuDNN fusions are compiled in "deviceless" mode (i.e., without a live cuDNN handle).
    #[prost(enumeration = "CudnnDevicelessCompilationMode", optional, tag = "505")]
    pub xla_gpu_cudnn_deviceless_compilation_mode: Option<i32>,

    /// Filter limiting thunk buffer debug instrumentation to specific thunks.
    #[prost(message, optional, tag = "424")]
    pub xla_gpu_experimental_thunk_buffer_debug_filter: Option<ThunkBufferDebugFilter>,

    /// Deprecated filters. Use [`Self::xla_gpu_use_symmetric_memory_for_collectives`] instead.
    #[deprecated]
    #[prost(message, repeated, tag = "503")]
    pub xla_enable_nccl_symmetric_buffers_for_collectives: Vec<CollectiveFilter>,

    /// If `true`, an `HloUnoptimizedSnapshot` (serialized unoptimized module plus inputs) will be dumped for each
    /// HLO module run.
    #[prost(bool, optional, tag = "405")]
    pub xla_dump_hlo_unoptimized_snapshots: Option<bool>,

    /// If `true`, communication optimization patterns specified in Enzyme will be enabled.
    #[prost(bool, optional, tag = "429")]
    pub xla_enable_enzyme_comms_opt: Option<bool>,

    /// Path to a denylist file for cuDNN convolutions.
    #[prost(string, optional, tag = "128")]
    pub xla_gpu_algorithm_denylist_path: Option<String>,

    /// Size threshold in bytes for the GPU all-gather combiner.
    #[prost(int64, optional, tag = "212")]
    pub xla_gpu_all_gather_combine_threshold_bytes: Option<i64>,

    /// Memory mode for all-gather buffers.
    #[prost(enumeration = "CollectivesMode", optional, tag = "485")]
    pub xla_gpu_all_gather_mode: Option<i32>,

    /// Number of devices per host for the first stage of the BlueConnect decomposition pass. A value less than `1`
    /// disables this pass.
    #[prost(int32, optional, tag = "159")]
    pub xla_gpu_all_reduce_blueconnect_num_devices_per_host: Option<i32>,

    /// Size threshold in bytes for the GPU all-reduce combiner.
    #[prost(int64, optional, tag = "157")]
    pub xla_gpu_all_reduce_combine_threshold_bytes: Option<i64>,

    /// Platform-specific options to improve analytical latency estimator precision.
    #[prost(map = "string, string", tag = "357")]
    pub xla_gpu_analytical_latency_estimator_options: HashMap<String, String>,

    /// If `true`, dot operations will be wrapped into async computations to enable parallelization of matrix
    /// operations.
    #[prost(bool, optional, tag = "321")]
    pub xla_gpu_async_dot: Option<bool>,

    /// Memory budget in GB per device for _Single Program Multiple Data (SPMD)_ auto-sharding.
    #[prost(int32, optional, tag = "224")]
    pub xla_gpu_auto_spmd_partitioning_memory_budget_gb: Option<i32>,

    /// Relative memory budget ratio for _Single Program Multiple Data (SPMD)_ auto-sharding.
    #[prost(float, optional, tag = "225")]
    pub xla_gpu_auto_spmd_partitioning_memory_budget_ratio: Option<f32>,

    /// Auto-tuning level:
    ///
    ///   - `0` disables auto-tuning,
    ///   - `1` enables auto-tuning without checks,
    ///   - `2` randomizes input data, and
    ///   - `3` and above enable verification with bounds checking.
    #[prost(int32, optional, tag = "123")]
    pub xla_gpu_autotune_level: Option<i32>,

    /// Maximum number of solutions the GEMM auto-tuner will consider. A value of `0` means no limit.
    #[prost(int64, optional, tag = "288")]
    pub xla_gpu_autotune_max_solutions: Option<i64>,

    /// If `true`, record fusion cost estimates in the backend configuration and record each latency hiding scheduler
    /// estimate and its source in the instruction's [`OpMetadata`].
    #[prost(bool, optional, tag = "240")]
    pub xla_gpu_collect_cost_model_stats: Option<bool>,

    /// Maximum number of instructions that collective combiner passes may merge into one collective.
    #[prost(int64, optional, tag = "461")]
    pub xla_gpu_collective_combine_threshold_count: Option<i64>,

    /// Factor by which to inflate collective operation costs by running each collective multiple times.
    #[prost(int32, optional, tag = "205")]
    pub xla_gpu_collective_inflation_factor: Option<i32>,

    /// Size threshold in bytes for the GPU collective-permute combiner.
    #[prost(int64, optional, tag = "378")]
    pub xla_gpu_collective_permute_combine_threshold_bytes: Option<i64>,

    /// Minimum data size in bytes to trigger the collective-permute decomposer transformation.
    #[prost(int64, optional, tag = "237")]
    pub xla_gpu_collective_permute_decomposer_threshold: Option<i64>,

    /// Memory mode for collective-permute buffers.
    #[prost(enumeration = "CollectivesMode", optional, tag = "473")]
    pub xla_gpu_collective_permute_mode: Option<i32>,

    /// Command buffer scheduling mode.
    #[prost(enumeration = "CommandBufferSchedulingMode", optional, tag = "404")]
    pub xla_gpu_command_buffer_scheduling_mode: Option<i32>,

    /// If `true`, loop commands with known loop counts and no unsupported nested commands will be unrolled during
    /// command buffer lowering.
    #[prost(bool, optional, tag = "411")]
    pub xla_gpu_command_buffer_unroll_loops: Option<bool>,

    /// Legacy option for using region analysis during copy insertion. The compiler always uses region analysis.
    #[deprecated = "Copy insertion always uses region analysis."]
    #[prost(bool, optional, tag = "236")]
    pub xla_gpu_copy_insertion_use_region_analysis: Option<bool>,

    /// If `true`, the program will crash on verification failures instead of just logging them.
    #[prost(bool, optional, tag = "101")]
    pub xla_gpu_crash_on_verification_failures: Option<bool>,

    /// If `true`, Triton GEMM auto-tuning will be allowed to fall back to cuBLAS when it is faster.
    #[prost(bool, optional, tag = "247")]
    pub xla_gpu_cublas_fallback: Option<bool>,

    /// Path to the directory containing CUDA/PTX tools and libraries.
    #[prost(string, optional, tag = "61")]
    pub xla_gpu_cuda_data_dir: Option<String>,

    /// cuDNN GEMM fusion level: `0` disables, `1` enables for Blackwell and later architectures, `2` enables for
    /// Ampere and later architectures.
    #[prost(int32, optional, tag = "285")]
    pub xla_gpu_cudnn_gemm_fusion_level: Option<i32>,

    /// Controls cuDNN compilation of non-GEMM fusions. Level `0` disables it and level `1` enables pointwise fusions.
    #[prost(int32, optional, tag = "510")]
    pub xla_gpu_cudnn_non_gemm_fusion_level: Option<i32>,

    /// Maximum number of kernel configurations (plans) to consider during cuDNN GEMM auto-tuning.
    #[prost(int32, optional, tag = "318")]
    pub xla_gpu_cudnn_gemm_max_plans: Option<i32>,

    /// If `true`, the dot precision algorithm `ALG_DOT_BF16_BF16_F32` will be used by default for `f32` dot operations.
    #[prost(bool, optional, tag = "441")]
    pub xla_gpu_default_to_alg_dot_bf16_bf16_f32: Option<bool>,

    /// If `true`, run-to-run determinism is guaranteed. This implies excluding non-deterministic operations and
    /// disabling auto-tuning.
    #[prost(bool, optional, tag = "148")]
    pub xla_gpu_deterministic_ops: Option<bool>,

    /// Deprecated control for deviceless CUB use during GPU compilation.
    #[deprecated]
    #[prost(enumeration = "DevicelessCubMode", optional, tag = "483")]
    pub xla_gpu_deviceless_cub_mode: Option<i32>,

    /// Collective operation types for which async execution should be disabled.
    #[prost(enumeration = "CollectiveOperationType", repeated, tag = "289")]
    pub xla_gpu_disable_async_collectives: Vec<i32>,

    /// If `true`, `ptxas` will be invoked with `-O0` instead of the default `-O3`.
    #[prost(bool, optional, tag = "103")]
    pub xla_gpu_disable_gpuasm_optimizations: Option<bool>,

    /// Threshold size in MB for the dot merger pass, which merges small dot operations to increase occupancy.
    #[prost(int32, optional, tag = "331")]
    pub xla_gpu_dot_merger_threshold_mb: Option<i32>,

    /// File path for writing autotune results. Binary format is used unless the filename
    /// ends with `.txt` or `.textproto`.
    #[deprecated = "Use `xla_dump_autotune_cache_to` instead."]
    #[prost(string, optional, tag = "222")]
    pub xla_gpu_dump_autotune_results_to: Option<String>,

    /// If `true`, all auto-tuned instructions will be dumped.
    #[prost(bool, optional, tag = "232")]
    pub xla_gpu_dump_autotuned_gemm_fusions: Option<bool>,

    /// If `true`, LLVM IR will be dumped when compiling to PTX.
    #[prost(bool, optional, tag = "155")]
    pub xla_gpu_dump_llvm_ir: Option<bool>,

    /// If `true`, all-gather operations will be combined by dimension; if `false`, they will be combined regardless
    /// of dimension.
    #[prost(bool, optional, tag = "254")]
    pub xla_gpu_enable_all_gather_combine_by_dim: Option<bool>,

    /// If `true`, spatial partitioning of the GPU BFC allocator will be enabled so that default and collective
    /// allocations share one fixed address range. This requires BFC preallocation.
    #[prost(bool, optional, tag = "494")]
    pub xla_gpu_enable_allocator_spatial_partitioning: Option<bool>,

    /// If `true`, the analytical latency cost model will be enabled.
    #[prost(bool, optional, tag = "255")]
    pub xla_gpu_enable_analytical_latency_estimator: Option<bool>,

    /// If `true`, the NCCL Speed-of-Light (SoL) analytical cost model will be enabled.
    #[prost(bool, optional, tag = "356")]
    pub xla_gpu_enable_analytical_sol_latency_estimator: Option<bool>,

    /// If `true`, approximation of expensive collective operations will be enabled.
    #[prost(bool, optional, tag = "305")]
    pub xla_gpu_enable_approx_costly_collectives: Option<bool>,

    /// Types of collective operations that are executed in command buffers. Only collective operations specified in
    /// this filter will be executed in a command buffer. Defaults to [`CollectiveOperationType::AllCollectives`].
    #[prost(enumeration = "CollectiveOperationType", repeated, tag = "497")]
    pub xla_gpu_enable_collectives_command_buffer_filter: Vec<i32>,

    /// Types of commands that are recorded into command buffers.
    #[prost(enumeration = "CommandBufferCommandType", repeated, tag = "258")]
    pub xla_gpu_enable_command_buffer: Vec<i32>,

    /// If `true`, radix sort using CUB will be enabled.
    #[prost(bool, optional, tag = "259")]
    pub xla_gpu_enable_cub_radix_sort: Option<bool>,

    /// If `true`, cuBLASLt will be used for GEMMs on GPUs.
    #[prost(bool, optional, tag = "166")]
    pub xla_gpu_enable_cublaslt: Option<bool>,

    /// If `true`, cuDNN `int8x32` convolution reordering will be enabled.
    #[prost(bool, optional, tag = "189")]
    pub xla_gpu_enable_cudnn_int8x32_convolution_reordering: Option<bool>,

    /// If `true`, layer norm patterns will be rewritten into cuDNN library calls.
    #[prost(bool, optional, tag = "262")]
    pub xla_gpu_enable_cudnn_layer_norm: Option<bool>,

    /// If `true`, `broadcast(0)` scan-accumulator initializers will be replaced with `AllocateBuffer` when the loop
    /// body's dynamic-update-slice covers every slot.
    #[prost(bool, optional, tag = "490")]
    pub xla_gpu_enable_dus_accumulator_zero_init_elimination: Option<bool>,

    /// If `true`, address computation fusion will be enabled to optimize dynamic-slice and dynamic-update-slice
    /// operations around library calls.
    #[prost(bool, optional, tag = "105")]
    pub xla_gpu_enable_dynamic_slice_fusion: Option<bool>,

    /// If `true`, the compiler will lower `minimum` and `maximum` HLOs so that `Min(NotNaN, NaN) = NotNaN`,
    /// meaning NaNs will not be propagated.
    #[prost(bool, optional, tag = "100")]
    pub xla_gpu_enable_fast_min_max: Option<bool>,

    /// If `true`, the highest priority async stream will be enabled.
    #[prost(bool, optional, tag = "216")]
    pub xla_gpu_enable_highest_priority_async_stream: Option<bool>,

    /// If `true`, host memory offloading will be enabled on the device.
    #[prost(bool, optional, tag = "296")]
    pub xla_gpu_enable_host_memory_offloading: Option<bool>,

    /// If `true`, the latency hiding scheduler will be enabled.
    #[prost(bool, optional, tag = "186")]
    pub xla_gpu_enable_latency_hiding_scheduler: Option<bool>,

    /// If `true`, the `libnvptxcompiler` library will be used to compile PTX to cuBIN.
    #[prost(bool, optional, tag = "269")]
    pub xla_gpu_enable_libnvptxcompiler: Option<bool>,

    /// If `true`, NCCL communicator splitting will be enabled.
    #[prost(bool, optional, tag = "272")]
    pub xla_gpu_enable_nccl_comm_splitting: Option<bool>,

    /// If `true`, NCCL user buffers will be enabled.
    #[prost(bool, optional, tag = "267")]
    pub xla_gpu_enable_nccl_user_buffers: Option<bool>,

    /// If `true`, NCCL user buffers will be registered without moving buffers to the collective memory space.
    #[prost(bool, optional, tag = "506")]
    pub xla_gpu_enable_nccl_user_buffers_in_default_space: Option<bool>,

    /// If `true`, programmatic dependent launch (PDL) will be enabled on supported GPUs.
    #[prost(bool, optional, tag = "460")]
    pub xla_gpu_enable_pdl: Option<bool>,

    /// If `true`, selective insertion of PDL launch instructions will be enabled, on top of the basic use of PDL
    /// enabled by [`Self::xla_gpu_enable_pdl`].
    #[prost(bool, optional, tag = "504")]
    pub xla_gpu_enable_pdl_launch: Option<bool>,

    /// If `true`, pipelined host offloading will be enabled.
    #[prost(bool, optional, tag = "440")]
    pub xla_gpu_enable_pipelined_host_offloading: Option<bool>,

    /// If `true`, pipelined point-to-point communication will be enabled.
    #[prost(bool, optional, tag = "246")]
    pub xla_gpu_enable_pipelined_p2p: Option<bool>,

    /// If `true`, all-reduce reassociation will be enabled on all-reduce operations converted to a wider type.
    #[prost(bool, optional, tag = "209")]
    pub xla_gpu_enable_reassociation_for_converted_ar: Option<bool>,

    /// If `true`, reduce-scatter operations will be combined by dimension; if `false`, they will be combined
    /// regardless of dimension.
    #[prost(bool, optional, tag = "257")]
    pub xla_gpu_enable_reduce_scatter_combine_by_dim: Option<bool>,

    /// If `true`, the scatter determinism expander will rewrite scatter operations to be deterministic.
    #[prost(bool, optional, tag = "345")]
    pub xla_gpu_enable_scatter_determinism_expander: Option<bool>,

    /// If `true`, Triton GEMM will be enabled.
    #[prost(bool, optional, tag = "188")]
    pub xla_gpu_enable_triton_gemm: Option<bool>,

    /// If `true`, double buffering for while loops will be enabled.
    #[prost(bool, optional, tag = "248")]
    pub xla_gpu_enable_while_loop_double_buffering: Option<bool>,

    /// If `true`, reduce-scatter operations will be hoisted out of while loops.
    #[prost(bool, optional, tag = "203")]
    pub xla_gpu_enable_while_loop_reduce_scatter_code_motion: Option<bool>,

    /// Determines the while loop unrolling scheme.
    #[prost(enumeration = "WhileLoopUnrolling", optional, tag = "294")]
    pub xla_gpu_enable_while_loop_unrolling: Option<i32>,

    /// If `true`, non-deterministic operations will be excluded from compiled executables
    /// without disabling auto-tuning.
    #[prost(bool, optional, tag = "297")]
    pub xla_gpu_exclude_nondeterministic_ops: Option<bool>,

    /// If `true`, debug information will be embedded in the executable.
    #[prost(bool, optional, tag = "437")]
    pub xla_gpu_executable_embed_debug_info: Option<bool>,

    /// Number of communication streams to use in generated GPU executables.
    #[prost(int32, optional, tag = "487")]
    pub xla_gpu_executable_num_communication_streams: Option<i32>,

    /// Number of compute streams to use in generated GPU executables.
    #[prost(int32, optional, tag = "486")]
    pub xla_gpu_executable_num_compute_streams: Option<i32>,

    /// Number of seconds to wait before terminating on a stuck rendezvous.
    #[prost(int32, optional, tag = "328")]
    pub xla_gpu_executable_terminate_timeout_seconds: Option<i32>,

    /// Number of seconds to wait before issuing a warning on a stuck rendezvous.
    #[prost(int32, optional, tag = "327")]
    pub xla_gpu_executable_warn_stuck_timeout_seconds: Option<i32>,

    /// Number of thunks to track for execution progress reporting. A value greater than `0` enables progress
    /// tracking and logs the last completed and first pending thunks on execution timeout.
    #[prost(int32, optional, tag = "457")]
    pub xla_gpu_execution_progress_tracking: Option<i32>,

    /// If `true`, an exhaustive tiling search will be performed.
    #[prost(bool, optional, tag = "219")]
    pub xla_gpu_exhaustive_tiling_search: Option<bool>,

    /// Specifies the behavior of the per-kernel auto-tuning cache.
    #[deprecated = "Use `xla_autotune_cache_mode` instead."]
    #[prost(enumeration = "AutoTuneCacheMode", optional, tag = "324")]
    pub xla_gpu_experimental_autotune_cache_mode: Option<i32>,

    /// Directory path for storing the per-kernel auto-tuning cache.
    #[prost(string, optional, tag = "407")]
    pub xla_gpu_experimental_autotuner_cache_dir: Option<String>,

    /// Deprecated option that used to consolidate all autotuning after fusion passes.
    /// Autotuning after fusion is now always enabled.
    #[deprecated]
    #[prost(bool, optional, tag = "481")]
    pub xla_gpu_experimental_autotune_post_fusion: Option<bool>,

    /// Distance threshold for the `ScheduleAwareCollectiveOpsCSE` pass.
    #[prost(int64, optional, tag = "374")]
    pub xla_gpu_experimental_collective_cse_distance_threshold: Option<i64>,

    /// Path to experimental collective performance tables.
    #[prost(string, optional, tag = "377")]
    pub xla_gpu_experimental_collective_perf_table_path: Option<String>,

    /// If `true`, collective-start operations will be scheduled as early as possible.
    #[prost(bool, optional, tag = "488")]
    pub xla_gpu_experimental_collective_start_as_early_as_possible: Option<bool>,

    /// If `true`, binary libraries will be disabled in GPU compiler passes.
    #[prost(bool, optional, tag = "329")]
    pub xla_gpu_experimental_disable_binary_libraries: Option<bool>,

    /// If `true`, FDO profiles will be dumped in binary format to a separate file.
    #[prost(bool, optional, tag = "338")]
    pub xla_gpu_experimental_dump_fdo_profiles: Option<bool>,

    /// If `true`, serialized GPU executables will be dumped to files with the `gpu_executable` suffix
    /// in the `xla_dump_to` directory.
    #[prost(bool, optional, tag = "427")]
    pub xla_gpu_experimental_dump_gpu_executable: Option<bool>,

    /// If `true`, dynamic-slice fusion offset verification will be enabled.
    #[prost(bool, optional, tag = "484")]
    pub xla_gpu_experimental_dynamic_slice_fusion_verify_offsets: Option<bool>,

    /// If `true`, windowed `einsum` (collective matmul) rewrite for all-to-all + GEMM will be enabled.
    #[prost(bool, optional, tag = "360")]
    pub xla_gpu_experimental_enable_all_to_all_windowed_einsum: Option<bool>,

    /// If `true`, outputs of selected thunks will be recorded (experimental feature).
    #[prost(bool, optional, tag = "431")]
    pub xla_gpu_experimental_enable_buffer_saver_on_thunks: Option<bool>,

    /// If `true`, checksums of selected thunk inputs/outputs will be recorded (experimental feature).
    #[prost(bool, optional, tag = "414")]
    pub xla_gpu_experimental_enable_checksum_tracing_on_thunks: Option<bool>,

    /// If `true`, convolution operations will be experimentally rewritten as GPU fusions.
    #[prost(bool, optional, tag = "455")]
    pub xla_gpu_experimental_enable_conv_fusion: Option<bool>,

    /// If `true`, auto-tuning between the native and Triton fusion emitters will be enabled.
    #[prost(bool, optional, tag = "409")]
    pub xla_gpu_experimental_enable_fusion_autotuner: Option<bool>,

    /// If `true`, heuristic-based collective combining will be enabled.
    #[prost(bool, optional, tag = "366")]
    pub xla_gpu_experimental_enable_heuristic_collective_combining: Option<bool>,

    /// Deprecated flag. Use [`Self::xla_gpu_use_symmetric_memory_for_collectives`] to select collectives.
    #[deprecated]
    #[prost(bool, optional, tag = "406")]
    pub xla_gpu_experimental_enable_nccl_symmetric_buffers: Option<bool>,

    /// If `true`, fusion for subchannel dequantization sequences will be enabled.
    #[prost(bool, optional, tag = "368")]
    pub xla_gpu_experimental_enable_subchannel_dequantisation_fusion: Option<bool>,

    /// If `true`, the priority fusion pass will prioritize creating Triton fusions.
    #[prost(bool, optional, tag = "340")]
    pub xla_gpu_experimental_enable_triton_heroless_priority_fusion: Option<bool>,

    /// If `true`, Triton's auto warp specialization feature will be used when possible.
    #[prost(bool, optional, tag = "421")]
    pub xla_gpu_experimental_enable_triton_warp_specialization: Option<bool>,

    /// Forces a specific split-K value. Zero means the heuristic is used.
    #[prost(int32, optional, tag = "472")]
    pub xla_gpu_experimental_force_split_k: Option<i32>,

    /// Maximum unroll factor to allow on Blackwell architectures.
    #[prost(int32, optional, tag = "459")]
    pub xla_gpu_experimental_max_unroll_factor: Option<i32>,

    /// If `true`, sub-byte dot operands will be laid out along the contracting (K) dimension.
    #[prost(bool, optional, tag = "362")]
    pub xla_gpu_experimental_pack_dot_operands_along_k_dimension: Option<bool>,

    /// If `true`, the GXL (GPU Collective Library) backend will be enabled for collective operations.
    #[prost(bool, optional, tag = "513")]
    pub xla_gpu_enable_gxl_ragged_all_to_all: Option<bool>,

    /// Scratch buffer size in bytes for GXL collective operations.
    #[prost(int64, optional, tag = "514")]
    pub xla_gpu_gxl_scratch_size_bytes: Option<i64>,

    /// Maximum amount of async-compute overlap that the GPU runtime should try to exploit.
    #[prost(int32, optional, tag = "465")]
    pub xla_gpu_experimental_parallel_async_compute_limit: Option<i32>,

    /// Maximum number of in-flight collectives the latency hiding scheduler can schedule.
    #[prost(int32, optional, tag = "336")]
    pub xla_gpu_experimental_parallel_collective_overlap_limit: Option<i32>,

    /// Optimization level for _Single Program Multiple Data (SPMD)_-based pipeline parallelism on GPU.
    #[prost(enumeration = "PipelineParallelismOptLevel", optional, tag = "351")]
    pub xla_gpu_experimental_pipeline_parallelism_opt_level: Option<i32>,

    /// If `true`, stream annotation will be enabled.
    #[prost(bool, optional, tag = "342")]
    pub xla_gpu_experimental_stream_annotation: Option<bool>,

    /// If `true`, the ragged dot fusion emitter will be used rather than expanding to a regular dot.
    #[prost(bool, optional, tag = "401")]
    pub xla_gpu_experimental_use_ragged_dot_fusion: Option<bool>,

    /// If `true`, grouped GEMM lowering for ragged dot will be enabled when available.
    #[prost(bool, optional, tag = "501")]
    pub xla_gpu_experimental_use_ragged_dot_grouped_gemm: Option<bool>,

    /// If `true`, PTX compilation will fail if a kernel spills registers.
    #[prost(bool, optional, tag = "353")]
    pub xla_gpu_fail_ptx_compilation_on_register_spilling: Option<bool>,

    /// If `true`, kernels that spill registers will be filtered out during auto-tuning.
    #[prost(bool, optional, tag = "250")]
    pub xla_gpu_filter_kernels_spilling_registers_on_autotuning: Option<bool>,

    /// Number of seconds to wait before terminating the first collective call rendezvous.
    #[prost(int32, optional, tag = "392")]
    pub xla_gpu_first_collective_call_terminate_timeout_seconds: Option<i32>,

    /// Number of seconds to wait before warning about a stuck first collective call rendezvous.
    #[prost(int32, optional, tag = "391")]
    pub xla_gpu_first_collective_call_warn_stuck_timeout_seconds: Option<i32>,

    /// Overrides the normal multi-threaded compilation setting to use this many threads.
    /// A value of `0` means no override.
    #[prost(int32, optional, tag = "147")]
    pub xla_gpu_force_compilation_parallelism: Option<i32>,

    /// If `true`, convolutions will be forced to use NCHW layout.
    #[prost(bool, optional, tag = "125")]
    pub xla_gpu_force_conv_nchw: Option<bool>,

    /// If `true`, convolutions will be forced to use NHWC layout.
    #[prost(bool, optional, tag = "146")]
    pub xla_gpu_force_conv_nhwc: Option<bool>,

    /// If `true`, flush-to-zero semantics will be enabled in the GPU backend.
    #[prost(bool, optional, tag = "62")]
    pub xla_gpu_ftz: Option<bool>,

    /// Number of top fusion autotune configurations to keep.
    #[prost(int32, optional, tag = "476")]
    pub xla_gpu_fusion_autotune_top_k_configs: Option<i32>,

    /// Minimum combined number of elements in matmul inputs/outputs for rewriting to cuBLAS or Triton.
    #[prost(int64, optional, tag = "283")]
    pub xla_gpu_gemm_rewrite_size_threshold: Option<i64>,

    /// If `true`, debug info will be generated when compiling PTX.
    #[prost(bool, optional, tag = "348")]
    pub xla_gpu_generate_debug_info: Option<bool>,

    /// If `true`, line info will be generated when compiling PTX.
    #[prost(bool, optional, tag = "349")]
    pub xla_gpu_generate_line_info: Option<bool>,

    /// Minimum number of moved instructions required for a region to be captured as a GPU graph function.
    #[prost(int32, optional, tag = "208")]
    pub xla_gpu_graph_min_graph_size: Option<i32>,

    /// File path for the kernel cache.
    #[prost(string, optional, tag = "306")]
    pub xla_gpu_kernel_cache_file: Option<String>,

    /// Controls the usage of `libnvjitlink`.
    #[prost(enumeration = "LibNvJitLinkMode", optional, tag = "343")]
    pub xla_gpu_libnvjitlink_mode: Option<i32>,

    /// Paths to files containing LLVM code.
    #[prost(string, repeated, tag = "150")]
    pub xla_gpu_llvm_ir_file: Vec<String>,

    /// LLVM backend verification level.
    #[prost(int32, optional, tag = "256")]
    pub xla_gpu_llvm_verification_level: Option<i32>,

    /// File path for loading autotune results. Binary format is used unless the filename ends
    /// with `.txt` or `.textproto`.
    #[deprecated = "Use `xla_load_autotune_cache_from` instead."]
    #[prost(string, optional, tag = "223")]
    pub xla_gpu_load_autotune_results_from: Option<String>,

    /// Memory limit slop factor.
    #[prost(int32, optional, tag = "260")]
    pub xla_gpu_memory_limit_slop_factor: Option<i32>,

    /// If `true`, custom calls will be replaced with no-op operations.
    #[prost(bool, optional, tag = "245")]
    pub xla_gpu_mock_custom_calls: Option<bool>,

    /// If `true`, multiple compute streams will be used to run windowed einsum.
    #[prost(bool, optional, tag = "280")]
    pub xla_gpu_multi_streamed_windowed_einsum: Option<bool>,

    /// If `true`, the native emitter will tune loop unroll factors.
    #[prost(bool, optional, tag = "478")]
    pub xla_gpu_native_emitter_tune_unroll_factor_for_loops: Option<bool>,

    /// If `true`, NCCL collectives (e.g., all-reduce) will execute asynchronously.
    #[prost(bool, optional, tag = "393")]
    pub xla_gpu_nccl_async_execution: Option<bool>,

    /// If `true`, blocking NCCL communicators will be used; if `false`, non-blocking communicators will be used.
    #[prost(bool, optional, tag = "390")]
    pub xla_gpu_nccl_blocking_communicators: Option<bool>,

    /// Maximum number of channels (SMs) NCCL will use for collective operations.
    #[prost(int64, optional, tag = "273")]
    pub xla_gpu_nccl_collective_max_nchannels: Option<i64>,

    /// Number of ranks per root rank for NCCL initialization.
    #[prost(int64, optional, tag = "277")]
    pub xla_gpu_nccl_init_max_rank_per_root_ratio: Option<i64>,

    /// Maximum number of channels (SMs) NCCL will use for P2P operations.
    #[prost(int64, optional, tag = "274")]
    pub xla_gpu_nccl_p2p_max_channel_count: Option<i64>,

    /// If `true`, NCCL errors will terminate the process.
    #[prost(bool, optional, tag = "301")]
    pub xla_gpu_nccl_terminate_on_error: Option<bool>,

    /// Number of seconds before terminating jobs stuck in an NCCL rendezvous.
    #[prost(int64, optional, tag = "163")]
    pub xla_gpu_nccl_termination_timeout_seconds: Option<i64>,

    /// Combined operand bytes threshold for enabling windowed einsum. A negative value disables this feature.
    #[prost(int64, optional, tag = "339")]
    pub xla_gpu_operand_bytes_threshold_for_windowed_einsum: Option<i64>,

    /// Directory path for the per-fusion autotune cache.
    #[deprecated = "Use `xla_autotune_cache_dir` instead."]
    #[prost(string, optional, tag = "310")]
    pub xla_gpu_per_fusion_autotune_cache_dir: Option<String>,

    /// PGLE (Profile-Guided Latency Estimator) accuracy checking strictness level.
    #[prost(enumeration = "PgleStrictnessLevel", optional, tag = "341")]
    pub xla_gpu_pgle_accuracy_checker: Option<i32>,

    /// Path to the FDO profile file or directory for PGLE.
    #[prost(string, optional, tag = "210")]
    pub xla_gpu_pgle_profile_file_or_directory_path: Option<String>,

    /// Extra flags to pass to the `ptxas` compiler (e.g., `"--maxregcount=32"`).
    #[prost(string, repeated, tag = "491")]
    pub xla_gpu_ptx_compiler_extra_flags: Vec<String>,

    /// Paths to files containing PTX code.
    #[prost(string, repeated, tag = "127")]
    pub xla_gpu_ptx_file: Vec<String>,

    /// Memory mode for ragged all-to-all buffers.
    #[prost(enumeration = "CollectivesMode", optional, tag = "482")]
    pub xla_gpu_ragged_all_to_all_mode: Option<i32>,

    /// Size threshold in bytes for the GPU reduce-scatter combiner.
    #[prost(int64, optional, tag = "213")]
    pub xla_gpu_reduce_scatter_combine_threshold_bytes: Option<i64>,

    /// Amount of padding in bytes the _redzone_ allocator will put on one side of each buffer. Higher values make it
    /// more likely that we will catch an out-of-bounds read or write. Smaller values consume less memory during
    /// auto-tuning. Note that a fused cuDNN convolution has up to 6 total buffers (4 inputs, 1 output, and 1 scratch),
    /// so this can be multiplied by quite a lot.
    #[prost(int64, optional, tag = "228")]
    pub xla_gpu_redzone_padding_bytes: Option<i64>,

    /// If `true`, compilation will fail if complete AOT auto-tuning results are not available.
    #[deprecated = "Use `xla_fail_on_autotune_cache_miss` instead."]
    #[prost(bool, optional, tag = "284")]
    pub xla_gpu_require_complete_aot_autotune_results: Option<bool>,

    /// If `true`, the XLA runtime will retain exclusive ownership of the GPU during execution.
    #[prost(bool, optional, tag = "347")]
    pub xla_gpu_require_exclusive_lock: Option<bool>,

    /// Shape checking mode for dynamically shaped operations.
    #[prost(enumeration = "ShapeChecks", optional, tag = "170")]
    pub xla_gpu_shape_checks: Option<i32>,

    /// If `true`, auto-tuning work will be sharded across participating compiler processes.
    #[prost(bool, optional, tag = "304")]
    pub xla_gpu_shard_autotuning: Option<bool>,

    /// Path to a file containing target platform description in `GpuTargetConfigProto` format for deviceless
    /// compilation.
    #[prost(string, optional, tag = "261")]
    pub xla_gpu_target_config_filename: Option<String>,

    /// If `true`, a separate memory space color will be used for temporary buffers.
    #[prost(bool, optional, tag = "312")]
    pub xla_gpu_temp_buffer_use_separate_color: Option<bool>,

    /// Size threshold in MB to enable windowed einsum (collective matmul).
    #[prost(int64, optional, tag = "265")]
    pub xla_gpu_threshold_for_windowed_einsum_mib: Option<i64>,

    /// If `true`, Triton fusion will be created for all supported GEMMs.
    #[prost(bool, optional, tag = "190")]
    pub xla_gpu_triton_gemm_any: Option<bool>,

    /// If `true`, the GPU backend will fall back to using the driver when `ptxas` is not found. It is usually
    /// preferable to not fall back to the driver.
    #[prost(bool, optional, tag = "138")]
    pub xla_gpu_unsafe_fallback_to_driver_on_ptxas_not_found: Option<bool>,

    /// If `true`, `memcpy` will be used for P2P communication within a node (NVLink).
    #[prost(bool, optional, tag = "287")]
    pub xla_gpu_use_memcpy_local_p2p: Option<bool>,

    /// If `true`, enable runtime-compiled kernels in the legacy cuDNN convolution pipeline and tune cuDNN fusions
    /// across all runtime-compiled plans. Otherwise cuDNN fusions use only the highest-ranked runtime-compiled plan.
    #[prost(bool, optional, tag = "181")]
    pub xla_gpu_use_runtime_fusion: Option<bool>,

    /// If `true`, numerical results of Triton fusions will be verified against regular emitters.
    #[prost(bool, optional, tag = "291")]
    pub xla_gpu_verify_triton_fusion_numerics: Option<bool>,

    /// If `true`, addresses of HLO operations will be shown in graph dumps.
    #[prost(bool, optional, tag = "2")]
    pub xla_hlo_graph_addresses: Option<bool>,

    /// If `true`, the computation will be instrumented to collect per-HLO cycle counts.
    #[prost(bool, optional, tag = "9")]
    pub xla_hlo_profile: Option<bool>,

    /// List of HLO pass names to disable. Pass names must match exactly.
    #[prost(string, repeated, tag = "30")]
    pub xla_disable_hlo_passes: Vec<String>,

    /// List of HLO pass names to enable exclusively. All other passes will be disabled.
    #[prost(string, repeated, tag = "124")]
    pub xla_enable_hlo_passes_only: Vec<String>,

    /// If `true`, all HLO passes will be disabled. **Warning:** This may break compiler invariants.
    #[prost(bool, optional, tag = "104")]
    pub xla_disable_all_hlo_passes: Option<bool>,

    /// HLO passes will be run starting from the pass with this name, and all prior passes in the pipeline will be
    /// skipped. If empty, no passes are skipped.
    #[prost(string, optional, tag = "496")]
    pub xla_run_hlo_passes_starting_from: Option<String>,

    /// Numerical backend optimization level (similar to `-O` flags in compilers).
    #[prost(int32, optional, tag = "31")]
    pub xla_backend_optimization_level: Option<i32>,

    /// If `true`, the compiler IR string will be embedded in the generated `Executable`.
    #[prost(bool, optional, tag = "33")]
    pub xla_embed_ir_in_executable: Option<bool>,

    /// If `true`, explicit broadcast HLOs will be used instead of implicit broadcasts.
    #[prost(bool, optional, tag = "35")]
    pub xla_eliminate_hlo_implicit_broadcast: Option<bool>,

    /// If `true`, multi-threaded Eigen mode will be used in the CPU backend.
    #[prost(bool, optional, tag = "60")]
    pub xla_cpu_multi_thread_eigen: Option<bool>,

    /// If `true`, `!alias.scope` metadata will be emitted in the generated LLVM IR.
    #[prost(bool, optional, tag = "70")]
    pub xla_llvm_enable_alias_scope_metadata: Option<bool>,

    /// If `true`, `!noalias` metadata will be emitted in the generated LLVM IR.
    #[prost(bool, optional, tag = "71")]
    pub xla_llvm_enable_noalias_metadata: Option<bool>,

    /// Deprecated GPU compilation flag for emitting invariant load metadata.
    #[deprecated = "This flag has no effect. XLA no longer emits `!invariant.load` metadata."]
    #[prost(bool, optional, tag = "72")]
    pub xla_llvm_enable_invariant_load_metadata: Option<bool>,

    /// If `true`, expensive LLVM optimization passes will be skipped.
    #[prost(bool, optional, tag = "73")]
    pub xla_llvm_disable_expensive_passes: Option<bool>,

    /// If `true`, all permutations of output shape layouts will be tested.
    #[prost(bool, optional, tag = "90")]
    pub xla_test_all_output_layouts: Option<bool>,

    /// If `true`, all permutations of input argument layouts will be tested.
    #[prost(bool, optional, tag = "91")]
    pub xla_test_all_input_layouts: Option<bool>,

    /// If `true`, HLO graph nodes will be colored by sharding information.
    #[prost(bool, optional, tag = "92")]
    pub xla_hlo_graph_sharding_color: Option<bool>,

    /// If `true`, oneDNN thunks will be called for matmul and convolution operations on the CPU backend.
    #[prost(bool, optional, tag = "97")]
    pub xla_cpu_use_onednn: Option<bool>,

    /// If `true`, excess precision in floating-point operations will be allowed to increase output precision.
    #[prost(bool, optional, tag = "122")]
    pub xla_allow_excess_precision: Option<bool>,

    /// Forces the host platform to report this many devices.
    #[prost(int32, optional, tag = "102")]
    pub xla_force_host_platform_device_count: Option<i32>,

    /// If `true`, fast math will be enabled in the HLO evaluator.
    #[prost(bool, optional, tag = "106")]
    pub xla_hlo_evaluator_use_fast_path: Option<bool>,

    /// If `true`, both R1 and scalar index versions of dynamic slice operations will be supported.
    #[prost(bool, optional, tag = "107")]
    pub xla_allow_scalar_index_dynamic_ops: Option<bool>,

    /// Controls where target-specific training step markers are generated.
    #[prost(enumeration = "StepMarkerLocation", optional, tag = "108")]
    pub xla_step_marker_location: Option<i32>,

    /// Directory path to dump HLO modules to.
    #[prost(string, optional, tag = "109")]
    pub xla_dump_to: Option<String>,

    /// If `true`, flags state will be reset before applying command-line flags.
    #[prost(bool, optional, tag = "364")]
    pub xla_flags_reset: Option<bool>,

    /// Regular expression to filter which HLO modules to dump. Only modules with names matching this pattern
    /// will be dumped.
    #[prost(string, optional, tag = "110")]
    pub xla_dump_hlo_module_re: Option<String>,

    /// Regular expression to filter which HLO passes to dump. HLO will be dumped before and after passes matching
    /// this pattern.
    #[prost(string, optional, tag = "111")]
    pub xla_dump_hlo_pass_re: Option<String>,

    /// Regular expression to filter which emitters to dump debug logs for.
    #[prost(string, optional, tag = "433")]
    pub xla_dump_emitter_re: Option<String>,

    /// If `true`, HLO will be dumped in text format.
    #[prost(bool, optional, tag = "112")]
    pub xla_dump_hlo_as_text: Option<bool>,

    /// If `true`, HLO will be dumped as protobuf.
    #[prost(bool, optional, tag = "113")]
    pub xla_dump_hlo_as_proto: Option<bool>,

    /// If `true`, HLO will be dumped in GraphViz DOT format.
    #[prost(bool, optional, tag = "114")]
    pub xla_dump_hlo_as_dot: Option<bool>,

    /// If `true`, HLO will be dumped as a URL (for visualization services).
    #[prost(bool, optional, tag = "115")]
    pub xla_dump_hlo_as_url: Option<bool>,

    /// If `true`, HLO will be dumped in [Riegeli](https://github.com/google/riegeli) format.
    #[prost(bool, optional, tag = "498")]
    pub xla_dump_hlo_as_riegeli: Option<bool>,

    /// If `true`, HLO will be dumped as HTML (DOT rendered to SVG and inlined).
    #[prost(bool, optional, tag = "116")]
    pub xla_dump_hlo_as_html: Option<bool>,

    /// If `true`, fusion progress visualization will be dumped.
    #[prost(bool, optional, tag = "149")]
    pub xla_dump_fusion_visualization: Option<bool>,

    /// If `true`, `HloSnapshot` (module plus inputs) will be dumped for each run.
    #[prost(bool, optional, tag = "118")]
    pub xla_dump_hlo_snapshots: Option<bool>,

    /// If `true`, timestamps will be included in dump filenames.
    #[prost(bool, optional, tag = "131")]
    pub xla_dump_include_timestamp: Option<bool>,

    /// If `true`, HLO modules will be dumped in a subfolder named after the module.
    #[prost(bool, optional, tag = "502")]
    pub xla_dump_hlo_to_subfolder: Option<bool>,

    /// Maximum number of HLO modules to dump per directory. A negative value means unbounded.
    #[prost(int32, optional, tag = "132")]
    pub xla_dump_max_hlo_modules: Option<i32>,

    /// If `true`, `HloModuleMetadata` will be dumped as a text proto.
    #[prost(bool, optional, tag = "144")]
    pub xla_dump_module_metadata: Option<bool>,

    /// If `true`, dumped protobuf files will be GZip-compressed.
    #[prost(bool, optional, tag = "151")]
    pub xla_dump_compress_protos: Option<bool>,

    /// If `true`, HLO will be dumped in long text format (more verbose).
    #[prost(bool, optional, tag = "164")]
    pub xla_dump_hlo_as_long_text: Option<bool>,

    /// If `true`, MLIR will be dumped using pretty print form.
    #[prost(bool, optional, tag = "185")]
    pub xla_dump_enable_mlir_pretty_form: Option<bool>,

    /// If `true`, the full HLO configuration will be dumped.
    #[prost(bool, optional, tag = "381")]
    pub xla_dump_full_hlo_config: Option<bool>,

    /// If `true`, NaN detection will be enabled on TPU.
    #[prost(bool, optional, tag = "135")]
    pub xla_tpu_detect_nan: Option<bool>,

    /// If `true`, infinity detection will be enabled on TPU.
    #[prost(bool, optional, tag = "136")]
    pub xla_tpu_detect_inf: Option<bool>,

    /// If `true`, TraceMe annotations will be enabled for the CPU backend.
    #[prost(bool, optional, tag = "137")]
    pub xla_cpu_enable_xprof_trace_me: Option<bool>,

    /// Size constraint per heap in multi-heap allocation.
    #[prost(int32, optional, tag = "142")]
    pub xla_multi_heap_size_constraint_per_heap: Option<i32>,

    /// If `true`, detailed vlog compilation summaries will be enabled.
    #[prost(bool, optional, tag = "252")]
    pub xla_detailed_logging: Option<bool>,

    /// If `true`, HLO module dumping will be enabled.
    #[prost(bool, optional, tag = "253")]
    pub xla_enable_dumping: Option<bool>,

    /// If `true`, metadata will be excluded from HLO dumps.
    #[prost(bool, optional, tag = "153")]
    pub xla_dump_disable_metadata: Option<bool>,

    /// Regular expression to filter which HLO pipelines to dump.
    #[prost(string, optional, tag = "154")]
    pub xla_dump_hlo_pipeline_re: Option<String>,

    /// If `true`, ARM Compute Library (ACL) calls will be generated for the CPU backend.
    #[prost(bool, optional, tag = "174")]
    pub xla_cpu_use_acl: Option<bool>,

    /// If `true`, `fp16` dot and convolution operations will be performed in `fp16` instead of being promoted to
    /// `fp32`.
    #[prost(bool, optional, tag = "175")]
    pub xla_cpu_strict_dot_conv_math: Option<bool>,

    /// If `true`, the latency hiding schedule will be dumped.
    #[prost(bool, optional, tag = "182")]
    pub xla_dump_latency_hiding_schedule: Option<bool>,

    /// Partitioning algorithm to use for _Single Program Multiple Data (SPMD)_ in the partition assignment pass.
    #[prost(enumeration = "PartitioningAlgorithm", optional, tag = "187")]
    pub xla_partitioning_algorithm: Option<i32>,

    /// Maximum number of buffer assignments to print when debugging.
    #[prost(int64, optional, tag = "251")]
    pub xla_debug_buffer_assignment_show_max: Option<i64>,

    /// Detection mode for checking unstable reductions before optimizations.
    #[prost(enumeration = "DetectionMode", optional, tag = "403")]
    pub xla_detect_unstable_reductions: Option<i32>,

    /// Detection mode for checking unstable reductions after optimizations.
    #[prost(enumeration = "DetectionMode", optional, tag = "432")]
    pub xla_detect_unstable_reductions_post_optimizations: Option<i32>,

    /// Detection mode for NaN values on GPU.
    #[prost(enumeration = "DetectionMode", optional, tag = "426")]
    pub xla_gpu_detect_nan: Option<i32>,

    /// Detection mode for infinity values on GPU.
    #[prost(enumeration = "DetectionMode", optional, tag = "428")]
    pub xla_gpu_detect_inf: Option<i32>,

    /// If `true`, runtime instrumentation (float checks, checksums, and buffer saving) will be enabled on all output
    /// buffers of an XLA module after all computation has finished.
    #[prost(bool, optional, tag = "492")]
    pub xla_gpu_experimental_thunk_buffer_debug_module_outputs: Option<bool>,

    /// If `true`, large constants will be printed in HLO dumps.
    #[prost(bool, optional, tag = "290")]
    pub xla_dump_large_constants: Option<bool>,

    /// Base length for reduce window rewrite.
    #[prost(int64, optional, tag = "293")]
    pub xla_reduce_window_rewrite_base_length: Option<i64>,

    /// Reduction recognition optimization level.
    #[prost(int32, optional, tag = "463")]
    pub xla_recognize_reduction_optimization_level: Option<i32>,

    /// Size of the command buffer trace cache.
    #[prost(int64, optional, tag = "311")]
    pub xla_cmd_buffer_trace_cache_size: Option<i64>,

    /// If `true`, Sdy export will preserve all-reduce-scatter operations.
    #[prost(bool, optional, tag = "512")]
    pub xla_sdy_export_all_reduce_scatter: Option<bool>,

    /// If `true`, syntactic sugar will be used for async operations in HLO dumps and NVTX.
    #[prost(bool, optional, tag = "315")]
    pub xla_syntax_sugar_async_ops: Option<bool>,

    /// If `true`, command buffers will be allowed to launch during profiling.
    #[prost(bool, optional, tag = "317")]
    pub xla_enable_command_buffers_during_profiling: Option<bool>,

    /// If `true`, PJRT will be allowed to use automatic layout in HLO.
    #[prost(bool, optional, tag = "344")]
    pub xla_pjrt_allow_auto_layout_in_hlo: Option<bool>,

    /// If `true`, command buffer mode will be tried in tests.
    #[prost(bool, optional, tag = "373")]
    pub xla_test_add_command_buffer_mode: Option<bool>,

    /// Path to experimental matmul performance table for GPU.
    #[prost(string, optional, tag = "383")]
    pub xla_gpu_experimental_matmul_perf_table_path: Option<String>,

    /// If `true`, compilation will exit early after layout assignment and return the layouts.
    #[prost(bool, optional, tag = "397")]
    pub xla_early_exit_with_layouts: Option<bool>,

    /// If `true`, the `IsTritonSupportedInstruction` check for scaled dot operations will be ignored.
    #[prost(bool, optional, tag = "410")]
    pub xla_gpu_experimental_scaled_dot_with_triton: Option<bool>,

    /// If `true`, one-shot RaggedAllToAll thunks will use a barrier + NCCL synchronization kernel.
    #[prost(bool, optional, tag = "462")]
    pub xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl: Option<bool>,

    /// Cost model options for experimental GEMM fusion tiling decisions.
    #[prost(map = "string, string", tag = "474")]
    pub xla_gpu_experimental_cost_model_gemm_tiling_options: HashMap<String, String>,

    /// Extra backend-specific options as key-value pairs.
    #[prost(map = "string, string", tag = "500")]
    pub xla_backend_extra_options: HashMap<String, String>,

    /// Whether to use the new protos for the autotune cache xla.autotuner.AutotuneCache rather than
    /// xla.AutotuneResults.
    #[prost(bool, optional, tag = "515")]
    pub xla_gpu_use_new_autotune_cache_format: Option<bool>,

    /// Experimental: filter specifying which collective operations should use custom kernels (e.g. Triton one-shot /
    /// two-shot) instead of NCCL. Accepted values: "all-reduce", "all-gather". For legacy support, the deprecated
    /// --xla_gpu_unsupported_use_all_reduce_one_shot_kernel flag also adds all-reduce to this filter.
    #[prost(enumeration = "CollectiveKernelType", repeated, tag = "516")]
    pub xla_gpu_experimental_use_collective_kernels: Vec<i32>,

    /// Controls all-gather pipelining.
    #[prost(enumeration = "CollectivePipeliningMode", optional, tag = "517")]
    pub xla_gpu_pipeline_all_gather: Option<i32>,

    /// Controls all-reduce pipelining.
    #[prost(enumeration = "CollectivePipeliningMode", optional, tag = "518")]
    pub xla_gpu_pipeline_all_reduce: Option<i32>,

    /// Controls reduce-scatter pipelining.
    #[prost(enumeration = "CollectivePipeliningMode", optional, tag = "519")]
    pub xla_gpu_pipeline_reduce_scatter: Option<i32>,

    /// If true, enables the SPMD dynamic-slice collective-broadcast lowering. When a replicated dynamic-slice result is
    /// sliced from an operand tiled only along the sliced dimension, the partitioner emits a per-owner
    /// collective-broadcast inside a conditional instead of all-gathering the full operand first. Disabled by default;
    /// GPU-only (requires kCollectiveBroadcast hardware support).
    #[prost(bool, optional, tag = "520")]
    pub xla_spmd_enable_dynamic_slice_collective_broadcast: Option<bool>,

    /// If true, use the device-initiated (NCCL GIN + LSA) kernel for ragged-all-to-all. Requires NCCL >= 2.29.
    #[prost(bool, optional, tag = "521")]
    pub xla_gpu_experimental_ragged_all_to_all_use_device_kernel: Option<bool>,

    /// Minimum transfer size (in bytes) for a device-to-device copy to be converted to an async copy-start/copy-done
    /// pair by GpuCopyAsyncWrapper. Smaller copies remain synchronous to avoid stream-synchronization overhead. Set to
    /// -1 to disable async device-to-device copies.
    #[prost(int64, optional, tag = "522")]
    pub xla_gpu_async_copy_min_bytes: Option<i64>,

    /// Maximum number of BLAS library algorithms to evaluate during autotuning. Setting this to a lower value (e.g., 16
    /// or 32) speeds up compilation at the cost of potentially missing the optimal algorithm. Setting to 0 uses the
    /// default (128 for most BLAS libraries). Default: 0 (use library default).
    #[prost(int64, optional, tag = "523")]
    pub xla_gpu_blas_max_algorithms: Option<i64>,

    /// If true, the GPU latency hiding scheduler selectively overlaps async device-to-device memcpys with compute-bound
    /// kernels.
    #[prost(bool, optional, tag = "524")]
    pub xla_gpu_experimental_enable_selective_memcpy_overlap: Option<bool>,

    /// Enable experimental support for multi-output block-level emitter fusions where all roots share the same shape.
    #[prost(bool, optional, tag = "525")]
    pub xla_gpu_experimental_enable_same_shape_multi_output_fusion: Option<bool>,

    /// Controls SchedulerMemoryFencing before the latency-hiding scheduler. Negative values disable the pass. 0 derives
    /// the threshold automatically as 1% of the scheduler memory limit. Positive values fence buffers of at least the
    /// specified size in bytes, capped at the scheduler memory limit. The pass adds control dependencies from every
    /// user of a large buffer to a later async operation start so LHS cannot defer those users across many async
    /// windows and inflate peak memory.
    #[prost(int64, optional, tag = "526")]
    pub xla_gpu_experimental_scheduler_memory_fencing_threshold_bytes: Option<i64>,

    /// How many async operation windows a fenced buffer's users may be deferred past the buffer's last-use window in
    /// the pre-LHS schedule. Larger values give the latency-hiding scheduler more reordering freedom at the cost of a
    /// higher peak-memory bound.
    #[prost(int32, optional, tag = "527")]
    pub xla_gpu_experimental_scheduler_memory_fencing_slack_windows: Option<i32>,

    /// Maximum size (in bytes) of an all-reduce that the while-loop all-reduce code motion pass is allowed to hoist out
    /// of a loop.
    #[prost(int64, optional, tag = "528")]
    pub xla_while_loop_all_reduce_dus_code_motion_max_size_bytes: Option<i64>,

    /// If true, XLA:CPU uses the new xtile lowering.
    #[prost(bool, optional, tag = "529")]
    pub xla_cpu_use_new_xtile_lowering: Option<bool>,

    /// GPU trace annotation detail level. Level 0 emits compact instruction names and basic structured payloads. Level
    /// 1 additionally emits detailed HLO and collective metadata in XProf annotation names and structured payloads.
    /// NVTX names remain compact.
    #[prost(int32, optional, tag = "530")]
    pub xla_gpu_trace_annotation_level: Option<i32>,

    /// If true, uses the cost model to suggest default GEMM tilings instead of autotuning where possible.
    #[prost(bool, optional, tag = "531")]
    pub xla_gpu_experimental_cost_model_gemm_tiling_default: Option<bool>,

    /// If true, allow fallback to NCCL (Send/Recv or Put/Signal) path for ragged-all-to-all.
    #[prost(bool, optional, tag = "532")]
    pub xla_gpu_allow_ragged_all_to_all_nccl_send_recv_fallback: Option<bool>,

    /// If true, AllReduceSplitter rewrites AR+DS patterns even when the profitability heuristic does not find an
    /// existing all-reduce that shares either of the post-split replica group topologies (so the combiner can fuse
    /// them). Default: false.
    #[prost(bool, optional, tag = "533")]
    pub xla_gpu_all_reduce_splitter_ignore_profitability_check: Option<bool>,

    /// Enables CUPTI V2 multi-subscriber APIs for GPU profiling when available. Allows XLA profiling to coexist with
    /// tools such as Nsight Systems.
    #[prost(bool, optional, tag = "534")]
    pub xla_gpu_enable_cupti_multi_subscriber: Option<bool>,

    /// Google: Enables uploads of HLO to a repository. Can be disabled for dynamic/eager workloads where the overhead
    /// is undesirable.
    #[prost(bool, optional, tag = "535")]
    pub xla_enable_hlo_modules_upload: Option<bool>,

    /// Comma-separated list of collective communication domains to assign automatically. scale_up_fabric: uses the
    /// fast-interconnect partition size from GpuTopology and assigns the domain when every participant group is
    /// contained in one topology partition. An empty string disables automatic assignment.
    #[prost(string, optional, tag = "536")]
    pub xla_gpu_collective_domain_assignment: Option<String>,

    /// Opt-in allowlist of FFI custom-call target names permitted for this module. When non-empty, creating an FFI
    /// CustomCallThunk for a custom-call target that is not on this list fails compilation.Empty (the default) disables
    /// the check. Scope is FFI-only: legacy custom calls and custom calls lowered to custom kernels (e.g. PTX) are not
    /// gated.
    #[prost(string, repeated, tag = "537")]
    pub xla_gpu_hlo_custom_call_allowlist: Vec<String>,

    /// Controls how many scale-up-fabric collectives the latency-hiding scheduler can keep in flight. A value of 0
    /// means unlimited.
    #[prost(int32, optional, tag = "538")]
    pub xla_gpu_experimental_parallel_scale_up_collective_overlap_limit: Option<i32>,

    /// Is this flag is set and autotuning is disabled, the config assigner still compiles all supported configs for
    /// each instruction before assigning the first successful one. Gives more compilation test coverage but might
    /// increase compilation time.
    #[prost(bool, optional, tag = "539")]
    pub xla_compile_all_supported_configs: Option<bool>,

    /// File to write cost model top-k candidates to.
    #[prost(string, optional, tag = "540")]
    pub xla_gpu_dump_cost_model_top_k_candidates_to: Option<String>,

    /// Internal debug/testing flag to enable cross-host one-shot kernel for collective operations.
    #[prost(enumeration = "CollectiveOperationType", repeated, tag = "541")]
    pub xla_gpu_unsupported_use_cross_host_one_shot_kernel: Vec<i32>,

    /// Minimum backend_config size (in bytes) to be eligible for deduplication into payloads during serialization.
    /// Configs smaller than this threshold are kept inline. Default is MAX_INT (deduplication disabled).
    #[prost(int64, optional, tag = "542")]
    pub xla_deduplicate_backend_configs_min_size: Option<i64>,

    /// Single serialized config to override config of all instructions, bypassing cache and autotuning. Accepts
    /// textproto of autotuner.Config.
    #[prost(string, optional, tag = "543")]
    pub xla_force_config: Option<String>,

    /// File containing a list of serialized configs to override candidate configs for all instructions. Accepts
    /// textproto of autotuner.CandidateConfigs.
    #[prost(string, optional, tag = "544")]
    pub xla_candidate_configs_file: Option<String>,

    /// Deprecated flag for concurrent GPU graph regions. Use [`Self::xla_gpu_command_buffer_scheduling_mode`] instead.
    #[deprecated]
    #[prost(bool, optional, tag = "215")]
    pub xla_gpu_graph_enable_concurrent_region: Option<bool>,

    /// Legacy NCCL clique optimization flag retained on the wire. It has no effect.
    #[deprecated]
    #[prost(bool, optional, tag = "244")]
    pub xla_gpu_enable_nccl_clique_optimization: Option<bool>,

    /// Internal flag that enables or disables Triton matrix multiplication fusions.
    #[prost(bool, optional, tag = "322")]
    pub xla_gpu_unsupported_enable_triton_gemm: Option<bool>,

    /// Internal flag that enables or disables ragged all-to-all decomposition.
    #[prost(bool, optional, tag = "350")]
    pub xla_gpu_unsupported_enable_ragged_all_to_all_decomposer: Option<bool>,

    /// Internal flag that enables a one-shot ragged all-to-all kernel within a single host.
    #[prost(bool, optional, tag = "375")]
    pub xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel: Option<bool>,

    /// If `true`, enable experimental Triton fusions with multiple outputs.
    #[prost(bool, optional, tag = "382")]
    pub xla_gpu_unsupported_enable_triton_multi_output_fusion: Option<bool>,

    /// Internal flag that enables or disables all-reduce decomposition.
    #[prost(bool, optional, tag = "384")]
    pub xla_gpu_unsupported_enable_all_reduce_decomposer: Option<bool>,

    /// Legacy one-shot all-reduce kernel flag retained on the wire.
    #[deprecated]
    #[prost(bool, optional, tag = "387")]
    pub xla_gpu_unsupported_use_all_reduce_one_shot_kernel: Option<bool>,

    /// Internal flag that enables or disables ragged all-to-all decomposition across hosts.
    #[prost(bool, optional, tag = "415")]
    pub xla_gpu_unsupported_enable_ragged_all_to_all_multi_host_decomposer: Option<bool>,

    /// Internal override for the number of devices in the fast interconnect domain. `0` keeps the detected size.
    #[prost(int64, optional, tag = "416")]
    pub xla_gpu_unsupported_override_fast_interconnect_slice_size: Option<i64>,

    /// If `true`, auto-tune all fusions using the block-level emitter.
    #[prost(bool, optional, tag = "444")]
    pub xla_gpu_experimental_all_fusions_with_triton: Option<bool>,

    /// If `true`, include inline stack frames when dumping HLO.
    #[prost(bool, optional, tag = "447")]
    pub xla_hlo_print_inline_stack_frames: Option<bool>,

    /// [`CpuSchedulerType`] controlling the balance between CPU memory consumption and concurrency.
    #[prost(enumeration = "CpuSchedulerType", optional, tag = "448")]
    pub xla_cpu_scheduler_type: Option<i32>,

    /// Maximum number of trace events retained while profiling an AMD GPU.
    #[prost(int64, optional, tag = "449")]
    pub xla_gpu_rocm_max_trace_events: Option<i64>,

    /// Duration after which stalled host execution of a GPU executable terminates the process. This covers work
    /// submission and host synchronization, so it does not bound device completion. Accepts duration strings such as
    /// `"300ms"` or `"2h45m"`. The default `"inf"` disables the timeout.
    #[prost(string, optional, tag = "451")]
    pub xla_gpu_execution_terminate_timeout: Option<String>,

    /// If `true`, use the sharding representation based on meshes and axes.
    #[prost(bool, optional, tag = "452")]
    pub xla_enable_hlo_sharding_v3: Option<bool>,

    /// If `true`, log minimum and maximum values for runtime thunks selected for floating-point checks.
    #[prost(bool, optional, tag = "453")]
    pub xla_gpu_log_minmax: Option<bool>,

    /// If `true`, print the invocation count and elapsed time for each HLO pass.
    #[prost(bool, optional, tag = "454")]
    pub xla_gpu_print_compilation_stats: Option<bool>,

    /// If `true`, dump buffer assignment analysis when [`Self::xla_dump_hlo_as_text`] is enabled.
    #[prost(bool, optional, tag = "466")]
    pub xla_dump_buffer_assignment_analysis: Option<bool>,

    /// [`CpuOptimizationPreset`] controlling the CPU compilation optimization strategy.
    #[prost(enumeration = "CpuOptimizationPreset", optional, tag = "467")]
    pub xla_cpu_opt_preset: Option<i32>,

    /// Name of the GPU collective implementation to use (e.g., `"nccl"` or `"loopback"`). An empty string selects the
    /// registered implementation with the highest priority.
    #[prost(string, optional, tag = "468")]
    pub xla_gpu_collectives_implementation: Option<String>,

    /// [`CommandBufferUpdateMode`] controlling virtual address remapping for GPU command buffers.
    #[prost(enumeration = "CommandBufferUpdateMode", optional, tag = "469")]
    pub xla_gpu_command_buffer_update_mode: Option<i32>,

    /// If `true`, use multiple streams for asynchronous collective operations.
    #[prost(bool, optional, tag = "470")]
    pub xla_gpu_experimental_enable_collective_multi_streaming: Option<bool>,

    /// If `true`, split collective-permute into connected replica groups. This enables smaller NCCL communicators
    /// and peer memory copies for local groups in distributed setups.
    #[prost(bool, optional, tag = "471")]
    pub xla_gpu_collective_permute_connected_components: Option<bool>,

    /// If `true`, permit skipping defensive copies for aliased collective memory parameters when execution uses every
    /// device in the topology.
    #[prost(bool, optional, tag = "545")]
    pub xla_gpu_enable_persistent_symmetric_memory: Option<bool>,

    /// If `true`, use the RAFT implementation for stable TopK.
    #[prost(bool, optional, tag = "546")]
    pub xla_gpu_experimental_enable_raft_for_stable_topk: Option<bool>,

    /// Preferred [`AutoTuneBackend`]. If it produces valid configurations, select one of them even when another backend
    /// is faster. Otherwise, consider the other eligible backends.
    #[prost(enumeration = "AutoTuneBackend", optional, tag = "547")]
    pub xla_autotuner_preferred_backend: Option<i32>,

    /// If `true`, replace CPU custom calls with operations that have no effect.
    #[prost(bool, optional, tag = "548")]
    pub xla_cpu_mock_custom_calls: Option<bool>,

    /// [`EarlyExitPoint`] at which compilation returns its HLO. Mutually exclusive with
    /// [`Self::xla_early_exit_with_layouts`].
    #[prost(enumeration = "EarlyExitPoint", optional, tag = "549")]
    pub xla_gpu_experimental_early_exit: Option<i32>,

    /// If `true`, emit the GPU runtime thunk for collective-reduce instructions.
    #[prost(bool, optional, tag = "550")]
    pub xla_gpu_experimental_emit_collective_reduce: Option<bool>,

    /// If `true`, disable CUDA virtual memory management for device allocations and collective fusion.
    #[prost(bool, optional, tag = "551")]
    pub xla_gpu_experimental_vmm_disabled: Option<bool>,

    /// If `true`, represent non-linear dynamic slice and update offsets with one table entry per loop iteration.
    #[prost(bool, optional, tag = "552")]
    pub xla_gpu_experimental_enable_dynamic_slice_table_offsets: Option<bool>,

    /// Duration after which unfinished device work terminates the process, measured from guard creation on the
    /// host. The wall time includes work already queued before this executable. Uses the duration format of
    /// [`Self::xla_gpu_execution_terminate_timeout`], with `"inf"` disabling the timeout.
    #[prost(string, optional, tag = "553")]
    pub xla_gpu_device_execution_terminate_timeout: Option<String>,

    /// GPU topology file or inline topology description for compilation without a live device. Inline descriptions
    /// use `[platform:]partitions x hosts_per_partition x devices_per_host`.
    #[prost(string, optional, tag = "554")]
    pub xla_gpu_topology_filename: Option<String>,

    /// If `true`, allow divide, remainder, minimum, maximum, and clamp in dynamic slice fusion offset expressions.
    #[prost(bool, optional, tag = "555")]
    pub xla_gpu_experimental_enable_dynamic_slice_extended_offsets: Option<bool>,

    /// [`DeterministicOperationsTritonMode`] controlling Triton when deterministic GPU operations are requested.
    #[prost(enumeration = "DeterministicOperationsTritonMode", optional, tag = "556")]
    pub xla_gpu_experimental_deterministic_ops_triton: Option<i32>,

    /// If `true`, allow auto-tuning to select the TensorIR CUDA Tile fusion emitter. Requires SM 90 or newer and CUDA
    /// 13.3 or newer with `tileiras` at runtime.
    #[prost(bool, optional, tag = "557")]
    pub xla_gpu_experimental_enable_tensor_ir: Option<bool>,

    /// If `true`, enumerate reduction dimension tile sizes when searching block-level Triton tilings. Each tiled
    /// reduction must reduce a single dimension.
    #[prost(bool, optional, tag = "558")]
    pub xla_gpu_experimental_enable_reduction_dimension_tiling: Option<bool>,

    /// If `true`, require the complete code generation environment to match when reading an auto-tuning cache entry.
    /// Otherwise, require only the selected backend version to match.
    #[prost(bool, optional, tag = "559")]
    pub xla_autotune_cache_require_strict_codegen_match: Option<bool>,

    /// GPU allocator memory fraction override. `"0.75"` fixes the fraction, `"0.75+"` permits growth to all device
    /// memory, and `"0.75-0.85"` caps growth at 85%. An empty string keeps the client configuration.
    #[prost(string, optional, tag = "560")]
    pub xla_gpu_memory_fraction_policy: Option<String>,

    /// If `true`, register NCCL windows using `NCCL_WIN_COLL_SYMMETRIC` rather than `NCCL_WIN_DEFAULT`.
    #[prost(bool, optional, tag = "561")]
    pub xla_gpu_experimental_nccl_window_symmetric: Option<bool>,

    /// Legacy option for lowering eligible associative scans to Triton fusions.
    #[deprecated]
    #[prost(bool, optional, tag = "562")]
    pub xla_gpu_experimental_enable_triton_scan: Option<bool>,

    /// If `true`, require BLASLt matrix multiplication to execute the exact [`BlasLtMatmulAlgorithm`] instead of
    /// falling back to a heuristic algorithm index.
    #[prost(bool, optional, tag = "563")]
    pub xla_gpu_require_exact_blas_lt_algorithm: Option<bool>,

    /// If `true`, annotates CUDA graph nodes so profiles can attribute command buffer work to HLO operations.
    /// Requires CUDA 13.2 or newer.
    #[prost(bool, optional, tag = "564")]
    pub xla_gpu_enable_command_buffer_telemetry: Option<bool>,

    /// If `true`, enables experimental thread-block specialized horizontal fusion of independent small GPU kernels.
    #[prost(bool, optional, tag = "565")]
    pub xla_gpu_experimental_enable_horizontal_fusion: Option<bool>,

    /// If `true`, allows deterministic compilation to reuse auto-tuning cache entries from timing-based runs.
    #[prost(bool, optional, tag = "566")]
    pub xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops: Option<bool>,

    /// If `true`, combines dependent small fusions into a single GPU kernel with multiple synchronized phases.
    #[prost(bool, optional, tag = "567")]
    pub xla_gpu_experimental_multi_phase_fusion: Option<bool>,

    /// If `true`, allocates temporary buffers for modules that use every device in the topology in collective memory.
    #[prost(bool, optional, tag = "568")]
    pub xla_gpu_temp_buffer_use_collective_color: Option<bool>,

    /// Weights remote copies in the work assignment model for ragged all-to-all GPU kernels. The default is `0.22`,
    /// and values outside `(0, 1]` use the default.
    #[prost(float, optional, tag = "569")]
    pub xla_gpu_experimental_ragged_all_to_all_fabric_cost_weight: Option<f32>,

    /// If `true`, flushes the GPU L2 cache before each timed auto-tuning run. Defaults to `true`.
    #[prost(bool, optional, tag = "570")]
    pub xla_gpu_autotune_flush_l2_cache: Option<bool>,

    /// Number of timed runs averaged to rank each GPU auto-tuning candidate. Defaults to `3`.
    #[prost(int32, optional, tag = "571")]
    pub xla_gpu_autotune_num_timed_runs: Option<i32>,

    /// If `true`, keeps buffers for eligible collectives out of output allocations to avoid re-recording those
    /// collectives on each command buffer execution. When unset, the compiler enables this behavior if collectives are
    /// recorded in command buffers and the update mode is `SKIP_TEMP` or `SKIP_PROFILED`.
    #[prost(bool, optional, tag = "572")]
    pub xla_gpu_command_buffer_keep_collectives_out_of_outputs: Option<bool>,

    /// Backends considered by configuration assignment and auto-tuning. An empty list enables every backend
    /// available on the platform, subject to the other compilation options.
    #[prost(enumeration = "AutoTuneBackend", repeated, tag = "573")]
    pub xla_config_assigner_backends: Vec<i32>,

    /// Relative tolerance used to compare auto-tuning candidates with the reference result.
    #[prost(float, optional, tag = "574")]
    pub xla_autotune_rtol: Option<f32>,

    /// If `true`, dumps isolated HLO instructions before and after configuration assignment.
    #[prost(bool, optional, tag = "575")]
    pub xla_dump_isolated_hlos_pre_and_post_config_assignment: Option<bool>,

    /// File to write auto-tuning logs to. The logs are binary unless the file ends in `.txt` or `.textproto`.
    #[prost(string, optional, tag = "576")]
    pub xla_dump_autotune_logs_to: Option<String>,

    /// Overrides Triton auto-tuning with one configuration in `AutotuneResult.TritonGemmKey` textproto format.
    #[prost(string, optional, tag = "577")]
    pub xla_gpu_override_triton_config: Option<String>,

    /// Path to a textproto file that overrides the Triton configurations considered by the auto-tuner.
    #[prost(string, optional, tag = "578")]
    pub xla_gpu_override_triton_configs_file: Option<String>,

    /// File to write the auto-tuning cache to. The cache is binary unless the file ends in `.txt` or `.textproto`.
    #[prost(string, optional, tag = "579")]
    pub xla_dump_autotune_cache_to: Option<String>,

    /// File to load an auto-tuning cache from. The cache is binary unless the file ends in `.txt` or `.textproto`.
    #[prost(string, optional, tag = "580")]
    pub xla_load_autotune_cache_from: Option<String>,

    /// Directory where per-instruction auto-tuning cache entries are stored.
    #[prost(string, optional, tag = "581")]
    pub xla_autotune_cache_dir: Option<String>,

    /// Controls how the auto-tuner reads and writes cached results.
    #[prost(enumeration = "AutoTuneCacheMode", optional, tag = "582")]
    pub xla_autotune_cache_mode: Option<i32>,

    /// If `true`, fails compilation when a required ahead-of-time auto-tuning result is missing from the cache.
    #[prost(bool, optional, tag = "583")]
    pub xla_fail_on_autotune_cache_miss: Option<bool>,

    /// Legacy option for RAFT radix selection in stable top-k operations with unsigned 64-bit packed inputs.
    #[deprecated]
    #[prost(bool, optional, tag = "584")]
    pub xla_gpu_experimental_enable_raft_u64_radix: Option<bool>,

    /// Time to wait before logging a warning for a GPU execution still running on the host. An empty duration or
    /// `"inf"` disables the warning.
    #[prost(string, optional, tag = "585")]
    pub xla_gpu_execution_warn_stuck_timeout: Option<String>,

    /// Time to wait after host dispatch before logging a warning for unfinished GPU device work. An empty duration or
    /// `"inf"` disables the warning.
    #[prost(string, optional, tag = "586")]
    pub xla_gpu_device_execution_warn_stuck_timeout: Option<String>,

    /// If `true`, lower supported ragged dots through Triton when cuDNN and hipBLASLt cannot handle them.
    #[prost(bool, optional, tag = "587")]
    pub xla_gpu_experimental_triton_ragged_dot: Option<bool>,

    /// Path to the CompileIQ database with per-kernel `ptxas` control files.
    #[prost(string, optional, tag = "588")]
    pub xla_gpu_compileiq_db_path: Option<String>,

    /// Indicates whether the user explicitly supplied the default `BF16` dot algorithm through XLA flags.
    #[prost(bool, optional, tag = "589")]
    pub xla_gpu_unsupported_explicit_bf16_default: Option<bool>,

    /// If `true`, register NCCL symmetric windows once per underlying device allocation on the GPU communicator.
    #[prost(bool, optional, tag = "590")]
    pub xla_gpu_experimental_cache_nccl_window_in_communicator: Option<bool>,

    /// If `true`, enable non-temporal cache hints for MLIR kernels on gfx942 and gfx950.
    #[prost(bool, optional, tag = "591")]
    pub xla_gpu_enable_nontemporal_hints: Option<bool>,

    /// If `true`, disable GPU layout normalization. This experimental setting can prevent compilation or degrade
    /// generated code.
    #[prost(bool, optional, tag = "592")]
    pub xla_gpu_disable_layout_normalization: Option<bool>,

    /// Controls whether temporary GPU buffers may share output allocations.
    #[prost(enumeration = "TempBufferMode", optional, tag = "593")]
    pub xla_gpu_experimental_temp_buffer_mode: Option<i32>,

    /// If `true`, bundle CPU kernels compiled ahead of time into a single shared object.
    #[prost(bool, optional, tag = "594")]
    pub xla_cpu_aot_emit_shared_object: Option<bool>,

    /// Order GPU launches explicitly so that all peers dispatch a collective before any peer runs later computation.
    #[prost(bool, optional, tag = "595")]
    pub xla_gpu_experimental_explicit_launch_ordering: Option<bool>,

    /// Rewrite supported Triton collective fusions as peer operations.
    #[prost(bool, optional, tag = "596")]
    pub xla_gpu_experimental_collective_peer_op_rewrites: Option<bool>,

    /// Move a sum reduce-scatter into a batched dot product. Reassociation may change rounding or overflow.
    #[prost(bool, optional, tag = "597")]
    pub xla_gpu_experimental_dot_reduce_scatter_rewrite: Option<bool>,

    /// Maximum combined result size in bytes for CPU all-gathers. Zero disables combining.
    #[prost(int64, optional, tag = "598")]
    pub xla_cpu_all_gather_combine_threshold_bytes: Option<i64>,

    /// Enable fused convolutions in MIOpen.
    #[prost(bool, optional, tag = "599")]
    pub xla_gpu_enable_miopen_fused_convs: Option<bool>,

    /// Maximum number of instructions in a captured GPU graph before splitting. Zero removes the limit.
    #[prost(int32, optional, tag = "600")]
    pub xla_gpu_graph_max_graph_size: Option<i32>,

    /// Recreate broadcast constants inside a loop when they can fuse with a consumer in the loop body.
    #[prost(bool, optional, tag = "601")]
    pub xla_gpu_experimental_while_loop_sink_broadcast_constants: Option<bool>,

    /// Collective operations and message sizes for which to use symmetric GPU memory.
    #[prost(message, repeated, tag = "602")]
    pub xla_gpu_use_symmetric_memory_for_collectives: Vec<CollectiveFilter>,

    /// Experimental features enabled for tiled emitters.
    #[prost(enumeration = "ExperimentalTilingOption", repeated, tag = "603")]
    pub xla_experimental_tiling_options: Vec<i32>,

    /// Implementation to use for ragged all-to-all on GPUs.
    #[prost(enumeration = "RaggedAllToAllImplementation", optional, tag = "604")]
    pub xla_gpu_ragged_all_to_all_impl: Option<i32>,
}

/// Represents the device IDs assigned to replicas for a single computation. In XLA's device assignment model, each
/// logical computation runs on multiple physical devices (one per replica). This struct holds the mapping from replica
/// index to device ID for a single computation.
///
/// This type corresponds to `DeviceAssignmentProto.ComputationDevice` in
/// [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct ComputationDeviceAssignment {
    /// Device IDs assigned to each replica of this computation. The length of this vector matches the replica count.
    /// The element at index `i` is the device ID assigned to replica `i` for this computation.
    #[prost(int64, repeated, tag = "1")]
    pub replica_device_ids: Vec<i64>,
}

/// Represents the device assignment for a set of replicated computations. A device assignment maps logical
/// `(replica_index, computation_index)` pairs to physical device IDs. The assignment is organized as a two-dimensional
/// structure where rows are replicas and columns are computations. For `R` replicas and `C` computations, `R * C`
/// devices are required to execute the computation in parallel.
///
/// This type corresponds to `DeviceAssignmentProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct DeviceAssignment {
    /// Number of replicas.
    #[prost(int32, tag = "1")]
    pub replica_count: i32,

    /// Number of computations.
    #[prost(int32, tag = "2")]
    pub computation_count: i32,

    /// [`ComputationDeviceAssignment`] for each computation. The length of this vector must match
    /// [`Self::computation_count`]. Each element contains the device IDs for all replicas of the
    /// corresponding computation.
    #[prost(message, repeated, tag = "3")]
    pub computation_devices: Vec<ComputationDeviceAssignment>,
}

/// Represents the level of effort the compiler should expend on optimization or memory fitting.
///
/// XLA provides options to control the amount of effort the compiler will expend to optimize for runtime performance
/// and to reduce memory requirements. The values in this enum are intended to be comparable across different platforms,
/// such that higher values represent higher amounts of effort.
///
/// Refer to the documentation of [`ExecutableCompilationOptions::optimization_level`] and
/// [`ExecutableCompilationOptions::memory_fitting_level`] for more information on how each level of effort affects
/// program compilation.
///
/// This type corresponds to `ExecutionOptions.EffortLevel` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum EffortLevel {
    /// Unknown effort level meant to be a default placeholder for extensibility.
    EffortUnknown = 0,

    /// Minimal effort.
    EffortO0 = 9,

    /// Reduced effort.
    EffortO1 = 19,

    /// Significant effort (suitable as the default for production workloads).
    EffortO2 = 29,

    /// Maximum effort (enabling expensive and experimental algorithms).
    EffortO3 = 39,
}

/// Configuration options which control how XLA compiles programs into executables, including device placement
/// configuration, partitioning strategies, optimization levels, and sharding propagation options.
///
/// This type corresponds to `ExecutableBuildOptionsProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "26, 20, 21")]
pub struct ExecutableCompilationOptions {
    /// Ordinal ID of the device for which to compile the program. Valid values are `0` to `<number of devices> - 1`.
    /// These values are identical to the device ordinal IDs used by the XLA stream executor. The built executable will
    /// be executable on any device equivalent to the specified device as determined by the XLA backend. A value of `-1`
    /// indicates that this option has not been set.
    #[prost(int64, tag = "1")]
    pub device_ordinal: i64,

    /// Optional [`Shape`] of the program result/output. If not set, the [`Shape`] will be inferred by the compiler.
    #[prost(message, optional, tag = "2")]
    pub result_shape: Option<Shape>,

    /// [`CompilationEnvironments`] to pass to the compiler that contain environment-specific configuration options.
    #[prost(message, optional, tag = "13")]
    pub compilation_environments: Option<CompilationEnvironments>,

    /// [`DebugOptions`] to pass to the compiler.
    #[prost(message, optional, tag = "3")]
    pub debug_options: Option<DebugOptions>,

    /// Number of replicas of this computation that are to be executed. Defaults to `1`.
    #[prost(int64, tag = "4")]
    pub replica_count: i64,

    /// Number of partitions in this computation. Defaults to `1`.
    #[prost(int64, tag = "5")]
    pub partition_count: i64,

    /// If `true`, use _Single Program Multiple Data (SPMD)_ partitioning when [`Self::partition_count`] is greater than
    /// `1` and XLA is requested to partition the input program. If `false`, use _Multiple Program Multiple Data (MPMD)_
    /// partitioning instead.
    #[prost(bool, tag = "6")]
    pub use_spmd_partitioning: bool,

    /// If `true`, automatically generate shardings for the _Single Program Multiple Data (SPMD)_ partitioner.
    #[prost(bool, tag = "7")]
    pub use_auto_spmd_partitioning: bool,

    /// Amount of effort to spend on optimizing for minimizing program execution time, specified as an [`EffortLevel`].
    ///
    /// Similar to the `-O` flags in `gcc` or `clang`, this field allows users to influence how much work the compiler
    /// does in optimizing for execution time. Lower optimization levels will cause various HLO passes to behave
    /// differently, typically doing less work, or may disable certain HLO passes entirely. The optimization level may
    /// also influence the compiler backend, such that the exact effect of this field has a dependence on the target
    /// platform.
    ///
    /// In the XLA GPU backend, there are several passes that are disabled by default because they significantly
    /// increase compilation time by increasing the resulting HLO size. Setting `optimization_level` to
    /// [`EffortLevel::EffortO1`] or above will lead to the following behavior:
    ///
    ///   - Collectives commonly used for data-parallel communication are pipelined. To override this
    ///     behavior, set the [`CollectivePipeliningMode`] for [`DebugOptions::xla_gpu_pipeline_all_gather`],
    ///     [`DebugOptions::xla_gpu_pipeline_all_reduce`], or [`DebugOptions::xla_gpu_pipeline_reduce_scatter`].
    ///   - Unrolling while loops by a factor of two, breaking down the loop-barrier potentially leading to better
    ///     compute-communication overlap and fewer copies (also controllable via
    ///     [`DebugOptions::xla_gpu_enable_while_loop_double_buffering`]).
    ///   - The latency hiding scheduler will do most of the work to hide the communication latency (also controllable
    ///     via [`DebugOptions::xla_gpu_enable_latency_hiding_scheduler`]).
    ///   - To maximize networking bandwidth, the combiner passes will combine pipelined collectives to the maximum
    ///     available memory. The optimization does not kick in if the loop is already unrolled in the input HLO.
    #[prost(enumeration = "EffortLevel", tag = "24")]
    pub optimization_level: i32,

    /// Amount of effort to spend on optimizing the memory usage and memory access patterns of the resulting executable,
    /// specified as an [`EffortLevel`]. This option controls the degree to which the compiler will attempt to reduce
    /// the memory requirements of the resulting executable, though the specific behavior is backend-dependent (e.g., in
    /// the XLA TPU backend this option controls the degree to which the compiler works to keep the TPU's high-bandwidth
    /// memory usage below the HBM capacity).
    #[prost(enumeration = "EffortLevel", tag = "25")]
    pub memory_fitting_level: i32,

    /// If `true`, HLOs should be deduplicated.
    #[prost(bool, tag = "8")]
    pub deduplicate_hlo: bool,

    /// Optional static device assignment for the computation. If set, it specifies the exact device assignment for the
    /// resulting executable. If not set, the computation will be compiled generically and can be run with any device
    /// assignment compatible with [`Self::replica_count`] and [`Self::partition_count`].
    #[prost(message, optional, tag = "9")]
    pub device_assignment: Option<DeviceAssignment>,

    /// If `true`, input and output buffers are aliased if the associated parameter is passed through XLA modules
    /// without being changed.
    #[prost(bool, tag = "10")]
    pub alias_passthrough_params: bool,

    /// If `true`, XLA builds an executable by invoking only `Compiler::RunBackend` and skips invoking
    /// `Compiler::RunHloPasses`. Defaults to `false`, in which case XLA builds an executable by invoking standard
    /// compilation (i.e., running `Compiler::Compile` or both `Compiler::RunHloPasses` and `Compiler::RunBackend`).
    /// Setting this to `true` can be used to speed up the compilation of post-optimization HLO modules.
    #[prost(bool, tag = "11")]
    pub run_backend_only: bool,

    /// Controls whether sharding propagation can propagate to the computation's parameters. Enabling this changes
    /// the input shape of the computation (which is undesirable in general). However, it can be used to run partial
    /// compilation to determine what would be the input sharding of a computation if XLA were allowed to propagate
    /// the sharding. This can be used by higher level frameworks as a way to query intermediate sharding of operations
    /// when multiple computations would be chained and merged together. This is specified as a vector of booleans
    /// because the user can control which parameters can have their sharding substituted. If only one boolean value
    /// is passed in the vector, then it will be interpreted as the value to use for every parameter.
    #[prost(bool, repeated, tag = "18")]
    pub allow_spmd_sharding_propagation_to_parameters: Vec<bool>,

    /// Controls whether sharding propagation can propagate to the computation's outputs. Enabling this changes the
    /// output shape of the computation (which is undesirable in general). However, it can be used to run partial
    /// compilation to determine what would be the output sharding of a computation if XLA were allowed to propagate
    /// the sharding. This can be used by higher level frameworks as a way to query intermediate sharding of operations
    /// when multiple computations would be chained and merged together. This is specified as a vector of booleans
    /// because the user can control (if the output of the computation is a tuple) which elements of the tuple can have
    /// their sharding substituted. If only one boolean value is passed in the vector, then it will be interpreted as
    /// the value to use for every element of the output tuple. One value per element of the tuple means that each value
    /// is attached to one of the output elements.
    #[prost(bool, repeated, tag = "12")]
    pub allow_spmd_sharding_propagation_to_output: Vec<bool>,

    /// Opaque profile data for Feedback-Directed Optimizations (FDO).
    #[prost(bytes = "vec", tag = "14")]
    pub fdo_profile: Vec<u8>,

    /// Available device memory size in bytes for the executable.
    #[prost(int64, optional, tag = "15")]
    pub device_memory_size: Option<i64>,

    /// Mesh shape to use for automatic _Single Program Multiple Data (SPMD)_ partitioning. This is only used when
    /// [`Self::use_auto_spmd_partitioning`] is set to `true`.
    #[prost(int64, repeated, tag = "16")]
    pub auto_spmd_partitioning_mesh_shape: Vec<i64>,

    /// Mesh IDs to use for automatic _Single Program Multiple Data (SPMD)_ partitioning. This is only used when
    /// [`Self::use_auto_spmd_partitioning`] is set to `true`.
    #[prost(int64, repeated, tag = "17")]
    pub auto_spmd_partitioning_mesh_ids: Vec<i64>,

    /// If `true`, use the Shardy partitioner instead of the existing `ShardingPropagation` and `SpmdPartitioner`.
    /// Shardy is a new partitioner that aims to replace the existing partitioning infrastructure.
    #[prost(bool, tag = "19")]
    pub use_shardy_partitioner: bool,

    /// Index of the current process in distributed execution. Used for multi-process compilation and execution.
    #[prost(int64, optional, tag = "22")]
    pub process_index: Option<i64>,

    /// Total number of processes in distributed execution. Used for multi-process compilation and execution.
    #[prost(int64, optional, tag = "23")]
    pub process_count: Option<i64>,

    /// Gpu topology.
    #[prost(message, optional, tag = "27")]
    pub gpu_topology: Option<GpuTopology>,
}

/// Value of an [`OptionOverride`] in an XLA compilation confirmation.
///
/// This type corresponds to `OptionOverrideProto.value` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Oneof)]
pub enum OptionValue {
    /// String option value.
    #[prost(string, tag = "1")]
    StringField(String),

    /// Boolean option value.
    #[prost(bool, tag = "2")]
    BoolField(bool),

    /// Integer option value.
    #[prost(int64, tag = "3")]
    IntField(i64),

    /// Floating-point option value.
    #[prost(double, tag = "4")]
    DoubleField(f64),
}

/// Override for a compiler option in an XLA compilation confirmation.
///
/// This type corresponds to `OptionOverrideProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct OptionOverride {
    /// Value of this option override.
    #[prost(oneof = "OptionValue", tags = "1, 2, 3, 4")]
    pub value: Option<OptionValue>,
}

/// Precision level for numerical computations. This controls the precision of operations like matrix multiplications
/// and convolutions. The exact meaning is backend-specific, but generally higher precision values trade performance
/// for numerical accuracy.
///
/// This type corresponds to `PrecisionConfig.Precision` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum Precision {
    /// Default precision configuration that is backend-specific.
    Default = 0,

    /// High precision mode, providing better numerical accuracy than [`Self::Default`].
    High = 1,

    /// Highest precision mode, maximizing numerical accuracy at the cost of performance.
    Highest = 2,
}

/// Auto-tuning configuration key for a convolution algorithm.
///
/// This type corresponds to `AutotuneResult.ConvKey` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct AutoTuneConvolutionKey {
    /// Algorithm identifier.
    #[prost(int64, tag = "1")]
    pub algorithm: i64,

    /// If `true`, tensor core operations are enabled for this algorithm.
    #[prost(bool, tag = "2")]
    pub tensor_core_operations_enabled: bool,
}

/// cuBLASLt algorithm configuration used to replay an exact matrix multiplication implementation.
///
/// This type corresponds to `stream_executor.cuda.CublasLtMatmulAlgorithmProto` in
/// [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct CublasLtMatmulAlgorithm {
    /// Algorithm identifier.
    #[prost(int32, tag = "1")]
    pub algorithm_id: i32,

    /// Tile identifier.
    #[prost(int32, tag = "2")]
    pub tile_id: i32,

    /// Split-K parameter.
    #[prost(int32, tag = "3")]
    pub split_k: i32,

    /// Reduction scheme identifier.
    #[prost(int32, tag = "4")]
    pub reduction_scheme: i32,

    /// Cooperative Thread Array (CTA) swizzling parameter.
    #[prost(int32, tag = "5")]
    pub cta_swizzling: i32,

    /// Custom algorithm option.
    #[prost(int32, tag = "6")]
    pub custom_option: i32,

    /// Pipeline stage identifier.
    #[prost(int32, tag = "7")]
    pub stages_id: i32,

    /// Inner shape identifier.
    #[prost(int32, tag = "8")]
    pub inner_shape_id: i32,

    /// Cluster shape identifier.
    #[prost(int32, tag = "9")]
    pub cluster_shape_id: i32,

    /// Numerical implementation flags.
    #[prost(int64, tag = "10")]
    pub numerical_implementation_flags: i64,
}

/// Vendor-specific BLASLt matrix multiplication algorithm.
///
/// This type corresponds to `stream_executor.gpu.BlasLtMatmulAlgorithmProto.algorithm` in
/// [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Oneof)]
pub enum BlasLtMatmulAlgorithmKind {
    /// NVIDIA cuBLASLt algorithm.
    #[prost(message, tag = "2")]
    CublasLt(CublasLtMatmulAlgorithm),
}

/// BLASLt library version and exact algorithm configuration.
///
/// This type corresponds to `stream_executor.gpu.BlasLtMatmulAlgorithmProto` in
/// [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct BlasLtMatmulAlgorithm {
    /// Version of the BLASLt library that produced the algorithm.
    #[prost(int64, tag = "1")]
    pub library_version: i64,

    /// Vendor-specific algorithm configuration.
    #[prost(oneof = "BlasLtMatmulAlgorithmKind", tags = "2")]
    pub algorithm: Option<BlasLtMatmulAlgorithmKind>,
}

/// Auto-tuning configuration key for a General Matrix Multiply (GEMM) algorithm.
///
/// This type corresponds to `AutotuneResult.GemmKey` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct AutoTuneGemmKey {
    /// Algorithm identifier.
    #[prost(int64, tag = "1")]
    pub algorithm: i64,

    /// Workspace size (in bytes) used during auto-tuning.
    #[prost(int64, tag = "2")]
    pub workspace_size_in_bytes: i64,

    /// If `true`, run an `FP8`-output hipBLASLt operation with a wider output and convert it to `FP8` in a loop fusion.
    #[prost(bool, tag = "3")]
    pub unfuse_fp8_output: bool,

    /// Versioned BLASLt algorithm configuration for exact replay.
    #[prost(message, optional, tag = "4")]
    pub algorithm_proto: Option<BlasLtMatmulAlgorithm>,
}

/// Auto-tuning configuration key for a CUDA convolution execution plan.
///
/// This type corresponds to `AutotuneResult.CudaConvPlanKey` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct AutoTuneCudaConvolutionPlanKey {
    /// Execution plan ID string.
    #[prost(string, tag = "1")]
    pub execution_plan_id: String,
}

/// Auto-tuning configuration key for a Triton General Matrix Multiply (GEMM) kernel.
///
/// This type corresponds to `AutotuneResult.TritonGemmKey` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct AutoTuneTritonGemmKey {
    /// Tile size in the `M` dimension (i.e., rows of the output matrix).
    #[prost(int64, tag = "1")]
    pub block_m: i64,

    /// Tile size in the `N` dimension (i.e., columns of the output matrix).
    #[prost(int64, tag = "2")]
    pub block_n: i64,

    /// Tile size in the `K` dimension (i.e., reduction dimension).
    #[prost(int64, tag = "3")]
    pub block_k: i64,

    /// Split-`K` factor for parallel reduction along the `K` dimension.
    #[prost(int64, tag = "4")]
    pub split_k: i64,

    /// Number of pipeline stages for software pipelining.
    #[prost(int64, tag = "5")]
    pub pipeline_stage_count: i64,

    /// Number of warps to use for this kernel.
    #[prost(int64, tag = "6")]
    pub warp_count: i64,

    /// Number of Cooperative Thread Arrays (CTAs) / thread blocks to use for this kernel.
    #[prost(int64, tag = "7")]
    pub cooperative_thread_array_count: i64,

    /// If `true`, Tensor Memory Accelerator (TMA) operations are allowed.
    #[prost(bool, tag = "8")]
    pub is_tma_allowed: bool,

    /// If `true`, warp specialization optimizations are allowed.
    #[prost(bool, tag = "9")]
    pub is_warp_specialization_allowed: bool,

    /// Number of waves per execution unit on AMD GPUs.
    #[prost(int64, tag = "10")]
    pub waves_per_execution_unit: i64,

    /// The `group_size` used for L2 tile reordering (grouping) in ragged-dot fusions. A value <= 1 disables the
    /// reordering.
    #[prost(int64, tag = "11")]
    pub group_size: i64,

    /// AMD matrix fused multiply-add instruction size in the M and N dimensions. `0` selects automatically.
    #[prost(int64, tag = "12")]
    pub matrix_fused_multiply_add_size: i64,
}

/// Auto-tuning configuration key for a custom fused kernel.
///
/// This type corresponds to `AutotuneResult.CustomKernelFusionKey`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct AutoTuneCustomKernelFusionKey {
    /// Index of the selected kernel implementation.
    #[prost(int64, tag = "1")]
    pub kernel_index: i64,
}

/// Describes the type of math operations that are used in the implementation of an algorithm (e.g., standard math
/// operations or tensor core operations on supported hardware).
///
/// This type corresponds to `stream_executor.dnn.AlgorithmProto.MathType` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum AlgorithmMathType {
    /// Default math operations (e.g., standard floating-point arithmetic).
    DefaultMath = 0,

    /// Tensor core operations which can provide significant speedups for matrix operations but may have reduced
    /// numerical precision compared to [`AlgorithmMathType::DefaultMath`].
    TensorOperationMath = 1,
}

/// Auto-tuning configuration key for a generic algorithm.
///
/// This type corresponds to `stream_executor.dnn.AlgorithmProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct AutoTuneAlgorithmKey {
    /// Algorithm ID that uniquely identifies the algorithm implementation.
    #[prost(int64, tag = "1")]
    pub algorithm_id: i64,

    /// [`AlgorithmMathType`] used in the algorithm implementation.
    #[prost(enumeration = "AlgorithmMathType", tag = "2")]
    pub math_type: i32,

    /// Tuning knob configurations for the algorithm implementation that are specific to that implementation
    /// and allow for fine-grained control over the behavior of the algorithm.
    #[prost(map = "int64, int64", tag = "4")]
    pub tuning_knobs: HashMap<i64, i64>,

    /// Legacy flag retained on the wire. The cuDNN frontend API is always used.
    #[deprecated]
    #[prost(bool, tag = "5")]
    pub is_cudnn_frontend: bool,

    /// Workspace size (in bytes) required by this algorithm. This is only relevant for ROCm since, when using ROCm, it
    /// is impossible to re-query the required workspace size after running the algorithm search, and so we must store
    /// it along with the choice of algorithm. For consistency and convenience, cuDNN uses this field in the same way,
    /// even though it would be possible to re-query for the workspace size from cuDNN at each use.
    #[prost(message, optional, tag = "6")]
    pub workspace_size_in_bytes: Option<u64>,
}

/// Auto-tuning configuration key for a generic backend configuration meant to be used for operations not covered
/// by any of the other more specific auto-tuning configuration key types.
///
/// This type corresponds to `AutotuneResult.BackendConfigKey` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct AutoTuneBackendConfigurationKey {
    /// Name identifying this configuration type.
    #[prost(string, tag = "1")]
    pub name: String,

    /// Configuration data stored as an [`Any`](ProtoAny) message.
    #[prost(message, optional, tag = "2")]
    pub config: Option<ProtoAny>,
}

/// Key identifying the selected algorithm configuration for an [`AutoTuneResult`].
///
/// This type corresponds to `AutotuneResult.key` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Oneof)]
pub enum AutoTuneResultKey {
    /// Convolution algorithm configuration.
    #[prost(message, tag = "5")]
    Convolution(AutoTuneConvolutionKey),

    /// General Matrix Multiply (GEMM) algorithm configuration.
    #[prost(message, tag = "6")]
    Gemm(AutoTuneGemmKey),

    /// Triton General Matrix Multiply (GEMM) kernel configuration.
    #[prost(message, tag = "17")]
    Triton(AutoTuneTritonGemmKey),

    /// CUDA convolution execution plan configuration.
    #[prost(message, tag = "15")]
    CudaConvolutionPlan(AutoTuneCudaConvolutionPlanKey),

    /// Custom fused kernel configuration.
    #[prost(message, tag = "18")]
    CustomKernelFusion(AutoTuneCustomKernelFusionKey),

    /// Generic algorithm configuration.
    #[prost(message, tag = "16")]
    Algorithm(AutoTuneAlgorithmKey),

    /// Generic backend configuration for other operation types.
    #[prost(message, tag = "19")]
    Other(AutoTuneBackendConfigurationKey),
}

/// Type of failure that occurred during auto-tuning.
///
/// This type corresponds to `AutotuneResult.FailureKind` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum AutoTuneFailureKind {
    /// Unknown or unspecified failure type.
    Unknown = 0,

    /// Failure resulting from writing to memory outside its designated output buffers (i.e., _redzone_ violation).
    RedzoneModified = 1,

    /// Failure resulting from producing a different result than the reference algorithm.
    WrongResult = 2,

    /// Failure resulting from the algorithm being rejected for failing to run or for known bugs.
    Disqualified = 3,
}

/// Reference algorithm configuration used for comparison during auto-tuning failure analysis.
///
/// This type corresponds to `AutotuneResult.FailureResult.key` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Oneof)]
pub enum AutoTuneReferenceKey {
    /// Reference convolution algorithm configuration.
    #[prost(message, tag = "11")]
    ReferenceConvolution(AutoTuneConvolutionKey),

    /// Reference General Matrix Multiply (GEMM) algorithm configuration.
    #[prost(message, tag = "12")]
    ReferenceGemm(AutoTuneGemmKey),

    /// Reference CUDA convolution execution plan configuration.
    #[prost(message, tag = "14")]
    ReferenceCudaConvolutionPlan(AutoTuneCudaConvolutionPlanKey),

    /// Reference generic algorithm configuration.
    #[prost(message, tag = "15")]
    ReferenceAlgorithm(AutoTuneAlgorithmKey),
}

/// Represents an [`AutoTuneResult`] that corresponds to a failure.
///
/// This type corresponds to `AutotuneResult.FailureResult` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct AutoTuneFailureResult {
    /// [`AutoTuneFailureKind`] of the failure that occurred.
    #[prost(enumeration = "AutoTuneFailureKind", tag = "1")]
    pub kind: i32,

    /// Human-readable error message describing the failure.
    #[prost(string, tag = "2")]
    pub message: String,

    /// Memory address of the buffer involved in the failure that is relevant for _redzone_ violations.
    #[prost(int64, tag = "13")]
    pub buffer_address: i64,

    /// Reference algorithm configuration that was compared against. Reference algorithms are typically simpler,
    /// more reliable implementations used to validate the correctness of faster algorithms.
    #[prost(oneof = "AutoTuneReferenceKey", tags = "11, 12, 14, 15")]
    pub key: Option<AutoTuneReferenceKey>,
}

/// Auto-tuning result for a specific operation on a specific device (both of which are contained in the wrapping
/// [`AutoTuneResultEntry`] instance as [`AutoTuneResult`]s contain just the auto-tuning result without any information
/// about the operation or the device).
///
/// This type corresponds to `AutotuneResult` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct AutoTuneResult {
    /// Amount of scratch memory (in bytes) required by the selected algorithm.
    #[prost(int64, tag = "8")]
    pub scratch_bytes: i64,

    /// Measured execution time of the selected algorithm.
    #[prost(message, optional, tag = "9")]
    pub run_time: Option<Duration>,

    /// Failure information if auto-tuning failed in this instance or the algorithm was disqualified.
    #[prost(message, optional, tag = "7")]
    pub failure: Option<AutoTuneFailureResult>,

    /// TKey identifying the selected algorithm configuration.
    #[prost(oneof = "AutoTuneResultKey", tags = "5, 6, 17, 15, 18, 16, 19")]
    pub key: Option<AutoTuneResultKey>,
}

/// Auto-tuning result entry for a specific operation on a specific device.
///
/// This type corresponds to `AutotuneResults.Entry` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct AutoTuneResultEntry {
    /// Device identifier for this auto-tuning result.
    #[prost(string, tag = "1")]
    pub device: String,

    /// HLO representation of the operation that was autotuned.
    #[prost(string, tag = "2")]
    pub hlo: String,

    /// [`AutoTuneResult`] associated with [`Self::device`] and [`Self::hlo`].
    #[prost(message, optional, tag = "3")]
    pub result: Option<AutoTuneResult>,

    /// Auto-tuning cache key version for this [`AutoTuneResultEntry`] that must match the [`AutoTuneResults::version`]
    /// of the wrapping [`AutoTuneResults`] instance.
    #[prost(int32, tag = "4")]
    pub version: i32,
}

/// Collection of auto-tuning results for XLA operations. Auto-tuning results store the best-performing algorithm
/// configurations for specific operations (e.g., convolutions and matrix multiplications) on specific devices.
/// These cached results allow XLA to skip the expensive auto-tuning process on subsequent compilations.
///
/// This type corresponds to `AutotuneResults` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct AutoTuneResults {
    /// Auto-tuning cache key version.
    #[prost(int32, tag = "1")]
    pub version: i32,

    /// Collection of auto-tuning result entries.
    #[prost(message, repeated, tag = "4")]
    pub results: Vec<AutoTuneResultEntry>,
}

/// Performance characteristics for a specific type of GPU execution unit.
///
/// This type corresponds to `stream_executor.ExecutionUnitDescriptionProto.RateInfoProto`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Message)]
pub struct GpuExecutionRateInformation {
    /// Operating frequency of the execution units in GHz.
    #[prost(float, tag = "1")]
    pub clock_rate_ghz: f32,

    /// Number of execution units of this type available per streaming multiprocessor/compute unit.
    #[prost(int32, tag = "2")]
    pub units_per_core: i32,

    /// Number of operations completed by each execution unit per clock cycle.
    #[prost(int32, tag = "3")]
    pub ops_per_clock: i32,
}

/// Description of the capabilities and performance characteristics of a specific execution unit within a GPU device,
/// such as scalar units (e.g., CUDA Cores) or matrix units (e.g., Tensor Cores).
///
/// This type corresponds to `stream_executor.ExecutionUnitDescriptionProto`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct GpuExecutionUnitDescription {
    /// Mapping from [`BufferType`]s to performance characteristics for that type.
    #[prost(map = "int32, message", tag = "1")]
    pub rate_information: HashMap<i32, GpuExecutionRateInformation>,
}

/// CUDA feature extension level for NVIDIA GPUs. Starting with the Hopper architecture (i.e., compute capability 9.0),
/// NVIDIA introduced specialized feature sets that provide access to architecture-specific or family-specific
/// capabilities, particularly for Tensor Core operations. These feature extensions affect PTX compatibility
/// and determine which specialized instructions are available.
///
/// Refer to [NVIDIA's Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)
/// for more details on feature extensions and their compatibility implications.
///
/// This type corresponds to `stream_executor.CudaComputeCapabilityProto.FeatureExtension`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum CudaFeatureExtension {
    /// Feature extension level is not specified. For Hopper and newer architectures, this defaults to
    /// [`Self::AcceleratedFeatures`] rather than [`Self::None`].
    Unspecified = 0,

    /// No feature extensions enabled. Code compiled without feature extensions has maximum forward compatibility
    /// across GPU architectures.
    None = 1,

    /// Architecture-specific accelerated features enabled (corresponds to the `sm_*a` PTX suffix). Code using these
    /// features is only compatible with the exact compute capability it was compiled for and has no forward or
    /// backward compatibility with other architectures.
    AcceleratedFeatures = 2,

    /// Family-compatible features enabled (corresponds to the `sm_*f` PTX suffix). Code using these features is
    /// compatible with all GPUs sharing the same major compute capability version, providing broader device support
    /// while still enabling specialized optimizations within a GPU family.
    FamilyCompatibleFeatures = 3,
}

/// CUDA compute capability for NVIDIA GPUs, which identifies the features and performance characteristics
/// supported by NVIDIA GPUs. CUDA compute capabilities correspond to NVIDIA GPU architectures.
///
/// Refer to [NVIDIA's official documentation](https://developer.nvidia.com/cuda/gpus)
/// for more details on specific compute capabilities and their supported features.
///
/// This type corresponds to `stream_executor.CudaComputeCapabilityProto`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct CudaComputeCapability {
    /// Major version number indicating the GPU architecture generation (e.g., `8` for Ampere, `9` for Hopper, etc.).
    #[prost(int32, tag = "1")]
    pub major: i32,

    /// Minor version number indicating incremental improvements within the architecture generation.
    #[prost(int32, tag = "2")]
    pub minor: i32,

    /// [`CudaFeatureExtension`] specifying which specialized features are enabled for this compute capability.
    #[prost(enumeration = "CudaFeatureExtension", tag = "3")]
    pub feature_extension: i32,
}

/// ROCm compute capability for AMD GPUs, which identifies the features and performance characteristics
/// supported by AMD GPUs. ROCm compute capabilities correspond to AMD GPU architectures.
///
/// Refer to [AMD's official documentation](https://rocm.docs.amd.com/en/latest/)
/// for more details on specific ROCm compute capabilities and their supported features.
///
/// This type corresponds to `stream_executor.RocmComputeCapabilityProto`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct RocmComputeCapability {
    /// Graphics Core Next (GCN) architecture name identifying the GPU architecture (e.g., `"gfx908"`, etc.).
    #[prost(string, tag = "1")]
    pub gcn_architecture_name: String,
}

/// oneAPI compute capability for Intel GPUs.
///
/// This type corresponds to `stream_executor.OneAPIComputeCapabilityProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
#[prost(reserved = "2")]
pub struct OneApiComputeCapability {
    /// Xe architecture name.
    #[prost(string, tag = "1")]
    pub architecture: String,

    /// Xe generation used to distinguish devices whose architecture name is unknown.
    #[prost(uint32, optional, tag = "3")]
    pub generation: Option<u32>,
}

/// GPU compute capability supporting multiple vendor-specific formats.
///
/// This type corresponds to `stream_executor.GpuDeviceInfoProto.compute_capability` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Oneof)]
pub enum GpuComputeCapability {
    /// Compute capability for NVIDIA CUDA GPUs.
    #[prost(message, tag = "16")]
    CudaComputeCapability(CudaComputeCapability),

    /// Compute capability for AMD ROCm GPUs.
    #[prost(message, tag = "17")]
    RocmComputeCapability(RocmComputeCapability),

    /// Compute capability for Intel oneAPI GPUs.
    #[prost(message, tag = "22")]
    OneApiComputeCapability(OneApiComputeCapability),
}

/// Additional connectivity metadata describing how a GPU is wired to its peers.
///
/// This type corresponds to `stream_executor.DeviceInterconnectInfoProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct DeviceInterconnectInformation {
    /// Number of active links that connect this GPU to its interconnect clique.
    #[prost(int32, tag = "1")]
    pub active_links: i32,

    /// UUID that identifies the cluster to which the interconnect clique belongs.
    #[prost(string, tag = "2")]
    pub cluster_uuid: String,

    /// Identifier of the interconnect clique for this GPU.
    #[prost(string, tag = "3")]
    pub clique_id: String,
}

/// Information about a GPU's hardware characteristics. XLA uses this information to make optimization decisions
/// during compilation, such as choosing tile sizes for kernels or determining memory allocation strategies.
///
/// This type corresponds to `stream_executor.GpuDeviceInfoProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct GpuDeviceInformation {
    /// Device vendor string as reported by the platform runtime.
    #[prost(string, tag = "30")]
    pub device_vendor: String,

    /// Platform-specific runtime version string associated with this device.
    #[prost(string, tag = "31")]
    pub platform_version: String,

    /// PCI bus identifier for this GPU, when applicable.
    #[prost(string, tag = "32")]
    pub pci_bus_id: String,

    /// Human-readable device name.
    #[prost(string, tag = "34")]
    pub name: String,

    /// Human-readable model string for this GPU.
    #[prost(string, tag = "35")]
    pub model: String,

    /// Maximum number of threads that can be launched in a single block.
    #[prost(int32, tag = "1")]
    pub threads_per_block_limit: i32,

    /// Number of threads in a warp (typically `32` for NVIDIA GPUs and `64` for AMD GPUs).
    #[prost(int32, tag = "2")]
    pub threads_per_warp: i32,

    /// Amount of shared memory available per block in bytes.
    #[prost(int32, tag = "3")]
    pub shared_memory_per_block_in_bytes: i32,

    /// Amount of shared memory available per streaming multiprocessor/compute unit in bytes.
    #[prost(int32, tag = "4")]
    pub shared_memory_per_core_in_bytes: i32,

    /// Maximum number of threads that can execute concurrently on a single streaming multiprocessor/compute unit.
    #[prost(int32, tag = "5")]
    pub threads_per_core_limit: i32,

    /// Number of streaming multiprocessors (NVIDIA) or compute units (AMD) on the GPU.
    #[prost(int32, tag = "6")]
    pub core_count: i32,

    /// Number of floating-point units per streaming multiprocessor/compute unit.
    #[prost(int64, tag = "7")]
    pub fpus_per_core: i64,

    /// Maximum block dimension in the `X` (i.e., first) dimension.
    #[prost(int64, tag = "8")]
    pub block_dimension_limit_x: i64,

    /// Maximum block dimension in the `Y` (i.e., second) dimension.
    #[prost(int64, tag = "9")]
    pub block_dimension_limit_y: i64,

    /// Maximum block dimension in the `Z` (i.e., third) dimension.
    #[prost(int64, tag = "10")]
    pub block_dimension_limit_z: i64,

    /// Memory bandwidth in bytes per second.
    #[prost(int64, tag = "11")]
    pub memory_bandwidth_in_bytes_per_second: i64,

    /// Size of the L2 cache in bytes.
    #[prost(int64, tag = "12")]
    pub l2_cache_size_in_bytes: i64,

    /// GPU core clock rate in GHz.
    #[prost(float, tag = "13")]
    pub clock_rate_ghz: f32,

    /// Total device memory size in bytes.
    #[prost(int64, tag = "14")]
    pub device_memory_size_in_bytes: i64,

    /// Amount of shared memory per block when opting in to higher shared memory configurations in bytes.
    /// Some GPUs support configurable shared memory sizes that trade off L1 cache for additional shared memory.
    #[prost(int32, tag = "15")]
    pub optional_shared_memory_per_block_in_bytes: i32,

    /// Maximum number of registers available per streaming multiprocessor/compute unit.
    #[prost(int64, tag = "18")]
    pub registers_per_core_limit: i64,

    /// Maximum number of registers that can be used by a single block.
    #[prost(int64, tag = "19")]
    pub registers_per_block_limit: i64,

    /// [`GpuExecutionUnitDescription`] for the scalar execution units (e.g., CUDA cores, shader processors, etc.)
    /// that handle conventional arithmetic operations like element-wise additions and multiplications.
    #[prost(message, optional, tag = "20")]
    pub scalar_unit_description: Option<GpuExecutionUnitDescription>,

    /// [`GpuExecutionUnitDescription`] for the matrix/tensor execution units (e.g., NVIDIA Tensor Cores, AMD Matrix
    /// Cores, etc.) of this GPU device that are used to accelerate matrix multiplication and linear algebra operations
    /// commonly used in deep learning workloads.
    #[prost(message, optional, tag = "21")]
    pub matrix_unit_description: Option<GpuExecutionUnitDescription>,

    /// Driver version string reported for this GPU.
    #[prost(string, tag = "23")]
    pub driver_version: String,

    /// Kernel-mode driver version string reported for this GPU.
    #[prost(string, tag = "24")]
    pub kernel_mode_driver_version: String,

    /// Runtime version string reported for this GPU.
    #[prost(string, tag = "25")]
    pub runtime_version: String,

    /// Toolkit version that was used at compile time for this GPU target.
    #[prost(string, tag = "26")]
    pub compile_time_toolkit_version: String,

    /// Version string for the DNN library associated with this GPU.
    #[prost(string, tag = "27")]
    pub dnn_version: String,

    /// Version string for the bundled CUB library.
    #[prost(string, tag = "28")]
    pub cub_version: String,

    /// Interconnect topology metadata for this GPU.
    #[prost(message, optional, tag = "29")]
    pub device_interconnect_information: Option<DeviceInterconnectInformation>,

    /// NUMA node to which this GPU is local, when available.
    #[prost(int32, tag = "36")]
    pub numa_node: i32,

    /// Maximum thread dimension in the `X` (i.e., first) dimension.
    #[prost(int64, tag = "37")]
    pub thread_dimension_limit_x: i64,

    /// Maximum thread dimension in the `Y` (i.e., second) dimension.
    #[prost(int64, tag = "38")]
    pub thread_dimension_limit_y: i64,

    /// Maximum thread dimension in the `Z` (i.e., third) dimension.
    #[prost(int64, tag = "39")]
    pub thread_dimension_limit_z: i64,

    /// Number of usable device address bits.
    #[prost(int64, tag = "40")]
    pub device_address_bits: i64,

    /// PCIe bandwidth in bytes per second, when available.
    #[prost(int64, tag = "41")]
    pub pcie_bandwidth_in_bytes_per_second: i64,

    /// If `true`, error-correcting code (ECC) is enabled on this GPU.
    #[prost(bool, tag = "42")]
    pub ecc_enabled: bool,

    /// Device memory clock rate in GHz.
    #[prost(float, tag = "43")]
    pub memory_clock_rate_ghz: f32,

    /// Amount of shared memory per block reserved by the driver in bytes.
    #[prost(int64, tag = "44")]
    pub reserved_shared_memory_per_block_in_bytes: i64,

    /// Maximum number of blocks that can reside concurrently on a single streaming multiprocessor/compute unit.
    #[prost(int64, tag = "45")]
    pub max_blocks_per_multiprocessor: i64,

    /// Allocation granularity for collective memory in bytes.
    #[prost(int64, tag = "46")]
    pub collective_memory_granularity_in_bytes: i64,

    /// Additional shared memory available per block in bytes.
    #[prost(int64, tag = "47")]
    pub oversized_shared_memory_per_block_in_bytes: i64,

    /// If `true`, confidential computing is enabled on the device.
    #[prost(bool, tag = "48")]
    pub confidential_computing_enabled: bool,

    /// Number of physical locality domains. Values below `2` do not enable additional memory placement options.
    #[prost(int32, tag = "49")]
    pub locality_domain_count: i32,

    /// Width of the memory bus in bits. An unknown width is distinct from a reported width of zero.
    #[prost(int64, optional, tag = "50")]
    pub memory_bus_width_in_bits: Option<i64>,

    /// Compute capability of the device specifying the GPU architecture and its supported features.
    #[prost(oneof = "GpuComputeCapability", tags = "16, 17, 22")]
    pub compute_capability: Option<GpuComputeCapability>,
}

/// Version information for a GPU's Deep Neural Network (DNN) library that is used for accelerating neural network
/// operations. For NVIDIA GPUs, this corresponds to the cuDNN version. For AMD GPUs, this corresponds to the MIOpen
/// version.
///
/// This type corresponds to `stream_executor.DnnVersionInfoProto` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct GpuDnnVersionInformation {
    /// Major version number, following [semantic versioning](https://semver.org/) conventions.
    #[prost(int32, tag = "1")]
    pub major: i32,

    /// Minor version number, following [semantic versioning](https://semver.org/) conventions.
    #[prost(int32, tag = "2")]
    pub minor: i32,

    /// Patch version number, following [semantic versioning](https://semver.org/) conventions.
    #[prost(int32, tag = "3")]
    pub patch: i32,
}

/// Version information for a GPU's runtime library. For NVIDIA GPUs, this corresponds to the CUDA runtime version.
/// For AMD GPUs, this corresponds to the ROCm runtime version.
///
/// This type corresponds to `stream_executor.RuntimeVersionProto` in [XLA](https://github.com/openxla/xla).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Message)]
pub struct GpuRuntimeVersion {
    /// Major version number, following [semantic versioning](https://semver.org/) conventions.
    #[prost(int32, tag = "1")]
    pub major: i32,

    /// Minor version number, following [semantic versioning](https://semver.org/) conventions.
    #[prost(int32, tag = "2")]
    pub minor: i32,

    /// Patch version number, following [semantic versioning](https://semver.org/) conventions.
    #[prost(int32, tag = "3")]
    pub patch: i32,
}

/// Compute capability selected for kernel compilation. The target and the physical device use different wire tags.
///
/// This type corresponds to `stream_executor.GpuComputeCapabilityProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct GpuTargetComputeCapability {
    /// Target architecture, including any requested feature extensions.
    #[prost(oneof = "GpuTargetArchitecture", tags = "1, 2, 3")]
    pub compute_capability: Option<GpuTargetArchitecture>,
}

/// Platform-specific architecture in a [`GpuTargetComputeCapability`].
#[derive(Clone, PartialEq, Eq, Hash, Oneof)]
pub enum GpuTargetArchitecture {
    /// NVIDIA CUDA target.
    #[prost(message, tag = "1")]
    Cuda(CudaComputeCapability),

    /// AMD ROCm target.
    #[prost(message, tag = "2")]
    Rocm(RocmComputeCapability),

    /// Intel oneAPI target.
    #[prost(message, tag = "3")]
    OneApi(OneApiComputeCapability),
}

/// GPU device target configuration for XLA compilation that aggregates all the information XLA needs
/// to compile and optimize code for a specific GPU device.
///
/// This type corresponds to `stream_executor.GpuTargetConfigProto`
/// in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "2, 3, 5")]
pub struct GpuTargetConfiguration {
    /// [`GpuDeviceInformation`] about the target GPU device.
    #[prost(message, optional, tag = "1")]
    pub gpu_device_information: Option<GpuDeviceInformation>,

    /// Compute capability to compile for. XLA uses the device's capability when this field is absent.
    #[prost(message, optional, tag = "9")]
    pub target_compute_capability: Option<GpuTargetComputeCapability>,

    /// Name of the GPU platform (e.g., `"CUDA"` or `"ROCm"`).
    #[prost(string, tag = "4")]
    pub platform_name: String,

    /// [`GpuRuntimeVersion`] for the runtime that is available on the target system.
    #[prost(message, optional, tag = "8")]
    pub runtime_version: Option<GpuRuntimeVersion>,

    /// Cached [`AutoTuneResults`] for the target GPU device. These results allow XLA to skip expensive auto-tuning
    /// during compilation by reusing previously determined optimal algorithm configurations.
    #[prost(message, optional, tag = "6")]
    pub autotune_results: Option<AutoTuneResults>,

    /// Human-readable description of the target GPU device, potentially containing additional metadata.
    #[prost(string, tag = "7")]
    pub device_description: String,
}

/// Configuration options for compiling a program into an executable with XLA.
///
/// This type corresponds to `CompileOptionsProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Message)]
pub struct CompilationOptions {
    /// [`Shape`]s of the computation's input arguments. Each [`Shape`] optionally specifies the memory layout for the
    /// corresponding argument. If not specified, the compiler will use potentially backend-specific default layouts.
    #[prost(message, repeated, tag = "1")]
    pub argument_layouts: Vec<Shape>,

    /// If `true`, the computation expects a single tuple argument containing all parameters.
    /// This affects how inputs are passed to the compiled executable.
    #[prost(bool, tag = "2")]
    pub parameter_is_tupled_arguments: bool,

    /// [`ExecutableCompilationOptions`] controlling how the executable is built.
    #[prost(message, optional, tag = "3")]
    pub executable_build_options: Option<ExecutableCompilationOptions>,

    /// If `true`, the compiler will produce a portable program which can later be executed on different devices.
    /// Portable executables are not specialized for specific devices and can be loaded and executed on any compatible
    /// device. This configuration option is useful for _Ahead-Of-Time (AOT)_ compilation.
    #[prost(bool, tag = "4")]
    pub compile_portable_executable: bool,

    /// XLA compilation profile version.
    #[prost(int64, tag = "5")]
    pub profile_version: i64,

    /// Serialized multi-slice configuration for distributed compilation.
    #[prost(bytes = "vec", tag = "6")]
    pub serialized_multi_slice_configuration: Vec<u8>,

    /// Environment option overrides for the compiler.
    #[prost(map = "string, message", tag = "7")]
    pub environment_option_overrides: HashMap<String, OptionOverride>,

    /// [`GpuTargetConfiguration`] for GPU compilation that specifies the target GPU architecture
    /// and capabilities when compiling for GPU backends.
    #[prost(message, optional, tag = "8")]
    pub target_config: Option<GpuTargetConfiguration>,

    /// If `true`, allows in-place modification of the input MLIR module / XLA program during compilation. This is
    /// used to run passes on the MLIR parameter without having to clone it first, thus saving memory. Additionally,
    /// it allows the compiler to deallocate the MLIR module later in the compilation process, when it is not needed
    /// anymore.
    #[prost(bool, tag = "9")]
    pub allow_in_place_mlir_modification: bool,

    /// [`Precision`] used for hardware-accelerated matrix operations.
    #[prost(enumeration = "Precision", tag = "10")]
    pub matrix_unit_operand_precision: i32,

    /// Legacy compiler variant override.
    #[deprecated]
    #[prost(string, optional, tag = "11")]
    pub compiler_variant: Option<String>,

    /// Individually defined output indices.
    #[prost(int32, repeated, tag = "12")]
    pub individually_defined_output_indices: Vec<i32>,
}

/// Statistics about the memory consumption of an executable (i.e., a compiled program).
///
/// This type corresponds to `CompiledMemoryStatsProto` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct ExecutableMemoryStatistics {
    /// Number of bytes used for storing the generated code in device memory.
    #[prost(int64, tag = "1")]
    pub device_generated_code_size_in_bytes: i64,

    /// Number of bytes used for storing the executable input buffers in device memory.
    #[prost(int64, tag = "2")]
    pub device_input_size_in_bytes: i64,

    /// Number of bytes used for storing the executable output buffers in device memory.
    #[prost(int64, tag = "3")]
    pub device_output_size_in_bytes: i64,

    /// Number of _aliased_ (i.e., re-used) bytes in device memory.
    #[prost(int64, tag = "4")]
    pub device_alias_size_in_bytes: i64,

    /// Number of bytes used for temporary buffers in device memory.
    #[prost(int64, tag = "5")]
    pub device_temporary_size_in_bytes: i64,

    /// Peak number of bytes used in device memory.
    #[prost(int64, tag = "14")]
    pub device_peak_memory_in_bytes: i64,

    /// Total memory footprint in bytes.
    #[prost(int64, tag = "15")]
    pub total_size_in_bytes: i64,

    /// Total number of allocation bytes.
    #[prost(int64, tag = "16")]
    pub total_allocation_bytes: i64,

    /// Number of allocations whose size is indefinite.
    #[prost(int64, tag = "17")]
    pub indefinite_allocations: i64,

    /// Peak heap usage before padding in bytes.
    #[prost(int64, tag = "18")]
    pub peak_unpadded_heap_bytes: i64,

    /// Number of bytes used for storing the generated code in host memory.
    #[prost(int64, tag = "7")]
    pub host_generated_code_size_in_bytes: i64,

    /// Number of bytes used for storing the executable input buffers in host memory.
    #[prost(int64, tag = "8")]
    pub host_input_size_in_bytes: i64,

    /// Number of bytes used for storing the executable output buffers in host memory.
    #[prost(int64, tag = "9")]
    pub host_output_size_in_bytes: i64,

    /// Number of _aliased_ (i.e., re-used) bytes in host memory.
    #[prost(int64, tag = "10")]
    pub host_alias_size_in_bytes: i64,

    /// Number of bytes used for temporary buffers in host memory.
    #[prost(int64, tag = "11")]
    pub host_temporary_size_in_bytes: i64,

    /// Legacy field that is an undocumented serialized proto message that is not semantically well-defined across HLO
    /// versions and is used only by one Google-internal library as of July 2025.
    #[deprecated]
    #[prost(bytes = "vec", tag = "13")]
    pub serialized_buffer_assignment: Vec<u8>,
}

/// Metadata associated with an executable (i.e., a compiled program).
///
/// This type corresponds to `PjRtExecutableMetadata` in [XLA](https://github.com/openxla/xla).
#[derive(Clone, PartialEq, Eq, Hash, Message)]
pub struct ExecutableMetadata {
    /// [`ExecutableMemoryStatistics`] for the executable.
    #[prost(message, optional, tag = "1")]
    pub memory_statistics: Option<ExecutableMemoryStatistics>,

    /// Additional platform-specific metadata associated with the executable.
    #[prost(message, optional, tag = "2")]
    pub platform_specific_metadata: Option<ProtoAny>,
}

/// Configuration options for a profiling session created through the PJRT profiler extension.
///
/// This type corresponds to `ProfileOptions` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/profiler_options.proto).
#[derive(Clone, PartialEq, Message)]
pub struct ProfileOptions {
    /// Version number used to determine whether default values should be applied to newly added fields.
    /// Clients should set this to the latest version they support so that the profiler can correctly interpret
    /// the remaining fields.
    #[prost(uint32, tag = "5")]
    pub version: u32,

    /// Type of device to profile.
    #[prost(enumeration = "ProfileDeviceType", tag = "6")]
    pub device_type: i32,

    /// Boolean flag indicating whether to include dataset operations in the trace. Defaults to `false` if not provided.
    #[prost(bool, tag = "1")]
    pub include_dataset_operations: bool,

    /// Host (i.e., CPU) tracing level:
    ///  - **Level `0`:** Disables host traces.
    ///  - **Level `1`:** Enables tracing of only user instrumented (or default) _TraceMe_.
    ///    This is the default value, if not provided.
    ///  - **Level `2`:** Enables tracing of all level 1 _TraceMe(s)_ and instrumented high level program execution
    ///    details (e.g., expensive XLA operations, etc.).
    ///  - **Level `3`:** Enables tracing of all level 2 _TraceMe(s)_ and more verbose (i.e., low-level) program
    ///    execution details (e.g., including cheap XLA operations, etc.).
    #[prost(uint32, tag = "2")]
    pub host_tracing_level: u32,

    /// Device (e.g., GPU or TPU) tracing level:
    ///   - **Level `0`:** Disables device traces.
    ///   - **Level `1`:** Enables device traces.
    ///
    /// More levels might be defined for specific device types (i.e., backends) for controlling the trace verbosity.
    #[prost(uint32, tag = "3")]
    pub device_tracing_level: u32,

    /// Python function call tracing level. Level `0` disables Python tracing, and higher levels increase verbosity.
    #[prost(uint32, tag = "4")]
    pub python_tracing_level: u32,

    /// Boolean flag indicating whether to serialize the HLO proto when XLA is used.
    #[prost(bool, tag = "7")]
    pub enable_hlo_proto: bool,

    /// Local profiler start timestamp in nanoseconds since the UNIX epoch.
    #[prost(uint64, tag = "8")]
    pub start_timestamp_ns: u64,

    /// Profiling duration in milliseconds. A value of `0` (the default) means that profiling will continue until
    /// explicitly interrupted.
    #[prost(uint64, tag = "9")]
    pub duration_ms: u64,

    /// Directory in which to save the profiling data (defaults to not saving the data, if not specified).
    #[prost(string, tag = "10")]
    pub repository_path: String,

    /// Trace options that control host-side trace filtering.
    #[prost(message, optional, tag = "11")]
    pub trace_options: Option<ProfileTraceOptions>,

    /// Advanced configuration key-value pairs for backend-specific or experimental profiler settings.
    #[prost(map = "string, message", tag = "12")]
    pub advanced_configuration: HashMap<String, ProfileAdvancedConfigurationValue>,

    /// Boolean flag indicating whether to raise an error if the profiler fails to start
    /// (as opposed to silently ignoring the failure).
    #[prost(bool, tag = "13")]
    pub raise_error_on_start_failure: bool,

    /// Profiling session identifier. When set, this is used as a subdirectory name under
    /// [`ProfileOptions::repository_path`] for storing the profiling data.
    #[prost(string, tag = "14")]
    pub session_id: String,

    /// Optional hostname override to use for naming the profiling output file in [`ProfileOptions::repository_path`].
    /// If not specified, the actual hostname will be used.
    #[prost(string, tag = "15")]
    pub override_hostname: String,

    /// If `true`, programmatic replay uses multiple profiling passes.
    #[prost(bool, tag = "16")]
    pub enable_multipass: bool,
}

/// Device type to profile.
///
/// This type corresponds to `ProfileOptions.DeviceType` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/profiler_options.proto).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum ProfileDeviceType {
    /// Unknown or unspecified device type.
    Unspecified = 0,

    /// Profile CPU operations.
    Cpu = 1,

    /// Profile CPU and GPU operations.
    Gpu = 2,

    /// Profile CPU and TPU operations.
    Tpu = 3,

    /// Profile CPU and pluggable device (i.e., a custom PJRT plugin backend) operations.
    PluggableDevice = 4,
}

/// Trace options that control host-side trace filtering.
///
/// This type corresponds to `ProfileOptions.TraceOptions` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/profiler_options.proto).
#[derive(Clone, PartialEq, Message)]
pub struct ProfileTraceOptions {
    /// Filter mask for _TraceMe_ events. If this mask is set, a _TraceMe_ event will be recorded if it passes the
    /// filter. Only the lowest 32 bits of the mask are used. The higher 32 bits are reserved and will be ignored.
    #[prost(uint64, tag = "1")]
    pub host_trace_me_filter_mask: u64,
}

/// Value in a [`ProfileOptions`] advanced configuration map entry.
///
/// This type corresponds to `ProfileOptions.AdvancedConfigValue` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/profiler_options.proto).
#[derive(Clone, PartialEq, Message)]
pub struct ProfileAdvancedConfigurationValue {
    /// Configuration value.
    #[prost(oneof = "ProfileAdvancedConfigurationValueKind", tags = "1, 2, 3")]
    pub value: Option<ProfileAdvancedConfigurationValueKind>,
}

/// Kind of value stored in a [`ProfileAdvancedConfigurationValue`].
///
/// This type corresponds to `ProfileOptions.AdvancedConfigValue.value` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/profiler_options.proto).
#[derive(Clone, PartialEq, Oneof)]
pub enum ProfileAdvancedConfigurationValueKind {
    /// String configuration value.
    #[prost(string, tag = "1")]
    StringValue(String),

    /// Boolean configuration value.
    #[prost(bool, tag = "2")]
    BoolValue(bool),

    /// 64-bit integer configuration value.
    #[prost(int64, tag = "3")]
    Int64Value(i64),
}

/// Top-level container for the results of one or more profiling sources. An [`XSpace`] holds one or more [`XPlane`]s,
/// each representing traces from a different profiling source (e.g., a CPU host, a GPU device, or a backend-specific
/// tracer).
///
/// This type corresponds to `XSpace` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
pub struct XSpace {
    /// Parallel [`XPlane`]s from different profiling sources.
    #[prost(message, repeated, tag = "1")]
    pub planes: Vec<XPlane>,

    /// Errors that were raised during [`XPlane`] generation.
    #[prost(string, repeated, tag = "2")]
    pub errors: Vec<String>,

    /// Warnings that were logged during [`XPlane`] generation.
    #[prost(string, repeated, tag = "3")]
    pub warnings: Vec<String>,

    /// Hostnames from which the [`XPlane`]s were generated.
    #[prost(string, repeated, tag = "4")]
    pub hostnames: Vec<String>,
}

/// Container of multiple parallel timelines (i.e., [`XLine`]s), generated by a profiling source, or by post-processing
/// one or more [`XPlane`]s. A plane represents traces from a specific source (e.g., a CPU host, a GPU device, or a
/// backend-specific tracer), represented as parallel timelines (i.e., [`XLine`]s), [`XEventMetadata`], and
/// [`XStatMetadata`] that are shared across all events within the plane.
///
/// This type corresponds to `XPlane` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
pub struct XPlane {
    /// Unique identifier for this [`XPlane`] within its parent [`XSpace`].
    #[prost(int64, tag = "1")]
    pub id: i64,

    /// Name of this [`XPlane`] (e.g., `"/host:CPU"`, `"/device:GPU:0"`).
    #[prost(string, tag = "2")]
    pub name: String,

    /// Parallel timelines that grouped in this [`XPlane`]. Note that [`XLine`]s with the same [`XLine::id`] represent
    /// the same timeline across different time ranges.
    #[prost(message, repeated, tag = "3")]
    pub lines: Vec<XLine>,

    /// [`XEvent`] metadata, keyed by [`XEventMetadata::id`]. This map should be used for [`XEvent`]s that share the
    /// same ID over the whole [`XPlane`].
    #[prost(map = "int64, message", tag = "4")]
    pub event_metadata: HashMap<i64, XEventMetadata>,

    /// [`XStat`] metadata, keyed by [`XStatMetadata::id`]. This map should be used for [`XStat`]s that share the
    /// same ID over the whole [`XPlane`].
    #[prost(map = "int64, message", tag = "5")]
    pub stat_metadata: HashMap<i64, XStatMetadata>,

    /// [`XStat`]s associated with this [`XPlane`] as a whole (e.g., device capabilities or configuration).
    #[prost(message, repeated, tag = "6")]
    pub stats: Vec<XStat>,
}

/// Timeline within an [`XPlane`] that contains a sequence of [`XEvent`]s. Each line represents a logical thread,
/// stream, or activity timeline. [`XEvent`] on a line should not partially overlap but may be nested (i.e., one event
/// may be fully contained within another).
///
/// This type corresponds to `XLine` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
#[prost(reserved = "5, 6, 7, 8")]
pub struct XLine {
    /// Identifier for this [`XLine`] within its parent [`XPlane`]. [`XLine`]s with the same ID across different time
    /// ranges represent the same timeline.
    #[prost(int64, tag = "1")]
    pub id: i64,

    /// Display identifier for this [`XLine`]. [`XLine`]s with the same display ID are grouped in the same row in trace
    /// viewers.
    #[prost(int64, tag = "10")]
    pub display_id: i64,

    /// Name of this [`XLine`].
    #[prost(string, tag = "2")]
    pub name: String,

    /// Display name of this [`XLine`] that is shown in trace viewers. If not specified, [`XLine::name`] will be used.
    #[prost(string, tag = "11")]
    pub display_name: String,

    /// Start time of this [`XLine`] in nanoseconds since the UNIX epoch.
    #[prost(int64, tag = "3")]
    pub timestamp_ns: i64,

    /// Profiling duration of this [`XLine`] in picoseconds.
    #[prost(int64, tag = "9")]
    pub duration_ps: i64,

    /// [`XEvent`]s on this [`XLine`], ordered by start time. Events should not partially overlap but can be nested.
    #[prost(message, repeated, tag = "4")]
    pub events: Vec<XEvent>,
}

/// Discrete timed operation on an [`XLine`] timeline.
///
/// This type corresponds to `XEvent` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
pub struct XEvent {
    /// ID of the [`XEventMetadata`] associated with this [`XEvent`] in the parent [`XPlane`]'s
    /// [`XPlane::event_metadata`] map.
    #[prost(int64, tag = "1")]
    pub metadata_id: i64,

    /// Timing data for this [`XEvent`].
    #[prost(oneof = "XEventData", tags = "2, 5")]
    pub data: Option<XEventData>,

    /// Duration of this [`XEvent`] in picoseconds. A value of `0` indicates an instant event.
    #[prost(int64, tag = "3")]
    pub duration_ps: i64,

    /// [`XStat`]s associated with this [`XEvent`].
    #[prost(message, repeated, tag = "4")]
    pub stats: Vec<XStat>,
}

/// Timing data for an [`XEvent`].
///
/// This type corresponds to `XEvent.data` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Oneof)]
pub enum XEventData {
    /// Start time of the event in picoseconds, as an offset from the parent [`XLine`]'s [`XLine::timestamp_ns`].
    #[prost(int64, tag = "2")]
    OffsetPs(i64),

    /// Number of occurrences of this event that is used when events are aggregated.
    #[prost(int64, tag = "5")]
    OccurrenceCount(i64),
}

/// Named value associated with an [`XEvent`] or an [`XPlane`] (e.g., a performance counter value, a metric computed
/// by a formula applied over nested [`XEvent`]s and their [`XStat`]s, etc.).
///
/// This type corresponds to `XStat` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
pub struct XStat {
    /// ID of the [`XStatMetadata`] associated with this [`XStat`] in the parent [`XPlane`]'s
    /// [`XPlane::stat_metadata`] map.
    #[prost(int64, tag = "1")]
    pub metadata_id: i64,

    /// Value of this [`XStat`].
    #[prost(oneof = "XStatValue", tags = "2, 3, 4, 5, 6, 7")]
    pub value: Option<XStatValue>,
}

/// Value stored in an [`XStat`].
///
/// This type corresponds to `XStat.value` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Oneof)]
pub enum XStatValue {
    /// Double-precision floating-point value.
    #[prost(double, tag = "2")]
    DoubleValue(f64),

    /// Unsigned 64-bit integer value.
    #[prost(uint64, tag = "3")]
    Uint64Value(u64),

    /// Signed 64-bit integer value.
    #[prost(int64, tag = "4")]
    Int64Value(i64),

    /// String value.
    #[prost(string, tag = "5")]
    StrValue(String),

    /// Raw bytes value.
    #[prost(bytes, tag = "6")]
    BytesValue(Vec<u8>),

    /// Reference to an [`XStatMetadata`] entry by ID that can be used to look up the metadata in the
    /// parent [`XPlane`]'s [`XPlane::stat_metadata`] map. The string value is stored in the referenced
    /// [`XStatMetadata::name`].
    #[prost(uint64, tag = "7")]
    RefValue(u64),
}

/// Metadata associated with one or more [`XEvent`]s.
///
/// This type corresponds to `XEventMetadata` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
pub struct XEventMetadata {
    /// Unique identifier for this [`XEvent`] metadata within the parent [`XPlane`]'s [`XPlane::event_metadata`] map.
    #[prost(int64, tag = "1")]
    pub id: i64,

    /// Name of the [`XEvent`].
    #[prost(string, tag = "2")]
    pub name: String,

    /// Display name of this [`XEvent`] that is shown in trace viewers. If not specified, [`XEventMetadata::name`]
    /// will be used.
    #[prost(string, tag = "4")]
    pub display_name: String,

    /// Additional metadata in a serialized format (e.g., a nested Protobuf message).
    #[prost(bytes = "vec", tag = "3")]
    pub metadata: Vec<u8>,

    /// [`XStat`]s that are constant across all [`XEvent`]s with [`XEvent::metadata_id`] that matches this
    /// [`XEventMetadata`]'s [`XEventMetadata::id`].
    #[prost(message, repeated, tag = "5")]
    pub stats: Vec<XStat>,

    /// IDs of child [`XEventMetadata`] instances in the parent [`XPlane`]'s [`XPlane::event_metadata`] map.
    #[prost(int64, repeated, tag = "6")]
    pub child_id: Vec<i64>,
}

/// Metadata associated with one or more [`XStat`]s.
///
/// This type corresponds to `XStatMetadata` in
/// [TSL](https://github.com/google/tsl/blob/main/tsl/profiler/protobuf/xplane.proto).
#[derive(Clone, PartialEq, Message)]
pub struct XStatMetadata {
    /// Unique identifier for this [`XStat`] metadata within the parent [`XPlane`]'s [`XPlane::stat_metadata`] map.
    #[prost(int64, tag = "1")]
    pub id: i64,

    /// Name of the [`XStat`] that should ideally be kept short for efficiency reasons as it may appear multiple times.
    #[prost(string, tag = "2")]
    pub name: String,

    /// Description of the [`XStat`] that may be long.
    #[prost(string, tag = "3")]
    pub description: String,
}

/// Runtime ABI version descriptor for PJRT.
///
/// This type corresponds to `PjRtRuntimeAbiVersionProto` in
/// [XLA](https://github.com/openxla/xla/blob/main/xla/pjrt/proto/pjrt_abi_version.proto).
#[derive(Clone, PartialEq, Message)]
pub struct RuntimeAbiVersion {
    /// Platform identifier associated with this runtime ABI version.
    #[prost(uint64, tag = "1")]
    pub platform: u64,

    /// Serialized ABI version payload interpreted by the corresponding platform implementation.
    #[prost(bytes = "vec", tag = "2")]
    pub version: Vec<u8>,
}

/// Executable ABI version descriptor for PJRT.
///
/// This type corresponds to `PjRtExecutableAbiVersionProto` in
/// [XLA](https://github.com/openxla/xla/blob/main/xla/pjrt/proto/pjrt_abi_version.proto).
#[derive(Clone, PartialEq, Message)]
pub struct ExecutableAbiVersion {
    /// Platform identifier associated with this executable ABI version.
    #[prost(uint64, tag = "1")]
    pub platform: u64,

    /// Serialized ABI version payload interpreted by the corresponding platform implementation.
    #[prost(bytes = "vec", tag = "2")]
    pub version: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_cpu_topology_target_machine_options() {
        // Field 4 was retired. The target machine description is a nested message at field 5.
        let bytes = [0x2a, 0x09, 0x0a, 0x01, b't', 0x12, 0x01, b'c', 0x1a, 0x01, b'f'];
        let topology = CpuTopology::decode(bytes.as_slice()).unwrap();
        assert_eq!(
            topology.target_machine_options,
            Some(CpuTargetMachineOptions { triple: "t".to_string(), cpu: "c".to_string(), features: "f".to_string() }),
        );
        assert_eq!(topology.encode_to_vec(), bytes);
    }

    #[test]
    fn test_shape_unsigned_fp8_element_type() {
        let bytes = [0x10, 37];
        let shape = Shape::decode(bytes.as_slice()).unwrap();
        assert_eq!(shape.element_type(), BufferType::F8E5M3FNU);
        assert_eq!(shape.encode_to_vec(), bytes);
    }

    #[test]
    fn test_op_metadata_scheduler_cost() {
        let bytes = [0xad, 0x01, 0x00, 0x00, 0x20, 0x40, 0xb2, 0x01, 0x04, b'P', b'G', b'L', b'E'];
        let metadata = OpMetadata::decode(bytes.as_slice()).unwrap();
        assert_eq!(metadata.scheduler_cost_us, 2.5);
        assert_eq!(metadata.scheduler_cost_source, "PGLE");
        assert_eq!(metadata.encode_to_vec(), bytes);
    }

    #[test]
    fn test_debug_options_optional_fields() {
        // Explicit false values and enum selections must survive wire decoding and re-encoding.
        let bytes = [
            0x98, 0x22, 0x13, 0xa0, 0x22, 0x00, 0xa8, 0x22, 0x01, 0xe0, 0x22, 0x02, 0xea, 0x23, 0x01, 0x14, 0xb8, 0x24,
            0x01, 0x88, 0x25, 0x03, 0x90, 0x25, 0x00, 0xda, 0x25, 0x02, 0x04, 0x06, 0xe0, 0x25, 0x01,
        ];
        let options = DebugOptions::decode(bytes.as_slice()).unwrap();
        assert_eq!(options.xla_autotuner_preferred_backend(), AutoTuneBackend::TensorIr);
        assert_eq!(options.xla_cpu_mock_custom_calls, Some(false));
        assert_eq!(options.xla_gpu_experimental_early_exit(), EarlyExitPoint::AfterConfigAssignment);
        assert_eq!(
            options.xla_gpu_experimental_deterministic_ops_triton(),
            DeterministicOperationsTritonMode::Unchecked,
        );
        assert_eq!(options.xla_config_assigner_backends, vec![AutoTuneBackend::CudnnFission as i32]);
        assert_eq!(options.xla_fail_on_autotune_cache_miss, Some(true));
        assert_eq!(options.xla_gpu_experimental_temp_buffer_mode(), TempBufferMode::IsolateTempsFromNonDonatedOutputs);
        assert_eq!(options.xla_cpu_aot_emit_shared_object, Some(false));
        assert_eq!(
            options.xla_experimental_tiling_options().collect::<Vec<_>>(),
            vec![ExperimentalTilingOption::Gather, ExperimentalTilingOption::Scatter],
        );
        assert_eq!(options.xla_gpu_ragged_all_to_all_impl(), RaggedAllToAllImplementation::DeviceKernel);
        assert_eq!(options.encode_to_vec(), bytes);
        assert_eq!(DebugOptions::default().encode_to_vec(), Vec::<u8>::new());
    }

    #[test]
    fn test_auto_tune_gemm_key_algorithm() {
        // The exact cuBLASLt algorithm is carried inside GEMM field 4, separate from the legacy algorithm index.
        let bytes = [0x18, 0x01, 0x22, 0x07, 0x08, 0x82, 0x01, 0x12, 0x02, 0x08, 0x07];
        let key = AutoTuneGemmKey::decode(bytes.as_slice()).unwrap();
        assert!(key.unfuse_fp8_output);
        let algorithm = key.algorithm_proto.unwrap();
        assert_eq!(algorithm.library_version, 130);
        assert_eq!(
            algorithm.algorithm,
            Some(BlasLtMatmulAlgorithmKind::CublasLt(CublasLtMatmulAlgorithm {
                algorithm_id: 7,
                ..Default::default()
            })),
        );
        assert_eq!(key.encode_to_vec(), bytes);
    }

    #[test]
    fn test_auto_tune_result_backend_configuration() {
        // The backend configuration variant must be included in the parent message's oneof tag inventory.
        let bytes = [0x9a, 0x01, 0x03, 0x0a, 0x01, b'b'];
        let result = AutoTuneResult::decode(bytes.as_slice()).unwrap();
        assert_eq!(
            result.key,
            Some(AutoTuneResultKey::Other(AutoTuneBackendConfigurationKey { name: "b".to_string(), config: None })),
        );
        assert_eq!(result.encode_to_vec(), bytes);
    }

    #[test]
    fn test_gpu_device_information_one_api_and_memory() {
        let bytes = [
            0xb2, 0x01, 0x06, 0x0a, 0x02, b'x', b'e', 0x18, 0x0f, 0xf8, 0x02, 0x80, 0x20, 0x80, 0x03, 0x01, 0x88, 0x03,
            0x02, 0x90, 0x03, 0x00,
        ];
        let information = GpuDeviceInformation::decode(bytes.as_slice()).unwrap();
        assert_eq!(
            information.compute_capability,
            Some(GpuComputeCapability::OneApiComputeCapability(OneApiComputeCapability {
                architecture: "xe".to_string(),
                generation: Some(15),
            })),
        );
        assert_eq!(information.oversized_shared_memory_per_block_in_bytes, 4096);
        assert!(information.confidential_computing_enabled);
        assert_eq!(information.locality_domain_count, 2);
        assert_eq!(information.memory_bus_width_in_bits, Some(0));
        assert_eq!(information.encode_to_vec(), bytes);
    }

    #[test]
    fn test_gpu_target_configuration_compute_capability() {
        // The compilation target can request accelerated CUDA features independently of the physical device.
        let bytes = [0x4a, 0x06, 0x0a, 0x04, 0x08, 0x0a, 0x18, 0x02];
        let target = GpuTargetConfiguration::decode(bytes.as_slice()).unwrap();
        assert_eq!(
            target.target_compute_capability,
            Some(GpuTargetComputeCapability {
                compute_capability: Some(GpuTargetArchitecture::Cuda(CudaComputeCapability {
                    major: 10,
                    minor: 0,
                    feature_extension: CudaFeatureExtension::AcceleratedFeatures as i32,
                })),
            }),
        );
        assert_eq!(target.encode_to_vec(), bytes);
    }

    #[test]
    fn test_executable_memory_statistics_totals() {
        let bytes = [0x78, 0x80, 0x08, 0x80, 0x01, 0x80, 0x08, 0x88, 0x01, 0x01, 0x90, 0x01, 0x80, 0x04];
        let statistics = ExecutableMemoryStatistics::decode(bytes.as_slice()).unwrap();
        assert_eq!(statistics.total_size_in_bytes, 1024);
        assert_eq!(statistics.total_allocation_bytes, 1024);
        assert_eq!(statistics.indefinite_allocations, 1);
        assert_eq!(statistics.peak_unpadded_heap_bytes, 512);
        assert_eq!(statistics.encode_to_vec(), bytes);
    }

    #[test]
    fn test_profile_options_enable_multipass() {
        let bytes = [0x80, 0x01, 0x01];
        let options = ProfileOptions::decode(bytes.as_slice()).unwrap();
        assert!(options.enable_multipass);
        assert_eq!(options.encode_to_vec(), bytes);
    }
}
