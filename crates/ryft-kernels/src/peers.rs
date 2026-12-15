//! Kernel definitions for groups of devices that share inputs or exchange outputs.
//!
//! Each device supplies the same sequence of local input types. All inputs must be ready before any device starts and
//! remain immutable until all devices finish. The position of a device in the group determines its rank.
//!
//! Use `#[input(gather = local, ranks = 4)]` in a [`kernel`](ryft_macros::kernel) to read four devices' inputs as one
//! array. The first axis contains each device's rows in rank order. Each device receives the complete gathered array as
//! its first result, followed by the declared outputs. The group size defaults to two and can be as large as eight.
//! Without staging, each remote input must be copied before its first use. For example, a backend can multiply local
//! rows during the copy if the remaining products write disjoint output rows.
//!
//! Use `#[input(sum = local, ranks = 4)]` to read the elementwise sum of all four inputs, including this device's own
//! contribution. The sum has the same shape and element type as `local`. Both `I32` and `U32` sums wrap modulo 2³². A
//! sum is the only peer binding in its kernel. The kernel returns only its declared outputs.
//!
//! Use `#[output(multicast, ranks = 4, ...)]` to give every device the results from all four devices. The declared
//! shape describes one device's shard. Each device writes only its own rows. No program can read the output during the
//! call. After all devices finish successfully, each receives the shards concatenated along the first axis in rank
//! order. Other outputs stay local. A multicast output must be the only peer binding.
//!
//! A pair of devices can also use `peer = local` on a read-only input and `peer` on a write-only output. The named
//! input determines the full array type. Each reference can independently select a window. A peer output is written
//! directly into a separate buffer on the other device. Neither body can read it. Once both devices finish, each
//! receives its local outputs together with the peer outputs produced by the other device.
//!
//! On a pair, add `chunk_elements` to any number of peer inputs or to a single gathered input to request
//! [bounded staging](PeerStaging) during execution. A program may use local copies if the other device has finished
//! publishing every chunk in all its staged windows. Otherwise, it reads the immutable inputs directly. Both paths
//! produce the same values as the host interpreter.
//!
//! ```rust
//! use ryft_core::{Array, ArrayType, DataType};
//! use ryft_macros::kernel;
//!
//! #[kernel(crate = "ryft_kernels")]
//! fn difference(
//!     #[input(data_type = F32, rank = 1)] local: &Array,
//!     #[input(peer = local)] remote: &Array,
//!     #[output(data_type = F32, shape = [local.shape()[0]])] output: &mut Array,
//! ) {
//!     output.store(local.load() - remote.load());
//! }
//!
//! let kernel = difference::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
//! let first = Array::vector(vec![1f32, 5.]).unwrap();
//! let second = Array::vector(vec![3f32, 2.]).unwrap();
//! let [left, right] = kernel.interpret([&[first], &[second]], 1).unwrap();
//! assert_eq!(left, [Array::vector(vec![-2f32, 3.]).unwrap()]);
//! assert_eq!(right, [Array::vector(vec![2f32, -3.]).unwrap()]);
//! ```

use std::mem::swap;

use serde::{Deserialize, Deserializer, Serialize};

use ryft_core::macros::check_count;
use ryft_core::programs::serialization::deserialize_bounded_records;
use ryft_core::{
    Add, Array, ArrayAddressing, ArrayType, DataType, Memory, ProgramError, ReferenceAccessMode, TypeError, Typed,
};

use crate::calls::{KernelDefinition, KernelError};
use crate::grids::{GridError, GridExecution};
use crate::initialization::DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
use crate::mappings::BoundaryPolicy;
use crate::validation::KernelParameterAccess;

/// A parameter that exchanges data with other devices. Indices count all parameters in declaration order, including
/// outputs, starting at zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PeerBinding {
    /// Read the other device's local input at `source` through the window of `parameter`.
    Input { parameter: usize, source: usize },

    /// Read the other device's input at `source`, using a [staged copy](PeerStaging) when available. Each producer
    /// copies `chunk_elements` consecutive elements.
    StagedInput { parameter: usize, source: usize, chunk_elements: usize },

    /// Read every device's input at `source` in rank order along the first axis. With [`None`], a program can run once
    /// all shards it reads are available. Each submission must finish all copies before returning the gathered array,
    /// even if some rows are unused. A pair can use `Some(chunk_elements)` to publish [chunks](PeerStaging) during
    /// execution. The gathered array precedes the declared outputs.
    GatheredInput { parameter: usize, source: usize, chunk_elements: Option<usize> },

    /// Read the elementwise sum of all devices' inputs at `source` through the window of `parameter`. Both
    /// [`DataType::I32`] and [`DataType::U32`] use addition modulo 2³². This binding supplies no extra result.
    SummedInput { parameter: usize, source: usize },

    /// Write the output at `parameter` into a separate buffer owned by the other device.
    Output { parameter: usize },

    /// Write this device's shard at `parameter` to every device. The [published result](PeerKernel::multicast_output)
    /// combines the shards in rank order in the same output slot. Each device owns a disjoint range of rows on all
    /// devices. The result becomes readable only after every device has finished writing successfully.
    MulticastOutput { parameter: usize },
}

impl PeerBinding {
    /// Returns the index of the parameter that exchanges data with other devices.
    pub const fn parameter(&self) -> usize {
        match self {
            Self::Input { parameter, .. }
            | Self::StagedInput { parameter, .. }
            | Self::GatheredInput { parameter, .. }
            | Self::SummedInput { parameter, .. }
            | Self::Output { parameter }
            | Self::MulticastOutput { parameter } => *parameter,
        }
    }
}

/// Storage and publication bounds for one immutable peer input, derived by [`PeerKernel::new`].
///
/// Each device copies its local source into disjoint storage on the other device. Each chunk has one writer that
/// publishes a 32-bit flag after the copy. A consumer checks all [staged inputs](PeerKernel::staged_inputs) once. It
/// reads the copies only when it observes publication of every chunk in all its windows. Otherwise it reads directly
/// from the peer. The flags for incoming chunks start clear before either launch and can be reset only after both
/// devices finish. For a gather, the local shard is already available before either launch. These rules allow either
/// device to complete even if the other has yet to start. A backend must order the data writes before publication and
/// the reads after observing publication. If it uses multiple virtual addresses for the same storage, it must also
/// establish visibility across the mappings.
///
/// The grid must have at least one axis, all parallel with positive extents. The array and windows must have positive
/// rank. Each window starts at a multiple of its extent on every axis and each contiguous run of elements in the window
/// covers complete chunks. Both the number of elements per chunk and the number of chunks per window must be powers of
/// two. Each source must partition exactly into such windows, even when a [gather](PeerBinding::GatheredInput) makes
/// both sources visible through one parameter. The counts and storage sizes below cover one source. The total data and
/// total flag storage must each fit in a host array. The combined count of producers and consumers must fit in `usize`.
/// A backend may impose additional resource limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerStaging {
    /// Physical parameter whose window controls the publication check.
    parameter: usize,

    /// Local input copied to the peer.
    source: usize,

    /// Whether the staged copy and the local source together form the first result.
    gathered: bool,

    /// Number of consecutive elements copied per producer.
    chunk_elements: usize,

    /// Total number of producers on each device.
    chunks: usize,

    /// Shape of the publication map, including both shards for a gather.
    flag_shape: Vec<usize>,

    /// Shape of the flags checked by one consumer.
    flag_block: Vec<usize>,

    /// Bytes occupied by one source.
    data_bytes: usize,
}

impl PeerStaging {
    /// Checks the mapping after validating both input indices and their array types.
    fn new(
        definition: &KernelDefinition,
        parameter: usize,
        source: usize,
        chunk_elements: usize,
        gathered: bool,
    ) -> Result<Self, KernelError> {
        let operation = definition.operation();
        let grid = operation.grid();
        if grid.rank() == 0
            || grid
                .axes()
                .iter()
                .any(|axis| axis.execution() != GridExecution::Parallel || axis.extent().value() == Some(0))
        {
            return Err(TypeError::invalid("peer staging requires an explicit grid of nonempty parallel axes").into());
        }

        let input = &operation.parameters()[parameter];
        let array = input.r#type();
        let dimensions = array.static_dimensions().unwrap();
        let mapping = input.mapping();
        let block = mapping.block_shape();

        // Tiling proves that each start is a multiple of the corresponding block extent. Repeated reads of the same
        // window are allowed.
        if block.is_empty()
            || mapping.boundary_policy() != BoundaryPolicy::InBounds
            || !mapping.has_complete_tiles(grid, &dimensions)
        {
            return Err(TypeError::invalid("peer staging requires aligned in-bounds windows").into());
        }

        if !chunk_elements.is_power_of_two() {
            return Err(TypeError::invalid("peer staging requires a power of two for `chunk_elements`").into());
        }

        // A window spanning both ranks could read an unpublished copy even on the direct fallback path. Check each
        // contiguous run separately. A 2 x 4 window in a matrix with eight columns has eight elements, but covers only
        // half of each of two eight-element chunks.
        let shard = operation.parameters()[source].r#type();
        let axis = block.iter().zip(&dimensions).rposition(|(size, extent)| size != extent).unwrap_or(0);
        let run = block[axis..].iter().product::<usize>();
        if !run.is_multiple_of(chunk_elements)
            || block.iter().enumerate().any(|(i, &size)| !shard.dimension(i).value().unwrap().is_multiple_of(size))
        {
            return Err(TypeError::invalid("peer staging requires complete chunks and windows").into());
        }

        // Collapse the last tiled axis and all complete trailing axes into one axis counted in chunks. The remaining
        // axes retain their original strides in rows of flags, including the gaps between runs.
        let mut flag_shape = dimensions[..axis].to_vec();
        flag_shape.push(dimensions[axis..].iter().product::<usize>() / chunk_elements);
        let mut flag_block = block[..axis].to_vec();
        flag_block.push(run / chunk_elements);
        if !flag_block.iter().product::<usize>().is_power_of_two() {
            return Err(TypeError::invalid("peer staging requires a power of two for chunks per window").into());
        }

        let addressing = ArrayAddressing::new(shard.into_owned())?;
        let chunks = addressing.element_count() / chunk_elements;
        let data_bytes = addressing.storage_byte_len();

        Ok(Self { parameter, source, gathered, chunk_elements, chunks, flag_shape, flag_block, data_bytes })
    }

    /// Returns the physical index of the staged peer input.
    #[inline]
    pub fn parameter(&self) -> usize {
        self.parameter
    }

    /// Returns the physical index of the local input copied to the other device.
    #[inline]
    pub fn source(&self) -> usize {
        self.source
    }

    /// Returns whether the staged parameter reads both sources and supplies the first result on each device.
    #[inline]
    pub fn is_gathered(&self) -> bool {
        self.gathered
    }

    /// Returns the number of shards in the consumer's input and publication map. A gather includes both the local and
    /// remote shards. Ordinary staging exposes only the remote shard.
    #[inline]
    pub fn shards(&self) -> usize {
        if self.gathered { 2 } else { 1 }
    }

    /// Returns the number of consecutive elements copied by each producer.
    #[inline]
    pub fn chunk_elements(&self) -> usize {
        self.chunk_elements
    }

    /// Returns the number of copy chunks and publication flags per source.
    #[inline]
    pub fn chunks(&self) -> usize {
        self.chunks
    }

    /// Returns the row-major shape of the publication map and the block of flags checked by a consumer. Use the leading
    /// block indices of the input window up to the rank of the map. For example, a `[2, 4]` window of a `[4, 8]` array
    /// with two elements per chunk checks a `[2, 2]` block of a `[4, 4]` map.
    #[inline]
    pub fn flag_layout(&self) -> (&[usize], &[usize]) {
        (&self.flag_shape, &self.flag_block)
    }

    /// Returns the number of flags that cover one complete input window.
    #[inline]
    pub fn window_chunks(&self) -> usize {
        self.flag_block.iter().product()
    }

    /// Returns the number of elements copied to the other device.
    #[inline]
    pub fn elements(&self) -> usize {
        self.chunks * self.chunk_elements
    }

    /// Returns the required storage in bytes for one device's copy of the peer input.
    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.data_bytes
    }

    /// Returns the storage in bytes for the publication flags of one source.
    #[inline]
    pub fn flag_bytes(&self) -> usize {
        self.chunks * size_of::<u32>()
    }

    /// Checks the launch and storage bounds across all inputs. Each producer copies one chunk of one source. A gather
    /// reserves space and flags for both shards but needs no producer for the local shard.
    fn validate_bounds(inputs: &[Self], consumers: usize) -> Result<(), KernelError> {
        inputs
            .iter()
            .try_fold(consumers, |count, input| count.checked_add(input.chunks))
            .ok_or(GridError::ProgramCountOverflow)?;

        let bounds = inputs.iter().try_fold((0usize, 0usize, 0usize), |(data, flags, window), input| {
            let data = data.checked_add(input.data_bytes.checked_mul(input.shards())?)?;
            let flags = flags.checked_add(input.chunks.checked_mul(input.shards())?)?;
            let window = window.checked_add(input.window_chunks())?;
            Some((data, flags, window))
        });
        let limit = isize::MAX as usize;
        if !bounds
            .is_some_and(|(data, flags, window)| data <= limit && flags <= limit / size_of::<u32>() && window <= flags)
        {
            return Err(TypeError::invalid("peer staging storage exceeds the host array limit").into());
        }

        Ok(())
    }
}

/// A call with one portable program and a mapping of peer references to buffers on other devices.
///
/// The mapping and rank count are part of the call's identity. Compilers and runtimes must keep them alongside the
/// [`KernelDefinition`] when caching or restoring a call. The ordinary definition alone describes only the body with
/// all its inputs supplied explicitly.
///
/// Serialization includes the versioned [kernel source](crate::serialization::KernelSource), bindings and rank count.
/// Pairs omit the rank count. Deserialization checks the call through [`Self::new_with_ranks`] and recomputes the local
/// signature. Device ordinals, addresses and runtime resources stay with the launcher.
#[derive(Clone, Debug, Serialize)]
pub struct PeerKernel {
    /// The physical program on each device.
    definition: KernelDefinition,

    /// Input and output bindings, sorted by physical parameter index.
    peers: Vec<PeerBinding>,

    /// Number of devices that execute the same definition.
    #[serde(skip_serializing_if = "PeerKernel::is_pair")]
    ranks: usize,

    /// Physical parameter indices and byte counts, computed once for repeated uploads in local input order.
    #[serde(skip)]
    local: Vec<(usize, usize)>,

    /// Physical indices of the gathered input and its local source, when present.
    #[serde(skip)]
    gathered_input: Option<(usize, usize)>,

    /// Physical index of the multicast output and the type each device receives after all writers finish.
    #[serde(skip)]
    multicast_output: Option<(usize, ArrayType)>,

    /// Copy and flag bounds derived from each staged input's mapping in physical parameter order.
    #[serde(skip)]
    staged_inputs: Vec<PeerStaging>,
}

impl PeerKernel {
    /// Binds references to inputs and outputs on the other device. Multiple inputs may share one source. Every peer
    /// output must have its own storage and may only be written. An [ordinary peer output](PeerBinding::Output) belongs
    /// to the other device. A [multicast output](PeerBinding::MulticastOutput) gives both devices the
    /// [combined result](Self::multicast_output).
    ///
    /// A [gathered input](PeerBinding::GatheredInput) has the [combined type](Self::gathered_type) and supplies the
    /// first result on both devices. A [summed input](PeerBinding::SummedInput) has the same type as its local source
    /// and reads the sum of both devices' contributions.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] for an empty mapping, duplicate bindings, a peer input without a matching
    /// read-only local source or a peer output with any access other than a write. The grid must be static, parameters
    /// must be dense row-major device arrays and the call cannot take prefetched scalars or update inputs. A sum or
    /// multicast output requires a nonempty, unsharded `I32` or `U32` array that fits in host storage and cannot be
    /// combined with another binding. A multicast shard must also meet the requirements of
    /// [gathering](Self::gathered_type) along its first axis. A gather cannot be combined with another gather or staged
    /// peer inputs. Chunked copies must meet the grid, window, chunk and combined storage requirements of
    /// [`PeerStaging`]. Returns [`KernelError::Grid`] if adding the copy programs overflows the host index range. For
    /// calls with peer outputs, propagates [`KernelDefinition::verify`] errors as [`KernelError::Program`] if the
    /// launch cannot prove initialization and disjointness.
    pub fn new(definition: KernelDefinition, peers: Vec<PeerBinding>) -> Result<Self, KernelError> {
        Self::new_with_ranks(definition, peers, 2)
    }

    /// Binds peer references for a group of two to eight devices. A pair supports all bindings of [`Self::new`]. Larger
    /// groups support one [gathered input](PeerBinding::GatheredInput) copied before each launch, one
    /// [summed input](PeerBinding::SummedInput) or one [multicast output](PeerBinding::MulticastOutput). A gather or
    /// multicast has a [combined type](Self::gathered_type_for_ranks) that includes one shard per device. A sum keeps
    /// the source type regardless of the number of devices.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] for an unsupported rank count or binding combination. The same parameter, grid and
    /// verification checks as [`Self::new`] apply.
    pub fn new_with_ranks(
        definition: KernelDefinition,
        mut peers: Vec<PeerBinding>,
        ranks: usize,
    ) -> Result<Self, KernelError> {
        Self::validate_ranks(ranks)?;

        if peers.len() > 1 && peers.iter().any(|peer| matches!(peer, PeerBinding::SummedInput { .. })) {
            return Err(TypeError::invalid("a summed input must be the only peer binding").into());
        }

        if peers.len() > 1 && peers.iter().any(|peer| matches!(peer, PeerBinding::MulticastOutput { .. })) {
            return Err(TypeError::invalid("a multicast output must be the only peer binding").into());
        }

        if ranks > 2
            && !matches!(
                peers.as_slice(),
                [PeerBinding::GatheredInput { chunk_elements: None, .. }
                    | PeerBinding::SummedInput { .. }
                    | PeerBinding::MulticastOutput { .. }]
            )
        {
            return Err(TypeError::invalid(
                "groups larger than two require one unchunked gather, sum or multicast output",
            )
            .into());
        }

        let operation = definition.operation();
        if operation.grid().axes().iter().any(|axis| axis.extent().value().is_none())
            || !operation.prefetch_types().is_empty()
        {
            return Err(TypeError::invalid("peer kernels require a static grid without scalar prefetches").into());
        }

        if peers.is_empty() {
            return Err(TypeError::invalid("peer kernels require at least one peer binding").into());
        }

        let parameters = operation.parameters();
        let mut local = Vec::new();
        peers.sort_unstable_by_key(PeerBinding::parameter);
        for (index, parameter) in parameters.iter().enumerate() {
            let array = parameter.r#type();
            if parameter.access() == KernelParameterAccess::ReadWrite {
                return Err(TypeError::invalid("peer kernels cannot update inputs").into());
            }

            if array.memory() != Memory::Device || !array.has_contiguous_row_major_layout() {
                return Err(TypeError::invalid(format!(
                    "peer kernel parameter {index} must be a dense row-major device array",
                ))
                .into());
            }

            if parameter.access() == KernelParameterAccess::ReadOnly
                && peers.binary_search_by_key(&index, PeerBinding::parameter).is_err()
            {
                local.push((index, ArrayAddressing::new(array.into_owned())?.storage_byte_len()));
            }
        }

        let input = |position: usize| {
            parameters
                .get(position)
                .filter(|parameter| parameter.access() == KernelParameterAccess::ReadOnly)
                .ok_or_else(|| TypeError::invalid(format!("peer binding requires a read-only input at {position}")))
        };

        let mut gathered_input = None;
        let mut multicast_output = None;
        let mut staged_inputs = Vec::new();
        for (index, &peer) in peers.iter().enumerate() {
            let parameter = peer.parameter();
            if index != 0 && peers[index - 1].parameter() == parameter {
                return Err(TypeError::invalid(format!("duplicate peer binding for parameter {parameter}")).into());
            }

            match peer {
                PeerBinding::Input { source, .. }
                | PeerBinding::StagedInput { source, .. }
                | PeerBinding::GatheredInput { source, .. }
                | PeerBinding::SummedInput { source, .. } => {
                    if peers.binary_search_by_key(&source, PeerBinding::parameter).is_ok() {
                        return Err(TypeError::invalid(format!("peer source {source} must be a local input")).into());
                    }

                    let gathered = matches!(peer, PeerBinding::GatheredInput { .. });
                    if gathered && gathered_input.is_some() {
                        return Err(TypeError::invalid("only one peer input can be gathered").into());
                    }

                    // A gather reads the local shard from its own storage. A joint fallback triggered by a late
                    // unrelated input could instead read the peer's still unpublished copy of that shard.
                    if (gathered && !staged_inputs.is_empty())
                        || (gathered_input.is_some() && matches!(peer, PeerBinding::StagedInput { .. }))
                    {
                        return Err(TypeError::invalid("a gather cannot be combined with staged peer inputs").into());
                    }

                    let array = input(parameter)?.r#type();
                    let shard = input(source)?.r#type();
                    if gathered {
                        let expected = Self::gathered_type_for_ranks(&shard, ranks)?;
                        if array.as_ref() != &expected {
                            return Err(TypeError::invalid(format!(
                                "gathered input {parameter} must have type `{expected}` for source {source}",
                            ))
                            .into());
                        }
                        gathered_input = Some((parameter, source));
                    } else if array != shard {
                        return Err(TypeError::invalid(format!(
                            "peer input {parameter} has a different type from source {source}",
                        ))
                        .into());
                    } else if matches!(peer, PeerBinding::SummedInput { .. }) {
                        let position = local.binary_search_by_key(&source, |pair| pair.0).unwrap();
                        let bytes = local[position].1;
                        if !matches!(shard.data_type(), DataType::I32 | DataType::U32) || bytes == 0 {
                            return Err(TypeError::invalid("peer sum requires a nonempty `I32` or `U32` array").into());
                        }
                        if bytes > isize::MAX as usize {
                            return Err(TypeError::invalid("peer sum storage exceeds the host array limit").into());
                        }
                    }

                    if let PeerBinding::StagedInput { chunk_elements, .. }
                    | PeerBinding::GatheredInput { chunk_elements: Some(chunk_elements), .. } = peer
                    {
                        staged_inputs.push(PeerStaging::new(&definition, parameter, source, chunk_elements, gathered)?);
                    }
                }
                PeerBinding::Output { .. } | PeerBinding::MulticastOutput { .. } => {
                    // The declared access alone permits reads after initialization. The summary also covers aliases,
                    // nested regions and swaps whose old value is dead.
                    if !definition.references().parameter(parameter).is_some_and(|summary| {
                        summary.access() == KernelParameterAccess::WriteOnly
                            && summary.modes().iter().copied().eq([ReferenceAccessMode::Write])
                    }) {
                        return Err(TypeError::invalid(format!(
                            "peer output {parameter} must be a write-only result accessed only by stores",
                        ))
                        .into());
                    }

                    if matches!(peer, PeerBinding::MulticastOutput { .. }) {
                        let shard = parameters[parameter].r#type();
                        if !matches!(shard.data_type(), DataType::I32 | DataType::U32) {
                            return Err(TypeError::invalid("a multicast output requires `I32` or `U32`").into());
                        }

                        multicast_output = Some((parameter, Self::combined_type(&shard, ranks, "multicast output")?));
                    }
                }
            }
        }

        if !staged_inputs.is_empty() {
            PeerStaging::validate_bounds(&staged_inputs, operation.grid().parallel_count().unwrap())?;
        }

        if multicast_output.is_some() || peers.iter().any(|binding| matches!(binding, PeerBinding::Output { .. })) {
            definition.verify().map_err(ProgramError::custom)?;
        }

        Ok(Self { definition, peers, ranks, local, gathered_input, multicast_output, staged_inputs })
    }

    /// Returns the type of a [gathered input](PeerBinding::GatheredInput) formed by concatenating two arrays of the
    /// given type along the first axis. The element type, trailing dimensions and layout stay the same.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] if the source is not a static, nonempty, unsharded, dense row-major device array
    /// of positive rank with physical elements, or the gathered array exceeds the host storage limit. Propagates
    /// [`ArrayAddressing::new`] errors for unrepresentable storage as [`KernelError::Program`].
    #[inline]
    pub fn gathered_type(source: &ArrayType) -> Result<ArrayType, KernelError> {
        Self::gathered_type_for_ranks(source, 2)
    }

    /// Returns the type of a [gathered input](PeerBinding::GatheredInput) formed by concatenating `ranks` arrays of the
    /// given type along the first axis. The element type, trailing dimensions and layout stay the same.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] if `ranks` is outside `2..=8`. The same source and storage checks as
    /// [`Self::gathered_type`] apply to the full group.
    #[inline]
    pub fn gathered_type_for_ranks(source: &ArrayType, ranks: usize) -> Result<ArrayType, KernelError> {
        Self::validate_ranks(ranks)?;
        Self::combined_type(source, ranks, "peer gather")
    }

    /// Returns the definition on each device, with a separate physical parameter for each peer reference.
    #[inline]
    pub fn definition(&self) -> &KernelDefinition {
        &self.definition
    }

    /// Returns the peer bindings in increasing parameter order.
    #[inline]
    pub fn peers(&self) -> &[PeerBinding] {
        &self.peers
    }

    /// Returns the number of devices required to execute this call.
    #[inline]
    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// Returns the physical indices `(parameter, source)` of the gathered input and its local source, or [`None`] when
    /// the kernel does not gather an input. Both the complete copy and staged forms supply the first result.
    #[inline]
    pub fn gathered_input(&self) -> Option<(usize, usize)> {
        self.gathered_input
    }

    /// Returns the number of consecutive parallel programs that read each shard of an unchunked gather, in rank
    /// order. The first program for shard `i` has linear index `i * programs_per_shard`. Backends can run the local
    /// range before the remaining shards arrive. They must also verify the kernel before executing it.
    ///
    /// The proof checks each declared window, including grouped mappings, against its assigned shard. It returns
    /// [`None`] for mixed peer bindings, sequential axes, unequal or empty ranges, a window that could read another
    /// shard, or grids beyond the [verification budget](DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS).
    pub fn programs_per_shard(&self) -> Option<usize> {
        let [PeerBinding::GatheredInput { parameter, chunk_elements: None, .. }] = self.peers.as_slice() else {
            return None;
        };
        let operation = self.definition.operation();
        let grid = operation.grid();
        let count = grid.parallel_count()?;
        if count == 0
            || count > DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS
            || !count.is_multiple_of(self.ranks)
            || grid.axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
        {
            return None;
        }

        let programs = count / self.ranks;
        let input = &operation.parameters()[*parameter];
        let shape = input.r#type().static_dimensions()?;
        let rows = shape[0] / self.ranks;
        let mapping = input.mapping();
        for (index, point) in grid.points(&grid.static_extents()?).ok()?.enumerate() {
            let coordinates = mapping.window_inputs(&point).ok()?;
            let window = mapping.evaluate(&coordinates, &shape).ok()?;
            let shard = index / programs;
            let start = window.starts()[0];
            if start < shard * rows || start.checked_add(mapping.block_shape()[0])? > (shard + 1) * rows {
                return None;
            }
        }

        Some(programs)
    }

    /// Returns the physical indices `(parameter, source)` of the summed input and its local source, or [`None`] when
    /// the kernel does not sum an input.
    #[inline]
    pub fn summed_input(&self) -> Option<(usize, usize)> {
        let [PeerBinding::SummedInput { parameter, source }] = self.peers[..] else { return None };
        Some((parameter, source))
    }

    /// Returns the physical parameter index and combined result type of a [multicast](PeerBinding::MulticastOutput), or
    /// [`None`] when every output has one receiving device. The parameter's type describes one device's shard. A shard
    /// of `m` rows written by rank `r` occupies rows `r * m..(r + 1) * m` on every device. Backends must publish the
    /// combined result only after all writes are complete and visible to every receiver.
    #[inline]
    pub fn multicast_output(&self) -> Option<(usize, &ArrayType)> {
        self.multicast_output.as_ref().map(|(parameter, array)| (*parameter, array))
    }

    /// Returns the first [staged input](Self::staged_inputs) in physical parameter order, or [`None`] when no input
    /// uses chunked copies.
    #[inline]
    pub fn staging(&self) -> Option<&PeerStaging> {
        self.staged_inputs.first()
    }

    /// Returns the checked publication bounds for all staged inputs in physical parameter order. Each input needs
    /// independent storage and flags, even when two inputs read the same source. A staged gather is the only entry when
    /// present.
    #[inline]
    pub fn staged_inputs(&self) -> &[PeerStaging] {
        &self.staged_inputs
    }

    /// Returns the physical parameter indices supplied by each device in local input order. Outputs and peer bindings
    /// are omitted.
    #[inline]
    pub fn local_inputs(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.local.iter().map(|&(index, _)| index)
    }

    /// Validates all devices' local inputs before transferring or interpreting any arrays. Each slice follows
    /// [`Self::local_inputs`] order. Only the physical byte count is checked for each buffer. The element encodings
    /// follow the ordinary [`Array`] contract.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] for a missing or extra input and [`ProgramError::Type`] for a
    /// mismatched rank count, type or byte count.
    pub fn validate_inputs<const N: usize>(&self, inputs: [&[Array]; N]) -> Result<(), ProgramError> {
        if N != self.ranks {
            return Err(TypeError::invalid(format!("peer kernel expects {} ranks but got {N}", self.ranks)).into());
        }

        for arrays in inputs {
            check_count!("input", arrays, self.local.len(), ProgramError);
        }

        for (position, &(index, bytes)) in self.local.iter().enumerate() {
            let expected = self.definition.operation().parameters()[index].r#type();
            for (rank, arrays) in inputs.iter().enumerate() {
                let array = &arrays[position];
                let actual = array.r#type();
                if actual != expected {
                    return Err(TypeError::invalid(format!(
                        "peer kernel rank {rank} expects input {position} of type `{expected}` but got `{actual}`",
                    ))
                    .into());
                }

                let length = array.storage_bytes().len();
                if length != bytes {
                    return Err(TypeError::invalid(format!(
                        "peer kernel rank {rank} expects {bytes} bytes for input {position} but got {length}",
                    ))
                    .into());
                }
            }
        }

        Ok(())
    }

    /// Interprets all devices on the host in rank order. Each slice supplies only local inputs in declaration order.
    /// Each returned vector starts with the [gathered input](PeerBinding::GatheredInput) if present, followed by the
    /// outputs in declaration order. A [peer output](PeerBinding::Output) comes from the body running on the other
    /// device. A [multicast output](PeerBinding::MulticastOutput) combines every device's rows in rank order.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::validate_inputs`], [`Array::new`] for a gather or multicast, [`Add::add`]
    /// for a sum and [`KernelDefinition::interpret`] with `maximum_programs` applied per device.
    pub fn interpret<const N: usize>(
        &self,
        inputs: [&[Array]; N],
        maximum_programs: usize,
    ) -> Result<[Vec<Array>; N], ProgramError> {
        self.validate_inputs(inputs)?;

        // Dense row-major storage places each rank's rows immediately after the previous rank's rows. Every call and
        // result can share the same immutable array.
        let gathered = if let Some((parameter, source)) = self.gathered_input() {
            let position = self.local.binary_search_by_key(&source, |pair| pair.0).unwrap();
            let array = self.definition.operation().parameters()[parameter].r#type();
            Some(Array::new(array.into_owned(), inputs.map(|rank| rank[position].storage_bytes()).concat())?)
        } else {
            None
        };

        // Array addition wraps in the source element type. All devices can read the same immutable sum.
        let summed = if let Some((_, source)) = self.summed_input() {
            let position = self.local.binary_search_by_key(&source, |pair| pair.0).unwrap();
            let mut sum = inputs[0][position].clone();
            for arrays in &inputs[1..] {
                sum = sum.add(&arrays[position])?;
            }
            Some(sum)
        } else {
            None
        };

        // Resolve physical parameter indices only after collecting every local input. A peer may precede its source.
        let mut outputs = std::array::from_fn(|_| Vec::new());
        for (rank, output) in outputs.iter_mut().enumerate() {
            let mut arguments = vec![None; self.definition.operation().parameters().len()];
            for (index, array) in self.local_inputs().zip(inputs[rank]) {
                arguments[index] = Some(array.clone());
            }

            for &binding in &self.peers {
                match binding {
                    PeerBinding::Input { parameter, source } | PeerBinding::StagedInput { parameter, source, .. } => {
                        // These bindings are valid only on a pair.
                        let position = self.local.binary_search_by_key(&source, |pair| pair.0).unwrap();
                        arguments[parameter] = Some(inputs[1 - rank][position].clone());
                    }
                    PeerBinding::GatheredInput { parameter, .. } => arguments[parameter] = gathered.clone(),
                    PeerBinding::SummedInput { parameter, .. } => arguments[parameter] = summed.clone(),
                    PeerBinding::Output { .. } | PeerBinding::MulticastOutput { .. } => {}
                }
            }

            *output = self.definition.interpret(arguments.into_iter().flatten().collect(), maximum_programs)?;
        }

        if let Some((parameter, array)) = self.multicast_output() {
            // All shards have been initialized by their sole writers. Replace only the multicast result.
            let slot = self.definition.operation().parameter_slots().nth(parameter).and_then(|(_, slot)| slot).unwrap();
            let result = Array::new(array.clone(), outputs.each_ref().map(|rank| rank[slot].storage_bytes()).concat())?;
            for output in &mut outputs {
                output[slot] = result.clone();
            }
        } else if let [first, second] = outputs.as_mut_slice() {
            for (parameter, (_, output)) in self.definition.operation().parameter_slots().enumerate() {
                if let Some(slot) = output
                    && self.peers.binary_search_by_key(&parameter, PeerBinding::parameter).is_ok()
                {
                    swap(&mut first[slot], &mut second[slot]);
                }
            }
        }

        if let Some(array) = gathered {
            for output in &mut outputs {
                output.insert(0, array.clone());
            }
        }

        Ok(outputs)
    }

    /// Concatenates one shard per rank along the first axis after checking the group size.
    fn combined_type(source: &ArrayType, ranks: usize, binding: &str) -> Result<ArrayType, KernelError> {
        if matches!(source.data_type(), DataType::Token | DataType::Zero)
            || source.sharding().is_some()
            || source.memory() != Memory::Device
            || !source.has_contiguous_row_major_layout()
        {
            return Err(TypeError::invalid(format!(
                "{binding} requires an unsharded dense row-major device array with physical elements",
            ))
            .into());
        }

        let mut dimensions =
            source.static_dimensions().filter(|shape| !shape.is_empty() && !shape.contains(&0)).ok_or_else(|| {
                TypeError::invalid(format!("{binding} requires a static nonempty array of positive rank"))
            })?;
        dimensions[0] = dimensions[0]
            .checked_mul(ranks)
            .ok_or_else(|| TypeError::invalid(format!("{binding} row count exceeds the host array limit")))?;
        let combined = source.clone().with_shape(dimensions);
        if ArrayAddressing::new(combined.clone())?.storage_byte_len() > isize::MAX as usize {
            return Err(TypeError::invalid(format!("{binding} storage exceeds the host array limit")).into());
        }

        Ok(combined)
    }

    /// Checks the group size before deriving any array dimensions.
    fn validate_ranks(ranks: usize) -> Result<(), KernelError> {
        if !(2..=8).contains(&ranks) {
            return Err(TypeError::invalid(format!("peer kernels require 2 to 8 ranks but got {ranks}")).into());
        }
        Ok(())
    }

    /// Preserves the original serialized representation of pairs.
    fn is_pair(ranks: &usize) -> bool {
        *ranks == 2
    }

    /// Definitions without an explicit rank count describe a pair of devices.
    fn default_ranks() -> usize {
        2
    }
}

impl<'de> Deserialize<'de> for PeerKernel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// The signature and byte lengths are derived from the validated definition on the receiving host.
        #[derive(Deserialize)]
        #[serde(rename = "PeerKernel", deny_unknown_fields)]
        struct Source {
            /// Portable physical program.
            definition: KernelDefinition,

            /// Indices into the program's parameter list.
            #[serde(deserialize_with = "deserialize_bounded_records")]
            peers: Vec<PeerBinding>,

            /// Group size, omitted for pairs.
            #[serde(default = "PeerKernel::default_ranks")]
            ranks: usize,
        }

        let source = Source::deserialize(deserializer)?;
        Self::new_with_ranks(source.definition, source.peers, source.ranks).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayElement, DimensionBounds, DimensionVariable, Layout, LogicalMesh, ReferenceAddUpdate,
        ReferenceAtomicAddUpdate, ReferenceRead, ReferenceSwap, ReferenceWrite, Sharding, StridedLayout, TiledLayout,
    };
    use ryft_macros::kernel;

    use crate::authoring::ParameterWindow;
    use crate::calls::{KernelCallOperation, KernelParameter};
    use crate::grids::{Grid, GridAxis};
    use crate::initialization::KernelInitializationError;
    use crate::validation::KernelParameterAccess::{ReadOnly, ReadWrite, WriteOnly};

    use super::PeerBinding::{GatheredInput, Input, MulticastOutput, Output, StagedInput, SummedInput};
    use super::*;

    #[test]
    fn test_peer_kernel_new() {
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let input = KernelParameter::whole_array(vector.clone(), ReadOnly).unwrap();
        let output = input.clone().with_access(WriteOnly);
        let other = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [2]), ReadOnly).unwrap();
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input.clone(), output, input.clone(), input, other]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();

        let kernel = PeerKernel::new(
            definition.clone(),
            vec![Input { parameter: 3, source: 2 }, Input { parameter: 0, source: 2 }],
        )
        .unwrap();
        assert_eq!(kernel.peers(), &[Input { parameter: 0, source: 2 }, Input { parameter: 3, source: 2 }]);
        assert_eq!(kernel.staging(), None);
        assert_eq!(kernel.summed_input(), None);
        assert_eq!(kernel.multicast_output(), None);
        assert!(kernel.staged_inputs().is_empty());
        assert_eq!(kernel.definition().operation(), definition.operation());
        assert_eq!(kernel.local_inputs().collect::<Vec<_>>(), [2, 4]);

        for (peers, message) in [
            (vec![], "peer kernels require at least one peer binding"),
            (
                vec![Input { parameter: 0, source: 2 }, Input { parameter: 0, source: 3 }],
                "duplicate peer binding for parameter 0",
            ),
            (
                vec![Input { parameter: 0, source: 2 }, Input { parameter: 2, source: 3 }],
                "peer source 2 must be a local input",
            ),
            (vec![Input { parameter: 0, source: 0 }], "peer source 0 must be a local input"),
            (vec![Input { parameter: 0, source: 1 }], "peer binding requires a read-only input at 1"),
            (vec![Input { parameter: 1, source: 0 }], "peer binding requires a read-only input at 1"),
            (vec![Input { parameter: 5, source: 3 }], "peer binding requires a read-only input at 5"),
            (vec![Input { parameter: 2, source: 4 }], "peer input 2 has a different type from source 4"),
            (vec![SummedInput { parameter: 2, source: 4 }], "peer input 2 has a different type from source 4"),
            (vec![SummedInput { parameter: 0, source: 1 }], "peer binding requires a read-only input at 1"),
            (vec![SummedInput { parameter: 1, source: 0 }], "peer binding requires a read-only input at 1"),
            (vec![SummedInput { parameter: 2, source: 2 }], "peer source 2 must be a local input"),
            (
                vec![GatheredInput { parameter: 2, source: 0, chunk_elements: None }],
                "gathered input 2 must have type `i32[8]` for source 0",
            ),
            (vec![Output { parameter: 0 }], "peer output 0 must be a write-only result accessed only by stores"),
            (vec![Output { parameter: 1 }], "peer output 1 must be a write-only result accessed only by stores"),
            (vec![Output { parameter: 5 }], "peer output 5 must be a write-only result accessed only by stores"),
        ] {
            assert_eq!(
                PeerKernel::new(definition.clone(), peers).unwrap_err(),
                KernelError::Type(TypeError::invalid(message)),
            );
        }

        let updated = definition.with_parameter_access(1, ReadWrite).unwrap();
        assert_eq!(
            PeerKernel::new(updated, vec![Input { parameter: 0, source: 2 }]).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer kernels cannot update inputs")),
        );

        let host = vector.with_memory(Memory::Host { pinned: true });
        let input = KernelParameter::whole_array(host, ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![input.clone(), input]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        assert_eq!(
            PeerKernel::new(definition, vec![Input { parameter: 0, source: 1 }]).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer kernel parameter 0 must be a dense row-major device array")),
        );
    }

    #[test]
    fn test_peer_kernel_new_unspecialized() {
        let extent = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let dynamic = Grid::new(vec![GridAxis::parallel(extent)]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        for (grid, prefetch) in [(dynamic, vec![]), (Grid::empty(), vec![scalar.clone()])] {
            let parameters = vec![
                (scalar.clone(), ReadOnly, ParameterWindow::WholeArray),
                (scalar.clone(), ReadOnly, ParameterWindow::WholeArray),
            ];
            let operation = KernelCallOperation::from_windows(grid, parameters, prefetch).unwrap();
            let definition = KernelDefinition::trace_with_prefetch(operation, |_| Ok(())).unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![Input { parameter: 1, source: 0 }]).unwrap_err(),
                KernelError::Type(TypeError::invalid("peer kernels require a static grid without scalar prefetches")),
            );
        }
    }

    #[test]
    fn test_peer_kernel_new_output_access() {
        let input = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [4]), ReadOnly).unwrap();
        let output = input.clone().with_access(WriteOnly);
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        for mode in [
            ReferenceAccessMode::Read,
            ReferenceAccessMode::ReadWrite,
            ReferenceAccessMode::Accumulate,
            ReferenceAccessMode::AtomicAccumulate,
        ] {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let value = references[0].read()?;
                let output = &references[1];
                output.write(&value)?;
                match mode {
                    ReferenceAccessMode::Read => output.write(&output.read()?),
                    ReferenceAccessMode::ReadWrite => output.swap(&value).map(drop),
                    ReferenceAccessMode::Accumulate => output.add_update(&value),
                    ReferenceAccessMode::AtomicAccumulate => output.atomic_add_update(&value),
                    _ => unreachable!(),
                }
            })
            .unwrap();
            for output in [Output { parameter: 1 }, MulticastOutput { parameter: 1 }] {
                assert_eq!(
                    PeerKernel::new(definition.clone(), vec![output]).unwrap_err(),
                    KernelError::Type(TypeError::invalid(
                        "peer output 1 must be a write-only result accessed only by stores",
                    )),
                );
            }
        }
    }

    #[test]
    fn test_peer_kernel_new_output_windows() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn incomplete(#[output(peer, data_type = I32, shape = [5], block = [2], index = [i])] output: &mut Array) {
            output.store(ones::<i32>([2]));
        }

        #[kernel(crate = "crate", grid(i = 2))]
        fn overlapping(#[output(peer, data_type = I32, shape = [2])] output: &mut Array) {
            output.store(ones::<i32>([2]));
        }

        assert_eq!(
            incomplete::definition().unwrap_err(),
            KernelError::Program(ProgramError::custom(KernelInitializationError::IncompleteOutput { parameter: 0 })),
        );
        assert_eq!(
            overlapping::definition().unwrap_err(),
            KernelError::Program(ProgramError::custom(KernelInitializationError::OverlappingWindows { parameter: 0 })),
        );
    }

    #[test]
    fn test_peer_kernel_new_staging() {
        let input = (ArrayType::new_static(DataType::I32, [8]), ReadOnly, ParameterWindow::WholeArray);
        let combined = (ArrayType::new_static(DataType::I32, [16]), ReadOnly, ParameterWindow::WholeArray);
        let staged = StagedInput { parameter: 1, source: 0, chunk_elements: 2 };
        let gathered = GatheredInput { parameter: 2, source: 0, chunk_elements: None };
        let other = StagedInput { parameter: 3, source: 0, chunk_elements: 4 };
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![input.clone(), input.clone(), combined.clone(), input.clone(), combined],
            vec![],
        )
        .unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        // Each parameter has its own copy and flags even when both read the same source.
        let kernel = PeerKernel::new(definition.clone(), vec![other, staged]).unwrap();
        let inputs = kernel.staged_inputs();
        assert_eq!(inputs.len(), 2);
        assert_eq!(kernel.staging(), Some(&inputs[0]));
        assert_eq!((inputs[0].parameter(), inputs[0].source(), inputs[0].flag_bytes()), (1, 0, 16));
        assert_eq!((inputs[1].parameter(), inputs[1].source(), inputs[1].flag_bytes()), (3, 0, 8));

        let second = GatheredInput { parameter: 4, source: 0, chunk_elements: None };
        assert_eq!(
            PeerKernel::new(definition.clone(), vec![gathered, second]).unwrap_err(),
            KernelError::Type(TypeError::invalid("only one peer input can be gathered")),
        );
        for peers in [vec![staged, gathered], vec![gathered, other]] {
            assert_eq!(
                PeerKernel::new(definition.clone(), peers).unwrap_err(),
                KernelError::Type(TypeError::invalid("a gather cannot be combined with staged peer inputs")),
            );
        }

        for grid in [
            Grid::empty(),
            Grid::new(vec![GridAxis::parallel(0)]).unwrap(),
            Grid::new(vec![GridAxis::sequential(2)]).unwrap(),
        ] {
            let operation = KernelCallOperation::from_windows(grid, vec![input.clone(); 2], vec![]).unwrap();
            let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![staged]).unwrap_err(),
                KernelError::Type(TypeError::invalid(
                    "peer staging requires an explicit grid of nonempty parallel axes",
                )),
            );
        }
    }

    #[test]
    fn test_peer_kernel_new_staging_grid() {
        // The logical grid leaves room for exactly one producer. A second staged binding to the same immutable source
        // still requires its own producer and flag, even when the logical program never reads it.
        let grid = Grid::new(vec![GridAxis::parallel(usize::MAX / 2), GridAxis::parallel(2)]).unwrap();
        let input = (ArrayType::new_static(DataType::I32, [1]), ReadOnly, ParameterWindow::WholeArray);
        let operation = KernelCallOperation::from_windows(grid, vec![input; 3], vec![]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let first = StagedInput { parameter: 1, source: 0, chunk_elements: 1 };
        let second = StagedInput { parameter: 2, source: 0, chunk_elements: 1 };
        let kernel = PeerKernel::new(definition.clone(), vec![first]).unwrap();
        assert_eq!(kernel.staging().unwrap().chunks(), 1);
        assert_eq!(
            PeerKernel::new(definition, vec![first, second]).unwrap_err(),
            KernelError::Grid(GridError::ProgramCountOverflow),
        );

        let mut source = serde_json::to_value(kernel).unwrap();
        source["peers"] = serde_json::json!([first, second]);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "kernel grid program count exceeds the host index range",
        );
    }

    #[test]
    fn test_peer_kernel_new_staging_storage() {
        // The U8 flags and the F32 copies exceed the host array limit. With several staged inputs each fits
        // individually, but their sum exceeds the limit and can even overflow usize.
        let length = isize::MAX as usize / size_of::<u32>() + 1;
        for (data_type, chunk_elements) in [(DataType::U8, 1), (DataType::F32, 4)] {
            for (copies, size) in [(1, length), (2, length / 2), (4, length / 2)] {
                let input = (ArrayType::new_static(data_type, [size]), ReadOnly, ParameterWindow::WholeArray);
                let grid = Grid::new(vec![GridAxis::parallel(1)]).unwrap();
                let operation = KernelCallOperation::from_windows(grid, vec![input; copies + 1], vec![]).unwrap();
                let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
                let peers =
                    (1..=copies).map(|parameter| StagedInput { parameter, source: 0, chunk_elements }).collect();
                assert_eq!(
                    PeerKernel::new(definition, peers).unwrap_err(),
                    KernelError::Type(TypeError::invalid("peer staging storage exceeds the host array limit")),
                );
            }
        }
    }

    #[test]
    fn test_peer_kernel_new_staging_windows() {
        #[kernel(crate = "crate", grid(row = 2))]
        fn rows<const SIZE: usize, const ELEMENTS: usize>(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, block = [SIZE, 4], index = [row, 0], chunk_elements = ELEMENTS)] remote: &Array,
            #[output(data_type = F32, shape = [SIZE * 2, 4], block = [SIZE, 4], index = [row, 0])] output: &mut Array,
        ) {
            output.store(remote.load());
        }

        #[kernel(crate = "crate", grid(row = 2))]
        fn shifted(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, block = [2, 4], start = [row, 0], chunk_elements = 8)] remote: &Array,
            #[output(data_type = F32, shape = [4, 4], block = [2, 4], index = [row, 0])] output: &mut Array,
        ) {
            output.store(remote.load());
        }

        let matrix = ArrayType::new_static(DataType::F32, [4, 4]);
        let windows = KernelError::Type(TypeError::invalid("peer staging requires aligned in-bounds windows"));
        assert_eq!(rows::definition::<0, 4>(&matrix).unwrap_err(), windows);
        assert_eq!(rows::definition::<4, 4>(&matrix).unwrap_err(), windows);
        assert_eq!(shifted::definition(&matrix).unwrap_err(), windows);

        let strided = matrix.clone().with_layout(Layout::Strided(StridedLayout::new(vec![32, 8])));
        assert_eq!(
            rows::definition::<2, 4>(&strided).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer kernel parameter 0 must be a dense row-major device array")),
        );

        let chunks = KernelError::Type(TypeError::invalid("peer staging requires a power of two for `chunk_elements`"));
        assert_eq!(rows::definition::<2, 0>(&matrix).unwrap_err(), chunks);
        assert_eq!(rows::definition::<2, 3>(&matrix).unwrap_err(), chunks);
        let partial = KernelError::Type(TypeError::invalid("peer staging requires complete chunks and windows"));
        let wide = ArrayType::new_static(DataType::F32, [4, 8]);
        let tiles = rows::definition::<2, 2>(&wide).unwrap();
        let layout = tiles.staging().unwrap();
        assert_eq!(layout.flag_layout(), (&[4, 4][..], &[2, 2][..]));
        assert_eq!(layout.window_chunks(), 4);
        assert_eq!(rows::definition::<2, 8>(&wide).unwrap_err(), partial);
        assert_eq!(rows::definition::<2, 2>(&ArrayType::new_static(DataType::F32, [4, 6])).unwrap_err(), partial);
        assert_eq!(rows::definition::<2, 16>(&matrix).unwrap_err(), partial);
        assert_eq!(rows::definition::<2, 4>(&ArrayType::new_static(DataType::F32, [5, 4])).unwrap_err(), partial);
        assert_eq!(
            rows::definition::<3, 4>(&ArrayType::new_static(DataType::F32, [6, 4])).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer staging requires a power of two for chunks per window")),
        );
    }

    #[test]
    fn test_peer_staging_flag_layout() {
        #[kernel(crate = "crate", grid(row = 4, column = 2))]
        fn gather(
            #[input(data_type = F32, rank = 3)] local: &Array,
            #[input(gather = local, block = [2, 4, 2], index = [row, column, 0], chunk_elements = 4)] all: &Array,
            #[output(data_type = F32, shape = [8, 8, 2], block = [2, 4, 2], index = [row, column, 0])] out: &mut Array,
        ) {
            out.store(all.load());
        }

        // The last axis fits in one window. Combine it with the column axis to count chunks in each run.
        let peer = gather::definition(&ArrayType::new_static(DataType::F32, [4, 8, 2])).unwrap();
        let layout = peer.staging().unwrap();
        assert_eq!(layout.flag_layout(), (&[8, 4][..], &[2, 2][..]));
        assert_eq!(layout.chunks(), 16);
        assert_eq!(layout.window_chunks(), 4);
    }

    #[test]
    fn test_peer_kernel_new_gathered_input() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn gather<const BLOCK: usize>(
            #[input(data_type = U8, rank = 1)] local: &Array,
            #[input(gather = local, chunk_elements = 1, block = [BLOCK], index = [i])] gathered: &Array,
            #[output(data_type = U8, shape = [2 * BLOCK], block = [BLOCK], index = [i])] result: &mut Array,
        ) {
            result.store(gathered.load());
        }

        // The window divides the full array but crosses a shard boundary.
        assert_eq!(
            gather::definition::<4>(&ArrayType::new_static(DataType::U8, [6])).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer staging requires complete chunks and windows")),
        );

        // The flags of one source fit but the consumer needs both.
        let limit = isize::MAX as usize / (2 * size_of::<u32>()) + 1;
        assert_eq!(
            gather::definition::<1>(&ArrayType::new_static(DataType::U8, [limit])).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer staging storage exceeds the host array limit")),
        );
    }

    #[test]
    fn test_peer_kernel_new_gathered_input_replay() {
        #[kernel(crate = "crate", grid(row = 2))]
        fn combine(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(gather = local, chunk_elements = 2, block = [4], index = [row])] gathered: &Array,
            #[input(peer = local)] other: &Array,
            #[output(data_type = I32, shape = [8], block = [4], index = [row])] result: &mut Array,
        ) {
            result.store(gathered.load() + other.load());
        }

        // Row zero on rank zero and row one on rank one must always read the local shard. The extra input cannot
        // participate in the readiness decision, even when its window and chunks are both complete.
        let peer = combine::definition(&ArrayType::new_static(DataType::I32, [4])).unwrap();
        let mut source = serde_json::to_value(&peer).unwrap();
        source["peers"][1] = serde_json::json!(StagedInput { parameter: 2, source: 0, chunk_elements: 2 });
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "a gather cannot be combined with staged peer inputs",
        );
    }

    #[test]
    fn test_peer_kernel_new_summed_input() {
        let vector = ArrayType::new_static(DataType::U32, [2]);
        let binding = SummedInput { parameter: 1, source: 0 };
        let invalid = "peer sum requires a nonempty `I32` or `U32` array";
        for (source, message) in [
            (vector.clone().with_data_type(DataType::F32), invalid),
            (vector.clone().with_data_type(DataType::U16), invalid),
            (ArrayType::new_static(DataType::I32, [0]), invalid),
            (
                ArrayType::new_static(DataType::I32, [isize::MAX as usize / size_of::<i32>() + 1]),
                "peer sum storage exceeds the host array limit",
            ),
        ] {
            let input = KernelParameter::whole_array(source, ReadOnly).unwrap();
            let operation = KernelCallOperation::new(Grid::empty(), vec![input; 2]).unwrap();
            let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![binding]).unwrap_err(),
                KernelError::Type(TypeError::invalid(message)),
            );
        }

        let input = KernelParameter::whole_array(vector, ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![input; 3]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        for ranks in [2, 8] {
            for peer in [Input { parameter: 2, source: 0 }, SummedInput { parameter: 2, source: 0 }] {
                assert_eq!(
                    PeerKernel::new_with_ranks(definition.clone(), vec![peer, binding], ranks).unwrap_err(),
                    KernelError::Type(TypeError::invalid("a summed input must be the only peer binding")),
                );
            }
        }
    }

    #[test]
    fn test_peer_kernel_new_multicast_output() {
        let binding = MulticastOutput { parameter: 1 };
        for (shard, message) in [
            (ArrayType::new_static(DataType::F32, [4]), "a multicast output requires `I32` or `U32`"),
            (ArrayType::scalar(DataType::U32), "multicast output requires a static nonempty array of positive rank"),
            (
                ArrayType::new_static(DataType::I32, [0]),
                "multicast output requires a static nonempty array of positive rank",
            ),
            (
                ArrayType::new_static(DataType::U32, [isize::MAX as usize / (2 * size_of::<u32>()) + 1]),
                "multicast output storage exceeds the host array limit",
            ),
        ] {
            let input = KernelParameter::whole_array(shard, ReadOnly).unwrap();
            let output = input.clone().with_access(WriteOnly);
            let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
            let definition =
                KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?))
                    .unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![binding]).unwrap_err(),
                KernelError::Type(TypeError::invalid(message)),
            );
        }

        #[kernel(crate = "crate", grid(i = 2))]
        fn write<const WIDTH: usize>(
            #[output(multicast, data_type = I32, shape = [WIDTH], block = [2], index = [i])] output: &mut Array,
        ) {
            output.store(ones::<i32>([2]));
        }

        assert_eq!(
            write::definition::<5>().unwrap_err(),
            KernelError::Program(ProgramError::custom(KernelInitializationError::IncompleteOutput { parameter: 0 })),
        );
        let kernel = write::definition::<4>().unwrap();
        for peer in [Output { parameter: 1 }, binding] {
            assert_eq!(
                PeerKernel::new(kernel.definition().clone(), vec![kernel.peers()[0], peer]).unwrap_err(),
                KernelError::Type(TypeError::invalid("a multicast output must be the only peer binding")),
            );
        }
    }

    #[test]
    fn test_peer_kernel_new_with_ranks() {
        let input = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [2]), ReadOnly).unwrap();
        let gathered = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [6]), ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![gathered, input.clone(), input]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let binding = GatheredInput { parameter: 0, source: 2, chunk_elements: None };
        let kernel = PeerKernel::new_with_ranks(definition.clone(), vec![binding], 3).unwrap();
        assert_eq!(kernel.ranks(), 3);
        assert_eq!(kernel.local_inputs().collect::<Vec<_>>(), [1, 2]);
        assert_eq!(kernel.gathered_input(), Some((0, 2)));
        assert_eq!(kernel.staging(), None);

        for peers in [
            vec![],
            vec![Input { parameter: 1, source: 2 }],
            vec![StagedInput { parameter: 1, source: 2, chunk_elements: 1 }],
            vec![GatheredInput { parameter: 0, source: 2, chunk_elements: Some(1) }],
            vec![binding, Input { parameter: 1, source: 2 }],
            vec![binding, Output { parameter: 1 }],
        ] {
            assert_eq!(
                PeerKernel::new_with_ranks(definition.clone(), peers, 3).unwrap_err(),
                KernelError::Type(TypeError::invalid(
                    "groups larger than two require one unchunked gather, sum or multicast output",
                )),
            );
        }

        let mut source = serde_json::to_value(&kernel).unwrap();
        assert_eq!(source["ranks"], 3);
        let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(restored.ranks(), 3);
        assert_eq!(restored.peers(), &[binding]);
        assert_eq!(serde_json::to_value(restored).unwrap(), source);
        for (ranks, error) in [
            (9, "peer kernels require 2 to 8 ranks but got 9"),
            (4, "gathered input 0 must have type `i32[8]` for source 2"),
        ] {
            source["ranks"] = serde_json::json!(ranks);
            assert_eq!(serde_json::from_value::<PeerKernel>(source.clone()).unwrap_err().to_string(), error);
        }
    }

    #[test]
    fn test_peer_kernel_gathered_type() {
        let layout = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let matrix = ArrayType::new_static(DataType::F32, [3, 4]).with_layout(layout.clone());
        assert_eq!(
            PeerKernel::gathered_type(&matrix),
            Ok(ArrayType::new_static(DataType::F32, [6, 4]).with_layout(layout)),
        );

        let extent = DimensionVariable::new("rows", DimensionBounds::unbounded());
        for source in [
            ArrayType::scalar(DataType::I32),
            ArrayType::new_static(DataType::I32, [1, 0]),
            ArrayType::from_dimensions(DataType::I32, &[extent]),
        ] {
            assert_eq!(
                PeerKernel::gathered_type(&source),
                Err(KernelError::Type(TypeError::invalid(
                    "peer gather requires a static nonempty array of positive rank",
                ))),
            );
        }

        let mesh = LogicalMesh::new(vec![]).unwrap();
        for source in [
            matrix.clone().with_data_type(DataType::Zero),
            matrix.clone().with_sharding(Sharding::replicated(mesh, 2)).unwrap(),
            matrix.clone().with_memory(Memory::Host { pinned: true }),
            matrix.with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))),
        ] {
            assert_eq!(
                PeerKernel::gathered_type(&source),
                Err(KernelError::Type(TypeError::invalid(
                    "peer gather requires an unsharded dense row-major device array with physical elements",
                ))),
            );
        }

        for (rows, message) in [
            (usize::MAX, "peer gather row count exceeds the host array limit"),
            (isize::MAX as usize, "peer gather storage exceeds the host array limit"),
        ] {
            assert_eq!(
                PeerKernel::gathered_type(&ArrayType::new_static(DataType::U8, [rows])),
                Err(KernelError::Type(TypeError::invalid(message))),
            );
        }
    }

    #[test]
    fn test_peer_kernel_gathered_type_for_ranks() {
        let matrix = ArrayType::new_static(DataType::BF16, [3, 4]);
        for ranks in 2..=8 {
            assert_eq!(
                PeerKernel::gathered_type_for_ranks(&matrix, ranks),
                Ok(ArrayType::new_static(DataType::BF16, [3 * ranks, 4])),
            );
        }
        for ranks in [0, 1, 9, usize::MAX] {
            assert_eq!(
                PeerKernel::gathered_type_for_ranks(&matrix, ranks),
                Err(KernelError::Type(TypeError::invalid(format!(
                    "peer kernels require 2 to 8 ranks but got {ranks}",
                )))),
            );
        }

        // These sources fit as a pair. With eight ranks, either the row count or the total byte count overflows.
        for (rows, message) in [
            (usize::MAX / 8 + 1, "peer gather row count exceeds the host array limit"),
            (isize::MAX as usize / 8 + 1, "peer gather storage exceeds the host array limit"),
        ] {
            let source = ArrayType::new_static(DataType::U8, [rows]);
            assert!(PeerKernel::gathered_type(&source).is_ok());
            assert_eq!(
                PeerKernel::gathered_type_for_ranks(&source, 8),
                Err(KernelError::Type(TypeError::invalid(message)))
            );
        }
    }

    #[test]
    fn test_peer_kernel_programs_per_shard() {
        #[kernel(crate = "crate", grid(row = grouped(16, 2), column = 2))]
        fn copy<const ROWS: usize>(
            #[input(data_type = I32, rank = 2)] input: &Array,
            #[input(gather = input, ranks = 4, block = [1, 4], index = [row % ROWS, column])] values: &Array,
            #[output(data_type = I32, shape = [16, 8], block = [1, 4], index = [row, column])] output: &mut Array,
        ) {
            output.store(values.load());
        }

        let input = ArrayType::new_static(DataType::I32, [4, 8]);
        assert_eq!(copy::definition::<16>(&input).unwrap().programs_per_shard(), Some(8));
        // The same grid and types can also have every program read rank zero.
        assert_eq!(copy::definition::<4>(&input).unwrap().programs_per_shard(), None);
    }

    #[test]
    fn test_peer_kernel_gathered_input() {
        // Without chunk publication a window may span the two shards, including a whole array without a grid.
        #[kernel(crate = "crate")]
        fn square(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(gather = local)] values: &Array,
            #[output(data_type = I32, shape = [values.shape()[0]])] output: &mut Array,
        ) {
            let value = values.load();
            output.store(value * value);
        }

        let kernel = square::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        let source = serde_json::to_value(&kernel).unwrap();
        assert!(source.get("gathered_input").is_none());
        assert!(source.get("ranks").is_none());
        let restored = serde_json::from_value::<PeerKernel>(source).unwrap();
        assert_eq!(restored.ranks(), 2);
        assert_eq!(restored.peers(), &[GatheredInput { parameter: 1, source: 0, chunk_elements: None }]);
        assert_eq!(restored.gathered_input(), Some((1, 0)));
        assert_eq!(restored.staging(), None);

        let first = [Array::vector(vec![1i32, -2]).unwrap()];
        let second = [Array::vector(vec![3i32, 4]).unwrap()];
        let gathered = Array::vector(vec![1i32, -2, 3, 4]).unwrap();
        let squares = Array::vector(vec![1i32, 4, 9, 16]).unwrap();
        let expected = vec![gathered, squares];
        assert_eq!(restored.interpret([&first, &second], 1), Ok([expected.clone(), expected]));
    }

    #[test]
    fn test_peer_kernel_summed_input() {
        // The summed parameter precedes its local source. A second local input has an incompatible type.
        let input = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [4]), ReadOnly).unwrap();
        let other = KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![input.clone(), other, input]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let binding = SummedInput { parameter: 0, source: 2 };
        for ranks in 2..=8 {
            let kernel = PeerKernel::new_with_ranks(definition.clone(), vec![binding], ranks).unwrap();
            let mut source = serde_json::to_value(&kernel).unwrap();
            let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
            assert_eq!(restored.ranks(), ranks);
            assert_eq!(restored.summed_input(), Some((0, 2)));
            assert_eq!(restored.gathered_input(), None);
            assert!(restored.staged_inputs().is_empty());
            assert_eq!(restored.local_inputs().collect::<Vec<_>>(), [1, 2]);
            assert_eq!(restored.peers(), &[binding]);

            source["peers"][0]["SummedInput"]["source"] = serde_json::json!(1);
            assert_eq!(
                serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
                "peer input 0 has a different type from source 1",
            );
        }
    }

    #[test]
    fn test_peer_kernel_multicast_output() {
        #[kernel(crate = "crate")]
        fn publish<const N: usize>(
            #[input(data_type = U32, rank = 2)] local: &Array,
            #[output(multicast, ranks = N, data_type = U32, shape = [2, 4])] output: &mut Array,
        ) {
            output.store(local.load());
        }

        let shard = ArrayType::new_static(DataType::U32, [2, 4]);
        let kernel = publish::definition::<8>(&shard).unwrap();
        let mut source = serde_json::to_value(&kernel).unwrap();
        assert_eq!(source["peers"], serde_json::json!([{"MulticastOutput": {"parameter": 1}}]));
        for ranks in 2..=8 {
            source["ranks"] = serde_json::json!(ranks);
            let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
            assert_eq!(restored.ranks(), ranks);
            assert_eq!(restored.multicast_output(), Some((1, &ArrayType::new_static(DataType::U32, [2 * ranks, 4]))));
            assert_eq!(restored.local_inputs().collect::<Vec<_>>(), [0]);
            assert_eq!(restored.definition().operation().parameters()[1].r#type().as_ref(), &shard);
        }

        source["peers"][0]["MulticastOutput"]["parameter"] = serde_json::json!(0);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer output 0 must be a write-only result accessed only by stores",
        );
    }

    #[test]
    fn test_peer_kernel_staging() {
        #[kernel(crate = "crate", grid(row = 2))]
        fn copy(
            #[input(data_type = I32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = local.shape()[1], block = [2, 4], index = [row, 0])] remote: &Array,
            #[output(data_type = I32, shape = [4, 4], block = [2, 4], index = [row, 0])] result: &mut Array,
        ) {
            result.store(remote.load());
        }

        let kernel = copy::definition(&ArrayType::new_static(DataType::I32, [4, 4])).unwrap();
        assert_eq!(kernel.peers(), &[StagedInput { parameter: 1, source: 0, chunk_elements: 4 }]);
        assert_eq!(kernel.gathered_input(), None);
        let staging = kernel.staging().unwrap();
        assert_eq!(staging.parameter(), 1);
        assert_eq!(staging.source(), 0);
        assert!(!staging.is_gathered());
        assert_eq!(staging.shards(), 1);
        assert_eq!(staging.chunk_elements(), 4);
        assert_eq!(staging.chunks(), 4);
        assert_eq!(staging.window_chunks(), 2);
        assert_eq!(staging.elements(), 16);
        assert_eq!(staging.data_bytes(), 64);
        assert_eq!(staging.flag_bytes(), 16);

        let mut source = serde_json::to_value(&kernel).unwrap();
        assert!(source.get("staging").is_none());
        let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(restored.staging(), kernel.staging());
        let first = [Array::matrix(4, 4, (0i32..16).collect()).unwrap()];
        let second = [Array::matrix(4, 4, (16i32..32).collect()).unwrap()];
        assert_eq!(restored.interpret([&first, &second], 2), Ok([second.to_vec(), first.to_vec()]));

        source["peers"][0]["StagedInput"]["chunk_elements"] = serde_json::json!(0);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer staging requires a power of two for `chunk_elements`",
        );
    }

    #[test]
    fn test_peer_kernel_staged_inputs() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn difference(
            #[input(data_type = I32, rank = 1)] left: &Array,
            #[input(peer = left, chunk_elements = 1, block = [2], index = [i])] first: &Array,
            #[input(data_type = I32, rank = 1)] right: &Array,
            #[input(peer = right, chunk_elements = 2, block = [2], index = [i])] second: &Array,
            #[output(data_type = I32, shape = [4], block = [2], index = [i])] result: &mut Array,
        ) {
            result.store(first.load() - second.load());
        }

        let vector = ArrayType::new_static(DataType::I32, [4]);
        let kernel = difference::definition(&vector, &vector).unwrap();
        let inputs = kernel.staged_inputs();
        assert_eq!(inputs.len(), 2);
        assert_eq!((inputs[0].parameter(), inputs[0].source(), inputs[0].window_chunks()), (1, 0, 2));
        assert_eq!((inputs[1].parameter(), inputs[1].source(), inputs[1].window_chunks()), (3, 2, 1));

        let mut source = serde_json::to_value(&kernel).unwrap();
        assert!(source.get("staged_inputs").is_none());
        let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(restored.staged_inputs(), inputs);
        let first = [Array::vector(vec![1i32, 2, 3, 4]).unwrap(), Array::vector(vec![1i32, 3, 5, 7]).unwrap()];
        let second = [Array::vector(vec![6i32, 7, 8, 9]).unwrap(), Array::vector(vec![5i32, 4, 3, 2]).unwrap()];
        assert_eq!(
            restored.interpret([&first, &second], 2),
            Ok([
                vec![Array::vector(vec![1i32, 3, 5, 7]).unwrap()],
                vec![Array::vector(vec![0i32, -1, -2, -3]).unwrap()],
            ]),
        );

        source["peers"][1]["StagedInput"]["chunk_elements"] = serde_json::json!(4);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer staging requires complete chunks and windows",
        );
    }

    #[test]
    fn test_peer_kernel_validate_inputs() {
        #[kernel(crate = "crate")]
        fn copy(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(peer = local)] remote: &Array,
            #[output(data_type = I32, shape = [local.shape()[0]])] output: &mut Array,
        ) {
            output.store(remote.load());
        }

        let vector = ArrayType::new_static(DataType::I32, [2]);
        let kernel = copy::definition(&vector).unwrap();
        let values = [Array::vector(vec![1i32, 2]).unwrap()];
        assert_eq!(kernel.validate_inputs([&values, &values]), Ok(()));
        assert_eq!(
            kernel.validate_inputs([&values, &values, &values]),
            Err(ProgramError::Type(TypeError::invalid("peer kernel expects 2 ranks but got 3"))),
        );
        assert_eq!(
            kernel.validate_inputs([&values, &[]]),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );

        let wrong = [Array::vector(vec![2u32, 3]).unwrap()];
        assert_eq!(
            kernel.validate_inputs([&values, &wrong]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "peer kernel rank 1 expects input 0 of type `{vector}` but got `{}`",
                wrong[0].r#type(),
            )))),
        );
        for bytes in [4, 12] {
            let invalid = [Array::new_unchecked(vector.clone(), Arc::new(vec![0; bytes]))];
            assert_eq!(
                kernel.interpret([&invalid, &values], 1),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "peer kernel rank 0 expects 8 bytes for input 0 but got {bytes}",
                )))),
            );
        }
    }

    #[test]
    fn test_peer_kernel_interpret() {
        // An interleaved output counts as a physical parameter but takes no argument on either device.
        #[kernel(crate = "crate", grid(i = 2))]
        fn difference(
            #[input(data_type = I32, rank = 1, block = [2], index = [i])] left: &Array,
            #[output(data_type = I32, shape = [remote.shape()[0]], block = [2], index = [i])] output: &mut Array,
            #[input(data_type = I32, rank = 1, block = [2], index = [i])] right: &Array,
            #[input(peer = right)] remote: &Array,
        ) {
            let tiles = remote.tiles([2]).pad(0);
            output.store(left.load() + right.load() - tiles.load([i]));
        }

        let vector = ArrayType::new_static(DataType::I32, [4]);
        let kernel = difference::definition(&vector, &vector).unwrap();
        assert_eq!(kernel.peers(), &[Input { parameter: 3, source: 2 }]);
        let first = [Array::vector(vec![1i32, 2, 3, 4]).unwrap(), Array::vector(vec![7i32, 10, 9, 6]).unwrap()];
        let second = [Array::vector(vec![5i32, 8, 1, 7]).unwrap(), Array::vector(vec![8i32, 0, 5, 2]).unwrap()];
        assert_eq!(
            kernel.interpret([&first, &second], 2),
            Ok([
                vec![Array::vector(vec![0i32, 12, 7, 8]).unwrap()],
                vec![Array::vector(vec![6i32, -2, -3, 3]).unwrap()],
            ]),
        );
    }

    #[test]
    fn test_peer_kernel_interpret_gathered_input() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn exchange(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(gather = local, chunk_elements = 1, block = [2], index = [i])] gathered: &Array,
            #[output(peer, data_type = I32, shape = [4], block = [2], index = [i])] sent: &mut Array,
        ) {
            sent.store(gathered.load() - local.load());
        }

        let kernel = exchange::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        let mut source = serde_json::to_value(&kernel).unwrap();
        let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(
            restored.peers(),
            &[GatheredInput { parameter: 1, source: 0, chunk_elements: Some(1) }, Output { parameter: 2 }],
        );
        assert_eq!(restored.local_inputs().collect::<Vec<_>>(), [0]);
        assert_eq!(restored.gathered_input(), Some((1, 0)));
        let staging = restored.staging().unwrap();
        assert!(staging.is_gathered());
        assert_eq!(staging.shards(), 2);
        assert_eq!(staging.chunks(), 2);
        assert_eq!(staging.window_chunks(), 2);
        assert_eq!(staging.elements(), 2);
        assert_eq!(staging.data_bytes(), 8);
        assert_eq!(staging.flag_bytes(), 8);

        let first = [Array::vector(vec![1i32, 2]).unwrap()];
        let second = [Array::vector(vec![4i32, 6]).unwrap()];
        let gathered = Array::vector(vec![1i32, 2, 4, 6]).unwrap();
        assert_eq!(
            restored.interpret([&first, &second], 2),
            Ok([
                vec![gathered.clone(), Array::vector(vec![-3i32, -4, 0, 0]).unwrap()],
                vec![gathered, Array::vector(vec![0i32, 0, 3, 4]).unwrap()],
            ]),
        );

        source["peers"][0]["GatheredInput"]["chunk_elements"] = serde_json::json!(4);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer staging requires complete chunks and windows",
        );
    }

    #[test]
    fn test_peer_kernel_interpret_group() {
        #[kernel(crate = "crate", grid(row = 8))]
        fn differences(
            #[input(data_type = I32, rank = 2)] offset: &Array,
            #[input(data_type = I32, rank = 2)] local: &Array,
            #[input(gather = local, ranks = 8, block = [1, 2], index = [row, 0])] gathered: &Array,
            #[output(data_type = I32, shape = [8, 2], block = [1, 2], index = [row, 0])] result: &mut Array,
        ) {
            result.store(gathered.load() - offset.load());
        }

        let matrix = ArrayType::new_static(DataType::I32, [1, 2]);
        let kernel = differences::definition(&matrix, &matrix).unwrap();
        let rows = [8i32, 7, 6, 5, 4, 3, 2, 1];
        let inputs = rows
            .map(|row| [Array::matrix(1, 2, vec![row, row]).unwrap(), Array::matrix(1, 2, vec![row, -row]).unwrap()]);
        let mut slices = inputs.each_ref().map(|arrays| arrays.as_slice());
        let gathered = Array::matrix(8, 2, vec![8i32, -8, 7, -7, 6, -6, 5, -5, 4, -4, 3, -3, 2, -2, 1, -1]).unwrap();
        let expected = rows.map(|offset| {
            let values = rows.into_iter().flat_map(|row| [row - offset, -row - offset]).collect();
            vec![gathered.clone(), Array::matrix(8, 2, values).unwrap()]
        });
        assert_eq!(kernel.interpret(slices, 8), Ok(expected));
        assert_eq!(
            kernel.interpret([slices[0], slices[1]], 8),
            Err(ProgramError::Type(TypeError::invalid("peer kernel expects 8 ranks but got 2"))),
        );

        let invalid = [inputs[7][0].clone(), Array::new_unchecked(matrix, Arc::new(vec![0; 4]))];
        slices[7] = &invalid;
        assert_eq!(
            kernel.interpret(slices, 8),
            Err(ProgramError::Type(TypeError::invalid("peer kernel rank 7 expects 8 bytes for input 1 but got 4"))),
        );
    }

    #[test]
    fn test_peer_kernel_interpret_summed_input() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn total<T: ArrayElement, const N: usize>(
            #[input(data_type = T, rank = 1)] local: &Array,
            #[input(sum = local, ranks = N, block = [2], index = [i])] combined: &Array,
            #[output(data_type = T, shape = [4], block = [2], index = [i])] result: &mut Array,
        ) {
            result.store(combined.load());
        }

        let first = [Array::vector(vec![i32::MAX, i32::MIN, 8, -3]).unwrap()];
        let second = [Array::vector(vec![1i32, -1, -1, 1]).unwrap()];
        let kernel = total::definition::<i32, 2>(&first[0].r#type()).unwrap();
        let expected = vec![Array::vector(vec![i32::MIN, i32::MAX, 7, -2]).unwrap()];
        assert_eq!(kernel.interpret([&first, &second], 2), Ok([expected.clone(), expected]));

        let first = [Array::vector(vec![u32::MAX - 4, 8, 1 << 31, 0]).unwrap()];
        let rest = [Array::vector(vec![1u32, u32::MAX, 1 << 31, 2]).unwrap()];
        let kernel = total::definition::<u32, 8>(&first[0].r#type()).unwrap();
        let mut inputs = [rest.as_slice(); 8];
        inputs[0] = &first;
        let expected = Array::vector(vec![2u32, 1, 0, 14]).unwrap();
        assert_eq!(kernel.interpret(inputs, 2), Ok(std::array::from_fn(|_| vec![expected.clone()])));
    }

    #[test]
    fn test_peer_kernel_interpret_multicast_output() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn double(
            #[input(data_type = I32, rank = 1, block = [2], index = [i])] local: &Array,
            #[output(data_type = I32, shape = [4], block = [2], index = [i])] original: &mut Array,
            #[output(multicast, data_type = I32, shape = [4], block = [2], index = [i])] doubled: &mut Array,
        ) {
            let value = local.load();
            original.store(value);
            doubled.store(value + value);
        }

        let first = [Array::vector(vec![1i32, -2, 3, -4]).unwrap()];
        let second = [Array::vector(vec![4i32, 3, 2, 1]).unwrap()];
        let kernel = double::definition(&first[0].r#type()).unwrap();
        assert_eq!(kernel.ranks(), 2);
        let result = Array::vector(vec![2i32, -4, 6, -8, 8, 6, 4, 2]).unwrap();
        assert_eq!(
            kernel.interpret([&first, &second], 2),
            Ok([vec![first[0].clone(), result.clone()], vec![second[0].clone(), result]]),
        );
    }

    #[test]
    fn test_peer_kernel_interpret_outputs() {
        #[kernel(crate = "crate")]
        fn send(
            #[input(data_type = I32, rank = 0)] local: &Array,
            #[output(peer, data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(local.load());
        }

        #[kernel(crate = "crate")]
        fn exchange(
            #[input(data_type = I32, rank = 0)] local: &Array,
            #[output(data_type = I32, shape = [])] retained: &mut Array,
            #[input(peer = local)] remote: &Array,
            #[output(peer, data_type = I32, shape = [])] sent: &mut Array,
        ) {
            retained.store(local.load());
            sent.store(local.load() - remote.load());
        }

        let scalar = ArrayType::scalar(DataType::I32);
        let first = [Array::scalar(7i32).unwrap()];
        let second = [Array::scalar(2i32).unwrap()];
        let kernel = send::definition(&scalar).unwrap();
        assert_eq!(kernel.peers(), &[Output { parameter: 1 }]);
        assert_eq!(kernel.interpret([&first, &second], 1), Ok([second.to_vec(), first.to_vec()]));

        let kernel = exchange::definition(&scalar).unwrap();
        let mut source = serde_json::to_value(&kernel).unwrap();
        let kernel = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(kernel.local_inputs().collect::<Vec<_>>(), [0]);
        assert_eq!(kernel.peers(), &[Input { parameter: 2, source: 0 }, Output { parameter: 3 }]);
        assert_eq!(
            kernel.interpret([&first, &second], 1),
            Ok([
                vec![first[0].clone(), Array::scalar(-5i32).unwrap()],
                vec![second[0].clone(), Array::scalar(5i32).unwrap()],
            ]),
        );

        source["peers"][0]["Input"]["source"] = serde_json::json!(3);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer source 3 must be a local input",
        );
    }
}
