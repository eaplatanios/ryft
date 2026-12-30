//! Kernel definitions for groups of devices that share inputs or exchange outputs.
//!
//! Each device supplies the same sequence of local input types. All inputs must be ready before any device starts and
//! remain immutable until all devices finish. The position of a device in the group determines its rank.
//!
//! Use `#[input(gather = local, ranks = 4)]` in a [`kernel`](ryft_macros::kernel) to read four devices' inputs as one
//! array. The first axis contains each device's rows in rank order. Each device receives the complete gathered array as
//! its first output, followed by the declared outputs. The group size defaults to two and can be as large as eight.
//! Without staging, each remote input must be copied before its first use. For example, a backend can multiply local
//! rows during the copy if the remaining products write disjoint output rows.
//!
//! Use `#[input(sum = local, ranks = 4)]` to read the elementwise sum of all four inputs, including this device's own
//! contribution. The sum has the same shape and element type as `local`. Both `I32` and `U32` sums wrap modulo 2³². A
//! sum is the only peer binding in its kernel. The kernel returns only its declared outputs.
//!
//! Use `#[output(multicast, ranks = 4, ...)]` to give every device the outputs from all four devices. The declared
//! shape describes one device's shard. Each device writes only its own rows. No program can read the output during the
//! call. After all devices finish successfully, each receives the shards concatenated along the first axis in rank
//! order. Other outputs stay local. A multicast output must be the only peer binding.
//!
//! Use `peer = local` on a read-only input and `peer` on a write-only output to exchange data in a
//! [ring](PeerKernel::peer_permutation). Each rank reads the preceding rank's immutable input and writes directly into
//! a separate buffer on the next rank. The named input determines the full array type. Each reference can independently
//! select a window. A single [exchange point](PeerKernel::exchange_points) can hand a whole peer output to its receiver
//! for local reads. Once all devices finish, each receives its local outputs together with the peer outputs produced by
//! the preceding rank.
//!
//! On a pair, add `chunk_elements` to any number of peer inputs or to a single gathered input to request
//! [bounded staging](PeerStaging) during execution. A program may use local copies if the other device has finished
//! publishing every chunk in all its staged windows. Otherwise, it reads the immutable inputs directly. Both paths
//! produce the same values as the host interpreter.
//!
//! To coordinate ranks explicitly, give each device a sequence of [steps](PeerStep). Each device runs the body once.
//! Signals publish preceding writes, waits make them visible, and [windows](PeerWindow) let a rank read inputs and read
//! or update initialized outputs. [`PeerKernel::verify_protocol`] checks these steps and binds them to a
//! [`DeviceMesh`]. The host can [interpret](PeerProtocol::interpret) the resulting protocol. A backend that runs it
//! must support each requested transfer and establish progress between the participating devices.
//!
//! The body of a compiler-specific kernel can also pause at [exchange points](PeerKernel::exchange_points). At each
//! point it names the outputs it publishes and those it receives. The steps between two [runs](PeerStep::Run) use
//! signals, waits and transfers to make the received outputs available before the body continues.
//!
//! ```text
//!   body     compute and write `partial` ┐                                 ┌► read `total` and compute
//!                                        │                                 │
//!   steps    Run ────────────────────────┴► signal ─► wait ─► load-reduce ─┴► Run
//! ```
//!
//! ```rust
//! # use ryft_core::{Array, ArrayType, DataType};
//! # use ryft_kernels::peers::{PeerBinding, PeerKernel};
//! # use ryft_macros::kernel;
//!
//! // Both devices of the pair run this one body. Each device passes only `local`. The `peer = local` attribute makes
//! // `remote` a read-only view of the array that the other device passed as `local`, so it declares no type itself.
//! //
//! //   device 0    local = [1, 5]    remote ──► `local` of device 1
//! //   device 1    local = [3, 2]    remote ──► `local` of device 0
//! #[kernel(crate = "ryft_kernels")]
//! fn difference(
//!     #[input(data_type = F32, rank = 1)] local: &Array,
//!     #[input(peer = local)] remote: &Array,
//!     #[output(data_type = F32, shape = [local.shape()[0]])] output: &mut Array,
//! ) {
//!     output.store(local.load() - remote.load());
//! }
//!
//! // Because of the peer attribute, the generated `definition` function takes only the type of `local` and returns a
//! // `PeerKernel` instead of an ordinary kernel definition. It records the attribute as a `PeerBinding` whose indices
//! // count the parameters in declaration order, so `remote` is parameter 1 and reads parameter 0 of the other device.
//! let kernel: PeerKernel = difference::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
//! assert_eq!(kernel.peers(), [PeerBinding::Input { parameter: 1, source: 0 }]);
//! assert_eq!(kernel.ranks(), 2);
//!
//! // `PeerKernel::interpret` runs the body once per device on the host. Each slice holds one device's local inputs,
//! // in rank order, and the interpreter supplies `remote` from the other slice. The second argument limits the
//! // number of grid programs that each device may run. This kernel has an empty grid and therefore runs one.
//! let first = Array::vector(vec![1f32, 5.]).unwrap();
//! let second = Array::vector(vec![3f32, 2.]).unwrap();
//! let [left, right] = kernel.interpret([&[first], &[second]], 1).unwrap();
//!
//! // Each device receives its own `output`. Device 0 computed `first - second` and device 1 `second - first`.
//! assert_eq!(left, [Array::vector(vec![-2f32, 3.]).unwrap()]);
//! assert_eq!(right, [Array::vector(vec![2f32, -3.]).unwrap()]);
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::mem::swap;
use std::ops::Range;

use serde::{Deserialize, Deserializer, Serialize};

use ryft_core::macros::check_count;
use ryft_core::programs::serialization::deserialize_bounded_records;
use ryft_core::{
    Add, And, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayType, ConvertElementType,
    DataType, DeviceMesh, Domain, EagerContext, InstructionId, InterpretableOperation, Maximum, Memory, Minimum, Or,
    ProgramError, ReferenceAccessMode, ReferenceRoot, TypeError, Typed, Xor,
};

use crate::calls::{KernelDefinition, KernelError};
use crate::grids::{GridError, GridExecution};
use crate::initialization::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, InitializedRanges};
use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS;
use crate::mappings::BoundaryPolicy;
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::validation::KernelParameterAccess;

/// A parameter that exchanges data with other devices. Indices count all parameters in declaration order, including
/// outputs, starting at zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PeerBinding {
    /// Read the [preceding rank's](PeerKernel::peer_permutation) local input at `source` through the window of
    /// `parameter`.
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
    /// [`DataType::I32`] and [`DataType::U32`] use addition modulo 2³². This binding supplies no extra output.
    SummedInput { parameter: usize, source: usize },

    /// Write the output at `parameter` into a separate buffer owned by the [next rank](PeerKernel::peer_permutation).
    /// A [handoff](PeerKernel::exchange_points) lets the owner read it after publication.
    Output { parameter: usize },

    /// Write this device's shard at `parameter` to every device. The [published output](PeerKernel::multicast_output)
    /// combines the shards in rank order in the same output slot. Each device owns a disjoint range of rows on all
    /// devices. The output becomes readable only after every device has finished writing successfully.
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

    /// Whether the staged copy and the local source together form the first output.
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
    fn new<Extension: KernelExtension>(
        definition: &KernelDefinition<Extension>,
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
            return Err(TypeError::invalid("peer staging requires an explicit grid of non-empty parallel axes").into());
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

    /// Returns whether the staged parameter reads both sources and supplies the first output on each device.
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

/// A counted release in a [parallel signal](PeerStep::Signal). Each pair of rank and semaphore index names a separate
/// counter. Counters start at zero for each launch. Each signal and wait uses a positive count. The total increments
/// per counter must fit in `u32`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PeerSignal {
    /// Add `count` to one rank's semaphore. The destination can be the signaling rank.
    Single { rank: usize, semaphore: usize, count: u32 },

    /// Add `count` to the same semaphore on every rank, including the signaling rank.
    Multicast { semaphore: usize, count: u32 },
}

impl PeerSignal {
    /// Enumerates the destination counters and increments of a batch, expanding each multicast in rank order.
    pub fn destinations(signals: &[Self], ranks: usize) -> impl Iterator<Item = ((usize, usize), u32)> {
        signals.iter().flat_map(move |&signal| {
            let (first, targets, semaphore, count) = match signal {
                Self::Single { rank, semaphore, count } => (rank, 1, semaphore, count),
                Self::Multicast { semaphore, count } => (0, ranks, semaphore, count),
            };
            (0..targets).map(move |offset| ((first + offset, semaphore), count))
        })
    }
}

/// The first element of a contiguous transfer. Like [`PeerBinding`], the window names a parameter by declaration index.
/// The parameter must be an output or, for the source of a transfer, a [local input](PeerKernel::local_inputs). The
/// offset counts elements in the row-major array held by the receiver. For a multicast output this array includes every
/// rank's shard.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeerWindow {
    /// Input or output parameter, numbered over all parameters.
    parameter: usize,

    /// First element of the transfer.
    offset: usize,
}

impl PeerWindow {
    /// Selects a window starting at `offset` in `parameter`. The transfer specifies its length.
    pub const fn new(parameter: usize, offset: usize) -> Self {
        Self { parameter, offset }
    }
}

/// Elementwise combination used by [`PeerStep::LoadReduce`]. Integer sums wrap at the input width. The host interpreter
/// adds floating-point values in rank order at `f32` precision, rounding once to the output type.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PeerReduction {
    /// Sum the values.
    Sum,

    /// Take the smallest value.
    Min,

    /// Take the largest value.
    Max,

    /// Intersect the bits of all integer values.
    And,

    /// Combine the bits of all integer values.
    Or,

    /// Take the bitwise exclusive or of the integer values.
    Xor,
}

/// One rank's action in a [peer protocol](PeerKernel::verify_protocol). Steps on the same rank execute in order.
/// The ranks are indices in [`DeviceMesh::devices`], independent of physical device identifiers.
///
/// Transfers operate on contiguous [windows](PeerWindow) of the same element type and write only outputs. Each transfer
/// snapshots its sources before writing, so a reduction can update an output that it reads. A transfer may touch an
/// output window only after every rank responsible for initializing it has published its writes. Overlapping transfers
/// on different ranks need a signal and wait between them if either writes. Each rank reads its final outputs after its
/// last step.
///
/// A transfer can read an input at any time, even before the first run. It can also write an output that early if the
/// body receives the output at its first [exchange point](PeerKernel::exchange_points) without using it before that.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PeerStep<'a> {
    /// Execute this rank's [kernel](PeerKernel::definition), including its peer and multicast stores. A body with
    /// [exchange points](PeerKernel::exchange_points) runs only up to the next point, or to its end after the last one.
    Run,

    /// Issue one or more signals in parallel. Each makes all preceding writes visible to a matching wait. There is no
    /// ordering between arrivals in the same batch.
    Signal(&'a [PeerSignal]),

    /// Wait for at least `count` signals on a local semaphore, acquire their writes and subtract `count`.
    Wait { semaphore: usize, count: u32 },

    /// Acquire the same writes as [`Self::Wait`] without decrementing the semaphore.
    Observe { semaphore: usize, count: u32 },

    /// Copy a window of rank `rank` into a local output window.
    Load { rank: usize, source: PeerWindow, destination: PeerWindow, elements: usize },

    /// Copy a local window into the output on rank `rank`.
    Store { rank: usize, source: PeerWindow, destination: PeerWindow, elements: usize },

    /// Store a local window on every device, including this one. A compiler can perform it with one ordinary store per
    /// device, which has the same result. For example, the Mosaic GPU compiler does so if several blocks share the
    /// transfer, because this is faster.
    MulticastStore { source: PeerWindow, destination: PeerWindow, elements: usize },

    /// Combine the same window on every rank into one local output window. All six reductions support `I32`, `U32`,
    /// `I64`, and `U64`. Sums and extrema also support `BF16`, `F16`, `F8E4M3FN` and `F8E5M2`, and sums support `F32`.
    LoadReduce { source: PeerWindow, destination: PeerWindow, elements: usize, reduction: PeerReduction },
}

/// A call with the same kernel on every rank and a mapping of peer references to buffers on other devices.
/// An [`extension`](KernelExtension) selects the same operation family for all ranks. Host interpretation requires that
/// the extension implements [`InterpretableOperation`] for the kernel interpreter.
///
/// The mapping and rank count are part of the call's identity. Compilers and runtimes must keep them alongside the
/// [`KernelDefinition`] when caching or restoring a call. The ordinary definition alone describes only the body with
/// all its inputs supplied explicitly.
///
/// Portable kernels serialize the versioned [kernel source](crate::serialization::KernelSource), bindings and rank
/// count. The `ranks` field is required even for pairs created with [`Self::new`]. Deserialization validates the call
/// through [`Self::new_with_ranks`] and recomputes the local signature and staging bounds. Device ordinals, addresses
/// and runtime resources stay with the launcher.
#[derive(Clone, Debug, Serialize)]
#[serde(bound(serialize = "KernelDefinition<Extension>: Serialize"))]
pub struct PeerKernel<Extension: KernelExtension = NoKernelExtension> {
    /// The physical program on each device.
    definition: KernelDefinition<Extension>,

    /// Input and output bindings, sorted by physical parameter index.
    peers: Vec<PeerBinding>,

    /// Number of devices that execute the same definition.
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

    /// Output accesses before, between, and after the exchange points of the body.
    #[serde(skip)]
    segments: Vec<PeerSegment>,

    /// Peer outputs handed to their owners at the sole exchange, mapped to their slots among the declared outputs.
    #[serde(skip)]
    handoffs: BTreeMap<usize, usize>,
}

impl<Extension: KernelExtension> PeerKernel<Extension> {
    /// Binds references to inputs and outputs on the other device. Multiple inputs may share one source. Every peer
    /// output must have its own storage. An [ordinary peer output](PeerBinding::Output) belongs to the other device,
    /// which may read it after a [handoff](Self::exchange_points). A [multicast output](PeerBinding::MulticastOutput)
    /// gives both devices the [combined output](Self::multicast_output).
    ///
    /// A [gathered input](PeerBinding::GatheredInput) has the [combined type](PeerKernel::gathered_type) and supplies
    /// the first output on both devices. A [summed input](PeerBinding::SummedInput) keeps the type of its local source
    /// and reads the sum of both devices' contributions.
    ///
    /// The mapping can be empty if the body has an [exchange point](Self::exchange_points). A multicast output cannot
    /// be combined with a point. Store the shards into a received output instead.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] for an empty mapping, duplicate bindings, a peer input without a matching
    /// read-only local source or an invalid access to a peer output. The grid must be static, parameters must be dense
    /// row-major device arrays and the call cannot take prefetched scalars or update inputs. A sum or multicast output
    /// requires a non-empty, unsharded `I32` or `U32` array that fits in host storage and cannot be combined with
    /// another binding. A multicast shard must also meet the requirements of
    /// [gathering](PeerKernel::gathered_type) along its first axis. A gather excludes other gathers and staged peer
    /// inputs. Chunked copies must meet the grid, window, chunk and combined storage requirements of [`PeerStaging`].
    /// Returns [`KernelError::Grid`] if adding the copy programs overflows the host index range. For calls with peer
    /// outputs or exchange points, propagates [`KernelDefinition::verify`] errors as [`KernelError::Program`] if the
    /// launch cannot prove initialization and disjointness.
    pub fn new(definition: KernelDefinition<Extension>, peers: Vec<PeerBinding>) -> Result<Self, KernelError> {
        Self::new_with_ranks(definition, peers, 2)
    }

    /// Binds peer references for a group of two to eight devices. A pair supports all bindings of [`Self::new`].
    /// Larger groups support any combination of direct [inputs](PeerBinding::Input) and [outputs](PeerBinding::Output)
    /// in a [ring](Self::peer_permutation). They can also use one [gathered input](PeerBinding::GatheredInput), one
    /// [summed input](PeerBinding::SummedInput) or one [multicast output](PeerBinding::MulticastOutput). A gather or
    /// multicast has a [combined type](PeerKernel::gathered_type_for_ranks) that includes one shard per device. A sum
    /// keeps the source type regardless of the number of devices. A body with [exchange points](Self::exchange_points)
    /// can also run on a larger group without any binding.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] for an unsupported rank count or binding combination. The same parameter, grid,
    /// and verification checks as [`Self::new`] apply.
    pub fn new_with_ranks(
        definition: KernelDefinition<Extension>,
        mut peers: Vec<PeerBinding>,
        ranks: usize,
    ) -> Result<Self, KernelError> {
        PeerKernel::validate_ranks(ranks)?;

        let segments = PeerSegment::partition(&definition);
        let has_points = segments.len() > 1;

        if peers.len() > 1 && peers.iter().any(|peer| matches!(peer, PeerBinding::SummedInput { .. })) {
            return Err(TypeError::invalid("a summed input must be the only peer binding").into());
        }

        if peers.len() > 1 && peers.iter().any(|peer| matches!(peer, PeerBinding::MulticastOutput { .. })) {
            return Err(TypeError::invalid("a multicast output must be the only peer binding").into());
        }

        if has_points && peers.iter().any(|peer| matches!(peer, PeerBinding::MulticastOutput { .. })) {
            return Err(TypeError::invalid("a multicast output cannot be combined with exchange points").into());
        }

        if ranks > 2
            && !peers.iter().all(|peer| matches!(peer, PeerBinding::Input { .. } | PeerBinding::Output { .. }))
            && !matches!(
                peers.as_slice(),
                [PeerBinding::GatheredInput { chunk_elements: None, .. }
                    | PeerBinding::SummedInput { .. }
                    | PeerBinding::MulticastOutput { .. }]
            )
        {
            return Err(TypeError::invalid(
                "groups over two require direct bindings or one unchunked gather, sum or multicast output",
            )
            .into());
        }

        let operation = definition.operation();
        if operation.grid().axes().iter().any(|axis| axis.extent().value().is_none())
            || !operation.prefetch_types().is_empty()
        {
            return Err(TypeError::invalid("peer kernels require a static grid without scalar prefetches").into());
        }

        if peers.is_empty() && !has_points {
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
        let mut handoffs = BTreeMap::new();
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
                        let expected = PeerKernel::gathered_type_for_ranks(&shard, ranks)?;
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
                            return Err(TypeError::invalid("peer sum requires a non-empty `I32` or `U32` array").into());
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
                    // nested regions and swaps whose old value is dead. A rank can only read its own incoming output
                    // after handing the outgoing one to the next rank.
                    let is_read = segments.iter().any(|segment| segment.reads.contains(&parameter));
                    let handoff = segments.iter().any(|segment| segment.received.contains(&parameter));
                    if handoff && !PeerSegment::hands_off(&definition, &segments, parameter) {
                        return Err(TypeError::invalid(format!(
                            "peer output {parameter} requires direct stores before a single exchange that publishes \
                             and receives it, and only direct reads afterward",
                        ))
                        .into());
                    }

                    if (is_read && !handoff)
                        || !definition.references().parameter(parameter).is_some_and(|summary| {
                            let modes = summary.modes().iter().copied();
                            summary.access() == KernelParameterAccess::WriteOnly
                                && modes
                                    .filter(|&mode| mode != ReferenceAccessMode::Read)
                                    .eq([ReferenceAccessMode::Write])
                        })
                    {
                        return Err(TypeError::invalid(format!(
                            "peer output {parameter} must be a write-only result accessed only by stores",
                        ))
                        .into());
                    }

                    if handoff {
                        let (_, slot) = operation.parameter_slots().nth(parameter).unwrap();
                        handoffs.insert(parameter, slot.unwrap());
                    }

                    if matches!(peer, PeerBinding::MulticastOutput { .. }) {
                        let shard = parameters[parameter].r#type();
                        if !matches!(shard.data_type(), DataType::I32 | DataType::U32) {
                            return Err(TypeError::invalid("a multicast output requires `I32` or `U32`").into());
                        }

                        multicast_output =
                            Some((parameter, PeerKernel::combined_type(&shard, ranks, "multicast output")?));
                    }
                }
            }
        }

        if !staged_inputs.is_empty() {
            PeerStaging::validate_bounds(&staged_inputs, operation.grid().parallel_count().unwrap())?;
        }

        if has_points
            || multicast_output.is_some()
            || peers.iter().any(|binding| matches!(binding, PeerBinding::Output { .. }))
        {
            definition.verify().map_err(ProgramError::custom)?;
        }

        Ok(Self {
            definition,
            peers,
            ranks,
            local,
            gathered_input,
            multicast_output,
            staged_inputs,
            segments,
            handoffs,
        })
    }

    /// Returns the definition on each device, with a separate physical parameter for each peer reference.
    #[inline]
    pub fn definition(&self) -> &KernelDefinition<Extension> {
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

    /// Returns the `(sender, receiver)` ranks for [inputs](PeerBinding::Input) and [outputs](PeerBinding::Output)
    /// in sender order. Each receiver reads the sender's local input and owns the peer output written by that sender.
    /// On a pair this exchanges the two devices' values, including [staged inputs](PeerBinding::StagedInput).
    ///
    /// ```text
    ///    0 ──▶ 1 ──▶ 2 ──▶ 3
    ///    ▲                 │
    ///    └─────────────────┘
    /// ```
    pub fn peer_permutation(&self) -> impl ExactSizeIterator<Item = (usize, usize)> {
        (0..self.ranks).map(|sender| (sender, (sender + 1) % self.ranks))
    }

    /// Returns the number of points at which the body waits for the group. Only a compiler-specific
    /// [extension](crate::KernelExtensionMemorySemantics::Exchange) can express such a point. Each rank's
    /// [protocol](Self::verify_protocol) then needs one [run](PeerStep::Run) per point and a final one. The steps
    /// between two runs can read the outputs that the body has published and must store every element of the ordinary
    /// outputs that it receives. A published output stays readable until the body changes it.
    ///
    /// The launch must have one program, which reaches every point in its entry region. The references name
    /// whole write-only parameters with [in-bounds](BoundaryPolicy::InBounds) windows. The body can publish an
    /// [output](PeerBinding::Output) on the next rank. If its only exchange also receives that parameter, the reference
    /// changes from the outgoing buffer to the incoming one owned by this rank. Only direct writes before this handoff
    /// and direct reads afterward are permitted, including accesses to slices. No transfer can use the parameter. Each
    /// rank must acquire its predecessor's writes before the second run.
    ///
    /// A [counted loop](crate::KernelContextExtension::for_loop) in the entry region can exchange outputs directly
    /// in its body. [`KernelDefinition::new`] expands each such loop before verification. An empty range forwards the
    /// initial state and contributes no points. If that leaves no exchanges or peer bindings, use the ordinary kernel
    /// definition directly.
    #[inline]
    pub fn exchange_points(&self) -> usize {
        self.segments.len() - 1
    }

    /// Returns the physical indices `(parameter, source)` of the gathered input and its local source, or [`None`] when
    /// the kernel does not gather an input. Both the complete copy and staged forms supply the first output.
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

    /// Returns the physical parameter index and combined output type of a [multicast](PeerBinding::MulticastOutput), or
    /// [`None`] when every output has one receiving device. The parameter's type describes one device's shard. A shard
    /// of `m` rows written by rank `r` occupies rows `r * m..(r + 1) * m` on every device. Backends must publish the
    /// combined output only after all writes are complete and visible to every receiver.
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

    /// Proves publication and progress for one kernel invocation per device. The row-major order of
    /// [`DeviceMesh::devices`] gives both the rank of each device and the order of the corresponding `steps`.
    ///
    /// Each rank runs the body once and can read its incoming outputs as soon as its last step completes. Every
    /// incoming write must therefore reach that rank through signals and waits. For example, a pair can exchange
    /// outputs as follows:
    ///
    /// ```text
    ///   rank 0    run ──► signal rank 1 ──► wait ──► read rank 1's output
    ///                              ╲       ╱
    ///                               ╲     ╱
    ///                               ╱     ╲
    ///                              ╱       ╲
    ///   rank 1    run ──► signal rank 0 ──► wait ──► read rank 0's output
    /// ```
    ///
    /// A [signal](PeerStep::Signal) before the run could reach the receiver before the write, so the check rejects it.
    /// Signals also publish any writes acquired by an earlier wait. A receiver may start as soon as a partial wait
    /// succeeds, so a signal from a particular writer is required only if the receiver cannot otherwise reach the read.
    /// Inputs are immutable and available to every rank before the first step. Arrivals that no wait consumes expire at
    /// the end of the launch.
    ///
    /// The same rule covers the whole protocol. Each run, transfer and final read has a set of accessed outputs. If two
    /// of them access the same storage and at least one writes, their order must be the same in every execution. A body
    /// with [exchange points](Self::exchange_points) has several runs. Each later run reads the outputs received at the
    /// preceding point, so all transfers into them must complete first. A rank that receives a peer output directly
    /// must wait for the preceding rank to publish it instead.
    ///
    /// The first run accesses every output unless the body receives the output at its first point without reading,
    /// writing or publishing it before that. Transfers can store such an output before this run and concurrently with
    /// it. No rank has to publish its inputs, so a gather or reduction can start without an initial signal and wait.
    ///
    /// Verification leaves the serialized kernel and the publication flags of [staged inputs](PeerStaging) unchanged.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] if the group sizes disagree, a step is invalid, a counter overflows, a wait has
    /// insufficient signals, progress depends on a cycle, or an incoming output can be read before publication.
    /// Transfers must use valid windows and order conflicting accesses. While a rank waits at an exchange point, they
    /// can read only its inputs and what it has published, and write only what it receives. They must store all of the
    /// latter. A peer output handed directly to its owner cannot participate in transfers. The total increment of each
    /// semaphore must fit in `u32`. Verification charges one [replay step](DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS)
    /// per step and signal destination for the initial replay and each check that holds a run or transfer back.
    pub fn verify_protocol<'a, const N: usize>(
        &'a self,
        mesh: &'a DeviceMesh,
        steps: [&[PeerStep<'a>]; N],
    ) -> Result<PeerProtocol<'a, N, Extension>, TypeError> {
        self.protocol(mesh, steps, true)
    }

    /// Prepares an explicit launch without proving that all permitted signal arrival orders publish each output and
    /// order conflicting transfers. Prefer [`Self::verify_protocol`]. This opt-out applies only to these steps. The
    /// kernel body, rank count, memory windows, semaphore counts and progress checks still apply.
    ///
    /// The resulting [protocol](PeerProtocol::is_verified) remains marked as unverified. The host interpreter refuses
    /// it, and a backend must never select it automatically. This choice belongs to the launch, leaving the serialized
    /// kernel and the compiled body unchanged.
    ///
    /// # Errors
    ///
    /// Returns the structural, counter and progress errors of [`Self::verify_protocol`]. A direct peer output
    /// [handoff](Self::exchange_points) always requires verification.
    ///
    /// # Safety
    ///
    /// For every launch using this protocol, the caller must ensure the initialization and visibility of each accessed
    /// window and order all overlapping accesses involving a write. This includes publishing every remote write before
    /// the receiver reads or reuses the storage. When relying on ordering provided by a specific backend, keep the
    /// protocol confined to launches that provide that ordering.
    pub unsafe fn unverified_protocol<'a, const N: usize>(
        &'a self,
        mesh: &'a DeviceMesh,
        steps: [&[PeerStep<'a>]; N],
    ) -> Result<PeerProtocol<'a, N, Extension>, TypeError> {
        self.protocol(mesh, steps, false)
    }

    /// Returns the ranks that store `parameter` for the body on `rank`. A peer output belongs to the next rank.
    fn owners(&self, parameter: usize, rank: usize) -> u8 {
        if self.multicast_output().is_some_and(|(index, _)| index == parameter) {
            u8::MAX >> (8 - self.ranks)
        } else if self.peers.contains(&PeerBinding::Output { parameter }) {
            1 << ((rank + 1) % self.ranks)
        } else {
            1 << rank
        }
    }

    /// Binds a concrete replay to the mesh. Only the proof over alternative arrival orders is optional.
    fn protocol<'a, const N: usize>(
        &'a self,
        mesh: &'a DeviceMesh,
        steps: [&[PeerStep<'a>]; N],
        verify_dependencies: bool,
    ) -> Result<PeerProtocol<'a, N, Extension>, TypeError> {
        if mesh.device_count() != N || self.ranks != N {
            return Err(TypeError::invalid(format!(
                "peer kernel expects {} ranks but got {} devices and {} step sequences",
                self.ranks,
                mesh.device_count(),
                N,
            )));
        }

        if !verify_dependencies && !self.handoffs.is_empty() {
            return Err(TypeError::invalid("a peer output handoff requires a verified protocol"));
        }

        let execution = self.execution(steps, verify_dependencies)?;
        Ok(PeerProtocol { kernel: self, mesh, steps: steps.map(<[_]>::to_vec), execution })
    }

    /// Validates counters before checking progress. A rank can consume part of a batch, reuse its local counter,
    /// or observe the same arrivals several times. Each invocation starts with zero counts.
    fn execution<const N: usize>(
        &self,
        steps: [&[PeerStep<'_>]; N],
        verify_dependencies: bool,
    ) -> Result<PeerExecution<N>, TypeError> {
        let mut counters = BTreeMap::<(usize, usize), PeerSemaphore>::new();
        let mut work = 0usize;
        let mut events = 0usize;
        for (rank, program) in steps.iter().enumerate() {
            let mut runs = 0usize;
            for &step in program.iter() {
                work = work.saturating_add(1);
                match step {
                    PeerStep::Run => runs += 1,
                    PeerStep::Signal(signals) => {
                        if signals.is_empty() {
                            return Err(TypeError::invalid(format!("peer rank {rank} has an empty signal batch")));
                        }

                        for ((target, semaphore), count) in PeerSignal::destinations(signals, N) {
                            work = work.saturating_add(1);
                            if target >= N || count == 0 {
                                return Err(TypeError::invalid(format!(
                                    "peer rank {rank} cannot signal rank {target} with count {count}",
                                )));
                            }

                            let counter = counters.entry((target, semaphore)).or_default();
                            counter.signals = counter.signals.checked_add(count).ok_or_else(|| {
                                TypeError::invalid(format!(
                                    "peer signal count overflows `u32` at rank {target} semaphore {semaphore}",
                                ))
                            })?;
                        }
                    }
                    PeerStep::Wait { semaphore, count } | PeerStep::Observe { semaphore, count } => {
                        if count == 0 {
                            return Err(TypeError::invalid(format!(
                                "peer rank {rank} semaphore {semaphore} requires a positive wait count",
                            )));
                        }

                        let counter = counters.entry((rank, semaphore)).or_default();
                        let needed = counter.consumed.saturating_add(u64::from(count));
                        counter.required = counter.required.max(needed);
                        if matches!(step, PeerStep::Wait { .. }) {
                            counter.consumed = needed;
                        }
                    }
                    PeerStep::Load { .. }
                    | PeerStep::Store { .. }
                    | PeerStep::MulticastStore { .. }
                    | PeerStep::LoadReduce { .. } => events += 1,
                }
            }

            let expected = self.segments.len();
            if runs != expected {
                return Err(TypeError::invalid(if expected == 1 {
                    format!("peer rank {rank} must run its kernel exactly once")
                } else {
                    format!(
                        "peer rank {rank} requires {expected} runs, one up to each exchange point and one to the end, \
                         but has {runs}",
                    )
                }));
            }
            events += runs;
        }

        for (&(rank, semaphore), counter) in &counters {
            if counter.required > u64::from(counter.signals) {
                return Err(TypeError::invalid(format!(
                    "peer rank {rank} semaphore {semaphore} waits for {} but receives {}",
                    counter.required, counter.signals,
                )));
            }
        }

        let replays = if verify_dependencies { 1 + events } else { 1 };
        if work.saturating_mul(replays) > DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS {
            return Err(TypeError::invalid("peer protocol exceeds the host replay budget"));
        }

        // Construction already verified initialization and disjointness for these kernels.
        let verified = self.exchange_points() != 0
            || self
                .peers
                .iter()
                .any(|binding| matches!(binding, PeerBinding::Output { .. } | PeerBinding::MulticastOutput { .. }));
        if !verified {
            self.definition.verify().map_err(|error| TypeError::invalid(error.to_string()))?;
        }

        let (mut execution, _) = PeerExecution::replay(self, steps, None)?;
        if verify_dependencies {
            self.verify_contents(&execution)?;
            let waits_for_readers = self.verify_order(steps, &execution)?;
            execution.verified = true;

            // A rank can end without a final rendezvous if no other rank accesses its arrays or counters afterward.
            // Other ranks have only three ways to do so, and each one has its own condition:
            //
            // - *Transfers:* `verify_order` holds back one transfer at a time and advances all ranks as far as
            //   possible. If a rank that owns the source still ends, it does not wait for this transfer, and the
            //   rendezvous is necessary. The same replay already rejects such a protocol for the destination of a
            //   transfer and for the outputs that a body writes on another rank.
            // - *Signals:* A rank that ends has received at least as many signals as its waits require. If this is the
            //   number that all ranks send to the counter, then none is still on its way. Otherwise, one can be. For
            //   example, rank 1 signals semaphores 0 and 1 in one step, whose signals arrive in any order. If rank 0
            //   only waits for semaphore 1, it can end before semaphore 0 changes.
            // - *Bodies That Read Peer Inputs:* The steps do not show these reads. For example, if every rank only runs
            //   such a body, the first one to end releases an input that another rank still reads. A body cannot read
            //   an output of another rank, because `PeerKernel::new` rejects it.
            execution.rendezvous = !waits_for_readers
                || counters.values().any(|counter| counter.required != u64::from(counter.signals))
                || self
                    .peers
                    .iter()
                    .any(|peer| !matches!(peer, PeerBinding::Output { .. } | PeerBinding::MulticastOutput { .. }));
        }

        Ok(execution)
    }

    /// Checks what each transfer can access at its position in `execution`. A source must hold values that its writer
    /// has published or that the group has stored since the writer stopped. A destination must belong to a body that
    /// has ended or that waits to receive it. The group must store every received element before the body continues.
    fn verify_contents<const N: usize>(&self, execution: &PeerExecution<N>) -> Result<(), TypeError> {
        let mut runs = [0; N];
        let mut stored = BTreeMap::<(usize, usize), InitializedRanges>::new();
        for event in &execution.events {
            let transfer = match *event {
                PeerEvent::Transfer(position) => &execution.transfers[position],
                PeerEvent::Run { rank, index, segment } => {
                    let received = segment.checked_sub(1).map(|point| &self.segments[point].received);
                    for &parameter in received.into_iter().flatten() {
                        // A direct handoff depends on a run rather than a transfer. The order proof checks that the
                        // owner cannot reach this run until the preceding rank has published every element.
                        if self.handoffs.contains_key(&parameter) {
                            continue;
                        }

                        let array = self.definition.operation().parameters()[parameter].r#type();
                        let addressing = ArrayAddressing::new(array.into_owned())
                            .map_err(|error| TypeError::invalid(error.to_string()))?;
                        let ranges = stored.remove(&(rank, parameter)).unwrap_or_default();
                        if !ranges.covers(&(0..addressing.storage_byte_len())) {
                            return Err(TypeError::invalid(format!(
                                "peer rank {rank} step {index} continues before every element of received output \
                                 {parameter} is stored",
                            )));
                        }
                    }
                    runs[rank] = segment + 1;
                    continue;
                }
            };

            let PeerTransfer { rank, index, source, destination, .. } = transfer;
            let writers = |mask: u8| (0..N).filter(move |writer| mask & (1 << writer) != 0);

            // The group can store and then read an output that the first segment only receives without waiting for its
            // owner. The replay is one of several orders, so whether the owner has run in it must not matter here.
            let first = &self.segments[0];
            let initialized = [source, destination]
                .into_iter()
                .filter(|access| {
                    !first.received.contains(&access.parameter) || first.writes.contains(&access.parameter)
                })
                .fold(0, |initialized, access| initialized | access.writers);

            if let Some(writer) = writers(initialized).find(|&writer| runs[writer] == 0) {
                return Err(TypeError::invalid(format!(
                    "peer rank {rank} step {index} can access an output before rank {writer} initializes it",
                )));
            }

            for writer in writers(source.writers) {
                let ranges = stored.get(&(writer, source.parameter));
                let segment = runs[writer].checked_sub(1).map(|segment| &self.segments[segment]);
                if !segment.is_some_and(|segment| segment.published.contains(&source.parameter))
                    && !ranges.is_some_and(|ranges| ranges.covers(&source.bytes))
                {
                    return Err(TypeError::invalid(format!(
                        "peer rank {} step {} reads output parameter {} before rank {} publishes it",
                        rank, index, source.parameter, writer,
                    )));
                }
            }

            for writer in writers(destination.writers).filter(|&writer| runs[writer] < self.segments.len()) {
                // Before the first run only an open output reaches this check, and the first segment receives it.
                if !self.segments[runs[writer].saturating_sub(1)].received.contains(&destination.parameter) {
                    return Err(TypeError::invalid(format!(
                        "peer rank {} step {} writes output parameter {} while rank {} does not receive it",
                        rank, index, destination.parameter, writer,
                    )));
                }
                stored.entry((writer, destination.parameter)).or_default().insert(destination.bytes.clone());
            }
        }

        Ok(())
    }

    /// Checks that every permitted execution orders conflicting accesses like `execution`. One successful replay cannot
    /// prove this, because another sender could satisfy a partial wait first. Instead, hold back each access in turn.
    /// If a later conflicting access is reachable without it, the two are unordered regardless of which sender happened
    /// to unblock the first replay. A final read follows every step of its rank, so it always comes last.
    ///
    /// Returns whether every rank also completes its steps only after all transfers that read its arrays.
    fn verify_order<const N: usize>(
        &self,
        steps: [&[PeerStep<'_>]; N],
        execution: &PeerExecution<N>,
    ) -> Result<bool, TypeError> {
        let mut waits_for_readers = true;
        for (position, &event) in execution.events.iter().enumerate() {
            let (rank, index) = execution.position(event);
            let (_, reached) = PeerExecution::replay(self, steps, Some((rank, index)))?;

            // Every handoff has the same producer and consumer. Holding the producer back must prevent the owner's
            // second run even when a signal from a different sender could satisfy a partial wait.
            if let PeerEvent::Run { segment: 0, .. } = event
                && let Some((&parameter, _)) = self.handoffs.first_key_value()
            {
                let reader = (rank + 1) % N;
                if steps[reader][..reached[reader]].iter().filter(|step| matches!(step, PeerStep::Run)).count() == 2 {
                    return Err(TypeError::invalid(format!(
                        "peer rank {reader} can receive output {parameter} before rank {rank} publishes it",
                    )));
                }
            }

            for &later in &execution.events[position + 1..] {
                let (other, step) = execution.position(later);
                if reached[other] > step
                    && let Some(parameter) = execution.conflict(self, event, later)
                {
                    return Err(TypeError::invalid(match (event, later) {
                        (PeerEvent::Run { .. }, _) if self.exchange_points() == 0 => format!(
                            "peer rank {other} step {step} can access an output before rank {rank} initializes it",
                        ),
                        (PeerEvent::Run { .. }, _) => format!(
                            "peer rank {other} step {step} can access output parameter {parameter} before the run at \
                             rank {rank} step {index}",
                        ),
                        (_, PeerEvent::Run { .. }) => format!(
                            "the run at peer rank {other} step {step} can start before rank {rank} step {index} \
                             accesses output parameter {parameter}",
                        ),
                        _ => {
                            format!("unordered peer transfers at rank {rank} step {index} and rank {other} step {step}",)
                        }
                    }));
                }
            }

            for reader in (0..N).filter(|&reader| reached[reader] == steps[reader].len()) {
                let write = match event {
                    PeerEvent::Run { segment, .. } => self.segments[segment]
                        .writes
                        .iter()
                        .find(|&&parameter| self.owners(parameter, rank) & (1 << reader) != 0)
                        .map(|parameter| (parameter, format!("rank {rank}"))),
                    PeerEvent::Transfer(transfer) => {
                        let PeerTransfer { source, destination, .. } = &execution.transfers[transfer];
                        waits_for_readers &= source.owners & (1 << reader) == 0;
                        (destination.owners & (1 << reader) != 0)
                            .then(|| (&destination.parameter, format!("rank {rank} step {index}")))
                    }
                };

                if let Some((parameter, writer)) = write {
                    return Err(TypeError::invalid(format!(
                        "peer rank {reader} can read output parameter {parameter} before {writer} writes it",
                    )));
                }
            }
        }

        Ok(waits_for_readers)
    }
}

impl<Extension> PeerKernel<Extension>
where
    EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
            Type = ArrayIrType,
            Value = ArrayIrValue<Array>,
            Constant = ArrayIrValue<Array>,
            Operation = KernelOperation<Extension>,
        >,
    Extension: KernelExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
{
    /// Interprets all devices on the host in rank order. Each slice supplies only local inputs in declaration order.
    /// Each returned vector starts with the [gathered input](PeerBinding::GatheredInput) if present, followed by the
    /// outputs in declaration order. A [peer output](PeerBinding::Output) comes from the preceding rank.
    /// A [multicast output](PeerBinding::MulticastOutput) combines every device's rows in rank order.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::validate_inputs`], [`Array::new`] for a gather or multicast, [`Add::add`]
    /// for a sum and [`KernelDefinition::interpret`] with `maximum_programs` applied per device. A kernel with
    /// [exchange points](Self::exchange_points) requires [`PeerProtocol::interpret`].
    pub fn interpret<const N: usize>(
        &self,
        inputs: [&[Array]; N],
        maximum_programs: usize,
    ) -> Result<[Vec<Array>; N], ProgramError> {
        let (arguments, gathered) = self.arguments(inputs)?;
        let mut outputs = std::array::from_fn(|_| Vec::new());
        for (output, arguments) in outputs.iter_mut().zip(arguments) {
            *output = self.definition.interpret(arguments, maximum_programs)?;
        }
        self.publish(outputs, gathered)
    }

    /// Resolves the arguments of each body in physical parameter order and returns them with the gathered input.
    fn arguments<const N: usize>(
        &self,
        inputs: [&[Array]; N],
    ) -> Result<([Vec<Array>; N], Option<Array>), ProgramError> {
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
        let arguments = std::array::from_fn(|rank| {
            let mut parameter_inputs = vec![None; self.definition.operation().parameters().len()];
            for (index, array) in self.local_inputs().zip(inputs[rank]) {
                parameter_inputs[index] = Some(array.clone());
            }

            for &binding in &self.peers {
                match binding {
                    PeerBinding::Input { parameter, source } | PeerBinding::StagedInput { parameter, source, .. } => {
                        let position = self.local.binary_search_by_key(&source, |pair| pair.0).unwrap();
                        parameter_inputs[parameter] = Some(inputs[(rank + N - 1) % N][position].clone());
                    }
                    PeerBinding::GatheredInput { parameter, .. } => parameter_inputs[parameter] = gathered.clone(),
                    PeerBinding::SummedInput { parameter, .. } => parameter_inputs[parameter] = summed.clone(),
                    PeerBinding::Output { .. } | PeerBinding::MulticastOutput { .. } => {}
                }
            }

            parameter_inputs.into_iter().flatten().collect()
        });
        Ok((arguments, gathered))
    }

    /// Gives each device the outputs that it owns after all bodies finished, preceded by the gathered input.
    fn publish<const N: usize>(
        &self,
        mut outputs: [Vec<Array>; N],
        gathered: Option<Array>,
    ) -> Result<[Vec<Array>; N], ProgramError> {
        if let Some((parameter, array)) = self.multicast_output() {
            // All shards have been initialized by their sole writers. Replace only the multicast output.
            let slot = self.definition.operation().parameter_slots().nth(parameter).and_then(|(_, slot)| slot).unwrap();
            let result = Array::new(array.clone(), outputs.each_ref().map(|rank| rank[slot].storage_bytes()).concat())?;
            for output in &mut outputs {
                output[slot] = result.clone();
            }
        } else {
            self.route_peer_outputs(&mut outputs);
        }

        if let Some(array) = gathered {
            for output in &mut outputs {
                output.insert(0, array.clone());
            }
        }

        Ok(outputs)
    }

    /// Moves each peer output from its writer to its owner. The first rank holds the preceding rank's output between
    /// swaps and keeps the last rank's output at the end.
    fn route_peer_outputs<T>(&self, outputs: &mut [Vec<T>]) {
        let (first, rest) = outputs.split_first_mut().unwrap();
        for (parameter, (_, output)) in self.definition.operation().parameter_slots().enumerate() {
            if let Some(slot) = output
                && self.peers.binary_search_by_key(&parameter, PeerBinding::parameter).is_ok()
            {
                for receiver in rest.iter_mut() {
                    swap(&mut first[slot], &mut receiver[slot]);
                }
            }
        }
    }
}

impl PeerKernel {
    /// Returns the type of a [gathered input](PeerBinding::GatheredInput) formed by concatenating two arrays of the
    /// given type along the first axis. The element type, trailing dimensions and layout stay the same.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] if the source is not a static, non-empty, unsharded, dense row-major device array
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
                TypeError::invalid(format!("{binding} requires a static non-empty array of positive rank"))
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

            /// Number of devices that execute the same definition.
            ranks: usize,
        }

        let source = Source::deserialize(deserializer)?;
        Self::new_with_ranks(source.definition, source.peers, source.ranks).map_err(serde::de::Error::custom)
    }
}

/// The checked steps of one peer launch, bound to a definition and [device order](DeviceMesh::devices).
/// [`PeerKernel::verify_protocol`] proves the dependencies before returning a protocol. The explicit
/// [opt-out](PeerKernel::unverified_protocol) leaves [`Self::is_verified`] false.
///
/// A backend with synchronization inside the kernel follows [`Self::steps`] on each rank and uses the resolved
/// [transfers](Self::transfers) for the memory operations. Without [exchange points](PeerKernel::exchange_points), it
/// can instead finish all bodies, execute the transfers in order and then publish the outputs. Unless the caller opts
/// out, verification checks the order of conflicting accesses even if the backend serializes every transfer.
#[derive(Debug)]
pub struct PeerProtocol<'a, const N: usize, Extension: KernelExtension = NoKernelExtension> {
    /// Definition whose binding and storage rules were used by the verifier.
    kernel: &'a PeerKernel<Extension>,

    /// Devices in rank order.
    mesh: &'a DeviceMesh,

    /// Each rank's instructions in program order, including the original signal batches.
    steps: [Vec<PeerStep<'a>>; N],

    /// One permitted execution of the steps.
    execution: PeerExecution<N>,
}

impl<'a, const N: usize, Extension: KernelExtension> PeerProtocol<'a, N, Extension> {
    /// Returns the definition that this protocol executes once per rank.
    pub fn kernel(&self) -> &'a PeerKernel<Extension> {
        self.kernel
    }

    /// Returns the physical placement in rank order.
    pub fn mesh(&self) -> &'a DeviceMesh {
        self.mesh
    }

    /// Returns whether the verifier proved that all conflicting accesses and output reads are ordered.
    pub fn is_verified(&self) -> bool {
        self.execution.verified
    }

    /// Returns whether a rank can complete its steps while another rank can still access its arrays or semaphores. A
    /// backend whose ranks can return at different times must then add a final rendezvous before it reuses their
    /// buffers. The result is also `true` for an [unverified](Self::is_verified) protocol, for a kernel that reads peer
    /// inputs, and if a rank receives more signals than its waits require.
    pub fn requires_final_rendezvous(&self) -> bool {
        self.execution.rendezvous
    }

    /// Returns the instructions of each rank, in mesh order. A backend with in-kernel synchronization can execute these
    /// directly, using the [resolved windows](Self::transfers) for the memory operations.
    pub fn steps(&self) -> &[Vec<PeerStep<'a>>; N] {
        &self.steps
    }

    /// Returns the ordered transfers to execute after the bodies and before publishing the outputs. The transfers of an
    /// [exchange point](PeerKernel::exchange_points) belong between two runs instead, where [`Self::steps`] places
    /// them. A backend without support for any of these operations must decline the launch.
    pub fn transfers(&self) -> &[PeerTransfer] {
        &self.execution.transfers
    }

    /// Interprets the verified steps with the per-device program limit of [`PeerKernel::interpret`]. The slices supply
    /// local inputs in the device order of [`Self::mesh`].
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] before execution for an [unverified protocol](PeerKernel::unverified_protocol).
    /// Propagates errors from [`PeerKernel::interpret`] and any load-reductions.
    pub fn interpret(&self, inputs: [&[Array]; N], maximum_programs: usize) -> Result<[Vec<Array>; N], ProgramError>
    where
        EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
        Extension: InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    {
        if !self.is_verified() {
            return Err(TypeError::invalid("cannot interpret an unverified peer protocol").into());
        }

        let kernel = self.kernel;
        if kernel.exchange_points() == 0 {
            // These bodies read only immutable inputs, so their relative order cannot change a result. Every transfer
            // follows the bodies that access its windows, and other bodies cannot observe it.
            let mut outputs = kernel.interpret(inputs, maximum_programs)?;
            for transfer in self.transfers() {
                let value = transfer.load(|rank, source| {
                    Ok(match source {
                        PeerBuffer::Input(index) => inputs[rank][index].clone(),
                        PeerBuffer::Output(index) => outputs[rank][index].clone(),
                    })
                })?;

                for (rank, outputs) in outputs.iter_mut().enumerate() {
                    transfer.store(rank, &value, &mut outputs[transfer.output_index()]);
                }
            }
            return Ok(outputs);
        }

        // A body also reads what the group stores at its exchange points. Keep every body suspended between its runs
        // and follow the verified order, which decides the contents of each transferred window.
        let (arguments, gathered) = kernel.arguments(inputs)?;
        let definition = kernel.definition();
        let invocations = arguments
            .into_iter()
            .map(|arguments| definition.specialize_for_execution(arguments))
            .collect::<Result<Vec<_>, _>>()?;
        let mut launches = invocations
            .iter()
            .map(|invocation| invocation.suspend(maximum_programs))
            .collect::<Result<Vec<_>, _>>()?;

        // Every device's storage in the order of its results. A gathered input precedes them and stays immutable.
        let mut storage = launches.iter().map(|launch| launch.outputs().cloned().collect()).collect::<Vec<Vec<_>>>();
        kernel.route_peer_outputs(&mut storage);
        let offset = usize::from(gathered.is_some());
        for event in &self.execution.events {
            match *event {
                PeerEvent::Run { rank, segment: 1, .. } if !kernel.handoffs.is_empty() => {
                    // The suspended references still point at the outgoing buffers. Only this rank runs while they hold
                    // its incoming values. Restore the outgoing values for later readers and publication.
                    let mut saved = Vec::with_capacity(kernel.handoffs.len());
                    for &slot in kernel.handoffs.values() {
                        let outgoing = &storage[(rank + 1) % N][slot];
                        let incoming = storage[rank][slot].read()?;
                        saved.push((outgoing, outgoing.swap(incoming)?));
                    }
                    launches[rank].resume()?;
                    for (outgoing, value) in saved {
                        outgoing.write(value)?;
                    }
                }
                PeerEvent::Run { rank, .. } => launches[rank].resume()?,
                PeerEvent::Transfer(position) => {
                    let transfer = &self.execution.transfers[position];
                    let value = transfer.load(|rank, source| match source {
                        PeerBuffer::Input(index) => Ok(inputs[rank][index].clone()),
                        PeerBuffer::Output(index) => storage[rank][index - offset].read(),
                    })?;

                    for (rank, outputs) in storage.iter().enumerate() {
                        outputs[transfer.output_index() - offset].update(|array| {
                            let mut array = array.clone();
                            transfer.store(rank, &value, &mut array);
                            Ok((array, ()))
                        })?;
                    }
                }
            }
        }

        let mut outputs = std::array::from_fn(|_| Vec::new());
        for ((output, launch), invocation) in outputs.iter_mut().zip(launches).zip(&invocations) {
            *output = launch.finish(invocation.output_types())?;
        }

        kernel.publish(outputs, gathered)
    }
}

/// Array that contains a [window](PeerAccess) of a transfer on each of its owners.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PeerBuffer {
    /// Position among the [local inputs](PeerKernel::local_inputs).
    Input(usize),

    /// Position among the results of [`PeerKernel::interpret`], counting any gathered input first.
    Output(usize),
}

/// A resolved window of an output or a local input. Rank masks describe physical owners and initializing writers
/// separately because a peer output on one rank is written by its predecessor, and one multicast window can span
/// several writers' shards.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeerAccess {
    /// Physical parameter index for diagnostics and alias checks.
    parameter: usize,

    /// Array that contains the window.
    buffer: PeerBuffer,

    /// Ranks storing this array.
    owners: u8,

    /// Ranks whose bodies write this range and must have published it before a transfer reads it. An input has none.
    writers: u8,

    /// Physical interval in each owner's buffer.
    bytes: Range<usize>,

    /// Common element type of every copy.
    data_type: DataType,
}

impl PeerAccess {
    /// Resolves a flat window in the receiver's layout, including its generating rank or shard range.
    fn new<Extension: KernelExtension>(
        kernel: &PeerKernel<Extension>,
        owners: u8,
        window: PeerWindow,
        elements: usize,
    ) -> Result<Self, TypeError> {
        let PeerWindow { parameter, offset } = window;
        if kernel.handoffs.contains_key(&parameter) {
            return Err(TypeError::invalid(format!("peer transfer cannot access handed-off output {parameter}")));
        }

        // Peer bindings of inputs are not local. Their contents can be sums or belong to another rank.
        let operation = kernel.definition.operation();
        let buffer = if let Ok(position) = kernel.local.binary_search_by_key(&parameter, |&(index, _)| index) {
            PeerBuffer::Input(position)
        } else if let Some((_, Some(slot))) = operation.parameter_slots().nth(parameter) {
            PeerBuffer::Output(slot + usize::from(kernel.gathered_input.is_some()))
        } else {
            return Err(TypeError::invalid(format!(
                "peer transfer requires a local input or an output at parameter {parameter}",
            )));
        };

        let multicast = kernel.multicast_output().filter(|&(index, _)| index == parameter);
        let array_type = multicast
            .map_or_else(|| operation.parameters()[parameter].r#type().into_owned(), |(_, r#type)| r#type.clone());
        let data_type = array_type.data_type();
        let addressing = ArrayAddressing::new(array_type).map_err(|error| TypeError::invalid(error.to_string()))?;
        let Some(end) = offset
            .checked_add(elements)
            .filter(|&end| elements > 0 && end <= addressing.element_count() && addressing.element_byte_width() > 0)
        else {
            return Err(TypeError::invalid(format!(
                "peer transfer of {elements} elements at offset {offset} requires a non-empty physical window \
                 in parameter {parameter}",
            )));
        };

        let bytes = addressing.range(offset..end).map_err(|error| TypeError::invalid(error.to_string()))?.bytes();
        let writers = if matches!(buffer, PeerBuffer::Input(_)) {
            0
        } else if multicast.is_some() {
            let shard = addressing.element_count() / kernel.ranks;
            let first = offset / shard;
            let last = (end - 1) / shard;
            (first..=last).fold(0, |mask, rank| mask | (1 << rank))
        } else if kernel.peers.contains(&PeerBinding::Output { parameter }) {
            // Rotate the active rank bits back one position. The last rank writes rank zero's output.
            (owners >> 1) | ((owners & 1) << (kernel.ranks - 1))
        } else {
            owners
        };

        Ok(Self { parameter, buffer, owners, writers, bytes, data_type })
    }

    /// Returns the declared parameter, suitable for lookup in [`PeerKernel::peers`].
    pub fn parameter(&self) -> usize {
        self.parameter
    }

    /// Returns the bit mask of ranks whose arrays contain the window. Bit `r` identifies rank `r`.
    pub fn owners(&self) -> u8 {
        self.owners
    }

    /// Returns the element type shared by both windows of this transfer.
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the array that contains the window on each [owner](Self::owners).
    pub fn buffer(&self) -> PeerBuffer {
        self.buffer
    }

    /// Returns the byte range in the array of each [owner](Self::owners).
    pub fn bytes(&self) -> Range<usize> {
        self.bytes.clone()
    }

    /// Returns the same range as [`Self::bytes`] in elements of the flattened array.
    pub fn elements(&self) -> Range<usize> {
        let width = ArrayAddressing::element_byte_width_for_data_type(self.data_type);
        self.bytes.start / width..self.bytes.end / width
    }

    /// Checks whether two accesses in the same protocol overlap in physical storage, even when the two steps address
    /// different aliases.
    pub fn overlaps(&self, other: &Self) -> bool {
        self.parameter == other.parameter
            && self.owners & other.owners != 0
            && self.bytes.start < other.bytes.end
            && other.bytes.start < self.bytes.end
    }
}

/// One transfer in the selected execution order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeerTransfer {
    /// Issuing rank.
    rank: usize,

    /// Position in that rank's program.
    index: usize,

    /// Window to snapshot before the write.
    source: PeerAccess,

    /// Output window on one or every rank.
    destination: PeerAccess,

    /// Optional combination over all source ranks.
    reduction: Option<PeerReduction>,
}

impl PeerTransfer {
    /// Resolves source and destination ownership before checking their physical ranges.
    fn new<Extension: KernelExtension>(
        kernel: &PeerKernel<Extension>,
        rank: usize,
        index: usize,
        step: PeerStep<'_>,
    ) -> Result<Self, TypeError> {
        let local = 1u8 << rank;
        let all = u8::MAX >> (8 - kernel.ranks);
        let remote = |target: usize| {
            if target >= kernel.ranks {
                return Err(TypeError::invalid(format!(
                    "peer rank {rank} step {index} addresses missing rank {target}",
                )));
            }
            Ok(1u8 << target)
        };

        let (from, to, source, destination, elements, reduction) = match step {
            PeerStep::Run | PeerStep::Signal(_) | PeerStep::Wait { .. } | PeerStep::Observe { .. } => {
                unreachable!("only data transfers have windows")
            }
            PeerStep::Load { rank, source, destination, elements } => {
                (remote(rank)?, local, source, destination, elements, None)
            }
            PeerStep::Store { rank, source, destination, elements } => {
                (local, remote(rank)?, source, destination, elements, None)
            }
            PeerStep::MulticastStore { source, destination, elements } => {
                (local, all, source, destination, elements, None)
            }
            PeerStep::LoadReduce { source, destination, elements, reduction } => {
                (all, local, source, destination, elements, Some(reduction))
            }
        };

        let source = PeerAccess::new(kernel, from, source, elements)?;
        let destination = PeerAccess::new(kernel, to, destination, elements)?;

        if matches!(destination.buffer, PeerBuffer::Input(_)) {
            return Err(TypeError::invalid(format!(
                "peer rank {rank} step {index} cannot write input parameter {}",
                destination.parameter,
            )));
        }

        let data_type = source.data_type;
        if data_type != destination.data_type {
            return Err(TypeError::invalid(format!(
                "peer rank {} step {} cannot copy `{}` elements into `{}`",
                rank, index, data_type, destination.data_type,
            )));
        }

        if let Some(reduction) = reduction {
            let integer = matches!(data_type, DataType::I32 | DataType::U32 | DataType::I64 | DataType::U64);
            let narrow = matches!(data_type, DataType::BF16 | DataType::F16 | DataType::F8E4M3FN | DataType::F8E5M2);
            let supported = match reduction {
                PeerReduction::Sum => integer || narrow || data_type == DataType::F32,
                PeerReduction::Min | PeerReduction::Max => integer || narrow,
                PeerReduction::And | PeerReduction::Or | PeerReduction::Xor => integer,
            };
            if !supported {
                return Err(TypeError::invalid(format!(
                    "peer rank {rank} step {index} cannot reduce `{data_type}` with `{reduction:?}`",
                )));
            }
        }

        Ok(Self { rank, index, source, destination, reduction })
    }

    /// Returns the issuing rank and the index in its [program](PeerProtocol::steps).
    pub fn position(&self) -> (usize, usize) {
        (self.rank, self.index)
    }

    /// Returns the window to read. A reduction reads the same byte range on every rank.
    pub fn source(&self) -> &PeerAccess {
        &self.source
    }

    /// Returns the window to write. A multicast writes the same byte range on every rank.
    pub fn destination(&self) -> &PeerAccess {
        &self.destination
    }

    /// Returns the position of the [destination](Self::destination) among the results of [`PeerKernel::interpret`],
    /// counting any gathered input first.
    pub fn output_index(&self) -> usize {
        match self.destination.buffer {
            PeerBuffer::Output(index) => index,
            PeerBuffer::Input(_) => unreachable!("only an output can be a destination"),
        }
    }

    /// Returns the combination of the source windows, or [`None`] for an ordinary copy.
    pub fn reduction(&self) -> Option<PeerReduction> {
        self.reduction
    }

    /// Reads the vector to write to each destination. `load` supplies the [source window](Self::source) for each owning
    /// rank in mesh order. Backends can gather these windows and pass their rows to this function to use the same
    /// reduction order and precision as the host interpreter.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if loading a window fails, its type or length differs from the declaration, or an
    /// operation required by the reduction fails.
    pub fn read<V>(&self, mut load: impl FnMut(usize) -> Result<V, ProgramError>) -> Result<V, ProgramError>
    where
        V: Typed<Type = ArrayType> + ConvertElementType + Add + Minimum + Maximum + And + Or + Xor,
    {
        let data_type = self.source.data_type;
        let expected = ArrayType::new_static(data_type, [self.source.elements().len()]);
        let mut inputs = (0..u8::BITS as usize).filter(|rank| self.source.owners & (1 << rank) != 0).map(|rank| {
            let value = load(rank)?;
            if value.r#type().shape() != expected.shape() || value.r#type().data_type() != data_type {
                return Err(ProgramError::Type(TypeError::invalid(format!(
                    "peer rank {} expected source window of type `{}` but got `{}`",
                    rank,
                    expected,
                    value.r#type(),
                ))));
            }

            Ok(value)
        });

        let mut value = inputs.next().unwrap()?;
        if let Some(reduction) = self.reduction {
            let widen = reduction == PeerReduction::Sum && data_type.is_floating_point() && data_type != DataType::F32;
            if widen {
                value = value.convert_element_type(DataType::F32)?;
            }

            for input in inputs {
                let input = if widen { input?.convert_element_type(DataType::F32)? } else { input? };
                value = match reduction {
                    PeerReduction::Sum => value.add(&input)?,
                    PeerReduction::Min => value.minimum(&input)?,
                    PeerReduction::Max => value.maximum(&input)?,
                    PeerReduction::And => value.and(&input)?,
                    PeerReduction::Or => value.or(&input)?,
                    PeerReduction::Xor => value.xor(&input)?,
                };
            }

            if widen {
                value = value.convert_element_type(data_type)?;
            }
        }

        Ok(value)
    }

    /// Reads the transferred vector on the host. `array` returns the complete array that contains the source on one
    /// rank. Load it before calling [`Self::store`] for any rank, so that a multicast may also update its own source.
    fn load(
        &self,
        mut array: impl FnMut(usize, PeerBuffer) -> Result<Array, ProgramError>,
    ) -> Result<Array, ProgramError> {
        let source = &self.source;
        let array_type = ArrayType::new_static(source.data_type, [source.elements().len()]);
        self.read(|rank| {
            let bytes = array(rank, source.buffer)?.storage_bytes()[source.bytes.clone()].to_vec();
            Array::new(array_type.clone(), bytes)
        })
    }

    /// Replaces the destination window in the complete array on `rank`, or does nothing if the rank has no destination.
    fn store(&self, rank: usize, value: &Array, output: &mut Array) {
        if self.destination.owners & (1 << rank) != 0 {
            output.storage_bytes_mut()[self.destination.bytes.clone()].copy_from_slice(value.storage_bytes());
        }
    }
}

/// Output accesses of a body between two exchange points. The first segment starts at the entry, and the last one ends
/// when the body returns. A body without points has a single segment that writes every output.
#[derive(Clone, Debug, Default)]
struct PeerSegment {
    /// Outputs that the body can read, including those received at the preceding point.
    reads: BTreeSet<usize>,

    /// Outputs that no other rank can access until the segment ends. The body writes them, publishes earlier writes to
    /// them or hands their storage over to the group. An output that the first segment only receives is missing here,
    /// because the group can store it from the start of the launch.
    writes: BTreeSet<usize>,

    /// Outputs that the group can read when the segment ends.
    published: BTreeSet<usize>,

    /// Outputs that the group must store completely before the next segment starts.
    received: BTreeSet<usize>,
}

impl PeerSegment {
    /// Checks that the sole point both publishes and receives this parameter. No reference may escape into another
    /// region or survive as an alias when the owner takes over. Initialization checks the whole publication before
    /// crediting any write of the exchange itself.
    fn hands_off<Extension: KernelExtension>(
        definition: &KernelDefinition<Extension>,
        segments: &[Self],
        parameter: usize,
    ) -> bool {
        let [sender, receiver] = segments else { return false };
        if !sender.published.contains(&parameter)
            || !sender.received.contains(&parameter)
            || sender.reads.contains(&parameter)
            || receiver.writes.contains(&parameter)
        {
            return false;
        }

        let entry = definition.body().entry_region_ref();
        let slot = entry.input_ids()[parameter];
        entry.instructions().iter().all(|instruction| {
            let uses = instruction.inputs().iter().filter(|&&input| input == slot).count();
            if instruction.operation().is_exchange() {
                return uses == 2;
            }

            uses == 0
                || matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_) | ArrayIrOperation::ReferenceWrite(_))
                )
        })
    }

    /// Splits the entry region at its exchange points. Attached regions count as part of their instruction.
    fn partition<Extension: KernelExtension>(definition: &KernelDefinition<Extension>) -> Vec<Self> {
        let entry = definition.body().entry_region_ref();
        let parameters = definition.operation().parameters();
        let is_output = |parameter: usize| {
            parameters
                .get(parameter)
                .is_some_and(|parameter| parameter.access() != KernelParameterAccess::ReadOnly)
        };

        // The latest contents of these outputs have not been published yet.
        let outputs = (0..parameters.len()).filter(|&parameter| is_output(parameter)).collect::<BTreeSet<_>>();
        let mut private = outputs.clone();
        let mut segments = Vec::new();
        let mut segment = Self::default();
        for (index, instruction) in entry.instructions().iter().enumerate() {
            let accesses = definition.references().analysis().analysis();
            let accesses = accesses.transitive_access(InstructionId::new(entry.id(), index));
            let selected = |other: ReferenceAccessMode| {
                accesses
                    .into_iter()
                    .flat_map(|accesses| accesses.access_modes())
                    .filter_map(move |(root, modes)| match *root {
                        ReferenceRoot::RegionInput { region, input_index }
                            if region == entry.id() && modes.iter().any(|&mode| mode != other) =>
                        {
                            Some(input_index)
                        }
                        _ => None,
                    })
                    .filter(|&parameter| is_output(parameter))
                    .collect::<BTreeSet<_>>()
            };

            let reads = selected(ReferenceAccessMode::Write);
            let writes = selected(ReferenceAccessMode::Read);
            if !instruction.operation().is_exchange() {
                segment.reads.extend(&reads);
                segment.writes.extend(&writes);
                private.extend(&writes);
                continue;
            }

            let used = |parameter: &&usize| {
                // The group can store an output that the first segment only receives from the start of the launch.
                !segments.is_empty() || reads.contains(*parameter) || segment.reads.contains(*parameter)
            };

            segment.writes.extend(private.intersection(&reads).chain(writes.iter().filter(used)));
            private.retain(|parameter| !reads.contains(parameter) && !writes.contains(parameter));
            segment.published = outputs
                .iter()
                .copied()
                .filter(|parameter| {
                    !private.contains(parameter) && (!writes.contains(parameter) || reads.contains(parameter))
                })
                .collect();
            segment.received = writes.clone();
            segments.push(std::mem::replace(&mut segment, Self { reads: writes, ..Self::default() }));
        }

        // The end of the body publishes everything that is left.
        segment.writes.extend(private);
        segment.published = outputs;
        segments.push(segment);
        segments
    }
}

/// Signal and wait bounds for a single semaphore on one rank.
#[derive(Default)]
struct PeerSemaphore {
    /// Sum of all increments in one invocation.
    signals: u32,

    /// Sum of the counts consumed by preceding waits.
    consumed: u64,

    /// Largest cumulative arrival count needed by any wait or observation.
    required: u64,
}

/// A step that accesses outputs, in the selected execution order.
#[derive(Copy, Clone, Debug)]
enum PeerEvent {
    /// One uninterrupted part of a body.
    Run {
        /// Rank that executes the body.
        rank: usize,

        /// Position in that rank's program.
        index: usize,

        /// Position in the segments of the kernel.
        segment: usize,
    },

    /// An explicit memory operation, identified by its position in [`PeerExecution::transfers`].
    Transfer(usize),
}

/// One deterministic replay of the rank programs.
#[derive(Debug)]
struct PeerExecution<const N: usize> {
    /// Set only after proving the dependencies in every permitted execution.
    verified: bool,

    /// Cleared only after proving that no rank completes its steps before the last remote access to its buffers.
    rendezvous: bool,

    /// Explicit memory operations in one permitted order.
    transfers: Vec<PeerTransfer>,

    /// The runs and transfers of all ranks in the same order.
    events: Vec<PeerEvent>,
}

impl<const N: usize> PeerExecution<N> {
    /// Advances each rank until it reaches a wait or the optional held step. Each counter has only one consumer, whose
    /// waits always occur in program order. Advancing another rank can only help that consumer, so the fixed point
    /// gives every step reachable without the held one. A stall without a held step proves a cycle.
    fn replay<Extension: KernelExtension>(
        kernel: &PeerKernel<Extension>,
        steps: [&[PeerStep<'_>]; N],
        hold: Option<(usize, usize)>,
    ) -> Result<(Self, [usize; N]), TypeError> {
        let mut execution = Self { verified: false, rendezvous: true, transfers: Vec::new(), events: Vec::new() };
        let mut counters = BTreeMap::<(usize, usize), u32>::new();
        let mut positions = [0; N];
        let mut runs = [0; N];
        loop {
            let mut advanced = false;
            let mut blocked = None;
            for (rank, program) in steps.iter().enumerate() {
                while let Some(&step) = program.get(positions[rank]) {
                    if hold == Some((rank, positions[rank])) {
                        break;
                    }

                    match step {
                        PeerStep::Run => {
                            execution.events.push(PeerEvent::Run { rank, index: positions[rank], segment: runs[rank] });
                            runs[rank] += 1;
                        }
                        PeerStep::Signal(signals) => {
                            for (target, count) in PeerSignal::destinations(signals, N) {
                                *counters.entry(target).or_default() += count;
                            }
                        }
                        PeerStep::Wait { semaphore, count } | PeerStep::Observe { semaphore, count } => {
                            let available = counters.entry((rank, semaphore)).or_default();
                            if *available < count {
                                blocked.get_or_insert((rank, semaphore));
                                break;
                            }

                            if matches!(step, PeerStep::Wait { .. }) {
                                *available -= count;
                            }
                        }
                        PeerStep::Load { .. }
                        | PeerStep::Store { .. }
                        | PeerStep::MulticastStore { .. }
                        | PeerStep::LoadReduce { .. } => {
                            if hold.is_none() {
                                execution.events.push(PeerEvent::Transfer(execution.transfers.len()));
                                execution.transfers.push(PeerTransfer::new(kernel, rank, positions[rank], step)?);
                            }
                        }
                    }

                    positions[rank] += 1;
                    advanced = true;
                }
            }

            let Some((rank, semaphore)) = blocked else { break };
            if !advanced {
                if hold.is_some() {
                    break;
                }
                return Err(TypeError::invalid(format!("peer wait cycle blocks rank {rank} at semaphore {semaphore}")));
            }
        }

        Ok((execution, positions))
    }

    /// Returns the rank that executes `event` and the index of the step in its program.
    fn position(&self, event: PeerEvent) -> (usize, usize) {
        match event {
            PeerEvent::Run { rank, index, .. } => (rank, index),
            PeerEvent::Transfer(transfer) => self.transfers[transfer].position(),
        }
    }

    /// Returns an output that both events access in the same storage, provided that at least one of them writes it.
    /// Bodies on different ranks write disjoint storage. [`PeerKernel::verify_order`] checks direct handoffs
    /// separately.
    fn conflict<Extension: KernelExtension>(
        &self,
        kernel: &PeerKernel<Extension>,
        first: PeerEvent,
        second: PeerEvent,
    ) -> Option<usize> {
        match (first, second) {
            (PeerEvent::Run { .. }, PeerEvent::Run { .. }) => None,
            (PeerEvent::Transfer(first), PeerEvent::Transfer(second)) => {
                let (first, second) = (&self.transfers[first], &self.transfers[second]);
                let destination = &first.destination;
                (first.source.overlaps(&second.destination)
                    || destination.overlaps(&second.source)
                    || destination.overlaps(&second.destination))
                .then_some(second.destination.parameter)
            }
            (PeerEvent::Run { rank, segment, .. }, PeerEvent::Transfer(transfer))
            | (PeerEvent::Transfer(transfer), PeerEvent::Run { rank, segment, .. }) => {
                // Only the writer can read a window used in a transfer. Direct handoffs exclude transfers.
                let PeerTransfer { source, destination, .. } = &self.transfers[transfer];
                let PeerSegment { reads, writes, .. } = &kernel.segments[segment];
                let accesses = |access: &PeerAccess, written: bool| {
                    access.writers & (1 << rank) != 0
                        && (writes.contains(&access.parameter) || written && reads.contains(&access.parameter))
                };
                [(source, false), (destination, true)]
                    .into_iter()
                    .find(|&(access, written)| accesses(access, written))
                    .map(|(access, _)| access.parameter)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayElement, ArrayReferenceTransform, ArraySliceAxis, Broadcast, Context, Device, DimensionBounds,
        DimensionVariable, Layout, LogicalMesh, MeshAxis, MeshAxisType, Mul, ReferenceAddUpdate,
        ReferenceAtomicAddUpdate, ReferenceRead, ReferenceSwap, ReferenceWrite, Reshape, Sharding, StridedLayout,
        TiledLayout,
    };
    use ryft_macros::kernel;

    use crate::authoring::{KernelContextExtension, ParameterWindow};
    use crate::calls::{KernelCallOperation, KernelParameter, KernelTracer};
    use crate::grids::{Grid, GridAxis};
    use crate::initialization::KernelInitializationError;
    use crate::operations::tests::TestExtension;
    use crate::validation::KernelParameterAccess::{ReadOnly, ReadWrite, WriteOnly};

    use super::PeerBinding::{GatheredInput, Input, MulticastOutput, Output, StagedInput, SummedInput};
    use super::PeerSignal::{Multicast, Single};
    use super::PeerStep::{Load, LoadReduce, MulticastStore, Observe, Run, Signal, Store, Wait};
    use super::*;

    #[kernel(crate = "crate")]
    fn send(
        #[input(data_type = I32, rank = 0)] local: &Array,
        #[output(peer, data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(local.load());
    }

    #[kernel(crate = "crate", extension = TestExtension)]
    fn windows(
        #[input(data_type = U32, rank = 1)] local: &Array,
        #[output(multicast, data_type = U32, shape = [4])] combined: &mut Array,
        #[output(data_type = U32, shape = [4])] result: &mut Array,
    ) {
        combined.store(local.load());
        result.store(local.load());
    }

    /// Creates a manual mesh over `count` devices. Descending device identifiers distinguish devices from ranks.
    fn mesh(count: usize) -> DeviceMesh {
        let axis = MeshAxis::new("device", count, MeshAxisType::Manual).unwrap();
        let devices = (0..count).rev().map(|device| Device::new(device, 0)).collect();
        DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices).unwrap()
    }

    /// Pauses a body that publishes the first `publish` references and receives the remaining ones.
    fn exchange(publish: usize, references: &[&KernelTracer<TestExtension>]) -> Result<(), ProgramError> {
        let receive = references.len() - publish;
        let inputs = references.iter().map(|&reference| reference.clone()).collect::<Vec<_>>();
        let operation = KernelOperation::Extension(TestExtension::Exchange { publish, receive });
        references[0].context().bind(operation, vec![], &inputs).map(drop)
    }

    /// Traces a one-program body over an `u32[2]` input followed by `u32` outputs with the specified element counts.
    fn exchanging(
        outputs: &[usize],
        body: impl FnOnce(&[KernelTracer<TestExtension>]) -> Result<(), ProgramError>,
    ) -> KernelDefinition<TestExtension> {
        let input = KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [2]), ReadOnly).unwrap();
        let outputs = outputs.iter().map(|&elements| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [elements]), WriteOnly).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), once(input).chain(outputs).collect()).unwrap();
        KernelDefinition::trace(call, |(references, _)| body(&references)).unwrap()
    }

    /// Doubles the input, receives a combined array and doubles that array. `elements` is its element count.
    fn combine(elements: usize, ranks: usize) -> PeerKernel<TestExtension> {
        let definition = exchanging(&[2, elements, elements], |references| {
            let [local, partial, combined, result] = references else { unreachable!() };
            let value = local.read()?;
            partial.write(&value.add(&value)?)?;
            exchange(1, &[partial, combined])?;
            let value = combined.read()?;
            result.write(&value.add(&value)?)
        });
        PeerKernel::new_with_ranks(definition, vec![], ranks).unwrap()
    }

    /// Publishes the local input on the next rank and multiplies it by the input from the preceding rank.
    fn handoff(ranks: usize) -> PeerKernel<TestExtension> {
        let definition = exchanging(&[2, 2], |references| {
            let [local, slot, result] = references else { unreachable!() };
            let value = local.read()?;
            slot.write(&value)?;
            exchange(1, &[slot, slot])?;
            result.write(&value.mul(&slot.read()?)?)
        });
        PeerKernel::new_with_ranks(definition, vec![Output { parameter: 1 }], ranks).unwrap()
    }

    #[test]
    fn test_peer_signal_destinations() {
        let signals = [Single { rank: 2, semaphore: 1, count: 4 }, Multicast { semaphore: 0, count: 1 }];
        assert_eq!(
            PeerSignal::destinations(&signals, 3).collect::<Vec<_>>(),
            [((2, 1), 4), ((0, 0), 1), ((1, 0), 1), ((2, 0), 1)],
        );
    }

    #[test]
    fn test_peer_kernel_new() {
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let input = KernelParameter::whole_array(vector.clone(), ReadOnly).unwrap();
        let output = input.clone().with_access(WriteOnly);
        let other = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [2]), ReadOnly).unwrap();
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input.clone(), output, input.clone(), input, other]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();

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
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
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
            let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(operation, |_| Ok(())).unwrap();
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
            let definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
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
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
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
            let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![staged]).unwrap_err(),
                KernelError::Type(TypeError::invalid(
                    "peer staging requires an explicit grid of non-empty parallel axes",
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
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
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
        // The `U8` flags and the `F32` copies exceed the host array limit. With several staged inputs each fits
        // individually, but their sum exceeds the limit and can even overflow `usize`.
        let length = isize::MAX as usize / size_of::<u32>() + 1;
        for (data_type, chunk_elements) in [(DataType::U8, 1), (DataType::F32, 4)] {
            for (copies, size) in [(1, length), (2, length / 2), (4, length / 2)] {
                let input = (ArrayType::new_static(data_type, [size]), ReadOnly, ParameterWindow::WholeArray);
                let grid = Grid::new(vec![GridAxis::parallel(1)]).unwrap();
                let operation = KernelCallOperation::from_windows(grid, vec![input; copies + 1], vec![]).unwrap();
                let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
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
        let invalid = "peer sum requires a non-empty `I32` or `U32` array";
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
            let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![binding]).unwrap_err(),
                KernelError::Type(TypeError::invalid(message)),
            );
        }

        let input = KernelParameter::whole_array(vector, ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![input; 3]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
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
            (ArrayType::scalar(DataType::U32), "multicast output requires a static non-empty array of positive rank"),
            (
                ArrayType::new_static(DataType::I32, [0]),
                "multicast output requires a static non-empty array of positive rank",
            ),
            (
                ArrayType::new_static(DataType::U32, [isize::MAX as usize / (2 * size_of::<u32>()) + 1]),
                "multicast output storage exceeds the host array limit",
            ),
        ] {
            let input = KernelParameter::whole_array(shard, ReadOnly).unwrap();
            let output = input.clone().with_access(WriteOnly);
            let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
            let definition: KernelDefinition =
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
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let binding = GatheredInput { parameter: 0, source: 2, chunk_elements: None };
        let kernel = PeerKernel::new_with_ranks(definition.clone(), vec![binding], 3).unwrap();
        assert_eq!(kernel.ranks(), 3);
        assert_eq!(kernel.local_inputs().collect::<Vec<_>>(), [1, 2]);
        assert_eq!(kernel.gathered_input(), Some((0, 2)));
        assert_eq!(kernel.staging(), None);

        for peers in [
            vec![StagedInput { parameter: 1, source: 2, chunk_elements: 1 }],
            vec![GatheredInput { parameter: 0, source: 2, chunk_elements: Some(1) }],
            vec![binding, Input { parameter: 1, source: 2 }],
            vec![binding, Output { parameter: 1 }],
        ] {
            assert_eq!(
                PeerKernel::new_with_ranks(definition.clone(), peers, 3).unwrap_err(),
                KernelError::Type(TypeError::invalid(
                    "groups over two require direct bindings or one unchunked gather, sum or multicast output",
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
    fn test_peer_kernel_new_exchange_points() {
        // The point can publish a peer output. A separate result must be local.
        let definition = exchanging(&[2, 2], |references| {
            let [local, partial, total] = references else { unreachable!() };
            partial.write(&local.read()?)?;
            exchange(1, &[partial, total])
        });
        let published = PeerKernel::new(definition.clone(), vec![Output { parameter: 1 }]).unwrap();
        assert_eq!(published.exchange_points(), 1);
        for (peers, ranks, message) in [
            (
                vec![Output { parameter: 2 }],
                3,
                "peer output 2 requires direct stores before a single exchange that publishes and receives it, and \
                 only direct reads afterward",
            ),
            (vec![MulticastOutput { parameter: 1 }], 2, "a multicast output cannot be combined with exchange points"),
        ] {
            assert_eq!(
                PeerKernel::new_with_ranks(definition.clone(), peers, ranks).unwrap_err(),
                KernelError::Type(TypeError::invalid(message)),
            );
        }

        // Publishing does not entitle the body to read an output on the other device.
        let definition = exchanging(&[2, 2, 2], |references| {
            let [local, partial, total, result] = references else { unreachable!() };
            partial.write(&local.read()?)?;
            exchange(1, &[partial, total])?;
            result.write(&partial.read()?)
        });
        assert_eq!(
            PeerKernel::new(definition, vec![Output { parameter: 1 }]).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer output 1 must be a write-only result accessed only by stores")),
        );
    }

    #[test]
    fn test_peer_kernel_new_handoff() {
        // Receiving the slot does not initialize the missing element of the outgoing publication.
        let incomplete = exchanging(&[3], |references| {
            let [local, slot] = references else { unreachable!() };
            let prefix = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] };
            slot.write_through(&local.read()?, &[prefix], &[])?;
            exchange(1, &[slot, slot])
        });
        let region = incomplete.body().entry_region_ref().id();
        assert_eq!(
            PeerKernel::new(incomplete, vec![Output { parameter: 1 }]).unwrap_err(),
            KernelError::Program(ProgramError::custom(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::RegionInput { region, input_index: 1 },
            })),
        );

        // Access changes once, from writing the next rank's slot to reading the local one.
        let early = exchanging(&[2, 2], |references| {
            let [local, slot, result] = references else { unreachable!() };
            slot.write(&local.read()?)?;
            result.write(&slot.read()?)?;
            exchange(1, &[slot, slot])
        });
        let overwrite = exchanging(&[2], |references| {
            let [local, slot] = references else { unreachable!() };
            let value = local.read()?;
            slot.write(&value)?;
            exchange(1, &[slot, slot])?;
            slot.write(&value)
        });
        let repeated = exchanging(&[2], |references| {
            let [local, slot] = references else { unreachable!() };
            slot.write(&local.read()?)?;
            exchange(1, &[slot, slot])?;
            exchange(1, &[slot, slot])
        });
        // A reference carried into a loop is not a direct read from the entry parameter.
        let carried = exchanging(&[2, 2], |references| {
            let [local, slot, result] = references else { unreachable!() };
            let value = local.read()?;
            slot.write(&value)?;
            exchange(1, &[slot, slot])?;
            let state = local.context().for_loop(0..2, None, vec![slot.clone(), value], |_, mut state| {
                state[1] = state[1].add(&state[0].read()?)?;
                Ok(state)
            })?;
            result.write(&state[1])
        });
        for definition in [early, overwrite, repeated, carried] {
            assert_eq!(
                PeerKernel::new(definition, vec![Output { parameter: 1 }]).unwrap_err(),
                KernelError::Type(TypeError::invalid(
                    "peer output 1 requires direct stores before a single exchange that publishes and receives it, \
                     and only direct reads afterward",
                )),
            );
        }
    }

    #[test]
    fn test_peer_kernel_peer_permutation() {
        let kernel = send::definition(&ArrayType::scalar(DataType::I32)).unwrap();
        assert_eq!(kernel.peer_permutation().collect::<Vec<_>>(), [(0, 1), (1, 0)]);

        let ring = PeerKernel::new_with_ranks(kernel.definition().clone(), kernel.peers().to_vec(), 4).unwrap();
        assert_eq!(ring.peer_permutation().collect::<Vec<_>>(), [(0, 1), (1, 2), (2, 3), (3, 0)]);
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
                    "peer gather requires a static non-empty array of positive rank",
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
        let mut source = serde_json::to_value(&kernel).unwrap();
        assert!(source.get("gathered_input").is_none());
        assert_eq!(source["ranks"], 2);
        let restored = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(restored.ranks(), 2);
        assert_eq!(restored.peers(), &[GatheredInput { parameter: 1, source: 0, chunk_elements: None }]);
        assert_eq!(restored.gathered_input(), Some((1, 0)));
        assert_eq!(restored.staging(), None);

        source.as_object_mut().unwrap().remove("ranks");
        assert_eq!(serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(), "missing field `ranks`");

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
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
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
    fn test_peer_kernel_exchange_points() {
        assert_eq!(send::definition(&ArrayType::scalar(DataType::I32)).unwrap().exchange_points(), 0);
        for ranks in [2, 8] {
            let kernel = combine(2, ranks);
            assert_eq!((kernel.exchange_points(), kernel.ranks()), (1, ranks));
            assert!(kernel.peers().is_empty());
        }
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
    fn test_peer_kernel_verify_protocol() {
        let kernel = send::definition(&ArrayType::scalar(DataType::I32)).unwrap();
        let mesh = mesh(2);
        let first = [
            Observe { semaphore: 0, count: 2 },
            Wait { semaphore: 0, count: 1 },
            Wait { semaphore: 0, count: 1 },
            Run,
            Signal(&[Single { rank: 1, semaphore: 0, count: 1 }]),
        ];
        let second = [Run, Signal(&[Single { rank: 0, semaphore: 0, count: 2 }]), Wait { semaphore: 0, count: 1 }];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second]).unwrap();
        assert!(std::ptr::eq(protocol.kernel(), &kernel));
        assert_eq!(protocol.steps(), &[first.to_vec(), second.to_vec()]);
        assert_eq!(protocol.mesh().devices(), [Device::new(1, 0), Device::new(0, 0)]);
        assert!(protocol.transfers().is_empty());

        assert_eq!(
            kernel.verify_protocol(&mesh, [&first]).unwrap_err(),
            TypeError::invalid("peer kernel expects 2 ranks but got 2 devices and 1 step sequences"),
        );

        // The deterministic replay sees rank 0's signal first. Rank 1 could also satisfy its wait with its own
        // multicast before rank 0 starts. Only waiting for both arrivals rules out the race.
        let send = Signal(&[Single { rank: 1, semaphore: 0, count: 1 }]);
        let release = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let wait = Wait { semaphore: 0, count: 1 };
        let first = [Run, send, wait];
        assert_eq!(
            kernel.verify_protocol(&mesh, [&first, &[Run, release, wait]]).unwrap_err(),
            TypeError::invalid("peer rank 1 can read output parameter 1 before rank 0 writes it"),
        );
        kernel.verify_protocol(&mesh, [&first, &[Run, release, wait, wait]]).unwrap();
    }

    #[test]
    fn test_peer_kernel_verify_protocol_transfers() {
        #[kernel(crate = "crate")]
        fn concatenate(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(gather = local)] both: &Array,
            #[output(data_type = I32, shape = [4])] result: &mut Array,
        ) {
            result.store(both.load());
        }

        let array_type = ArrayType::new_static(DataType::I32, [2]);
        let kernel = concatenate::definition(&array_type).unwrap();
        let mesh = mesh(2);
        let publish = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let store = Store { rank: 1, source: PeerWindow::new(2, 0), destination: PeerWindow::new(2, 2), elements: 2 };
        let first = [Run, publish, acquire, store, Signal(&[Single { rank: 1, semaphore: 1, count: 1 }])];
        let second = [Run, publish, acquire, Wait { semaphore: 1, count: 1 }];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second]).unwrap();

        // The gathered input occupies slot 0. The two element offsets map to different byte ranges in slot 1.
        let [transfer] = protocol.transfers() else { panic!("expected one peer store") };
        assert_eq!(transfer.reduction(), None);
        assert_eq!(transfer.source().parameter(), 2);
        assert_eq!(transfer.source().owners(), 0b01);
        assert_eq!(transfer.source().buffer(), PeerBuffer::Output(1));
        assert_eq!(transfer.source().bytes(), 0..8);
        assert_eq!(transfer.destination().owners(), 0b10);
        assert_eq!(transfer.destination().buffer(), PeerBuffer::Output(1));
        assert_eq!(transfer.output_index(), 1);
        assert_eq!(transfer.destination().bytes(), 8..16);
    }

    #[test]
    fn test_peer_kernel_verify_protocol_publication() {
        let first = [Array::scalar(7i32).unwrap()];
        let second = [Array::scalar(2i32).unwrap()];
        let inputs = [first.as_slice(), second.as_slice()];
        let kernel = send::definition(&first[0].r#type()).unwrap();
        let mesh = mesh(2);
        let send_first = Signal(&[Single { rank: 1, semaphore: 0, count: 1 }]);
        let send_second =
            Signal(&[Single { rank: 0, semaphore: 0, count: 2 }, Single { rank: 0, semaphore: 1, count: 1 }]);
        let wait_first = Wait { semaphore: 0, count: 1 };
        let wait_second = Wait { semaphore: 0, count: 2 };
        let wait_extra = Wait { semaphore: 1, count: 1 };

        // Rank 1 runs first. Rank 0 acquires the parallel signals in reverse order before sending its own output.
        let steps = [&[wait_extra, wait_second, Run, send_first][..], &[Run, send_second, wait_first]];
        assert_eq!(
            kernel.verify_protocol(&mesh, steps).unwrap().interpret(inputs, 1),
            Ok([second.to_vec(), first.to_vec()])
        );

        // Releasing the counters early can publish both signals before the store. Matching counts alone do not
        // guarantee that the receiver can see the output.
        let early = [&[Run, send_first, wait_second, wait_extra][..], &[send_second, Run, wait_first]];
        assert_eq!(
            kernel.verify_protocol(&mesh, early).unwrap_err(),
            TypeError::invalid("peer rank 0 can read output parameter 1 before rank 1 writes it")
        );

        let cycle = [&[Run, wait_extra, wait_second, send_first][..], &[Run, wait_first, send_second]];
        assert_eq!(
            kernel.verify_protocol(&mesh, cycle).unwrap_err(),
            TypeError::invalid("peer wait cycle blocks rank 0 at semaphore 1")
        );
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, wait_second], &[Run]]).unwrap_err(),
            TypeError::invalid("peer rank 0 semaphore 0 waits for 2 but receives 0")
        );

        // Rank 0 consumes just one of the two increments on semaphore 0. The surplus expires after the call.
        let partial = [&[Run, send_first, wait_first, wait_extra][..], &[Run, send_second, wait_first]];
        assert_eq!(
            kernel.verify_protocol(&mesh, partial).unwrap().interpret(inputs, 1),
            Ok([second.to_vec(), first.to_vec()])
        );
    }

    #[test]
    fn test_peer_kernel_verify_protocol_conflicts() {
        let input = [Array::vector(vec![1u32, 2, 3, 4]).unwrap()];
        let inputs = [input.as_slice(); 2];
        let kernel = windows::definition(&input[0].r#type()).unwrap();
        let mesh = mesh(2);
        let publish = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let local = PeerWindow::new(2, 0);
        let store = Store { rank: 1, source: local, destination: PeerWindow::new(1, 1), elements: 2 };
        let load = Load { rank: 1, source: PeerWindow::new(1, 2), destination: local, elements: 1 };

        // The remote store aliases both a local read and a multicast write. A final barrier allows the host to observe
        // the writes, but it cannot order the conflicting accesses.
        let first = [Run, publish, acquire, store, publish, acquire];
        let overwrite = MulticastStore { source: local, destination: PeerWindow::new(1, 2), elements: 1 };
        for conflict in [load, overwrite] {
            let second = [Run, publish, acquire, conflict, publish, acquire];
            assert_eq!(
                kernel.verify_protocol(&mesh, [&first, &second]).unwrap_err(),
                TypeError::invalid("unordered peer transfers at rank 1 step 3 and rank 0 step 3")
            );
        }

        let adjacent = Load { rank: 1, source: PeerWindow::new(1, 3), destination: local, elements: 1 };
        let disjoint = [Run, publish, acquire, adjacent, publish, acquire];
        let outputs = kernel.verify_protocol(&mesh, [&first, &disjoint]).unwrap().interpret(inputs, 1).unwrap();
        assert_eq!(outputs[1][1], Array::vector(vec![4u32, 2, 3, 4]).unwrap());

        assert_eq!(
            kernel.verify_protocol(&mesh, [&first[..4], &disjoint[..3]]).unwrap_err(),
            TypeError::invalid("peer rank 1 can read output parameter 1 before rank 0 step 3 writes it")
        );
        assert_eq!(
            kernel
                .verify_protocol(&mesh, [&[Run, publish, acquire], &[Run, load, publish, acquire]])
                .unwrap_err(),
            TypeError::invalid("peer rank 1 step 1 can access an output before rank 0 initializes it")
        );
    }

    #[test]
    fn test_peer_kernel_verify_protocol_invalid_steps() {
        let input = [Array::scalar(3i32).unwrap()];
        let kernel = send::definition(&input[0].r#type()).unwrap();
        let mesh = mesh(2);
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, Run], &[Run]]).unwrap_err(),
            TypeError::invalid("peer rank 0 must run its kernel exactly once")
        );
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, Signal(&[])], &[Run]]).unwrap_err(),
            TypeError::invalid("peer rank 0 has an empty signal batch")
        );

        let empty = Signal(&[Single { rank: 1, semaphore: 0, count: 0 }]);
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, empty], &[Run]]).unwrap_err(),
            TypeError::invalid("peer rank 0 cannot signal rank 1 with count 0")
        );
        let missing = Signal(&[Single { rank: 2, semaphore: 0, count: 1 }]);
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, missing], &[Run]]).unwrap_err(),
            TypeError::invalid("peer rank 0 cannot signal rank 2 with count 1")
        );
        let overflow =
            Signal(&[Multicast { semaphore: 4, count: u32::MAX }, Single { rank: 1, semaphore: 4, count: 1 }]);
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, overflow], &[Run]]).unwrap_err(),
            TypeError::invalid("peer signal count overflows `u32` at rank 1 semaphore 4")
        );

        let zero = Wait { semaphore: 0, count: 0 };
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run], &[Run, zero]]).unwrap_err(),
            TypeError::invalid("peer rank 1 semaphore 0 requires a positive wait count")
        );
        let wait = Wait { semaphore: 0, count: 1 };
        let signal = Signal(&[Single { rank: 1, semaphore: 0, count: 1 }]);
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, signal], &[Run, wait, wait]]).unwrap_err(),
            TypeError::invalid("peer rank 1 semaphore 0 waits for 2 but receives 1")
        );
    }

    #[test]
    fn test_peer_kernel_verify_protocol_invalid_windows() {
        let input = [Array::scalar(7i32).unwrap()];
        let kernel = send::definition(&input[0].r#type()).unwrap();
        let mesh = mesh(2);
        let output = PeerWindow::new(1, 0);
        let missing = Load { rank: 2, source: output, destination: output, elements: 1 };
        let immutable = Store { rank: 0, source: output, destination: PeerWindow::new(0, 0), elements: 1 };
        let undeclared = Load { rank: 0, source: PeerWindow::new(2, 0), destination: output, elements: 1 };
        let invalid = MulticastStore { source: PeerWindow::new(1, 1), destination: output, elements: 1 };

        for (step, error) in [
            (missing, "peer rank 0 step 1 addresses missing rank 2"),
            (immutable, "peer rank 0 step 1 cannot write input parameter 0"),
            (undeclared, "peer transfer requires a local input or an output at parameter 2"),
            (invalid, "peer transfer of 1 elements at offset 1 requires a non-empty physical window in parameter 1"),
        ] {
            assert_eq!(kernel.verify_protocol(&mesh, [&[Run, step], &[Run]]).unwrap_err(), TypeError::invalid(error));
        }
    }

    #[test]
    fn test_peer_kernel_verify_protocol_budget() {
        let input = [Array::scalar(7i32).unwrap()];
        let kernel = send::definition(&input[0].r#type()).unwrap();
        let mesh = mesh(2);
        let output = PeerWindow::new(1, 0);
        let load = Load { rank: 1, source: output, destination: output, elements: 1 };
        let mut steps = vec![load; DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS.isqrt() + 1];
        steps[0] = Run;
        assert_eq!(
            kernel.verify_protocol(&mesh, [&steps, &[Run]]).unwrap_err(),
            TypeError::invalid("peer protocol exceeds the host replay budget")
        );
    }

    #[test]
    fn test_peer_kernel_verify_protocol_exchange_points() {
        let kernel = combine(4, 2);
        let mesh = mesh(2);
        let ready = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let done = Signal(&[Multicast { semaphore: 1, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let complete = Wait { semaphore: 1, count: 2 };
        let pull = |rank, offset| {
            let (source, destination) = (PeerWindow::new(1, 0), PeerWindow::new(2, offset));
            Load { rank, source, destination, elements: 2 }
        };
        let push = |offset| {
            let (source, destination) = (PeerWindow::new(1, 0), PeerWindow::new(2, offset));
            MulticastStore { source, destination, elements: 2 }
        };

        let steps = [Run, ready, acquire, pull(0, 0), pull(1, 2), Run];
        let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
        assert_eq!(protocol.transfers().len(), 4);

        let first = [Run, ready, acquire, push(0), done, complete, Run];
        let second = [Run, ready, acquire, push(2), done, complete, Run];
        kernel.verify_protocol(&mesh, [&first, &second]).unwrap();

        for (steps, runs) in [(vec![Run], 1), (vec![Run, ready, acquire, Run, Run], 3)] {
            assert_eq!(
                kernel.verify_protocol(&mesh, [&steps, &first]).unwrap_err(),
                TypeError::invalid(format!(
                    "peer rank 0 requires 2 runs, one up to each exchange point and one to the end, but has {runs}",
                )),
            );
        }

        let result = Load { rank: 0, source: PeerWindow::new(3, 0), destination: PeerWindow::new(2, 0), elements: 2 };
        let stale = Load { rank: 0, source: PeerWindow::new(2, 2), destination: PeerWindow::new(2, 0), elements: 2 };
        let undeclared =
            Store { rank: 0, source: PeerWindow::new(1, 0), destination: PeerWindow::new(3, 0), elements: 2 };
        for (steps, message) in [
            (
                [&[Run, ready, acquire, pull(0, 0), pull(1, 1), Run][..], &steps],
                "peer rank 0 step 5 continues before every element of received output 2 is stored",
            ),
            (
                [&[Run, ready, Run], &steps],
                "peer rank 0 step 2 continues before every element of received output 2 is stored",
            ),
            (
                [&[Run, ready, acquire, result, pull(1, 2), Run], &steps],
                "peer rank 0 step 3 reads output parameter 3 before rank 0 publishes it",
            ),
            (
                [&[Run, ready, acquire, stale, pull(1, 2), Run], &steps],
                "peer rank 0 step 3 reads output parameter 2 before rank 0 publishes it",
            ),
            (
                [&[Run, ready, acquire, undeclared, pull(1, 2), Run], &steps],
                "peer rank 0 step 3 writes output parameter 3 while rank 0 does not receive it",
            ),
            // The replay runs rank 0 first, but rank 1 only waits for its own signal.
            (
                [&steps, &[Run, ready, Wait { semaphore: 0, count: 1 }, pull(0, 0), pull(1, 2), Run]],
                "peer rank 1 step 3 can access output parameter 1 before the run at rank 0 step 0",
            ),
            // The body of rank 0 can start to read the combined array while the shard from rank 1 is still in flight.
            (
                [&[Run, ready, acquire, push(0), done, Wait { semaphore: 1, count: 1 }, Run], &second],
                "the run at peer rank 0 step 6 can start before rank 1 step 3 accesses output parameter 2",
            ),
            // Each body waits for a signal that the other one sends only after its own point.
            (
                [&[Run, complete, Run, done], &[Run, complete, Run, done]],
                "peer wait cycle blocks rank 0 at semaphore 1",
            ),
        ] {
            assert_eq!(kernel.verify_protocol(&mesh, steps).unwrap_err(), TypeError::invalid(message));
        }

        // Every run and transfer adds one replay to the budget.
        let mut steps = vec![pull(0, 0); DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS.isqrt() + 1];
        steps[0] = Run;
        steps.push(Run);
        assert_eq!(
            kernel.verify_protocol(&mesh, [&steps, &[Run, Run]]).unwrap_err(),
            TypeError::invalid("peer protocol exceeds the host replay budget"),
        );
    }

    #[test]
    fn test_peer_kernel_verify_protocol_input_sources() {
        #[kernel(crate = "crate", grid(i = 1))]
        fn staged(
            #[input(data_type = U32, rank = 1)] local: &Array,
            #[input(peer = local, chunk_elements = 1, block = [2], index = [i])] remote: &Array,
            #[output(data_type = U32, shape = [2], block = [2], index = [i])] result: &mut Array,
        ) {
            result.store(remote.load());
        }

        // A transfer can read a local input, but not a parameter bound to inputs of other ranks. Such a parameter has
        // no buffer that every rank could address.
        let array = ArrayType::new_static(DataType::U32, [2]);
        let staged = staged::definition(&array).unwrap();
        let mesh = mesh(2);
        let load = |parameter| {
            let (source, destination) = (PeerWindow::new(parameter, 0), PeerWindow::new(2, 0));
            Load { rank: 1, source, destination, elements: 2 }
        };

        let input = |r#type| KernelParameter::whole_array(r#type, ReadOnly).unwrap();
        let bound = |r#type: ArrayType, binding| {
            let output = input(array.clone()).with_access(WriteOnly);
            let call =
                KernelCallOperation::new(Grid::empty(), vec![input(array.clone()), input(r#type), output]).unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(call, |(references, _)| references[2].write(&references[0].read()?)).unwrap();
            PeerKernel::new(definition, vec![binding]).unwrap()
        };

        let combined = ArrayType::new_static(DataType::U32, [4]);
        let kernels = [
            bound(array.clone(), Input { parameter: 1, source: 0 }),
            bound(array.clone(), SummedInput { parameter: 1, source: 0 }),
            bound(combined, GatheredInput { parameter: 1, source: 0, chunk_elements: None }),
            staged,
        ];

        for kernel in kernels {
            let protocol = kernel.verify_protocol(&mesh, [&[Run, load(0)], &[Run]]).unwrap();
            let source = protocol.transfers()[0].source();
            assert_eq!((source.buffer(), source.parameter(), source.owners()), (PeerBuffer::Input(0), 0, 0b10));
            assert_eq!(
                kernel.verify_protocol(&mesh, [&[Run, load(1)], &[Run]]).unwrap_err(),
                TypeError::invalid("peer transfer requires a local input or an output at parameter 1"),
            );
        }
    }

    #[test]
    fn test_peer_kernel_verify_protocol_open_outputs() {
        let mesh = mesh(2);
        let store = |rank: usize| {
            let (source, destination) = (PeerWindow::new(0, 0), PeerWindow::new(1, 2 * rank));
            MulticastStore { source, destination, elements: 2 }
        };

        let signal = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let steps = [0, 1].map(|rank| [store(rank), signal, Run, acquire, Run]);
        let steps = steps.each_ref().map(|steps| steps.as_slice());
        let kernel = |body: fn(&[KernelTracer<TestExtension>]) -> Result<(), ProgramError>| {
            PeerKernel::new(exchanging(&[4, 4], body), vec![]).unwrap()
        };

        // The first segment does not use the received output, so every rank can store it at once.
        let open = kernel(|references| {
            exchange(0, &[&references[1]])?;
            let value = references[1].read()?;
            references[2].write(&value.add(&value)?)
        });

        open.verify_protocol(&mesh, steps).unwrap();

        // The body only reads its own output after the signals of both ranks.
        for (steps, message) in [
            (
                [steps[0], &[store(1), signal, Run, Run]],
                "the run at peer rank 1 step 3 can start before rank 0 step 0 accesses output parameter 1",
            ),
            (
                [steps[0], &[store(1), signal, Run, Wait { semaphore: 0, count: 1 }, Run]],
                "the run at peer rank 1 step 4 can start before rank 0 step 0 accesses output parameter 1",
            ),
            (
                [&[store(0), store(0), signal, Run, acquire, Run], &[store(0), signal, Run, acquire, Run]],
                "peer rank 1 step 4 continues before every element of received output 1 is stored",
            ),
            (
                [steps[0], &[store(0), store(1), signal, Run, acquire, Run]],
                "unordered peer transfers at rank 0 step 0 and rank 1 step 0",
            ),
        ] {
            assert_eq!(open.verify_protocol(&mesh, steps).unwrap_err(), TypeError::invalid(message));
        }

        // An output that the first segment writes or publishes belongs to its body until the exchange. The same holds
        // for an output that only a later point receives.
        let written = kernel(|references| {
            let value = references[0].read()?.broadcast_leading([2])?.reshape([4])?;
            references[1].write(&value)?;
            exchange(0, &[&references[1]])?;
            let value = references[1].read()?;
            references[2].write(&value.add(&value)?)
        });

        let published = kernel(|references| {
            let value = references[0].read()?.broadcast_leading([2])?.reshape([4])?;
            references[1].write(&value)?;
            exchange(1, &[&references[1], &references[1]])?;
            let value = references[1].read()?;
            references[2].write(&value.add(&value)?)
        });

        for kernel in [written, published] {
            assert_eq!(
                kernel.verify_protocol(&mesh, steps).unwrap_err(),
                TypeError::invalid("peer rank 0 step 0 can access an output before rank 0 initializes it"),
            );
        }
    }

    #[test]
    fn test_peer_kernel_verify_protocol_received_sources() {
        // One rank stores all received outputs and reads one of them back from its owner before that rank waits. The
        // result cannot depend on which of the two ranks has the lower number.
        let input = KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [2]), ReadOnly).unwrap();
        let output = input.clone().with_access(WriteOnly);
        let parameters = vec![input, output.clone(), output.clone(), output];
        let definition =
            KernelDefinition::trace(KernelCallOperation::new(Grid::empty(), parameters).unwrap(), |(references, _)| {
                exchange(0, &[&references[1], &references[2]])?;
                references[3].write(&references[1].read()?.add(&references[2].read()?)?)
            });

        let kernel = PeerKernel::new(definition.unwrap(), vec![]).unwrap();
        let mesh = mesh(2);
        let window = |parameter| PeerWindow::new(parameter, 0);
        for owner in [0, 1] {
            let sender = 1 - owner;
            let store = |rank, parameter| PeerStep::Store {
                rank,
                source: window(0),
                destination: window(parameter),
                elements: 2,
            };

            let load = PeerStep::Load { rank: owner, source: window(1), destination: window(2), elements: 2 };
            let signals = [PeerSignal::Single { rank: owner, semaphore: 0, count: 1 }];
            let steps = [store(owner, 1), load, store(sender, 1), store(owner, 2), Signal(&signals), Run, Run];
            let receiver = [Run, Wait { semaphore: 0, count: 1 }, Run];
            let order = |steps| if owner == 0 { [receiver.as_slice(), steps] } else { [steps, receiver.as_slice()] };
            let protocol = kernel.verify_protocol(&mesh, order(&steps)).unwrap();
            let inputs = [[Array::vector(vec![1u32, 2]).unwrap()], [Array::vector(vec![10u32, 20]).unwrap()]];
            let received = inputs[sender][0].clone();
            let sum = Array::vector(if sender == 0 { vec![2u32, 4] } else { vec![20u32, 40] }).unwrap();
            assert_eq!(
                protocol.interpret(inputs.each_ref().map(|arrays| arrays.as_slice()), 1),
                Ok([0, 1].map(|_| vec![received.clone(), received.clone(), sum.clone()])),
            );

            assert_eq!(
                kernel.verify_protocol(&mesh, order(&steps[1..])).unwrap_err(),
                TypeError::invalid(format!(
                    "peer rank {sender} step 0 reads output parameter 1 before rank {owner} publishes it",
                )),
            );
        }
    }

    #[test]
    fn test_peer_kernel_verify_protocol_handoff() {
        let kernel = handoff(3);
        let mesh = mesh(3);
        let ready = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 3 };
        let steps = [Run, ready, acquire, Run];

        // Replay starts with rank zero. If its publication is delayed, the other two arrivals still let rank
        // one resume. Acquiring the remaining signals before returning the output is too late for the product.
        let missing = [Run, ready, Run, acquire];
        let partial = [Run, ready, Wait { semaphore: 0, count: 2 }, Run, Wait { semaphore: 0, count: 1 }];
        for early in [&missing[..], &partial] {
            assert_eq!(
                kernel.verify_protocol(&mesh, [&steps, early, &steps]).unwrap_err(),
                TypeError::invalid("peer rank 1 can receive output 1 before rank 0 publishes it"),
            );
        }

        // Even after the product, neither end of a transfer may name the handed-off slot.
        let slot = PeerWindow::new(1, 0);
        let result = PeerWindow::new(2, 0);
        for (source, destination) in [(slot, result), (result, slot)] {
            let load = Load { rank: 1, source, destination, elements: 2 };
            let transfer = [Run, ready, acquire, Run, load];
            assert_eq!(
                kernel.verify_protocol(&mesh, [&steps, &transfer, &steps]).unwrap_err(),
                TypeError::invalid("peer transfer cannot access handed-off output 1"),
            );
        }
    }

    #[test]
    fn test_peer_protocol_requires_final_rendezvous() {
        /// Reads the input of the other device without a step in the protocol.
        #[kernel(crate = "crate")]
        fn receive(
            #[input(data_type = I32, rank = 0)] local: &Array,
            #[input(peer = local)] remote: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(remote.load());
        }

        let mesh = mesh(2);
        let scalar = ArrayType::scalar(DataType::I32);
        let signal = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };

        // The signals of one step can arrive in any order. A rank that only waits for one of them can return before the
        // other changes its counters.
        let ready = [
            [Single { rank: 1, semaphore: 0, count: 1 }, Single { rank: 1, semaphore: 1, count: 1 }],
            [Single { rank: 0, semaphore: 0, count: 1 }, Single { rank: 0, semaphore: 1, count: 1 }],
        ];

        let [first, second] = [0, 1].map(|semaphore| Wait { semaphore, count: 1 });
        let send = send::definition(&scalar).unwrap();
        let steps = ready.each_ref().map(|ready| [Run, Signal(ready), second, first]);
        let partial = steps.each_ref().map(|steps| &steps[..3]);
        assert!(send.verify_protocol(&mesh, partial).unwrap().requires_final_rendezvous());
        let complete = steps.each_ref().map(|steps| steps.as_slice());
        assert!(!send.verify_protocol(&mesh, complete).unwrap().requires_final_rendezvous());

        // The steps do not show which arrays a body reads on another device.
        let receive = receive::definition(&scalar).unwrap();
        for steps in [&[Run][..], &[Run, signal, acquire]] {
            assert!(receive.verify_protocol(&mesh, [steps; 2]).unwrap().requires_final_rendezvous());
        }

        // Each rank loads the inputs of both ranks. Without a signal after these loads, a rank can return while the
        // other one still reads its input.
        let gather = PeerKernel::new(
            exchanging(&[4, 4], |references| {
                exchange(0, &[&references[1]])?;
                references[2].write(&references[1].read()?)
            }),
            vec![],
        )
        .unwrap();

        let [first, second] = [0, 1].map(|rank| Load {
            rank,
            source: PeerWindow::new(0, 0),
            destination: PeerWindow::new(1, 2 * rank),
            elements: 2,
        });

        let steps = [first, second, Run, Run];
        assert!(gather.verify_protocol(&mesh, [&steps; 2]).unwrap().requires_final_rendezvous());
        let steps = [signal, acquire, first, second, Run, Run];
        assert!(gather.verify_protocol(&mesh, [&steps; 2]).unwrap().requires_final_rendezvous());
        let steps = [first, second, signal, Run, Run, acquire];
        assert!(!gather.verify_protocol(&mesh, [&steps; 2]).unwrap().requires_final_rendezvous());

        // SAFETY: No backend receives this protocol.
        let protocol = unsafe { gather.unverified_protocol(&mesh, [&steps; 2]) }.unwrap();
        assert!(protocol.requires_final_rendezvous());
    }

    #[test]
    fn test_peer_kernel_unverified_protocol() {
        let kernel = send::definition(&ArrayType::scalar(DataType::I32)).unwrap();
        let mesh = mesh(2);

        // SAFETY: No backend receives these protocols. The interpreter must reject them before reading the inputs.
        let protocol = unsafe { kernel.unverified_protocol(&mesh, [&[Run], &[Run]]) }.unwrap();
        assert!(!protocol.is_verified());
        assert_eq!(
            protocol.interpret([&[], &[]], 0),
            Err(ProgramError::Type(TypeError::invalid("cannot interpret an unverified peer protocol"))),
        );

        // The opt-out cannot bypass rank, address or progress checks.
        let output = PeerWindow::new(1, 0);
        let invalid = Store { rank: 1, source: output, destination: output, elements: 2 };
        let wait = Wait { semaphore: 0, count: 1 };
        let signal = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        for (steps, error) in [
            (
                &[Run, invalid][..],
                "peer transfer of 2 elements at offset 0 requires a non-empty physical window in parameter 1",
            ),
            (&[Run, wait, signal], "peer wait cycle blocks rank 0 at semaphore 0"),
        ] {
            // SAFETY: This test only checks structural rejection and never submits the protocol.
            let result = unsafe { kernel.unverified_protocol(&mesh, [steps, &[Run]]) };
            assert_eq!(result.unwrap_err(), TypeError::invalid(error));
        }
    }

    #[test]
    fn test_peer_kernel_unverified_protocol_exchange_points() {
        let kernel = combine(4, 2);
        let mesh = mesh(2);
        let missing = Load { rank: 1, source: PeerWindow::new(2, 0), destination: PeerWindow::new(3, 0), elements: 2 };

        // SAFETY: No backend receives these protocols.
        let protocol = unsafe { kernel.unverified_protocol(&mesh, [&[Run, missing, Run], &[Run, Run]]) }.unwrap();
        assert!(!protocol.is_verified());
        assert_eq!(protocol.transfers().len(), 1);

        // SAFETY: This only checks that the opt-out keeps the number of runs.
        let result = unsafe { kernel.unverified_protocol(&mesh, [&[Run, missing], &[Run, Run]]) };
        assert_eq!(
            result.unwrap_err(),
            TypeError::invalid(
                "peer rank 0 requires 2 runs, one up to each exchange point and one to the end, but has 1",
            ),
        );
    }

    #[test]
    fn test_peer_kernel_unverified_protocol_handoff() {
        let kernel = handoff(2);
        let mesh = mesh(2);
        let steps = [Run, Signal(&[Multicast { semaphore: 0, count: 1 }]), Wait { semaphore: 0, count: 2 }, Run];

        // SAFETY: This test only checks rejection. No backend receives the protocol.
        let result = unsafe { kernel.unverified_protocol(&mesh, [&steps; 2]) };
        assert_eq!(result.unwrap_err(), TypeError::invalid("a peer output handoff requires a verified protocol"));
    }

    #[test]
    fn test_peer_kernel_interpret() {
        // An interleaved output counts as a physical parameter but takes no input on either device.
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

        // Only rank zero subtracts across the end of the ring. Rank one receives its negative difference.
        source["ranks"] = serde_json::json!(8);
        let ring = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        let inputs = std::array::from_fn::<_, 8, _>(|rank| [Array::scalar(rank as i32).unwrap()]);
        let outputs = ring.interpret(inputs.each_ref().map(|input| input.as_slice()), 1).unwrap();
        for (rank, output) in outputs.iter().enumerate() {
            let difference = if rank == 1 { -7i32 } else { 1 };
            assert_eq!(output, &[inputs[rank][0].clone(), Array::scalar(difference).unwrap()]);
        }

        source["peers"][0]["Input"]["source"] = serde_json::json!(3);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer source 3 must be a local input",
        );
    }

    #[test]
    fn test_peer_protocol_interpret() {
        let first = [Array::scalar(7i32).unwrap()];
        let second = [Array::scalar(2i32).unwrap()];
        let kernel = send::definition(&first[0].r#type()).unwrap();
        let mesh = mesh(2);
        let ready = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let steps = [Run, ready, Wait { semaphore: 0, count: 2 }];
        let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
        assert!(protocol.is_verified());
        assert_eq!(protocol.interpret([&first, &second], 1), Ok([second.to_vec(), first.to_vec()]));
    }

    #[test]
    fn test_peer_protocol_interpret_multicast() {
        #[kernel(crate = "crate")]
        fn publish(
            #[input(data_type = U32, rank = 1)] local: &Array,
            #[output(multicast, ranks = 8, data_type = U32, shape = [1])] output: &mut Array,
        ) {
            output.store(local.load());
        }

        // Seven ranks publish their shards to rank 0. A single multicast then releases all eight shards, including the
        // seven that rank 0 acquired from its peers. The final wait on rank 0 acquires its own multicast.
        let shards = [8u32, 7, 6, 5, 4, 3, 2, 1];
        let inputs = shards.map(|value| [Array::vector(vec![value]).unwrap()]);
        let inputs = inputs.each_ref().map(|arrays| arrays.as_slice());
        let kernel = publish::definition(&inputs[0][0].r#type()).unwrap();
        let mesh = mesh(8);
        let ready = Signal(&[Single { rank: 0, semaphore: 0, count: 2 }]);
        let release = Signal(&[Multicast { semaphore: 1, count: 1 }]);
        let wait = Wait { semaphore: 1, count: 1 };
        let gather = Wait { semaphore: 0, count: 14 };
        let root = [gather, Run, release, wait];
        let others = [Run, ready, wait];
        let mut steps = [others.as_slice(); 8];
        steps[0] = &root;
        let expected = Array::vector(shards.to_vec()).unwrap();
        assert_eq!(
            kernel.verify_protocol(&mesh, steps).unwrap().interpret(inputs, 1),
            Ok(shards.map(|_| vec![expected.clone()]))
        );

        // If rank 0 releases before acquiring the other shards, rank 2 can miss rank 1's write.
        let early = [Run, release, gather, wait];
        steps[0] = &early;
        assert_eq!(
            kernel.verify_protocol(&mesh, steps).unwrap_err(),
            TypeError::invalid("peer rank 2 can read output parameter 1 before rank 1 writes it")
        );
    }

    #[test]
    fn test_peer_protocol_interpret_windows() {
        let first = [Array::vector(vec![1u32, 2, 3, 4]).unwrap()];
        let second = [Array::vector(vec![8u32, 16, 32, 64]).unwrap()];
        let kernel: PeerKernel<TestExtension> = windows::definition(&first[0].r#type()).unwrap();
        let mesh = mesh(2);
        let publish = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let local = PeerWindow::new(2, 0);

        // Rank 0 reads two peer elements, writes them into the peer's other half, then updates both copies of the
        // combined array across the shard boundary. Rank 1 must see both updated halves before adding them.
        let left = [
            Run,
            publish,
            acquire,
            Load { rank: 1, source: PeerWindow::new(2, 1), destination: local, elements: 2 },
            Store { rank: 1, source: local, destination: PeerWindow::new(2, 2), elements: 2 },
            MulticastStore { source: PeerWindow::new(2, 1), destination: PeerWindow::new(1, 3), elements: 2 },
            Signal(&[Single { rank: 1, semaphore: 1, count: 1 }]),
        ];
        let right = [
            Run,
            publish,
            acquire,
            Wait { semaphore: 1, count: 1 },
            LoadReduce { source: local, destination: local, elements: 4, reduction: PeerReduction::Sum },
        ];
        let combined = Array::vector(vec![1u32, 2, 3, 32, 3, 16, 32, 64]).unwrap();
        assert_eq!(
            kernel.verify_protocol(&mesh, [&left, &right]).unwrap().interpret([&first, &second], 1),
            Ok([
                vec![combined.clone(), Array::vector(vec![16u32, 32, 3, 4]).unwrap()],
                vec![combined, Array::vector(vec![24u32, 48, 19, 36]).unwrap()],
            ]),
        );
    }

    #[test]
    fn test_peer_protocol_interpret_reductions() {
        let first = [Array::scalar(-3i32).unwrap()];
        let second = [Array::scalar(5i32).unwrap()];
        let kernel = send::definition(&first[0].r#type()).unwrap();
        let mesh = mesh(2);
        let publish = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let output = PeerWindow::new(1, 0);
        for (reduction, expected) in [
            (PeerReduction::Sum, 2i32),
            (PeerReduction::Min, -3),
            (PeerReduction::Max, 5),
            (PeerReduction::And, 5),
            (PeerReduction::Or, -3),
            (PeerReduction::Xor, -8),
        ] {
            let reduce = LoadReduce { source: output, destination: output, elements: 1, reduction };
            let steps = [&[Run, publish, acquire, reduce][..], &[Run, publish, acquire]];
            assert_eq!(
                kernel.verify_protocol(&mesh, steps).unwrap().interpret([&first, &second], 1),
                Ok([vec![Array::scalar(expected).unwrap()], first.to_vec()]),
            );
        }
    }

    #[test]
    fn test_peer_protocol_interpret_narrow_sum() {
        #[kernel(crate = "crate")]
        fn retain(
            #[input(data_type = BF16, rank = 1)] local: &Array,
            #[input(gather = local, ranks = 3)] gathered: &Array,
            #[output(data_type = BF16, shape = [1])] result: &mut Array,
        ) {
            result.store(local.load());
        }

        // Rounding after the first two summands would lose the unit before cancellation.
        let arrays =
            [256f32, 1.0, -256.0].map(|x| [Array::vector(vec![x]).unwrap().converted_to(DataType::BF16).unwrap()]);
        let inputs = arrays.each_ref().map(|arrays| arrays.as_slice());
        let kernel = retain::definition(&inputs[0][0].r#type()).unwrap();
        let mesh = mesh(3);
        let publish = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 3 };
        let local = PeerWindow::new(2, 0);
        let reduce = LoadReduce { source: local, destination: local, elements: 1, reduction: PeerReduction::Sum };
        let others = [Run, publish, acquire];
        let outputs = kernel
            .verify_protocol(&mesh, [&[Run, publish, acquire, reduce], &others, &others])
            .unwrap()
            .interpret(inputs, 1)
            .unwrap();
        assert_eq!(outputs[0][1], arrays[1][0]);

        let invalid = LoadReduce { source: local, destination: local, elements: 1, reduction: PeerReduction::Xor };
        assert_eq!(
            kernel.verify_protocol(&mesh, [&[Run, invalid], &[Run], &[Run]]).unwrap_err(),
            TypeError::invalid("peer rank 0 step 1 cannot reduce `bf16` with `Xor`")
        );
    }

    #[test]
    fn test_peer_protocol_interpret_exchange_points() {
        fn check<const N: usize>() {
            let inputs: [_; N] = std::array::from_fn(|rank| [Array::vector(vec![rank as u32, 10]).unwrap()]);
            let inputs = inputs.each_ref().map(|arrays| arrays.as_slice());
            let doubled = |rank: usize| [2 * rank as u32, 20];
            let mesh = mesh(N);
            let count = N as u32;
            let ready = Signal(&[Multicast { semaphore: 0, count: 1 }]);
            let done = Signal(&[Multicast { semaphore: 1, count: 1 }]);
            let source = PeerWindow::new(1, 0);

            // Every rank reads the values that all bodies have just computed and adds them.
            let kernel = combine(2, N);
            let destination = PeerWindow::new(2, 0);
            let sum = LoadReduce { source, destination, elements: 2, reduction: PeerReduction::Sum };
            let steps = [Run, ready, Wait { semaphore: 0, count }, sum, Run];
            let total = [(0..N).map(|rank| doubled(rank)[0]).sum(), 20 * count];
            let expected = std::array::from_fn(|rank| {
                [doubled(rank), total, total.map(|value| 2 * value)]
                    .map(|values| Array::vector(values.to_vec()).unwrap())
                    .to_vec()
            });
            assert_eq!(kernel.verify_protocol(&mesh, [&steps; N]).unwrap().interpret(inputs, 1), Ok(expected));
            assert_eq!(
                kernel.interpret(inputs, 1),
                Err(ProgramError::UnsupportedOperation {
                    message: "a kernel with exchange points requires `PeerProtocol::interpret`".to_owned(),
                }),
            );

            // Each rank stores its shard in every combined array once all bodies wait for it.
            let kernel = combine(2 * N, N);
            let steps: [_; N] = std::array::from_fn(|rank| {
                let store = MulticastStore { source, destination: PeerWindow::new(2, 2 * rank), elements: 2 };
                [Run, ready, Wait { semaphore: 0, count }, store, done, Wait { semaphore: 1, count }, Run]
            });
            let gathered = (0..N).flat_map(doubled).collect::<Vec<_>>();
            let expected = std::array::from_fn(|rank| {
                [doubled(rank).to_vec(), gathered.clone(), gathered.iter().map(|value| 2 * value).collect()]
                    .map(|values| Array::vector(values).unwrap())
                    .to_vec()
            });
            assert_eq!(
                kernel
                    .verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice()))
                    .unwrap()
                    .interpret(inputs, 1),
                Ok(expected),
            );
        }

        check::<2>();
        check::<8>();
    }

    #[test]
    fn test_peer_protocol_interpret_input_sources() {
        fn check<const N: usize>() {
            let inputs: [_; N] = std::array::from_fn(|rank| {
                [Array::vector((0..2 * N).map(|i| (10 * rank + i) as u32).collect()).unwrap()]
            });

            let inputs = inputs.each_ref().map(|arrays| arrays.as_slice());
            let mesh = mesh(N);
            let signal = Signal(&[Multicast { semaphore: 0, count: 1 }]);
            let acquire = Wait { semaphore: 0, count: N as u32 };
            let input = KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [2 * N]), ReadOnly).unwrap();
            let output = |elements| {
                KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [elements]), WriteOnly).unwrap()
            };

            let kernel = |elements| {
                let parameters = vec![input.clone(), output(elements), output(elements)];
                let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
                let definition = KernelDefinition::trace(call, |(references, _)| {
                    exchange(0, &[&references[1]])?;
                    let value = references[1].read()?;
                    references[2].write(&value.add(&value)?)
                });

                PeerKernel::new_with_ranks(definition.unwrap(), vec![], N).unwrap()
            };

            let expected = |values: Vec<u32>| {
                let doubled = values.iter().map(|value| 2 * value).collect();
                vec![Array::vector(values).unwrap(), Array::vector(doubled).unwrap()]
            };

            // Each rank stores its input on all ranks before any body starts.
            let gather = kernel(2 * N * N);
            let steps: [_; N] = std::array::from_fn(|rank| {
                let (source, destination) = (PeerWindow::new(0, 0), PeerWindow::new(1, 2 * N * rank));
                [MulticastStore { source, destination, elements: 2 * N }, signal, Run, acquire, Run]
            });

            let protocol = gather.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
            let gathered = (0..N).flat_map(|rank| (0..2 * N).map(move |i| (10 * rank + i) as u32)).collect::<Vec<_>>();
            assert_eq!(protocol.interpret(inputs, 1), Ok(std::array::from_fn(|_| expected(gathered.clone()))));

            // Each rank adds its part of all inputs without any synchronization.
            let scatter = kernel(2);
            let steps: [_; N] = std::array::from_fn(|rank| {
                let (source, destination) = (PeerWindow::new(0, 2 * rank), PeerWindow::new(1, 0));
                [Run, LoadReduce { source, destination, elements: 2, reduction: PeerReduction::Sum }, Run]
            });

            let protocol = scatter.verify_protocol(&mesh, steps.each_ref().map(|steps| steps.as_slice())).unwrap();
            assert_eq!(
                protocol.interpret(inputs, 1),
                Ok(std::array::from_fn(|rank| {
                    let sum = |i| (0..N).map(|other| (10 * other + 2 * rank + i) as u32).sum();
                    expected(vec![sum(0), sum(1)])
                })),
            );
        }

        check::<2>();
        check::<3>();
        check::<8>();
    }

    #[test]
    fn test_peer_protocol_interpret_consecutive_exchange_points() {
        // The second point publishes a value computed from the first one. It also replaces `total` in place.
        let definition = exchanging(&[2, 2, 2], |references| {
            let [local, partial, total, result] = references else { unreachable!() };
            let value = local.read()?;
            let state = vec![value.clone(), partial.clone(), total.clone(), value];
            local.context().for_loop(3..5, None, state, |_, mut state| {
                state[1].write(&state[3])?;
                let point = TestExtension::Exchange { publish: 1, receive: 1 };
                state[1].context().bind(KernelOperation::Extension(point), vec![], &state[1..3])?;
                state[3] = state[2].read()?.add(&state[0])?;
                Ok(state)
            })?;
            result.write(&total.read()?)
        });
        let kernel = PeerKernel::new(definition, vec![]).unwrap();
        assert_eq!(kernel.exchange_points(), 2);

        let mesh = mesh(2);
        let inputs = [[Array::vector(vec![1u32, 2]).unwrap()], [Array::vector(vec![10u32, 20]).unwrap()]];
        let inputs = inputs.each_ref().map(|arrays| arrays.as_slice());
        let ready = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let done = Signal(&[Multicast { semaphore: 1, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let release = Wait { semaphore: 1, count: 2 };
        let (source, destination) = (PeerWindow::new(1, 0), PeerWindow::new(2, 0));
        let sum = LoadReduce { source, destination, elements: 2, reduction: PeerReduction::Sum };

        // The body overwrites `partial` after the first point, so both ranks must have read it before they continue.
        let steps = [Run, ready, acquire, sum, done, release, Run, ready, acquire, sum, Run];
        assert_eq!(
            kernel.verify_protocol(&mesh, [&steps[..], &steps[..10]]).unwrap_err(),
            TypeError::invalid(
                "peer rank 1 requires 3 runs, one up to each exchange point and one to the end, but has 2",
            ),
        );
        let [first, second] = kernel.verify_protocol(&mesh, [&steps; 2]).unwrap().interpret(inputs, 1).unwrap();
        assert_eq!(first, [vec![12u32, 24], vec![33, 66], vec![33, 66]].map(|values| Array::vector(values).unwrap()));
        assert_eq!(second, [vec![21u32, 42], vec![33, 66], vec![33, 66]].map(|values| Array::vector(values).unwrap()));

        let early = [Run, ready, acquire, sum, Run, ready, acquire, sum, Run];
        assert_eq!(
            kernel.verify_protocol(&mesh, [&early; 2]).unwrap_err(),
            TypeError::invalid(
                "the run at peer rank 0 step 4 can start before rank 1 step 3 accesses output parameter 1"
            ),
        );

        // Rank 0 performs every transfer. Rank 1 only announces its values and waits.
        let combine = LoadReduce { source, destination, elements: 2, reduction: PeerReduction::Sum };
        let forward = Store { rank: 1, source: destination, destination, elements: 2 };
        let start = Signal(&[Single { rank: 0, semaphore: 0, count: 1 }]);
        let finish = Signal(&[Single { rank: 1, semaphore: 0, count: 1 }]);
        let wait = Wait { semaphore: 0, count: 1 };
        let first = [Run, wait, combine, forward, finish, Run, wait, combine, forward, finish, Run];
        let second = [Run, start, wait, Run, start, wait, Run];
        let [_, second] = kernel.verify_protocol(&mesh, [&first, &second]).unwrap().interpret(inputs, 1).unwrap();
        assert_eq!(second[2], Array::vector(vec![33u32, 66]).unwrap());
    }

    #[test]
    fn test_peer_protocol_interpret_exchange_points_gathered_input() {
        // The gathered array takes slot 0 of the results, which shifts the slots of both exchanged outputs by one.
        let whole = |elements, access| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [elements]), access).unwrap()
        };
        let parameters = vec![whole(2, ReadOnly), whole(4, ReadOnly), whole(4, WriteOnly), whole(4, WriteOnly)];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let [_, gathered, partial, total] = references.as_slice() else { unreachable!() };
            let value = gathered.read()?;
            partial.write(&value.add(&value)?)?;
            exchange(1, &[partial, total])
        })
        .unwrap();
        let binding = GatheredInput { parameter: 1, source: 0, chunk_elements: None };
        let kernel = PeerKernel::new(definition, vec![binding]).unwrap();

        let mesh = mesh(2);
        let first = [Array::vector(vec![1u32, 2]).unwrap()];
        let second = [Array::vector(vec![3u32, 4]).unwrap()];
        let ready = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let (source, destination) = (PeerWindow::new(2, 0), PeerWindow::new(3, 0));
        let sum = LoadReduce { source, destination, elements: 4, reduction: PeerReduction::Sum };
        let steps = [Run, ready, Wait { semaphore: 0, count: 2 }, sum, Run];
        let expected =
            [vec![1u32, 2, 3, 4], vec![2, 4, 6, 8], vec![4, 8, 12, 16]].map(|values| Array::vector(values).unwrap());
        assert_eq!(
            kernel.verify_protocol(&mesh, [&steps; 2]).unwrap().interpret([&first, &second], 1),
            Ok([expected.to_vec(), expected.to_vec()]),
        );
    }

    #[test]
    fn test_peer_protocol_interpret_published_peer_output() {
        // Each body publishes its partial result on the next rank. The receiver copies it into a local
        // output at the point and reads the copy in the rest of the body.
        let definition = exchanging(&[2, 2, 2], |references| {
            let [local, partial, total, result] = references else { unreachable!() };
            partial.write(&local.read()?)?;
            exchange(1, &[partial, total])?;
            result.write(&total.read()?)
        });
        let kernel = PeerKernel::new_with_ranks(definition, vec![Output { parameter: 1 }], 3).unwrap();
        let mesh = mesh(3);
        let first = [Array::vector(vec![1u32, 2]).unwrap()];
        let second = [Array::vector(vec![3u32, 4]).unwrap()];
        let third = [Array::vector(vec![5u32, 6]).unwrap()];
        let ready = [1, 2, 0].map(|rank| [Single { rank, semaphore: 0, count: 1 }]);
        let wait = Wait { semaphore: 0, count: 1 };
        let load = |rank| {
            let (source, destination) = (PeerWindow::new(1, 0), PeerWindow::new(2, 0));
            Load { rank, source, destination, elements: 2 }
        };
        let steps = [0, 1, 2].map(|rank| [Run, Signal(&ready[rank]), wait, load(rank), Run]);
        let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|program| program.as_slice())).unwrap();
        let outputs = protocol.interpret([&first, &second, &third], 1).unwrap();
        assert_eq!(outputs, [vec![third[0].clone(); 3], vec![first[0].clone(); 3], vec![second[0].clone(); 3]]);

        // Replay sees rank zero's publication before rank one's load. Delaying rank zero exposes the conflict.
        let early = [Run, Signal(&ready[1]), load(1), wait, Run];
        assert_eq!(
            kernel.verify_protocol(&mesh, [&steps[0], &early, &steps[2]]).unwrap_err(),
            TypeError::invalid("peer rank 1 step 2 can access output parameter 1 before the run at rank 0 step 0"),
        );

        // Rank zero can load its own publication from rank one immediately. It must still wait for rank two's
        // publication before returning the peer output stored on rank zero.
        let early = [Run, Signal(&ready[0]), load(1), Run];
        assert_eq!(
            kernel.verify_protocol(&mesh, [&early, &steps[1], &steps[2]]).unwrap_err(),
            TypeError::invalid("peer rank 0 can read output parameter 1 before rank 2 writes it"),
        );
    }

    #[test]
    fn test_peer_protocol_interpret_handoff() {
        let first = [Array::vector(vec![2u32, 3]).unwrap()];
        let second = [Array::vector(vec![5u32, 7]).unwrap()];
        let third = [Array::vector(vec![11u32, 13]).unwrap()];
        let wait = Wait { semaphore: 0, count: 1 };
        let ready = [0, 1, 2].map(|rank| [Single { rank, semaphore: 0, count: 1 }]);
        let [to_first, to_second, to_third] = ready.each_ref().map(|signals| [Run, Signal(signals), wait, Run]);

        let pair = handoff(2);
        let devices = mesh(2);
        let protocol = pair.verify_protocol(&devices, [&to_second, &to_first]).unwrap();
        assert!(protocol.transfers().is_empty());
        let [left, right] = protocol.interpret([&first, &second], 1).unwrap();
        let product = Array::vector(vec![10u32, 21]).unwrap();
        assert_eq!(left, [second[0].clone(), product.clone()]);
        assert_eq!(right, [first[0].clone(), product.clone()]);

        // Three ranks distinguish the next device from the one that supplied the input.
        let ring = handoff(3);
        let devices = mesh(3);
        let protocol = ring.verify_protocol(&devices, [&to_second, &to_third, &to_first]).unwrap();
        let outputs = protocol.interpret([&first, &second, &third], 1).unwrap();
        assert_eq!(outputs[0], [third[0].clone(), Array::vector(vec![22u32, 39]).unwrap()]);
        assert_eq!(outputs[1], [first[0].clone(), product]);
        assert_eq!(outputs[2], [second[0].clone(), Array::vector(vec![55u32, 91]).unwrap()]);
    }

    #[test]
    fn test_peer_access_elements() {
        let kernel = windows::definition(&ArrayType::new_static(DataType::U32, [4])).unwrap();

        // The window spans the last element of the first shard and the first two of the second shard.
        let window = PeerAccess::new(&kernel, 0b11, PeerWindow::new(1, 3), 3).unwrap();
        assert_eq!(window.bytes(), 12..24);
        assert_eq!(window.elements(), 3..6);
    }

    #[test]
    fn test_peer_access_overlaps() {
        let kernel = windows::definition(&ArrayType::new_static(DataType::U32, [4])).unwrap();
        let access = |owners, parameter, offset| {
            PeerAccess::new(&kernel, owners, PeerWindow::new(parameter, offset), 2).unwrap()
        };
        let window = access(0b01, 1, 0);
        assert!(window.overlaps(&access(0b11, 1, 1)));

        // Adjacent windows, copies on different ranks and different outputs share no storage.
        assert!(!window.overlaps(&access(0b01, 1, 2)));
        assert!(!window.overlaps(&access(0b10, 1, 0)));
        assert!(!window.overlaps(&access(0b01, 2, 0)));
    }

    #[test]
    fn test_peer_transfer_read() {
        let kernel = windows::definition(&ArrayType::new_static(DataType::U32, [4])).unwrap();
        let mesh = mesh(2);
        let publish = Signal(&[Multicast { semaphore: 0, count: 1 }]);
        let acquire = Wait { semaphore: 0, count: 2 };
        let load = Load { rank: 1, source: PeerWindow::new(2, 1), destination: PeerWindow::new(2, 2), elements: 2 };
        let protocol =
            kernel.verify_protocol(&mesh, [&[Run, publish, acquire, load], &[Run, publish, acquire]]).unwrap();
        let transfer = &protocol.transfers()[0];
        assert_eq!(transfer.read(|rank| Array::vector(vec![rank as u32; 2])), Array::vector(vec![1u32, 1]));
        assert_eq!(
            transfer.read(|_| Array::vector(vec![0u32])),
            Err(ProgramError::Type(TypeError::invalid(
                "peer rank 1 expected source window of type `u32[2]` but got `u32[1]`",
            ))),
        );
    }
}
