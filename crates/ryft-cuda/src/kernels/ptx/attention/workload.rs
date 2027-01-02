//! Shapes, launch grids and tensor maps of one attention workload.
//!
//! [`Workload`] is the single source of every number that the kernels, the launches and the tests share.
//!
//! The heads are divided into _sections_. Forward blocks visit the longest rows of all heads in a section before
//! shorter ones, so the last blocks to finish are short. A section holds as many heads as have keys and values that fit
//! into the L2 cache together. The backward pass can interleave the rows of neighboring query heads in one _row head_,
//! which reads the shared keys and values less often. The choices that depend on the sequence length are the ones that
//! FlashAttention-4 makes on B200 for 32 query heads, eight key/value heads and 128 channels:
//!
//! | Tokens | Heads in One Forward Section | Query Heads in One Backward Row Head |
//! | -----: | ---------------------------: | -----------------------------------: |
//! |  2,048 |                            8 |                                    2 |
//! |  8,192 |                            8 |                                    2 |
//! | 32,768 |                            2 |                                    1 |
//!
//! The [`Target`] selects the kind of schedules through [`ProductMemory`]. On DGX Spark, the choices are the same for
//! all lengths. `forward_registers` and `backward_registers` explain them.
//!
//! # Several Sequences
//!
//! With [`Mask::Lengths`], a workload has several sequences. They share the first axis of each array, so an array still
//! has the axes of a single sequence:
//!
//! ```text
//!   Tokens (queries, keys, ...)      sequence * T + token
//!   Heads (normalizers, sums, ...)   sequence * heads + head
//! ```
//!
//! The grids of all kernels put the sequence into their second axis in the second way. The kernels therefore compute
//! most positions as for one sequence with more heads. [`Workload::split_head`] and [`Workload::array_token`] serve the
//! arrays whose first axis counts tokens.

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::signatures::{KernelSignature, PointerParameter};
use crate::kernels::ptx::targets::Target;
use crate::kernels::ptx::values::{Coordinate, Predicate, Value};
use crate::{
    CudaDevicePointer, CudaKernelArgument, CudaScalarType, CudaTensorMapL2Promotion, CudaTensorMapLayout,
    CudaTensorMapSwizzle, Error,
};

/// Channels of one head.
pub const CHANNELS: u32 = 128;

/// Query heads that share one key/value head.
pub const HEADS_PER_GROUP: u32 = 4;

/// Rows of one accumulation tile.
pub(super) const TILE_ROWS: u32 = 128;

/// Values of one accumulation tile.
pub(super) const TILE_VALUES: u32 = TILE_ROWS * CHANNELS;

/// L2 cache that the keys and values of one forward section may occupy, in bytes.
const SECTION_BYTES: u32 = 50 << 20;

/// Backward clusters that run at the same time on a B200, where each of them occupies two of the 148 processors.
const CONCURRENT_CLUSTERS: u32 = 74;

/// Visits that take as long as the start and the end of a backward cluster together, estimated from times on a B200.
const CLUSTER_OVERHEAD_VISITS: u32 = 4;

/// Largest extent of the second axis of a grid.
const MAXIMUM_GRID_HEADS: u32 = 65535;

/// Keys that each query row attends to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Mask {
    /// The key of the own token and those of all earlier ones, in a single sequence.
    Causal,

    /// All tokens in front of the length of the sequence, which [`Array::Length`] contains. The tokens behind it are
    /// padding.
    ///
    /// The output and all cotangents are zero for padding, and its log normalizers are negative infinity. Padding of
    /// the inputs has to be finite, as [`Workload::with_lengths`] explains.
    Lengths {
        /// Number of sequences.
        sequences: u32,
    },
}

/// Kind of memory that holds the sums of matrix products. It decides which schedules the forward and the backward
/// kernel use, because the two kinds need different roles, tiles and loads.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProductMemory {
    /// Tensor memory, which one warp fills with asynchronous products for the whole block. B200 has it.
    TensorMemory,

    /// Registers of the threads, which every warp fills with its own products. DGX Spark only has these.
    Registers,
}

impl ProductMemory {
    // TODO(eaplatanios): Add schedules for Hopper. It has registers too, but more shared memory and loads in clusters.
    // TODO(eaplatanios): Add schedules for Ampere and Ada, which have registers but neither bulk copies nor mbarriers.
    // TODO(eaplatanios): Select `TensorMemory` for B300, Rubin, and Jetson Thor, and check their shared memory first.
    /// Returns the memory for the matrix products of a GPU.
    const fn new(target: Target) -> Self {
        match target {
            Target::Sm100a => Self::TensorMemory,
            Target::Sm121 => Self::Registers,
        }
    }

    /// Returns the extents of the tiles.
    pub const fn tiles(self) -> Tiles {
        match self {
            Self::TensorMemory => {
                Tiles { forward_rows: 256, forward_keys: 128, backward_rows: TILE_ROWS, backward_keys: 256 }
            }
            Self::Registers => Tiles { forward_rows: 128, forward_keys: 64, backward_rows: 64, backward_keys: 64 },
        }
    }
}

/// Extents of the tiles on which the forward and the backward kernel work. A forward tile and the one next to it start
/// at the same block of keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Tiles {
    /// Packed query rows of a forward block. They interleave the [`HEADS_PER_GROUP`] query heads of a group.
    forward_rows: u32,

    /// Keys of a visit in the forward pass.
    forward_keys: u32,

    /// Packed query rows of a visit in the backward pass.
    backward_rows: u32,

    /// Keys that a backward cluster or block owns.
    backward_keys: u32,
}

impl Tiles {
    /// Returns the query rows of a forward block.
    pub const fn forward_rows(self) -> u32 {
        self.forward_rows
    }

    /// Returns the tokens of a forward block.
    pub const fn forward_tokens(self) -> u32 {
        self.forward_rows / HEADS_PER_GROUP
    }

    /// Returns the keys of a visit in the forward pass.
    pub const fn forward_keys(self) -> u32 {
        self.forward_keys
    }

    /// Returns the query rows of a visit in the backward pass.
    pub const fn backward_rows(self) -> u32 {
        self.backward_rows
    }

    /// Returns the keys that a backward cluster or block owns.
    pub const fn backward_keys(self) -> u32 {
        self.backward_keys
    }
}

/// Shape of a grouped-query attention problem, together with the choices that partition it.
///
/// Both passes work on whole tiles. The constructor rejects lengths that would leave a partial tile, so the kernels
/// need no bounds checks on rows and the workspaces need no padding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Workload {
    /// Number of tokens of each sequence, including padding.
    tokens: u32,

    /// Number of key/value heads.
    key_value_heads: u32,

    /// Number of query heads whose rows the backward pass interleaves.
    pack_factor: u32,

    /// Keys that each query row attends to.
    mask: Mask,

    /// GPU for which the kernels are made. It decides the schedules.
    target: Target,
}

impl Workload {
    /// Creates a workload for B200 with a causal mask and the backward packing that FlashAttention-4 selects for its
    /// length.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::for_target`].
    #[cfg(test)]
    pub(super) fn new(tokens: u32, query_heads: u32, key_value_heads: u32, channels: u32) -> Result<Self, Error> {
        Self::for_target(Target::Sm100a, tokens, query_heads, key_value_heads, channels)
    }

    /// Creates a causal workload with 128 channels and four query heads per key/value head. The number of key/value
    /// heads must be a power of two. Supply a positive multiple of 256 tokens on B200 or 64 on DGX Spark. On DGX Spark
    /// one block owns the cotangents of its keys and values and interleaves all four query heads.
    ///
    /// # Errors
    ///
    /// Returns an error for a shape that the kernels do not support.
    pub fn for_target(
        target: Target,
        tokens: u32,
        query_heads: u32,
        key_value_heads: u32,
        channels: u32,
    ) -> Result<Self, Error> {
        if channels != CHANNELS {
            return Err(Error::invalid_argument(format!(
                "the kernels need {CHANNELS} channels for each head, got {channels}"
            )));
        }

        if !key_value_heads.is_power_of_two() || key_value_heads.checked_mul(HEADS_PER_GROUP) != Some(query_heads) {
            return Err(Error::invalid_argument(format!(
                "the kernels need a power of two of key/value heads with {HEADS_PER_GROUP} query heads each, got \
                 {key_value_heads} key/value heads and {query_heads} query heads",
            )));
        }

        let product_memory = ProductMemory::new(target);
        let block_tokens = product_memory.tiles().backward_keys();
        if tokens == 0 || !tokens.is_multiple_of(block_tokens) {
            return Err(Error::invalid_argument(format!(
                "the number of tokens must be a multiple of {block_tokens}, got {tokens}"
            )));
        }

        // The kernels index the elements of an array with 32-bit integers.
        if u64::from(tokens) * u64::from(query_heads) > u64::from(u32::MAX / channels) {
            return Err(Error::invalid_argument(format!(
                "{tokens} tokens with {query_heads} query heads exceed 32-bit indices"
            )));
        }

        let pack_factor = match product_memory {
            ProductMemory::TensorMemory if tokens <= 8192 => 2,
            ProductMemory::TensorMemory => 1,
            ProductMemory::Registers => HEADS_PER_GROUP,
        };

        let workload = Self { tokens, key_value_heads, pack_factor, mask: Mask::Causal, target };
        if workload.row_heads() > MAXIMUM_GRID_HEADS {
            return Err(Error::invalid_argument(format!(
                "{query_heads} query heads exceed {MAXIMUM_GRID_HEADS} blocks in one axis"
            )));
        }

        Ok(workload)
    }

    /// Replaces the mask with [`Mask::Lengths`] and selects how many query heads the backward pass interleaves.
    ///
    /// **The padding of the queries, keys, values and output cotangents must be finite**, with a magnitude of at most
    /// 1e18. NaN or infinity there reaches the results of real tokens without an error. Fill the padding with zeros if
    /// its contents are unknown.
    ///
    /// # Errors
    ///
    /// Returns an error if the arrays or grids of `sequences` sequences are too large for the kernels, if there is no
    /// sequence, or on DGX Spark, whose kernels only have a causal mask.
    pub fn with_lengths(self, sequences: u32) -> Result<Self, Error> {
        // TODO(eaplatanios): The schedules for DGX Spark need no other roles for lengths. A visit then masks the last
        //  block of keys of the sequence, and the pack factor has to stay four.
        if self.product_memory() == ProductMemory::Registers {
            return Err(Error::invalid_argument(format!("the kernels for `{}` only have a causal mask", self.target)));
        }

        if sequences == 0 {
            return Err(Error::invalid_argument("the kernels need at least one sequence"));
        }

        let (tokens, query_heads) = (self.tokens, self.query_heads());
        if u64::from(sequences) * u64::from(tokens * query_heads * CHANNELS) > u64::from(u32::MAX) {
            return Err(Error::invalid_argument(format!(
                "{sequences} sequences of {tokens} tokens with {query_heads} query heads exceed 32-bit indices",
            )));
        }

        // Without interleaving, each query head has its own position in the grid of the backward pass.
        if u64::from(sequences) * u64::from(query_heads) > u64::from(MAXIMUM_GRID_HEADS) {
            return Err(Error::invalid_argument(format!(
                "{sequences} sequences with {query_heads} query heads exceed {MAXIMUM_GRID_HEADS} blocks in one axis",
            )));
        }

        let workload = Self { mask: Mask::Lengths { sequences }, ..self };
        Ok(Self { pack_factor: workload.lengths_pack_factor(), ..workload })
    }

    /// Selects how many query heads share one row axis in the backward pass.
    ///
    /// # Errors
    ///
    /// Returns an error if the schedules do not support the number of heads, or if the backward grid would be too large.
    /// B200 supports one or two heads, and four with lengths. DGX Spark requires four heads.
    pub fn with_pack_factor(self, pack_factor: u32) -> Result<Self, Error> {
        if !matches!(pack_factor, 1 | 2 | 4) {
            return Err(Error::invalid_argument(format!(
                "the backward kernel packs 1, 2 or 4 query heads, got {pack_factor}"
            )));
        }

        let is_supported = match self.product_memory() {
            ProductMemory::TensorMemory => self.mask != Mask::Causal || pack_factor != HEADS_PER_GROUP,
            ProductMemory::Registers => pack_factor == HEADS_PER_GROUP,
        };

        if !is_supported {
            return Err(Error::invalid_argument(format!(
                "the kernels for `{}` with this mask cannot pack {pack_factor} query heads",
                self.target,
            )));
        }

        let workload = Self { pack_factor, ..self };
        let row_heads = workload.row_heads() * workload.sequences();
        if row_heads > MAXIMUM_GRID_HEADS {
            return Err(Error::invalid_argument(format!(
                "the backward grid supports at most {MAXIMUM_GRID_HEADS} row heads, got {row_heads}",
            )));
        }

        Ok(workload)
    }

    /// Returns the keys that each query row attends to.
    pub fn mask(&self) -> Mask {
        self.mask
    }

    /// Returns the workload of a single sequence with the same mask. The portable definitions describe it.
    pub fn single_sequence(self) -> Self {
        match self.mask {
            Mask::Causal => self,
            Mask::Lengths { .. } => Self { mask: Mask::Lengths { sequences: 1 }, ..self },
        }
    }

    /// Returns the number of sequences.
    pub fn sequences(&self) -> u32 {
        match self.mask {
            Mask::Causal => 1,
            Mask::Lengths { sequences } => sequences,
        }
    }

    /// Returns the number of tokens of each sequence, including padding.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// Returns the number of query heads of a sequence.
    pub fn query_heads(&self) -> u32 {
        self.key_value_heads * HEADS_PER_GROUP
    }

    /// Returns the number of key/value heads of a sequence.
    pub fn key_value_heads(&self) -> u32 {
        self.key_value_heads
    }

    /// Returns the number of query heads that share one row axis in the backward pass. Row `r` of row head `h` is
    /// token `r / pack_factor` of query head `h * pack_factor + r % pack_factor`.
    pub fn pack_factor(&self) -> u32 {
        self.pack_factor
    }

    /// Returns the GPU for which the kernels are made.
    pub fn target(&self) -> Target {
        self.target
    }

    /// Returns the memory of the matrix products.
    pub fn product_memory(&self) -> ProductMemory {
        ProductMemory::new(self.target)
    }

    /// Returns the extents of the tiles of the forward and the backward pass.
    pub fn tiles(&self) -> Tiles {
        self.product_memory().tiles()
    }

    /// Returns the number of row axes of a sequence in the backward pass.
    pub fn row_heads(&self) -> u32 {
        self.query_heads() / self.pack_factor
    }

    /// Returns the number of query rows on each row axis of the backward pass.
    pub fn rows(&self) -> u32 {
        self.tokens * self.pack_factor
    }

    /// Returns the number of key/value heads that the forward pass finishes before it starts on the next ones.
    pub(super) fn forward_section_heads(&self) -> u32 {
        // One token has `BF16` keys and values.
        let head_bytes = u64::from(self.tokens) * u64::from(2 * 2 * CHANNELS);
        let heads = (u64::from(SECTION_BYTES) / head_bytes).max(1);
        self.key_value_heads.min(1 << heads.ilog2())
    }

    /// Returns the forward grid, which has one block for each tile of a group of query heads.
    pub(super) fn forward_grid(&self) -> [u32; 3] {
        [self.tokens / self.tiles().forward_tokens(), self.sequences() * self.key_value_heads, 1]
    }

    /// Returns the backward grid. On B200, two consecutive blocks along the first axis form a cluster, which owns 256
    /// keys of one row head. On DGX Spark, each block owns 64 keys.
    pub(super) fn backward_grid(&self) -> [u32; 3] {
        let blocks = match self.product_memory() {
            ProductMemory::TensorMemory => 2,
            ProductMemory::Registers => 1,
        };

        [self.tokens / self.tiles().backward_keys() * blocks, self.sequences() * self.row_heads(), 1]
    }

    /// Returns the grid with one block for each tile of 128 query rows.
    pub(super) fn query_tile_grid(&self) -> [u32; 3] {
        [self.rows() / TILE_ROWS, self.sequences() * self.row_heads(), 1]
    }

    /// Returns the grid with one block for each tile of 128 keys.
    pub(super) fn key_tile_grid(&self) -> [u32; 3] {
        [self.tokens / TILE_ROWS, self.sequences() * self.key_value_heads, 1]
    }

    /// Splits a position in the second axis of a grid into the sequence and the head in this sequence. `heads` is the
    /// number of heads of a sequence in the grid.
    pub(super) fn split_head<'k>(&self, k: KernelBuilder<'k>, head: Value<'k, u32>, heads: u32) -> [Value<'k, u32>; 2] {
        if self.sequences() == 1 { [k.value(0), head] } else { [head / heads, head % heads] }
    }

    /// Declares the parameter with the length of each sequence, which the kernels for [`Mask::Lengths`] have.
    pub(super) fn lengths(&self, signature: &mut KernelSignature) -> Option<PointerParameter<u32>> {
        match self.mask {
            Mask::Causal => None,
            Mask::Lengths { .. } => Some(signature.pointer("lengths", 4)),
        }
    }

    /// Returns the launch arguments for the given arrays, followed by the one for [`Self::lengths`].
    pub(super) fn arguments<'o>(&self, arrays: &Arrays<'o>, parameters: &[Array]) -> Vec<CudaKernelArgument<'o>> {
        let lengths = (self.mask != Mask::Causal).then_some(Array::Length);
        parameters.iter().copied().chain(lengths).map(|array| arrays.get(array).into()).collect()
    }

    /// Returns whether a position, which consists of a sequence and a token, is in front of the length of the sequence.
    /// Without lengths it always is, and neither this function nor [`KernelBuilder::when`] records anything.
    pub(super) fn is_token<'k>(
        &self,
        k: KernelBuilder<'k>,
        lengths: Option<PointerParameter<u32>>,
        position: impl FnOnce() -> [Value<'k, u32>; 2],
    ) -> Predicate<'k> {
        lengths.map_or(k.predicate(true), |lengths| {
            let [sequence, token] = position();
            token.less_than(k.parameter(lengths).offset(sequence).load_invariant())
        })
    }

    /// Returns the position of a token in the first axis of the queries, keys and values.
    pub(super) fn array_token<I: Coordinate>(&self, sequence: I, token: I) -> I {
        if self.sequences() == 1 { token } else { sequence * self.tokens + token }
    }

    /// Describes boxes of `box_rows` rows and 64 channels in an array with the shape of the queries. One row axis
    /// interleaves `packed_heads` query heads, so a box spans `box_rows / packed_heads` tokens. The last dimension
    /// counts the sequences.
    pub(super) fn query_map(&self, packed_heads: u32, box_rows: u32) -> CudaTensorMapLayout {
        let row_heads = u64::from(self.query_heads() / packed_heads);
        let (tokens, packed) = (u64::from(self.tokens), u64::from(packed_heads));
        let head_bytes = 2 * u64::from(CHANNELS);
        let token_bytes = u64::from(self.query_heads()) * head_bytes;
        let (sequences, sequence_bytes) = (u64::from(self.sequences()), tokens * token_bytes);

        if packed_heads == 1 {
            let dimensions = [u64::from(CHANNELS), tokens, row_heads, sequences];
            return tensor_map(dimensions, [token_bytes, head_bytes, sequence_bytes], [64, box_rows, 1, 1]);
        }

        let dimensions = [u64::from(CHANNELS), packed, tokens, row_heads, sequences];
        let strides = [head_bytes, token_bytes, packed * head_bytes, sequence_bytes];
        tensor_map(dimensions, strides, [64, packed_heads, box_rows / packed_heads, 1, 1])
    }

    /// Describes boxes of `box_rows` tokens and 64 channels in an array with the shape of the keys. The last dimension
    /// counts the sequences.
    pub(super) fn key_value_map(&self, box_rows: u32) -> CudaTensorMapLayout {
        let (tokens, heads) = (u64::from(self.tokens), u64::from(self.key_value_heads));
        let head_bytes = 2 * u64::from(CHANNELS);
        let dimensions = [u64::from(CHANNELS), tokens, heads, u64::from(self.sequences())];
        tensor_map(dimensions, [heads * head_bytes, head_bytes, tokens * heads * head_bytes], [64, box_rows, 1, 1])
    }

    /// Returns the extents of an array, which is contiguous and row-major.
    pub fn shape(&self, array: Array) -> Vec<u32> {
        let sequences = self.sequences();
        match array {
            Array::Query | Array::OutputCotangent | Array::Output | Array::QueryCotangent => {
                vec![sequences * self.tokens, self.query_heads(), CHANNELS]
            }
            Array::Key | Array::Value | Array::KeyCotangent | Array::ValueCotangent => {
                vec![sequences * self.tokens, self.key_value_heads, CHANNELS]
            }
            Array::LogNormalizer => vec![sequences * self.query_heads(), self.tokens],
            Array::RowNormalizer | Array::RowSum => vec![sequences * self.row_heads(), self.rows()],
            Array::QueryAccumulator => vec![sequences * self.row_heads(), self.rows() * CHANNELS],
            Array::KeyAccumulator | Array::ValueAccumulator => {
                vec![sequences * self.key_value_heads, self.tokens * CHANNELS]
            }
            Array::Length => vec![sequences],
        }
    }

    /// Returns the row-major position of an entry along the first `N` axes of an array. The position counts blocks of
    /// the remaining axes, so the caller multiplies it by their size and adds the offset within a block.
    #[track_caller]
    pub(super) fn position<I: Coordinate, const N: usize>(&self, array: Array, coordinates: [I; N]) -> I {
        let extents = self.shape(array);
        let mut position = coordinates[0];
        for axis in 1..N {
            position = position * extents[axis] + coordinates[axis];
        }

        position
    }

    /// Returns whether a kernel uses the array. On DGX Spark, the cotangents of the keys and values need no
    /// accumulator.
    pub fn uses(&self, array: Array) -> bool {
        match array {
            Array::KeyAccumulator | Array::ValueAccumulator => self.product_memory() == ProductMemory::TensorMemory,
            Array::Length => self.mask != Mask::Causal,
            _ => true,
        }
    }

    /// Returns the size of an array in bytes.
    pub fn size_bytes(&self, array: Array) -> usize {
        self.shape(array).into_iter().map(|extent| extent as usize).product::<usize>() * array.element_bytes()
    }

    /// Returns how many query heads the backward pass should interleave for [`Mask::Lengths`].
    ///
    /// Four heads read the keys and values least often, but the clusters also have to fill the GPU. The estimate
    /// multiplies the rounds of clusters on a B200 by the work of one cluster for sequences without padding.
    fn lengths_pack_factor(self) -> u32 {
        let time = |&pack_factor: &u32| {
            let workload = Self { pack_factor, ..self };
            let [cluster_blocks, row_heads, _] = workload.backward_grid();
            let rounds = (cluster_blocks / 2 * row_heads).div_ceil(CONCURRENT_CLUSTERS);
            rounds * (workload.rows() / TILE_ROWS + CLUSTER_OVERHEAD_VISITS)
        };

        // More heads win a tie, because they read the keys and values less often.
        [HEADS_PER_GROUP, 2, 1].into_iter().min_by_key(time).unwrap()
    }
}

/// Array in device memory that the kernels exchange.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Array {
    /// Queries.
    Query,

    /// Keys.
    Key,

    /// Values.
    Value,

    /// Cotangent of the output, which seeds the backward pass.
    OutputCotangent,

    /// Output of the forward pass.
    Output,

    /// Natural logarithm of the sum of exponentials of each query row, by query head.
    LogNormalizer,

    /// [`Self::LogNormalizer`] in base two and in the row order of the backward pass.
    RowNormalizer,

    /// Sum over the channels of the output times its cotangent for each row of the backward pass.
    RowSum,

    /// `F32` sums of the query cotangent in tiles of 128 rows on B200, and of 64 rows on DGX Spark.
    QueryAccumulator,

    /// `F32` sums of the key cotangent in tiles of 128 tokens.
    KeyAccumulator,

    /// `F32` sums of the value cotangent in tiles of 128 tokens.
    ValueAccumulator,

    /// Cotangent of the queries.
    QueryCotangent,

    /// Cotangent of the keys.
    KeyCotangent,

    /// Cotangent of the values.
    ValueCotangent,

    /// Number of tokens of each sequence without padding, as `U32`. Only the kernels for [`Mask::Lengths`] read it.
    Length,
}

impl Array {
    /// All arrays in the order of their declaration.
    pub const ALL: [Self; 15] = [
        Self::Query,
        Self::Key,
        Self::Value,
        Self::OutputCotangent,
        Self::Output,
        Self::LogNormalizer,
        Self::RowNormalizer,
        Self::RowSum,
        Self::QueryAccumulator,
        Self::KeyAccumulator,
        Self::ValueAccumulator,
        Self::QueryCotangent,
        Self::KeyCotangent,
        Self::ValueCotangent,
        Self::Length,
    ];

    /// Returns the size of one element.
    fn element_bytes(self) -> usize {
        match self {
            Self::Query
            | Self::Key
            | Self::Value
            | Self::OutputCotangent
            | Self::Output
            | Self::QueryCotangent
            | Self::KeyCotangent
            | Self::ValueCotangent => 2,
            Self::LogNormalizer
            | Self::RowNormalizer
            | Self::RowSum
            | Self::QueryAccumulator
            | Self::KeyAccumulator
            | Self::ValueAccumulator
            | Self::Length => 4,
        }
    }
}

/// Device allocations of the arrays that a workload [uses](Workload::uses).
#[derive(Copy, Clone, Debug)]
pub(super) struct Arrays<'o> {
    /// Start of each allocation in the order of [`Array::ALL`], or [`None`] if no kernel uses the array.
    pointers: [Option<CudaDevicePointer<'o>>; Array::ALL.len()],
}

impl<'o> Arrays<'o> {
    /// Allocates the arrays with `allocate`, which receives the size in bytes.
    pub(super) fn new<E>(
        workload: &Workload,
        mut allocate: impl FnMut(usize) -> Result<CudaDevicePointer<'o>, E>,
    ) -> Result<Self, E> {
        let mut pointers = [None; Array::ALL.len()];
        for (pointer, array) in pointers.iter_mut().zip(Array::ALL).filter(|(_, array)| workload.uses(*array)) {
            *pointer = Some(allocate(workload.size_bytes(array))?);
        }

        Ok(Self { pointers })
    }

    /// Returns the start of an array.
    ///
    /// # Panics
    ///
    /// Panics if the workload does not use the array.
    pub(super) fn get(&self, array: Array) -> CudaDevicePointer<'o> {
        self.pointers[array as usize].unwrap()
    }
}

/// Describes boxes of a `BF16` array whose dimensions start with the channels. Each row of a box occupies 128 bytes of
/// shared memory, in which the 16-byte chunks are permuted to spread the rows across the memory banks.
fn tensor_map<const N: usize, const M: usize>(
    dimensions: [u64; N],
    strides: [u64; M],
    extents: [u32; N],
) -> CudaTensorMapLayout {
    CudaTensorMapLayout::new(CudaScalarType::BF16, dimensions, strides, extents)
        .with_swizzle(CudaTensorMapSwizzle::Bytes128)
        .with_l2_promotion(CudaTensorMapL2Promotion::Bytes128)
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use super::*;

    /// Returns the workload of the comparison with FlashAttention-4 for one length.
    fn workload(tokens: u32) -> Workload {
        Workload::new(tokens, 32, 8, 128).unwrap()
    }

    #[test]
    fn test_workload_new() {
        for (tokens, pack_factor) in [(2048, 2), (8192, 2), (32768, 1)] {
            let (mask, target) = (Mask::Causal, Target::Sm100a);
            assert_eq!(workload(tokens), Workload { tokens, key_value_heads: 8, pack_factor, mask, target });
        }

        for ((tokens, query_heads, key_value_heads, channels), expected) in [
            ((2048, 32, 8, 64), "the kernels need 128 channels for each head, got 64"),
            (
                (2048, 32, 32, 128),
                "the kernels need a power of two of key/value heads with 4 query heads each, got 32 key/value heads \
                 and 32 query heads",
            ),
            (
                (2048, 24, 6, 128),
                "the kernels need a power of two of key/value heads with 4 query heads each, got 6 key/value heads \
                 and 24 query heads",
            ),
            ((0, 32, 8, 128), "the number of tokens must be a multiple of 256, got 0"),
            ((2176, 32, 8, 128), "the number of tokens must be a multiple of 256, got 2176"),
            ((1 << 20, 32, 8, 128), "1048576 tokens with 32 query heads exceed 32-bit indices"),
        ] {
            let error = Workload::new(tokens, query_heads, key_value_heads, channels).unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn test_workload_for_target() {
        // Products in registers need smaller tiles, so they support more numbers of tokens.
        let new = |tokens| Workload::for_target(Target::Sm121, tokens, 32, 8, 128);
        for (tokens, forward_grid) in [(64, [2, 8, 1]), (192, [6, 8, 1]), (2048, [64, 8, 1]), (32768, [1024, 8, 1])] {
            let workload = new(tokens).unwrap();
            assert_eq!((workload.pack_factor(), workload.row_heads(), workload.rows()), (4, 8, 4 * tokens));
            assert_eq!(workload.forward_grid(), forward_grid);
            assert_eq!(workload.backward_grid(), [tokens / 64, 8, 1]);
        }

        for tokens in [0, 32, 2080] {
            let message = format!("the number of tokens must be a multiple of 64, got {tokens}");
            assert_eq!(new(tokens).unwrap_err().to_string(), message);
        }

        // The elements of these arrays still have 32-bit indices, but each key/value head needs a row of the grid.
        let new = |key_value_heads| Workload::for_target(Target::Sm121, 64, 4 * key_value_heads, key_value_heads, 128);
        assert_eq!(new(32768).unwrap().backward_grid(), [1, 32768, 1]);
        assert_eq!(new(65536).unwrap_err().to_string(), "262144 query heads exceed 65535 blocks in one axis");
    }

    #[test]
    fn test_workload_with_lengths() {
        let expected = Workload { pack_factor: 4, mask: Mask::Lengths { sequences: 3 }, ..workload(2048) };
        assert_eq!(workload(2048).with_lengths(3).unwrap(), expected);

        // These are the largest numbers of sequences for both limits.
        workload(32768).with_lengths(31).unwrap();
        Workload::new(256, 1024, 256, 128).unwrap().with_lengths(63).unwrap();
        for (workload, sequences, expected) in [
            (workload(2048), 0, "the kernels need at least one sequence"),
            (
                Workload::for_target(Target::Sm121, 2048, 32, 8, 128).unwrap(),
                2,
                "the kernels for `sm_121` only have a causal mask",
            ),
            (workload(32768), 32, "32 sequences of 32768 tokens with 32 query heads exceed 32-bit indices"),
            (
                Workload::new(256, 1024, 256, 128).unwrap(),
                64,
                "64 sequences with 1024 query heads exceed 65535 blocks in one axis",
            ),
        ] {
            assert_eq!(workload.with_lengths(sequences).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_workload_with_pack_factor() {
        let workload = workload(2048).with_pack_factor(1).unwrap();
        assert_eq!((workload.row_heads(), workload.rows()), (32, 2048));

        // Four heads need lengths on B200, and they are the only choice on DGX Spark.
        let lengths = workload.with_lengths(1).unwrap();
        assert_eq!(lengths.with_pack_factor(4).unwrap().pack_factor(), 4);
        let spark = Workload::for_target(Target::Sm121, 64, 4, 1, 128).unwrap();
        assert_eq!(spark.with_pack_factor(4).unwrap(), spark);

        for (workload, pack_factor, expected) in [
            (workload, 3, "the backward kernel packs 1, 2 or 4 query heads, got 3"),
            (workload, 4, "the kernels for `sm_100a` with this mask cannot pack 4 query heads"),
            (spark, 2, "the kernels for `sm_121` with this mask cannot pack 2 query heads"),
            (
                Workload::new(256, 65536, 16384, 128).unwrap(),
                1,
                "the backward grid supports at most 65535 row heads, got 65536",
            ),
        ] {
            assert_eq!(workload.with_pack_factor(pack_factor).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_workload_forward_section_heads() {
        assert_eq!([2048, 8192, 32768].map(|tokens| workload(tokens).forward_section_heads()), [8, 8, 2]);

        // The keys and values of a single head can exceed the cache.
        assert_eq!(workload(1 << 18).forward_section_heads(), 1);
    }

    // The grids, tensor maps and shapes below are the ones that FlashAttention-4 passed to the CUDA driver.
    #[test]
    fn test_workload_forward_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).forward_grid());
        assert_eq!(grids, [[32, 8, 1], [128, 8, 1], [512, 8, 1]]);
    }

    #[test]
    fn test_workload_backward_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).backward_grid());
        assert_eq!(grids, [[16, 16, 1], [64, 16, 1], [256, 32, 1]]);
    }

    #[test]
    fn test_workload_query_tile_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).query_tile_grid());
        assert_eq!(grids, [[32, 16, 1], [128, 16, 1], [256, 32, 1]]);
    }

    #[test]
    fn test_workload_key_tile_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).key_tile_grid());
        assert_eq!(grids, [[16, 8, 1], [64, 8, 1], [256, 8, 1]]);
    }

    #[test]
    fn test_workload_sequences() {
        let workload = workload(2048).with_lengths(3).unwrap();
        assert_eq!(workload.forward_grid(), [32, 24, 1]);
        assert_eq!(workload.backward_grid(), [16, 24, 1]);
        assert_eq!(workload.query_tile_grid(), [64, 24, 1]);
        assert_eq!(workload.key_tile_grid(), [16, 24, 1]);
        assert_eq!(workload.array_token(2u32, 5), 4101);

        // The sequences are the last dimension of each tensor map.
        assert_eq!(
            workload.query_map(4, 128),
            tensor_map([128, 4, 2048, 8, 3], [256, 8192, 1024, 16777216], [64, 4, 32, 1, 1]),
        );
        assert_eq!(workload.query_map(1, 128), tensor_map([128, 2048, 32, 3], [8192, 256, 16777216], [64, 128, 1, 1]));
        assert_eq!(workload.key_value_map(256), tensor_map([128, 2048, 8, 3], [2048, 256, 4194304], [64, 256, 1, 1]));

        let shape = |array| workload.shape(array);
        assert_eq!(shape(Array::Query), [6144, 32, 128]);
        assert_eq!(shape(Array::Key), [6144, 8, 128]);
        assert_eq!(shape(Array::LogNormalizer), [96, 2048]);
        assert_eq!(shape(Array::RowSum), [24, 8192]);
        assert_eq!(shape(Array::QueryAccumulator), [24, 1048576]);
        assert_eq!(shape(Array::KeyAccumulator), [24, 262144]);
        assert_eq!(shape(Array::Length), [3]);
    }

    #[test]
    fn test_workload_query_map() {
        for (tokens, batch_bytes) in [(2048, 16777216), (8192, 67108864), (32768, 268435456)] {
            let extent = u64::from(tokens);
            assert_eq!(
                workload(tokens).query_map(4, 128),
                tensor_map([128, 4, extent, 8, 1], [256, 8192, 1024, batch_bytes], [64, 4, 32, 1, 1]),
            );
            assert_eq!(
                workload(tokens).query_map(2, 64),
                tensor_map([128, 2, extent, 16, 1], [256, 8192, 512, batch_bytes], [64, 2, 32, 1, 1]),
            );
            assert_eq!(
                workload(tokens).query_map(2, 128),
                tensor_map([128, 2, extent, 16, 1], [256, 8192, 512, batch_bytes], [64, 2, 64, 1, 1]),
            );
            assert_eq!(
                workload(tokens).query_map(1, 64),
                tensor_map([128, extent, 32, 1], [8192, 256, batch_bytes], [64, 64, 1, 1]),
            );
        }
    }

    #[test]
    fn test_workload_key_value_map() {
        for (tokens, batch_bytes) in [(2048, 4194304), (8192, 16777216), (32768, 67108864)] {
            let dimensions = [128, u64::from(tokens), 8, 1];
            assert_eq!(
                workload(tokens).key_value_map(128),
                tensor_map(dimensions, [2048, 256, batch_bytes], [64, 128, 1, 1]),
            );
            assert_eq!(
                workload(tokens).key_value_map(256),
                tensor_map(dimensions, [2048, 256, batch_bytes], [64, 256, 1, 1]),
            );
        }
    }

    #[test]
    fn test_workload_shape() {
        for (tokens, rows, query_values, key_values) in [
            (2048, [16, 4096], [16, 524288], [8, 262144]),
            (8192, [16, 16384], [16, 2097152], [8, 1048576]),
            (32768, [32, 32768], [32, 4194304], [8, 4194304]),
        ] {
            let shapes = Array::ALL.map(|array| workload(tokens).shape(array));
            let (queries, keys) = (vec![tokens, 32, 128], vec![tokens, 8, 128]);
            let expected = [
                queries.clone(),
                keys.clone(),
                keys.clone(),
                queries.clone(),
                queries.clone(),
                vec![32, tokens],
                rows.to_vec(),
                rows.to_vec(),
                query_values.to_vec(),
                key_values.to_vec(),
                key_values.to_vec(),
                queries,
                keys.clone(),
                keys,
                vec![1],
            ];

            assert_eq!(shapes, expected);
        }
    }

    #[test]
    fn test_workload_position() {
        let workload = workload(2048);
        assert_eq!(workload.position(Array::Query, [3]), 3);
        assert_eq!(workload.position(Array::Query, [3, 2]), 3 * 32 + 2);
        assert_eq!(workload.position(Array::Query, [3, 2, 1]), (3 * 32 + 2) * 128 + 1);
        assert_eq!(workload.position(Array::LogNormalizer, [3, 2]), 3 * 2048 + 2);
    }

    #[test]
    fn test_workload_uses() {
        let unused =
            |workload: Workload| Array::ALL.into_iter().filter(|array| !workload.uses(*array)).collect::<Vec<_>>();
        assert_eq!(unused(workload(2048)), [Array::Length]);
        assert_eq!(unused(workload(2048).with_lengths(1).unwrap()), []);
        let registers = Workload::for_target(Target::Sm121, 2048, 32, 8, 128).unwrap();
        assert_eq!(unused(registers), [Array::KeyAccumulator, Array::ValueAccumulator, Array::Length]);
    }

    #[test]
    fn test_workload_size_bytes() {
        assert_eq!(workload(32768).size_bytes(Array::Query), 256 << 20);
        assert_eq!(workload(32768).size_bytes(Array::LogNormalizer), 4 << 20);
        assert_eq!(workload(32768).size_bytes(Array::KeyAccumulator), 128 << 20);
    }

    #[test]
    fn test_workload_lengths_pack_factor() {
        // These are the fastest choices on a B200, except for differences of about 1%.
        let factors = [
            (512, [(16, 1), (72, 4), (76, 2), (80, 2), (140, 4), (148, 4), (150, 4), (160, 4), (256, 4)]),
            (1024, [(16, 1), (72, 4), (76, 2), (80, 2), (140, 4), (148, 4), (152, 2), (160, 2), (220, 4)]),
            (4096, [(16, 1), (64, 4), (80, 1), (144, 4), (160, 1), (224, 1), (256, 2), (304, 2), (1024, 4)]),
        ];

        for (tokens, factors) in factors {
            for (clusters, expected) in factors {
                // One key/value head has a cluster of four query heads for each 256 tokens.
                let workload = Workload::new(tokens, 4, 1, 128).unwrap();
                let workload = workload.with_lengths(clusters * 256 / tokens).unwrap();
                assert_eq!(workload.pack_factor(), expected, "{clusters} clusters with {tokens} tokens");
            }
        }
    }

    #[test]
    fn test_array_all() {
        // `Arrays::get` uses the declaration order as its index.
        assert_eq!(Array::ALL.map(|array| array as usize), from_fn(|index| index));
    }
}
