//! Kernel that adds the cotangents of the queries, keys and values to the accumulators.
//!
//! This kernel translates `FlashAttentionBackwardSm100` in `flash_attn/cute/flash_bwd_sm100.py` of FlashAttention-4
//! 4.0.0b45 (see `LICENSE-FLASH-ATTENTION-4`), together with the parts of `mask.py`, `utils.py` and
//! `tile_scheduler.py` that a causal mask needs.
//!
//! # Work of a Cluster
//!
//! Two blocks form a _cluster_. It owns 256 keys for one row head, which is one query head or several packed ones.
//! With a causal mask, it visits the tiles of 128 query rows that attend to these keys, from the tile with the first of
//! its keys to the last tile of the sequence. For 1,024 tokens and a pack factor of one, these are the visits with a
//! mask (`m`), the visits without one (`v`) and the tiles that a cluster skips (`.`):
//!
//! ```text
//!   Tile of 128 query rows     0  1  2  3  4  5  6  7
//!   Cluster 0, keys   0-255    m  m  v  v  v  v  v  v
//!   Cluster 1, keys 256-511    .  .  m  m  v  v  v  v
//!   Cluster 2, keys 512-767    .  .  .  .  m  m  v  v
//!   Cluster 3, keys 768-1023   .  .  .  .  .  .  m  m
//! ```
//!
//! A _visit_ computes
//!
//! ```text
//!   S  = K Qᵀ                  scores, with one row for each key
//!   P  = exp2(S log2(e) - n)   probabilities. The forward pass saved the normalizers n
//!   dP = V dOᵀ                 cotangents of the probabilities
//!   dS = P (dP - r)            cotangents of the scores. An earlier kernel computed the row sums r
//!   dV += P dO                 stays in tensor memory until the last visit
//!   dK += dS Q                 stays in tensor memory until the last visit
//!   dQ = dSᵀ K                 leaves the cluster after every visit
//! ```
//!
//! Each block holds the rows of its own 128 keys in tensor memory, and the tensor cores of both blocks compute every
//! product together. They read the right-hand side from the shared memory of both blocks, so each block loads only
//! half of it. The sum over the keys in dQ needs dS as an input in shared memory, where each block holds all 256 keys
//! for 64 of the query rows. The blocks therefore exchange half of dS in every visit. Each block computes one row of
//! this table and needs one column of it:
//!
//! ```text
//!   dS                       Query rows 0-63    Query rows 64-127
//!   Keys   0-127, block 0    stays              goes to block 1
//!   Keys 128-255, block 1    goes to block 0    stays
//! ```
//!
//! Several clusters contribute to each cotangent, so they all add to accumulators with atomic operations. The order of
//! these additions is not fixed, and repeated launches can differ in the last bits. That is always possible for dQ.
//! For dK and dV it needs a pack factor of one, where four clusters add to each value. Long causal sequences and some
//! batches with padding use it. With two clusters the order does not matter.
//!
//! # Sequences with Padding
//!
//! With [`Mask::Lengths`], a cluster visits all tiles of query rows that contain tokens of its sequence, starting with
//! the first one. It hides the keys behind the length in each visit. The rows behind the length need no mask, because
//! the preprocess kernel gives them an infinite normalizer and so a probability of zero. A cluster whose keys are all
//! padding ends at once. The pack factor depends on how well the clusters fill the GPU, as
//! `Workload::lengths_pack_factor` explains.
//!
//! For most shapes, FlashAttention-4 packs all four query heads of a group for this mask. One cluster then has the
//! complete dK and dV and stores them in their arrays itself. This kernel adds them to `F32` accumulators with each
//! pack factor, so other kernels have to clear these before and convert them afterwards. For one sequence of 2,048
//! tokens on a B200, this kernel alone takes 3% less time than the one of FlashAttention-4, but all launches of the
//! backward pass together take 3% more. The faster forward pass more than makes up for it. With more tokens in a
//! sequence the loss shrinks, because the additional work grows with the tokens and the one of the products with their
//! square.
//!
//! # Roles
//!
//! Both blocks have the same roles, but only the first one issues products.
//!
//! | Warps | Role      | Registers | Task                                                                        |
//! | ----- | --------- | --------: | --------------------------------------------------------------------------- |
//! | 0-3   | `Reduce`  |       136 | Adds dQ of each visit to its accumulator                                    |
//! | 4-7   | `Compute` |       136 | P and dS for query rows 32-63 and 96-127. Adds half of dV and dK at the end |
//! | 8-11  | `Compute` |       136 | P and dS for query rows 0-31 and 64-95. Adds the other half of dV and dK    |
//! | 12    | `Matrix`  |       104 | All products. Owns the tensor memory                                        |
//! | 13    | `Load`    |       104 | Copies of the inputs to shared memory                                       |
//! | 14    | `Relay`   |       104 | Tells the first block that dS of the other block has arrived                |
//! | 15    | `Idle`    |       104 | None. Fills the last warpgroup                                              |
//!
//! # Timeline
//!
//! The scores of the next visit start before the last three products of the current one, so the compute warps find new
//! scores when they finish dS. Time runs to the right, and the number is the visit.
//!
//! ```text
//!   Load     Q1 dO1        Qᵣ0  Q2 dO2             Qᵣ1  Q3 dO3
//!   Matrix   S0 dP0 dV0 | S1 dK0 dP1 dQ0 dV1 | S2 dK1 dP2 dQ1 dV2 | ... | dKₗ dQₗ
//!   Compute     P0  dS0 send    P1       dS1 send    P2       dS2 send        | dV dK
//!   Relay                 dS0                  dS1                  dS2
//!   Reduce                            dQ0                  dQ1            dQₗ
//! ```
//!
//! `Qᵣ` are the queries by row for dK, which the kernel needs one visit later than the queries by channel for S.
//! The last visit `l` has no successor. The totals dV and dK then leave through the buffers of the values and keys.
//!
//! The matrices share the 512 columns of tensor memory. A matrix in the lower row replaces the part of the upper one
//! above it:
//!
//! ```text
//!   0       64      128             256     320     384             512
//!   ├───────┴───────┼───────────────┼───────┴───────┼───────────────┤
//!   │ S             │ dV            │ dP            │ dK            │
//!   │ P     │ dQ    │               │ dS    │       │               │
//! ```
//!
//! The compute warps therefore read all columns that they replace before any of them stores into one. dQ takes the
//! second half of S, and its product waits until the compute warps have read the scores of the next visit.
//!
//! # Fences
//!
//! PTX asks for a `tcgen05.fence` between accesses to the tensor memory and the synchronization that orders them with
//! the accesses of other warps, and the verifier rejects a kernel without it. FlashAttention-4 has none. This kernel
//! has all of them except for one, which belongs before the arrival behind the stores of P and makes the kernel 0.3%
//! slower for 32,768 tokens. The call of `arrive_unfenced` marks the place. Correct outputs in tests do not prove that
//! a fence is unnecessary, and deleting any of them changed no output. A kernel that is based on this one should start
//! with all of them and remove one only after measuring.
//!
//! # Order Between the Blocks
//!
//! Apart from the completions of the products, seven kinds of arrivals go to a barrier of the other block.
//! Three report that S, dP and dQ in tensor memory have been read, and one that dS is in shared memory. The others are
//! the bytes of the exchanged dS, the message of the relay role about them, and the departure before the tensor memory
//! is released. All of them have the default scope of PTX, which is the block. For tensor memory, the examples of PTX
//! use relaxed arrivals at cluster scope instead, and `ptxas` generates the same machine code for both.
//!
//! Only the arrival for dS in shared memory announces ordinary stores. PTX asks for a release fence at cluster scope
//! there. Neither FlashAttention-4 nor this kernel has it, because it makes the kernel at least a third slower.
//! The comment in [`Schedule::compute`] says what the kernel relies on instead.
//!
//! # Differences from FlashAttention-4
//!
//! - The two groups of compute warps are separate roles, because the columns of tensor memory are constants here.
//! - All barriers are initialized together, with one fence and one cluster barrier instead of one for each group.
//! - Nobody waited for the end of the last S, for the end of the last use of the keys by row, or for the release of
//!   the totals, so these signals do not exist.
//! - Fences order the accesses to tensor memory.
//! - The compute warps wait for each other three times in each visit instead of five times. The comments in
//!   [`Schedule::compute`] say what each barrier protects and why there is none in the two other places. The kernel is
//!   0.3 to 1% faster without them.
//! - The compute warps store each half of dS directly into its final buffer instead of moving the half for the other
//!   block to common registers first. The kernel is 0.5 to 1.7% faster with this order.
//! - The barrier at the end of the reduce role is gone, as are the wait and the barrier behind the last half of dV and
//!   dK. They protected nothing.
//! - All warps of the last warpgroup request 104 registers. FlashAttention-4 requests 24 in one of them, and PTX does
//!   not define what happens if the requests of a warpgroup differ.
//! - The kernel waits until its last atomic additions are written. PTX does not say that they finish if the kernel ends
//!   first.

use std::array::from_fn;
use std::f32::consts::LOG2_E;
use std::ops::Sub;

use ryft::cuda::kernels::ptx::{
    Axis, BF16, Coordinate, Cursor, Error, KernelBuilder, KernelSignature, LeftMatrix, MatrixOrder, MatrixProduct,
    NamedBarrier, Pair, Pointer, PointerParameter, Predicate, Program, Rounding, Shared, SharedMatrix,
    SharedMatrixLayout, SpecialRegister, Subnormals, TensorColumns, TensorCoreGroup, TensorFence, TensorMapParameter,
    TensorMemory, TransactionBarrier, Value, WarpLayout,
};
use ryft::cuda::{CudaKernelArgument, CudaKernelLauncher, CudaTensorMapSwizzle};

use super::postprocess::TileOrder;
use super::workload::{Array, Arrays, CHANNELS, Mask, TILE_ROWS, TILE_VALUES, Tiles, Workload};

/// Key rows of one cluster.
pub(super) const CLUSTER_KEYS: u32 = 2 * TILE_ROWS;

/// Packed query rows of a tile for which one block computes the query cotangent.
const BLOCK_QUERIES: u32 = TILE_ROWS / 2;

/// Packed query rows of each half of a tile for which one thread computes probabilities.
const GROUP_QUERIES: u32 = BLOCK_QUERIES / 2;

/// Values in 64 rows of 64 values, which is the unit of all matrices in shared memory.
const PANEL_VALUES: u32 = 64 * 64;

/// Bytes of the queries or output cotangents of one tile that both blocks receive together.
const QUERY_BYTES: u32 = TILE_ROWS * CHANNELS * 2;

/// Bytes of the keys or values of one cluster.
const KEY_BYTES: u32 = CLUSTER_KEYS * CHANNELS * 2;

/// Blocks of the cluster that receive the completion of a product. Bit `i` stands for the block with rank `i`.
const BOTH_BLOCKS: u16 = 0b11;

/// Buffers that the reduction of the query cotangent uses in turn.
const REDUCTION_SLOTS: u32 = 4;

/// Channels that one of these buffers holds for each of the 128 rows.
const SLOT_CHANNELS: u32 = 8;

/// Values in one of these buffers.
const SLOT_VALUES: u32 = TILE_ROWS * SLOT_CHANNELS;

/// Traces the kernel with the formulas of FlashAttention-4.
pub(super) fn program(workload: &Workload) -> Result<Program, Error> {
    schedule(workload, &FlashAttention::new(workload))
}

/// Returns the launch arguments of [`program`].
pub(super) fn arguments<'o>(
    workload: &Workload,
    launcher: &CudaKernelLauncher,
    arrays: &Arrays<'o>,
) -> Result<Vec<CudaKernelArgument<'o>>, ryft::cuda::Error> {
    let pack_factor = workload.pack_factor();
    let maps = [
        (Array::Query, workload.query_map(pack_factor, BLOCK_QUERIES)),
        (Array::Query, workload.query_map(pack_factor, TILE_ROWS)),
        (Array::Key, workload.key_value_map(TILE_ROWS)),
        (Array::Key, workload.key_value_map(CLUSTER_KEYS)),
        (Array::Value, workload.key_value_map(TILE_ROWS)),
        (Array::OutputCotangent, workload.query_map(pack_factor, BLOCK_QUERIES)),
        (Array::OutputCotangent, workload.query_map(pack_factor, TILE_ROWS)),
    ];

    let pointers =
        [Array::RowNormalizer, Array::RowSum, Array::QueryAccumulator, Array::KeyAccumulator, Array::ValueAccumulator];

    let maps = maps.iter().map(|(array, map)| Ok(launcher.encode_tensor_map(arrays.get(*array), map)?.into()));
    maps.chain(workload.arguments(arrays, &pointers).into_iter().map(Ok)).collect()
}

/// Traces the schedule with the given elementwise formulas.
pub(super) fn schedule(workload: &Workload, formulas: &impl BackwardFormulas) -> Result<Program, Error> {
    let mut signature = KernelSignature::new("attention_backward");
    let parameters = Parameters::new(&mut signature);
    let lengths = workload.lengths(&mut signature);

    Program::trace(&signature, &layout(), |k| {
        // The first copies start sooner if their tensor maps are already in the cache of the copy hardware.
        k.when(k.special(SpecialRegister::ThreadIndex).equal(0), || {
            for map in parameters.tensor_maps() {
                k.parameter(map).prefetch();
            }
        });

        let (signals, tensors, buffers) = (Signals::new(k), Tensors::new(k), Buffers::new(k));
        let [first, second] = [0, 1].map(|group| Role::Compute { group });
        let tensor_users = k.named_barrier([Role::Reduce, first, second, Role::Matrix]);
        let (compute, reduce) = (k.named_barrier([first, second]), k.named_barrier([Role::Reduce]));

        // A cluster ends here if all of its keys are padding, because its accumulators are already zero. Both of its
        // blocks have to decide the same. They do, because only the coordinates of the cluster matter.
        let length = lengths.map(|lengths| {
            let row_head = k.special(SpecialRegister::ClusterIndex(Axis::Y));
            let [sequence, _] = workload.split_head(k, row_head, workload.row_heads());
            let length = k.parameter(lengths).offset(sequence).load_invariant();
            let first_key = key_token(k.special(SpecialRegister::ClusterIndex(Axis::X)), k.value(0));
            k.when(first_key.greater_than_or_equal(length), || k.retire());
            length
        });

        k.initialize_transaction_barriers();

        // Each role reads the coordinates again. If all roles shared them, they would stay in registers while the
        // compute warps need all of theirs.
        let schedule = || {
            let cluster = k.special(SpecialRegister::ClusterIndex(Axis::X));
            Schedule {
                k,
                workload,
                formulas,
                parameters,
                cluster,
                row_head: k.special(SpecialRegister::ClusterIndex(Axis::Y)),
                rank: k.special(SpecialRegister::ClusterBlockRank),
                length,
                visits: match length {
                    None => visits(workload, cluster),
                    Some(length) => sequence_visits(workload, length),
                },
                signals,
                buffers,
                tensors,
                tensor_users,
                compute,
                reduce,
            }
        };

        k.on(Role::Reduce, || schedule().reduce());
        k.on(second, || schedule().compute(1));
        k.on(first, || schedule().compute(0));
        k.on(Role::Matrix, || schedule().matrix());
        k.on(Role::Load, || k.when(k.elect(), || schedule().load()));
        k.on(Role::Relay, || schedule().relay());
        k.on(Role::Idle, || {});
        Ok(())
    })
}

/// Elementwise expressions of the backward pass. The schedule decides which thread evaluates them and when.
pub(super) trait BackwardFormulas {
    /// Returns the first of the packed query rows of a tile that may attend to the key row. Zero or less means all of
    /// them, and the number of rows in the tile or more means none. The schedule only asks in the [`masked_visits`].
    fn first_visible_row<'k>(&self, position: ScorePosition<'k>) -> Value<'k, i32>;

    /// Returns two probabilities, unrounded. A hidden score is negative infinity. The schedule decides whether the
    /// pair belongs to two query rows or to two keys of one row, and passes the normalizer of each element.
    fn probability<'k>(&self, scores: Value<'k, Pair<f32>>, normalizers: Value<'k, Pair<f32>>) -> Value<'k, Pair<f32>>;

    /// Returns the cotangents of two scores, unrounded. `products` holds the values times the output cotangents.
    /// The pairs are those of [`Self::probability`].
    fn score_cotangent<'k>(
        &self,
        probabilities: Value<'k, Pair<f32>>,
        products: Value<'k, Pair<f32>>,
        row_sums: Value<'k, Pair<f32>>,
    ) -> Value<'k, Pair<f32>>;
}

/// Position of a row of scores in the problem.
#[derive(Copy, Clone, Debug)]
pub(super) struct ScorePosition<'k> {
    /// Tile of the keys that a cluster or block owns, i.e. its first coordinate.
    key_tile: Value<'k, u32>,

    /// Key row in its tile.
    key_row: Value<'k, u32>,

    /// Tile of packed query rows.
    query_tile: Value<'k, u32>,
}

impl<'k> ScorePosition<'k> {
    /// Creates a [`ScorePosition`]. The [`Tiles`] of the workload define the extents of both kinds of tiles.
    pub(super) fn new(key_tile: Value<'k, u32>, key_row: Value<'k, u32>, query_tile: Value<'k, u32>) -> Self {
        Self { key_tile, key_row, query_tile }
    }

    /// Returns the tile of keys.
    pub(super) fn key_tile(&self) -> Value<'k, u32> {
        self.key_tile
    }

    /// Returns the key inside of its tile.
    pub(super) fn key_row(&self) -> Value<'k, u32> {
        self.key_row
    }

    /// Returns the tile of query rows.
    pub(super) fn query_tile(&self) -> Value<'k, u32> {
        self.query_tile
    }
}

/// Formulas of FlashAttention-4.
#[derive(Copy, Clone, Debug)]
pub(super) struct FlashAttention {
    /// Query heads that share one row axis.
    pack_factor: u32,

    /// Extents of the tiles of the schedule.
    tiles: Tiles,
}

impl FlashAttention {
    /// Creates the formulas for the schedule of a workload.
    pub(super) fn new(workload: &Workload) -> Self {
        Self { pack_factor: workload.pack_factor(), tiles: workload.tiles() }
    }
}

impl BackwardFormulas for FlashAttention {
    fn first_visible_row<'k>(&self, position: ScorePosition<'k>) -> Value<'k, i32> {
        let key = position.key_tile * self.tiles.backward_keys() + position.key_row;
        (key * self.pack_factor - position.query_tile * self.tiles.backward_rows()).reinterpret()
    }

    fn probability<'k>(&self, scores: Value<'k, Pair<f32>>, normalizers: Value<'k, Pair<f32>>) -> Value<'k, Pair<f32>> {
        let [first, second] = scores.mul_add(Pair::new(LOG2_E, LOG2_E), -normalizers).unpack();
        first.exp2(Subnormals::Flush).pair(second.exp2(Subnormals::Flush))
    }

    fn score_cotangent<'k>(
        &self,
        probabilities: Value<'k, Pair<f32>>,
        products: Value<'k, Pair<f32>>,
        row_sums: Value<'k, Pair<f32>>,
    ) -> Value<'k, Pair<f32>> {
        let centered = products.sub_rounded(row_sums, Rounding::NearestEven);
        probabilities.mul_rounded(centered, Rounding::NearestEven)
    }
}

/// Matrix that a product reads.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    /// Queries, with one row for each packed query row.
    Query,

    /// Keys.
    Key,

    /// Values.
    Value,

    /// Cotangent of the output, with one row for each packed query row.
    OutputCotangent,

    /// Probabilities in `BF16`, with one row for each key and one column for each packed query row.
    Probability,

    /// Cotangents of the scores in `BF16` with the axes of the probabilities.
    ScoreCotangent,
}

impl Operand {
    /// Returns the two dimensions of the matrix.
    pub(super) const fn dimensions(self) -> [Dimension; 2] {
        match self {
            Self::Query | Self::OutputCotangent => [Dimension::Queries, Dimension::Channels],
            Self::Key | Self::Value => [Dimension::Keys, Dimension::Channels],
            Self::Probability | Self::ScoreCotangent => [Dimension::Keys, Dimension::Queries],
        }
    }

    /// Returns the dimension that remains after a product has summed over `contracted`.
    fn remaining(self, contracted: Dimension) -> Dimension {
        let [first, second] = self.dimensions();
        if first == contracted { second } else { first }
    }
}

/// Dimension of a matrix in one visit.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Dimension {
    /// Channels of a head.
    Channels,

    /// Keys of the cluster.
    Keys,

    /// Packed query rows of the visited tile.
    Queries,
}

impl Dimension {
    /// Returns the extent in the products of the cluster.
    pub(super) const fn extent(self) -> u32 {
        match self {
            Self::Channels => CHANNELS,
            Self::Keys => CLUSTER_KEYS,
            Self::Queries => TILE_ROWS,
        }
    }
}

/// Matrix product of a visit.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Product {
    /// Scores of all keys and query rows.
    Score,

    /// Cotangent of the probabilities before the row sums are subtracted.
    ProbabilityCotangent,

    /// Contribution of the visit to the value cotangent.
    ValueCotangent,

    /// Contribution of the visit to the key cotangent.
    KeyCotangent,

    /// Contribution of the keys of the cluster to the query cotangent.
    QueryCotangent,
}

impl Product {
    /// All products.
    pub(super) const ALL: [Self; 5] =
        [Self::Score, Self::ProbabilityCotangent, Self::ValueCotangent, Self::KeyCotangent, Self::QueryCotangent];

    /// Returns the left-hand and right-hand side inputs and the dimension that both sum over.
    pub(super) const fn operands(self) -> (Operand, Operand, Dimension) {
        match self {
            Self::Score => (Operand::Key, Operand::Query, Dimension::Channels),
            Self::ProbabilityCotangent => (Operand::Value, Operand::OutputCotangent, Dimension::Channels),
            Self::ValueCotangent => (Operand::Probability, Operand::OutputCotangent, Dimension::Queries),
            Self::KeyCotangent => (Operand::ScoreCotangent, Operand::Query, Dimension::Queries),
            Self::QueryCotangent => (Operand::ScoreCotangent, Operand::Key, Dimension::Keys),
        }
    }

    /// Returns whether the result accumulates over the visits of a cluster.
    pub(super) const fn accumulates(self) -> bool {
        matches!(self, Self::ValueCotangent | Self::KeyCotangent)
    }

    /// Returns the shape of the result over both blocks.
    fn shape(self) -> MatrixProduct {
        let (left, right, contracted) = self.operands();
        let [rows, columns] = [left, right].map(|operand| operand.remaining(contracted).extent());
        MatrixProduct::new(TensorCoreGroup::BlockPair, rows, columns)
    }
}

/// Returns how many tiles of query rows the keys of one cluster or block span. Only the visits of these tiles contain
/// both visible and hidden keys. They are the first ones on B200 and the last ones on DGX Spark.
pub(super) fn masked_visits(workload: &Workload) -> u32 {
    let tiles = workload.tiles();
    tiles.backward_keys() * workload.pack_factor() / tiles.backward_rows()
}

/// Returns the tile of query rows of a visit on B200. [`backward_registers`](super::backward_registers) has another
/// order. With a causal mask, the first one starts at the token of the first key of the cluster, because earlier query
/// rows attend to none of its keys. Otherwise it is the first tile of the sequence.
pub(super) fn query_tile<I: Coordinate>(workload: &Workload, cluster: I, visit: I) -> I {
    match workload.mask() {
        Mask::Causal => cluster * masked_visits(workload) + visit,
        Mask::Lengths { .. } => visit,
    }
}

/// Returns the number of visits of a cluster of a sequence with `length` tokens. It is at least two, because the
/// schedule starts the second visit before it finishes the first one.
pub(super) fn sequence_visits<I: Coordinate>(workload: &Workload, length: I) -> I {
    ((length * workload.pack_factor() + (TILE_ROWS - 1)) / TILE_ROWS).maximum(2)
}

/// Returns the number of visits of a cluster with a causal mask, which is at least two.
pub(super) fn visits<I: Coordinate>(workload: &Workload, cluster: I) -> I
where
    u32: Sub<I, Output = I>,
{
    (workload.tokens() / workload.tiles().backward_keys() - cluster) * masked_visits(workload)
}

/// Returns the first key of a block.
pub(super) fn key_token<I: Coordinate>(cluster: I, rank: I) -> I {
    cluster * CLUSTER_KEYS + rank * TILE_ROWS
}

/// Returns the key/value head of a row head.
pub(super) fn key_value_head<I: Coordinate>(workload: &Workload, row_head: I) -> I {
    row_head / (workload.row_heads() / workload.key_value_heads())
}

/// Returns the token of the first query row for which a block computes the query cotangent. Rank zero gives the start
/// of the tile.
pub(super) fn query_token<I: Coordinate>(workload: &Workload, query_tile: I, rank: I) -> I {
    let rows = workload.tiles().backward_rows();
    query_tile * (rows / workload.pack_factor()) + rank * (rows / 2 / workload.pack_factor())
}

/// Returns the first row of a tile of query rows in the normalizers and row sums.
pub(super) fn statistics_row<I: Coordinate>(workload: &Workload, row_head: I, query_tile: I) -> I {
    row_head * workload.rows() + query_tile * workload.tiles().backward_rows()
}

/// Returns the tile of the query accumulator that a tile of query rows adds to. Both have the same number of rows.
pub(super) fn query_accumulator_tile<I: Coordinate>(workload: &Workload, row_head: I, query_tile: I) -> I {
    row_head * (workload.rows() / workload.tiles().backward_rows()) + query_tile
}

/// Returns the tile of the key and value accumulators that a block adds to.
pub(super) fn key_accumulator_tile<I: Coordinate>(workload: &Workload, cluster: I, row_head: I, rank: I) -> I {
    key_value_head(workload, row_head) * (workload.tokens() / TILE_ROWS) + key_token(cluster, rank) / TILE_ROWS
}

/// Task of a group of warps.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Role {
    /// Adds the query cotangent of each visit to its accumulator.
    Reduce,

    /// Computes probabilities and score cotangents for 32 of each 64 query rows, and finally adds the key and value
    /// cotangents to their accumulators.
    Compute {
        /// Position of the 32 rows.
        group: u32,
    },

    /// Issues all matrix products of the cluster and owns the tensor memory.
    Matrix,

    /// Copies operands to shared memory.
    Load,

    /// Forwards the completion of each exchange to the first block.
    Relay,

    /// Fills the last warpgroup, which has to request its registers as a whole.
    Idle,
}

/// Transaction barriers of a buffer that every visit fills again.
#[derive(Copy, Clone, Debug)]
struct Handoff<'k> {
    /// Completes when consumers can read the contents.
    full: TransactionBarrier<'k>,

    /// Completes when the producer can overwrite the contents.
    empty: TransactionBarrier<'k>,
}

impl<'k> Handoff<'k> {
    /// Declares both barriers with the number of arrivals that complete them.
    fn new(k: KernelBuilder<'k>, full: u32, empty: u32) -> Self {
        let empty = k.transaction_barrier(empty);
        Self { full: k.transaction_barrier(full).with_release(empty), empty }
    }
}

/// Transaction barriers of the kernel. Each block has its own set, and roles of either block can arrive at both.
#[derive(Copy, Clone, Debug)]
struct Signals<'k> {
    /// Queries by channel. Their first generation also covers the keys.
    queries: Handoff<'k>,

    /// Queries by row.
    query_rows: Handoff<'k>,

    /// Both arrangements of the output cotangents. Their first generation also covers the values.
    output_cotangents: Handoff<'k>,

    /// Normalizers of the rows.
    normalizers: Handoff<'k>,

    /// Row sums.
    row_sums: Handoff<'k>,

    /// Keys by row, which each cluster loads once.
    key_rows: TransactionBarrier<'k>,

    /// Scores in tensor memory, which the probabilities replace.
    scores: Handoff<'k>,

    /// Cotangents of the probabilities in tensor memory, which the score cotangents replace.
    probability_cotangents: Handoff<'k>,

    /// Score cotangents in shared memory.
    score_cotangents: Handoff<'k>,

    /// Query cotangent of a visit in tensor memory.
    query_cotangent: Handoff<'k>,

    /// Arrival of the score cotangents of the other block.
    exchange: TransactionBarrier<'k>,

    /// Arrival of the score cotangents in both blocks.
    exchanges: TransactionBarrier<'k>,

    /// Complete value cotangent in tensor memory.
    value_cotangent: TransactionBarrier<'k>,

    /// Complete key cotangent in tensor memory.
    key_cotangent: TransactionBarrier<'k>,

    /// End of all accesses of the other block to tensor memory.
    departure: TransactionBarrier<'k>,
}

impl<'k> Signals<'k> {
    /// Declares all barriers. A product or an elected thread arrives once, and otherwise each warp of a role in one or
    /// in both blocks arrives once.
    fn new(k: KernelBuilder<'k>) -> Self {
        let (reduce_warps, compute_warps, blocks) = (4, 8, 2);
        Self {
            queries: Handoff::new(k, 1, 1),
            query_rows: Handoff::new(k, 1, 1),
            output_cotangents: Handoff::new(k, 1, 1),
            normalizers: Handoff::new(k, 1, compute_warps),
            row_sums: Handoff::new(k, 1, compute_warps),
            key_rows: k.transaction_barrier(1),
            scores: Handoff::new(k, 1, blocks * compute_warps),
            probability_cotangents: Handoff::new(k, 1, blocks * compute_warps),
            score_cotangents: Handoff::new(k, blocks * compute_warps, 1),
            query_cotangent: Handoff::new(k, 1, blocks * reduce_warps),
            exchange: k.transaction_barrier(1).assume_ordered(),
            exchanges: k.transaction_barrier(blocks).assume_ordered(),
            value_cotangent: k.transaction_barrier(1),
            key_cotangent: k.transaction_barrier(1),
            departure: k.transaction_barrier(32),
        }
    }
}

/// Buffers in shared memory. Matrices by channel hold the channels of a row next to each other in two panels of 64
/// channels. Matrices by row serve products that sum over the rows, and each block holds 64 of the channels or query
/// rows.
#[derive(Copy, Clone, Debug)]
struct Buffers<'k> {
    /// 64 query rows by channel.
    queries: Pointer<'k, Shared, BF16>,

    /// 128 keys by channel. The key cotangent passes through this buffer at the end.
    keys: Pointer<'k, Shared, BF16>,

    /// 128 values by channel. The value cotangent passes through this buffer at the end.
    values: Pointer<'k, Shared, BF16>,

    /// 128 rows of output cotangents by row.
    output_cotangent_rows: Pointer<'k, Shared, BF16>,

    /// 128 query rows by row.
    query_rows: Pointer<'k, Shared, BF16>,

    /// 64 rows of output cotangents by channel.
    output_cotangents: Pointer<'k, Shared, BF16>,

    /// Score cotangents of the own keys for the query rows of the other block.
    outgoing_score_cotangents: Pointer<'k, Shared, BF16>,

    /// 256 keys by row.
    key_rows: Pointer<'k, Shared, BF16>,

    /// Score cotangents of all 256 keys for the own query rows. The first half contains the keys of the first block.
    score_cotangents: Pointer<'k, Shared, BF16>,

    /// Normalizers of 128 query rows.
    normalizers: Pointer<'k, Shared, f32>,

    /// Row sums of 128 query rows.
    row_sums: Pointer<'k, Shared, f32>,

    /// Slots through which the query cotangent leaves the block.
    query_cotangent: Pointer<'k, Shared, f32>,
}

impl<'k> Buffers<'k> {
    /// Reserves all buffers.
    fn new(k: KernelBuilder<'k>) -> Self {
        let panels = |count: u32| k.shared::<BF16>(count * PANEL_VALUES, 1024);
        Self {
            queries: panels(2),
            keys: panels(4),
            values: panels(4),
            output_cotangent_rows: panels(2),
            query_rows: panels(2),
            output_cotangents: panels(2),
            outgoing_score_cotangents: panels(2),
            key_rows: panels(4),
            score_cotangents: panels(4),
            normalizers: k.shared(TILE_ROWS, 16),
            row_sums: k.shared(TILE_ROWS, 16),
            query_cotangent: k.shared(REDUCTION_SLOTS * SLOT_VALUES, 16),
        }
    }

    /// Returns an input of a product. `tile` counts the 128 values of the summed dimension that the product covers at
    /// once.
    fn operand(&self, operand: Operand, contracted: Dimension, tile: Value<'k, u32>) -> SharedMatrix<'k, BF16> {
        let buffer = match (operand, contracted) {
            (Operand::Query, Dimension::Channels) => self.queries,
            (Operand::Query, _) => self.query_rows,
            (Operand::Key, Dimension::Channels) => self.keys,
            (Operand::Key, _) => self.key_rows,
            (Operand::Value, _) => self.values,
            (Operand::OutputCotangent, Dimension::Channels) => self.output_cotangents,
            (Operand::OutputCotangent, _) => self.output_cotangent_rows,
            (Operand::ScoreCotangent, _) => self.score_cotangents,
            (Operand::Probability, _) => unreachable!("the probabilities reside in tensor memory"),
        };

        let buffer = buffer.offset(tile * (2 * PANEL_VALUES));
        SharedMatrix::new(buffer, panel_layout(operand, contracted))
    }
}

/// Matrices in tensor memory. Each block holds the 128 rows that belong to its keys, or half of the query rows in case
/// of the query cotangent.
#[derive(Copy, Clone, Debug)]
struct Tensors<'k> {
    /// Allocation of all columns.
    memory: TensorMemory<'k>,

    /// Scores of a visit.
    scores: TensorColumns<'k, f32>,

    /// Probabilities of a visit, which replace the first half of the scores.
    probabilities: TensorColumns<'k, Pair<BF16>>,

    /// Query cotangent of a visit, which replaces the second half of the scores.
    query_cotangent: TensorColumns<'k, f32>,

    /// Value cotangent of the visits so far.
    value_cotangent: TensorColumns<'k, f32>,

    /// Cotangents of the probabilities of a visit.
    probability_cotangents: TensorColumns<'k, f32>,

    /// Score cotangents of a visit, which replace the first half of the cotangents of the probabilities.
    score_cotangents: TensorColumns<'k, Pair<BF16>>,

    /// Key cotangent of the visits so far.
    key_cotangent: TensorColumns<'k, f32>,
}

impl<'k> Tensors<'k> {
    /// Assigns the columns.
    fn new(k: KernelBuilder<'k>) -> Self {
        let memory = k.tensor_memory(TensorCoreGroup::BlockPair);
        let scores = memory.columns(0..128);
        let probability_cotangents = memory.columns(256..384);
        Self {
            memory,
            scores,
            probabilities: scores.reuse(0..64),
            query_cotangent: scores.reuse(64..128),
            value_cotangent: memory.columns(128..256),
            probability_cotangents,
            score_cotangents: probability_cotangents.reuse(0..64),
            key_cotangent: memory.columns(384..512),
        }
    }

    /// Returns the columns of the result of a product.
    fn result(&self, product: Product) -> TensorColumns<'k, f32> {
        match product {
            Product::Score => self.scores,
            Product::ProbabilityCotangent => self.probability_cotangents,
            Product::ValueCotangent => self.value_cotangent,
            Product::KeyCotangent => self.key_cotangent,
            Product::QueryCotangent => self.query_cotangent,
        }
    }
}

/// Launch parameters. An operand with two arrangements in shared memory has two tensor maps, because a map contains
/// the shape of the tiles.
#[derive(Copy, Clone, Debug)]
struct Parameters {
    /// Queries in tiles of 64 rows.
    queries: TensorMapParameter,

    /// Queries in tiles of 128 rows.
    query_rows: TensorMapParameter,

    /// Keys in tiles of 128 tokens.
    keys: TensorMapParameter,

    /// Keys in tiles of 256 tokens.
    key_rows: TensorMapParameter,

    /// Values in tiles of 128 tokens.
    values: TensorMapParameter,

    /// Output cotangents in tiles of 64 rows.
    output_cotangents: TensorMapParameter,

    /// Output cotangents in tiles of 128 rows.
    output_cotangent_rows: TensorMapParameter,

    /// Normalizers in base two.
    normalizers: PointerParameter<f32>,

    /// Row sums.
    row_sums: PointerParameter<f32>,

    /// Accumulator of the query cotangent.
    query_accumulator: PointerParameter<f32>,

    /// Accumulator of the key cotangent.
    key_accumulator: PointerParameter<f32>,

    /// Accumulator of the value cotangent.
    value_accumulator: PointerParameter<f32>,
}

impl Parameters {
    /// Declares the parameters in the order of [`arguments`].
    fn new(signature: &mut KernelSignature) -> Self {
        Self {
            queries: signature.tensor_map("queries"),
            query_rows: signature.tensor_map("query_rows"),
            keys: signature.tensor_map("keys"),
            key_rows: signature.tensor_map("key_rows"),
            values: signature.tensor_map("values"),
            output_cotangents: signature.tensor_map("output_cotangents"),
            output_cotangent_rows: signature.tensor_map("output_cotangent_rows"),
            normalizers: signature.pointer("normalizers", 16),
            row_sums: signature.pointer("row_sums", 16),
            query_accumulator: signature.pointer("query_accumulator", 16),
            key_accumulator: signature.pointer("key_accumulator", 16),
            value_accumulator: signature.pointer("value_accumulator", 16),
        }
    }

    /// Returns all tensor maps.
    fn tensor_maps(&self) -> [TensorMapParameter; 7] {
        let Self { queries, query_rows, keys, key_rows, values, output_cotangents, output_cotangent_rows, .. } = *self;
        [queries, query_rows, keys, key_rows, values, output_cotangents, output_cotangent_rows]
    }
}

/// Everything that the roles of a block share. Each function records the program of one role or a part of it.
struct Schedule<'k, 'w, F> {
    /// Builder of the kernel.
    k: KernelBuilder<'k>,

    /// Shapes of the problem.
    workload: &'w Workload,

    /// Elementwise expressions.
    formulas: &'w F,

    /// Launch parameters.
    parameters: Parameters,

    /// First coordinate of the cluster, which selects its keys.
    cluster: Value<'k, u32>,

    /// Second coordinate of the cluster.
    row_head: Value<'k, u32>,

    /// Position of the block in its cluster.
    rank: Value<'k, u32>,

    /// Number of tokens of the sequence, or [`None`] for a causal mask.
    length: Option<Value<'k, u32>>,

    /// Number of tiles of query rows that the cluster visits.
    visits: Value<'k, u32>,

    /// Transaction barriers.
    signals: Signals<'k>,

    /// Shared memory.
    buffers: Buffers<'k>,

    /// Tensor memory.
    tensors: Tensors<'k>,

    /// Barrier of all warps that access tensor memory.
    tensor_users: NamedBarrier<'k>,

    /// Barrier of both groups of compute warps.
    compute: NamedBarrier<'k>,

    /// Barrier of the reduce warps.
    reduce: NamedBarrier<'k>,
}

impl<'k, F: BackwardFormulas> Schedule<'k, '_, F> {
    /// Records the load role for its elected thread. It stays one visit ahead of the products. The queries by row lag
    /// one visit behind the other operands because the key cotangent of a visit follows the scores of the next one.
    fn load(&self) {
        let Self { k, parameters, signals, buffers, .. } = *self;
        let tile = query_tile(self.workload, self.cluster, k.value(0));
        let cursors = self.load_visit(tile, [Cursor::released(k); 4], true);
        k.when(self.rank.equal(0), || signals.key_rows.arrive_expecting(KEY_BYTES));
        let (channel, token) = (self.rank * 64, key_token(self.cluster, k.value(0)));
        let barrier = signals.key_rows.in_cluster_block(0u32);
        self.load_key_panel(parameters.key_rows, CLUSTER_KEYS, channel, token, buffers.key_rows, barrier);

        let load_query_rows = |visit, cursor| {
            let tile = query_tile(self.workload, self.cluster, visit);
            self.refill(signals.query_rows, cursor, QUERY_BYTES, |barrier| {
                self.load_rows(parameters.query_rows, tile, buffers.query_rows, barrier);
            })
        };

        let initial = (k.value(1u32), Cursor::released(k), cursors);
        let (_, query_rows, cursors) = k.repeat(initial, |iteration, (visit, query_rows, cursors)| {
            let query_rows = load_query_rows(visit - 1, query_rows);
            let tile = query_tile(self.workload, self.cluster, visit);
            let cursors = self.load_visit(tile, cursors, false);

            let next = (visit + 1, query_rows, cursors);
            iteration.exit_when(next.0.equal(self.visits), next);
            next
        });

        let query_rows = load_query_rows(self.visits - 1, query_rows);

        // No copy follows, but the products of the first block still arrive at these barriers in the shared memory of
        // the second one, which has to exist until then.
        let [queries, _, output_cotangents, _] = cursors;
        let _ = signals.queries.empty.wait(queries);
        let _ = signals.query_rows.empty.wait(query_rows);
        let _ = signals.output_cotangents.empty.wait(output_cotangents);
    }

    /// Loads the operands of the scores and of the probability cotangents for one visit. The first visit also loads
    /// the keys and values. The cursors belong to the queries, normalizers, output cotangents and row sums.
    fn load_visit(&self, tile: Value<'k, u32>, cursors: [Cursor<'k>; 4], is_first: bool) -> [Cursor<'k>; 4] {
        let Self { parameters, signals, buffers, .. } = *self;
        let [queries, normalizers, output_cotangents, row_sums] = cursors;
        let key_bytes = if is_first { KEY_BYTES } else { 0 };

        let queries = self.refill(signals.queries, queries, key_bytes + QUERY_BYTES, |barrier| {
            if is_first {
                self.load_keys(parameters.keys, buffers.keys, barrier);
            }

            self.load_channels(parameters.queries, tile, buffers.queries, barrier);
        });

        let source = parameters.normalizers;
        let normalizers = self.refill_statistics(signals.normalizers, normalizers, source, tile, buffers.normalizers);

        // Both arrangements of the output cotangents share one generation.
        let bytes = key_bytes + 2 * QUERY_BYTES;
        let output_cotangents = self.refill(signals.output_cotangents, output_cotangents, bytes, |barrier| {
            if is_first {
                self.load_keys(parameters.values, buffers.values, barrier);
            }

            self.load_rows(parameters.output_cotangent_rows, tile, buffers.output_cotangent_rows, barrier);
            self.load_channels(parameters.output_cotangents, tile, buffers.output_cotangents, barrier);
        });

        let row_sums = self.refill_statistics(signals.row_sums, row_sums, parameters.row_sums, tile, buffers.row_sums);
        [queries, normalizers, output_cotangents, row_sums]
    }

    /// Waits until a buffer is free and then starts the copies that fill it in both blocks. Products read both blocks,
    /// so all bytes arrive at the barrier of the first block, which alone expects them.
    fn refill(
        &self,
        handoff: Handoff<'k>,
        cursor: Cursor<'k>,
        bytes: u32,
        copies: impl FnOnce(TransactionBarrier<'k>),
    ) -> Cursor<'k> {
        let next = handoff.empty.wait(cursor);
        self.k.when(self.rank.equal(0), || handoff.full.arrive_expecting(bytes));
        copies(handoff.full.in_cluster_block(0u32));
        next
    }

    /// Waits until a buffer is free and then copies one value for each row of a tile into it. Every block reads its own
    /// copy.
    fn refill_statistics(
        &self,
        handoff: Handoff<'k>,
        cursor: Cursor<'k>,
        source: PointerParameter<f32>,
        tile: Value<'k, u32>,
        buffer: Pointer<'k, Shared, f32>,
    ) -> Cursor<'k> {
        let next = handoff.empty.wait(cursor);
        let row = statistics_row(self.workload, self.row_head, tile);
        let source = self.k.parameter(source).offset(row);
        handoff.full.arrive_expecting(TILE_ROWS * 4);
        buffer.load_bulk(source, TILE_ROWS, handoff.full);
        next
    }

    /// Copies all channels of the keys or values of the block.
    fn load_keys(&self, map: TensorMapParameter, buffer: Pointer<'k, Shared, BF16>, barrier: TransactionBarrier<'k>) {
        let token = key_token(self.cluster, self.rank);
        for panel in 0..2 {
            let target = buffer.offset(panel * 2 * PANEL_VALUES);
            self.load_key_panel(map, TILE_ROWS, self.k.value(panel * 64), token, target, barrier);
        }
    }

    /// Copies all channels of the 64 query rows of the block.
    fn load_channels(
        &self,
        map: TensorMapParameter,
        tile: Value<'k, u32>,
        buffer: Pointer<'k, Shared, BF16>,
        barrier: TransactionBarrier<'k>,
    ) {
        let token = query_token(self.workload, tile, self.rank);
        for panel in 0..2 {
            let target = buffer.offset(panel * PANEL_VALUES);
            self.load_query_panel(map, BLOCK_QUERIES, self.k.value(panel * 64), token, target, barrier);
        }
    }

    /// Copies 64 channels of all 128 query rows, so that each block holds half of the channels.
    fn load_rows(
        &self,
        map: TensorMapParameter,
        tile: Value<'k, u32>,
        buffer: Pointer<'k, Shared, BF16>,
        barrier: TransactionBarrier<'k>,
    ) {
        let token = query_token(self.workload, tile, self.k.value(0));
        self.load_query_panel(map, TILE_ROWS, self.rank * 64, token, buffer, barrier);
    }

    /// Copies 64 channels of `rows` packed query rows.
    fn load_query_panel(
        &self,
        map: TensorMapParameter,
        rows: u32,
        channel: Value<'k, u32>,
        token: Value<'k, u32>,
        buffer: Pointer<'k, Shared, BF16>,
        barrier: TransactionBarrier<'k>,
    ) {
        let (map, zero) = (self.k.parameter(map), self.k.value(0u32));
        let [sequence, row_head] = self.workload.split_head(self.k, self.row_head, self.workload.row_heads());
        match self.workload.pack_factor() {
            1 => {
                let tiles = map.tiles([64, rows, 1, 1]);
                tiles.load([channel, token, row_head, sequence], buffer, barrier);
            }
            packed => {
                let tiles = map.tiles([64, packed, rows / packed, 1, 1]);
                tiles.load([channel, zero, token, row_head, sequence], buffer, barrier);
            }
        }
    }

    /// Copies 64 channels of `rows` keys or values.
    fn load_key_panel(
        &self,
        map: TensorMapParameter,
        rows: u32,
        channel: Value<'k, u32>,
        token: Value<'k, u32>,
        buffer: Pointer<'k, Shared, BF16>,
        barrier: TransactionBarrier<'k>,
    ) {
        // TODO(eaplatanios): Accept NaN and infinity in the padding. This needs zeros in its place behind the copies
        //  here and in `load_query_panel`, and in the row sums of `preprocess`.
        let head = key_value_head(self.workload, self.row_head);
        let [sequence, head] = self.workload.split_head(self.k, head, self.workload.key_value_heads());
        let tiles = self.k.parameter(map).tiles([64, rows, 1, 1]);
        tiles.load([channel, token, head, sequence], buffer, barrier);
    }

    /// Records the matrix role. Both blocks own tensor memory, while only the first one issues products.
    fn matrix(&self) {
        let Self { k, signals, tensors, .. } = *self;
        tensors.memory.allocate();
        self.tensor_users.join();
        k.when(k.elect() & self.rank.equal(0), || self.issue_products());

        tensors.memory.relinquish_permit();
        self.tensor_users.join();

        // The products also access the memory of the other block, so both have to be done before either releases it.
        // This arrival also passes on that the other warps are done. The verifier asks for no fence, because this role
        // loads and stores nothing itself. Those warps have a fence in front of `tensor_users`.
        signals.departure.in_cluster_block(self.rank ^ 1).arrive();
        let _ = signals.departure.wait(Cursor::new(k));
        tensors.memory.release();
    }

    /// Issues the products of all visits from one thread. The scores of the next visit start before the cotangents of
    /// the current one, so the compute warps rarely wait for the tensor cores.
    fn issue_products(&self) {
        let Self { k, signals, .. } = *self;
        let (first, later) = (k.predicate(true), k.predicate(false));

        // All barriers take one turn in each visit, so two cursors serve all of them. `ahead` belongs to the barriers
        // whose generation of the first visit is over when the loop starts, and `current` to the others.
        let (current, ahead) = (Cursor::new(k), Cursor::released(k));

        // The first visit has no earlier cotangents to interleave.
        self.wait([(signals.queries.full, current), (signals.scores.empty, ahead)]);
        self.multiply(Product::Score, first);
        self.complete([signals.scores.full, signals.queries.empty]);

        self.wait([(signals.output_cotangents.full, current), (signals.probability_cotangents.empty, ahead)]);
        self.multiply(Product::ProbabilityCotangent, first);
        self.complete([signals.probability_cotangents.full]);

        // The compute warps have replaced the scores with the probabilities.
        self.wait([(signals.scores.empty, current)]);
        self.multiply(Product::ValueCotangent, first);
        self.complete([signals.output_cotangents.empty]);
        self.wait([(signals.key_rows, current)]);

        // Iteration `visit` finishes that visit and starts the next one.
        let (_, [current, ahead]) = k.repeat((k.value(0u32), [current, ahead]), |iteration, (visit, cursors)| {
            let [current, ahead] = cursors;

            // The scores replace the query cotangent of an earlier visit, which the reduce warps have to load first.
            self.wait([(signals.queries.full, ahead), (signals.query_cotangent.empty, ahead)]);
            self.multiply(Product::Score, later);
            self.complete([signals.scores.full, signals.queries.empty]);

            self.wait([(signals.query_rows.full, current), (signals.probability_cotangents.empty, current)]);
            self.multiply(Product::KeyCotangent, visit.equal(0));
            self.complete([signals.query_rows.empty]);

            self.wait([(signals.output_cotangents.full, ahead)]);
            self.multiply(Product::ProbabilityCotangent, later);
            self.complete([signals.probability_cotangents.full]);

            // The compute warps announce the score cotangents only after they have read the scores of the next visit,
            // whose second half the query cotangent replaces. The products also read those of the other block.
            self.wait([(signals.score_cotangents.full, current), (signals.exchanges, current)]);
            self.multiply(Product::QueryCotangent, later);
            self.complete([signals.query_cotangent.full, signals.score_cotangents.empty]);

            self.wait([(signals.scores.empty, ahead)]);
            self.multiply(Product::ValueCotangent, later);
            self.complete([signals.output_cotangents.empty]);

            let next = (visit + 1, [current.next(), ahead.next()]);
            iteration.exit_when(next.0.equal(self.visits - 1), next);
            next
        });

        // The last visit has no successor, so the totals leave as soon as they are complete.
        self.complete([signals.value_cotangent]);

        self.wait([(signals.query_rows.full, current), (signals.probability_cotangents.empty, current)]);
        self.multiply(Product::KeyCotangent, later);
        self.complete([signals.query_rows.empty, signals.key_cotangent]);

        self.wait([
            (signals.score_cotangents.full, current),
            (signals.exchanges, current),
            (signals.query_cotangent.empty, ahead),
        ]);
        self.multiply(Product::QueryCotangent, later);

        // Nobody waits for the last release of the score cotangents, but the verifier asks for one in each visit.
        // The second block still exists when it arrives, because the same products complete the query cotangent, which
        // that block has yet to store. This relies on time, and PTX does not guarantee it.
        self.complete([signals.query_cotangent.full, signals.score_cotangents.empty]);
    }

    /// Waits for one generation of each barrier. The caller advances the cursors once per visit.
    #[track_caller]
    fn wait<const N: usize>(&self, barriers: [(TransactionBarrier<'k>, Cursor<'k>); N]) {
        for (barrier, cursor) in barriers {
            let _ = barrier.wait(cursor);
        }
    }

    /// Issues a product. In the first visit it replaces the previous result. Later visits only do so if the product
    /// does not accumulate.
    fn multiply(&self, product: Product, is_first_visit: Predicate<'k>) {
        let k = self.k;

        // The products depend on the waits before this call.
        k.tensor_fence(TensorFence::AfterSynchronization);

        let keep = if product.accumulates() { !is_first_visit } else { k.predicate(false) };
        let (_, _, contracted) = product.operands();
        let tiles = contracted.extent() / TILE_ROWS;
        if tiles == 1 {
            self.multiply_tile(product, k.value(0), keep);
            return;
        }

        // The query cotangent sums over the keys of both blocks. The descriptors of all its steps together do not fit
        // into the registers from which tensor cores read them.
        k.repeat(k.value(0u32), |iteration, tile| {
            self.multiply_tile(product, tile, keep | tile.not_equal(0));
            let next = tile + 1;
            iteration.exit_when(next.equal(tiles), next);
            next
        });
    }

    /// Issues the steps of a product for 128 values of the summed dimension. `keep` tells whether the first step adds
    /// to the previous result.
    fn multiply_tile(&self, product: Product, tile: Value<'k, u32>, keep: Predicate<'k>) {
        let (left, right, contracted) = product.operands();
        let (shape, result) = (product.shape(), self.tensors.result(product));
        let steps = panel_layout(right, contracted).steps();
        let right = self.buffers.operand(right, contracted, tile);

        for step in 0..steps {
            let left = self.left_operand(left, contracted, tile, step);
            shape.issue(result, left, right.step(step), if step == 0 { keep } else { self.k.predicate(true) });
        }
    }

    /// Returns one step of a left-hand side input. The compute warps leave the probabilities and score cotangents in
    /// tensor memory, and only the product over the keys needs a copy in shared memory.
    fn left_operand(
        &self,
        operand: Operand,
        contracted: Dimension,
        tile: Value<'k, u32>,
        step: u32,
    ) -> LeftMatrix<'k, BF16> {
        match (operand, contracted) {
            (Operand::Probability, _) => self.tensors.probabilities.step(step).into(),
            (Operand::ScoreCotangent, Dimension::Queries) => self.tensors.score_cotangents.step(step).into(),
            _ => self.buffers.operand(operand, contracted, tile).step(step).into(),
        }
    }

    /// Arrives at barriers of both blocks once all products so far are complete.
    fn complete<const N: usize>(&self, barriers: [TransactionBarrier<'k>; N]) {
        for barrier in barriers {
            self.tensors.memory.commit_to_blocks(barrier, BOTH_BLOCKS);
        }
    }

    /// Records the role of one group of compute warps. Each thread owns one key and, in both halves of a tile, 32 query
    /// rows.
    fn compute(&self, group: u32) {
        let Self { k, parameters, signals, buffers, tensors, .. } = *self;
        let leader = k.elect();
        let key = k.special(SpecialRegister::ThreadIndex) % TILE_ROWS;
        let is_padding =
            self.length.map(|length| (key_token(self.cluster, self.rank) + key).greater_than_or_equal(length));
        self.tensor_users.join();

        // Only the first block issues products, so these arrivals cross to it.
        let scores_read = signals.scores.empty.in_cluster_block(0u32);
        let probability_cotangents_read = signals.probability_cotangents.empty.in_cluster_block(0u32);

        // The second block tells the first one about score cotangents in its own shared memory. The PTX memory model
        // asks for a release fence at cluster scope before such an arrival, but like FlashAttention-4 the kernel has
        // none. The stores and the products that read them belong to the same block, and a proxy fence and a join come
        // before the arrival. A test on B200 GPUs with ordinary reads never saw an old value in this case, while the
        // fence makes the kernel at least a third slower.
        let score_cotangents_ready = signals.score_cotangents.full.in_cluster_block(0u32);

        // Each block computes the query cotangent for one half of the rows. It keeps that half of the score cotangents
        // and sends the other half. The addresses are the same in all visits, so the loop only stores. A decision in
        // each visit would copy a half between registers and compute the addresses again.
        let destinations = [0, 1].map(|half| {
            let kept = buffers.score_cotangents.offset(half * 2 * PANEL_VALUES);
            let matrix = k.when_else(self.rank.equal(half), || kept, || buffers.outgoing_score_cotangents);
            let matrix = matrix.assume_aligned(16).cast::<Pair<BF16>>();
            from_fn::<_, 4, _>(|index| matrix.offset(chunk_position(key, group * 4 + index as u32) * 4))
        });

        let cursors = [Cursor::new(k), Cursor::new(k), Cursor::new(k), Cursor::new(k), Cursor::released(k)];
        k.repeat((k.value(0u32), cursors), |iteration, (visit, cursors)| {
            let [normalizers, scores, row_sums, probability_cotangents, score_cotangents] = cursors;
            let normalizers = signals.normalizers.full.wait(normalizers);
            let scores = signals.scores.full.wait(scores);
            k.tensor_fence(TensorFence::AfterSynchronization);
            let loaded = [0, 1].map(|half| tensors.scores.load::<32>(half * 64 + group * GROUP_QUERIES));

            // The query cotangent of the previous visit replaces the second half of these scores.
            k.when(visit.not_equal(0), || {
                k.wait_for_tensor_loads();
                k.tensor_fence(TensorFence::BeforeSynchronization);
                k.warp_barrier();
                k.when(leader, || score_cotangents_ready.arrive());
            });

            // The mask is known while Rust records the kernel, so each kernel contains only one of these branches.
            let visible = match is_padding {
                None => k.when_else(
                    visit.less_than(masked_visits(self.workload)),
                    || self.hide_scores(group, key, visit, loaded),
                    || loaded,
                ),
                Some(is_padding) => self.hide_padding(is_padding, loaded),
            };

            // The products read rounded probabilities. The score cotangents need the original ones.
            let probabilities = [0, 1].map(|half| {
                let first = half * 64 + group * GROUP_QUERIES;
                let normalizers = load_statistics(buffers.normalizers.offset(first));
                let scores = &visible[half as usize];
                let probabilities = from_fn::<_, 16, _>(|pair| {
                    let scores = scores[2 * pair].pair(scores[2 * pair + 1]);
                    self.formulas.probability(scores, normalizers[pair])
                });

                // The two halves of the probabilities replace the first half of the scores, which both groups read.
                // All loads are done here, so the second half needs no barrier.
                if half == 0 {
                    k.wait_for_tensor_loads();
                    k.tensor_fence(TensorFence::BeforeSynchronization);
                    self.compute.join();
                    k.tensor_fence(TensorFence::AfterSynchronization);
                }

                tensors.probabilities.store(first / 2, round(probabilities));
                probabilities
            });

            // PTX shows a `tcgen05.fence` between this wait and the arrivals. It is missing on purpose, because it
            // makes the kernel 0.3% slower for 32,768 tokens. The order relies on the code that `ptxas` generates for
            // the wait, and tests cannot detect a mistake here.
            k.wait_for_tensor_stores();

            // The warps need not wait for each other here. Each of them arrives for itself, and both barriers open
            // only after all of these arrivals. The proxy fence orders the loads of the normalizers with the next copy
            // into their buffer.
            k.proxy_fence();
            k.warp_barrier();
            k.when(leader, || {
                scores_read.arrive_unfenced();
                signals.normalizers.empty.arrive();
            });

            let row_sums = signals.row_sums.full.wait(row_sums);
            let probability_cotangents = signals.probability_cotangents.full.wait(probability_cotangents);
            k.tensor_fence(TensorFence::AfterSynchronization);
            let mut free = score_cotangents;

            for half in [0, 1] {
                let first = half * 64 + group * GROUP_QUERIES;
                let products = tensors.probability_cotangents.load::<32>(first);
                k.wait_for_tensor_loads();
                k.tensor_fence(TensorFence::BeforeSynchronization);

                // Both halves of the score cotangents replace the first half of these products, which both groups
                // read. The compute warps never replace the second half, and the next product that does waits for the
                // arrival of every warp below. The second half therefore needs no barrier.
                if half == 0 {
                    self.compute.join();
                }

                let row_sums = load_statistics(buffers.row_sums.offset(first));
                let cotangents = round(from_fn(|pair| {
                    let products = products[2 * pair].pair(products[2 * pair + 1]);
                    let probabilities = probabilities[half as usize][pair];
                    self.formulas.score_cotangent(probabilities, products, row_sums[pair])
                }));

                if half == 0 {
                    free = signals.score_cotangents.empty.wait(score_cotangents);
                }

                k.tensor_fence(TensorFence::AfterSynchronization);
                tensors.score_cotangents.store(first / 2, cotangents);

                for (destination, vector) in destinations[half as usize].iter().zip(cotangents.as_chunks::<4>().0) {
                    destination.store_vector(*vector);
                }
            }

            k.wait_for_tensor_stores();
            k.tensor_fence(TensorFence::BeforeSynchronization);
            k.warp_barrier();
            k.when(leader, || probability_cotangents_read.arrive());

            // One thread sends what all compute warps stored. The proxy fence orders these stores with the copy and
            // with the products that read the other half.
            k.proxy_fence();
            self.compute.join();
            k.when(leader, || signals.row_sums.empty.arrive());
            if group == 0 {
                k.when(key.equal(0), || self.send_score_cotangents());
            }

            let cursors = [normalizers, scores, row_sums, probability_cotangents, free];
            let next = (visit + 1, cursors);
            iteration.exit_when(next.0.equal(self.visits), next);
            next
        });

        k.when(leader, || score_cotangents_ready.arrive());

        // The last products no longer need the values and keys, whose buffers now carry the totals out of the block.
        let group_barrier = k.named_barrier([Role::Compute { group }]);
        let _ = signals.value_cotangent.wait(Cursor::new(k));
        k.tensor_fence(TensorFence::AfterSynchronization);
        let (value, key_total) = (parameters.value_accumulator, parameters.key_accumulator);
        self.accumulate(group, key, leader, group_barrier, tensors.value_cotangent, buffers.values, value);
        let _ = signals.key_cotangent.wait(Cursor::new(k));
        k.tensor_fence(TensorFence::AfterSynchronization);
        self.accumulate(group, key, leader, group_barrier, tensors.key_cotangent, buffers.keys, key_total);
        self.tensor_users.arrive();
    }

    /// Replaces the scores of hidden query rows with negative infinity.
    fn hide_scores(
        &self,
        group: u32,
        key: Value<'k, u32>,
        visit: Value<'k, u32>,
        scores: [[Value<'k, f32>; 32]; 2],
    ) -> [[Value<'k, f32>; 32]; 2] {
        let first = self.formulas.first_visible_row(ScorePosition {
            key_tile: self.cluster,
            key_row: self.rank * TILE_ROWS + key,
            query_tile: query_tile(self.workload, self.cluster, visit),
        });

        // Bit `i` of a word tells whether row `i` of the group in that half is visible. The two halves are 64 rows
        // apart, so counting the first visible row in the 64 values of the thread skips the rows of the other group.
        // Shifts by 32 or more give zero.
        let first = first - (group * GROUP_QUERIES) as i32;
        let hidden = (first >> 6) * 32 + (first & 63).minimum(32);
        [0, 1].map(|half| {
            let shift = hidden.maximum(half * 32) - half * 32;
            let visible = self.k.value(u32::MAX) << shift.reinterpret::<u32>();
            let scores = scores[half as usize];
            from_fn(|row| (visible & (1 << row)).not_equal(0).select(scores[row], f32::NEG_INFINITY))
        })
    }

    /// Replaces the scores of a key with negative infinity if it is padding. Padding of the queries needs no mask,
    /// because its normalizers are infinite.
    fn hide_padding(&self, is_padding: Predicate<'k>, scores: [[Value<'k, f32>; 32]; 2]) -> [[Value<'k, f32>; 32]; 2] {
        // Only one cluster of a sequence has both kinds of keys, so most warps skip the selection.
        self.k.when_else(
            is_padding.any(),
            || scores.map(|scores| scores.map(|score| is_padding.select(f32::NEG_INFINITY, score))),
            || scores,
        )
    }

    /// Copies the score cotangents for the query rows of the other block to that block.
    fn send_score_cotangents(&self) {
        let peer = self.rank ^ 1;
        let barrier = self.signals.exchange.in_cluster_block(peer);
        let target = self.buffers.score_cotangents.in_cluster_block(peer).offset(self.rank * (2 * PANEL_VALUES));
        barrier.arrive_expecting(2 * PANEL_VALUES * 2);
        self.buffers.outgoing_score_cotangents.send_bulk(target, 2 * PANEL_VALUES, barrier);
    }

    /// Adds 64 channels of a complete cotangent of the keys or values to its accumulator. The clusters of all row
    /// heads that share a key/value head add to the same tile, so the additions are atomic.
    fn accumulate(
        &self,
        group: u32,
        key: Value<'k, u32>,
        leader: Predicate<'k>,
        barrier: NamedBarrier<'k>,
        cotangent: TensorColumns<'k, f32>,
        buffer: Pointer<'k, Shared, BF16>,
        accumulator: PointerParameter<f32>,
    ) {
        let k = self.k;
        let is_first_warp = (k.special(SpecialRegister::WarpIndex) % 4).equal(0);

        let tile = key_accumulator_tile(self.workload, self.cluster, self.row_head, self.rank);
        let accumulator = k.parameter(accumulator).offset(tile * TILE_VALUES);
        let buffer = buffer.cast::<f32>().offset(group * TILE_VALUES / 4);
        let row = buffer.offset(key * 4);

        for half in 0..2 {
            let column = group * 64 + half * 32;
            let values = cotangent.load::<32>(column);
            k.wait_for_tensor_loads();
            k.tensor_fence(TensorFence::BeforeSynchronization);

            for (index, vector) in values.as_chunks::<4>().0.iter().enumerate() {
                row.offset(TileOrder::Block.column_offset(index as u32 * 4)).store_vector(*vector);
            }

            k.proxy_fence();
            barrier.join();

            k.when(is_first_warp, || {
                k.when(leader, || {
                    let target = accumulator.offset(TileOrder::Block.column_offset(column));
                    buffer.add_bulk(target, TILE_ROWS * 32);
                    k.commit_bulk_group();
                    if half == 0 {
                        k.wait_for_bulk_reads(0);
                    }
                });
            });

            // The second half reuses the buffer.
            if half == 0 {
                barrier.join();
            }
        }

        // The kernel can end behind this function, and PTX does not promise that the additions finish if it ends first.
        k.when(is_first_warp, || k.when(leader, || k.wait_for_bulk_writes(0)));
    }

    /// Records the relay role. A copy into another block can only signal a barrier of that block, while the matrix
    /// warp of the first block has to know about both copies.
    fn relay(&self) {
        let Self { k, signals, .. } = *self;
        let leader = k.elect();

        // The copy has written its bytes to this block before its barrier completes. PTX does not say that the other
        // block may rely on that without a fence at cluster scope. FlashAttention-4 has none here either.
        let exchanges = signals.exchanges.in_cluster_block(0u32);
        k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (visit, cursor)| {
            let cursor = signals.exchange.wait(cursor);
            k.when(leader, || exchanges.arrive());

            let next = (visit + 1, cursor);
            iteration.exit_when(next.0.equal(self.visits), next);
            next
        });
    }

    /// Records the reduce role. It adds the query cotangent of each visit to the accumulator while the compute warps
    /// already work on the next visit.
    fn reduce(&self) {
        let Self { k, parameters, signals, buffers, tensors, .. } = *self;
        let leader = k.elect();
        let row = k.special(SpecialRegister::ThreadIndex);
        let is_first_warp = k.special(SpecialRegister::WarpIndex).equal(0);
        let query_cotangent_read = signals.query_cotangent.empty.in_cluster_block(0u32);
        self.tensor_users.join();

        // The first 64 rows of the result in tensor memory hold the first 64 channels, and the others hold the same
        // query rows with the last 64 channels. That is also the order in one half of an accumulation tile.
        let accumulator = k.parameter(parameters.query_accumulator);
        let half = accumulator.offset(TILE_VALUES / 2 * self.rank);
        let slots = buffers.query_cotangent.offset(row * 4);
        k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (visit, cursor)| {
            let cursor = signals.query_cotangent.full.wait(cursor);
            k.tensor_fence(TensorFence::AfterSynchronization);
            let values = tensors.query_cotangent.load::<64>(0);
            k.wait_for_tensor_loads();
            k.tensor_fence(TensorFence::BeforeSynchronization);
            k.warp_barrier();
            k.when(leader, || query_cotangent_read.arrive());

            let tile = query_tile(self.workload, self.cluster, visit);
            let tile = query_accumulator_tile(self.workload, self.row_head, tile);
            let target = half.offset(tile * TILE_VALUES);

            for (index, vectors) in values.as_chunks::<4>().0.as_chunks::<2>().0.iter().enumerate() {
                // A visit fills each slot twice, so the next visit starts with the first one again.
                let index = index as u32;
                let slot = index % REDUCTION_SLOTS * SLOT_VALUES;
                for (position, vector) in vectors.iter().enumerate() {
                    slots.offset(slot + TileOrder::Pair.column_offset(position as u32 * 4)).store_vector(*vector);
                }

                k.proxy_fence();
                self.reduce.join();

                k.when(is_first_warp, || {
                    k.when(leader, || {
                        let target = target.offset(TileOrder::Pair.column_offset(index * SLOT_CHANNELS));
                        buffers.query_cotangent.offset(slot).add_bulk(target, SLOT_VALUES);
                        k.commit_bulk_group();
                        k.wait_for_bulk_reads(REDUCTION_SLOTS - 1);
                    });
                });

                self.reduce.join();
            }

            let next = (visit + 1, cursor);
            iteration.exit_when(next.0.equal(self.visits), next);
            next
        });

        // PTX does not promise that additions finish if the kernel ends first.
        k.when(is_first_warp, || k.when(leader, || k.wait_for_bulk_writes(0)));
        self.tensor_users.arrive();
    }
}

/// Returns the assignment of warps and registers.
fn layout() -> WarpLayout<Role> {
    WarpLayout::new()
        .with_role(0..4, Role::Reduce)
        .with_role(4..8, Role::Compute { group: 1 })
        .with_role(8..12, Role::Compute { group: 0 })
        .with_role(12..13, Role::Matrix)
        .with_role(13..14, Role::Load)
        .with_role(14..15, Role::Relay)
        .with_role(15..16, Role::Idle)
        .with_blocks_per_cluster(2)
        .with_initial_registers(128)
        .with_warpgroup_registers([136, 136, 136, 104])
}

/// Returns the arrangement of 128 values of the summed dimension in the shared memory of each block. Tiles have 64
/// channels in a row of 128 bytes, so a product over the channels reads along the rows and any other product reads
/// across them.
fn panel_layout(operand: Operand, contracted: Dimension) -> SharedMatrixLayout {
    let order = if contracted == Dimension::Channels { MatrixOrder::Contracted } else { MatrixOrder::Outer };
    let extent = operand.remaining(contracted).extent() / 2;
    SharedMatrixLayout::new(order, CudaTensorMapSwizzle::Bytes128, extent, TILE_ROWS)
}

/// Returns the position of a 16-byte chunk in a matrix whose rows of 128 bytes hold 64 query rows for one key.
/// Copies and products with the swizzle of 128 bytes exchange the chunks of a row.
fn chunk_position<I: Coordinate>(key_row: I, chunk: u32) -> I {
    key_row * 8 + CudaTensorMapSwizzle::Bytes128.chunk_position(key_row, chunk)
}

/// Loads statistics of 32 consecutive rows.
fn load_statistics(source: Pointer<'_, Shared, f32>) -> [Value<'_, Pair<f32>>; 16] {
    let vectors = from_fn::<_, 8, _>(|index| source.offset(index * 4).load_vector::<4>());
    let values = vectors.as_flattened();
    from_fn(|pair| values[2 * pair].pair(values[2 * pair + 1]))
}

/// Rounds 32 values to `BF16`.
fn round<'k>(values: [Value<'k, Pair<f32>>; 16]) -> [Value<'k, Pair<BF16>>; 16] {
    values.map(|pair| {
        let [first, second] = pair.unpack();
        first.round_pair(second, Rounding::NearestEven)
    })
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashSet;

    use ryft::cuda::kernels::ptx::Target;

    use crate::benchmark::synthetic;
    use crate::graph::Kernel;
    use crate::tests::{float_bytes, launch, widen};
    use crate::workload::{HEADS_PER_GROUP, ProductMemory};

    use super::*;

    /// Returns the workload of the comparison with FlashAttention-4 for one length.
    fn workload(tokens: u32) -> Workload {
        Workload::new(tokens, 32, 8, 128).unwrap()
    }

    /// Returns the 128 channels of one token and head.
    fn row(array: &[f64], heads: usize, token: usize, head: usize) -> &[f64] {
        &array[(token * heads + head) * 128..][..128]
    }

    /// Returns the position of a row in the normalizers and row sums.
    fn statistics_position(workload: &Workload, token: usize, head: usize) -> usize {
        let (tokens, pack) = (workload.tokens() as usize, workload.pack_factor() as usize);
        head / pack * tokens * pack + token * pack + head % pack
    }

    /// Launches the kernel and returns its sums for the queries, keys and values with the axes of the inputs.
    /// The inputs are the queries, keys, values and output cotangents. On DGX Spark, the sums for the keys and values
    /// are `BF16`.
    fn accumulate(
        workload: Workload,
        inputs: [Vec<u8>; 4],
        normalizers: &[f32],
        row_sums: &[f32],
    ) -> [(Array, Vec<f32>); 3] {
        let arrays = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent];
        let results = match workload.product_memory() {
            ProductMemory::TensorMemory => [Array::QueryAccumulator, Array::KeyAccumulator, Array::ValueAccumulator],
            ProductMemory::Registers => [Array::QueryAccumulator, Array::KeyCotangent, Array::ValueCotangent],
        };
        let mut inputs = arrays.into_iter().zip(inputs).collect::<Vec<_>>();
        inputs.push((Array::RowNormalizer, float_bytes(normalizers)));
        inputs.push((Array::RowSum, float_bytes(row_sums)));
        let accumulators = results.into_iter().filter(|array| !is_rounded(*array));
        inputs.extend(accumulators.map(|array| (array, vec![0; workload.size_bytes(array)])));

        let kernel = Kernel::Backward;
        let accumulators = launch(
            workload,
            kernel,
            |workload, launcher, arrays| kernel.arguments(workload, launcher, arrays),
            &inputs,
            results,
        )
        .unwrap();

        let tokens = workload.tokens() as usize;
        let layouts = [
            (TileOrder::new(&workload, results[0]), workload.query_heads() as usize, workload.pack_factor() as usize),
            (TileOrder::Block, workload.key_value_heads() as usize, 1),
            (TileOrder::Block, workload.key_value_heads() as usize, 1),
        ];
        from_fn(|index| {
            if is_rounded(results[index]) {
                return (results[index], widen(&accumulators[index]).into_iter().map(|value| value as f32).collect());
            }

            let (order, heads, pack) = layouts[index];
            let accumulator = accumulators[index].as_chunks::<4>().0;
            let values = (0..tokens * heads * 128).map(|position| {
                let (token, head, channel) = (position / (heads * 128), position / 128 % heads, position % 128);
                let packed = token * pack + head % pack;
                let tile = head / pack * (tokens * pack / 128) + packed / 128;
                let offset = order.row_offset(packed as u32 % 128) + order.column_offset(channel as u32);
                f32::from_le_bytes(accumulator[tile * TILE_VALUES as usize + offset as usize])
            });
            (results[index], values.collect())
        })
    }

    /// Returns whether the kernel rounds the sums in this array to `BF16`.
    fn is_rounded(array: Array) -> bool {
        matches!(array, Array::KeyCotangent | Array::ValueCotangent)
    }

    /// Compares every value of the accumulators with the cotangents in `f64`. The workload selects the schedule.
    pub(crate) fn check_program(workload: Workload) {
        let (tokens, heads) = (workload.tokens() as usize, workload.query_heads() as usize);
        let key_value_heads = workload.key_value_heads() as usize;
        let arrays = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent];
        let inputs = [0, 1, 2, 3].map(|index| synthetic(workload.size_bytes(arrays[index]) / 2, index as u32 + 1));
        let [queries, keys, values, cotangents] = inputs.each_ref().map(|bytes| widen(bytes));
        let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(l, r)| l * r).sum::<f64>();

        // Every accumulator holds the expected value and the bound of its error.
        let mut expected = [heads, key_value_heads, key_value_heads].map(|heads| vec![[0f64; 2]; tokens * heads * 128]);
        let mut normalizers = vec![0f32; heads * tokens];
        let mut row_sums = vec![0f32; heads * tokens];
        for head in 0..heads {
            let key_value_head = head / HEADS_PER_GROUP as usize;
            for token in 0..tokens {
                let (query, cotangent) = (row(&queries, heads, token, head), row(&cotangents, heads, token, head));
                let visible = (0..=token).map(|key| {
                    let product = dot(query, row(&keys, key_value_heads, key, key_value_head));
                    (product, dot(cotangent, row(&values, key_value_heads, key, key_value_head)))
                });
                let visible = visible.collect::<Vec<_>>();
                let maximum = visible.iter().map(|(score, _)| *score).fold(f64::NEG_INFINITY, f64::max);
                let sum = visible.iter().map(|(score, _)| (score - maximum).exp()).sum::<f64>();
                let probabilities = visible.iter().map(|(score, _)| (score - maximum).exp() / sum).collect::<Vec<_>>();
                let row_sum = probabilities.iter().zip(&visible).map(|(p, (_, product))| p * product).sum::<f64>();

                let position = statistics_position(&workload, token, head);
                normalizers[position] = ((maximum + sum.ln()) * f64::from(LOG2_E)) as f32;
                row_sums[position] = row_sum as f32;

                for (key, (probability, (_, product))) in probabilities.iter().zip(&visible).enumerate() {
                    // Rounding to `BF16` has a relative error of at most 2⁻⁸. The scores and the terms of the
                    // difference in the score cotangent have the smaller error of `F32`.
                    let score_cotangent = probability * (product - row_sum);
                    let score_bound = 1.1 * 2f64.powi(-8) * score_cotangent.abs()
                        + 1e-5 * probability * (product.abs() + row_sum.abs() + 1.0);
                    let probability_bound = (1.1 * 2f64.powi(-8) + 1e-5) * probability;

                    let query_start = (token * heads + head) * 128;
                    let key_start = (key * key_value_heads + key_value_head) * 128;
                    let key = row(&keys, key_value_heads, key, key_value_head);
                    for channel in 0..128 {
                        let updates = [
                            (query_start, score_cotangent, score_bound, key[channel]),
                            (key_start, score_cotangent, score_bound, query[channel]),
                            (key_start, *probability, probability_bound, cotangent[channel]),
                        ];
                        for (array, (start, factor, bound, operand)) in expected.iter_mut().zip(updates) {
                            let [value, error] = &mut array[start + channel];
                            *value += factor * operand;
                            *error += bound * operand.abs() + 1e-6 * (factor * operand).abs();
                        }
                    }
                }
            }
        }

        let accumulators = accumulate(workload, inputs, &normalizers, &row_sums);
        for ((array, actual), expected) in accumulators.iter().zip(&expected) {
            let rounding = if is_rounded(*array) { 2f64.powi(-8) } else { 0.0 };
            for (position, (actual, [expected, bound])) in actual.iter().zip(expected).enumerate() {
                let bound = bound + rounding * (expected.abs() + bound);
                assert!(
                    (f64::from(*actual) - expected).abs() <= bound,
                    "{actual} is not {expected} within {bound} at position {position} of `{array:?}` for {workload:?}",
                );
            }
        }
    }

    /// Rounds to the nearest `BF16` value and to the even one of two equally near values.
    fn round(value: f32) -> f32 {
        let bits = value.to_bits();
        f32::from_bits((bits + 0x7fff + (bits >> 16 & 1)) & 0xffff_0000)
    }

    /// Compares the bits of the accumulators for inputs without any rounding, so that the order of the additions does
    /// not matter. The queries only have even channels and the keys odd ones, so all scores are zero. If `hides_keys`
    /// is true, every 37th key has a score of negative infinity instead.
    pub(crate) fn check_exact_program(workload: Workload, hides_keys: bool) {
        let (tokens, heads) = (workload.tokens() as usize, workload.query_heads() as usize);
        let key_value_heads = workload.key_value_heads() as usize;

        // All values are -1, 0 or 1. The products of the values and output cotangents are therefore integers up to 128.
        let digits = |array, seed| {
            let bytes = synthetic(workload.size_bytes(array) / 2, seed);
            bytes.as_chunks::<2>().0.iter().map(|[low, _]| f32::from(low % 3) - 1.0).collect::<Vec<_>>()
        };
        let [mut queries, mut keys] = [digits(Array::Query, 1), digits(Array::Key, 2)];
        queries.iter_mut().skip(1).step_by(2).for_each(|value| *value = 0.0);
        keys.iter_mut().step_by(2).for_each(|value| *value = 0.0);
        if hides_keys {
            queries.iter_mut().step_by(128).for_each(|value| *value = 1.0);
            keys.chunks_mut(37 * key_value_heads * 128).for_each(|keys| keys[0] = f32::NEG_INFINITY);
        }
        let inputs = [queries, keys, digits(Array::Value, 3), digits(Array::OutputCotangent, 4)];
        let bytes = inputs.each_ref().map(|values| {
            values.iter().flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>()
        });
        let [queries, keys, values, cotangents] = bytes.each_ref().map(|bytes| widen(bytes));

        // The kernel does not ask whether the probabilities of a row have the sum one. Here they are powers of two, and
        // the row sums are integers up to 64. A score cotangent then has at most eight significant bits, like `BF16`.
        let normalizers = (0..heads * tokens).map(|row| (row % 4) as f32).collect::<Vec<_>>();
        let row_sums = (0..heads * tokens).map(|row| (row * 31 % 129) as f32 - 64.0).collect::<Vec<_>>();

        let mut expected = [heads, key_value_heads, key_value_heads].map(|heads| vec![0f64; tokens * heads * 128]);
        for (head, token) in (0..heads).flat_map(|head| (0..tokens).map(move |token| (head, token))) {
            let key_value_head = head / HEADS_PER_GROUP as usize;
            let (query, cotangent) = (row(&queries, heads, token, head), row(&cotangents, heads, token, head));
            let position = statistics_position(&workload, token, head);
            for key in 0..=token {
                let (query_start, key_start) = (token * heads + head, key * key_value_heads + key_value_head);
                let value = row(&values, key_value_heads, key, key_value_head);
                let key = row(&keys, key_value_heads, key, key_value_head);
                let probability = if key[0] == 0.0 { f64::from(-normalizers[position]).exp2() } else { 0.0 };
                let product = cotangent.iter().zip(value).map(|(cotangent, value)| cotangent * value).sum::<f64>();
                let score_cotangent = probability * (product - f64::from(row_sums[position]));
                for channel in 0..128 {
                    expected[0][query_start * 128 + channel] += score_cotangent * key[channel];
                    expected[1][key_start * 128 + channel] += score_cotangent * query[channel];
                    expected[2][key_start * 128 + channel] += probability * cotangent[channel];
                }
            }
        }

        for ((array, actual), expected) in accumulate(workload, bytes, &normalizers, &row_sums).iter().zip(&expected) {
            for (position, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                // The infinite channel of a key times a score cotangent of zero is not a number.
                if hides_keys && *array == Array::QueryAccumulator && position.is_multiple_of(128) {
                    continue;
                }
                let expected = if is_rounded(*array) { round(*expected as f32) } else { *expected as f32 };
                let is_equal = actual.to_bits() == expected.to_bits();
                assert!(is_equal, "{actual} is not {expected} at position {position} of `{array:?}` for {workload:?}");
            }
        }
    }

    #[test]
    fn test_program() {
        for tokens in [256, 2048, 8192, 32768] {
            let program = program(&workload(tokens)).unwrap().verify(Target::Sm100a).unwrap();

            // FlashAttention-4 launched its kernel with the same resources.
            let resources = program.resources();
            assert_eq!((resources.threads(), resources.blocks_per_cluster()), (512, 2));
            assert_eq!((resources.shared_bytes(), resources.local_bytes()), (231_424, 0));
            assert_eq!(resources.initial_registers(), Some(128));
            assert_eq!(resources.warpgroup_registers(), [136, 136, 136, 104]);

            let ptx = program.emit(None).unwrap();
            let count = |instruction: &str| ptx.text().matches(instruction).count();

            // Three products come before the loop over the visits, five are in it, and two follow. Each takes eight
            // steps. The query cotangent issues its steps twice.
            assert_eq!(count("tcgen05.mma."), 8 * (3 + 5 + 2));

            // Each visit reduces the query cotangent in eight parts. Each group of compute warps reduces two halves of
            // the value and of the key cotangent.
            assert_eq!(count("cp.reduce.async.bulk."), 8 + 2 * 2 * 2);

            // The first visit loads nine tiles and the keys by row, every other visit loads six, and the last queries
            // by row follow.
            assert_eq!(count("cp.async.bulk.tensor."), 9 + 1 + 6 + 1);

            // The matrix role has a fence before each product, each group of compute warps has 16, and the reduce role
            // has two.
            assert_eq!(count("tcgen05.fence"), 10 + 2 * 16 + 2);
        }
    }

    #[test]
    fn test_product_operands() {
        // The result has the dimensions of the operands that the product does not sum over.
        let results = Product::ALL.map(|product| {
            let (left, right, contracted) = product.operands();
            assert!(left.dimensions().contains(&contracted) && right.dimensions().contains(&contracted));
            ([left, right].map(|operand| operand.remaining(contracted)), product.accumulates())
        });
        assert_eq!(
            results,
            [
                ([Dimension::Keys, Dimension::Queries], false),
                ([Dimension::Keys, Dimension::Queries], false),
                ([Dimension::Keys, Dimension::Channels], true),
                ([Dimension::Keys, Dimension::Channels], true),
                ([Dimension::Queries, Dimension::Channels], false),
            ],
        );
    }

    #[test]
    fn test_sequence_visits() {
        // The visits cover all query rows of the tokens. Only the second one can have no token.
        for pack_factor in [1, 2, 4] {
            let workload = workload(512).with_lengths(1).unwrap().with_pack_factor(pack_factor).unwrap();
            for length in 0..=512 {
                let count = sequence_visits(&workload, length);
                assert!(count >= 2 && count * TILE_ROWS <= workload.rows());
                let last = query_tile(&workload, 1, count - 1);
                assert_eq!(last, count - 1);
                assert!(query_token(&workload, last + 1, 0) >= length);
                assert!(count == 2 || query_token(&workload, last, 0) < length);
            }
        }
    }

    #[test]
    fn test_visits() {
        // The visits of a cluster cover exactly the tiles with a visible key, and hidden keys only occur in the first
        // `masked_visits`.
        for tokens in [256, 768, 2048] {
            for pack_factor in [1, 2] {
                let workload = workload(tokens).with_pack_factor(pack_factor).unwrap();
                let mut visited = HashSet::new();
                for cluster in 0..tokens / CLUSTER_KEYS {
                    for visit in 0..visits(&workload, cluster) {
                        let tile = query_tile(&workload, cluster, visit);
                        assert!(visited.insert((cluster, tile)));

                        // The first row of the tile sees every key of the cluster unless the visit has a mask.
                        let last_key = key_token(cluster, 1) + TILE_ROWS - 1;
                        let first_token = query_token(&workload, tile, 0);
                        assert_eq!(first_token < last_key, visit < masked_visits(&workload));
                    }
                }
                for cluster in 0..tokens / CLUSTER_KEYS {
                    for tile in 0..workload.rows() / TILE_ROWS {
                        let last_token = (tile * TILE_ROWS + TILE_ROWS - 1) / pack_factor;
                        assert_eq!(visited.contains(&(cluster, tile)), key_token(cluster, 0) <= last_token);
                    }
                }
            }
        }
    }

    #[test]
    fn test_sequences() {
        // The arrays of a sequence follow those of the previous one and have the positions of a single sequence.
        for pack_factor in [1, 2, 4] {
            let workload = workload(512).with_lengths(3).unwrap().with_pack_factor(pack_factor).unwrap();
            let single = workload.single_sequence();
            let [statistics, key_values] =
                [Array::RowSum, Array::KeyAccumulator].map(|array| (single.size_bytes(array) / 4) as u32);

            for (sequence, head) in
                (0..3).flat_map(|sequence| (0..single.row_heads()).map(move |head| (sequence, head)))
            {
                let row_head = sequence * single.row_heads() + head;
                for tile in 0..single.rows() / TILE_ROWS {
                    let row = statistics_row(&single, head, tile);
                    assert_eq!(statistics_row(&workload, row_head, tile), sequence * statistics + row);
                    let row = query_accumulator_tile(&single, head, tile) * TILE_ROWS;
                    assert_eq!(
                        query_accumulator_tile(&workload, row_head, tile) * TILE_ROWS,
                        sequence * statistics + row
                    );
                }

                for (cluster, rank) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let tile = key_accumulator_tile(&single, cluster, head, rank);
                    let expected = sequence * (key_values / TILE_VALUES) + tile;
                    assert_eq!(key_accumulator_tile(&workload, cluster, row_head, rank), expected);
                }
            }
        }
    }

    #[test]
    fn test_key_value_head() {
        let workload = workload(2048).with_pack_factor(2).unwrap();
        assert_eq!([0, 1, 2, 3, 14, 15].map(|head| key_value_head(&workload, head)), [0, 0, 1, 1, 7, 7]);
        let workload = workload.with_pack_factor(1).unwrap();
        assert_eq!([0, 3, 4, 7, 28, 31].map(|head| key_value_head(&workload, head)), [0, 0, 1, 1, 7, 7]);
    }

    #[test]
    fn test_query_token() {
        let workload = workload(2048).with_pack_factor(2).unwrap();
        assert_eq!(
            [(0, 0), (0, 1), (3, 0), (3, 1)].map(|(tile, rank)| query_token(&workload, tile, rank)),
            [0, 32, 192, 224]
        );
        let workload = workload.with_pack_factor(1).unwrap();
        assert_eq!(
            [(0, 0), (0, 1), (3, 0), (3, 1)].map(|(tile, rank)| query_token(&workload, tile, rank)),
            [0, 64, 384, 448]
        );
    }

    #[test]
    fn test_accumulator_tiles() {
        // The tiles of all blocks cover the accumulators.
        let workload = workload(2048).with_pack_factor(2).unwrap();
        let mut tiles = Vec::new();
        for head in (0..16).step_by(2) {
            for cluster in 0..8 {
                tiles.extend([0, 1].map(|rank| key_accumulator_tile(&workload, cluster, head, rank)));
            }
        }
        assert_eq!(tiles, (0..128).collect::<Vec<_>>());
        assert_eq!(key_accumulator_tile(&workload, 3, 5, 1), key_accumulator_tile(&workload, 3, 4, 1));

        let tiles = (0..16).flat_map(|head| (0..32).map(move |tile| (head, tile)));
        let tiles = tiles.map(|(head, tile)| {
            assert_eq!(statistics_row(&workload, head, tile), 128 * query_accumulator_tile(&workload, head, tile));
            query_accumulator_tile(&workload, head, tile)
        });
        assert_eq!(tiles.collect::<Vec<_>>(), (0..512).collect::<Vec<_>>());
    }

    #[test]
    fn test_chunk_position() {
        assert_eq!([0, 1, 7].map(|chunk| chunk_position(0, chunk)), [0, 1, 7]);
        assert_eq!([0, 1, 7].map(|chunk| chunk_position(3, chunk)), [27, 26, 28]);
        assert_eq!([0, 1, 7].map(|chunk| chunk_position(8, chunk)), [64, 65, 71]);
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_program_on_device() {
        for (tokens, key_value_heads) in [(256, 1), (512, 2), (768, 1)] {
            let workload = Workload::new(tokens, 4 * key_value_heads, key_value_heads, 128).unwrap();
            check_program(workload);
            check_program(workload.with_pack_factor(3 - workload.pack_factor()).unwrap());
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_program_on_device_exact_sums() {
        // With a pack factor of one, four clusters add to each value of the key and value cotangents.
        let workload = Workload::new(768, 8, 2, 128).unwrap();
        for pack_factor in [1, 2] {
            let workload = workload.with_pack_factor(pack_factor).unwrap();
            check_exact_program(workload, false);
            check_exact_program(workload, true);
        }
    }
}
