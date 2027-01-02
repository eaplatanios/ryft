//! Kernel that computes the output and the logarithm of the normalizer of each query row.
//!
//! This schedule adapts FlashAttention-4. See the [guide to changing the kernel][changes].
//!
//! [changes]: https://platanios.ai/ryft/kernels/flash-attention-4.html#changing-the-kernel
//!
//! # Work of a Block
//!
//! A block computes one _work tile_ after another. A work tile consists of 64 tokens for the four query heads of one
//! key/value head, i.e. 256 query rows. Two _stages_ own 128 of these rows each and take turns on the tensor cores, so
//! one stage computes exponentials while the products of the other one run. This is work tile 4, where `n` counts
//! blocks of 128 keys. Both stages visit them from right to left:
//!
//! ```text
//!             n = 0          n = 1          n = 2
//!             keys 0-127     keys 128-255   keys 256-383
//!           ┌──────────────┬──────────────┬──────────────┐
//!   stage 0 │ all visible  │ all visible  │ first 1-32   │  tokens 256-287, four heads each
//!           ├──────────────┼──────────────┼──────────────┤
//!   stage 1 │ all visible  │ all visible  │ first 33-64  │  tokens 288-319, four heads each
//!           └──────────────┴──────────────┴──────────────┘
//! ```
//!
//! For every block of keys, a stage computes
//!
//! ```text
//!   S = Q Kᵀ                   scores
//!   P = exp2((S - s) log2(e))  probabilities before normalization
//!   O = O · factor + P V       sums of values
//! ```
//!
//! The shift `s` moves to the maximum of a row only when P would exceed 2⁸ otherwise. Then `factor` converts the
//! earlier sums. After the last block, O is divided by the row sums of P and leaves through shared memory. All three
//! matrices stay in tensor memory, whose columns both stages divide like this:
//!
//! ```text
//!   0       64      128     192     256             384             512
//!   ├───────┴───────┼───────┴───────┼───────────────┼───────────────┤
//!   │ S0            │ S1            │ O0            │ O1            │
//!   │       │ P0    │       │ P1    │               │               │
//! ```
//!
//! # Roles
//!
//! | Warps | Role         | Registers | Task                                                                      |
//! | ----- | ------------ | --------: | ------------------------------------------------------------------------- |
//! | 0-3   | `Softmax`    |       192 | Probabilities of stage 0. Each thread owns a row                          |
//! | 4-7   | `Softmax`    |       192 | Probabilities of stage 1                                                  |
//! | 8-11  | `Correction` |        72 | Factors, normalization and logarithms for both stages                     |
//! | 12    | `Matrix`     |        56 | All products. Owns the tensor memory                                      |
//! | 13    | `Store`      |        56 | Copies of finished tiles to device memory                                 |
//! | 14    | `Load`       |        56 | Copies of queries, keys and values to shared memory. Claims the next tile |
//! | 15    | `Idle`       |        56 | None. Fills the last warpgroup                                            |
//!
//! The registers of all warps add up to 2,048 for each thread position, which is the limit of a block. The softmax
//! warps need the most because each of their threads holds a row of 128 probabilities.
//!
//! # Timeline
//!
//! This is one stage and one block of keys. An arrow goes from the arrival at a barrier to the wait for it:
//!
//! ```text
//!   Load              Matrix                             Softmax                      Correction
//!   ────              ──────                             ───────                      ──────────
//!   copy K(n) ──────▶ wait key_values_full
//!                     S(n) = Q K(n)ᵀ
//!                     commit to scores_ready ──────────▶ wait scores_ready
//!                                                        read S, choose the shift
//!                                                        store the factor
//!                                                        arrive statistics_full ────▶ join statistics_full
//!                                                        compute P(n)                 read the factor
//!   copy V(n) ──────▶ wait key_values_full               store columns 0-95           O = O · factor if needed
//!                     wait first_probabilities_ready ◀── arrive ◀──────────────────── arrive
//!                     O += P V(n), columns 0-95
//!                     wait last_probabilities_ready ◀─── store columns 96-127, arrive
//!                     O += P V(n), columns 96-127
//!                     commit to key_values_empty         sum the row of P, for the next block of keys
//! ```
//!
//! The first block of a work tile has no factor, and its product replaces O instead of adding to it. The correction
//! warps therefore arrive at `first_probabilities_ready` in advance, at the start of the kernel for the first work tile
//! and after the normalization of each tile for the next one. After the last block of keys, the correction warps
//! normalize O into shared memory and the store warp copies it to device memory.
//!
//! The other stage does the same in the gaps, and both share one queue of products. With three blocks of keys it starts
//! with `S0(2) S1(2) O0(2) S0(1) O1(2) S1(1)`, where the first digit is the stage. The scores `S0(1)` overwrite the
//! probabilities that `O0(2)` reads. This needs no barrier, because the tensor cores execute the products of one warp
//! in order.
//!
//! Two more decisions keep the tensor cores busy:
//!
//! - A softmax warp publishes P in two parts. The first 96 columns start the product while the last 32 are on their
//!   way.
//! - The row sum of P, which only the next block of keys needs, is computed after both parts have been published.
//!
//! # Fences
//!
//! PTX asks for a `tcgen05.fence` between a wait and the accesses to tensor memory behind it, and its examples also
//! have one between such accesses and an arrival. The verifier rejects a kernel without them. This kernel omits the
//! second kind at four arrivals, each of which says `arrive_unfenced` and gives its reason. Two of them would make the
//! kernel about 5% slower and one up to 1.3%. Tests cannot show that an omission is right. **Start your own kernel with
//! all fences** and remove one only after measuring.
//!
//! # Order of the Work Tiles
//!
//! With a causal mask the last tokens need the most work. Blocks therefore start with them and claim the next tile
//! from the hardware when they are nearly done, and only short tiles are left when the blocks run out of work.
//! See [`work_tile`].
//!
//! # From Rust to the Machine Code
//!
//! Every recorded instruction becomes one or a few lines of PTX, and `ptxas` turns these into machine instructions.
//! The table follows the product of queries and keys, from the call to the warps that wait for it.
//! The [benchmark guide][instructions] shows the commands that print both.
//!
//! [instructions]: https://platanios.ai/ryft/kernels/flash-attention-4.html#reading-the-ptx-and-the-machine-code
//!
//! | Rust                                                    | PTX                                              | Machine Code            |
//! | ------------------------------------------------------- | ------------------------------------------------ | ----------------------- |
//! | `MatrixProduct::issue` in `Block::issue`                | `tcgen05.mma`, eight for the tile                | `UTCHMMA`, one for each |
//! | `TensorMemory::commit` in `Block::commit`               | `tcgen05.commit` with the address of the barrier | `UTCBAR`                |
//! | `scores_ready` and its `wait` in `Block::softmax_block` | `mbarrier.try_wait`, branch                      | `SYNCS.PHASECHK`, `BRA` |
//! | `KernelBuilder::tensor_fence` behind the wait           | `tcgen05.fence::after_thread_sync`               | `NOP`                   |
//! | `TensorColumns::load`                                   | `tcgen05.ld`                                     | `LDTM`                  |
//!
//! - `Block::multiply_scores` runs on the matrix warp. It issues the eight steps of a product with 128 x 128 scores and
//!   returns immediately, because the tensor cores work on their own. The loop in `Block::issue` runs while Rust
//!   records the kernel, so the PTX has eight products in a row instead of a loop. The last operand of the first one is
//!   0, because it replaces the old result, and the others add to it.
//! - `Block::commit` asks the tensor cores to arrive at the barrier `scores_ready` when they are done. No thread waits.
//! - `Block::softmax_block` runs on the softmax warps. They repeat `mbarrier.try_wait` with the same address in shared
//!   memory until the tensor cores have arrived, and then load the scores from tensor memory. `ptxas` usually puts the
//!   first try in the main path and the loop with the other tries at the end of the kernel.
//! - The fence between the wait and the load has no instruction of its own on B200. It still belongs to the contract of
//!   PTX and restricts the order that `ptxas` may choose.
//!
//! # Detour: Sequences with Padding
//!
//! With [`Mask::Lengths`](super::workload::Mask::Lengths), every token attends to all tokens of its sequence, so the
//! boundary between visible and hidden keys is the same for all rows. The roles read the length of the sequence for
//! each work tile and visit the blocks of keys that contain tokens. A tile that only contains padding visits the first
//! block and discards the result, because the roles then exchange the same messages as for any other tile.
//! The correction warps write zeros and a logarithm of negative infinity for the rows of the padding.

use std::array::from_fn;
use std::f32::consts::{LN_2, LOG2_E};
use std::ops::{Range, Sub};

use crate::kernels::ptx::attention::workload::{
    Array, Arrays, CHANNELS, HEADS_PER_GROUP, TILE_ROWS, TILE_VALUES, Tiles, Workload,
};
use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::bulk_copies::TensorTiles;
use crate::kernels::ptx::instructions::registers::{Axis, SpecialRegister};
use crate::kernels::ptx::instructions::synchronization::{NamedBarrier, PairedBarriers};
use crate::kernels::ptx::instructions::tensor_cores::{TensorCoreGroup, TensorFence};
use crate::kernels::ptx::instructions::transaction_barriers::{Cursor, TransactionBarrier, TransactionBarriers};
use crate::kernels::ptx::matrix_products::{LeftMatrix, MatrixOrder, MatrixProduct, SharedMatrix, SharedMatrixLayout};
use crate::kernels::ptx::pipelines::Pipeline;
use crate::kernels::ptx::programs::Program;
use crate::kernels::ptx::roles::WarpLayout;
use crate::kernels::ptx::signatures::KernelSignature;
use crate::kernels::ptx::tensor_memory::{TensorColumns, TensorMemory};
use crate::kernels::ptx::types::{BF16, Global, Pair, Rounding, Shared, Subnormals};
use crate::kernels::ptx::values::{Carried, Coordinate, Pointer, Predicate, Value};
use crate::{CudaKernelArgument, CudaKernelLauncher, CudaTensorMapSwizzle, Error as CudaError};

/// Parts of a work tile that take turns on the tensor cores.
pub(super) const STAGES: usize = 2;

/// Query tokens of a work tile.
pub(super) const TILE_TOKENS: u32 = 64;

/// Query tokens of a work tile that belong to one stage.
const STAGE_TOKENS: u32 = TILE_TOKENS / STAGES as u32;

/// Warps that share the rows of one stage.
const STAGE_WARPS: u32 = TILE_ROWS / 32;

/// Buffers that the blocks of keys and values use in turn. Three of them hold the values of one block and both
/// operands of the next one. [`Pipeline`] describes how the roles pass them on.
const KEY_VALUE_SLOTS: usize = 3;

/// Channels in one row of a tile in shared memory. A tile consists of two panels with 64 channels each.
const PANEL_CHANNELS: u32 = CHANNELS / 2;

/// Bytes of one tile in shared memory.
const TILE_BYTES: u32 = 2 * TILE_VALUES;

/// Steps of each matrix product, which sum over 16 channels or keys each.
const STEPS: u32 = 8;

/// Steps of a product with the values that read only the first part of the probabilities, i.e. 96 columns.
const FIRST_STEPS: u32 = 6;

/// Coefficients of a cubic polynomial for `2^x` with `x` between 0 and 1, starting with the highest power.
const POWER_COEFFICIENTS: [f32; 4] = [0.077_119_09, 0.227_564_4, 0.695_146_14, 1.0];

/// Elementwise and row-wise expressions of the forward pass. The schedule decides which thread evaluates them and when.
pub(super) trait ForwardFormulas {
    /// Returns how many keys of a block the row may attend to, counted from the first one. Zero or less means none, and
    /// the number of keys in the block or more means all of them. The schedule only asks for the first key block that
    /// a work tile visits.
    fn visible_keys<'k>(&self, position: RowPosition<'k>) -> Value<'k, i32>;

    /// Chooses the shift of the exponents for a block of keys. `previous` is the reference that the last block
    /// returned, if there was one. `maximum` is the largest of `previous` and the scores of this block. Larger scores
    /// of earlier blocks can be missing if they did not change the shift.
    fn shift<'k>(&self, previous: Option<Value<'k, f32>>, maximum: Value<'k, f32>) -> RowShift<'k>;

    /// Returns the probabilities of two neighboring columns before normalization, unrounded. A hidden score is negative
    /// infinity. `is_emulated` tells whether the schedule prefers ordinary arithmetic to the unit for exponentials.
    fn probability<'k>(
        &self,
        is_emulated: bool,
        scores: Value<'k, Pair<f32>>,
        shift: Value<'k, f32>,
    ) -> Value<'k, Pair<f32>>;

    /// Returns whether the sums of earlier blocks have to be multiplied by `factor`.
    fn needs_correction<'k>(&self, factor: Value<'k, f32>) -> Predicate<'k>;

    /// Returns the logarithm of the sum of exponentials of a row. `row_sum` is relative to `reference`, which the last
    /// block returned.
    fn log_normalizer<'k>(&self, reference: Value<'k, f32>, row_sum: Value<'k, f32>) -> Value<'k, f32>;

    /// Returns the value of a row that [`Self::output`] needs.
    fn row_scale<'k>(&self, row_sum: Value<'k, f32>) -> Value<'k, f32>;

    /// Normalizes two neighboring channels of the output, unrounded.
    fn output<'k>(&self, sums: Value<'k, Pair<f32>>, row_scale: Value<'k, f32>) -> Value<'k, Pair<f32>>;
}

/// Position of a row of scores in the problem.
#[derive(Copy, Clone, Debug)]
pub(super) struct RowPosition<'k> {
    /// Position of the work tile along the tokens.
    tile: Value<'k, u32>,

    /// Row in the work tile. Row `r` belongs to token `r / 4` of the tile and to query head `r % 4` of the group.
    row: Value<'k, u32>,

    /// Block of keys.
    key_block: Value<'k, u32>,
}

impl<'k> RowPosition<'k> {
    /// Creates a [`RowPosition`]. The [`Tiles`] of the workload define the extents of both kinds of tiles.
    pub(super) fn new(tile: Value<'k, u32>, row: Value<'k, u32>, key_block: Value<'k, u32>) -> Self {
        Self { tile, row, key_block }
    }

    /// Returns the position of the work tile along the tokens.
    pub(super) fn tile(&self) -> Value<'k, u32> {
        self.tile
    }

    /// Returns the row in the work tile.
    pub(super) fn row(&self) -> Value<'k, u32> {
        self.row
    }

    /// Returns the block of keys.
    pub(super) fn key_block(&self) -> Value<'k, u32> {
        self.key_block
    }
}

/// Shift of the exponents of one row.
#[derive(Copy, Clone, Debug)]
pub(super) struct RowShift<'k> {
    /// Score that the exponents are relative to. It is the maximum of the row when the shift last changed, or negative
    /// infinity while all keys are hidden. The next block receives it as `previous`.
    reference: Value<'k, f32>,

    /// Finite shift that [`ForwardFormulas::probability`] receives.
    shift: Value<'k, f32>,

    /// Factor for the sums of earlier blocks, which is one if the shift did not change. The first block has none.
    factor: Option<Value<'k, f32>>,
}

impl<'k> RowShift<'k> {
    /// Creates a [`RowShift`]. `factor` is `None` exactly in the first block, which has no previous reference.
    pub(super) fn new(reference: Value<'k, f32>, shift: Value<'k, f32>, factor: Option<Value<'k, f32>>) -> Self {
        Self { reference, shift, factor }
    }

    /// Returns the score that the exponents are relative to.
    pub(super) fn reference(&self) -> Value<'k, f32> {
        self.reference
    }

    /// Returns the finite shift for [`ForwardFormulas::probability`].
    pub(super) fn shift(&self) -> Value<'k, f32> {
        self.shift
    }

    /// Returns the factor for the sums of earlier blocks, or [`None`] in the first block.
    pub(super) fn factor(&self) -> Option<Value<'k, f32>> {
        self.factor
    }
}

/// Returns two to the power of `exponents`. The emulation balances the units of the hardware, so the schedule decides
/// where it is used, and all formulas for the probabilities share this function.
pub(super) fn power_of_two<'k>(is_emulated: bool, exponents: Value<'k, Pair<f32>>) -> Value<'k, Pair<f32>> {
    if is_emulated {
        return emulated_exp2(exponents);
    }

    let [first, second] = exponents.unpack();
    first.exp2(Subnormals::Flush).pair(second.exp2(Subnormals::Flush))
}

/// Formulas of FlashAttention-4.
#[derive(Copy, Clone, Debug)]
pub(super) struct FlashAttention {
    /// Extents of the tiles of the schedule.
    tiles: Tiles,
}

impl FlashAttention {
    /// Increase of the maximum in base two up to which the old shift remains in use. Probabilities can then reach 2⁸
    /// before normalization, but most blocks of keys need no correction of the output.
    const MAXIMUM_INCREASE: f32 = 8.0;

    /// Creates the formulas for the schedule of a workload.
    pub(super) fn new(workload: &Workload) -> Self {
        Self { tiles: workload.tiles() }
    }
}

impl ForwardFormulas for FlashAttention {
    fn visible_keys<'k>(&self, position: RowPosition<'k>) -> Value<'k, i32> {
        visible_keys(self.tiles, position.tile, position.row, position.key_block).reinterpret()
    }

    fn shift<'k>(&self, previous: Option<Value<'k, f32>>, maximum: Value<'k, f32>) -> RowShift<'k> {
        // A row whose keys are all hidden so far has no finite maximum. Its probabilities are zero with any shift.
        let shift = maximum.not_equal(f32::NEG_INFINITY).select(maximum, 0.0);
        let Some(previous) = previous else {
            return RowShift::new(maximum, shift, None);
        };

        let exponent = (previous - shift) * LOG2_E;
        let is_kept = exponent.greater_than_or_equal(-Self::MAXIMUM_INCREASE);
        RowShift::new(
            is_kept.select(previous, maximum),
            is_kept.select(previous, shift),
            Some(is_kept.select(1.0, exponent.exp2(Subnormals::Flush))),
        )
    }

    fn probability<'k>(
        &self,
        is_emulated: bool,
        scores: Value<'k, Pair<f32>>,
        shift: Value<'k, f32>,
    ) -> Value<'k, Pair<f32>> {
        let shift = -(shift * LOG2_E);
        power_of_two(is_emulated, scores.mul_add(Pair::new(LOG2_E, LOG2_E), shift.pair(shift)))
    }

    fn needs_correction<'k>(&self, factor: Value<'k, f32>) -> Predicate<'k> {
        factor.less_than(1.0)
    }

    fn log_normalizer<'k>(&self, reference: Value<'k, f32>, row_sum: Value<'k, f32>) -> Value<'k, f32> {
        let logarithm = reference.mul_add(LOG2_E, row_sum.log2(Subnormals::Flush)) * LN_2;
        row_sum.not_equal(0.0).select(logarithm, f32::NEG_INFINITY)
    }

    fn row_scale<'k>(&self, row_sum: Value<'k, f32>) -> Value<'k, f32> {
        row_sum.not_equal(0.0).select(row_sum, 1.0).reciprocal(Subnormals::Flush)
    }

    fn output<'k>(&self, sums: Value<'k, Pair<f32>>, row_scale: Value<'k, f32>) -> Value<'k, Pair<f32>> {
        sums.mul_rounded(row_scale.pair(row_scale), Rounding::NearestEven)
    }
}

/// Matrix that a product reads.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    /// Queries, with one row for each query row of a stage.
    Query,

    /// Keys.
    Key,

    /// Values.
    Value,

    /// Probabilities in `BF16`, with one row for each query row and one column for each key.
    Probability,
}

/// Dimension that a product sums over.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Dimension {
    /// Channels of a head.
    Channels,

    /// Keys of a block.
    Keys,
}

/// Matrix product for one stage and one block of keys. All dimensions have an extent of 128.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Product {
    /// Scores of all query rows and keys.
    Score,

    /// Contribution of the keys to the output.
    Output,
}

impl Product {
    /// Returns the left-hand and right-hand side inputs and the dimension that both sum over.
    pub(super) const fn operands(self) -> (Operand, Operand, Dimension) {
        match self {
            Self::Score => (Operand::Query, Operand::Key, Dimension::Channels),
            Self::Output => (Operand::Probability, Operand::Value, Dimension::Keys),
        }
    }
}

/// Rows that a block computes together.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct WorkTile<I> {
    /// Position along the tokens. Tile `m` starts at token `64 * m`.
    tile: I,

    /// Key/value head. The tile contains the rows of its four query heads.
    key_value_head: I,
}

impl<I: Copy> WorkTile<I> {
    /// Returns the position along the tokens.
    pub(super) fn tile(&self) -> I {
        self.tile
    }

    /// Returns the key/value head.
    pub(super) fn key_value_head(&self) -> I {
        self.key_value_head
    }
}

/// Returns the work tile for a block of the launch grid, where `index` counts the blocks in launch order.
///
/// The heads are divided into sections whose keys and values fit into the L2 cache together. A section starts with the
/// last tokens of all of its heads and ends with the first ones.
pub(super) fn work_tile<I: Coordinate>(workload: &Workload, index: I) -> WorkTile<I>
where
    u32: Sub<I, Output = I>,
{
    let [tiles, _, _] = workload.forward_grid();
    let heads = workload.forward_section_heads();
    let position = index % (heads * tiles);
    WorkTile {
        tile: tiles - (position / heads + 1),
        key_value_head: index / (heads * tiles) * heads + position % heads,
    }
}

/// Returns the first query token of a stage in the work tile at position `tile` along the tokens.
pub(super) fn first_token<I: Coordinate>(tile: I, stage: u32) -> I {
    tile * TILE_TOKENS + stage * STAGE_TOKENS
}

/// Returns the number of blocks of 128 keys that the rows of a tile can attend to with a causal mask. Only the last one
/// has hidden keys.
pub(super) fn key_blocks<I: Coordinate>(tile: I) -> I {
    tile / (TILE_ROWS / TILE_TOKENS) + 1
}

/// Returns the number of blocks of 128 keys for a tile of a sequence with `length` tokens. Only the last one has hidden
/// keys. It is one for a tile that only contains padding, because each role always works on the first block.
pub(super) fn sequence_key_blocks<I: Coordinate>(tile: I, length: I) -> I {
    first_token(tile, 0).select_below(length, (length + (TILE_ROWS - 1)) / TILE_ROWS, 1)
}

/// Returns how many keys of the last block belong to a sequence with `length` tokens, if a tile visits `key_blocks`
/// blocks.
pub(super) fn sequence_visible_keys<I: Coordinate>(length: I, key_blocks: I) -> I {
    (length - (key_blocks - 1) * TILE_ROWS).minimum(TILE_ROWS)
}

/// Traces the kernel with the formulas of FlashAttention-4.
pub(super) fn program(workload: &Workload) -> Result<Program, Error> {
    schedule(workload, &FlashAttention::new(workload))
}

/// Traces the schedule with the given elementwise formulas.
pub(super) fn schedule(workload: &Workload, formulas: &impl ForwardFormulas) -> Result<Program, Error> {
    let mut signature = KernelSignature::new("attention_forward");
    let maps = ["query", "key", "value", "output"].map(|name| signature.tensor_map(name));
    let log_normalizer = signature.pointer::<f32>("log_normalizer", 4);
    let lengths = workload.lengths(&mut signature);

    Program::trace(&signature, &layout(), |k| {
        let maps = maps.map(|map| k.parameter(map));
        k.when(k.special(SpecialRegister::WarpIndex).equal(0), || {
            for map in maps {
                map.prefetch();
            }
        });

        let block = Block::new(k, *workload, lengths.map(|lengths| k.parameter(lengths)));
        let log_normalizer = k.parameter(log_normalizer);
        k.initialize_transaction_barriers();

        let [queries, keys, values, outputs] = maps;
        k.on(Role::Softmax, || block.softmax(formulas));
        k.on(Role::Correction, || block.correct(formulas, log_normalizer));
        k.on(Role::Matrix, || block.multiply());
        k.on(Role::Store, || block.store(outputs.tiles([PANEL_CHANNELS, HEADS_PER_GROUP, STAGE_TOKENS, 1, 1])));
        k.on(Role::Load, || {
            let queries = queries.tiles([PANEL_CHANNELS, HEADS_PER_GROUP, STAGE_TOKENS, 1, 1]);
            block.load(queries, [keys, values].map(|map| map.tiles([PANEL_CHANNELS, TILE_ROWS, 1, 1])));
        });

        k.on(Role::Idle, || ());
        Ok(())
    })
}

/// Returns the arguments of the kernel.
pub(super) fn arguments<'o>(
    workload: &Workload,
    launcher: &CudaKernelLauncher,
    arrays: &Arrays<'o>,
) -> Result<Vec<CudaKernelArgument<'o>>, CudaError> {
    let queries = workload.query_map(HEADS_PER_GROUP, TILE_ROWS);
    let keys = workload.key_value_map(TILE_ROWS);
    let mut arguments: Vec<CudaKernelArgument<'o>> = vec![
        launcher.encode_tensor_map(arrays.get(Array::Query), &queries)?.into(),
        launcher.encode_tensor_map(arrays.get(Array::Key), &keys)?.into(),
        launcher.encode_tensor_map(arrays.get(Array::Value), &keys)?.into(),
        launcher.encode_tensor_map(arrays.get(Array::Output), &queries)?.into(),
    ];

    arguments.extend(workload.arguments(arrays, &[Array::LogNormalizer]));
    Ok(arguments)
}

/// Task of a group of warps.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Role {
    /// Turns scores into probabilities. The first four warps work on stage 0 and the others on stage 1.
    Softmax,

    /// Multiplies the output by the factors of the softmax and finally normalizes it.
    Correction,

    /// Issues all matrix products and owns the tensor memory.
    Matrix,

    /// Copies finished output tiles to device memory.
    Store,

    /// Copies operands to shared memory and claims the next work tile.
    Load,

    /// Fills the last warpgroup, which has to request its registers as a whole.
    Idle,
}

/// State of the softmax of one row after some blocks of keys.
#[derive(Copy, Clone, Debug)]
struct RowStatistics<'k> {
    /// Reference of the last block. See [`RowShift::reference`].
    reference: Value<'k, f32>,

    /// Sum of the probabilities before normalization, relative to the current shift.
    sum: Value<'k, f32>,
}

/// Buffers and barriers through which the roles of a block cooperate.
///
/// Arrays have one entry for each stage. A buffer that is filled again and again has one barrier that reports that it
/// is full and another one that reports that it is empty.
struct Block<'k> {
    /// Builder that records the kernel.
    k: KernelBuilder<'k>,

    /// Shapes of the problem.
    workload: Workload,

    /// Number of tokens of each sequence, or [`None`] for a causal mask.
    lengths: Option<Pointer<'k, Global, u32>>,

    /// Factor for the earlier sums of each of the 256 rows. After the last block of keys it is the row sum instead.
    factors: Pointer<'k, Shared, f32>,

    /// Reference of each row, valid after the last block of keys. See [`RowShift::reference`].
    references: Pointer<'k, Shared, f32>,

    /// Answer to the last claim of a work tile.
    claim: Pointer<'k, Shared, u64>,

    /// Query rows.
    queries: [Pointer<'k, Shared, BF16>; STAGES],

    /// Ring of tiles for the keys and values in the order in which the products need them.
    key_values: Pipeline<'k, BF16, KEY_VALUE_SLOTS>,

    /// Normalized output rows.
    outputs: [Pointer<'k, Shared, BF16>; STAGES],

    /// Tensor memory of the block.
    memory: TensorMemory<'k>,

    /// Tensor memory with the scores.
    scores: [TensorColumns<'k, f32>; STAGES],

    /// Upper half of the scores, which the probabilities overwrite.
    probabilities: [TensorColumns<'k, Pair<BF16>>; STAGES],

    /// Tensor memory with the sums of values.
    sums: [TensorColumns<'k, f32>; STAGES],

    /// Reports that all threads which use tensor memory have started, and later that they are done with it.
    tensor_memory_users: NamedBarrier<'k>,

    /// Reports that queries have arrived.
    queries_full: TransactionBarriers<'k, STAGES>,

    /// Reports that the last product with the queries is complete.
    queries_empty: TransactionBarriers<'k, STAGES>,

    /// Reports that scores are complete. All earlier products are then complete too.
    scores_ready: TransactionBarriers<'k, STAGES>,

    /// Reports that the first 96 columns of the probabilities are in place and that the sums have been corrected.
    /// All threads of the softmax and correction warps with the rows of a stage arrive.
    first_probabilities_ready: TransactionBarriers<'k, STAGES>,

    /// Reports that the last 32 columns of the probabilities are in place. Each softmax warp of a stage arrives once.
    last_probabilities_ready: TransactionBarriers<'k, STAGES>,

    /// Reports that the last product of a work tile is complete.
    sums_ready: TransactionBarriers<'k, STAGES>,

    /// Reports new factors or row statistics. Each barrier joins one softmax warp with the correction warp that owns
    /// the same rows, so no warp waits for rows that it does not need. The eight softmax warps have one barrier each,
    /// so they only use round 0. Each of the four correction warps has two, and its round is the stage.
    statistics_full: PairedBarriers<'k>,

    /// Reports that the correction warps have read the factors or row statistics.
    statistics_empty: TransactionBarriers<'k, STAGES>,

    /// Reports normalized output.
    outputs_full: TransactionBarriers<'k, STAGES>,

    /// Reports that the output has left shared memory.
    outputs_empty: TransactionBarriers<'k, STAGES>,

    /// Reports the answer to a claim.
    claim_full: TransactionBarrier<'k>,

    /// Reports that all warps except the idle one have read the answer.
    claim_empty: TransactionBarrier<'k>,
}

impl<'k> Block<'k> {
    /// Declares the buffers and barriers. The tiles come last because they need an alignment of 1,024 bytes.
    ///
    /// The barriers of the softmax and the products complete in this order:
    ///
    /// ```text
    ///   scores_ready ──▶ first_probabilities_ready ──▶ last_probabilities_ready ─┬─▶ scores_ready of the next block
    ///                                                                            └─▶ sums_ready of the work tile
    /// ```
    ///
    /// Behind `sums_ready`, the next work tile starts with its first probabilities. `with_release` tells the verifier
    /// what it needs of this order. `statistics_empty` has no such partner, because `statistics_full` is no transaction
    /// barrier. A softmax warp waits there before it reports new statistics, which is what `assume_ordered` promises.
    fn new(k: KernelBuilder<'k>, workload: Workload, lengths: Option<Pointer<'k, Global, u32>>) -> Self {
        let queries_empty = k.transaction_barriers(1);
        let key_values_empty = k.transaction_barriers(1);
        let outputs_empty = k.transaction_barriers(32);

        // All warps except the idle one read the answer to a claim.
        let claim_empty = k.transaction_barrier(layout().threads() - 32);

        let memory = k.tensor_memory(TensorCoreGroup::Block);
        let columns = |part: usize| part as u32 * TILE_ROWS..(part as u32 + 1) * TILE_ROWS;
        let scores = from_fn(|stage| memory.columns::<f32>(columns(stage)));

        let queries_full = k.transaction_barriers(1).with_release(queries_empty);
        let key_values_full = k.transaction_barriers(1);
        let scores_ready = k.transaction_barriers(1);
        let first_probabilities_ready = k.transaction_barriers(2 * TILE_ROWS);

        Self {
            k,
            workload,
            lengths,
            queries_full,
            queries_empty,
            scores_ready: scores_ready.with_release(first_probabilities_ready),
            first_probabilities_ready,
            last_probabilities_ready: k.transaction_barriers(STAGE_WARPS).with_release(scores_ready),
            sums_ready: k.transaction_barriers(1).with_release(first_probabilities_ready),
            statistics_full: k.paired_barriers([Role::Softmax, Role::Correction]),
            statistics_empty: k.transaction_barriers(TILE_ROWS).assume_ordered(),
            outputs_full: k.transaction_barriers(TILE_ROWS).with_release(outputs_empty),
            outputs_empty,
            claim_full: k.transaction_barrier(1).with_release(claim_empty),
            claim_empty,
            tensor_memory_users: k.named_barrier([Role::Softmax, Role::Correction, Role::Matrix]),
            memory,
            scores,
            probabilities: scores.map(|scores| scores.reuse(TILE_ROWS / 2..TILE_ROWS)),
            sums: from_fn(|stage| memory.columns(columns(STAGES + stage))),
            claim: k.shared(2, 16),
            factors: k.shared(2 * TILE_ROWS, 4),
            references: k.shared(2 * TILE_ROWS, 4),
            outputs: from_fn(|_| k.shared(TILE_VALUES, 1024)),
            queries: from_fn(|_| k.shared(TILE_VALUES, 1024)),
            key_values: Pipeline::new(k, TILE_VALUES, 1024, key_values_full, key_values_empty),
        }
    }

    /// Runs `body` for the work tile of the launch and then for every tile that the block claims, and returns the last
    /// state. The load warp requests the claims, and all warps except the idle one read the answers here.
    fn for_each_tile<S: Carried<'k> + Copy>(&self, state: S, body: impl FnOnce(WorkTile<Value<'k, u32>>, S) -> S) -> S {
        let k = self.k;
        let [columns, _, _] = self.workload.forward_grid();
        let tile_at = |column, row: Value<'k, u32>| work_tile(&self.workload, row * columns + column);

        let block = |axis| k.special(SpecialRegister::BlockIndex(axis));
        let first = tile_at(block(Axis::X), block(Axis::Y));
        let state = (first.tile, first.key_value_head, Cursor::new(k), state);
        let (_, _, _, state) = k.repeat(state, |iteration, (tile, key_value_head, answers, state)| {
            let state = body(WorkTile { tile, key_value_head }, state);

            let answers = self.claim_full.wait(answers);
            let claim = k.read_cluster_claim(self.claim);
            let next = tile_at(claim.first_block(Axis::X), claim.first_block(Axis::Y));

            // The next answer overwrites this one, so the loads above come first.
            k.proxy_fence();
            self.claim_empty.arrive();

            let state = (next.tile, next.key_value_head, answers, state);
            iteration.exit_when(!claim.has_succeeded(), state);
            state
        });

        state
    }

    /// Splits the key/value head of a tile, which counts the heads of all sequences, into the sequence and the head.
    fn split_head(&self, tile: WorkTile<Value<'k, u32>>) -> [Value<'k, u32>; 2] {
        self.workload.split_head(self.k, tile.key_value_head, self.workload.key_value_heads())
    }

    /// Returns the length of the sequence of a tile, or [`None`] for a causal mask. All warps rely on the same length,
    /// because it determines how many blocks of keys they exchange.
    fn length(&self, tile: WorkTile<Value<'k, u32>>) -> Option<Value<'k, u32>> {
        let [sequence, _] = self.split_head(tile);
        self.lengths.map(|lengths| lengths.offset(sequence).load_invariant())
    }

    /// Returns the number of blocks of keys that a tile visits.
    fn key_blocks(&self, tile: WorkTile<Value<'k, u32>>) -> Value<'k, u32> {
        match self.length(tile) {
            None => key_blocks(tile.tile),
            Some(length) => sequence_key_blocks(tile.tile, length),
        }
    }

    /// Copies the operands of each work tile in the order in which the products need them. Then claims the next tile,
    /// so that the answer arrives while the other warps still work.
    fn load(&self, query_tiles: TensorTiles<'k, BF16, 5>, key_value_tiles: [TensorTiles<'k, BF16, 4>; 2]) {
        let k = self.k;
        let [key_tiles, value_tiles] = key_value_tiles;
        let cursors = (Cursor::released(k), Cursor::released(k), Cursor::released(k));

        let (queries, key_values, claims) = self.for_each_tile(cursors, |tile, (queries, key_values, claims)| {
            let last = self.key_blocks(tile) - 1;
            let key_values = self.load_key_values(key_tiles, tile, last, key_values);
            for stage in 0..STAGES {
                self.load_queries(query_tiles, tile, stage, queries);
            }

            let key_values = self.load_key_values(value_tiles, tile, last, key_values);

            let (_, key_values) = k.repeat((last, key_values), |iteration, (key_block, key_values)| {
                iteration.exit_when(key_block.equal(0), (key_block, key_values));
                let key_block = key_block - 1;
                let key_values = self.load_key_values(key_tiles, tile, key_block, key_values);
                (key_block, self.load_key_values(value_tiles, tile, key_block, key_values))
            });

            let next_claims = self.claim_empty.wait(claims);
            k.when(k.elect(), || {
                self.claim_full.arrive_expecting(16);
                k.request_cluster(self.claim, self.claim_full);
            });

            (queries.next(), key_values, next_claims)
        });

        // Wait until the other warps are done with everything that this warp has requested.
        let _ = self.claim_empty.wait(claims);
        self.key_values.drain(key_values);
        let _ = self.queries_empty.at(1).wait(queries);
    }

    /// Copies the query rows of one stage once the products of the previous work tile are done with the buffer.
    fn load_queries(
        &self,
        tiles: TensorTiles<'k, BF16, 5>,
        tile: WorkTile<Value<'k, u32>>,
        stage: usize,
        empty: Cursor<'k>,
    ) {
        let k = self.k;
        let _ = self.queries_empty.at(stage as u32).wait(empty);
        let full = self.queries_full.at(stage as u32);
        let [sequence, key_value_head] = self.split_head(tile);
        k.when(k.elect(), || {
            full.arrive_expecting(TILE_BYTES);
            for panel in 0..2 {
                let (channel, head, token) =
                    (k.value(panel * PANEL_CHANNELS), k.value(0), first_token(tile.tile, stage as u32));
                let target = self.queries[stage].offset(panel * TILE_VALUES / 2);
                tiles.load([channel, head, token, key_value_head, sequence], target, full);
            }
        });
    }

    /// Copies the keys or values of one block to the next slot of the ring.
    fn load_key_values(
        &self,
        tiles: TensorTiles<'k, BF16, 4>,
        tile: WorkTile<Value<'k, u32>>,
        key_block: Value<'k, u32>,
        empty: Cursor<'k, KEY_VALUE_SLOTS>,
    ) -> Cursor<'k, KEY_VALUE_SLOTS> {
        // TODO(eaplatanios): Accept NaN and infinity in the padding of the values. This needs zeros in its place behind
        //  these copies.
        let k = self.k;
        let next = self.key_values.empty().wait(empty);
        let full = self.key_values.full().slot(empty);
        let [sequence, key_value_head] = self.split_head(tile);
        k.when(k.elect(), || {
            full.arrive_expecting(TILE_BYTES);
            for panel in 0..2 {
                let channel = k.value(panel * PANEL_CHANNELS);
                let target = self.key_values.buffer(empty).offset(panel * TILE_VALUES / 2);
                tiles.load([channel, key_block * TILE_ROWS, key_value_head, sequence], target, full);
            }
        });

        next
    }

    /// Issues the products of all work tiles.
    fn multiply(&self) {
        let k = self.k;
        self.memory.allocate();
        self.tensor_memory_users.join();
        let leader = k.elect();

        let cursors = (Cursor::new(k), Cursor::new(k), Cursor::new(k));
        self.for_each_tile(cursors, |tile, (queries, keys, probabilities)| {
            // Both stages share each block of keys.
            let _ = self.queries_full.at(0).wait(queries);
            let values = self.key_values.full().wait(keys);
            k.tensor_fence(TensorFence::AfterSynchronization);
            self.multiply_scores(leader, 0, keys);
            let _ = self.queries_full.at(1).wait(queries);
            k.tensor_fence(TensorFence::AfterSynchronization);
            self.multiply_scores(leader, 1, keys);
            self.commit(leader, self.key_values.empty().slot(keys));

            // The first product with values replaces the sums of the previous work tile, and the others add to it.
            let state = (self.key_blocks(tile) - 1, k.predicate(false), values, probabilities);
            let state = k.repeat(state, |iteration, state| {
                let (remaining, accumulate, values, probabilities) = state;
                iteration.exit_when(remaining.equal(0), state);

                // The fence for this wait is the first one in `multiply_values`.
                let keys = self.key_values.full().wait(values);
                self.multiply_values(leader, 0, values, probabilities, accumulate);
                let next = self.key_values.full().wait(keys);
                k.tensor_fence(TensorFence::AfterSynchronization);
                self.multiply_scores(leader, 0, keys);
                self.multiply_values(leader, 1, values, probabilities, accumulate);
                self.commit(leader, self.key_values.empty().slot(values));
                self.multiply_scores(leader, 1, keys);
                self.commit(leader, self.key_values.empty().slot(keys));
                (remaining - 1, k.predicate(true), next, probabilities.next())
            });

            for stage in 0..STAGES {
                self.commit(leader, self.queries_empty.at(stage as u32));
            }

            let (_, accumulate, values, probabilities) = state;
            let next = self.key_values.full().wait(values);
            for stage in 0..STAGES {
                self.multiply_values(leader, stage, values, probabilities, accumulate);
                self.commit(leader, self.sums_ready.at(stage as u32));
            }

            self.commit(leader, self.key_values.empty().slot(values));
            (queries.next(), next, probabilities.next())
        });

        // The next block on this processor may allocate as soon as this one has released its columns.
        self.memory.relinquish_permit();
        self.tensor_memory_users.join();
        self.memory.release();
    }

    /// Issues the scores of a stage for the keys in a slot and reports their completion.
    fn multiply_scores(&self, leader: Predicate<'k>, stage: usize, keys: Cursor<'k, KEY_VALUE_SLOTS>) {
        self.issue(leader, Product::Score, stage, keys, 0..STEPS, self.k.predicate(false));
        self.commit(leader, self.scores_ready.at(stage as u32));
    }

    /// Issues the product of the probabilities of a stage with the values in a slot. Each half of the product starts
    /// when its part of the probabilities is in place.
    fn multiply_values(
        &self,
        leader: Predicate<'k>,
        stage: usize,
        values: Cursor<'k, KEY_VALUE_SLOTS>,
        probabilities: Cursor<'k>,
        accumulate: Predicate<'k>,
    ) {
        // After this wait, the first columns hold probabilities and the correction of the sums is complete.
        let _ = self.first_probabilities_ready.at(stage as u32).wait(probabilities);
        self.k.tensor_fence(TensorFence::AfterSynchronization);
        self.issue(leader, Product::Output, stage, values, 0..FIRST_STEPS, accumulate);
        let _ = self.last_probabilities_ready.at(stage as u32).wait(probabilities);
        self.k.tensor_fence(TensorFence::AfterSynchronization);
        self.issue(leader, Product::Output, stage, values, FIRST_STEPS..STEPS, accumulate);
    }

    /// Issues steps of a product. `accumulate` tells whether step 0 adds to the old result or replaces it.
    fn issue(
        &self,
        leader: Predicate<'k>,
        product: Product,
        stage: usize,
        slot: Cursor<'k, KEY_VALUE_SLOTS>,
        steps: Range<u32>,
        accumulate: Predicate<'k>,
    ) {
        let k = self.k;
        let (_, _, contracted) = product.operands();
        let layout = panel_layout(contracted);
        let (left, result) = match product {
            Product::Score => (SharedMatrix::new(self.queries[stage], layout).into(), self.scores[stage]),
            Product::Output => (LeftMatrix::from(self.probabilities[stage]), self.sums[stage]),
        };

        // Keys and values share the ring, so the slot alone selects the right-hand side.
        let right = SharedMatrix::new(self.key_values.buffer(slot), layout).broadcast();
        let shape = MatrixProduct::new(TensorCoreGroup::Block, TILE_ROWS, TILE_ROWS);
        for step in steps {
            let left = left.step(step);
            let right = right.step(step);
            let accumulate = if step == 0 { accumulate } else { k.predicate(true) };
            k.when(leader, || shape.issue(result, left, right, accumulate));
        }
    }

    /// Makes the tensor cores arrive at `barrier` when all products that have been issued so far are complete.
    fn commit(&self, leader: Predicate<'k>, barrier: TransactionBarrier<'k>) {
        self.k.when(leader, || self.memory.commit(barrier));
    }

    /// Computes the probabilities of one row of each work tile.
    fn softmax(&self, formulas: &impl ForwardFormulas) {
        let k = self.k;
        self.tensor_memory_users.join();
        let row = k.special(SpecialRegister::ThreadIndex);
        let stage = k.special(SpecialRegister::WarpIndex) / STAGE_WARPS;

        let cursors = (Cursor::new(k), Cursor::released(k));
        self.for_each_tile(cursors, |tile, (scores, statistics)| {
            let last = self.key_blocks(tile) - 1;
            let visible_keys = match self.length(tile) {
                None => formulas.visible_keys(RowPosition::new(tile.tile, row, last)),
                Some(length) => sequence_visible_keys(length, last + 1).reinterpret(),
            };

            let statistics = self.statistics_empty.at(stage).wait(statistics);
            let cursors = (scores, statistics);
            let (first, cursors) = self.softmax_block(formulas, stage, row, Some(visible_keys), None, cursors);

            let state = (last, first.reference, first.sum, cursors);
            let (_, reference, sum, cursors) = k.repeat(state, |iteration, state| {
                let (remaining, reference, sum, cursors) = state;
                iteration.exit_when(remaining.equal(0), state);
                let previous = Some(RowStatistics { reference, sum });
                let (next, cursors) = self.softmax_block(formulas, stage, row, None, previous, cursors);
                (remaining - 1, next.reference, next.sum, cursors)
            });

            self.factors.offset(row).store(sum);
            self.references.offset(row).store(reference);

            // No access to tensor memory depends on this arrival, so it needs no fence. The correction reads the sum
            // and the reference from shared memory, and it waits for the last product with values itself.
            self.statistics_full.round(0).arrive_unfenced();
            cursors
        });

        // The matrix warp releases the columns behind this barrier.
        k.tensor_fence(TensorFence::BeforeSynchronization);
        self.tensor_memory_users.arrive();
    }

    /// Computes the probabilities of one row for one block of keys. The cursors follow the scores and the statistics.
    ///
    /// The first block of a work tile has `visible_keys` and the others have `previous` statistics.
    fn softmax_block(
        &self,
        formulas: &impl ForwardFormulas,
        stage: Value<'k, u32>,
        row: Value<'k, u32>,
        visible_keys: Option<Value<'k, i32>>,
        previous: Option<RowStatistics<'k>>,
        (scores_cursor, statistics_cursor): (Cursor<'k>, Cursor<'k>),
    ) -> (RowStatistics<'k>, (Cursor<'k>, Cursor<'k>)) {
        let scores_cursor = self.scores_ready.at(stage).wait(scores_cursor);
        self.k.tensor_fence(TensorFence::AfterSynchronization);
        let columns = TensorColumns::select(self.scores, stage);
        let mut scores = (0..4).flat_map(|group| columns.load::<32>(32 * group)).collect::<Vec<_>>();
        if let Some(visible_keys) = visible_keys {
            self.hide(visible_keys, &mut scores);
        }

        let reference = previous.map(|previous| previous.reference);
        let shift = formulas.shift(reference, row_maximum(reference, &scores));
        if let Some(factor) = shift.factor {
            self.factors.offset(row).store(factor);
        }

        // The correction can start before the exponentials. The loads of the scores can still run here, but the
        // correction does not use their columns. It reads sums that a product in front of these scores wrote, so this
        // arrival passes on that the product is complete. The `tcgen05.fence` that PTX shows in front of such an
        // arrival is missing on purpose, because it costs up to 1.3% with 32,768 tokens. The correction has a fence
        // behind the barrier, but PTX does not say whether that is enough, and tests cannot show it.
        self.statistics_full.round(0).arrive_unfenced();

        let pairs = scores.as_chunks::<2>().0.iter().enumerate();
        let probabilities = pairs
            .map(|(index, [first, second])| {
                formulas.probability(is_emulated(2 * index as u32), first.pair(*second), shift.shift)
            })
            .collect::<Vec<_>>();
        self.publish(stage, &probabilities);

        // The correction has to read the factor before the next block of keys replaces it. The sum is not urgent, so it
        // comes after everything that other warps wait for.
        let statistics_cursor = self.statistics_empty.at(stage).wait(statistics_cursor);
        let sum = row_sum(previous.zip(shift.factor).map(|(previous, factor)| previous.sum * factor), &probabilities);
        (RowStatistics { reference: shift.reference, sum }, (scores_cursor, statistics_cursor))
    }

    /// Replaces the scores of a row behind the first `visible_keys` with negative infinity.
    fn hide(&self, visible_keys: Value<'k, i32>, scores: &mut [Value<'k, f32>]) {
        for (group, scores) in scores.chunks_mut(32).enumerate() {
            // Bit `i` tells whether column `i` of the group is visible. The hardware shifts by 32 or more to zero.
            let hidden = (32 * (group as i32 + 1) - visible_keys).maximum(0);
            let visible = self.k.value(u32::MAX) >> hidden.reinterpret::<u32>();
            for (column, score) in scores.iter_mut().enumerate() {
                let is_visible = (visible & (1 << column)).not_equal(0);
                *score = is_visible.select(*score, f32::NEG_INFINITY);
            }
        }
    }

    /// Writes the probabilities of a row to tensor memory in two parts.
    fn publish(&self, stage: Value<'k, u32>, probabilities: &[Value<'k, Pair<f32>>]) {
        let k = self.k;
        let columns = TensorColumns::select(self.probabilities, stage);
        let words = probabilities.iter().map(|pair| round(*pair)).collect::<Vec<_>>();
        let store = |chunk: u32| columns.store::<16>(16 * chunk, words.as_chunks().0[chunk as usize]);

        // PTX shows a `tcgen05.fence` before such arrivals. Both are missing on purpose, because one of them costs as
        // much as both, i.e. about 5%. The order relies on `ptxas`, which makes an arrival wait for the stores in
        // front of it. This is only read from the undocumented control bits of the machine code of 12.9 to 13.4.
        // Tests cannot show that it is right, because the outputs stay equal even without one of the waits. The next
        // scores overwrite these columns after the second arrival, so the loads have to be complete as well.
        (0..3).for_each(store);
        k.wait_for_tensor_loads();
        k.wait_for_tensor_stores();
        self.first_probabilities_ready.at(stage).arrive_unfenced();

        store(3);
        k.wait_for_tensor_stores();
        k.warp_barrier();
        k.when(k.elect(), || self.last_probabilities_ready.at(stage).arrive_unfenced());
    }

    /// Keeps the sums of values consistent with the shifts, and normalizes them at the end of each work tile.
    fn correct(&self, formulas: &impl ForwardFormulas, log_normalizer: Pointer<'k, Global, f32>) {
        let k = self.k;
        self.tensor_memory_users.join();
        let row = k.special(SpecialRegister::ThreadIndex) % TILE_ROWS;

        // The first products of the first work tile replace the sums, so nothing has to be corrected before them.
        for stage in 0..STAGES {
            self.first_probabilities_ready.at(stage as u32).arrive();
        }

        let cursors = (Cursor::new(k), Cursor::released(k));
        let (_, outputs) = self.for_each_tile(cursors, |tile, (sums, outputs)| {
            // The first block of keys has no earlier sums either. The previous work tile has already arrived for it.
            for stage in 0..STAGES {
                self.statistics_full.round(stage as u32).join();
                self.statistics_empty.at(stage as u32).arrive();
            }

            k.repeat(self.key_blocks(tile) - 1, |iteration, remaining| {
                iteration.exit_when(remaining.equal(0), remaining);
                for stage in 0..STAGES {
                    self.correct_sums(formulas, stage, row);
                }

                remaining - 1
            });

            let token = |stage: usize| first_token(tile.tile, stage as u32) + row / HEADS_PER_GROUP;
            let is_token = |stage| self.length(tile).map(|length| token(stage).less_than(length));
            let statistics: [_; STAGES] =
                from_fn(|stage| self.normalize(formulas, stage, row, is_token(stage), sums, outputs));
            for (stage, statistics) in statistics.into_iter().enumerate() {
                let token = token(stage);
                let head = tile.key_value_head * HEADS_PER_GROUP + row % HEADS_PER_GROUP;
                let target = log_normalizer.offset(self.workload.position(Array::LogNormalizer, [head, token]));
                let log_normalizer = formulas.log_normalizer(statistics.reference, statistics.sum);
                target.store(match is_token(stage) {
                    None => log_normalizer,
                    Some(is_token) => is_token.select(log_normalizer, f32::NEG_INFINITY),
                });
            }

            (sums.next(), outputs.next())
        });

        let _ = self.outputs_empty.at(1).wait(outputs);
        self.tensor_memory_users.arrive();
    }

    /// Multiplies the sums of one row by its factor if any row of the warp needs it.
    fn correct_sums(&self, formulas: &impl ForwardFormulas, stage: usize, row: Value<'k, u32>) {
        let k = self.k;
        self.statistics_full.round(stage as u32).join();
        let factor = self.factors.offset(stage as u32 * TILE_ROWS + row).load();
        self.statistics_empty.at(stage as u32).arrive();

        // The softmax has waited for scores that were queued behind the last product with values, so the sums are
        // complete.
        k.when(formulas.needs_correction(factor).any(), || {
            k.tensor_fence(TensorFence::AfterSynchronization);
            for column in (0..CHANNELS).step_by(16) {
                let sums = self.sums[stage].load::<16>(column);
                let sums = sums.as_chunks::<2>().0.iter().flat_map(|[first, second]| {
                    first.pair(*second).mul_rounded(factor.pair(factor), Rounding::NearestEven).unpack()
                });

                let sums = sums.collect::<Vec<_>>();
                self.sums[stage].store::<16>(column, from_fn(|index| sums[index]));
            }

            k.wait_for_tensor_loads();
            k.wait_for_tensor_stores();
            k.tensor_fence(TensorFence::BeforeSynchronization);
        });

        self.first_probabilities_ready.at(stage as u32).arrive();
    }

    /// Writes one normalized row of the output to shared memory and returns the statistics of the row. `is_token` tells
    /// whether the row belongs to a token of its sequence and not to padding, whose output is zero. It is [`None`] if
    /// there is no padding.
    fn normalize(
        &self,
        formulas: &impl ForwardFormulas,
        stage: usize,
        row: Value<'k, u32>,
        is_token: Option<Predicate<'k>>,
        sums: Cursor<'k>,
        outputs: Cursor<'k>,
    ) -> RowStatistics<'k> {
        let k = self.k;
        self.statistics_full.round(stage as u32).join();
        let index = stage as u32 * TILE_ROWS + row;
        let statistics =
            RowStatistics { sum: self.factors.offset(index).load(), reference: self.references.offset(index).load() };
        self.statistics_empty.at(stage as u32).arrive();

        let scale = formulas.row_scale(statistics.sum);
        let _ = self.sums_ready.at(stage as u32).wait(sums);
        let _ = self.outputs_empty.at(stage as u32).wait(outputs);
        k.tensor_fence(TensorFence::AfterSynchronization);

        // Copies to device memory expect the eight chunks in each row of a panel in an order that depends on the row.
        let (row_pairs, chunk_pairs) = (PANEL_CHANNELS / 2, 4);
        let target = self.outputs[stage].cast::<Pair<BF16>>();
        let zeros = Pair::new(BF16::from_bits(0), BF16::from_bits(0));
        for column in (0..CHANNELS).step_by(16) {
            let sums = self.sums[stage].load::<16>(column);
            let words: [_; 8] =
                from_fn(|index| round(formulas.output(sums[2 * index].pair(sums[2 * index + 1]), scale)));
            for (half, words) in words.as_chunks::<4>().0.iter().enumerate() {
                let chunk = (column / 8 + half as u32) % 8;
                let position =
                    row * row_pairs + CudaTensorMapSwizzle::Bytes128.chunk_position(row, chunk) * chunk_pairs;
                let panel = column / PANEL_CHANNELS * (TILE_VALUES / 4);
                target.offset(position).offset(panel).store_vector(words.map(|word| match is_token {
                    None => word,
                    Some(is_token) => is_token.select(word, zeros),
                }));
            }
        }

        // The copy to device memory must see the stores above.
        k.proxy_fence();

        // The first product of the next work tile may now replace the sums.
        k.wait_for_tensor_loads();
        k.tensor_fence(TensorFence::BeforeSynchronization);
        self.first_probabilities_ready.at(stage as u32).arrive();
        self.outputs_full.at(stage as u32).arrive();
        statistics
    }

    /// Copies the output of each work tile to device memory.
    fn store(&self, tiles: TensorTiles<'k, BF16, 5>) {
        let k = self.k;
        self.for_each_tile(Cursor::new(k), |tile, outputs| {
            for stage in 0..STAGES {
                let _ = self.outputs_full.at(stage as u32).wait(outputs);
                let [sequence, key_value_head] = self.split_head(tile);
                k.when(k.elect(), || {
                    for panel in 0..2 {
                        let (channel, token) = (k.value(panel * PANEL_CHANNELS), first_token(tile.tile, stage as u32));
                        let source = self.outputs[stage].offset(panel * TILE_VALUES / 2);
                        tiles.store(source, [channel, k.value(0), token, key_value_head, sequence]);
                    }
                });

                k.commit_bulk_group();
            }

            // The copies of stage 0 are complete when only those of stage 1 remain.
            for stage in 0..STAGES {
                k.wait_for_bulk_reads((STAGES - 1 - stage) as u32);
                self.outputs_empty.at(stage as u32).arrive();
            }

            outputs.next()
        });

        // PTX does not say that copies to device memory complete if the kernel ends before them.
        k.wait_for_bulk_writes(0);
    }
}

/// Returns the assignment of warps and registers.
fn layout() -> WarpLayout<Role> {
    WarpLayout::new()
        .with_role(0..8, Role::Softmax)
        .with_role(8..12, Role::Correction)
        .with_role(12..13, Role::Matrix)
        .with_role(13..14, Role::Store)
        .with_role(14..15, Role::Load)
        .with_role(15..16, Role::Idle)
        .with_initial_registers(128)
        .with_warpgroup_registers([192, 192, 72, 56])
}

/// Returns whether the exponentials of a column are emulated, which holds for 16 of the 128 columns.
const fn is_emulated(column: u32) -> bool {
    matches!(column / 32, 1 | 2) && column % 16 >= 12
}

/// Returns two to the power of `exponents` from additions and multiplications only.
///
/// The hardware has fewer units for `ex2` than for `fma`, so replacing some of the exponentials balances the load.
/// The relative error stays below 1e-4, which the rounding to `BF16` hides. The result for NaN is zero, so the kernel
/// does not report a NaN score in these columns. FlashAttention-4 behaves in the same way.
fn emulated_exp2<'k>(exponents: Value<'k, Pair<f32>>) -> Value<'k, Pair<f32>> {
    let pair = |value| Pair::new(value, value);

    // This is the exponent of zero in the encoding of `f32`. Smaller ones would wrap around.
    let [first, second] = exponents.unpack();
    let exponents = first.maximum(-127.0).pair(second.maximum(-127.0));

    // Next to this number, the spacing of `f32` is one. The sum therefore has the integer part in its low bits.
    let anchor = pair(12_582_912.0);
    let rounded = exponents.add_rounded(anchor, Rounding::Down);
    let integer = rounded.sub_rounded(anchor, Rounding::NearestEven);
    let fraction = exponents.sub_rounded(integer, Rounding::NearestEven);

    let [cubic, quadratic, linear, constant] = POWER_COEFFICIENTS.map(pair);
    let power = fraction.mul_add(cubic, quadratic).mul_add(fraction, linear).mul_add(fraction, constant);

    // An integer that is added to the exponent field multiplies the number by a power of two.
    let (integers, powers) = (rounded.unpack(), power.unpack());
    let [first, second] = from_fn(|index| {
        let bits = (integers[index].reinterpret::<u32>() << 23) + powers[index].reinterpret::<u32>();
        bits.reinterpret::<f32>()
    });

    first.pair(second)
}

/// Returns the arrangement of a tile in shared memory. A product over the channels reads along the rows of a panel,
/// and a product over the keys reads across them.
fn panel_layout(contracted: Dimension) -> SharedMatrixLayout {
    let order = match contracted {
        Dimension::Channels => MatrixOrder::Contracted,
        Dimension::Keys => MatrixOrder::Outer,
    };

    SharedMatrixLayout::new(order, CudaTensorMapSwizzle::Bytes128, TILE_ROWS, CHANNELS)
}

/// Returns the number of keys from the start of a block up to the token of a row, including that token. The row must
/// not come before the block.
fn visible_keys<I: Coordinate>(tiles: Tiles, tile: I, row: I, key_block: I) -> I {
    tile * tiles.forward_tokens() + row / HEADS_PER_GROUP + 1 - key_block * tiles.forward_keys()
}

/// Returns the maximum of a row of scores and of `previous`. Four partial results shorten the chain of dependent
/// instructions, and each instruction takes two more scores.
fn row_maximum<'k>(previous: Option<Value<'k, f32>>, scores: &[Value<'k, f32>]) -> Value<'k, f32> {
    let (first, rest) = scores.as_chunks::<2>().0.split_at(4);
    let mut maxima: [_; 4] = from_fn(|index| {
        let [left, right] = first[index];
        match previous {
            Some(previous) if index == 0 => previous.maximum_of_three(left, right),
            _ => left.maximum(right),
        }
    });

    for (index, [left, right]) in rest.iter().enumerate() {
        maxima[index % 4] = maxima[index % 4].maximum_of_three(*left, *right);
    }

    maxima[0].maximum(maxima[1]).maximum_of_three(maxima[2], maxima[3])
}

/// Returns the sum of a row of probabilities and of `previous`. Four partial results shorten the chain of dependent
/// instructions, and each instruction adds two probabilities.
fn row_sum<'k>(previous: Option<Value<'k, f32>>, probabilities: &[Value<'k, Pair<f32>>]) -> Value<'k, f32> {
    let add = |left: Value<'k, Pair<f32>>, right| left.add_rounded(right, Rounding::NearestEven);
    let (first, rest) = probabilities.split_at(4);
    let mut sums: [_; 4] = from_fn(|index| match previous {
        Some(previous) if index == 0 => add(previous.pair(0.0), first[index]),
        _ => first[index],
    });

    for (index, pair) in rest.iter().enumerate() {
        sums[index % 4] = add(sums[index % 4], *pair);
    }

    let [first, second] = add(add(sums[0], sums[1]), add(sums[2], sums[3])).unpack();
    first + second
}

/// Rounds two values to `BF16`.
fn round<'k>(pair: Value<'k, Pair<f32>>) -> Value<'k, Pair<BF16>> {
    let [first, second] = pair.unpack();
    first.round_pair(second, Rounding::NearestEven)
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashSet;

    use crate::kernels::ptx::attention::graph::Kernel;
    use crate::kernels::ptx::attention::tests::{launch, synthetic};
    use crate::kernels::ptx::attention::workload::ProductMemory;
    use crate::kernels::ptx::targets::Target;

    use super::*;

    /// Returns the workload of the comparison with FlashAttention-4 for one length.
    fn workload(tokens: u32) -> Workload {
        Workload::new(tokens, 32, 8, 128).unwrap()
    }

    /// Changes the queries and the keys of a test.
    type Edit = fn(&mut [[u8; 2]], &mut [[u8; 2]]);

    /// Edit that changes nothing.
    pub(crate) const UNCHANGED: Edit = |_, _| ();

    /// Edit that makes the queries and therefore the scores larger, so that more rows change their shift. Adding to the
    /// exponent field of `BF16`, which starts at bit 7, multiplies by a power of two.
    pub(crate) const LARGER: Edit = |queries, _| {
        for query in queries {
            *query = (u16::from_le_bytes(*query) + (2 << 7)).to_le_bytes();
        }
    };

    /// Rows with special behavior among those that [`check_program`] has compared.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub(crate) struct SpecialRows {
        /// Rows that change their shift after the first block of keys.
        pub(crate) shifted: usize,

        /// Rows whose sum is NaN.
        pub(crate) undefined: usize,
    }

    /// Compares every `step`-th row with attention in `f64`, for reproducible inputs that `edit` has changed.
    /// The workload selects the schedule.
    pub(crate) fn check_program(workload: Workload, step: usize, edit: Edit) -> SpecialRows {
        let mut queries = synthetic(workload.size_bytes(Array::Query) / 2, 1);
        let mut keys = synthetic(workload.size_bytes(Array::Key) / 2, 2);
        let values = synthetic(workload.size_bytes(Array::Value) / 2, 3);
        edit(queries.as_chunks_mut().0, keys.as_chunks_mut().0);

        let inputs = [(Array::Query, queries.clone()), (Array::Key, keys.clone()), (Array::Value, values.clone())];
        let results = [Array::Output, Array::LogNormalizer];
        let kernel = Kernel::Forward;
        let results = launch(
            workload,
            kernel,
            |workload, launcher, arrays| kernel.arguments(workload, launcher, arrays),
            &inputs,
            results,
        );

        let [outputs, normalizers] = results.unwrap();

        let (tokens, heads) = (workload.tokens() as usize, workload.query_heads() as usize);
        let key_value_heads = workload.key_value_heads() as usize;
        let row = |array: &[u8], index: usize| -> [f64; 128] {
            let bytes = &array.as_chunks::<2>().0[index * 128..][..128];
            from_fn(|channel| f64::from(f32::from_le_bytes([0, 0, bytes[channel][0], bytes[channel][1]])))
        };

        let mut rows = SpecialRows { shifted: 0, undefined: 0 };
        for index in (0..tokens * heads).step_by(step) {
            let (token, head) = (index / heads, index % heads);
            let position = format!("token {token} of head {head} for {workload:?}");
            let key_value_row = |key: usize| key * key_value_heads + head / 4;

            let query = row(&queries, index);
            let scores = (0..=token).map(|key| {
                let key = row(&keys, key_value_row(key));
                query.iter().zip(key).map(|(query, key)| query * key).sum::<f64>()
            });

            let scores = scores.collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum = scores.iter().map(|score| (score - maximum).exp()).sum::<f64>();

            // The kernel visits the blocks of keys from the last one to the first.
            let blocks = scores.chunks(workload.tiles().forward_keys() as usize).rev();
            let maxima = blocks.map(|scores| scores.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            let maxima = maxima.collect::<Vec<_>>();
            let increase = f64::from(FlashAttention::MAXIMUM_INCREASE * LN_2);
            rows.shifted += usize::from(maxima[1..].iter().any(|maximum| *maximum > maxima[0] + increase));

            let normalizer = &normalizers.as_chunks::<4>().0[head * tokens + token];
            let normalizer = f64::from(f32::from_le_bytes(*normalizer));
            let actual = row(&outputs, index);
            if sum.is_nan() {
                rows.undefined += 1;
                assert!(normalizer.is_nan(), "{normalizer} is not NaN at {position}");
                assert!(actual.into_iter().all(f64::is_nan), "the output is not NaN at {position}");
                continue;
            }

            let expected = maximum + sum.ln();
            assert!(
                (normalizer - expected).abs() <= 1e-4 + 1e-6 * expected.abs(),
                "{normalizer} is not {expected} at {position}",
            );

            let (mut expected, mut magnitude) = ([0f64; 128], [0f64; 128]);
            for (key, score) in scores.into_iter().enumerate() {
                let probability = (score - maximum).exp() / sum;
                for (channel, value) in row(&values, key_value_row(key)).into_iter().enumerate() {
                    expected[channel] += probability * value;
                    magnitude[channel] += probability * value.abs();
                }
            }

            // The probabilities and the output are rounded to `BF16`, whose relative error is at most 2⁻⁸.
            for channel in 0..128 {
                let bound = 1.1 * 2f64.powi(-8) * (magnitude[channel] + expected[channel].abs());
                let (actual, expected) = (actual[channel], expected[channel]);
                assert!(
                    (actual - expected).abs() <= bound,
                    "{actual} is not {expected} in channel {channel} at {position}",
                );
            }
        }

        rows
    }

    /// Checks equal, hidden and undefined scores for a workload with 512 tokens and one key/value head.
    pub(crate) fn check_special_scores(workload: Workload) {
        // All keys are equal, so all scores of a row are equal too.
        let rows = check_program(workload, 1, |_, keys| {
            let (first, others) = keys.split_at_mut(128);
            others.chunks_mut(128).for_each(|key| key.copy_from_slice(first));
        });

        assert_eq!(rows, SpecialRows { shifted: 0, undefined: 0 });

        // The scores of keys 128 to 160 are negative infinity. Some rows see no other key in their first block.
        let rows = check_program(workload, 1, |queries, keys| {
            queries.chunks_mut(128).for_each(|query| query[0][1] &= 0x7f);
            keys.chunks_mut(128).skip(128).take(33).for_each(|key| key[0] = 0xff80u16.to_le_bytes());
        });

        assert!(rows.shifted >= 33 * 4);
        assert_eq!(rows.undefined, 0);

        // One NaN in key 261 reaches the output and the logarithm of all rows that see this key. Its scores are in
        // column 5, because an emulated exponential of NaN is zero.
        let rows = check_program(workload, 1, |_, keys| keys[261 * 128 + 5] = 0x7fc0u16.to_le_bytes());
        assert_eq!(rows.undefined, (512 - 261) * 4);
    }

    #[test]
    fn test_flash_attention_constants() {
        let coefficients = POWER_COEFFICIENTS;
        assert_eq!(coefficients.map(f32::to_bits), [0x3d9d_f09d, 0x3e69_06a4, 0x3f31_f519, 0x3f80_0000]);

        // The error of the polynomial is small compared with half a unit in the last place of `BF16`, i.e. 2⁻⁸.
        for index in 0..=1024 {
            let x = index as f32 / 1024.0;
            let power = coefficients.into_iter().reduce(|power, coefficient| power.mul_add(x, coefficient)).unwrap();
            assert!((power / x.exp2() - 1.0).abs() < 1e-4);
        }

        let emulated = (0..128).filter(|column| is_emulated(*column)).collect::<Vec<_>>();
        assert_eq!(emulated, [44, 45, 46, 47, 60, 61, 62, 63, 76, 77, 78, 79, 92, 93, 94, 95]);
    }

    #[test]
    fn test_work_tile() {
        // FlashAttention-4 visits (tile, key/value head) in this order.
        let tiles = |tokens, indices: [u32; 6]| {
            indices.map(|index| {
                let tile = work_tile(&workload(tokens), index);
                (tile.tile, tile.key_value_head)
            })
        };

        assert_eq!(tiles(2048, [0, 1, 7, 8, 247, 255]), [(31, 0), (31, 1), (31, 7), (30, 0), (1, 7), (0, 7)]);
        assert_eq!(tiles(8192, [0, 1, 7, 8, 1015, 1023]), [(127, 0), (127, 1), (127, 7), (126, 0), (1, 7), (0, 7)]);
        assert_eq!(tiles(32768, [0, 1, 2, 1023, 1024, 4095]), [(511, 0), (511, 1), (510, 0), (0, 1), (511, 2), (0, 7)]);

        for tokens in [256, 2048, 8192, 32768] {
            let workload = workload(tokens);
            let blocks = workload.forward_grid().into_iter().product::<u32>();
            let visited = (0..blocks).map(|index| work_tile(&workload, index));
            let visited = visited.map(|tile| (tile.tile, tile.key_value_head)).collect::<HashSet<_>>();
            assert_eq!(visited.len(), blocks as usize);
            assert!(visited.into_iter().all(|(tile, head)| tile < tokens / 64 && head < 8));
        }
    }

    #[test]
    fn test_work_tile_with_lengths() {
        // The blocks compute each tile of each head of all sequences once.
        for (tokens, sequences) in [(256, 3), (2048, 5), (8192, 4), (32768, 3)] {
            let workload = workload(tokens).with_lengths(sequences).unwrap();
            let blocks = workload.forward_grid().into_iter().product::<u32>();
            let visited = (0..blocks).map(|index| work_tile(&workload, index));
            let visited = visited.map(|tile| (tile.key_value_head, tile.tile)).collect::<HashSet<_>>();
            assert_eq!(visited.len(), blocks as usize);
            assert!(visited.into_iter().all(|(head, tile)| tile < tokens / 64 && head < 8 * sequences));
        }
    }

    #[test]
    fn test_key_blocks() {
        // The blocks cover all visible keys, and only the last one has hidden keys.
        for tile in 0..512 {
            let last = key_blocks(tile) - 1;
            for row in 0..256 {
                let token = 64 * tile + row / 4;
                assert_eq!(token / 128, last);
                assert_eq!(visible_keys(ProductMemory::TensorMemory.tiles(), tile, row, last), token - 128 * last + 1);
            }
        }
    }

    #[test]
    fn test_sequence_key_blocks() {
        // The blocks cover all tokens of the sequence, and only the last one has padding.
        for length in 0..=512 {
            for tile in 0..8 {
                let blocks = sequence_key_blocks(tile, length);
                if 64 * tile < length {
                    let visible = sequence_visible_keys(length, blocks);
                    assert_eq!((blocks - 1) * 128 + visible, length);
                    assert!((1..=128).contains(&visible));
                } else {
                    assert_eq!(blocks, 1);
                }
            }
        }
    }

    #[test]
    fn test_program() {
        for tokens in [256, 2048, 8192, 32768] {
            let program = program(&workload(tokens)).unwrap().verify(Target::Sm100a).unwrap();

            // FlashAttention-4 launched its kernel with the same resources.
            let resources = program.resources();
            assert_eq!((resources.threads(), resources.blocks_per_cluster()), (512, 1));
            assert_eq!((resources.shared_bytes(), resources.local_bytes()), (232_448, 0));
            assert_eq!(resources.initial_registers(), Some(128));
            assert_eq!(resources.warpgroup_registers(), [192, 192, 72, 56]);

            // Two products before the loop, four in it and two after it, with eight steps each.
            let ptx = program.emit(None).unwrap();
            let count = |instruction: &str| ptx.text().matches(instruction).count();
            assert_eq!(count("tcgen05.mma."), 8 * (2 + 4 + 2));
            assert_eq!(count("clusterlaunchcontrol.try_cancel."), 1);

            // All roles except the idle one read the answer to a claim.
            assert_eq!(count("clusterlaunchcontrol.query_cancel.is_canceled."), 5);
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_program_on_device() {
        for (tokens, key_value_heads) in [(256, 1), (256, 8), (768, 2), (1024, 1)] {
            let workload = Workload::new(tokens, 4 * key_value_heads, key_value_heads, 128).unwrap();
            for edit in [UNCHANGED, LARGER] {
                let rows = check_program(workload, 1, edit);
                assert!(rows.shifted > 0, "no row changes its shift for {workload:?}");
                assert_eq!(rows.undefined, 0);
            }
        }

        // Two sections of 32 key/value heads. The number of query heads and the step have no common divisor.
        let workload = Workload::new(2048, 256, 64, 128).unwrap();
        assert_eq!(workload.forward_section_heads(), 32);
        assert!(check_program(workload, 61, UNCHANGED).shifted > 0);
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_program_on_device_with_special_scores() {
        check_special_scores(Workload::new(512, 4, 1, 128).unwrap());
    }
}
