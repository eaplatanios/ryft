//! Kernel that computes the output and the logarithm of the normalizer of each query row on DGX Spark.
//!
//! [`forward`](super::forward) computes the same on B200. Both kernels share their formulas, but the schedule here is a
//! different one. It started from the one that FlashAttention-4 4.0.0b45 uses on this GPU (see
//! `LICENSE-FLASH-ATTENTION-4`). This is `FlashAttentionForwardSm120` in `flash_attn/cute/flash_fwd_sm120.py`, which
//! takes its kernel from `FlashAttentionForwardSm80` in `flash_attn/cute/flash_fwd.py`.
//!
//! # What Is Different on DGX Spark
//!
//! - There is no tensor memory. The tensor cores work on the registers of a warp, and the result of a product is there
//!   after the instruction. Every warp therefore multiplies for itself, and no role hands scores to another one.
//! - A block has 101,376 bytes of shared memory instead of 232,448. That is enough for six tiles of 16 KiB.
//! - Up to eight warps can have 248 registers for each thread. With nine to twelve warps, only 168 are left.
//!
//! The products alone take about three quarters of the time of FlashAttention-4. The schedule can only save time around
//! them, i.e. in the copies, in the softmax and while a processor waits.
//!
//! # Work of a Block
//!
//! A block owns 32 tokens of the four query heads of one key/value head, i.e. 128 query rows. It visits the blocks of
//! 64 keys from the last visible one down to the first. This is work tile 5, where `n` counts blocks of keys:
//!
//! ```text
//!             n = 0          n = 1          n = 2
//!             keys 0-63      keys 64-127    keys 128-191
//!           ┌──────────────┬──────────────┬──────────────┐
//!   warp 0  │ all visible  │ all visible  │ first 33-36  │  tokens 160-163, four heads each
//!   ...     │ ...          │ ...          │ ...          │
//!   warp 7  │ all visible  │ all visible  │ first 61-64  │  tokens 188-191, four heads each
//!           └──────────────┴──────────────┴──────────────┘
//! ```
//!
//! For every block of keys, a warp computes its 16 rows of
//!
//! ```text
//!   S = Q Kᵀ                   scores, 16 x 64
//!   P = exp2(S log2(e) - s)    probabilities before normalization
//!   O = O · factor + P V       sums of values, 16 x 128
//! ```
//!
//! The shift `s` moves to the maximum of a row only when P would exceed 2⁸ otherwise. Then `factor` converts the
//! earlier sums. All of S, P and O stay in registers.
//!
//! # Roles
//!
//! | Warps | Registers | Task                                                                       |
//! | ----- | --------: | -------------------------------------------------------------------------- |
//! | 0-7   |       155 | Products, softmax and output of 16 rows                                    |
//! | 0     |           | Also starts the copies. It loads three tiles ahead of the one that it used |
//!
//! | Shared Memory          |  Bytes | Contents                                                   |
//! | ---------------------- | -----: | ---------------------------------------------------------- |
//! | Queries, later outputs | 32,768 | 128 rows                                                   |
//! | Ring of four slots     | 65,536 | K(n), V(n), K(n - 1), V(n - 1), ... with 16 KiB for each   |
//! | Barriers               |  1,024 | One for the queries, and two for each slot, before a gap   |
//!
//! # Timeline
//!
//! `S(n)` stands for the scores of key block `n`, and `O(n)` for the product that adds its values. This is a block that
//! visits three blocks of keys:
//!
//! ```text
//!   time ──▶
//!
//!   Copies      Q K2 V2 K1        V1            K0           V0
//!               │  │  │           ▲             ▲            ▲
//!   Warp 0      │  └──│─▶ S(2) ───┴─▶ P(2) O(2) ┴─▶ S(1) ────┴─▶ P(1) O(1) ─▶ S(0) ─▶ P(0) O(0) ─▶ store O
//!   Warps 1-7   └─────┴─▶ S(2) ─────▶ P(2) O(2) ──▶ S(1) ──────▶ P(1) O(1) ─▶ S(0) ─▶ P(0) O(0) ─▶ store O
//! ```
//!
//! - A tile of keys or values belongs to a slot of a [`Pipeline`]. After the last use of a slot, every warp reports
//!   that it is empty. Warp 0 starts the copy of a tile when it has used the one three places in front of it. That slot
//!   has been free for the time of one product, so warp 0 rarely waits for the others.
//! - Only the first visit has hidden keys, so the mask stands in front of the loop.
//! - The loop leaves in its middle, between `O(n)` and `S(n - 1)`. The code of a visit therefore exists only once,
//!   although the scores of the first visit are special.
//! - At the end nobody needs the queries any more. O takes their place, and one thread copies it to device memory.
//!
//! # Order of the Work Tiles
//!
//! With a causal mask the last tokens need the most work. Block 0 has the longest rows, so only short tiles are left
//! when the processors run out of work. See [`work_tile`].
//!
//! # Differences from FlashAttention-4
//!
//! Each step was measured on top of the ones before it, for 2,048, 8,192 and 32,768 tokens with 8 key/value heads.
//! The numbers are the change of the time of the forward pass in percent of FlashAttention-4, where a negative number
//! is a gain. They come from a prototype of this kernel that `ptxas` 13.4.92 assembled.
//!
//! | Step                                                                               |  2,048 |  8,192 | 32,768 |
//! | ---------------------------------------------------------------------------------- | -----: | -----: | -----: |
//! | Bulk copies with tensor maps instead of `cp.async` by all threads                  |   +2.5 |   +1.1 |   +0.7 |
//! | Mask only in the first visit                                                       |   -0.1 |   -0.2 |   +0.4 |
//! | Registers of the keys and values in the order of `mma.sync` (see [`ProductSide`])  |   -1.1 |   -1.0 |   -1.6 |
//! | One block of 128 rows for each processor instead of two of 64, and four slots      |   -3.0 |   -5.3 |   -6.4 |
//! | Longest rows first                                                                 |   -3.7 |   -1.5 |   -0.4 |
//! | O is only multiplied by `factor` if a row of the warp needs it                     |   -1.1 |   -1.8 |   -2.0 |
//!
//! This kernel takes 0.94, 0.92 and 0.91 of the time of FlashAttention-4 for the three lengths, with the handwritten
//! and with the derived formulas.
//!
//! - The two blocks of FlashAttention-4 on a processor each load their own keys and values. One block with twice the
//!   rows needs half of these copies, and the memory of the second one becomes the longer ring.
//! - A warp of its own for the copies was not faster. It also leaves too few registers for the other eight.
//! - The kernel is specialized for whole tiles and a fully causal mask, like the one for B200.

use std::ops::Sub;

use ryft::cuda::kernels::ptx::{
    Axis, BF16, Coordinate, Cursor, Error, Global, KernelBuilder, KernelSignature, MatrixOrder, Pair, Pipeline,
    Pointer, ProductSide, Program, RegisterMatrix, RegisterRows, Rounding, Shared, SharedMatrixLayout, SpecialRegister,
    TensorTiles, TransactionBarrier, Value, WarpLayout,
};
use ryft::cuda::{CudaKernelArgument, CudaKernelLauncher, CudaTensorMapSwizzle};

use super::forward::{FlashAttention, ForwardFormulas, RowPosition};
use super::workload::{Array, Arrays, CHANNELS, HEADS_PER_GROUP, Workload};

/// Warps of a block.
const WARPS: u32 = 8;

/// Query rows of a warp.
const WARP_ROWS: u32 = 16;

/// Query rows of a block.
const ROWS: u32 = WARPS * WARP_ROWS;

/// Query tokens of a block.
const TOKENS: u32 = ROWS / HEADS_PER_GROUP;

/// Keys of a visit.
const KEYS: u32 = 64;

/// Slots that the tiles of keys and values use in turn. [`Block::load_ahead`] relies on this number.
const SLOTS: usize = 4;

/// Registers of each thread, which are the most that a kernel can have.
pub(super) const REGISTERS: u32 = 248;

/// Channels in one row of a tile in shared memory. A tile consists of two panels with 64 channels each.
pub(super) const PANEL_CHANNELS: u32 = CHANNELS / 2;

/// Values in one tile of keys or values.
const TILE_VALUES: u32 = KEYS * CHANNELS;

/// Matrix whose tiles take turns in the ring.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Operand {
    /// Keys.
    Key,

    /// Values.
    Value,
}

/// Returns the position along the tokens of the work tile of a block, where `block` is its first coordinate in the
/// grid. The longest rows come first, so the last blocks to finish are short.
pub(super) fn work_tile<I: Coordinate>(workload: &Workload, block: I) -> I
where
    u32: Sub<I, Output = I>,
{
    let [tiles, _, _] = workload.forward_grid();
    tiles - (block + 1)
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

    let layout = WarpLayout::uniform(WARPS).with_initial_registers(REGISTERS);
    Program::trace(&signature, &layout, |k| {
        let [queries, keys, values, outputs] = maps.map(|map| k.parameter(map));
        let block = Block::new(
            k,
            *workload,
            queries.tiles([PANEL_CHANNELS, HEADS_PER_GROUP, TOKENS, 1, 1]),
            [keys, values].map(|map| map.tiles([PANEL_CHANNELS, KEYS, 1, 1])),
        );

        k.initialize_transaction_barriers();
        let (references, row_sums, sums) = block.attend(formulas);
        let outputs = outputs.tiles([PANEL_CHANNELS, HEADS_PER_GROUP, TOKENS, 1, 1]);
        block.finish(formulas, &references, &row_sums, &sums, outputs, k.parameter(log_normalizer));
        Ok(())
    })
}

/// Returns the arguments of the kernel.
pub(super) fn arguments<'o>(
    workload: &Workload,
    launcher: &CudaKernelLauncher,
    arrays: &Arrays<'o>,
) -> Result<Vec<CudaKernelArgument<'o>>, ryft::cuda::Error> {
    let queries = workload.query_map(HEADS_PER_GROUP, ROWS);
    let keys = workload.key_value_map(KEYS);
    Ok(vec![
        launcher.encode_tensor_map(arrays.get(Array::Query), &queries)?.into(),
        launcher.encode_tensor_map(arrays.get(Array::Key), &keys)?.into(),
        launcher.encode_tensor_map(arrays.get(Array::Value), &keys)?.into(),
        launcher.encode_tensor_map(arrays.get(Array::Output), &queries)?.into(),
        arrays.get(Array::LogNormalizer).into(),
    ])
}

/// Position, buffers and barriers of a block, as each of its warps sees them.
struct Block<'k> {
    /// Builder that records the kernel.
    k: KernelBuilder<'k>,

    /// Shapes of the problem.
    workload: Workload,

    /// Position of the work tile along the tokens.
    tile: Value<'k, u32>,

    /// Key/value head. The block computes the rows of its four query heads.
    key_value_head: Value<'k, u32>,

    /// First of the 16 rows of the executing warp in the work tile.
    first_row: Value<'k, u32>,

    /// Queries in device memory.
    query_tiles: TensorTiles<'k, BF16, 5>,

    /// Keys and values in device memory.
    key_value_tiles: [TensorTiles<'k, BF16, 4>; 2],

    /// Query rows. The normalized output replaces them at the end.
    queries: Pointer<'k, Shared, BF16>,

    /// Reports that the queries have arrived.
    queries_full: TransactionBarrier<'k>,

    /// Ring of tiles for the keys and values in the order in which the products need them. All warps report that a
    /// slot is empty.
    key_values: Pipeline<'k, BF16, SLOTS>,
}

impl<'k> Block<'k> {
    /// Declares the buffers and barriers and computes the position of the block.
    fn new(
        k: KernelBuilder<'k>,
        workload: Workload,
        query_tiles: TensorTiles<'k, BF16, 5>,
        key_value_tiles: [TensorTiles<'k, BF16, 4>; 2],
    ) -> Self {
        // The first multiple of 1,024 bytes behind the barriers is the start of the buffers.
        let queries_full = k.transaction_barrier(1);
        let (full, empty) = (k.transaction_barriers(1), k.transaction_barriers(WARPS));
        Self {
            k,
            workload,
            tile: work_tile(&workload, k.special(SpecialRegister::BlockIndex(Axis::X))),
            key_value_head: k.special(SpecialRegister::BlockIndex(Axis::Y)),
            first_row: k.special(SpecialRegister::WarpIndex) * WARP_ROWS,
            query_tiles,
            key_value_tiles,
            queries: k.shared(ROWS * CHANNELS, 1024),
            queries_full,
            key_values: Pipeline::new(k, TILE_VALUES, 1024, full, empty),
        }
    }

    /// Visits all blocks of keys. Returns the reference and the sum of the probabilities of each row and the sums of
    /// the values, which are not normalized yet.
    fn attend(&self, formulas: &impl ForwardFormulas) -> (RegisterRows<'k>, RegisterRows<'k>, RegisterMatrix<'k, f32>) {
        let k = self.k;
        let last = (self.tile / (KEYS / TOKENS)).reinterpret::<i32>();

        // The first four tiles in the order of the ring are the queries, which have their own buffer, K(last), V(last)
        // and K(last - 1).
        on_loader(k, || self.load_queries());
        let loads = Cursor::released(k);
        let loads = self.load(Operand::Key, last, loads);
        let loads = self.load(Operand::Value, last, loads);
        let loads = self.load(Operand::Key, last - 1, loads);

        let _ = self.queries_full.wait(Cursor::new(k));
        let (scores, uses) = self.scores(Cursor::new(k));
        let loads = self.load_ahead(Operand::Key, last, loads);
        let scores = self.hide(formulas, last, &scores);

        // A row without a previous maximum gets the factor zero for its sums, which are still zero.
        let references = RegisterRows::new(k, WARP_ROWS, f32::NEG_INFINITY);
        let row_sums = RegisterRows::new(k, WARP_ROWS, 0.0);
        let sums = RegisterMatrix::zeros(k, WARP_ROWS, CHANNELS);

        let state = (last, scores, (references, row_sums, sums), uses, loads);
        let (_, _, results, _, _) = k.repeat(state, |iteration, (key_block, scores, results, uses, loads)| {
            let (references, row_sums, sums) = results;
            let maxima = scores
                .reduce_rows(|left, right| left.maximum(right))
                .map(|position, maximum| maximum.maximum(references.at(position)));

            // The three results of `shift` go to separate rows. `ptxas` merges the equal instructions.
            let shift = |position, maximum| formulas.shift(Some(references.at(position)), maximum);
            let factors = maxima.map(|position, maximum| shift(position, maximum).factor().unwrap());
            let shifts = maxima.map(|position, maximum| shift(position, maximum).shift());
            let references = maxima.map(|position, maximum| shift(position, maximum).reference());

            // Like FlashAttention-4 on this GPU, the schedule emulates none of the exponentials.
            let probabilities = scores.map(|position, scores| formulas.probability(false, scores, shifts.at(position)));
            let row_sums = probabilities
                .reduce_rows(|left, right| left + right)
                .map(|position, sum| row_sums.at(position).mul_add(factors.at(position), sum));

            // Behind the branch of `correct`, `ptxas` would generate the conversions once for each of its paths.
            let probabilities = round(&probabilities);
            let sums = self.correct(formulas, &factors, sums);
            let (sums, uses) = self.add_values(&probabilities, sums, uses);
            let loads = self.load_ahead(Operand::Value, key_block, loads);

            let results = (references, row_sums, sums);
            iteration.exit_when(key_block.equal(0), (key_block, scores, results.clone(), uses, loads));

            let (scores, uses) = self.scores(uses);
            let loads = self.load_ahead(Operand::Key, key_block - 1, loads);
            (key_block - 1, scores, results, uses, loads)
        });

        results
    }

    /// Copies the queries of the block to shared memory.
    fn load_queries(&self) {
        let k = self.k;
        let (zero, first_token) = (k.value(0), self.tile * TOKENS);
        self.queries_full.arrive_expecting(2 * ROWS * CHANNELS);
        for panel in 0..2 {
            let start = [k.value(panel * PANEL_CHANNELS), zero, first_token, self.key_value_head, zero];
            self.query_tiles.load(start, self.queries.offset(panel * ROWS * PANEL_CHANNELS), self.queries_full);
        }
    }

    /// Starts the copy of the tile that comes three places after the given one in the ring, i.e. K(n), V(n), K(n - 1),
    /// V(n - 1) and so on. The warps call this function when they have used the given tile.
    fn load_ahead(&self, used: Operand, key_block: Value<'k, i32>, loads: Cursor<'k, SLOTS>) -> Cursor<'k, SLOTS> {
        const { assert!(SLOTS == 4) };
        match used {
            Operand::Key => self.load(Operand::Value, key_block - 1, loads),
            Operand::Value => self.load(Operand::Key, key_block - 2, loads),
        }
    }

    /// Starts the copy of a tile of 64 keys or values on warp 0, unless `key_block` is negative. All warps move the
    /// cursor on, because the loop keeps the same state in each of them.
    fn load(&self, operand: Operand, key_block: Value<'k, i32>, loads: Cursor<'k, SLOTS>) -> Cursor<'k, SLOTS> {
        let k = self.k;
        let is_loader = k.special(SpecialRegister::WarpIndex).equal(0);
        k.when(is_loader & key_block.greater_than_or_equal(0), || {
            let _ = self.key_values.empty().wait(loads);
            k.when(k.elect(), || {
                let full = self.key_values.full().slot(loads);
                let buffer = self.key_values.buffer(loads);
                full.arrive_expecting(2 * TILE_VALUES);
                for panel in 0..2 {
                    let first_key = key_block.reinterpret::<u32>() * KEYS;
                    let start = [k.value(panel * PANEL_CHANNELS), first_key, self.key_value_head, k.value(0)];
                    let tiles = self.key_value_tiles[operand as usize];
                    tiles.load(start, buffer.offset(panel * KEYS * PANEL_CHANNELS), full);
                }
            });
        });

        loads.next()
    }

    /// Reports that the warp has read a slot of the ring for the last time.
    fn release(&self, uses: Cursor<'k, SLOTS>) {
        self.k.warp_barrier();
        self.k.when(self.k.elect(), || self.key_values.empty().slot(uses).arrive());
    }

    /// Waits for a tile of keys and multiplies the queries of the warp by it.
    fn scores(&self, uses: Cursor<'k, SLOTS>) -> (RegisterMatrix<'k, f32>, Cursor<'k, SLOTS>) {
        let next = self.key_values.full().wait(uses);
        let keys = self.key_values.buffer(uses);
        let (query_layout, key_layout) = (channels_layout(ROWS), channels_layout(KEYS));

        let mut scores = RegisterMatrix::zeros(self.k, WARP_ROWS, KEYS);
        for step in 0..key_layout.steps() {
            let queries =
                RegisterMatrix::load(ProductSide::Left, self.queries, query_layout, self.first_row, WARP_ROWS, step);
            let keys = RegisterMatrix::load(ProductSide::Right, keys, key_layout, 0, KEYS, step);
            scores = scores.add_product(&queries, &keys);
        }

        self.release(uses);
        (scores, next)
    }

    /// Replaces the scores of hidden keys by negative infinity.
    fn hide(
        &self,
        formulas: &impl ForwardFormulas,
        key_block: Value<'k, i32>,
        scores: &RegisterMatrix<'k, f32>,
    ) -> RegisterMatrix<'k, f32> {
        scores.map(|position, scores| {
            let row = self.first_row + position.row();
            let visible_keys = formulas.visible_keys(RowPosition::new(self.tile, row, key_block.reinterpret()));
            let (key, [first, second]) = (position.column().reinterpret::<i32>(), scores.unpack());
            let first = key.less_than(visible_keys).select(first, f32::NEG_INFINITY);
            first.pair((key + 1).less_than(visible_keys).select(second, f32::NEG_INFINITY))
        })
    }

    /// Multiplies the earlier sums by their factors, unless no row of the warp needs it.
    fn correct(
        &self,
        formulas: &impl ForwardFormulas,
        factors: &RegisterRows<'k>,
        sums: RegisterMatrix<'k, f32>,
    ) -> RegisterMatrix<'k, f32> {
        let mut is_needed = self.k.predicate(false);
        let _ = factors.map(|_, factor| {
            is_needed = is_needed | formulas.needs_correction(factor);
            factor
        });

        let corrected = || sums.map(|position, sums| sums * factors.at(position).pair(factors.at(position)));
        self.k.when_else(is_needed.any(), corrected, || sums.clone())
    }

    /// Waits for a tile of values and adds its product with the probabilities.
    fn add_values(
        &self,
        probabilities: &RegisterMatrix<'k, BF16>,
        sums: RegisterMatrix<'k, f32>,
        uses: Cursor<'k, SLOTS>,
    ) -> (RegisterMatrix<'k, f32>, Cursor<'k, SLOTS>) {
        let next = self.key_values.full().wait(uses);
        let values = self.key_values.buffer(uses);

        // This product sums over the keys, while the channels are contiguous in memory as in the other product.
        let layout = SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128, CHANNELS, KEYS);
        let mut sums = sums;
        for step in 0..layout.steps() {
            let values = RegisterMatrix::load(ProductSide::Right, values, layout, 0, CHANNELS, step);
            sums = sums.add_product(&probabilities.step(step), &values);
        }

        self.release(uses);
        (sums, next)
    }

    /// Normalizes the output and copies it to device memory through the buffer of the queries. Also stores the
    /// logarithm of the normalizer of each row.
    fn finish(
        &self,
        formulas: &impl ForwardFormulas,
        references: &RegisterRows<'k>,
        row_sums: &RegisterRows<'k>,
        sums: &RegisterMatrix<'k, f32>,
        output_tiles: TensorTiles<'k, BF16, 5>,
        log_normalizer: Pointer<'k, Global, f32>,
    ) {
        let k = self.k;
        let scales = row_sums.map(|_, row_sum| formulas.row_scale(row_sum));
        let outputs = round(&sums.map(|position, sums| formulas.output(sums, scales.at(position))));

        // Each warp overwrites exactly the rows that only it has read.
        k.warp_barrier();
        outputs.store(self.queries, channels_layout(ROWS), self.first_row);

        let first_token = self.tile * TOKENS;
        row_sums
            .map(|position, row_sum| formulas.log_normalizer(references.at(position), row_sum))
            .for_each(|row, logarithm| {
                let row = self.first_row + row;
                let head = self.key_value_head * HEADS_PER_GROUP + row % HEADS_PER_GROUP;
                let position = [head, first_token + row / HEADS_PER_GROUP];
                log_normalizer.offset(self.workload.position(Array::LogNormalizer, position)).store(logarithm);
            });

        // The copy hardware only sees the stores of all warps after a proxy fence and a barrier.
        k.proxy_fence();
        k.block_barrier().join();
        k.when(k.special(SpecialRegister::ThreadIndex).equal(0), || {
            for panel in 0..2 {
                let zero = k.value(0);
                let start = [k.value(panel * PANEL_CHANNELS), zero, first_token, self.key_value_head, zero];
                output_tiles.store(self.queries.offset(panel * ROWS * PANEL_CHANNELS), start);
            }
        });

        // The shared memory of the block has to exist until the copy has read it.
        k.commit_bulk_group();
        k.wait_for_bulk_writes(0);
    }
}

/// Returns the arrangement of a tile with contiguous channels, over which the product sums.
fn channels_layout(rows: u32) -> SharedMatrixLayout {
    SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, rows, CHANNELS)
}

/// Runs `body` on one thread of warp 0, which starts the copies.
pub(super) fn on_loader(k: KernelBuilder, body: impl FnOnce()) {
    k.when(k.special(SpecialRegister::WarpIndex).equal(0), || k.when(k.elect(), body));
}

/// Rounds a matrix to `BF16`.
pub(super) fn round<'k>(matrix: &RegisterMatrix<'k, f32>) -> RegisterMatrix<'k, BF16> {
    matrix.map(|_, pair: Value<'k, Pair<f32>>| {
        let [first, second] = pair.unpack();
        first.round_pair(second, Rounding::NearestEven)
    })
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashSet;

    use ryft::cuda::kernels::ptx::Target;

    use crate::forward::tests::{LARGER, SpecialRows, UNCHANGED, check_program, check_special_scores};

    use super::*;

    /// Returns a workload for DGX Spark.
    fn workload(tokens: u32, key_value_heads: u32) -> Workload {
        Workload::for_target(Target::Sm121, tokens, 4 * key_value_heads, key_value_heads, 128).unwrap()
    }

    /// Returns the order of the instructions that prevent races in shared memory, with one letter for each: `B` for a
    /// barrier of the block, `W` for one of a warp, `s` for a store of a matrix, and `e` for a report that a slot is
    /// empty. Neighboring stores, reports and warp barriers count once.
    ///
    /// Tests compare this order, because a run rarely notices that a barrier is missing.
    pub(crate) fn synchronization(ptx: &str) -> String {
        let letters = [("bar.sync", 'B'), ("bar.warp", 'W'), ("stmatrix", 's'), ("mbarrier.arrive.shared", 'e')];
        let mut order = String::new();
        for line in ptx.lines() {
            let letter = letters.iter().find(|(instruction, _)| line.contains(instruction)).map(|(_, letter)| *letter);
            order.extend(letter.filter(|letter| *letter == 'B' || !order.ends_with(*letter)));
        }
        order
    }

    #[test]
    fn test_constants() {
        let tiles = workload(2048, 8).tiles();
        assert_eq!((tiles.forward_rows(), tiles.forward_tokens(), tiles.forward_keys()), (ROWS, TOKENS, KEYS));
    }

    #[test]
    fn test_work_tile() {
        assert_eq!([0, 1, 63].map(|block| work_tile(&workload(2048, 8), block)), [63, 62, 0]);
        for tokens in [64, 192, 2048, 32768] {
            let workload = workload(tokens, 8);
            let tiles = (0..tokens / TOKENS).map(|block| work_tile(&workload, block)).collect::<HashSet<_>>();
            assert_eq!(tiles, (0..tokens / TOKENS).collect());
        }
    }

    #[test]
    fn test_program() {
        for tokens in [64, 192, 2048, 8192, 32768] {
            let program = program(&workload(tokens, 8)).unwrap().verify(Target::Sm121).unwrap();
            let resources = program.resources();
            assert_eq!((resources.threads(), resources.blocks_per_cluster()), (256, 1));
            assert_eq!((resources.shared_bytes(), resources.local_bytes()), (99_328, 0));
            assert_eq!(resources.initial_registers(), Some(REGISTERS));

            let ptx = program.emit(None).unwrap();
            let count = |instruction: &str| ptx.text().matches(instruction).count();

            // The scores need eight steps with eight products of 16 x 8 values. They are in front of the loop and in
            // it. The output needs four steps with 16 products and is only in the loop.
            assert_eq!(count("mma.sync."), 2 * 8 * 8 + 4 * 16);

            // The warps initialize the barriers. A warp then reports a slot as empty only after all of its threads have
            // read it, and the last barrier of the warps separates its loads of the queries from its stores of O.
            assert_eq!(synchronization(ptx.text()), format!("B{}WsB", "We".repeat(3)));

            // Each copy has two panels. The queries, three tiles and the first one of `Block::load_ahead` come before
            // the loop, two tiles are in it, and the output follows.
            assert_eq!(count("cp.async.bulk.tensor."), 2 * (1 + 3 + 1 + 2 + 1));
        }
    }

    #[test]
    #[ignore = "requires a DGX Spark and `ptxas`"]
    fn test_program_on_device() {
        for (tokens, key_value_heads) in [(192, 2), (256, 8), (768, 2), (1024, 1)] {
            for edit in [UNCHANGED, LARGER] {
                let rows = check_program(workload(tokens, key_value_heads), 1, edit);
                assert!(rows.shifted > 0, "no row changes its shift for {tokens} tokens");
                assert_eq!(rows.undefined, 0);
            }
        }

        // With 64 tokens there is only one block of keys, so no row changes its shift.
        assert_eq!(check_program(workload(64, 1), 1, LARGER), SpecialRows { shifted: 0, undefined: 0 });

        // The number of query heads and the step have no common divisor.
        assert!(check_program(workload(2048, 64), 61, UNCHANGED).shifted > 0);
    }

    #[test]
    #[ignore = "requires a DGX Spark and `ptxas`"]
    fn test_program_on_device_with_special_scores() {
        check_special_scores(workload(512, 1));
    }
}
