//! Kernel that computes the cotangents of the queries, keys and values on DGX Spark.
//!
//! [`backward`](super::backward) computes the same on B200. Both kernels share their formulas, but the schedule here is
//! a different one. It started from the one that FlashAttention-4 4.0.0b45 uses on this GPU (see
//! `LICENSE-FLASH-ATTENTION-4`). This is `FlashAttentionBackwardSm120` in `flash_attn/cute/flash_bwd_sm120.py`, which
//! takes its kernel from `FlashAttentionBackwardSm80` in `flash_attn/cute/flash_bwd.py`.
//! Read [`forward_registers`](super::forward_registers) first. It explains what is different on this GPU, and how the
//! warps multiply matrices and pass tiles on.
//!
//! # Work of a Block
//!
//! A block owns 64 keys of one key/value head and all four query heads that use them. It visits tiles of 16 tokens,
//! i.e. 64 query rows, from the end of the sequence down to its own keys. This is the block with key tile 1 of a
//! sequence of 256 tokens, where `t` counts visits:
//!
//! ```text
//!   query tile    0   1   2   3 │ 4    5    6    7   │ 8   9   10  11  12  13  14  15
//!                 all hidden    │ some keys hidden   │ all visible
//!                 no visit      │ t=11 t=10 t=9  t=8 │ t=7 t=6 t=5 t=4 t=3 t=2 t=1 t=0
//! ```
//!
//! For every visit, the block computes
//!
//! ```text
//!   S  = Q Kᵀ                   scores, 64 x 64
//!   P  = exp2(S log2(e) - n)    probabilities. `n` comes from the preprocess kernel
//!   dP = dO Vᵀ                  products of the output cotangents and the values
//!   dS = P (dP - r)             cotangents of the scores. The row sum `r` comes from the preprocess kernel, too
//!   dV = dV + Pᵀ dO             64 x 128
//!   dK = dK + dSᵀ Q             64 x 128
//!   dQ = dS K                   64 x 128, added to the accumulator in `F32`
//! ```
//!
//! No other block has the same keys, so dK and dV stay in registers and leave once, rounded to `BF16`. Only dQ needs an
//! accumulator, and with it the helper kernels that clear and convert it.
//!
//! # Roles
//!
//! All eight warps do the same work on other parts of the matrices. `w` is the index of a warp:
//!
//! | Matrix   | Part of Warp `w`                                         | In          |
//! | -------- | -------------------------------------------------------- | ----------- |
//! | S, P, dP | Query rows `16 * (w % 4)..`, keys `32 * (w / 4)..`       | Registers   |
//! | P, dS    | The same part, for the products that need it transposed  | Shared      |
//! | dV       | Keys `16 * w..` for warps 0-3                            | Registers   |
//! | dK       | Keys `16 * (w - 4)..` for warps 4-7                      | Registers   |
//! | dQ       | Query rows `16 * (w % 4)..`, channels `64 * (w / 4)..`   | Registers   |
//!
//! Warp 0 also starts the copies. A visit has 160 `mma.sync` in every warp, so no warp waits long for another one.
//!
//! | Shared Memory          |  Bytes | Contents                                               |
//! | ---------------------- | -----: | ------------------------------------------------------ |
//! | V and K, later dV, dK  | 32,768 | 64 keys with 128 channels each                         |
//! | Ring of three slots    | 49,152 | Q(t), dO(t), Q(t + 1), ... with 16 KiB for each        |
//! | P and dS               | 16,384 | `BF16`, each as two matrices with 32 keys              |
//! | Barriers               |  1,024 | One for the keys and values, two for each slot, a gap  |
//!
//! # Timeline
//!
//! This is one visit. `+` marks the additions of the previous dQ to the accumulator:
//!
//! ```text
//!   time ──▶
//!
//!   Copies                                                              dO(t + 1), Q(t + 2)
//!                                                                       ▲
//!   Warps 0-3   S + ─▶ P ─▶ dP ─▶ dS ─▶ ║ store P, dS ║ ─▶ dV += Pᵀ dO ─┴─▶ dQ = dS K ─▶ next visit
//!   Warps 4-7   S + ─▶ P ─▶ dP ─▶ dS ─▶ ║ store P, dS ║ ─▶ dK += dSᵀ Q ─┴─▶ dQ = dS K ─▶ next visit
//! ```
//!
//! - The double lines are barriers of the block. Before the first one, another warp may still read P and dS of the
//!   previous visit. After the second one, all parts of the new matrices are there.
//! - A thread adds 32 values of dQ in each visit. Together they would fill the queue of the memory unit, and the warp
//!   would wait. Instead, four of them go in front of each step of the next S.
//! - All blocks of a head start at the end of the sequence. They need the same query tiles at the same time and find
//!   them in the L2 cache. See [`query_tile`].
//! - Only the last four visits have hidden keys, so they are a second loop with a mask.
//!
//! # Differences from FlashAttention-4
//!
//! Each step was measured on top of the ones before it, for 2,048, 8,192 and 32,768 tokens with 8 key/value heads.
//! The numbers are the time of the backward pass with all of its helper kernels relative to FlashAttention-4. They come
//! from a prototype of this kernel that `ptxas` 13.4.92 assembled.
//!
//! | Step                                                                          | 2,048 | 8,192 | 32,768 |
//! | ----------------------------------------------------------------------------- | ----: | ----: | -----: |
//! | A block owns its keys for all four query heads, so dK and dV need no helpers  | 0.936 | 0.907 |  0.952 |
//! | Additions to the accumulator between the products of the next visit           | 0.912 | 0.875 |  0.895 |
//! | Visits from the end of the sequence                                           | 0.837 | 0.863 |  0.882 |
//!
//! The backward pass of this example takes 0.84, 0.87 and 0.90 of the time of FlashAttention-4 for the three lengths,
//! and the forward and backward pass together 0.86, 0.88 and 0.90, with the handwritten and with the derived formulas.
//!
//! - FlashAttention-4 has one block for each query head. Four blocks then add to the same dK and dV, which need an
//!   accumulator, two kernels that clear it and two that convert it.
//! - The order of the last two steps matters. When all blocks visit the same tile, they also add to the same part of
//!   the accumulator. With 8,192 tokens, this only pays off when the additions are spread.
//! - The kernel is specialized for whole tiles and a fully causal mask, like the one for B200.

use std::array::from_fn;
use std::ops::Sub;

use ryft::cuda::kernels::ptx::{
    Axis, BF16, Coordinate, Cursor, Error, Global, KernelBuilder, KernelSignature, MatrixOrder, Pipeline, Pointer,
    PointerParameter, ProductSide, Program, RegisterMatrix, RegisterRows, Shared, SharedMatrixLayout, SpecialRegister,
    TensorMapParameter, TensorTiles, TransactionBarrier, Value, WarpLayout,
};
use ryft::cuda::{CudaKernelArgument, CudaKernelLauncher, CudaTensorMapSwizzle};

use super::backward::{BackwardFormulas, FlashAttention, ScorePosition, masked_visits, query_accumulator_tile, visits};
use super::backward::{key_value_head, statistics_row};
use super::forward_registers::{PANEL_CHANNELS, REGISTERS, on_loader, round};
use super::workload::{Array, Arrays, CHANNELS, HEADS_PER_GROUP, Workload};

/// Warps of a block.
const WARPS: u32 = 8;

/// Warps that share the query rows, and also the warps that share the keys of dV or of dK.
const ROW_WARPS: u32 = WARPS / 2;

/// Query rows of a warp, and also the keys for which it computes dV or dK.
const WARP_ROWS: u32 = 16;

/// Query rows of a visit.
const ROWS: u32 = ROW_WARPS * WARP_ROWS;

/// Query tokens of a visit.
const TOKENS: u32 = ROWS / HEADS_PER_GROUP;

/// Keys of a block.
const KEYS: u32 = 64;

/// Keys for which a warp computes scores.
const WARP_KEYS: u32 = KEYS / 2;

/// Slots that the tiles of queries and output cotangents use in turn. [`Block::visit`] relies on this number.
const SLOTS: usize = 3;

/// Values in one tile of queries, output cotangents, keys or values.
const TILE_VALUES: u32 = KEYS * CHANNELS;

/// Values in P or dS for half of the keys. They have the layout of [`scores_layout`].
const HALF_VALUES: u32 = ROWS * WARP_KEYS;

/// Values of dQ that a thread computes in each visit.
const UPDATES: usize = (ROWS * CHANNELS / (WARPS * 32)) as usize;

/// Values that each thread adds to the accumulator in front of one step of a product.
const STEP_UPDATES: usize = 4;

/// Returns the tile of query rows of a visit. All blocks of a head start at the end of the sequence, so they need the
/// same tiles at the same time and find them in the L2 cache.
pub(super) fn query_tile<I: Coordinate>(workload: &Workload, visit: I) -> I
where
    u32: Sub<I, Output = I>,
{
    let tiles = workload.rows() / workload.tiles().backward_rows();
    tiles - (visit + 1)
}

/// Traces the kernel with the formulas of FlashAttention-4.
pub(super) fn program(workload: &Workload) -> Result<Program, Error> {
    schedule(workload, &FlashAttention::new(workload))
}

/// Traces the schedule with the given elementwise formulas.
pub(super) fn schedule(workload: &Workload, formulas: &impl BackwardFormulas) -> Result<Program, Error> {
    let mut signature = KernelSignature::new("attention_backward");
    let parameters = Parameters::new(&mut signature);
    let layout = WarpLayout::uniform(WARPS).with_initial_registers(REGISTERS);
    Program::trace(&signature, &layout, |k| {
        let block = Block::new(k, *workload, parameters);
        k.initialize_transaction_barriers();

        let sums = block.attend(formulas);
        block.finish(&sums, [parameters.value_cotangent, parameters.key_cotangent]);
        Ok(())
    })
}

/// Returns the arguments of the kernel.
pub(super) fn arguments<'o>(
    workload: &Workload,
    launcher: &CudaKernelLauncher,
    arrays: &Arrays<'o>,
) -> Result<Vec<CudaKernelArgument<'o>>, ryft::cuda::Error> {
    let (queries, keys) = (workload.query_map(HEADS_PER_GROUP, ROWS), workload.key_value_map(KEYS));
    let maps = [
        (Array::Query, &queries),
        (Array::OutputCotangent, &queries),
        (Array::Key, &keys),
        (Array::Value, &keys),
        (Array::KeyCotangent, &keys),
        (Array::ValueCotangent, &keys),
    ];

    let pointers = [Array::RowNormalizer, Array::RowSum, Array::QueryAccumulator];
    let maps = maps.iter().map(|(array, map)| Ok(launcher.encode_tensor_map(arrays.get(*array), map)?.into()));
    maps.chain(pointers.map(|array| Ok(arrays.get(array).into()))).collect()
}

/// Parameters of the kernel in the order of [`arguments`].
#[derive(Copy, Clone, Debug)]
struct Parameters {
    /// Queries.
    query: TensorMapParameter,

    /// Cotangent of the output.
    output_cotangent: TensorMapParameter,

    /// Keys.
    key: TensorMapParameter,

    /// Values.
    value: TensorMapParameter,

    /// Cotangent of the keys.
    key_cotangent: TensorMapParameter,

    /// Cotangent of the values.
    value_cotangent: TensorMapParameter,

    /// Logarithm of the normalizer of each row in base two.
    row_normalizer: PointerParameter<f32>,

    /// Sum of the output times its cotangent for each row.
    row_sum: PointerParameter<f32>,

    /// Accumulator of the query cotangent.
    query_accumulator: PointerParameter<f32>,
}

impl Parameters {
    /// Declares the parameters.
    fn new(signature: &mut KernelSignature) -> Self {
        Self {
            query: signature.tensor_map("query"),
            output_cotangent: signature.tensor_map("output_cotangent"),
            key: signature.tensor_map("key"),
            value: signature.tensor_map("value"),
            key_cotangent: signature.tensor_map("key_cotangent"),
            value_cotangent: signature.tensor_map("value_cotangent"),
            row_normalizer: signature.pointer("row_normalizer", 4),
            row_sum: signature.pointer("row_sum", 4),
            query_accumulator: signature.pointer("query_accumulator", 16),
        }
    }
}

/// Matrix whose tiles take turns in the ring.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Operand {
    /// Queries.
    Query,

    /// Cotangent of the output.
    OutputCotangent,
}

/// Part of dQ from one visit that the next visit adds to the accumulator.
type Updates<'k> = ([Value<'k, f32>; UPDATES], Pointer<'k, Global, f32>);

/// State of a warp between two visits.
type State<'k> = (Value<'k, u32>, RegisterMatrix<'k, f32>, Cursor<'k, SLOTS>, Cursor<'k, SLOTS>, Updates<'k>);

/// Position, buffers and barriers of a block, as each of its warps sees them.
struct Block<'k> {
    /// Builder that records the kernel.
    k: KernelBuilder<'k>,

    /// Shapes of the problem.
    workload: Workload,

    /// Tile of 64 keys that the block owns.
    key_tile: Value<'k, u32>,

    /// Row axis, which interleaves the four query heads of one key/value head.
    row_head: Value<'k, u32>,

    /// Number of visits of the block.
    visits: Value<'k, u32>,

    /// Index of the 16 rows of the warp among those of the four warps that share its other part.
    quarter: Value<'k, u32>,

    /// Zero for the first four warps and one for the others. It selects the keys, channels and results of the warp.
    half: Value<'k, u32>,

    /// Queries and output cotangents in device memory.
    query_tiles: [TensorTiles<'k, BF16, 5>; 2],

    /// Values and keys in device memory.
    value_key_tiles: [TensorTiles<'k, BF16, 4>; 2],

    /// Logarithm of the normalizer of each row in base two.
    row_normalizers: Pointer<'k, Global, f32>,

    /// Sum of the output times its cotangent for each row.
    row_sums: Pointer<'k, Global, f32>,

    /// Accumulator of the query cotangent.
    query_accumulator: Pointer<'k, Global, f32>,

    /// Values and keys. Their cotangents replace them at the end.
    values_keys: Pointer<'k, Shared, BF16>,

    /// Rounded probabilities, followed by the cotangents of the scores.
    score_matrices: Pointer<'k, Shared, BF16>,

    /// Reports that the values and keys have arrived.
    values_keys_full: TransactionBarrier<'k>,

    /// Ring of tiles for the queries and output cotangents in the order in which the products need them. All warps
    /// report that a slot is empty.
    queries: Pipeline<'k, BF16, SLOTS>,
}

impl<'k> Block<'k> {
    /// Declares the buffers and barriers and computes the position of the block.
    fn new(k: KernelBuilder<'k>, workload: Workload, parameters: Parameters) -> Self {
        let key_tile = k.special(SpecialRegister::BlockIndex(Axis::X));
        let warp = k.special(SpecialRegister::WarpIndex);
        let query_box = [PANEL_CHANNELS, HEADS_PER_GROUP, TOKENS, 1, 1];

        // The first multiple of 1,024 bytes behind the barriers is the start of the buffers.
        let values_keys_full = k.transaction_barrier(1);
        let (full, empty) = (k.transaction_barriers(1), k.transaction_barriers(WARPS));
        Self {
            k,
            workload,
            key_tile,
            row_head: k.special(SpecialRegister::BlockIndex(Axis::Y)),
            visits: visits(&workload, key_tile),
            quarter: warp % ROW_WARPS,
            half: warp / ROW_WARPS,
            query_tiles: [parameters.query, parameters.output_cotangent].map(|map| k.parameter(map).tiles(query_box)),
            value_key_tiles: [parameters.value, parameters.key]
                .map(|map| k.parameter(map).tiles([PANEL_CHANNELS, KEYS, 1, 1])),
            row_normalizers: k.parameter(parameters.row_normalizer),
            row_sums: k.parameter(parameters.row_sum),
            query_accumulator: k.parameter(parameters.query_accumulator),
            values_keys: k.shared(2 * TILE_VALUES, 1024),
            queries: Pipeline::new(k, TILE_VALUES, 1024, full, empty),
            score_matrices: k.shared(4 * HALF_VALUES, 1024),
            values_keys_full,
        }
    }

    /// Visits all tiles of query rows. Returns 16 rows of dV on the first four warps and of dK on the others.
    fn attend(&self, formulas: &impl BackwardFormulas) -> RegisterMatrix<'k, f32> {
        let k = self.k;
        self.load_values_keys();
        let first = k.value(0);
        let loads = self.load(Operand::Query, first, Cursor::released(k));
        let loads = self.load(Operand::OutputCotangent, first, loads);
        let loads = self.load(Operand::Query, first + 1, loads);
        let _ = self.values_keys_full.wait(Cursor::new(k));

        // The first visit has no earlier part of dQ, so it adds zeros to its own tile.
        let updates = ([k.value(0.0); UPDATES], self.accumulator(query_tile(&self.workload, first)));
        let sums = RegisterMatrix::zeros(k, WARP_ROWS, CHANNELS);
        let mut state: State<'k> = (first, sums, Cursor::new(k), loads, updates);

        // The visits to the tokens of the keys are the last ones.
        let unmasked_visits = self.visits - masked_visits(&self.workload);
        for (is_masked, end) in [(false, unmasked_visits), (true, self.visits)] {
            state = k.repeat(state, |iteration, state| {
                iteration.exit_when(state.0.equal(end), state.clone());
                self.visit(formulas, is_masked, state)
            });
        }

        let (_, sums, _, _, (updates, accumulator)) = state;
        for (index, update) in (0..).zip(updates) {
            accumulator.offset(index * WARPS * 32).atomic_add(update);
        }

        sums
    }

    /// Computes the contributions of one tile of query rows. If `is_masked` is false, all of its keys are visible.
    fn visit(
        &self,
        formulas: &impl BackwardFormulas,
        is_masked: bool,
        (visit, sums, queries, loads, updates): State<'k>,
    ) -> State<'k> {
        let k = self.k;
        let tile = query_tile(&self.workload, visit);
        let [values, keys] = self.values_keys();

        // The statistics are on their way while the first product runs.
        let cotangents = self.queries.full().wait(queries);
        let first_row = statistics_row(&self.workload, self.row_head, tile);
        let [normalizers, row_sums] = [self.row_normalizers, self.row_sums].map(|statistics| {
            RegisterRows::new(k, WARP_ROWS, 0.0).map(|position, _| {
                // With another order of these sums, the kernel took 2% more time for 8,192 tokens.
                statistics.offset(first_row + (self.quarter * WARP_ROWS + position.row())).load()
            })
        });

        let mut scores = self.multiply_rows(queries, keys, Some(updates));
        if is_masked {
            scores = self.hide(formulas, tile, &scores);
        }

        let probabilities = scores.map(|position, scores| {
            let normalizer = normalizers.at(position);
            formulas.probability(scores, normalizer.pair(normalizer))
        });

        let next = self.queries.full().wait(cotangents);
        let products = self.multiply_rows(cotangents, values, None);

        // Both matrices have the same shape, so their pairs come in the same order.
        let mut pairs = Vec::new();
        probabilities.for_each(|_, pair| pairs.push(pair));
        let mut pairs = pairs.into_iter();
        let score_cotangents = products.map(|position, products| {
            let row_sum = row_sums.at(position);
            formulas.score_cotangent(pairs.next().unwrap(), products, row_sum.pair(row_sum))
        });

        // Other warps may still read the matrices of the previous visit.
        let matrices = [round(&probabilities), round(&score_cotangents)];
        k.block_barrier().join();
        for (matrix, buffer) in matrices.iter().zip([self.probabilities(), self.score_cotangents()]) {
            let layout = scores_layout(MatrixOrder::Contracted);
            matrix.store(buffer.offset(self.half * HALF_VALUES), layout, self.quarter * WARP_ROWS);
        }
        k.block_barrier().join();

        let sums = self.add_key_products(sums, queries, cotangents);
        k.warp_barrier();
        for cursor in [queries, cotangents] {
            k.when(k.elect(), || self.queries.empty().slot(cursor).arrive());
        }

        // With three slots, the queries of the next visit are already there or on their way.
        const { assert!(SLOTS == 3) };
        let loads = self.load(Operand::OutputCotangent, visit + 1, loads);
        let loads = self.load(Operand::Query, visit + 2, loads);

        let mut values = Vec::with_capacity(UPDATES);
        self.query_cotangents().for_each(|_, pair| values.extend(pair.unpack()));
        let updates = (from_fn(|index| values[index]), self.accumulator(tile));
        (visit + 1, sums, next, loads, updates)
    }

    /// Returns the buffers of the values and of the keys.
    fn values_keys(&self) -> [Pointer<'k, Shared, BF16>; 2] {
        [0, 1].map(|index| self.values_keys.offset(index * TILE_VALUES))
    }

    /// Returns the buffer of the probabilities.
    fn probabilities(&self) -> Pointer<'k, Shared, BF16> {
        self.score_matrices
    }

    /// Returns the buffer of the cotangents of the scores.
    fn score_cotangents(&self) -> Pointer<'k, Shared, BF16> {
        self.score_matrices.offset(2 * HALF_VALUES)
    }

    /// Returns the first value of the thread in a tile of the query accumulator. Its other values follow at a distance
    /// of one value for each thread of the block. See [`TileOrder::Fragment`](super::postprocess::TileOrder::Fragment).
    fn accumulator(&self, query_tile: Value<'k, u32>) -> Pointer<'k, Global, f32> {
        let tile = query_accumulator_tile(&self.workload, self.row_head, query_tile);
        self.query_accumulator.offset(tile * TILE_VALUES + self.k.special(SpecialRegister::ThreadIndex))
    }

    /// Copies the values and keys of the block to shared memory.
    fn load_values_keys(&self) {
        let k = self.k;
        on_loader(k, || {
            self.values_keys_full.arrive_expecting(4 * TILE_VALUES);
            let head = key_value_head(&self.workload, self.row_head);
            for (tiles, buffer) in self.value_key_tiles.into_iter().zip(self.values_keys()) {
                for panel in 0..2 {
                    let start = [k.value(panel * PANEL_CHANNELS), self.key_tile * KEYS, head, k.value(0)];
                    tiles.load(start, buffer.offset(panel * KEYS * PANEL_CHANNELS), self.values_keys_full);
                }
            }
        });
    }

    /// Starts the copy of a tile on warp 0 if the block has this visit. All warps move the cursor on, because the loop
    /// keeps the same state in each of them.
    fn load(&self, operand: Operand, visit: Value<'k, u32>, loads: Cursor<'k, SLOTS>) -> Cursor<'k, SLOTS> {
        let k = self.k;
        let is_loader = k.special(SpecialRegister::WarpIndex).equal(0);
        k.when(is_loader & visit.less_than(self.visits), || {
            let _ = self.queries.empty().wait(loads);
            k.when(k.elect(), || {
                let (full, buffer) = (self.queries.full().slot(loads), self.queries.buffer(loads));
                let first_token = query_tile(&self.workload, visit) * TOKENS;
                full.arrive_expecting(2 * TILE_VALUES);
                for panel in 0..2 {
                    let start = [k.value(panel * PANEL_CHANNELS), k.value(0), first_token, self.row_head, k.value(0)];
                    let tiles = self.query_tiles[operand as usize];
                    tiles.load(start, buffer.offset(panel * ROWS * PANEL_CHANNELS), full);
                }
            });
        });

        loads.next()
    }

    /// Multiplies the query rows of the warp in the slot `rows` by the transpose of its half of `keys`, which are the
    /// keys or the values. Adds `updates` to the accumulator between the steps.
    fn multiply_rows(
        &self,
        rows: Cursor<'k, SLOTS>,
        keys: Pointer<'k, Shared, BF16>,
        updates: Option<Updates<'k>>,
    ) -> RegisterMatrix<'k, f32> {
        let layout = tile_layout(MatrixOrder::Contracted);
        const { assert!(UPDATES == STEP_UPDATES * (CHANNELS / 16) as usize) };

        let (rows, first_row) = (self.queries.buffer(rows), self.quarter * WARP_ROWS);
        let mut product = RegisterMatrix::zeros(self.k, WARP_ROWS, WARP_KEYS);
        for step in 0..layout.steps() {
            if let Some((values, accumulator)) = &updates {
                let first = step as usize * STEP_UPDATES;
                for (index, value) in (first as u32..).zip(&values[first..][..STEP_UPDATES]) {
                    accumulator.offset(index * WARPS * 32).atomic_add(*value);
                }
            }

            let rows = RegisterMatrix::load(ProductSide::Left, rows, layout, first_row, WARP_ROWS, step);
            let keys = RegisterMatrix::load(ProductSide::Right, keys, layout, self.half * WARP_KEYS, WARP_KEYS, step);
            product = product.add_product(&rows, &keys);
        }

        product
    }

    /// Replaces the scores of hidden keys by negative infinity.
    fn hide(
        &self,
        formulas: &impl BackwardFormulas,
        query_tile: Value<'k, u32>,
        scores: &RegisterMatrix<'k, f32>,
    ) -> RegisterMatrix<'k, f32> {
        scores.map(|position, scores| {
            let row = (self.quarter * WARP_ROWS + position.row()).reinterpret::<i32>();
            let is_visible = |key| {
                let position = ScorePosition::new(self.key_tile, key, query_tile);
                formulas.first_visible_row(position).less_than_or_equal(row)
            };

            let (key, [first, second]) = (self.half * WARP_KEYS + position.column(), scores.unpack());
            let first = is_visible(key).select(first, f32::NEG_INFINITY);
            first.pair(is_visible(key + 1).select(second, f32::NEG_INFINITY))
        })
    }

    /// Adds the products that sum over the query rows, i.e. the probabilities times the output cotangents on the first
    /// four warps and the cotangents of the scores times the queries on the others.
    fn add_key_products(
        &self,
        sums: RegisterMatrix<'k, f32>,
        queries: Cursor<'k, SLOTS>,
        cotangents: Cursor<'k, SLOTS>,
    ) -> RegisterMatrix<'k, f32> {
        // The 16 keys of the warp are in one half of the matrix with 32 keys that `matrix` selects.
        let matrix = self.half * 2 + self.quarter / 2;
        let left = self.score_matrices.offset(matrix * HALF_VALUES);
        let right = self.queries.buffer(self.k.when_else(self.half.equal(0), || cotangents, || queries));

        let (left_layout, right_layout) = (scores_layout(MatrixOrder::Outer), tile_layout(MatrixOrder::Outer));
        let mut sums = sums;
        for step in 0..left_layout.steps() {
            let first_key = self.quarter % 2 * WARP_ROWS;
            let left = RegisterMatrix::load(ProductSide::Left, left, left_layout, first_key, WARP_ROWS, step);
            let right = RegisterMatrix::load(ProductSide::Right, right, right_layout, 0, CHANNELS, step);
            sums = sums.add_product(&left, &right);
        }

        sums
    }

    /// Multiplies the cotangents of the scores by the keys, for 16 query rows and half of the channels.
    fn query_cotangents(&self) -> RegisterMatrix<'k, f32> {
        let [_, keys] = self.values_keys();
        let (left_layout, right_layout) = (scores_layout(MatrixOrder::Contracted), tile_layout(MatrixOrder::Outer));
        let mut product = RegisterMatrix::zeros(self.k, WARP_ROWS, PANEL_CHANNELS);
        for step in 0..right_layout.steps() {
            // Each half of the keys has its own matrix with two steps.
            let (half, step_in_half) = (step / left_layout.steps(), step % left_layout.steps());
            let left = self.score_cotangents().offset(half * HALF_VALUES);
            let first_row = self.quarter * WARP_ROWS;
            let left = RegisterMatrix::load(ProductSide::Left, left, left_layout, first_row, WARP_ROWS, step_in_half);

            let first_channel = self.half * PANEL_CHANNELS;
            let right =
                RegisterMatrix::load(ProductSide::Right, keys, right_layout, first_channel, PANEL_CHANNELS, step);
            product = product.add_product(&left, &right);
        }

        product
    }

    /// Rounds dV and dK and copies them to device memory through the buffers of the values and keys. `cotangents` are
    /// the tensor maps of both arrays.
    fn finish(&self, sums: &RegisterMatrix<'k, f32>, cotangents: [TensorMapParameter; 2]) {
        let k = self.k;
        let sums = round(sums);

        // Other warps may still read the keys for their last dQ.
        k.block_barrier().join();
        let buffer = self.values_keys.offset(self.half * TILE_VALUES);
        sums.store(buffer, tile_layout(MatrixOrder::Contracted), self.quarter * WARP_ROWS);

        // The copy hardware only sees the stores of all warps after a proxy fence and a barrier.
        k.proxy_fence();
        k.block_barrier().join();
        k.when(k.special(SpecialRegister::ThreadIndex).equal(0), || {
            let head = key_value_head(&self.workload, self.row_head);
            for (map, buffer) in cotangents.into_iter().zip(self.values_keys()) {
                let tiles = k.parameter(map).tiles::<BF16, 4>([PANEL_CHANNELS, KEYS, 1, 1]);
                for panel in 0..2 {
                    let start = [k.value(panel * PANEL_CHANNELS), self.key_tile * KEYS, head, k.value(0)];
                    tiles.store(buffer.offset(panel * KEYS * PANEL_CHANNELS), start);
                }
            }
        });

        // The shared memory of the block has to exist until the copies have read it.
        k.commit_bulk_group();
        k.wait_for_bulk_writes(0);
    }
}

/// Returns the arrangement of a tile with 64 rows and 128 contiguous channels. A product sums over the channels if they
/// are the contracted dimension, and otherwise over the rows.
fn tile_layout(channels: MatrixOrder) -> SharedMatrixLayout {
    let (outer, contracted) = match channels {
        MatrixOrder::Contracted => (KEYS, CHANNELS),
        MatrixOrder::Outer => (CHANNELS, KEYS),
    };

    SharedMatrixLayout::new(channels, CudaTensorMapSwizzle::Bytes128, outer, contracted)
}

/// Returns the arrangement of probabilities or cotangents of scores for 64 query rows and 32 contiguous keys. A product
/// sums over the keys if they are the contracted dimension, and otherwise over the query rows.
fn scores_layout(keys: MatrixOrder) -> SharedMatrixLayout {
    let (outer, contracted) = match keys {
        MatrixOrder::Contracted => (ROWS, WARP_KEYS),
        MatrixOrder::Outer => (WARP_KEYS, ROWS),
    };

    SharedMatrixLayout::new(keys, CudaTensorMapSwizzle::Bytes64, outer, contracted)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use ryft::cuda::kernels::ptx::Target;

    use crate::backward::tests::{check_exact_program, check_program};
    use crate::forward_registers::tests::synchronization;

    use super::*;

    /// Returns a workload for DGX Spark.
    fn workload(tokens: u32, key_value_heads: u32) -> Workload {
        Workload::for_target(Target::Sm121, tokens, 4 * key_value_heads, key_value_heads, 128).unwrap()
    }

    #[test]
    fn test_constants() {
        let tiles = workload(2048, 8).tiles();
        assert_eq!((tiles.backward_rows(), tiles.backward_keys()), (ROWS, KEYS));
    }

    #[test]
    fn test_query_tile() {
        // The visits of a block cover exactly the tiles with a visible key, and hidden keys only occur in the last
        // `masked_visits`.
        for tokens in [64, 192, 2048] {
            let workload = workload(tokens, 8);
            for key_tile in 0..tokens / KEYS {
                let count = visits(&workload, key_tile);
                let tiles = (0..count).map(|visit| query_tile(&workload, visit)).collect::<Vec<_>>();
                let visible = (0..tokens / TOKENS).filter(|tile| (tile + 1) * TOKENS > key_tile * KEYS);
                assert_eq!(tiles.iter().copied().collect::<HashSet<_>>(), visible.collect());

                for (visit, tile) in (0..count).zip(tiles) {
                    let last_key = key_tile * KEYS + KEYS - 1;
                    assert_eq!(tile * TOKENS < last_key, visit >= count - masked_visits(&workload));
                }
            }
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

            // Both loops have the same visit. The two products over the channels need eight steps with four products of
            // 16 x 8 values each, the one of dV or dK needs four steps with 16, and the one of dQ four steps with 8.
            assert_eq!(count("mma.sync."), 2 * (2 * 8 * 4 + 4 * 16 + 4 * 8));

            // The block initializes the barriers. Each visit then has a barrier of the block on both sides of the
            // stores of P and dS, and one of the warp before it reports a slot as empty. At the end, two barriers
            // surround the stores of dV and dK.
            assert_eq!(synchronization(ptx.text()), format!("B{}BsB", "BsBWe".repeat(2)));

            // A thread adds 32 values in each visit, and those of the last visit behind the loops.
            assert_eq!(count("red.global.add.f32"), (2 + 1) * UPDATES);

            // Each copy has two panels. The values, the keys and three tiles come before the loops, two tiles are in
            // each loop, and both cotangents follow.
            assert_eq!(count("cp.async.bulk.tensor."), 2 * (2 + 3 + 2 * 2 + 2));
        }
    }

    #[test]
    #[ignore = "requires a DGX Spark and `ptxas`"]
    fn test_program_on_device() {
        for (tokens, key_value_heads) in [(64, 1), (192, 2), (256, 8), (768, 1)] {
            check_program(workload(tokens, key_value_heads));
        }
    }

    #[test]
    #[ignore = "requires a DGX Spark and `ptxas`"]
    fn test_program_on_device_exact_sums() {
        for (tokens, key_value_heads) in [(64, 2), (768, 2)] {
            check_exact_program(workload(tokens, key_value_heads), false);
            check_exact_program(workload(tokens, key_value_heads), true);
        }
    }
}
