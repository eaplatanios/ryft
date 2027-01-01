//! Kernels that convert the accumulated cotangents to `BF16` arrays in the layout of the queries, keys and values.
//!
//! They translate `FlashAttentionBackwardPostprocess.kernel` in `flash_attn/cute/flash_bwd_postprocess.py` and the
//! tile orders in `flash_attn/cute/bwd_accum_tile.py` of FlashAttention-4 4.0.0b45 (see `LICENSE-FLASH-ATTENTION-4`).
//! One block of 128 threads converts one tile of 128 rows. A tile interleaves the rows, while the arrays are
//! row-major, so the block transposes the tile through shared memory and every access to global memory stays
//! contiguous within a warp:
//!
//! ```text
//!  accumulation tile (F32)          shared memory (BF16)             array (BF16)
//! ┌───────────────────────┐        ┌───────────────────────┐        ┌───────────────────────┐
//! │ columns 0-3 of row 0  │        │ row 0, columns 0-63   │        │ row 0, columns 0-127  │
//! │ columns 0-3 of row 1  │ thread │ row 1, columns 0-63   │   16   │ next head or token    │
//! │ ...                   │───────▶│ ...                   │───────▶│ ...                   │
//! │ columns 4-7 of row 0  │ per row│ row 0, columns 64-127 │ threads│                       │
//! │ ...                   │        │ ...                   │ per row│                       │
//! └───────────────────────┘        └───────────────────────┘        └───────────────────────┘
//! ```
//!
//! With [`Mask::Lengths`](super::workload::Mask::Lengths), a tile without tokens becomes zero without a look at its
//! accumulator.
//!
//! The picture shows the order of [`TileOrder::Block`]. On DGX Spark, the backward kernel computes the cotangents of
//! the keys and values completely, so only the kernel for the queries runs there, with another order of the tile.
//!
//! There are three differences from FlashAttention-4. The score scale of this example is one, so [`FlashAttention`]
//! does not multiply by it.
//! The query kernel omits a second barrier and a fence for asynchronous copies, because both of its accesses to shared
//! memory are ordinary loads and stores. A warp barrier follows the loads of a row to keep them together.

use std::array::from_fn;

use ryft::cuda::kernels::ptx::{
    Axis, BF16, Coordinate, Error, KernelSignature, Pair, Program, Rounding, SpecialRegister, Value, WarpLayout,
};
use ryft::cuda::{CudaKernelArgument, CudaTensorMapSwizzle};

use super::workload::{Array, Arrays, CHANNELS, ProductMemory, TILE_ROWS, TILE_VALUES, Workload};

/// Number of threads that share one row while they write the array. Each of them holds eight consecutive values.
const ROW_THREADS: u32 = 16;

/// Packed pairs in one 16-byte chunk of shared memory.
const CHUNK_PAIRS: u32 = 4;

/// 16-byte chunks in one 128-byte row of shared memory, which holds half of the channels.
const ROW_CHUNKS: u32 = 8;

/// Accumulator and result of the kernel for the queries.
pub(super) const QUERY_ARRAYS: [Array; 2] = [Array::QueryAccumulator, Array::QueryCotangent];

/// Accumulator and result of the kernel for the keys. The values have the same shapes and use the same kernel.
pub(super) const KEY_ARRAYS: [Array; 2] = [Array::KeyAccumulator, Array::KeyCotangent];

/// Traces the kernel that writes the query cotangent.
pub(super) fn query_program(workload: &Workload) -> Result<Program, Error> {
    schedule(workload, QUERY_ARRAYS, &FlashAttention)
}

/// Returns the launch arguments of [`query_program`].
pub(super) fn query_arguments<'o>(workload: &Workload, arrays: &Arrays<'o>) -> Vec<CudaKernelArgument<'o>> {
    workload.arguments(arrays, &QUERY_ARRAYS)
}

/// Traces the kernel that writes the key or the value cotangent, depending on its arguments.
pub(super) fn key_value_program(workload: &Workload) -> Result<Program, Error> {
    schedule(workload, KEY_ARRAYS, &FlashAttention)
}

/// Returns the launch arguments of [`key_value_program`] for the key cotangent.
pub(super) fn key_arguments<'o>(workload: &Workload, arrays: &Arrays<'o>) -> Vec<CudaKernelArgument<'o>> {
    workload.arguments(arrays, &KEY_ARRAYS)
}

/// Returns the launch arguments of [`key_value_program`] for the value cotangent.
pub(super) fn value_arguments<'o>(workload: &Workload, arrays: &Arrays<'o>) -> Vec<CudaKernelArgument<'o>> {
    workload.arguments(arrays, &[Array::ValueAccumulator, Array::ValueCotangent])
}

/// Elementwise expression of the conversion. [`schedule`] decides which thread evaluates it and rounds the result.
pub(super) trait ConversionFormulas {
    /// Returns the cotangent in full precision for an accumulated sum.
    fn cotangent<'k>(&self, sum: Value<'k, f32>) -> Value<'k, f32>;
}

/// Formula of FlashAttention-4 for a score scale of one.
struct FlashAttention;

impl ConversionFormulas for FlashAttention {
    fn cotangent<'k>(&self, sum: Value<'k, f32>) -> Value<'k, f32> {
        sum
    }
}

/// Order of the values in an accumulation tile of 128 rows and 128 columns.
///
/// The backward kernel adds the results of the matrix products to a tile without rearranging them. Four values of one
/// row are always adjacent, and the same columns of the next row follow them. On B200, the four columns are
/// consecutive.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum TileOrder {
    /// One block accumulates all 128 rows. Column group `c / 4` starts at value `512 * (c / 4)`.
    Block,

    /// Each block of a cluster accumulates 64 rows, which fill one half of the tile. Within a half, the groups of the
    /// first 64 columns alternate with those of the last 64 columns.
    Pair,

    /// The warps of a block add their results of `mma.sync` as they are, to 64 rows at a time. Every thread holds two
    /// neighboring columns of the rows `r` and `r + 8`, and each of these four values goes to its own 256 values.
    Fragment,
}

impl TileOrder {
    /// Returns the order of the tiles of an accumulator.
    pub(super) fn new(workload: &Workload, accumulator: Array) -> Self {
        match (accumulator, workload.product_memory()) {
            (Array::QueryAccumulator, ProductMemory::TensorMemory) => Self::Pair,
            (Array::QueryAccumulator, ProductMemory::Registers) => Self::Fragment,
            _ => Self::Block,
        }
    }

    /// Returns the part of the offset of a value that depends on its row.
    pub(super) fn row_offset<I: Coordinate>(self, row: I) -> I {
        match self {
            Self::Block => row * 4,
            Self::Pair => (row / 64) * (TILE_VALUES / 2) + (row % 64) * 4,
            Self::Fragment => {
                (row / 64) * (TILE_VALUES / 2) + (row / 8 % 2) * 512 + (row / 16 % 4) * 32 + (row % 8) * 4
            }
        }
    }

    /// Returns the part of the offset of a value that depends on its column.
    pub(super) const fn column_offset(self, column: u32) -> u32 {
        match self {
            Self::Block => column / 4 * 512 + column % 4,
            Self::Pair => column / 64 * 256 + column % 64 / 4 * 512 + column % 4,
            Self::Fragment => column / 64 * 128 + column % 64 / 8 * 1024 + column % 2 * 256 + column % 8 / 2,
        }
    }

    /// Returns the first column of vector `index` of a row. A row consists of 32 vectors with four adjacent values.
    const fn vector_column(self, index: u32) -> u32 {
        match self {
            Self::Block | Self::Pair => index * 4,
            Self::Fragment => index / 2 * 8 + index % 2,
        }
    }

    /// Returns the vector that contains the column, and its position in the vector.
    const fn vector_position(self, column: u32) -> [u32; 2] {
        match self {
            Self::Block | Self::Pair => [column / 4, column % 4],
            Self::Fragment => [column / 8 * 2 + column % 2, column % 8 / 2],
        }
    }
}

/// Traces the conversion of [`QUERY_ARRAYS`] or [`KEY_ARRAYS`] with the given elementwise formula.
pub(super) fn schedule(
    workload: &Workload,
    [accumulator, cotangent]: [Array; 2],
    formulas: &impl ConversionFormulas,
) -> Result<Program, Error> {
    let order = TileOrder::new(workload, accumulator);
    let mut signature = KernelSignature::new(match order {
        TileOrder::Pair | TileOrder::Fragment => "attention_postprocess_query",
        TileOrder::Block => "attention_postprocess_key_value",
    });

    // Each row axis of the accumulator interleaves `pack_factor` heads of the array.
    let (tiles, heads) = (workload.shape(accumulator)[1] / TILE_VALUES, workload.shape(cotangent)[1]);
    let row_heads = workload.shape(accumulator)[0] / workload.sequences();
    let pack_factor = heads / row_heads;
    let accumulator = signature.pointer::<f32>("accumulator", 16);
    let array = signature.pointer::<Pair<BF16>>("cotangent", 16);
    let lengths = workload.lengths(&mut signature);

    Program::trace(&signature, &WarpLayout::uniform(TILE_ROWS / 32), |k| {
        let thread = k.special(SpecialRegister::ThreadIndex);
        let tile = k.special(SpecialRegister::BlockIndex(Axis::X));
        let row_head = k.special(SpecialRegister::BlockIndex(Axis::Y));
        let [sequence, sequence_row_head] = workload.split_head(k, row_head, row_heads);

        // Each thread converts one row. Neighboring threads read adjacent vectors.
        let start = (row_head * tiles + tile) * TILE_VALUES + order.row_offset(thread);
        let source = k.parameter(accumulator).offset(start);
        let load = || {
            from_fn::<_, { CHANNELS as usize / 4 }, _>(|index| {
                source.offset(order.column_offset(order.vector_column(index as u32))).load_vector::<4>()
            })
        };

        // Nothing clears the accumulator of a tile without tokens.
        let has_tokens = workload.is_token(k, lengths, || [sequence, tile * (TILE_ROWS / pack_factor)]);
        let row = k.when_else(has_tokens, load, || [[k.value(0f32); 4]; CHANNELS as usize / 4]);

        // Memory accesses stay on their side of a warp barrier, which leads `ptxas` to issue most loads together.
        // Without it, `ptxas` mixes loads and conversions to save registers, and each thread waits for memory after a
        // few loads.
        k.warp_barrier();
        let row = from_fn::<_, { CHANNELS as usize / 4 }, _>(|index| {
            let [first, second, third, fourth] = from_fn(|offset| {
                let [vector, position] = order.vector_position((index * 4 + offset) as u32);
                formulas.cotangent(row[vector as usize][position as usize])
            });

            [first.round_pair(second, Rounding::NearestEven), third.round_pair(fourth, Rounding::NearestEven)]
        });

        // Each half of the channels has its own panel. Exchanging the chunks within a row by the row index lets the
        // threads of a warp reach different memory banks.
        let buffer = k.shared::<Pair<BF16>>(TILE_VALUES / 2, 1024);
        let (row_pairs, panel_pairs) = (ROW_CHUNKS * CHUNK_PAIRS, TILE_VALUES / 4);
        for (index, [first, second]) in row.as_chunks::<2>().0.iter().enumerate() {
            let (panel, chunk) = (index as u32 / ROW_CHUNKS, index as u32 % ROW_CHUNKS);
            let position =
                thread * row_pairs + CudaTensorMapSwizzle::Bytes128.chunk_position(thread, chunk) * CHUNK_PAIRS;
            let target = buffer.offset(position).offset(panel * panel_pairs);
            target.store_vector([first[0], first[1], second[0], second[1]]);
        }

        k.block_barrier().join();

        // Sixteen threads share a row, so each one handles every eighth row. All rows of a thread have the same index
        // modulo eight and therefore the same exchange of chunks.
        let (row, chunk) = (thread / ROW_THREADS, thread % ROW_THREADS);
        let position = chunk / ROW_CHUNKS * panel_pairs + row * row_pairs + ((chunk % ROW_CHUNKS) ^ row) * CHUNK_PAIRS;
        let source = buffer.offset(position);

        let token = workload.array_token(sequence, tile * (TILE_ROWS / pack_factor) + row / pack_factor);
        let head = token * heads + sequence_row_head * pack_factor + row % pack_factor;
        let target = k.parameter(array).offset(head * (CHANNELS / 2) + chunk * CHUNK_PAIRS);

        for index in 0..TILE_ROWS / ROW_CHUNKS {
            let values = source.offset(index * ROW_CHUNKS * row_pairs).load_vector::<4>();
            target.offset(index * ROW_CHUNKS / pack_factor * heads * (CHANNELS / 2)).store_vector(values);
        }

        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use ryft::cuda::kernels::ptx::Target;

    use crate::graph::Kernel;
    use crate::tests::{float_bytes, launch};

    use super::*;

    /// Returns the row and the column of each value of a tile in the order of memory.
    fn positions(order: TileOrder) -> Vec<(u32, u32)> {
        // Every loop nest lists the outermost loop first: half of the rows, column group, half of the columns, row.
        let (halves, groups, panels, rows) = match order {
            TileOrder::Block => (1, 32, 1, 128),
            TileOrder::Pair => (2, 16, 2, 64),
            TileOrder::Fragment => return fragment_positions(),
        };
        let mut positions = Vec::new();
        for half in 0..halves {
            for group in 0..groups {
                for panel in 0..panels {
                    for row in 0..rows {
                        for column in 0..4 {
                            positions.push((half * rows + row, panel * 64 + group * 4 + column));
                        }
                    }
                }
            }
        }
        positions
    }

    /// Like [`positions`] for [`TileOrder::Fragment`]. The outermost loops select the instruction and the register of
    /// a value, and the inner ones its warp and its thread.
    fn fragment_positions() -> Vec<(u32, u32)> {
        let mut positions = Vec::new();
        for index in 0..TILE_VALUES {
            let digit = |weight: u32, extent: u32| index / weight % extent;
            let row = digit(8192, 2) * 64 + digit(32, 4) * 16 + digit(512, 2) * 8 + digit(4, 8);
            let column = digit(128, 2) * 64 + digit(1024, 8) * 8 + digit(1, 4) * 2 + digit(256, 2);
            positions.push((row, column));
        }
        positions
    }

    /// Rounds to the nearest `BF16` value and to the even one of two equally near values.
    fn round(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16
    }

    /// Returns `F32` values of all magnitudes. Every fourth one lies exactly between two `BF16` values.
    fn accumulated(count: usize) -> Vec<f32> {
        let mut state = 0x9e37_79b9u32;
        let values = (0..count).map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let bits = state ^ state >> 15;
            let bits = if index % 4 == 0 { bits & 0xffff_0000 | 0x8000 } else { bits };

            // Clearing one bit of the exponent excludes infinities and values that are not numbers.
            f32::from_bits(if bits >> 23 & 0xff == 0xff { bits & !(1 << 23) } else { bits })
        });
        values.collect()
    }

    /// Checks every value that a kernel writes. A row axis interleaves `pack_factor` heads of the array.
    fn check_program(
        workload: Workload,
        kernel: Kernel,
        arguments: for<'o> fn(&Workload, &Arrays<'o>) -> Vec<CudaKernelArgument<'o>>,
        [accumulator, cotangent]: [Array; 2],
        order: TileOrder,
        pack_factor: u32,
    ) {
        let values = accumulated(workload.size_bytes(accumulator) / 4);
        let inputs = [(accumulator, float_bytes(&values))];
        let [result] =
            launch(workload, kernel, |workload, _, arrays| Ok(arguments(workload, arrays)), &inputs, [cotangent])
                .unwrap();

        let (positions, heads) = (positions(order), workload.shape(cotangent)[1]);
        let tiles = workload.shape(accumulator)[1] / TILE_VALUES;
        let mut expected = vec![0; result.len() / 2];
        for (index, tile_values) in values.chunks_exact(TILE_VALUES as usize).enumerate() {
            let (row_head, tile) = (index as u32 / tiles, index as u32 % tiles);
            for ((row, column), value) in positions.iter().zip(tile_values) {
                let row = tile * TILE_ROWS + row;
                let (token, head) = (row / pack_factor, row_head * pack_factor + row % pack_factor);
                expected[((token * heads + head) * CHANNELS + column) as usize] = round(*value);
            }
        }
        let expected = expected.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        assert!(result == expected, "`{cotangent:?}` differs for {workload:?}");
    }

    // Every value of a tile has its own offset, which is the sum of the offsets of its row and its column.
    #[test]
    fn test_tile_order_row_offset() {
        for order in [TileOrder::Block, TileOrder::Pair, TileOrder::Fragment] {
            let offsets = positions(order).into_iter().map(|(row, column)| {
                let offset: u32 = order.row_offset(row);
                offset + order.column_offset(column)
            });
            assert!(offsets.eq(0..TILE_VALUES), "{order:?}");
        }
    }

    #[test]
    fn test_tile_order_vector_position() {
        for order in [TileOrder::Block, TileOrder::Pair, TileOrder::Fragment] {
            for column in 0..CHANNELS {
                let [vector, position] = order.vector_position(column);
                let start = order.column_offset(order.vector_column(vector));
                assert_eq!(start + position, order.column_offset(column), "{order:?}, column {column}");
            }
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_query_program_on_device() {
        let arrays = [Array::QueryAccumulator, Array::QueryCotangent];
        for tokens in [256, 768, 2048, 8192, 32768] {
            for pack_factor in [1, 2] {
                let workload = Workload::new(tokens, 32, 8, 128).unwrap().with_pack_factor(pack_factor).unwrap();
                let kernel = Kernel::PostprocessQuery;
                check_program(workload, kernel, query_arguments, arrays, TileOrder::Pair, pack_factor);
            }
        }
    }

    #[test]
    #[ignore = "requires a DGX Spark and `ptxas`"]
    fn test_query_program_registers_on_device() {
        for (tokens, heads) in [(64, 1), (192, 2), (2048, 8), (8192, 8)] {
            let workload = Workload::for_target(Target::Sm121, tokens, 4 * heads, heads, 128).unwrap();
            let kernel = Kernel::PostprocessQuery;
            check_program(workload, kernel, query_arguments, QUERY_ARRAYS, TileOrder::Fragment, 4);
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_key_value_program_on_device() {
        for (tokens, key_value_heads) in [(256, 1), (768, 2), (2048, 8), (8192, 8), (32768, 8)] {
            let workload = Workload::new(tokens, 4 * key_value_heads, key_value_heads, 128).unwrap();
            let kernel = Kernel::PostprocessKeyValue;
            let arrays = [Array::KeyAccumulator, Array::KeyCotangent];
            check_program(workload, kernel, key_arguments, arrays, TileOrder::Block, 1);
            let arrays = [Array::ValueAccumulator, Array::ValueCotangent];
            check_program(workload, kernel, value_arguments, arrays, TileOrder::Block, 1);
        }
    }
}
