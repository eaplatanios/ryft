//! Kernels that prepare the inputs and the accumulators of the backward pass.
//!
//! The preprocess kernel started from FlashAttention-4. One block of 256 threads handles 128 rows:
//!
//! ```text
//! thread             0         1    ...    15   │   16        17   ...    31   │  ...
//! output values      0-7       8-15 ...    120-127  0-7       8-15 ...    120-127
//! rows               0, 16, 32, ..., 112        │   1, 17, 33, ..., 113        │  ...
//! row normalizer     row 0     row 1 ...   row 15   row 16    ...         row 31  ...
//! ```
//!
//! With [`Mask::Lengths`](super::workload::Mask::Lengths), a row of padding gets a normalizer of infinity.
//! Its probabilities are then zero in the backward pass, which needs no other mask for the rows. Both kernels skip the
//! arrays of a tile without tokens. They do not clear its accumulators either, because `postprocess` does not read
//! them.
//!
//! A graph of Ryft records only kernels, so [`zero_program`] clears the accumulators of the keys and values.
//! DGX Spark has no such accumulators and only needs the preprocess kernel, which is the same there.

use std::array::from_fn;
use std::f32::consts::LOG2_E;

use crate::CudaKernelArgument;
use crate::kernels::ptx::attention::workload::{Array, Arrays, CHANNELS, TILE_ROWS, TILE_VALUES, Workload};
use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::registers::{Axis, SpecialRegister};
use crate::kernels::ptx::instructions::warps::ShuffleMode;
use crate::kernels::ptx::programs::Program;
use crate::kernels::ptx::roles::WarpLayout;
use crate::kernels::ptx::signatures::KernelSignature;
use crate::kernels::ptx::types::{BF16, Global, Pair};
use crate::kernels::ptx::values::{Pointer, Value};

/// PTX entry name of the B200 kernel that clears the key and value cotangent accumulators.
pub const ZERO_KERNEL: &str = "attention_zero";

/// Total bytes that an active block of [`ZERO_KERNEL`] clears across the two accumulators. A block that covers only
/// padding skips both stores.
pub const ZERO_BLOCK_BYTES: u32 = 2 * TILE_VALUES * size_of::<f32>() as u32;

/// Number of warps in a block of both kernels.
const WARPS: u32 = 8;

/// Number of threads that share one row. Each of them holds eight consecutive values.
const ROW_THREADS: u32 = 16;

/// Traces the kernel that sums the output times its cotangent over the channels of each row, converts the normalizers
/// to base two and clears the query accumulator.
pub(super) fn program(workload: &Workload) -> Result<Program, Error> {
    schedule(workload, &FlashAttention)
}

/// Returns the launch arguments of [`program`] and [`schedule`].
pub(super) fn arguments<'o>(workload: &Workload, arrays: &Arrays<'o>) -> Vec<CudaKernelArgument<'o>> {
    workload.arguments(
        arrays,
        &[
            Array::Output,
            Array::OutputCotangent,
            Array::LogNormalizer,
            Array::RowNormalizer,
            Array::RowSum,
            Array::QueryAccumulator,
        ],
    )
}

/// Elementwise expressions of the statistics of a row. [`schedule`] decides which thread evaluates them and how the
/// threads of a row combine their sums. The sum `r` adds the products of the output and its cotangent in a row.
/// The backward kernel subtracts it from the cotangents of the probabilities of that row. The portable definitions
/// store `-r` and add it, because it is the cotangent of the total weight of a row.
pub(super) trait RowFormulas {
    /// Adds the contribution of one channel to the sum of its row.
    fn accumulate<'k>(
        &self,
        output: Value<'k, BF16>,
        cotangent: Value<'k, BF16>,
        sum: Value<'k, f32>,
    ) -> Value<'k, f32>;

    /// Converts the natural logarithm of the normalizer of a row to the value that the backward kernel subtracts.
    fn normalizer<'k>(&self, log_normalizer: Value<'k, f32>) -> Value<'k, f32>;
}

/// Formulas of FlashAttention-4, which stores the positive sum of the products.
struct FlashAttention;

impl RowFormulas for FlashAttention {
    fn accumulate<'k>(
        &self,
        output: Value<'k, BF16>,
        cotangent: Value<'k, BF16>,
        sum: Value<'k, f32>,
    ) -> Value<'k, f32> {
        output.mul_add_wide(cotangent, sum)
    }

    fn normalizer<'k>(&self, log_normalizer: Value<'k, f32>) -> Value<'k, f32> {
        // Every token sees at least its own key. FlashAttention-4 also handles rows without a visible key, whose
        // normalizer is negative infinity. The schedule replaces the one of padding.
        log_normalizer.equal(f32::NEG_INFINITY).select(0f32, log_normalizer * LOG2_E)
    }
}

/// Traces the kernel with the given elementwise formulas.
pub(super) fn schedule(workload: &Workload, formulas: &impl RowFormulas) -> Result<Program, Error> {
    let mut signature = KernelSignature::new("attention_preprocess");
    let output = signature.pointer::<Pair<BF16>>("output", 16);
    let cotangent = signature.pointer::<Pair<BF16>>("output_cotangent", 16);
    let log_normalizer = signature.pointer::<f32>("log_normalizer", 4);
    let row_normalizer = signature.pointer::<f32>("row_normalizer", 4);
    let row_sum = signature.pointer::<f32>("row_sum", 4);
    let accumulator = signature.pointer::<f32>("query_accumulator", 16);
    let lengths = workload.lengths(&mut signature);

    let (tokens, query_heads, pack_factor) = (workload.tokens(), workload.query_heads(), workload.pack_factor());
    let rows = workload.rows();

    Program::trace(&signature, &WarpLayout::uniform(WARPS), |k| {
        let thread = k.special(SpecialRegister::ThreadIndex);
        let tile = k.special(SpecialRegister::BlockIndex(Axis::X));
        let row_head = k.special(SpecialRegister::BlockIndex(Axis::Y));
        let first_token = tile * (TILE_ROWS / pack_factor);
        let first_row = row_head * rows + tile * TILE_ROWS;
        let [sequence, sequence_row_head] = workload.split_head(k, row_head, workload.row_heads());

        // One thread per row reads the normalizer early, so that its latency overlaps with the larger loads.
        let owns_row = thread.less_than(TILE_ROWS);
        let normalizer = k.when_else(
            owns_row,
            || {
                let query_head = row_head * pack_factor + thread % pack_factor;
                let token = first_token + thread / pack_factor;
                k.parameter(log_normalizer).offset(query_head * tokens + token).load()
            },
            || k.value(f32::INFINITY),
        );

        // Each thread holds the same eight channels of every sixteenth row.
        let (row, chunk) = (thread / ROW_THREADS, thread % ROW_THREADS);
        let token = workload.array_token(sequence, first_token + row / pack_factor);
        let head = token * query_heads + sequence_row_head * pack_factor + row % pack_factor;
        let start = head * (CHANNELS / 2) + chunk * 4;
        let stride = ROW_THREADS / pack_factor * query_heads * (CHANNELS / 2);
        let has_tokens = workload.is_token(k, lengths, || [sequence, first_token]);
        let load = || {
            [output, cotangent].map(|array| {
                let first = k.parameter(array).offset(start);
                from_fn::<_, 8, _>(|index| first.offset(index as u32 * stride).load_vector::<4>())
            })
        };

        let zero = Pair::new(BF16::from_bits(0), BF16::from_bits(0));
        let [output, cotangent] = k.when_else(has_tokens, load, || [[[k.value(zero); 4]; 8]; 2]);

        // The order of the additions determines the rounding. Each thread adds its values in the order of the
        // channels, and then the threads of a row combine their sums in pairs.
        let sums = from_fn::<_, 8, _>(|index| {
            let mut sum = k.value(0f32);
            for (output, cotangent) in output[index].into_iter().zip(cotangent[index]) {
                for (output, cotangent) in output.unpack().into_iter().zip(cotangent.unpack()) {
                    sum = formulas.accumulate(output, cotangent, sum);
                }
            }

            for distance in [1u32, 2, 4, 8] {
                sum = sum.shuffle(ShuffleMode::Exchange, distance) + sum;
            }

            sum
        });

        k.when(chunk.equal(0), || {
            let target = k.parameter(row_sum).offset(first_row + row);
            for (index, sum) in sums.into_iter().enumerate() {
                target.offset(index as u32 * ROW_THREADS).store(sum);
            }
        });

        k.when(has_tokens, || zero_tile(k, k.parameter(accumulator).offset(first_row * CHANNELS)));

        k.when(owns_row, || {
            let mut normalizer = formulas.normalizer(normalizer);
            if let Some(lengths) = lengths {
                // `ptxas` spills registers of the derived formulas if `Workload::is_token` computes this.
                let length = k.parameter(lengths).offset(sequence).load();
                let is_token = (first_token + thread / pack_factor).less_than(length);
                normalizer = is_token.select(normalizer, f32::INFINITY);
            }

            k.parameter(row_normalizer).offset(first_row + thread).store(normalizer);
        });

        Ok(())
    })
}

/// Traces the kernel that clears the key and value accumulators. One block clears one tile of each.
pub(super) fn zero_program(workload: &Workload) -> Result<Program, Error> {
    let mut signature = KernelSignature::new(ZERO_KERNEL);
    let accumulators =
        ["key_accumulator", "value_accumulator"].map(|accumulator| signature.pointer::<f32>(accumulator, 16));

    let lengths = workload.lengths(&mut signature);
    let tiles = workload.tokens() / TILE_ROWS;
    Program::trace(&signature, &WarpLayout::uniform(WARPS), |k| {
        let head = k.special(SpecialRegister::BlockIndex(Axis::Y));
        let first_tile = head * tiles;
        let tile = k.special(SpecialRegister::BlockIndex(Axis::X));
        let has_tokens = workload.is_token(k, lengths, || {
            let [sequence, _] = workload.split_head(k, head, workload.key_value_heads());
            [sequence, tile * TILE_ROWS]
        });

        let tile = first_tile + tile;
        k.when(has_tokens, || {
            for accumulator in accumulators {
                zero_tile(k, k.parameter(accumulator).offset(tile * TILE_VALUES));
            }
        });

        Ok(())
    })
}

/// Returns the launch arguments of [`zero_program`].
pub(super) fn zero_arguments<'o>(workload: &Workload, arrays: &Arrays<'o>) -> Vec<CudaKernelArgument<'o>> {
    workload.arguments(arrays, &[Array::KeyAccumulator, Array::ValueAccumulator])
}

/// Records stores of zeros to a complete accumulation tile. All threads of the block take part, and `tile` is a
/// multiple of 16 bytes.
fn zero_tile<'k>(k: KernelBuilder<'k>, tile: Pointer<'k, Global, f32>) {
    let block_values = WARPS * 32 * 4;
    let first = tile.offset(k.special(SpecialRegister::ThreadIndex) * 4);
    for start in (0..TILE_VALUES).step_by(block_values as usize) {
        first.offset(start).store_vector([k.value(0f32); 4]);
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::ptx::attention::graph::Kernel;
    use crate::kernels::ptx::attention::tests::{float_bytes, launch, synthetic};
    use crate::kernels::ptx::targets::Target;

    use super::*;

    /// Returns the values of a `BF16` array.
    fn widen(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes([0, 0, value[0], value[1]]))
            .collect()
    }

    /// Returns the sum of the products of two rows of 128 values in the order of the kernel.
    fn row_product(left: &[f32], right: &[f32]) -> f32 {
        let chunks = left.as_chunks::<8>().0.iter().zip(right.as_chunks::<8>().0);
        let mut sums = chunks
            .map(|(left, right)| left.iter().zip(right).fold(0f32, |sum, (left, right)| left.mul_add(*right, sum)))
            .collect::<Vec<_>>();
        while sums.len() > 1 {
            sums = sums.as_chunks::<2>().0.iter().map(|pair| pair[0] + pair[1]).collect();
        }

        sums[0]
    }

    /// Checks every value that the preprocess kernel writes.
    fn check_program(workload: Workload) {
        let output = synthetic(workload.size_bytes(Array::Output) / 2, 1);
        let cotangent = synthetic(workload.size_bytes(Array::OutputCotangent) / 2, 2);

        // Every 37th row has no visible keys.
        let mut normalizers = widen(&synthetic(workload.size_bytes(Array::LogNormalizer) / 4, 3));
        normalizers.iter_mut().step_by(37).for_each(|value| *value = f32::NEG_INFINITY);

        let inputs = [
            (Array::Output, output.clone()),
            (Array::OutputCotangent, cotangent.clone()),
            (Array::LogNormalizer, float_bytes(&normalizers)),
        ];

        let results = [Array::RowNormalizer, Array::RowSum, Array::QueryAccumulator];
        let [row_normalizers, row_sums, accumulator] = launch(
            workload,
            Kernel::Preprocess,
            |workload, _, arrays| Ok(arguments(workload, arrays)),
            &inputs,
            results,
        )
        .unwrap();

        let (output, cotangent) = (widen(&output), widen(&cotangent));
        let (tokens, heads, pack) = (workload.tokens(), workload.query_heads(), workload.pack_factor());
        let mut expected_normalizers = Vec::new();
        let mut expected_sums = Vec::new();
        for row_head in 0..workload.row_heads() {
            for row in 0..workload.rows() {
                let (token, head) = (row / pack, row_head * pack + row % pack);
                let normalizer = normalizers[(head * tokens + token) as usize];
                expected_normalizers.push(if normalizer.is_finite() { normalizer * LOG2_E } else { 0.0 });

                let start = ((token * heads + head) * CHANNELS) as usize;
                let range = start..start + CHANNELS as usize;
                expected_sums.push(row_product(&output[range.clone()], &cotangent[range]));
            }
        }

        assert!(row_normalizers == float_bytes(&expected_normalizers), "the normalizers differ for {workload:?}");
        assert!(row_sums == float_bytes(&expected_sums), "the row sums differ for {workload:?}");
        assert!(accumulator.iter().all(|byte| *byte == 0), "the accumulator is not zero for {workload:?}");
    }

    /// Checks that the zero kernel clears both accumulators.
    fn check_zero_program(workload: Workload) {
        let results = [Array::KeyAccumulator, Array::ValueAccumulator];
        let accumulators =
            launch(workload, Kernel::Zero, |workload, _, arrays| Ok(zero_arguments(workload, arrays)), &[], results)
                .unwrap();
        for (array, accumulator) in results.into_iter().zip(accumulators) {
            assert!(accumulator.iter().all(|byte| *byte == 0), "`{array:?}` is not zero for {workload:?}");
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_program_on_device() {
        for tokens in [256, 768, 2048, 8192, 32768] {
            let workload = Workload::new(tokens, 32, 8, 128).unwrap();
            check_program(workload);
            check_program(workload.with_pack_factor(3 - workload.pack_factor()).unwrap());
        }

        check_program(Workload::new(256, 4, 1, 128).unwrap());
    }

    #[test]
    #[ignore = "requires a DGX Spark and `ptxas`"]
    fn test_program_registers_on_device() {
        for (tokens, heads) in [(64, 1), (192, 2), (2048, 8), (8192, 8), (128, 64)] {
            check_program(Workload::for_target(Target::Sm121, tokens, 4 * heads, heads, 128).unwrap());
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_zero_program_on_device() {
        for (tokens, key_value_heads) in [(256, 1), (768, 2), (2048, 8), (8192, 8), (32768, 8)] {
            check_zero_program(Workload::new(tokens, 4 * key_value_heads, key_value_heads, 128).unwrap());
        }
    }
}
