//! Parameters of the portable definitions of a pass, and the definitions of the conversions that follow the backward
//! pass. The caller writes the definitions of the other stages for the input types of [`Workload::forward_inputs`],
//! [`Workload::statistics_inputs`] and [`Workload::backward_inputs`].

use ryft_core::{ArrayType, DataType};
use ryft_kernels::{KernelDefinition, KernelError};
use ryft_macros::kernel;

use crate::kernels::ptx::attention::postprocess::QUERY_ARRAYS;
use crate::kernels::ptx::attention::workload::{self, Mask, Workload};

/// Roles of the parameters of forward. With [`Mask::Lengths`], the length of the sequence follows them, as in the other
/// definitions.
pub(super) const FORWARD_PARAMETERS: [workload::Array; 5] = [
    workload::Array::Query,
    workload::Array::Key,
    workload::Array::Value,
    workload::Array::LogNormalizer,
    workload::Array::Output,
];

/// Roles of the parameters of backward on B200. The normalizers are in base two and the row sums are negated.
pub(super) const BACKWARD_PARAMETERS: [workload::Array; 9] = [
    workload::Array::Query,
    workload::Array::Key,
    workload::Array::Value,
    workload::Array::RowNormalizer,
    workload::Array::OutputCotangent,
    workload::Array::RowSum,
    workload::Array::QueryAccumulator,
    workload::Array::KeyAccumulator,
    workload::Array::ValueAccumulator,
];

/// Roles of the parameters of backward on DGX Spark. One block owns all contributions to its keys and values, so their
/// cotangents need no accumulator.
pub(super) const DIRECT_BACKWARD_PARAMETERS: [workload::Array; 9] = [
    workload::Array::Query,
    workload::Array::Key,
    workload::Array::Value,
    workload::Array::RowNormalizer,
    workload::Array::OutputCotangent,
    workload::Array::RowSum,
    workload::Array::QueryAccumulator,
    workload::Array::KeyCotangent,
    workload::Array::ValueCotangent,
];

/// Roles of the parameters of statistics. The fourth one receives the cotangent of the unnormalized sums, which is the
/// output cotangent again because the output is already normalized.
pub(super) const STATISTICS_PARAMETERS: [workload::Array; 6] = [
    workload::Array::Output,
    workload::Array::OutputCotangent,
    workload::Array::LogNormalizer,
    workload::Array::OutputCotangent,
    workload::Array::RowNormalizer,
    workload::Array::RowSum,
];

impl Workload {
    /// Returns the query, key and value types for a single forward sequence, with heads and channels flattened.
    pub fn forward_inputs(&self) -> [ArrayType; 3] {
        let tokens = self.tokens() as usize;
        let channels = workload::CHANNELS as usize;
        [self.query_heads(), self.key_value_heads(), self.key_value_heads()]
            .map(|heads| ArrayType::new_static(DataType::BF16, [tokens, heads as usize * channels]))
    }

    /// Returns the output, output cotangent and log normalizer types for the row statistics of one sequence.
    pub fn statistics_inputs(&self) -> [ArrayType; 3] {
        let [output, ..] = self.forward_inputs();
        let normalizer = ArrayType::new_static(DataType::F32, [self.query_heads() as usize, self.tokens() as usize]);
        [output.clone(), output, normalizer]
    }

    /// Returns the seven inputs common to both backward schedules, in call order. On B200 append two
    /// [accumulators](Self::key_value_accumulator_type) for the key and value cotangents. The register schedule writes
    /// both directly. With padding, append a scalar `U32` length to each stage's inputs.
    pub fn backward_inputs(&self) -> [ArrayType; 7] {
        let [query, key, value] = self.forward_inputs();
        let rows = ArrayType::new_static(DataType::F32, [self.row_heads() as usize, self.rows() as usize]);
        let accumulator = self.accumulator_type(self.query_heads());
        [query.clone(), key, value, rows.clone(), query, rows, accumulator]
    }

    /// Returns the type of each of the two additional accumulators of the tensor memory schedule.
    pub fn key_value_accumulator_type(&self) -> ArrayType {
        self.accumulator_type(self.key_value_heads())
    }

    /// Builds the portable conversion of one sequence's query accumulator for host interpretation.
    ///
    /// # Errors
    ///
    /// Returns an error if tracing the conversion fails.
    pub fn query_conversion(&self) -> Result<KernelDefinition, KernelError> {
        conversion(&self.single_sequence(), QUERY_ARRAYS)
    }

    /// Returns the type of an accumulator with one row for each token of each of `heads` heads.
    fn accumulator_type(&self, heads: u32) -> ArrayType {
        ArrayType::new_static(DataType::F32, [(self.tokens() * heads) as usize, workload::CHANNELS as usize])
    }
}

/// Returns the definition of the conversion of an accumulator, whose parameters are the accumulator and its result.
pub(super) fn conversion(
    workload: &Workload,
    [accumulator, cotangent]: [workload::Array; 2],
) -> Result<KernelDefinition, KernelError> {
    let (tokens, heads) = (workload.tokens() as usize, workload.shape(cotangent)[1]);
    let sums = workload.accumulator_type(heads);
    let cotangents = ArrayType::new_static(DataType::BF16, [tokens, (heads * workload::CHANNELS) as usize]);
    if let Mask::Lengths { .. } = workload.mask() {
        let build = match (accumulator, workload.pack_factor()) {
            (workload::Array::QueryAccumulator, 1) => padded_tile::definition::<128, 2>,
            (workload::Array::QueryAccumulator, 2) => padded_tile::definition::<64, 2>,
            (workload::Array::QueryAccumulator, _) => padded_tile::definition::<32, 2>,
            _ => padded_tile::definition::<128, 1>,
        };

        let length = ArrayType::new_static(DataType::U32, []);
        return build(&sums, &cotangents, &length);
    }

    let build = match (accumulator, workload.pack_factor()) {
        (workload::Array::QueryAccumulator, 1) => rounded_tile::definition::<128, 2>,
        (workload::Array::QueryAccumulator, 2) => rounded_tile::definition::<64, 2>,
        (workload::Array::QueryAccumulator, _) => rounded_fragments::definition,
        _ => rounded_tile::definition::<128, 1>,
    };

    build(&sums, &cotangents)
}

/// Rounds one tile of an accumulator and puts its values into the order of the array. The 128 rows of a tile belong to
/// TOKENS tokens of `128 / TOKENS` interleaved heads. A tile consists of HALVES groups of rows, and the channels of a
/// row of HALVES interleaved groups of columns. The function `packed_backward` stores its tiles like this.
///
/// The parameter is TOKENS and not the number of heads, so that the stride of the row heads is an extent divided by a
/// constant. The verifier recognizes such a tiling. It would have to visit every point of the grid for another stride,
/// and rejects grids with more than 10,000 points in that case.
///
/// The array is an `inout` argument because the grid needs its number of heads. The kernel does not read it.
#[kernel(
    crate = "ryft_kernels",
    grid(row_head = cotangents.shape()[1] / (16384 / TOKENS), tile = cotangents.shape()[0] / TOKENS),
    requires = (TOKENS == 64 || TOKENS == 128) && (HALVES == 1 || HALVES == 2)
        && cotangents.shape()[0] % 128 == 0 && cotangents.shape()[1] % (16384 / TOKENS) == 0
        && sums.shape()[0] == cotangents.shape()[0] * cotangents.shape()[1] / 128 && sums.shape()[1] == 128,
)]
fn rounded_tile<const TOKENS: usize, const HALVES: usize>(
    #[input(
        data_type = F32,
        rank = 2,
        block = [128, 128],
        index = [row_head * (cotangents.shape()[0] / TOKENS) + tile, 0],
    )]
    sums: &Array,
    #[inout(data_type = BF16, rank = 2, block = [TOKENS, 16384 / TOKENS], index = [tile, row_head])]
    cotangents: &mut Array,
) {
    let stripes = sums.load().reshape([HALVES, 32 / HALVES, HALVES, 128 / HALVES, 4]);
    let rows = stripes.transpose([0, 3, 2, 1, 4]).reshape([TOKENS, 16384 / TOKENS]);
    cotangents.store(rows as bf16);
}

/// Rounds one tile of an accumulator like `rounded_tile`, for a sequence with padding. The result is zero for a tile
/// without tokens, whatever the accumulator contains there.
#[kernel(
    crate = "ryft_kernels",
    grid(row_head = cotangents.shape()[1] / (16384 / TOKENS), tile = cotangents.shape()[0] / TOKENS),
    requires = (TOKENS == 32 || TOKENS == 64 || TOKENS == 128) && (HALVES == 1 || HALVES == 2)
        && cotangents.shape()[0] % 128 == 0 && cotangents.shape()[1] % (16384 / TOKENS) == 0
        && sums.shape()[0] == cotangents.shape()[0] * cotangents.shape()[1] / 128 && sums.shape()[1] == 128,
)]
fn padded_tile<const TOKENS: usize, const HALVES: usize>(
    #[input(
        data_type = F32,
        rank = 2,
        block = [128, 128],
        index = [row_head * (cotangents.shape()[0] / TOKENS) + tile, 0],
    )]
    sums: &Array,
    #[inout(data_type = BF16, rank = 2, block = [TOKENS, 16384 / TOKENS], index = [tile, row_head])]
    cotangents: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let first = (tile as u32) * scalar::<u32>(TOKENS);
    let has_tokens = first.broadcast([128, 128], []) < length.load().broadcast([128, 128], []);
    let stripes = select(has_tokens, sums.load(), 0.0f32).reshape([HALVES, 32 / HALVES, HALVES, 128 / HALVES, 4]);
    let rows = stripes.transpose([0, 3, 2, 1, 4]).reshape([TOKENS, 16384 / TOKENS]);
    cotangents.store(rows as bf16);
}

/// Like `rounded_tile` for two consecutive tiles of `direct_backward`, whose rows belong to 32 tokens of four heads.
#[kernel(
    crate = "ryft_kernels",
    grid(row_head = cotangents.shape()[1] / 512, tile = cotangents.shape()[0] / 32),
    requires = cotangents.shape()[0] % 32 == 0 && cotangents.shape()[1] % 512 == 0
        && sums.shape()[0] == cotangents.shape()[0] * cotangents.shape()[1] / 128 && sums.shape()[1] == 128,
)]
fn rounded_fragments(
    #[input(
        data_type = F32,
        rank = 2,
        block = [128, 128],
        index = [row_head * (cotangents.shape()[0] / 32) + tile, 0],
    )]
    sums: &Array,
    #[inout(data_type = BF16, rank = 2, block = [32, 512], index = [tile, row_head])] cotangents: &mut Array,
) {
    let digits = sums.load().reshape([2, 8, 2, 2, 2, 4, 8, 4]);
    let rows = digits.transpose([0, 5, 2, 6, 4, 1, 7, 3]).reshape([32, 512]);
    cotangents.store(rows as bf16);
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::targets::Target;

    use super::*;

    #[test]
    fn test_workload_forward_inputs() {
        // The types describe a single sequence, so the number of sequences does not matter.
        let causal = Workload::new(512, 32, 8, 128).unwrap();
        for workload in [causal, causal.with_lengths(3).unwrap()] {
            let key = ArrayType::new_static(DataType::BF16, [512, 1024]);
            let expected = [ArrayType::new_static(DataType::BF16, [512, 4096]), key.clone(), key];
            assert_eq!(workload.forward_inputs(), expected);
        }
    }

    #[test]
    fn test_workload_statistics_inputs() {
        let workload = Workload::new(512, 32, 8, 128).unwrap().with_lengths(3).unwrap();
        let output = ArrayType::new_static(DataType::BF16, [512, 4096]);
        let expected = [output.clone(), output, ArrayType::new_static(DataType::F32, [32, 512])];
        assert_eq!(workload.statistics_inputs(), expected);
    }

    #[test]
    fn test_workload_backward_inputs() {
        let b200 = Workload::new(512, 32, 8, 128).unwrap();
        let spark = Workload::for_target(Target::Sm121, 512, 32, 8, 128).unwrap();
        let padded = b200.with_lengths(3).unwrap().with_pack_factor(1).unwrap();
        for (workload, rows) in [(b200, [16, 1024]), (spark, [8, 2048]), (padded, [32, 512])] {
            let [query, key, value] = workload.forward_inputs();
            let rows = ArrayType::new_static(DataType::F32, rows);
            let accumulator = ArrayType::new_static(DataType::F32, [16384, 128]);
            assert_eq!(workload.backward_inputs(), [query.clone(), key, value, rows.clone(), query, rows, accumulator]);
        }
    }

    #[test]
    fn test_workload_key_value_accumulator_type() {
        let workload = Workload::new(512, 32, 8, 128).unwrap().with_lengths(3).unwrap();
        assert_eq!(workload.key_value_accumulator_type(), ArrayType::new_static(DataType::F32, [4096, 128]));
    }

    #[test]
    fn test_workload_query_conversion() {
        // The tests of `compiler` compare the instructions. This one checks the selection of a single sequence.
        let workload = Workload::new(512, 32, 8, 128).unwrap().with_lengths(3).unwrap();
        let definition = workload.query_conversion().unwrap();
        let expected = conversion(&workload.single_sequence(), QUERY_ARRAYS).unwrap();
        assert_eq!(definition.semantic_key().unwrap(), expected.semantic_key().unwrap());
    }
}
