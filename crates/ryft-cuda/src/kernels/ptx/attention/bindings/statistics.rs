use ryft_core::{ArrayOperation, ReductionKind, ValueId};
use ryft_kernels::{KernelParameterAccess, VerifiedKernel};

use crate::kernels::ptx::attention::bindings::{
    MATRIX_AXES, bind_length, cover, is_source, reduced, validate_signature, validate_window, without_padding, written,
};
use crate::kernels::ptx::attention::dataflow::{Affine, Dataflow, Result, mismatch, one};
use crate::kernels::ptx::attention::definitions::STATISTICS_PARAMETERS;
use crate::kernels::ptx::attention::preprocess::RowFormulas;
use crate::kernels::ptx::attention::workload::{Array, CHANNELS, Mask, TILE_ROWS, Workload};
use crate::kernels::ptx::portable::{Elementwise, ElementwiseArithmetic, ElementwiseSource};
use crate::kernels::ptx::types::BF16;
use crate::kernels::ptx::values::Value;

/// Formulas of a definition of the row statistics that matches the schedule of the PTX kernel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StatisticsBindings {
    /// Whether the sum of a row contains the negated products of the outputs and their cotangents.
    negated: bool,

    /// Normalizer for the backward kernel from the natural logarithm that the forward pass stores.
    normalizer: Elementwise,
}

impl StatisticsBindings {
    /// Matches a definition with the parameters [`STATISTICS_PARAMETERS`] against the schedule of a workload.
    ///
    /// The definition also returns the cotangent of the unnormalized sums, with which the backward pass starts. It must
    /// be the cotangent of the output without any change, because the backward kernel reads that array directly.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first part of the definition that the schedule does not implement.
    pub(crate) fn new(kernel: VerifiedKernel<'_>, workload: &Workload) -> Result<Self> {
        let mut flow = Dataflow::new(kernel)?;
        let grid = [workload.row_heads(), workload.rows() / TILE_ROWS];
        let access = KernelParameterAccess::WriteOnly;
        bind_length(&mut flow, workload)?;
        validate_signature(&flow, workload, &grid, &STATISTICS_PARAMETERS, 3, |_| access)?;
        let mut statistic = |array| {
            let (value, order) = written(&mut flow, &STATISTICS_PARAMETERS, array)?;
            if !order.is_sorted() {
                let capability =
                    format!("the packed rows of {array:?} in their order, not transposed after a computation");
                return Err(mismatch("statistic", capability));
            }

            Ok(value)
        };

        let (cotangent, mut sum) = (statistic(Array::OutputCotangent)?, statistic(Array::RowSum)?);
        let normalizer = statistic(Array::RowNormalizer)?;

        if !is_source(&row_formula(&mut flow, workload, cotangent, &[Array::OutputCotangent])?, 0) {
            return Err(mismatch("cotangent of the sums", "the cotangent of the output"));
        }

        // The schedule does not load the rows of a tile without tokens. The sums of zeros are zero, too.
        let mut first_tokens = None;
        if let Mask::Lengths { .. } = workload.mask() {
            let (value, tokens) = without_padding(&mut flow, sum, 0.0, &[], [1, TILE_ROWS])?;
            (sum, first_tokens) = (value, Some(tokens));
        }

        let terms = reduced(&mut flow, sum, ReductionKind::Sum)?;
        let product = row_formula(&mut flow, workload, terms, &[Array::Output, Array::OutputCotangent])?.product();
        let (_, _, negated) = product.ok_or_else(|| mismatch("row sum", "products of the output and its cotangent"))?;

        // The rows of the padding get an infinite normalizer, which the formula has to preserve.
        let mut positions = None;
        if let Mask::Lengths { .. } = workload.mask() {
            let selection = flow.find(flow.entry(), "padding", |operation, id| {
                matches!(operation, ArrayOperation::Select(_)) && !flow.is_covered(id)
            })?;

            let shape = [workload.pack_factor(), TILE_ROWS / workload.pack_factor()];
            let selected = flow.output(selection);
            let (logarithms, tokens) = without_padding(&mut flow, selected, f32::INFINITY, &[1], shape)?;
            flow.set_equivalent(selected, logarithms);
            positions = Some(tokens);

            // The schedule selects after the formula and the definition before it.
            let (_, source) = one(flow.reads(normalizer), "source of a statistic")?;
            let sources = [(source, ElementwiseSource::Number(f32::INFINITY))];
            let padding = flow.formula(&sources, normalizer, ElementwiseArithmetic::default())?;
            if padding.constant() != Some(f32::INFINITY) {
                return Err(mismatch("padding", "an infinite normalizer"));
            }
        }

        let normalizer = row_formula(&mut flow, workload, normalizer, &[Array::LogNormalizer])?;
        flow.finish()?;

        for row_head in 0..grid[0] {
            for tile in 0..grid[1] {
                let coordinates = [row_head, tile].map(i64::from);
                let mut point = [0; Affine::VARIABLES];
                point[..2].copy_from_slice(&coordinates);
                let pack_factor = workload.pack_factor();
                let (head, tokens) = (row_head * pack_factor, TILE_ROWS / pack_factor);
                let (token, row) = (tile * tokens, tile * TILE_ROWS);

                if [first_tokens, positions].into_iter().flatten().any(|tokens| tokens.at(&point) != i64::from(token)) {
                    return Err(mismatch("mask", "the positions of the queries in the sequence"));
                }

                for (parameter, array) in STATISTICS_PARAMETERS.into_iter().enumerate() {
                    let tile = match array {
                        Array::LogNormalizer => ([head, token], [pack_factor, tokens]),
                        Array::RowNormalizer | Array::RowSum => ([row_head, row], [1, TILE_ROWS]),
                        _ => ([token, head * CHANNELS], [tokens, pack_factor * CHANNELS]),
                    };

                    validate_window(&flow, workload, parameter, array, &coordinates, Some(tile))?;
                }
            }
        }

        Ok(Self { negated, normalizer })
    }
}

impl RowFormulas for StatisticsBindings {
    fn accumulate<'k>(
        &self,
        output: Value<'k, BF16>,
        cotangent: Value<'k, BF16>,
        sum: Value<'k, f32>,
    ) -> Value<'k, f32> {
        let output = if self.negated { -output } else { output };
        output.mul_add_wide(cotangent, sum)
    }

    fn normalizer<'k>(&self, log_normalizer: Value<'k, f32>) -> Value<'k, f32> {
        self.normalizer.evaluate(&[log_normalizer])
    }
}

/// Extracts a formula of the row statistics whose sources are the given arrays, and covers it. All sources must have
/// one row for each packed row in the order of the PTX kernel.
fn row_formula(flow: &mut Dataflow, workload: &Workload, value: ValueId, arrays: &[Array]) -> Result<Elementwise> {
    let reads = flow.reads(value);
    let sources = arrays.iter().map(|array| {
        let matches = reads.iter().filter(|(parameter, _)| STATISTICS_PARAMETERS.get(*parameter) == Some(array));
        one(matches, "source of a statistic").map(|(_, source)| *source)
    });

    let sources = sources.collect::<Result<Vec<_>>>()?;
    for (source, array) in sources.iter().zip(arrays) {
        let (read, order) = flow.arrangement(*source)?;
        flow.cover(flow.producer(read).expect("the origin of a source is a read"));

        // The matrices interleave the rows of the query heads already. The logarithms have one row for each head.
        let pack_factor = workload.pack_factor();
        let position = |row: u32| match array {
            Array::LogNormalizer => row % pack_factor * (TILE_ROWS / pack_factor) + row / pack_factor,
            _ => row,
        };

        if !(0..).zip(order).all(|(row, actual)| actual == position(row)) {
            return Err(mismatch("matrix", format!("the packed rows of {array:?} before the first computation")));
        }
    }

    let sources = sources.into_iter().map(|source| (source, ElementwiseSource::Input)).collect::<Vec<_>>();
    let formula = flow.formula(&sources, value, ElementwiseArithmetic::default())?;
    if (0..sources.len()).any(|source| formula.axes(source) != MATRIX_AXES) {
        return Err(mismatch("statistic", "elements of the same row and channel"));
    }

    cover(flow, &[&formula]);
    Ok(formula)
}

#[cfg(test)]
pub(super) mod tests {
    // The kernel macro requires literal constants.
    #![allow(clippy::approx_constant)]

    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::KernelDefinition;
    use ryft_macros::kernel;

    use crate::kernels::ptx::attention::bindings::tests::describe;

    use super::*;

    /// Definition of the row statistics for two interleaved query heads. It is correct if both constants are zero.
    /// Any other `DEFECT` selects one change that the schedule does not implement, or that has to change its formulas.
    /// `ROW_HEADS` moves the row sums of four row heads to other ones.
    #[kernel(crate = "ryft_kernels", grid(row_head = outputs.shape()[1] / 256, tile = outputs.shape()[0] / 64))]
    fn altered_statistics<const DEFECT: usize, const ROW_HEADS: usize>(
        #[input(data_type = BF16, rank = 2, block = [64, 256], index = [tile, row_head])] outputs: &Array,
        #[input(data_type = BF16, rank = 2, block = [64, 256], index = [tile, row_head])] cotangents: &Array,
        #[input(data_type = F32, rank = 2, block = [2, 64], index = [row_head, tile])] log_normalizers: &Array,
        #[output(
            data_type = BF16,
            shape = [outputs.shape()[0], outputs.shape()[1]],
            block = [64, 256],
            index = [tile, row_head],
        )]
        sum_cotangents: &mut Array,
        #[output(
            data_type = F32,
            shape = [outputs.shape()[1] / 256, outputs.shape()[0] * 2],
            block = [1, 128],
            index = [row_head, tile],
        )]
        normalizers: &mut Array,
        #[output(
            data_type = F32,
            shape = [outputs.shape()[1] / 256, outputs.shape()[0] * 2],
            block = [1, 128],
            index = [(row_head + ROW_HEADS) % 4, tile],
        )]
        total_cotangents: &mut Array,
    ) {
        #[specialize]
        let sums = if DEFECT == 1 {
            outputs.load().reshape([64, 2, 128]).transpose([1, 0, 2]).reshape([128, 128]) as f32
        } else {
            outputs.load().reshape([128, 128]) as f32
        };

        let cotangent = cotangents.load().reshape([128, 128]);
        #[specialize]
        let seed = if DEFECT == 2 {
            outputs.load().reshape([128, 128])
        } else if DEFECT == 3 {
            -cotangent
        } else {
            cotangent
        };

        sum_cotangents.store(seed.reshape([64, 256]));

        #[specialize]
        let term = if DEFECT == 4 {
            (cotangent as f32) * (cotangent as f32)
        } else if DEFECT == 5 {
            -sums * (cotangent as f32) * 2.0f32
        } else if DEFECT == 6 {
            sums * (cotangent as f32)
        } else {
            -sums * (cotangent as f32)
        };
        #[specialize]
        let total = if DEFECT == 7 {
            term.sum([1]) * 2.0f32
        } else if DEFECT == 8 {
            (term as bf16).sum([1]) as f32
        } else if DEFECT == 9 {
            term.sum([0])
        } else if DEFECT == 10 {
            term.sum([1]).reshape([64, 2]).transpose([1, 0]).reshape([128])
        } else {
            term.sum([1])
        };

        total_cotangents.store(total.reshape([1, 128]));

        #[specialize]
        let logarithms = if DEFECT == 11 {
            log_normalizers.load().reshape([1, 128])
        } else if DEFECT == 12 {
            (log_normalizers.load() * 2.0f32).transpose([1, 0]).reshape([1, 128])
        } else {
            log_normalizers.load().transpose([1, 0]).reshape([1, 128])
        };
        #[specialize]
        let packed = if DEFECT == 13 {
            (log_normalizers.load() * 1.442695f32).transpose([1, 0]).reshape([1, 128])
        } else {
            logarithms * 1.442695f32
        };

        normalizers.store(packed);
    }

    /// Builds the row statistics fixture for 512 tokens and eight query heads.
    pub(crate) fn statistics_definition<const DEFECT: usize, const ROW_HEADS: usize>() -> KernelDefinition {
        let outputs = ArrayType::new_static(DataType::BF16, [512, 8 * 128]);
        let normalizers = ArrayType::new_static(DataType::F32, [8, 512]);
        altered_statistics::definition::<DEFECT, ROW_HEADS>(&outputs, &outputs, &normalizers).unwrap()
    }

    /// Matches [`altered_statistics`] against the schedule.
    fn bind<const DEFECT: usize, const ROW_HEADS: usize>() -> std::result::Result<StatisticsBindings, (String, String)>
    {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let definition = statistics_definition::<DEFECT, ROW_HEADS>();
        StatisticsBindings::new(definition.verify().unwrap(), &workload).map_err(describe)
    }

    #[test]
    fn test_statistics_bindings_new() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let definition = statistics_definition::<0, 0>();
        for (other, operation, capability) in [
            (Workload::new(1024, 8, 2, 128).unwrap(), "grid", "the extents [4, 16]"),
            (workload.with_pack_factor(1).unwrap(), "grid", "the extents [8, 4]"),
        ] {
            let error = StatisticsBindings::new(definition.verify().unwrap(), &other).unwrap_err();
            assert_eq!(describe(error), (operation.to_string(), capability.to_string()));
        }

        let expected = bind::<0, 0>().unwrap();
        for (name, result, operation, capability) in [
            (
                "rows not interleaved",
                bind::<1, 0>(),
                "matrix",
                "the packed rows of Output before the first computation",
            ),
            ("seed is the output", bind::<2, 0>(), "source of a statistic", "a match"),
            ("seed negated", bind::<3, 0>(), "neg", "arithmetic in `f32`"),
            ("cotangent squared", bind::<4, 0>(), "source of a statistic", "a match"),
            ("terms doubled", bind::<5, 0>(), "row sum", "products of the output and its cotangent"),
            ("row sum doubled", bind::<7, 0>(), "mul", "a reduction with Sum over the columns of each row"),
            (
                "row sum in `bf16`",
                bind::<8, 0>(),
                "convert_element_type",
                "a reduction with Sum over the columns of each row",
            ),
            ("sum over the rows", bind::<9, 0>(), "reduce", "a reduction with Sum over the columns of each row"),
            (
                "row sums permuted",
                bind::<10, 0>(),
                "statistic",
                "the packed rows of RowSum in their order, not transposed after a computation",
            ),
            (
                "normalizers not interleaved",
                bind::<11, 0>(),
                "matrix",
                "the packed rows of LogNormalizer before the first computation",
            ),
            (
                "factor before the transposition",
                bind::<12, 0>(),
                "matrix",
                "the packed rows of LogNormalizer before the first computation",
            ),
            (
                "transposition before the store",
                bind::<13, 0>(),
                "statistic",
                "the packed rows of RowNormalizer in their order, not transposed after a computation",
            ),
            ("row sum of another head", bind::<0, 1>(), "window", "the rows of the tile in RowSum"),
        ] {
            assert_eq!(result, Err((operation.to_string(), capability.to_string())), "{name}");
        }

        // The sign only changes a formula, so the kernel has to change with it.
        assert_eq!(bind::<6, 0>().unwrap(), StatisticsBindings { negated: !expected.negated, ..expected });
    }
}
