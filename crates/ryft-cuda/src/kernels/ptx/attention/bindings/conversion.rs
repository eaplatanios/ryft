use ryft_core::ArrayOperation;
use ryft_kernels::{KernelParameterAccess, VerifiedKernel};

use crate::kernels::ptx::attention::bindings::{
    MATRIX_AXES, bind_length, cover, validate_signature, validate_window, without_padding, written,
};
use crate::kernels::ptx::attention::dataflow::{Dataflow, Result, mismatch, one};
use crate::kernels::ptx::attention::postprocess::{ConversionFormulas, TileOrder};
use crate::kernels::ptx::attention::workload::{Array, CHANNELS, Mask, TILE_ROWS, TILE_VALUES, Workload};
use crate::kernels::ptx::portable::{Elementwise, ElementwiseArithmetic, ElementwiseSource};
use crate::kernels::ptx::values::Value;

/// Formula of a definition of a conversion that matches the schedule of the PTX kernel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConversionBindings {
    /// Cotangent in full precision from an accumulated sum.
    cotangent: Elementwise,
}

impl ConversionBindings {
    /// Matches a definition against the schedule of a workload. The definition has the given parameters, which are an
    /// accumulator and its result.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first part of the definition that the schedule does not implement.
    pub(crate) fn new(kernel: VerifiedKernel<'_>, workload: &Workload, parameters: [Array; 2]) -> Result<Self> {
        let mut flow = Dataflow::new(kernel)?;
        let [accumulator, cotangent] = parameters;
        let (row_heads, tiles) = (workload.shape(accumulator)[0], workload.shape(accumulator)[1] / TILE_VALUES);
        let pack_factor = workload.shape(cotangent)[1] / row_heads;
        let access = KernelParameterAccess::ReadWrite;
        bind_length(&mut flow, workload)?;
        validate_signature(&flow, workload, &[row_heads, tiles], &parameters, 1, |_| access)?;

        // The rounding is a part of the schedule. The formula covers everything between the last change of layout and
        // the rounding, so a factor has to follow all changes of layout before the rounding.
        let (result, result_order) = written(&mut flow, &parameters, cotangent)?;
        let result = flow.rounded(result)?;
        if flow.shape(result).is_none_or(|(_, extents)| extents.len() != 2) {
            return Err(mismatch("conversion", "a matrix as the input of the rounding"));
        }

        // The schedule selects zeros instead of the accumulator before it changes the layout.
        let mut first_tokens = None;
        if let Mask::Lengths { .. } = workload.mask() {
            let selection =
                flow.find(flow.entry(), "padding", |operation, _| matches!(operation, ArrayOperation::Select(_)))?;
            let selected = flow.output(selection);
            let (sums, tokens) = without_padding(&mut flow, selected, 0.0, &[], [TILE_ROWS, CHANNELS])?;
            flow.set_equivalent(selected, sums);
            first_tokens = Some(tokens);
        }

        let (parameter, sums) = one(flow.reads(result), "source of the conversion")?;
        let (read, order) = flow.arrangement(sums)?;
        flow.cover(flow.producer(read).expect("the origin of a source is a read"));
        let formula = flow.formula(&[(sums, ElementwiseSource::Input)], result, ElementwiseArithmetic::default())?;
        if parameters[parameter] != accumulator || formula.axes(0) != MATRIX_AXES {
            return Err(mismatch("conversion", format!("one element of {accumulator:?} for each result")));
        }

        cover(&mut flow, &[&formula]);
        flow.finish()?;

        // The layout can also change after the rounding. Packed rows are consecutive in the window of the result.
        let tile_order = TileOrder::new(workload, accumulator);
        let is_ordered = |(index, position): (u32, u32)| {
            let (row, column) = (index / CHANNELS, index % CHANNELS);
            order[position as usize] == tile_order.row_offset(row) + tile_order.column_offset(column)
        };

        if !(0..).zip(result_order).all(is_ordered) {
            return Err(mismatch("conversion", format!("the rows and channels of the tiles of {accumulator:?}")));
        }

        for row_head in 0..row_heads {
            for tile in 0..tiles {
                let tokens = TILE_ROWS / pack_factor;
                let point = [row_head, tile, 0, 0, 0, 0].map(i64::from);
                if first_tokens.is_some_and(|first| first.at(&point) != i64::from(tile * tokens)) {
                    return Err(mismatch("padding", "the positions of the tokens in the sequence"));
                }

                let windows = [
                    ([(row_head * tiles + tile) * TILE_ROWS, 0], [TILE_ROWS, CHANNELS]),
                    ([tile * tokens, row_head * pack_factor * CHANNELS], [tokens, pack_factor * CHANNELS]),
                ];

                for (parameter, (array, window)) in parameters.into_iter().zip(windows).enumerate() {
                    let coordinates = [row_head, tile].map(i64::from);
                    validate_window(&flow, workload, parameter, array, &coordinates, Some(window))?;
                }
            }
        }

        Ok(Self { cotangent: formula })
    }
}

impl ConversionFormulas for ConversionBindings {
    fn cotangent<'k>(&self, sum: Value<'k, f32>) -> Value<'k, f32> {
        self.cotangent.evaluate(&[sum])
    }
}

#[cfg(test)]
mod tests {
    use ryft_core::{ArrayType, DataType};
    use ryft_macros::kernel;

    use crate::kernels::ptx::attention::bindings::tests::describe;
    use crate::kernels::ptx::attention::definitions;
    use crate::kernels::ptx::attention::postprocess::{KEY_ARRAYS, QUERY_ARRAYS};
    use crate::kernels::ptx::targets::Target;

    use super::*;

    /// Definition of the conversion for two interleaved query heads. It is correct if both constants are zero.
    /// Any other `DEFECT` selects one change. `ROW_HEADS` moves the tiles of four row heads to other ones.
    #[kernel(crate = "ryft_kernels", grid(row_head = cotangents.shape()[1] / 256, tile = cotangents.shape()[0] / 64))]
    fn altered_conversion<const DEFECT: usize, const ROW_HEADS: usize>(
        #[input(
            data_type = F32,
            rank = 2,
            block = [128, 128],
            index = [(row_head + ROW_HEADS) % 4 * (cotangents.shape()[0] / 64) + tile, 0],
        )]
        sums: &Array,
        #[inout(data_type = BF16, rank = 2, block = [64, 256], index = [tile, row_head])] cotangents: &mut Array,
    ) {
        let stripes = sums.load();
        #[specialize]
        let rounded = if DEFECT == 1 {
            stripes.reshape([32, 128, 4]).transpose([1, 0, 2]).reshape([64, 256]) as bf16
        } else if DEFECT == 2 {
            (stripes as bf16).reshape([2, 16, 2, 64, 4]).transpose([0, 3, 2, 1, 4]).reshape([64, 256])
        } else if DEFECT == 7 {
            (stripes.reshape([2, 16, 2, 64, 4]).transpose([0, 3, 2, 1, 4]) as bf16).reshape([64, 256])
        } else if DEFECT == 8 {
            (stripes * 0.5f32).reshape([2, 16, 2, 64, 4]).transpose([0, 3, 2, 1, 4]).reshape([64, 256]) as bf16
        } else {
            let rows = stripes.reshape([2, 16, 2, 64, 4]).transpose([0, 3, 2, 1, 4]).reshape([64, 256]);
            #[specialize]
            let value = if DEFECT == 3 {
                rows * 0.5f32
            } else if DEFECT == 4 {
                (rows as bf16) as f32
            } else if DEFECT == 5 {
                rows + (cotangents.load() as f32)
            } else if DEFECT == 6 {
                cotangents.load() as f32
            } else {
                rows
            };

            value as bf16
        };

        cotangents.store(rounded);
    }

    /// Definition of the conversion after products in registers. It is correct if `DEFECT` is zero, and otherwise
    /// exchanges two of the digits of a position.
    #[kernel(crate = "ryft_kernels", grid(row_head = cotangents.shape()[1] / 512, tile = cotangents.shape()[0] / 32))]
    fn altered_fragments<const DEFECT: usize>(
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
        #[specialize]
        let rows = if DEFECT == 1 {
            digits.transpose([2, 5, 0, 6, 4, 1, 7, 3])
        } else if DEFECT == 2 {
            digits.transpose([0, 5, 2, 6, 3, 1, 7, 4])
        } else {
            digits.transpose([0, 5, 2, 6, 4, 1, 7, 3])
        };

        cotangents.store(rows.reshape([32, 512]) as bf16);
    }

    /// Matches [`altered_fragments`] against the schedule.
    fn bind_fragments<const DEFECT: usize>() -> std::result::Result<ConversionBindings, (String, String)> {
        let workload = Workload::for_target(Target::Sm121, 192, 8, 2, 128).unwrap();
        let sums = ArrayType::new_static(DataType::F32, [192 * 8, 128]);
        let cotangents = ArrayType::new_static(DataType::BF16, [192, 8 * 128]);
        let definition = altered_fragments::definition::<DEFECT>(&sums, &cotangents).unwrap();
        ConversionBindings::new(definition.verify().unwrap(), &workload, QUERY_ARRAYS).map_err(describe)
    }

    /// Matches [`altered_conversion`] against the schedule.
    fn bind<const DEFECT: usize, const ROW_HEADS: usize>() -> std::result::Result<ConversionBindings, (String, String)>
    {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let sums = ArrayType::new_static(DataType::F32, [512 * 8, 128]);
        let cotangents = ArrayType::new_static(DataType::BF16, [512, 8 * 128]);
        let definition = altered_conversion::definition::<DEFECT, ROW_HEADS>(&sums, &cotangents).unwrap();
        ConversionBindings::new(definition.verify().unwrap(), &workload, QUERY_ARRAYS).map_err(describe)
    }

    #[test]
    fn test_conversion_bindings_new() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let definition = definitions::conversion(&workload, QUERY_ARRAYS).unwrap();
        let expected = ConversionBindings::new(definition.verify().unwrap(), &workload, QUERY_ARRAYS).unwrap();
        assert_eq!(expected.cotangent.identity(), Some(0));

        // The rounding does not depend on the order of the values.
        for result in [bind::<0, 0>(), bind::<2, 0>()] {
            assert_eq!(result.unwrap().cotangent.identity(), Some(0));
        }

        // A factor only changes the formula, so the kernel has to change with it.
        assert_eq!(bind::<3, 0>().unwrap().cotangent.identity(), None);

        // The accumulator has another order after products in registers.
        assert_eq!(bind_fragments::<0>().unwrap(), expected);
        let order = "the rows and channels of the tiles of QueryAccumulator";
        for result in [bind_fragments::<1>(), bind_fragments::<2>()] {
            assert_eq!(result, Err(("conversion".to_string(), order.to_string())));
        }

        let error = ConversionBindings::new(definition.verify().unwrap(), &workload, KEY_ARRAYS).unwrap_err();
        assert_eq!(describe(error), ("grid".to_string(), "the extents [2, 4]".to_string()));
        for (name, result, operation, capability) in [
            (
                "order of the key tiles",
                bind::<1, 0>(),
                "conversion",
                "the rows and channels of the tiles of QueryAccumulator",
            ),
            ("rounded twice", bind::<4, 0>(), "convert_element_type", "a conversion that does not round"),
            ("previous result added", bind::<5, 0>(), "source of the conversion", "a unique match"),
            ("previous result", bind::<6, 0>(), "conversion", "one element of QueryAccumulator for each result"),
            ("rounding of five dimensions", bind::<7, 0>(), "conversion", "a matrix as the input of the rounding"),
            ("factor before the change of layout", bind::<8, 0>(), "reshape", "a reshape of dimensions of extent one"),
            ("tile of another head", bind::<0, 1>(), "window", "the rows of the tile in QueryAccumulator"),
        ] {
            assert_eq!(result, Err((operation.to_string(), capability.to_string())), "{name}");
        }
    }
}
