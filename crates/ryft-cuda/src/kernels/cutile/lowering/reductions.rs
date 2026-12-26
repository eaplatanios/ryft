//! Reductions and scans over logical tile axes, excluding the padding of their physical representation.
//!
//! [Reductions](ReduceOperation) and [inclusive scans](CumulativeOperation) mask padding with the combiner's identity.
//! Floating-point extrema propagate NaNs in the combiner and normalize their payload once at the output.
//! [Argmax](ArgMaxOperation) only compares the intermediate maximum, so its payload is immaterial.

use cutile_ir::ir::{ScalarType, Signedness};

use ryft_core::{
    ArgMaxOperation, ArrayType, ComparisonDirection, CumulativeKind, CumulativeOperation, DataType, Operation,
    ReduceOperation, ReductionKind, bf16, f16,
};

use crate::kernels::cutile::Error;
use crate::kernels::cutile::tiles::{Reduction, Value as TileValue};

use super::{
    Expression, Lowering, element, is_fp8, max_bound_bits, min_bound_bits, one_bits, physical_shape, signedness,
    unsupported, validate_shape,
};

impl Lowering {
    /// Selects the first NaN along the reduced axis, or the first maximum when there are no NaNs. The maximum
    /// propagates valid NaNs, so ordinary equality finds no winners in a row containing a NaN. It treats both signs of
    /// zero as equal. Padding must never participate in the index reduction, even for all-infinite rows.
    pub(super) fn argmax_array(
        &mut self,
        argmax: &ArgMaxOperation,
        input: &Expression,
        input_type: &ArrayType,
    ) -> Result<TileValue, Error> {
        let operation = argmax.name();
        if input_type.data_type() != DataType::F32 || argmax.index_data_type() != DataType::I32 {
            return Err(unsupported(operation, "argmax requires F32 inputs and I32 indices"));
        }

        let logical = validate_shape(operation, input_type)?;
        let axis = argmax.axis();
        if logical.get(axis).is_none_or(|&extent| extent == 0 || extent > i32::MAX as usize) {
            return Err(unsupported(operation, "argmax requires a non-empty axis with I32 indices"));
        }

        let values = self.emit(input)?;
        let mask = self.shape_mask(&logical)?;
        let valid = self.emit(&mask)?;
        let identity = self.function.scalar(ScalarType::F32, min_bound_bits(DataType::F32))?;
        let padded = self.function.select(valid, values, identity)?;
        let maximum = self.reduce_axis(operation, Reduction::Maximum, padded, axis, Signedness::Signed)?;

        let physical = physical_shape(&logical);
        let mut expanded = physical.clone();
        expanded[axis] = 1;
        let maximum = self.function.reshape(maximum, &expanded)?;

        let equal = self.function.compare(ComparisonDirection::Equal, values, maximum, Signedness::Signed)?;
        let nan = self.function.compare(ComparisonDirection::NotEqual, values, values, Signedness::Signed)?;
        let winners = self.function.or(equal, nan)?;
        let winners = self.function.and(valid, winners)?;

        let indices = self.iota(operation, &physical, axis, DataType::I32)?;
        let sentinel = self.function.scalar(ScalarType::I32, i32::MAX as u64)?;
        let candidates = self.function.select(winners, indices, sentinel)?;
        self.reduce_axis(operation, Reduction::Minimum, candidates, axis, Signedness::Signed)
    }

    /// Appends the [`ReduceOperation`] `reduce` over `input`, masking physical padding with the operator identity and
    /// propagating floating-point NaNs across extrema.
    pub(super) fn reduce_array(
        &mut self,
        reduce: &ReduceOperation,
        input: &Expression,
        input_type: &ArrayType,
    ) -> Result<TileValue, Error> {
        let operation = reduce.name();
        let source = input_type.data_type();
        if reduce.output_sharding().is_some() {
            return Err(unsupported(operation, "output shardings are unsupported"));
        }
        if matches!(reduce.kind(), ReductionKind::Mean | ReductionKind::LogSumExp) {
            return Err(unsupported(operation, "reduction kind is outside the cuTile subset"));
        }
        if is_fp8(source) {
            return Err(unsupported(operation, "FP8 reductions require explicit widening"));
        }
        if matches!(reduce.kind(), ReductionKind::Any | ReductionKind::All) && source != DataType::Boolean {
            return Err(unsupported(operation, "Boolean reductions require Boolean inputs"));
        }
        if matches!(reduce.kind(), ReductionKind::Sum | ReductionKind::Product) && source == DataType::Boolean {
            return Err(unsupported(operation, "numeric reductions reject Boolean inputs"));
        }
        if reduce.axes().is_empty() {
            return self.emit(input);
        }
        let input_shape = validate_shape(operation, input_type)?;

        // Narrow sums and products accumulate in `f32` and round once to the output element type.
        let accumulated = if matches!(reduce.kind(), ReductionKind::Sum | ReductionKind::Product)
            && matches!(source, DataType::BF16 | DataType::F16)
        {
            DataType::F32
        } else {
            source
        };
        let accumulated_scalar = element(operation, accumulated)?;
        let (reduction, identity_bits) = match reduce.kind() {
            ReductionKind::Sum => (Reduction::Sum, 0),
            ReductionKind::Product => (Reduction::Product, one_bits(accumulated_scalar)),
            ReductionKind::Mean | ReductionKind::LogSumExp => unreachable!(),
            ReductionKind::Max if accumulated == DataType::Boolean => (Reduction::Or, 0),
            ReductionKind::Max => (Reduction::Maximum, min_bound_bits(accumulated)),
            ReductionKind::Min if accumulated == DataType::Boolean => (Reduction::And, 1),
            ReductionKind::Min => (Reduction::Minimum, max_bound_bits(accumulated)),
            ReductionKind::Any => (Reduction::Or, 0),
            ReductionKind::All => (Reduction::And, 1),
        };

        let mask = self.shape_mask(&input_shape)?;
        let valid = self.emit(&mask)?;
        let argument = self.converted(operation, input, source, accumulated)?;
        let identity = self.function.scalar(accumulated_scalar, identity_bits)?;
        let mut result = self.function.select(valid, argument, identity)?;

        // Removing axes from the end preserves the original indices of the remaining axes.
        let mut axes = reduce.axes().to_vec();
        axes.sort_unstable_by(|left, right| right.cmp(left));
        for axis in axes {
            result = self.reduce_axis(operation, reduction, result, axis, signedness(accumulated))?;
        }
        let result = self.canonicalize_extremum(reduction, result, accumulated_scalar)?;
        self.convert(operation, result, accumulated, source)
    }

    /// Appends the inclusive [`CumulativeOperation`] `cumulative` over one axis of `input`, masking physical padding
    /// along the scanned axis with the operator identity when that axis is not a power of two and propagating
    /// floating-point NaNs.
    pub(super) fn cumulative_array(
        &mut self,
        cumulative: &CumulativeOperation,
        input: &Expression,
        input_type: &ArrayType,
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        let operation = cumulative.name();
        let data_type = input_type.data_type();
        let target = element(operation, data_type)?;
        let (reduction, identity_bits) = match cumulative.kind() {
            CumulativeKind::Sum => {
                // Match the scan identity so padding cannot flip a negative zero at the start of a reverse sum.
                let negative_zero = if data_type.is_floating_point() { 1u64 << (data_type.bit_width() - 1) } else { 0 };
                (Reduction::Sum, negative_zero)
            }
            CumulativeKind::Product => (Reduction::Product, one_bits(target)),
            CumulativeKind::LogSumExp => {
                return Err(unsupported(operation, "cumulative `log_sum_exp` is outside the cuTile subset"));
            }
            CumulativeKind::Max => (Reduction::Maximum, min_bound_bits(data_type)),
            CumulativeKind::Min => (Reduction::Minimum, max_bound_bits(data_type)),
        };

        if is_fp8(data_type) {
            return Err(unsupported(operation, "FP8 cumulative scans require explicit widening"));
        }

        let input_shape = validate_shape(operation, input_type)?;
        let axis = cumulative.axis();
        let reverse = cumulative.reverse();
        let value = self.emit(input)?;
        let padded = if input_shape[axis].is_power_of_two() {
            value
        } else {
            let mut dimensions = vec![1; input_shape.len()];
            dimensions[axis] = physical[axis];
            let local = self.function.iota(physical[axis], ScalarType::I32)?;
            let local = self.function.reshape(local, &dimensions)?;
            let extent = self.function.scalar(ScalarType::I32, input_shape[axis] as u64)?;
            let valid = self.function.compare(ComparisonDirection::LessThan, local, extent, Signedness::Signed)?;
            let identity = self.function.scalar(target, identity_bits)?;
            self.function.select(valid, value, identity)?
        };

        self.enter(operation)?;
        let scanned = self.function.scan(reduction, padded, axis, reverse, signedness(data_type));
        self.depth -= 1;
        self.canonicalize_extremum(reduction, scanned?, target)
    }

    /// Appends one axis reduction, counting its scalar combiner against the region nesting limit.
    fn reduce_axis(
        &mut self,
        operation: &'static str,
        reduction: Reduction,
        value: TileValue,
        axis: usize,
        signedness: Signedness,
    ) -> Result<TileValue, Error> {
        self.enter(operation)?;
        let result = self.function.reduce(reduction, value, axis, signedness);
        self.depth -= 1;
        result
    }

    /// Normalizes floating-point extrema to the cuTile backend's canonical quiet NaN bits. The combiner can choose a
    /// different payload, and a singleton reduction or prefix can bypass the combiner entirely.
    fn canonicalize_extremum(
        &mut self,
        reduction: Reduction,
        value: TileValue,
        element: ScalarType,
    ) -> Result<TileValue, Error> {
        if !matches!(reduction, Reduction::Maximum | Reduction::Minimum) {
            return Ok(value);
        }
        let bits = match element {
            ScalarType::BF16 => bf16::NAN.to_bits() as u64,
            ScalarType::F16 => f16::NAN.to_bits() as u64,
            ScalarType::F32 => f32::NAN.to_bits() as u64,
            ScalarType::F64 => f64::NAN.to_bits(),
            _ => return Ok(value),
        };

        let is_nan = self.function.compare(ComparisonDirection::NotEqual, value, value, Signedness::Signed)?;
        let nan = self.function.scalar(element, bits)?;
        self.function.select(is_nan, nan, value)
    }
}

#[cfg(test)]
mod tests {
    use cutile_ir::ir::Attribute;
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ARG_MAX_OPERATION_NAME, ArgMax, ArgMin, ArgMinOperation, Array, ArrayOperation, LogicalMesh, Neg, Sharding,
        Typed,
    };
    use ryft_macros::kernel;

    use crate::kernels::cutile::lowering::tests::{
        array_body, empty_lowering, fragment_definition, lower_array, lowered, rejection,
    };
    use crate::kernels::cutile::tiles::{Function, pointer, tile};

    use super::*;

    #[test]
    fn test_lowering_argmax_array() {
        #[kernel(crate = "ryft_kernels")]
        fn indices(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            output.store(input.load().argmax(-1));
        }

        #[kernel(crate = "ryft_kernels")]
        fn specialized<const AXIS: usize>(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            output.store(input.load().argmax(AXIS));
        }

        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let negative = indices::definition(&matrix).unwrap();
        let positive = specialized::definition::<1>(&matrix).unwrap();
        assert_eq!(lowered(&negative).text(), lowered(&positive).text());

        // Exclude padding from both reductions, and let a valid NaN suppress every ordinary maximum.
        assert_eq!(
            array_body(ArrayOperation::ArgMax(ArgMaxOperation::new(1, DataType::I32)), std::slice::from_ref(&matrix))
                .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = reshape %1 : tile<2xi32> -> tile<2x1xi32>
                %3 = iota : tile<4xi32>
                %4 = reshape %3 : tile<4xi32> -> tile<1x4xi32>
                %5 = constant <i32: 2> : tile<i32>
                %6 = reshape %5 : tile<i32> -> tile<1x1xi32>
                %7 = broadcast %6 : tile<1x1xi32> -> tile<2x1xi32>
                %8 = cmpi less_than %2, %7, signed : tile<2x1xi32> -> tile<2x1xi1>
                %9 = constant <i32: 3> : tile<i32>
                %10 = reshape %9 : tile<i32> -> tile<1x1xi32>
                %11 = broadcast %10 : tile<1x1xi32> -> tile<1x4xi32>
                %12 = cmpi less_than %4, %11, signed : tile<1x4xi32> -> tile<1x4xi1>
                %13 = broadcast %8 : tile<2x1xi1> -> tile<2x4xi1>
                %14 = broadcast %12 : tile<1x4xi1> -> tile<2x4xi1>
                %15 = andi %13, %14 : tile<2x4xi1>
                %16 = constant <f32: -inf> : tile<f32>
                %17 = reshape %16 : tile<f32> -> tile<1x1xf32>
                %18 = broadcast %17 : tile<1x1xf32> -> tile<2x4xf32>
                %19 = select %15, %0, %18 : tile<2x4xi1>, tile<2x4xf32>
                %20 = reduce %19 dim=1 identities=[-inf] : tile<2x4xf32> -> tile<2xf32> {
                ^bb0(%21: tile<f32>, %22: tile<f32>):
                  %23 = maxf %21, %22 propagate_nan : tile<f32>
                  yield %23 : tile<f32>
                }
                %24 = reshape %20 : tile<2xf32> -> tile<2x1xf32>
                %25 = broadcast %24 : tile<2x1xf32> -> tile<2x4xf32>
                %26 = cmpf equal ordered %0, %25 : tile<2x4xf32> -> tile<2x4xi1>
                %27 = cmpf not_equal unordered %0, %0 : tile<2x4xf32> -> tile<2x4xi1>
                %28 = ori %26, %27 : tile<2x4xi1>
                %29 = andi %15, %28 : tile<2x4xi1>
                %30 = iota : tile<4xi64>
                %31 = reshape %30 : tile<4xi64> -> tile<1x4xi64>
                %32 = broadcast %31 : tile<1x4xi64> -> tile<2x4xi64>
                %33 = trunci %32 : tile<2x4xi64> -> tile<2x4xi32>
                %34 = constant <i32: 2147483647> : tile<i32>
                %35 = reshape %34 : tile<i32> -> tile<1x1xi32>
                %36 = broadcast %35 : tile<1x1xi32> -> tile<2x4xi32>
                %37 = select %29, %33, %36 : tile<2x4xi1>, tile<2x4xi32>
                %38 = reduce %37 dim=1 identities=[2147483647] : tile<2x4xi32> -> tile<2xi32> {
                ^bb0(%39: tile<i32>, %40: tile<i32>):
                  %41 = mini %39, %40 signed : tile<i32>
                  yield %41 : tile<i32>
                }
            "},
        );

        let negative_nan = f32::from_bits(0xffc0_1234);
        let rows = [
            [5.0, 5.0, 0.0],
            [-1.0, -0.0, 0.0],
            [f32::INFINITY, negative_nan, f32::NAN],
            [f32::NAN, negative_nan, 1.0],
            [f32::NEG_INFINITY; 3],
            [0.0, 1.0, f32::INFINITY],
        ];

        let input = Array::matrix(rows.len(), 3, rows.concat()).unwrap();
        let expected = Array::vector(vec![0i32, 1, 1, 0, 0, 2]).unwrap();
        let definition = indices::definition(&input.r#type()).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![expected]));
        assert_eq!(lowered(&definition).grid(), [1, 1, 1]);

        for shape in [[3, 2], [1, 2]] {
            let input = ArrayType::new_static(DataType::F32, shape);
            let body = array_body(ArrayOperation::ArgMax(ArgMaxOperation::new(0, DataType::I32)), &[input]).unwrap();
            assert_eq!(body.matches(" dim=0 ").count(), 2);
        }

        let empty = indices::definition(&ArrayType::new_static(DataType::F32, [0, 3])).unwrap();
        assert_eq!(
            rejection(&empty),
            ("parameter", "zero-sized external arrays have no admitted CUDA pointer contract".to_owned()),
        );

        // Argmin is the argmax of the negated input, which also holds for ties, signed zeros and NaNs on the host.
        assert_eq!(input.argmin(-1), input.neg().unwrap().argmax(-1));
        let argmin = |index_data_type| ArrayOperation::ArgMin(ArgMinOperation::new(1, index_data_type));
        let body = array_body(argmin(DataType::I32), std::slice::from_ref(&matrix)).unwrap();
        assert!(body.starts_with("%1 = negf %0 : tile<2x4xf32>\n"));
        assert_eq!(body.matches("maxf").count(), 1);
        assert!(matches!(
            array_body(argmin(DataType::I64), std::slice::from_ref(&matrix)),
            Err(Error::Unsupported { operation: "argmin", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));

        let operation = ArrayOperation::ArgMax(ArgMaxOperation::new(1, DataType::I64));
        let output = ArrayType::new_static(DataType::I64, [2]);
        let definition = fragment_definition(&operation, &[matrix], &output);
        assert_eq!(
            rejection(&definition),
            (ARG_MAX_OPERATION_NAME, "argmax requires F32 inputs and I32 indices".to_owned()),
        );
    }

    #[test]
    fn test_lowering_reduce_array() {
        for (r#type, kind) in [
            (ArrayType::scalar(DataType::F16), ReductionKind::Sum),
            (ArrayType::new_static(DataType::F32, [3]), ReductionKind::Max),
            (ArrayType::scalar(DataType::I32), ReductionKind::Min),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![], kind));
            assert_eq!(array_body(operation, &[r#type]).unwrap(), "");
        }

        // Narrow `f16` and `bf16` sums accumulate in `f32` and round once to the output element type.
        for (data_type, element) in [(DataType::F16, "f16"), (DataType::BF16, "bf16")] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0, 1], ReductionKind::Sum));
            assert_eq!(
                array_body(operation, &[ArrayType::new_static(data_type, [2, 2])]).unwrap(),
                formatdoc! {"
                    %1 = iota : tile<2xi32>
                    %2 = reshape %1 : tile<2xi32> -> tile<2x1xi32>
                    %3 = iota : tile<2xi32>
                    %4 = reshape %3 : tile<2xi32> -> tile<1x2xi32>
                    %5 = constant <i32: 2> : tile<i32>
                    %6 = reshape %5 : tile<i32> -> tile<1x1xi32>
                    %7 = broadcast %6 : tile<1x1xi32> -> tile<2x1xi32>
                    %8 = cmpi less_than %2, %7, signed : tile<2x1xi32> -> tile<2x1xi1>
                    %9 = constant <i32: 2> : tile<i32>
                    %10 = reshape %9 : tile<i32> -> tile<1x1xi32>
                    %11 = broadcast %10 : tile<1x1xi32> -> tile<1x2xi32>
                    %12 = cmpi less_than %4, %11, signed : tile<1x2xi32> -> tile<1x2xi1>
                    %13 = broadcast %8 : tile<2x1xi1> -> tile<2x2xi1>
                    %14 = broadcast %12 : tile<1x2xi1> -> tile<2x2xi1>
                    %15 = andi %13, %14 : tile<2x2xi1>
                    %16 = ftof %0 : tile<2x2x{element}> -> tile<2x2xf32>
                    %17 = constant <f32: 0.0> : tile<f32>
                    %18 = reshape %17 : tile<f32> -> tile<1x1xf32>
                    %19 = broadcast %18 : tile<1x1xf32> -> tile<2x2xf32>
                    %20 = select %15, %16, %19 : tile<2x2xi1>, tile<2x2xf32>
                    %21 = reduce %20 dim=1 identities=[0] : tile<2x2xf32> -> tile<2xf32> {{
                    ^bb0(%22: tile<f32>, %23: tile<f32>):
                      %24 = addf %22, %23 : tile<f32>
                      yield %24 : tile<f32>
                    }}
                    %25 = reduce %21 dim=0 identities=[0] : tile<2xf32> -> tile<f32> {{
                    ^bb0(%26: tile<f32>, %27: tile<f32>):
                      %28 = addf %26, %27 : tile<f32>
                      yield %28 : tile<f32>
                    }}
                    %29 = ftof %25 : tile<f32> -> tile<{element}>
                "},
            );
        }

        // Only valid NaNs reach the combiner. Normalize the final scalar once.
        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Min)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: inf> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = reduce %9 dim=0 identities=[inf] : tile<4xf32> -> tile<f32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = minf %11, %12 propagate_nan : tile<f32>
                  yield %13 : tile<f32>
                }
                %14 = cmpf not_equal unordered %10, %10 : tile<f32> -> tile<i1>
                %15 = constant <f32: nan> : tile<f32>
                %16 = select %14, %15, %10 : tile<i1>, tile<f32>
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Product)),
                &[ArrayType::new_static(DataType::F32, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <f32: 1.0> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<2xf32>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xf32>
                %10 = reduce %9 dim=0 identities=[1] : tile<2xf32> -> tile<f32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = mulf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
            "},
        );
    }

    #[test]
    fn test_lowering_reduce_array_integer_and_boolean_identities() {
        for (kind, data_type, element, identity, combiner) in [
            (ReductionKind::Max, DataType::U16, "i16", 0, "maxi %11, %12 unsigned"),
            (ReductionKind::Min, DataType::I8, "i8", 127, "mini %11, %12 signed"),
            (ReductionKind::Max, DataType::Boolean, "i1", 0, "ori %11, %12"),
            (ReductionKind::Min, DataType::Boolean, "i1", 1, "andi %11, %12"),
            (ReductionKind::Any, DataType::Boolean, "i1", 0, "ori %11, %12"),
            (ReductionKind::All, DataType::Boolean, "i1", 1, "andi %11, %12"),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
            assert_eq!(
                array_body(operation, &[ArrayType::new_static(data_type, [2])]).unwrap(),
                formatdoc! {"
                    %1 = iota : tile<2xi32>
                    %2 = constant <i32: 2> : tile<i32>
                    %3 = reshape %2 : tile<i32> -> tile<1xi32>
                    %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                    %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                    %6 = constant <{element}: {identity}> : tile<{element}>
                    %7 = reshape %6 : tile<{element}> -> tile<1x{element}>
                    %8 = broadcast %7 : tile<1x{element}> -> tile<2x{element}>
                    %9 = select %5, %0, %8 : tile<2xi1>, tile<2x{element}>
                    %10 = reduce %9 dim=0 identities=[{identity}] : tile<2x{element}> -> tile<{element}> {{
                    ^bb0(%11: tile<{element}>, %12: tile<{element}>):
                      %13 = {combiner} : tile<{element}>
                      yield %13 : tile<{element}>
                    }}
                "},
            );
        }
    }

    #[test]
    fn test_lowering_reduce_array_errors() {
        for (kind, input_type, expected_reason) in [
            (
                ReductionKind::Mean,
                ArrayType::new_static(DataType::F32, [2]),
                "reduction kind is outside the cuTile subset",
            ),
            (
                ReductionKind::LogSumExp,
                ArrayType::new_static(DataType::F32, [2]),
                "reduction kind is outside the cuTile subset",
            ),
            (
                ReductionKind::Max,
                ArrayType::new_static(DataType::F8E4M3FN, [2]),
                "FP8 reductions require explicit widening",
            ),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind));
            assert!(matches!(
                array_body(operation, &[input_type]),
                Err(Error::Unsupported { operation: "reduce", reason }) if reason == expected_reason,
            ));
        }

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let sharded_input = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let requested = ArrayOperation::Reduce(
            ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh, 0))
                .unwrap(),
        );

        assert!(matches!(
            lower_array(&requested, &[sharded_input]),
            Err(Error::Unsupported { operation: "reduce", reason }) if reason == "output shardings are unsupported",
        ));
    }

    #[test]
    fn test_lowering_cumulative_array() {
        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                &[ArrayType::new_static(DataType::I32, [4])],
            )
            .unwrap(),
            indoc! {"
                %1 = scan %0 dim=0 reverse=false identities=[0] : tile<4xi32> -> tile<4xi32> {
                ^bb0(%2: tile<i32>, %3: tile<i32>):
                  %4 = addi %2, %3 : tile<i32>
                  yield %4 : tile<i32>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Product).with_reverse(true)),
                &[ArrayType::new_static(DataType::U16, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <i16: 1> : tile<i16>
                %7 = reshape %6 : tile<i16> -> tile<1xi16>
                %8 = broadcast %7 : tile<1xi16> -> tile<4xi16>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xi16>
                %10 = scan %9 dim=0 reverse=true identities=[1] : tile<4xi16> -> tile<4xi16> {
                ^bb0(%11: tile<i16>, %12: tile<i16>):
                  %13 = muli %11, %12 : tile<i16>
                  yield %13 : tile<i16>
                }
            "},
        );
    }

    #[test]
    fn test_lowering_cumulative_array_signed_zero() {
        let operation = ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum).with_reverse(true));
        for values in [vec![-0.0f32], vec![1.0, 2.0, -0.0]] {
            let input = Array::vector(values).unwrap();
            let vector = input.r#type().into_owned();
            let definition = fragment_definition(&operation, std::slice::from_ref(&vector), &vector);
            let result = definition.interpret(vec![input], 1).unwrap().remove(0);
            assert_eq!(result.elements::<f32>().unwrap().last().unwrap().to_bits(), (-0.0f32).to_bits());
        }

        // The first suffix can combine with the scan identity and, when the extent is three, the padding.
        assert_eq!(
            array_body(operation.clone(), &[ArrayType::new_static(DataType::F32, [1])]).unwrap(),
            indoc! {"
                %1 = scan %0 dim=0 reverse=true identities=[-0] : tile<1xf32> -> tile<1xf32> {
                ^bb0(%2: tile<f32>, %3: tile<f32>):
                  %4 = addf %2, %3 : tile<f32>
                  yield %4 : tile<f32>
                }
            "},
        );
        assert_eq!(
            array_body(operation, &[ArrayType::new_static(DataType::F32, [3])]).unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: -0.0> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = scan %9 dim=0 reverse=true identities=[-0] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = addf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
            "},
        );
    }

    #[test]
    fn test_lowering_cumulative_array_extrema() {
        let input = Array::vector(vec![-0.0f32, 0.0, f32::NAN]).unwrap();
        let vector = input.r#type().into_owned();

        for (kind, reverse, identity, combiner, expected) in [
            (CumulativeKind::Max, false, "-inf", "maxf", [-0.0, 0.0, f32::NAN]),
            (CumulativeKind::Min, true, "inf", "minf", [f32::NAN; 3]),
        ] {
            let operation = ArrayOperation::Cumulative(CumulativeOperation::new(0, kind).with_reverse(reverse));
            let definition = fragment_definition(&operation, std::slice::from_ref(&vector), &vector);
            let result = definition.interpret(vec![input.clone()], 1).unwrap().remove(0);
            let values = result.elements::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(values, expected.map(f32::to_bits));
            assert_eq!(
                array_body(operation, std::slice::from_ref(&vector)).unwrap(),
                formatdoc! {"
                    %1 = iota : tile<4xi32>
                    %2 = constant <i32: 3> : tile<i32>
                    %3 = reshape %2 : tile<i32> -> tile<1xi32>
                    %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                    %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                    %6 = constant <f32: {identity}> : tile<f32>
                    %7 = reshape %6 : tile<f32> -> tile<1xf32>
                    %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                    %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                    %10 = scan %9 dim=0 reverse={reverse} identities=[{identity}] : tile<4xf32> -> tile<4xf32> {{
                    ^bb0(%11: tile<f32>, %12: tile<f32>):
                      %13 = {combiner} %11, %12 propagate_nan : tile<f32>
                      yield %13 : tile<f32>
                    }}
                    %14 = cmpf not_equal unordered %10, %10 : tile<4xf32> -> tile<4xi1>
                    %15 = constant <f32: nan> : tile<f32>
                    %16 = reshape %15 : tile<f32> -> tile<1xf32>
                    %17 = broadcast %16 : tile<1xf32> -> tile<4xf32>
                    %18 = select %14, %17, %10 : tile<4xi1>, tile<4xf32>
                "},
            );
        }
    }

    #[test]
    fn test_lowering_cumulative_array_errors() {
        assert!(matches!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::LogSumExp)),
                &[ArrayType::new_static(DataType::F32, [4])],
            ),
            Err(Error::Unsupported { operation: "cumulative", reason })
                if reason == "cumulative `log_sum_exp` is outside the cuTile subset",
        ));
        assert!(matches!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Max)),
                &[ArrayType::new_static(DataType::F8E4M3FN, [4])],
            ),
            Err(Error::Unsupported { operation: "cumulative", reason })
                if reason == "FP8 cumulative scans require explicit widening",
        ));
    }

    #[test]
    fn test_lowering_canonicalize_extremum() {
        // The textual printer renders every quiet NaN as `nan`, regardless of its sign or payload.
        for (element, expected) in [
            (ScalarType::BF16, &[0xc0, 0x7f][..]),
            (ScalarType::F16, &[0, 0x7e]),
            (ScalarType::F32, &[0, 0, 0xc0, 0x7f]),
            (ScalarType::F64, &[0, 0, 0, 0, 0, 0, 0xf8, 0x7f]),
        ] {
            let (function, arguments) =
                Function::new(vec![tile(&[], element), pointer(element), tile(&[], ScalarType::I1)]);

            let mut lowering = empty_lowering(10);
            lowering.function = function;
            let result = lowering.canonicalize_extremum(Reduction::Maximum, arguments[0], element).unwrap();
            lowering.function.store_pointers(arguments[1], result, arguments[2]).unwrap();
            let module = lowering.function.finish_with_hints("kernel", None, None).unwrap();
            let entry = module.op(module.functions[0]);
            let block = module.block(module.region(entry.regions[0]).blocks[0]);

            let constants = block.ops.iter().flat_map(|&id| &module.op(id).attributes).filter_map(|(_, value)| {
                if let Attribute::DenseElements(constant) = value { Some(constant.data.as_slice()) } else { None }
            });
            assert_eq!(constants.collect::<Vec<_>>(), [expected]);
        }
    }
}
