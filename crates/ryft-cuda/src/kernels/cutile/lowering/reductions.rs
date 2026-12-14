//! Reductions and scans over logical tile axes, excluding the padding of their physical representation.

use cutile_ir::ir::ScalarType;
use ryft_core::{
    ArgMaxOperation, ArrayType, ComparisonDirection, CumulativeKind, CumulativeOperation, DataType, Operation,
    ReduceOperation, ReductionKind,
};

use crate::kernels::cutile::Error;
use crate::kernels::cutile::tiles::{Reduction, Signedness, Value as TileValue};

use super::{
    Expression, Lowering, element, is_fp8, max_bound_bits, min_bound_bits, nan_bits, one_bits, physical_shape,
    signedness, unsupported, validate_shape,
};

impl Lowering {
    /// Selects the first NaN along the reduced axis, or the first maximum when there are no NaNs. The maximum
    /// propagates valid NaNs, so ordinary equality finds no winners in a row containing a NaN. It treats both
    /// signs of zero as equal. Padding must never participate in the index reduction, even for all-infinite rows.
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
            return Err(unsupported(operation, "argmax requires a nonempty axis with I32 indices"));
        }
        let values = self.emit(input)?;
        let maximum = self.reduce_array(
            operation,
            &ReduceOperation::new(vec![axis], ReductionKind::Max),
            &Expression::Tile(values),
            input_type,
            DataType::F32,
            DataType::F32,
        )?;
        let physical = physical_shape(&logical);
        let mut expanded = physical.clone();
        expanded[axis] = 1;
        let maximum = self.function.reshape(maximum, &expanded)?;
        let equal = self.function.compare(ComparisonDirection::Equal, values, maximum, Signedness::Signed)?;
        let nan = self.function.compare(ComparisonDirection::NotEqual, values, values, Signedness::Signed)?;
        let winners = self.function.or(equal, nan)?;
        let mask = self.shape_mask(&logical)?;
        let valid = self.emit(&mask)?;
        let winners = self.function.and(valid, winners)?;
        let indices = self.iota(operation, &physical, axis, DataType::I32)?;
        let sentinel = self.function.scalar(ScalarType::I32, i32::MAX as u64)?;
        let candidates = self.function.select(winners, indices, sentinel)?;
        self.enter(operation)?;
        let result = self.function.reduce(Reduction::Minimum, candidates, axis, Signedness::Signed)?;
        self.depth -= 1;
        Ok(result)
    }

    /// Appends the [`ReduceOperation`] `reduce` over `input`, masking physical padding with the operator identity and
    /// propagating floating-point NaNs across extrema.
    pub(super) fn reduce_array(
        &mut self,
        operation: &'static str,
        reduce: &ReduceOperation,
        input: &Expression,
        input_type: &ArrayType,
        source: DataType,
        data_type: DataType,
    ) -> Result<TileValue, Error> {
        if reduce.output_sharding().is_some() {
            return Err(unsupported(operation, "output shardings are unsupported"));
        }
        match reduce.kind() {
            ReductionKind::Sum | ReductionKind::Product => {}
            ReductionKind::Mean | ReductionKind::LogSumExp => {
                return Err(unsupported(operation, "reduction kind is outside the cuTile subset"));
            }
            ReductionKind::Max | ReductionKind::Min | ReductionKind::Any | ReductionKind::All => {}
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
        // Tile IR extrema ignore NaN, whereas canonical extrema yield NaN whenever any valid reduced element is NaN.
        let mut any_nan = if accumulated.is_floating_point()
            && matches!(reduce.kind(), ReductionKind::Max | ReductionKind::Min)
        {
            let nan = self.function.compare(ComparisonDirection::NotEqual, argument, argument, Signedness::Signed)?;
            Some(self.function.and(valid, nan)?)
        } else {
            None
        };
        let mut axes = reduce.axes().to_vec();
        axes.sort_unstable_by(|left, right| right.cmp(left));
        for axis in axes {
            self.enter(operation)?;
            result = self.function.reduce(reduction, result, axis, signedness(accumulated))?;
            self.depth -= 1;
            if let Some(any_nan) = &mut any_nan {
                self.enter(operation)?;
                *any_nan = self.function.reduce(Reduction::Or, *any_nan, axis, Signedness::Unsigned)?;
                self.depth -= 1;
            }
        }
        if let Some(any_nan) = any_nan {
            let nan = self.function.scalar(accumulated_scalar, nan_bits(accumulated))?;
            result = self.function.select(any_nan, nan, result)?;
        }
        self.convert(operation, result, accumulated, data_type)
    }

    /// Appends the inclusive [`CumulativeOperation`] `cumulative` over one axis of `input`, masking physical padding
    /// along the scanned axis with the operator identity when that axis is not a power of two and propagating
    /// floating-point NaNs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cumulative_array(
        &mut self,
        operation: &'static str,
        cumulative: &CumulativeOperation,
        input: &Expression,
        input_type: &ArrayType,
        source: DataType,
        data_type: DataType,
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        let target = element(operation, data_type)?;
        let (reduction, identity_bits) = match cumulative.kind() {
            CumulativeKind::Sum => {
                // Pad invalid lanes with `-0.0` to preserve negative zero tail sums while `Function::scan` records
                // `0.0` as the scan region identity attribute.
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
        let value = self.converted(operation, input, source, data_type)?;
        let (padded, valid_axis) = if input_shape[axis].is_power_of_two() {
            (value, None)
        } else {
            let mut dimensions = vec![1; input_shape.len()];
            dimensions[axis] = physical[axis];
            let local = self.function.iota(physical[axis], ScalarType::I32)?;
            let local = self.function.reshape(local, &dimensions)?;
            let extent = self.function.scalar(ScalarType::I32, input_shape[axis] as u64)?;
            let valid = self.function.compare(ComparisonDirection::LessThan, local, extent, Signedness::Signed)?;
            let identity = self.function.scalar(target, identity_bits)?;
            (self.function.select(valid, value, identity)?, Some(valid))
        };
        self.enter(operation)?;
        let scanned = self.function.scan(reduction, padded, axis, reverse, signedness(data_type))?;
        self.depth -= 1;
        if data_type.is_floating_point() && matches!(cumulative.kind(), CumulativeKind::Max | CumulativeKind::Min) {
            let mut is_nan = self.function.compare(ComparisonDirection::NotEqual, value, value, Signedness::Signed)?;
            if let Some(valid) = valid_axis {
                is_nan = self.function.and(valid, is_nan)?;
            }
            self.enter(operation)?;
            let prefix_nan = self.function.scan(Reduction::Or, is_nan, axis, reverse, Signedness::Unsigned)?;
            self.depth -= 1;
            let nan = self.function.scalar(target, nan_bits(data_type))?;
            self.function.select(prefix_nan, nan, scanned)
        } else {
            Ok(scanned)
        }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ARG_MAX_OPERATION_NAME, Array, ArrayOperation, LogicalMesh, ProgramError, Sharding, TypeError, Typed,
    };
    use ryft_kernels::KernelError;
    use ryft_macros::kernel;

    use crate::kernels::cutile::lowering::tests::{
        array_body, empty_lowering, fragment_definition, lowered, rejection,
    };

    use super::*;

    #[test]
    fn test_lowering_array_argmax() {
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
        let argmax = |axis, index| ArrayOperation::ArgMax(ArgMaxOperation::new(axis, index));
        assert_eq!(
            array_body(argmax(1, DataType::I32), std::slice::from_ref(&matrix)).unwrap(),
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
                %20 = cmpf not_equal unordered %0, %0 : tile<2x4xf32> -> tile<2x4xi1>
                %21 = andi %15, %20 : tile<2x4xi1>
                %22 = reduce %19 dim=1 identities=[-inf] : tile<2x4xf32> -> tile<2xf32> {
                ^bb0(%23: tile<f32>, %24: tile<f32>):
                  %25 = maxf %23, %24 : tile<f32>
                  yield %25 : tile<f32>
                }
                %26 = reduce %21 dim=1 identities=[0] : tile<2x4xi1> -> tile<2xi1> {
                ^bb0(%27: tile<i1>, %28: tile<i1>):
                  %29 = ori %27, %28 : tile<i1>
                  yield %29 : tile<i1>
                }
                %30 = constant <f32: nan> : tile<f32>
                %31 = reshape %30 : tile<f32> -> tile<1xf32>
                %32 = broadcast %31 : tile<1xf32> -> tile<2xf32>
                %33 = select %26, %32, %22 : tile<2xi1>, tile<2xf32>
                %34 = reshape %33 : tile<2xf32> -> tile<2x1xf32>
                %35 = broadcast %34 : tile<2x1xf32> -> tile<2x4xf32>
                %36 = cmpf equal ordered %0, %35 : tile<2x4xf32> -> tile<2x4xi1>
                %37 = cmpf not_equal unordered %0, %0 : tile<2x4xf32> -> tile<2x4xi1>
                %38 = ori %36, %37 : tile<2x4xi1>
                %39 = iota : tile<2xi32>
                %40 = reshape %39 : tile<2xi32> -> tile<2x1xi32>
                %41 = iota : tile<4xi32>
                %42 = reshape %41 : tile<4xi32> -> tile<1x4xi32>
                %43 = constant <i32: 2> : tile<i32>
                %44 = reshape %43 : tile<i32> -> tile<1x1xi32>
                %45 = broadcast %44 : tile<1x1xi32> -> tile<2x1xi32>
                %46 = cmpi less_than %40, %45, signed : tile<2x1xi32> -> tile<2x1xi1>
                %47 = constant <i32: 3> : tile<i32>
                %48 = reshape %47 : tile<i32> -> tile<1x1xi32>
                %49 = broadcast %48 : tile<1x1xi32> -> tile<1x4xi32>
                %50 = cmpi less_than %42, %49, signed : tile<1x4xi32> -> tile<1x4xi1>
                %51 = broadcast %46 : tile<2x1xi1> -> tile<2x4xi1>
                %52 = broadcast %50 : tile<1x4xi1> -> tile<2x4xi1>
                %53 = andi %51, %52 : tile<2x4xi1>
                %54 = andi %53, %38 : tile<2x4xi1>
                %55 = iota : tile<4xi64>
                %56 = reshape %55 : tile<4xi64> -> tile<1x4xi64>
                %57 = broadcast %56 : tile<1x4xi64> -> tile<2x4xi64>
                %58 = trunci %57 : tile<2x4xi64> -> tile<2x4xi32>
                %59 = constant <i32: 2147483647> : tile<i32>
                %60 = reshape %59 : tile<i32> -> tile<1x1xi32>
                %61 = broadcast %60 : tile<1x1xi32> -> tile<2x4xi32>
                %62 = select %54, %58, %61 : tile<2x4xi1>, tile<2x4xi32>
                %63 = reduce %62 dim=1 identities=[2147483647] : tile<2x4xi32> -> tile<2xi32> {
                ^bb0(%64: tile<i32>, %65: tile<i32>):
                  %66 = mini %64, %65 signed : tile<i32>
                  yield %66 : tile<i32>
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
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));
        assert_eq!(lowered(&definition).grid(), [1, 1, 1]);

        for shape in [[3, 2], [1, 2]] {
            let input = ArrayType::new_static(DataType::F32, shape);
            let body = array_body(argmax(0, DataType::I32), &[input]).unwrap();
            assert_eq!(body.matches(" dim=0 ").count(), 3);
        }
        let axis = TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` axis 2 is out of bounds for rank 2"));
        assert_eq!(
            specialized::definition::<2>(&matrix).map(|_| ()),
            Err(KernelError::Program(ProgramError::Type(axis)))
        );
        let reduced = ArrayType::new_static(DataType::F32, [2, 0]);
        let zero = TypeError::invalid(format!(
            "`{ARG_MAX_OPERATION_NAME}` requires a non-empty axis but axis 1 has extent `0`",
        ));
        assert_eq!(indices::definition(&reduced).map(|_| ()), Err(KernelError::Program(ProgramError::Type(zero))));
        let empty = indices::definition(&ArrayType::new_static(DataType::F32, [0, 3])).unwrap();
        assert_eq!(
            rejection(&empty),
            ("parameter", "zero-sized external arrays have no admitted CUDA pointer contract".to_owned()),
        );
        let operation = argmax(1, DataType::I64);
        let output = ArrayType::new_static(DataType::I64, [2]);
        let definition = fragment_definition(&operation, &[matrix], &output).unwrap();
        assert_eq!(
            rejection(&definition),
            (ARG_MAX_OPERATION_NAME, "argmax requires F32 inputs and I32 indices".to_owned()),
        );
    }

    #[test]
    fn test_lowering_array_reduce() {
        for (r#type, kind) in [
            (ArrayType::scalar(DataType::F16), ReductionKind::Sum),
            (ArrayType::new_static(DataType::F32, [3]), ReductionKind::Max),
            (ArrayType::scalar(DataType::I32), ReductionKind::Min),
        ] {
            let operation = ArrayOperation::Reduce(ReduceOperation::new(vec![], kind));
            assert_eq!(array_body(operation, &[r#type]).unwrap(), "");
        }

        // Narrow `f16` and `bf16` sums accumulate in `f32` and round once to the output element type.
        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0, 1], ReductionKind::Sum)),
                &[ArrayType::new_static(DataType::F16, [2, 2])],
            )
            .unwrap(),
            indoc! {"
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
                %16 = ftof %0 : tile<2x2xf16> -> tile<2x2xf32>
                %17 = constant <f32: 0.0> : tile<f32>
                %18 = reshape %17 : tile<f32> -> tile<1x1xf32>
                %19 = broadcast %18 : tile<1x1xf32> -> tile<2x2xf32>
                %20 = select %15, %16, %19 : tile<2x2xi1>, tile<2x2xf32>
                %21 = reduce %20 dim=1 identities=[0] : tile<2x2xf32> -> tile<2xf32> {
                ^bb0(%22: tile<f32>, %23: tile<f32>):
                  %24 = addf %22, %23 : tile<f32>
                  yield %24 : tile<f32>
                }
                %25 = reduce %21 dim=0 identities=[0] : tile<2xf32> -> tile<f32> {
                ^bb0(%26: tile<f32>, %27: tile<f32>):
                  %28 = addf %26, %27 : tile<f32>
                  yield %28 : tile<f32>
                }
                %29 = ftof %25 : tile<f32> -> tile<f16>
            "},
        );

        // Floating-point extrema reuse the logical mask and operand once and reduce NaN presence over `tile<...xi1>`.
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
                %10 = cmpf not_equal unordered %0, %0 : tile<4xf32> -> tile<4xi1>
                %11 = andi %5, %10 : tile<4xi1>
                %12 = reduce %9 dim=0 identities=[inf] : tile<4xf32> -> tile<f32> {
                ^bb0(%13: tile<f32>, %14: tile<f32>):
                  %15 = minf %13, %14 : tile<f32>
                  yield %15 : tile<f32>
                }
                %16 = reduce %11 dim=0 identities=[0] : tile<4xi1> -> tile<i1> {
                ^bb0(%17: tile<i1>, %18: tile<i1>):
                  %19 = ori %17, %18 : tile<i1>
                  yield %19 : tile<i1>
                }
                %20 = constant <f32: nan> : tile<f32>
                %21 = select %16, %20, %12 : tile<i1>, tile<f32>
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

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Max)),
                &[ArrayType::new_static(DataType::U16, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <i16: 0> : tile<i16>
                %7 = reshape %6 : tile<i16> -> tile<1xi16>
                %8 = broadcast %7 : tile<1xi16> -> tile<2xi16>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xi16>
                %10 = reduce %9 dim=0 identities=[0] : tile<2xi16> -> tile<i16> {
                ^bb0(%11: tile<i16>, %12: tile<i16>):
                  %13 = maxi %11, %12 unsigned : tile<i16>
                  yield %13 : tile<i16>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Min)),
                &[ArrayType::new_static(DataType::I8, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <i8: 127> : tile<i8>
                %7 = reshape %6 : tile<i8> -> tile<1xi8>
                %8 = broadcast %7 : tile<1xi8> -> tile<2xi8>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xi8>
                %10 = reduce %9 dim=0 identities=[127] : tile<2xi8> -> tile<i8> {
                ^bb0(%11: tile<i8>, %12: tile<i8>):
                  %13 = mini %11, %12 signed : tile<i8>
                  yield %13 : tile<i8>
                }
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::All)),
                &[ArrayType::new_static(DataType::Boolean, [2])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<2xi32>
                %2 = constant <i32: 2> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<2xi32>
                %5 = cmpi less_than %1, %4, signed : tile<2xi32> -> tile<2xi1>
                %6 = constant <i1: 1> : tile<i1>
                %7 = reshape %6 : tile<i1> -> tile<1xi1>
                %8 = broadcast %7 : tile<1xi1> -> tile<2xi1>
                %9 = select %5, %0, %8 : tile<2xi1>, tile<2xi1>
                %10 = reduce %9 dim=0 identities=[1] : tile<2xi1> -> tile<i1> {
                ^bb0(%11: tile<i1>, %12: tile<i1>):
                  %13 = andi %11, %12 : tile<i1>
                  yield %13 : tile<i1>
                }
            "},
        );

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
        let sharded_output = requested.infer_output_types(std::slice::from_ref(&sharded_input), &[]).unwrap().remove(0);
        assert!(fragment_definition(&requested, std::slice::from_ref(&sharded_input), &sharded_output).is_none());
        let dummy = Expression::dimension(0);
        assert!(matches!(
            empty_lowering(10).array(&requested, &[&dummy], &[sharded_input], &sharded_output),
            Err(Error::Unsupported { operation: "reduce", reason }) if reason == "output shardings are unsupported",
        ));
    }

    #[test]
    fn test_lowering_array_cumulative() {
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
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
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
                %10 = scan %9 dim=0 reverse=false identities=[0] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = addf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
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

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Max)),
                &[ArrayType::new_static(DataType::F32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = iota : tile<4xi32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = reshape %2 : tile<i32> -> tile<1xi32>
                %4 = broadcast %3 : tile<1xi32> -> tile<4xi32>
                %5 = cmpi less_than %1, %4, signed : tile<4xi32> -> tile<4xi1>
                %6 = constant <f32: -inf> : tile<f32>
                %7 = reshape %6 : tile<f32> -> tile<1xf32>
                %8 = broadcast %7 : tile<1xf32> -> tile<4xf32>
                %9 = select %5, %0, %8 : tile<4xi1>, tile<4xf32>
                %10 = scan %9 dim=0 reverse=false identities=[-inf] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = maxf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
                %14 = cmpf not_equal unordered %0, %0 : tile<4xf32> -> tile<4xi1>
                %15 = andi %5, %14 : tile<4xi1>
                %16 = scan %15 dim=0 reverse=false identities=[0] : tile<4xi1> -> tile<4xi1> {
                ^bb0(%17: tile<i1>, %18: tile<i1>):
                  %19 = ori %17, %18 : tile<i1>
                  yield %19 : tile<i1>
                }
                %20 = constant <f32: nan> : tile<f32>
                %21 = reshape %20 : tile<f32> -> tile<1xf32>
                %22 = broadcast %21 : tile<1xf32> -> tile<4xf32>
                %23 = select %16, %22, %10 : tile<4xi1>, tile<4xf32>
            "},
        );

        assert_eq!(
            array_body(
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Min).with_reverse(true)),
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
                %10 = scan %9 dim=0 reverse=true identities=[inf] : tile<4xf32> -> tile<4xf32> {
                ^bb0(%11: tile<f32>, %12: tile<f32>):
                  %13 = minf %11, %12 : tile<f32>
                  yield %13 : tile<f32>
                }
                %14 = cmpf not_equal unordered %0, %0 : tile<4xf32> -> tile<4xi1>
                %15 = andi %5, %14 : tile<4xi1>
                %16 = scan %15 dim=0 reverse=true identities=[0] : tile<4xi1> -> tile<4xi1> {
                ^bb0(%17: tile<i1>, %18: tile<i1>):
                  %19 = ori %17, %18 : tile<i1>
                  yield %19 : tile<i1>
                }
                %20 = constant <f32: nan> : tile<f32>
                %21 = reshape %20 : tile<f32> -> tile<1xf32>
                %22 = broadcast %21 : tile<1xf32> -> tile<4xf32>
                %23 = select %16, %22, %10 : tile<4xi1>, tile<4xf32>
            "},
        );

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
}
