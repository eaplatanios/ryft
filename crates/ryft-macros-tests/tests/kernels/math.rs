//! Kernel math functions compared with independent whole-array traces and host results.

use pretty_assertions::assert_eq;

use core_alias::operations::Complex as _;
use core_alias::{
    ARG_MAX_OPERATION_NAME, ArgMax, Array, ArrayType, BlockQuantizedValue, COMPLEX_OPERATION_NAME, Complex, Conjugate,
    ConvertElementType, CountLeadingZeros, DOT_OPERATION_NAME, DataType, Dot, DotAlgorithmPreset, DotDimensionNumbers,
    DotInputPrecision, DotPrecision, ProgramError, REDUCE_OPERATION_NAME, ReferenceRead, ReferenceWrite,
    SCALED_DOT_OPERATION_NAME, ScaledDot, Shift, TypeError, Typed, Xor, bf16,
};
use kernels_alias::KernelParameterAccess::{ReadOnly, WriteOnly};
use kernels_alias::{Grid, KernelCallOperation, KernelDefinition, KernelError, KernelParameter, KernelTracer};

/// Constructs the whole-array signature independently of the generated definition.
fn operation(inputs: &[&Array], output: &Array) -> KernelCallOperation {
    let mut parameters = inputs
        .iter()
        .map(|input| KernelParameter::whole_array(input.r#type().into_owned(), ReadOnly).unwrap())
        .collect::<Vec<_>>();
    parameters.push(KernelParameter::whole_array(output.r#type().into_owned(), WriteOnly).unwrap());
    KernelCallOperation::new(Grid::empty(), parameters).unwrap()
}

/// Compares the complete body, kernel identity and output against the given trace and independent expected value.
fn check_definition(generated: KernelDefinition, inputs: Vec<Array>, explicit: KernelDefinition, expected: Array) {
    generated.verify().unwrap();
    assert_eq!(generated.body().to_string(), explicit.body().to_string());
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
    assert_eq!(generated.interpret(inputs, 1).unwrap(), vec![expected]);
}

/// Traces an explicit contraction with the expected dimension pairs, precision and accumulation type.
fn check_dot(
    generated: KernelDefinition,
    left: Array,
    right: Array,
    dimensions: DotDimensionNumbers,
    precision: DotPrecision,
    accumulation_type: Option<DataType>,
    expected: Array,
) {
    let explicit = KernelDefinition::trace(operation(&[&left, &right], &expected), |(references, _)| {
        let product = references[0].read()?.dot_with_configuration(
            &references[1].read()?,
            &dimensions,
            precision,
            accumulation_type,
            None,
            None,
        )?;
        references[2].write(&product)
    })
    .unwrap();
    check_definition(generated, vec![left, right], explicit, expected);
}

#[test]
fn test_kernel_integer_metadata() {
    // Forward both expression and literal fragments through the attribute and the staged body.
    macro_rules! define_kernel {
        ($rank:literal, $axis:expr, $offset:literal, $first:expr) => {
            /// Preserves the first element and replaces the rest with their one-based positions.
            #[ryft_macros::kernel(crate = "kernels_alias", grid(i = input.shape()[$axis]))]
            fn positions(
                #[input(data_type = I32, rank = $rank, block = [1], index = [i])] input: &Array,
                #[output(data_type = I32, shape = [input.shape()[$axis]], block = [1], index = [i])] output: &mut Array,
            ) {
                let position = $offset + i;
                output.store(select($first == i, input.load(), (position as i32).broadcast([1], [])));
            }
        };
    }

    define_kernel!(0b0_1u16, (0o0_i8), 0x01_u64, (0usize));
    let input = Array::vector(vec![9i32, 8, 7]).unwrap();
    assert_eq!(positions(&input), Array::vector(vec![9i32, 2, 3]));
}

#[test]
fn test_kernel_permutation_axes() {
    /// Transposes a matrix and reverses the leading result axis.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn literal(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[1], input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().transpose([1, 0]).reverse([0]));
    }

    /// Uses the same axis parameters for output extents and staged operations.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn permute<const FIRST: usize, const SECOND: usize>(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[FIRST], input.shape()[SECOND]])] output: &mut Array,
    ) {
        output.store(input.load().transpose([FIRST, SECOND]).reverse([SECOND]));
    }

    let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
    let matrix = input.r#type().into_owned();
    check_definition(
        permute::definition::<1, 0>(&matrix).unwrap(),
        vec![input],
        literal::definition(&matrix).unwrap(),
        Array::matrix(3, 2, vec![3i32, 6, 2, 5, 1, 4]).unwrap(),
    );
    let error = TypeError::invalid("shape axis `2` is out of bounds for kernel input `input` with rank `2`");
    assert_eq!(permute::definition::<2, 0>(&matrix).map(|_| ()), Err(KernelError::Type(error)));
}

#[test]
fn test_kernel_reduction_and_broadcast_axes() {
    /// Repeats the sum of each row along the columns.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn literal(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [2, 3])] output: &mut Array,
    ) {
        output.store(input.load().sum([1]).broadcast([2, 3], [0]));
    }

    /// Preserves the surviving dimension during broadcasting.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn repeated<const REDUCED: usize, const RETAINED: usize>(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [2, 3])] output: &mut Array,
    ) {
        output.store(input.load().sum([REDUCED]).broadcast([2, 3], [RETAINED]));
    }

    let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(repeated::<0, 1, _>(&input), Array::matrix(2, 3, vec![5i32, 7, 9, 5, 7, 9]));
    let matrix = input.r#type().into_owned();
    check_definition(
        repeated::definition::<1, 0>(&matrix).unwrap(),
        vec![input],
        literal::definition(&matrix).unwrap(),
        Array::matrix(2, 3, vec![6i32, 6, 6, 15, 15, 15]).unwrap(),
    );
}

#[test]
fn test_kernel_reduction_keep_dims_axes() {
    /// Reduces an empty dimension while retaining its position in the shape.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn keep<const AXIS: usize>(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [2, 1])] output: &mut Array,
    ) {
        output.store(input.load().sum_keep_dims([AXIS]));
    }

    /// Checks a mixed list before restoring any dimensions.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn both<const AXIS: usize>(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [1, 1])] output: &mut Array,
    ) {
        output.store(input.load().reduce_sum_keep_dims([0, AXIS]));
    }

    let empty = Array::matrix(2, 0, Vec::<i32>::new()).unwrap();
    assert_eq!(keep::<1, _>(&empty), Array::matrix(2, 1, vec![0i32, 0]));
    let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(both::<1, _>(&input), Array::matrix(1, 1, vec![21i32]));
    let error = TypeError::invalid(format!("`{REDUCE_OPERATION_NAME}` contains duplicate axis 0"));
    assert_eq!(
        both::definition::<0>(&input.r#type()).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error)))
    );
    let error = TypeError::invalid(format!("`{REDUCE_OPERATION_NAME}` axis 2 is out of bounds for rank 2"));
    assert_eq!(
        keep::definition::<2>(&input.r#type()).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error)))
    );
}

#[test]
fn test_kernel_dot_vectors() {
    /// Contracts the only axis on each side.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn inner(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        output.store(left.load().dot(right.load(), contracting = ([0], [0])));
    }

    /// Preserves both axes by specifying an empty contraction.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn outer(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load().dot(right.load(), contracting = ([], [])));
    }

    let left = Array::vector(vec![2f32, -3.0]).unwrap();
    let right = Array::vector(vec![3f32, 5.0]).unwrap();
    let expected = Array::scalar(-9f32).unwrap();
    assert_eq!(inner(&left, &right), Ok(expected.clone()));
    check_dot(
        inner::definition(&left.r#type(), &right.r#type()).unwrap(),
        left.clone(),
        right.clone(),
        DotDimensionNumbers::inner_product(),
        DotPrecision::default(),
        None,
        expected,
    );
    check_dot(
        outer::definition(&left.r#type(), &right.r#type()).unwrap(),
        left,
        right,
        DotDimensionNumbers::default(),
        DotPrecision::default(),
        None,
        Array::matrix(2, 2, vec![6f32, 10.0, -9.0, -15.0]).unwrap(),
    );
}

#[test]
fn test_kernel_dot_transposed() {
    /// Pairs rows without staging a transpose.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn rows(
        #[input(data_type = F32, rank = 2)] left: &Array,
        #[input(data_type = F32, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load().dot(
            right.load(),
            precision = DotAlgorithmPreset::F32_F32_F32,
            contracting = ([1], [1]),
        ));
    }

    let left = Array::matrix(2, 3, vec![1f32, 2.0, 3.0, -1.0, 0.0, 4.0]).unwrap();
    let right = Array::matrix(4, 3, vec![1f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0]).unwrap();
    check_dot(
        rows::definition(&left.r#type(), &right.r#type()).unwrap(),
        left,
        right,
        DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]),
        DotAlgorithmPreset::F32_F32_F32.into(),
        None,
        Array::matrix(2, 4, vec![1f32, 2.0, 3.0, 14.0, -1.0, 0.0, 4.0, 11.0]).unwrap(),
    );
}

/// A caller-defined precision for both inputs, resolved relative to the kernel's declaring module.
const PRECISION: (DotInputPrecision, DotInputPrecision) = (DotInputPrecision::Highest, DotInputPrecision::High);

#[test]
fn test_kernel_dot_batched() {
    /// Contracts each batch separately with an explicit accumulation type.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn batched(
        #[input(data_type = BF16, rank = 3)] left: &Array,
        #[input(data_type = BF16, rank = 3)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], left.shape()[1], right.shape()[2]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(
            right.load(),
            contracting = ([2], [1]),
            batch = ([0], [0]),
            precision = self::PRECISION,
        ));
    }

    /// Specializes the batch and contracting axes together with the accumulation type.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn specialized<T: core_alias::ArrayElement, const K: usize, const N: usize, const B: usize>(
        #[input(data_type = BF16, rank = 3)] left: &Array,
        #[input(data_type = BF16, rank = 3)] right: &Array,
        #[output(data_type = T, shape = [left.shape()[B], left.shape()[1], right.shape()[2]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<T>(
            right.load(),
            contracting = ([K], [N]),
            batch = ([B], [B]),
            precision = self::PRECISION,
        ));
    }

    // The first sum, 257, rounds to 256 if the product is accumulated in `BF16` and only widened afterwards.
    let left = Array::from_elements(
        ArrayType::new_static(DataType::BF16, [2, 1, 2]),
        &[256.0, 1.0, -2.0, 3.0].map(bf16::from_f32),
    )
    .unwrap();
    let right = Array::from_elements(
        ArrayType::new_static(DataType::BF16, [2, 2, 2]),
        &[1.0, 0.0, 1.0, 1.0, 2.0, -1.0, 1.0, 4.0].map(bf16::from_f32),
    )
    .unwrap();
    let literal = batched::definition(&left.r#type(), &right.r#type()).unwrap();
    let expected =
        Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 2]), &[257f32, 1.0, -1.0, 14.0]).unwrap();
    check_definition(
        specialized::definition::<f32, 2, 1, 0>(&left.r#type(), &right.r#type()).unwrap(),
        vec![left.clone(), right.clone()],
        literal.clone(),
        expected.clone(),
    );
    check_dot(
        literal,
        left,
        right,
        DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
        PRECISION.into(),
        Some(DataType::F32),
        expected,
    );
}

#[test]
fn test_kernel_dot_with_cotangent_type() {
    /// Rounds the output cotangent before computing the two input gradients.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(right.load(), cotangent = bf16));
    }

    let values = [1., -1.].map(bf16::from_f32);
    let left = Array::matrix(2, 1, values.to_vec()).unwrap();
    let right = Array::matrix(1, 2, values.to_vec()).unwrap();
    let definition = product::definition(&left.r#type(), &right.r#type()).unwrap();
    let pullback = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();

    // The first cotangent rounds to one. Without rounding, the first element of each gradient would be `2⁻⁸`.
    let seed = Array::matrix(2, 2, vec![1f32 + 1. / 256., 1., 1., 2.]).unwrap();
    let gradient = [0., -1.].map(bf16::from_f32);
    let left_gradient = Array::matrix(2, 1, gradient.to_vec()).unwrap();
    let right_gradient = Array::matrix(1, 2, gradient.to_vec()).unwrap();
    assert_eq!(pullback.interpret(vec![left, right, seed], 1), Ok(vec![left_gradient, right_gradient]));
}

#[test]
fn test_kernel_dot_multiple_contracting_axes() {
    /// Contracts the first and last axes, pairing the last one with the first axis on the right.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn contract(
        #[input(data_type = I32, rank = 3)] left: &Array,
        #[input(data_type = I32, rank = 2)] right: &Array,
        #[output(data_type = I32, shape = [left.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot(right.load(), contracting = ([2, 0], [0, 1]), batch = ([], [])));
    }

    let left = Array::from_elements(
        ArrayType::new_static(DataType::I32, [2, 2, 3]),
        &[1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    )
    .unwrap();
    let right = Array::matrix(3, 2, vec![1i32, 4, 2, 5, 3, 6]).unwrap();
    check_dot(
        contract::definition(&left.r#type(), &right.r#type()).unwrap(),
        left,
        right,
        DotDimensionNumbers::new(vec![2, 0], vec![0, 1], vec![], vec![]),
        DotPrecision::default(),
        None,
        Array::vector(vec![136i32, 199]).unwrap(),
    );
}

#[test]
fn test_kernel_dot_input_order() {
    /// The right-hand side must observe the replacement, while the receiver holds the initial contents.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn replace(
        #[inout(data_type = I32, rank = 1)] state: &mut Array,
        #[input(data_type = I32, rank = 1)] replacement: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(state.swap(replacement.load()).dot(state.load(), contracting = ([0], [0])));
    }

    let state = Array::vector(vec![2i32, 3]).unwrap();
    let replacement = Array::vector(vec![5i32, 7]).unwrap();
    assert_eq!(replace(&state, &replacement), Ok((replacement, Array::scalar(31i32).unwrap())));
}

#[test]
fn test_kernel_dot_invalid_configuration() {
    /// Only the left-hand side specifies a contracting axis.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn mismatched<const AXIS: usize>(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(input.load().dot(input.load(), contracting = ([AXIS], [])));
    }

    /// The left-hand side has no third axis.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid_axis(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(input.load().dot(input.load(), contracting = ([2], [1])));
    }

    /// Contracting and batch axes must be disjoint even when the two axis lengths match.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn overlap(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2])] output: &mut Array,
    ) {
        output.store(input.load().dot(input.load(), batch = ([1], [1])));
    }

    /// An algorithm for 8-bit floating-point inputs cannot operate on these `F32` arrays.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid_algorithm(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(input.load().dot(input.load(), precision = DotAlgorithmPreset::Any_F8_Any_F8_F32));
    }

    let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
    let error = TypeError::invalid(format!(
        "`{DOT_OPERATION_NAME}` contracting dimensions have different lengths on the two inputs",
    ));
    assert_eq!(mismatched::definition::<1>(&matrix).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
    let error = TypeError::invalid(format!("`{DOT_OPERATION_NAME}` left-hand side dimension index out of bounds"));
    assert_eq!(invalid_axis::definition(&matrix).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
    let error = TypeError::invalid(format!(
        "`{DOT_OPERATION_NAME}` left-hand side batching and contracting dimensions must be disjoint",
    ));
    assert_eq!(overlap::definition(&matrix).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
    let error = TypeError::invalid(format!(
        "`{DOT_OPERATION_NAME}` algorithm preset `any_f8_any_f8_f32` requires 8-bit floating-point inputs but got \
         `f32` and `f32`",
    ));
    assert_eq!(
        invalid_algorithm::definition(&matrix).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error))),
    );
}

#[test]
fn test_kernel_scaled_dot() {
    /// Uses the leading batch axis and infers a different block size for each input.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn product(
        #[input(data_type = F32, rank = 3)] left: &Array,
        #[input(data_type = F32, rank = 3)] right: &Array,
        #[input(data_type = F32, rank = 3)] left_scales: &Array,
        #[input(data_type = F32, rank = 3)] right_scales: &Array,
        #[output(data_type = F32, shape = [2, 1, 1])] output: &mut Array,
    ) {
        output.store(left.load().scaled_dot(right.load(), left_scales.load(), right_scales.load()));
    }

    // The first element rounds to 256 in `BF16` before contraction. The `F32` accumulator retains the final unit.
    let array = |shape: [usize; 3], values: &[f32]| {
        Array::from_elements(ArrayType::new_static(DataType::F32, shape), values).unwrap()
    };
    let left = array([2, 1, 4], &[257.0, 0.0, 0.5, 0.0, -1.0, 1.0, 2.0, 1.0]);
    let right = array([2, 4, 1], &[1.0; 8]);
    let left_scales = array([2, 1, 1], &[1.0, 2.0]);
    let right_scales = array([2, 2, 1], &[1.0, 2.0, 3.0, 4.0]);
    let expected = array([2, 1, 1], &[257.0, 24.0]);

    let definition =
        |scales: &ArrayType| product::definition(&left.r#type(), &right.r#type(), &left_scales.r#type(), scales);
    let error = TypeError::invalid(format!(
        "`{SCALED_DOT_OPERATION_NAME}` right contracting dimension 1 has size 4, which is not divisible by its \
         scale size 3",
    ));
    assert_eq!(
        definition(&ArrayType::new_static(DataType::F32, [2, 3, 1])).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error))),
    );

    let generated = definition(&right_scales.r#type()).unwrap();
    let operation = operation(&[&left, &right, &left_scales, &right_scales], &expected);
    let explicit = KernelDefinition::trace(operation, |(references, _)| {
        let left = references[0].read()?;
        let right = references[1].read()?;
        let left = BlockQuantizedValue::new(left, references[2].read()?);
        let right = BlockQuantizedValue::new(right, references[3].read()?);
        references[4].write(&left.scaled_dot(&right, None, None)?)
    })
    .unwrap();
    check_definition(generated, vec![left, right, left_scales, right_scales], explicit, expected);
}

#[test]
fn test_kernel_scaled_dot_with_accumulation_type() {
    /// Contracts the last axis on both sides and applies an outer scale to each row of the product.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn product(
        #[input(data_type = F4E2M1FN, rank = 2)] left: &Array,
        #[input(data_type = F4E2M1FN, rank = 2)] right: &Array,
        #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
        #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
        #[input(data_type = BF16, rank = 2)] outer: &Array,
        #[output(data_type = BF16, shape = [2, 2])] output: &mut Array,
    ) {
        let result = left.load().scaled_dot::<bf16>(
            right.load(),
            left_scales.load(),
            right_scales.load(),
            contracting = ([1], [1]),
        );
        output.store(result * outer.load());
    }

    let left = Array::matrix(2, 4, vec![1.0f32, -2.0, 0.5, 3.0, 4.0, -0.5, 1.5, -1.0]).unwrap();
    let right = Array::matrix(2, 4, vec![2.0f32, 1.0, -3.0, 1.5, -1.0, 4.0, 0.5, 2.0]).unwrap();
    let left_scales = Array::matrix(2, 2, vec![2.0f32, 4.0, 6.0, 8.0]).unwrap();
    let right_scales = Array::matrix(2, 2, vec![1.0f32, 3.0, 2.0, 4.0]).unwrap();
    let outer = Array::matrix(2, 1, [0.5, 2.0].map(bf16::from_f32).to_vec()).unwrap();

    // The decoded rows are [2, -4, 2, 12] and [24, -3, 12, -8]. The right rows are [2, 1, -9, 4.5] and [-2, 8, 2, 8].
    // Their products are exact before and after applying the outer row scales.
    assert_eq!(
        product(
            &left.convert_element_type(DataType::F4E2M1FN).unwrap(),
            &right.convert_element_type(DataType::F4E2M1FN).unwrap(),
            &left_scales.convert_element_type(DataType::F8E4M3FN).unwrap(),
            &right_scales.convert_element_type(DataType::F8E4M3FN).unwrap(),
            &outer,
        ),
        Ok(Array::matrix(2, 2, [18.0, 32.0, -198.0, -224.0].map(bf16::from_f32).to_vec()).unwrap()),
    );
}

/// A caller's by-value function takes precedence over a borrowed receiver in ordinary method lookup.
trait ShadowConjugate: Sized {
    /// Deliberately preserves both parts.
    fn conjugate(self) -> Result<Self, ProgramError> {
        Ok(self)
    }
}

impl ShadowConjugate for KernelTracer {}

#[test]
fn test_kernel_conjugate() {
    /// Conjugates the input even when the caller's by-value function is in scope.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn conjugate(
        #[input(data_type = C64, rank = 1)] input: &Array,
        #[output(data_type = C64, shape = [2])] output: &mut Array,
    ) {
        output.store(input.load().conjugate());
    }

    let input = Array::vector(vec![Complex::new(1f32, -2.0), Complex::new(-3.0, 4.0)]).unwrap();
    let expected = Array::vector(vec![Complex::new(1f32, 2.0), Complex::new(-3.0, -4.0)]).unwrap();
    assert_eq!(conjugate(&input), input.conjugate());
    let call = operation(&[&input], &expected);
    let ordinary: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
        references[1].write(&references[0].read()?.conjugate()?)
    })
    .unwrap();
    let explicit = KernelDefinition::trace(call, |(references, _)| {
        references[1].write(&Conjugate::conjugate(&references[0].read()?)?)
    })
    .unwrap();
    assert_ne!(ordinary.semantic_key().unwrap(), explicit.semantic_key().unwrap());
    check_definition(conjugate::definition(&input.r#type()).unwrap(), vec![input], explicit, expected);
}

#[test]
fn test_kernel_complex() {
    /// Constructs complex elements from equal-shaped real and imaginary arrays.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn complex(
        #[input(data_type = F32, rank = 1)] real: &Array,
        #[input(data_type = F32, rank = 1)] imaginary: &Array,
        #[output(data_type = C64, shape = [2])] output: &mut Array,
    ) {
        output.store(real.load().complex(imaginary.load()));
    }

    let real = Array::vector(vec![1f32, -3.0]).unwrap();
    let imaginary = Array::vector(vec![-2f32, 4.0]).unwrap();
    let expected = Array::vector(vec![Complex::new(1f32, -2.0), Complex::new(-3.0, 4.0)]).unwrap();
    assert_eq!(complex(&real, &imaginary), real.complex(&imaginary));
    let explicit = KernelDefinition::trace(operation(&[&real, &imaginary], &expected), |(references, _)| {
        references[2].write(&references[0].read()?.complex(&references[1].read()?)?)
    })
    .unwrap();
    let generated = complex::definition(&real.r#type(), &imaginary.r#type()).unwrap();
    check_definition(generated, vec![real, imaginary], explicit, expected);

    // A singleton imaginary input cannot be broadcast to match a longer real input.
    let error = TypeError::invalid(format!(
        "`{COMPLEX_OPERATION_NAME}` requires identical part types but got `f32[2]` and `f32[1]`",
    ));
    assert_eq!(
        complex::definition(&ArrayType::new_static(DataType::F32, [2]), &ArrayType::new_static(DataType::F32, [1]))
            .map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error))),
    );
}

#[test]
fn test_kernel_bit_manipulation() {
    /// Combines every shift of the input with its leading zero count.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn mix(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[input(data_type = I32, rank = 1)] amount: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        let value = input.load();
        let shift = amount.load();
        let mut result = value << shift;
        result ^= value >> shift;
        result ^= value.shift_right_logical(shift);
        result >>= shift;
        result <<= shift;
        output.store(result ^ value.count_leading_zeros());
    }

    // The amounts cover an ordinary shift, the bit width and a negative amount.
    let input = Array::vector(vec![-5i32, -5, 5]).unwrap();
    let amount = Array::vector(vec![4i32, 32, -1]).unwrap();
    let mixed = (-5 << 4) ^ (-5 >> 4) ^ (((-5i32) as u32 >> 4) as i32);
    let expected = Array::vector(vec![mixed >> 4 << 4, 0, 29]).unwrap();
    assert_eq!(mix(&input, &amount), Ok(expected.clone()));
    let explicit = KernelDefinition::trace(operation(&[&input, &amount], &expected), |(references, _)| {
        let value = references[0].read()?;
        let amount = references[1].read()?;
        let result = value.shift_left(&amount)?.xor(&value.shift_right_arithmetic(&amount)?)?;
        let result = result.xor(&value.shift_right_logical(&amount)?)?;
        let result = result.shift_right_arithmetic(&amount)?.shift_left(&amount)?;
        references[2].write(&result.xor(&value.count_leading_zeros()?)?)
    })
    .unwrap();
    let generated = mix::definition(&input.r#type(), &amount.r#type()).unwrap();
    let restored = KernelDefinition::from_source(generated.to_source().unwrap()).unwrap();
    assert_eq!(restored.semantic_key(), generated.semantic_key());
    check_definition(generated, vec![input, amount], explicit, expected);
}

#[test]
fn test_kernel_argmax() {
    /// Selects maxima along a specialized non-negative axis.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn specialized<const AXIS: usize>(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().argmax(AXIS));
    }

    /// Selects the first maximum in each row using a negative axis.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn indices(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().argmax(-1));
    }

    /// Requests an axis before the first of the two dimensions.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid_axis(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().argmax(-3));
    }

    let input = Array::matrix(2, 3, vec![5f32, 5.0, 0.0, 3.0, 4.0, 6.0]).unwrap();
    let expected = Array::vector(vec![0i32, 2]).unwrap();
    assert_eq!(indices(&input), input.argmax(1));
    assert_eq!(specialized::<1, _>(&input), Ok(expected.clone()));
    let explicit = KernelDefinition::trace(operation(&[&input], &expected), |(references, _)| {
        references[1].write(&references[0].read()?.argmax(1)?)
    })
    .unwrap();
    check_definition(indices::definition(&input.r#type()).unwrap(), vec![input], explicit, expected);

    let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
    // The largest unsigned parameter must never alias the valid signed axis `-1`.
    let error =
        TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` axis {} is out of bounds for rank 2", usize::MAX,));
    assert_eq!(
        specialized::definition::<{ usize::MAX }>(&matrix).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error))),
    );
    let error = TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` axis -3 is out of bounds for rank 2"));
    assert_eq!(invalid_axis::definition(&matrix).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
    let empty = ArrayType::new_static(DataType::F32, [2, 0]);
    let error =
        TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` requires a non-empty axis but axis 1 has extent `0`"));
    assert_eq!(indices::definition(&empty).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}
