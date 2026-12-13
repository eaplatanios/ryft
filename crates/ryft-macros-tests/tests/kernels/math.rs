//! Kernel math functions compared with independent whole-array traces and host results.

use pretty_assertions::assert_eq;

use core_alias::operations::Complex as _;
use core_alias::{
    ARG_MAX_OPERATION_NAME, ArgMax, Array, ArrayType, COMPLEX_OPERATION_NAME, Complex, Conjugate, DOT_OPERATION_NAME,
    DataType, Dot, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotPrecision, ProgramError,
    ReferenceRead, ReferenceWrite, TypeError, Typed, bf16,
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
        )?;
        references[2].write(&product)
    })
    .unwrap();
    check_definition(generated, vec![left, right], explicit, expected);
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

    // The first sum, 257, rounds to 256 if the product is accumulated in BF16 and only widened afterwards.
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
    check_dot(
        batched::definition(&left.r#type(), &right.r#type()).unwrap(),
        left,
        right,
        DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
        PRECISION.into(),
        Some(DataType::F32),
        Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 2]), &[257f32, 1.0, -1.0, 14.0]).unwrap(),
    );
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

    /// An algorithm for 8-bit floating-point inputs cannot operate on these F32 arrays.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid_algorithm(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(input.load().dot(input.load(), precision = DotAlgorithmPreset::Any_F8_Any_F8_F32));
    }

    let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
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
fn test_kernel_argmax() {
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
    let explicit = KernelDefinition::trace(operation(&[&input], &expected), |(references, _)| {
        references[1].write(&references[0].read()?.argmax(1)?)
    })
    .unwrap();
    check_definition(indices::definition(&input.r#type()).unwrap(), vec![input], explicit, expected);

    let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
    let error = TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` axis -3 is out of bounds for rank 2"));
    assert_eq!(invalid_axis::definition(&matrix).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
    let empty = ArrayType::new_static(DataType::F32, [2, 0]);
    let error =
        TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` requires a non-empty axis but axis 1 has extent `0`"));
    assert_eq!(indices::definition(&empty).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}
