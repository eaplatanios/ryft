//! Inline kernels and ordinary Rust functions stage the same computation in the caller's context.

use indoc::indoc;
use pretty_assertions::assert_eq;
use ryft_core::{
    Add, Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArrayType, DataType, ProgramError,
    Sub, TypeError, Typed,
};
use ryft_kernels::{KernelDefinition, KernelError, KernelExtension, NoKernelExtension};
use ryft_macros::kernel;

use crate::kernels_alias;

use super::helpers::{CALLS, count, softmax};

/// An independent family that contributes no instructions. Its type distinguishes the caller's operation family
/// from the default family even in a body containing only portable arithmetic.
#[derive(Clone, Debug, ryft_macros::Operation)]
#[ryft(
    crate = "ryft_core",
    type(ArrayIrType),
    constant(ArrayIrValue<Array>),
    dispatch(access(ArrayReferenceTransform)),
)]
enum Family {
    Empty(NoKernelExtension),
}

impl KernelExtension for Family {}

/// Compares every region and checks that the helper was staged directly, even at nested call sites.
fn check_definition<E: KernelExtension>(expected: &KernelDefinition, actual: KernelDefinition<E>) {
    actual.verify().unwrap();
    assert_eq!(actual.semantic_key().unwrap(), expected.semantic_key().unwrap());
    assert_eq!(actual.body().to_string(), expected.body().to_string());
    assert_eq!(actual.references(), expected.references());
}

/// Line of the exponential operation in the normalization helper.
const EXP_LINE: u32 = line!() + 5;

/// Computes a stable row-wise softmax inside the caller.
#[kernel(inline, crate = "self::kernels_alias")]
fn normalize(scores: &Array) -> Array {
    let weights = (scores - scores.reduce_max_keep_dims([1])).exp();
    weights / weights.reduce_sum_keep_dims([1])
}

/// Line of the call into the inline helper.
const NORMALIZE_LINE: u32 = line!() + 8;

/// Supplies a projected load to the normalization helper.
#[kernel(crate = "kernels_alias")]
fn rows(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
) {
    let normalized = self::normalize(input.load());
    output.store(normalized);
}

#[test]
fn test_kernel_inline_softmax() {
    /// Computes the same operations at the call site.
    #[kernel(crate = "kernels_alias")]
    fn direct(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        let scores = input.load();
        let weights = (scores - scores.reduce_max_keep_dims([1])).exp();
        output.store(weights / weights.reduce_sum_keep_dims([1]));
    }

    /// Calls the generic helper that also runs on eager arrays.
    #[kernel(crate = "kernels_alias")]
    fn ordinary(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(softmax(input.load()));
    }

    /// Uses the same inline helper with a distinct operation family.
    #[kernel(crate = "kernels_alias", extension = self::Family)]
    fn typed(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
    ) {
        output.store(normalize(input.load()));
    }

    let input = Array::matrix(2, 2, vec![1000f32, 1002., 1002., 1000.]).unwrap();
    let expected = direct::definition(&input.r#type()).unwrap();
    expected.verify().unwrap();
    assert_eq!(
        expected.body().to_string(),
        indoc! {"
            lambda %0:ref<f32[2, 2]>, %1:ref<f32[2, 2]> .
            let %2:f32[2, 2] = reference_read %0
                %3:f32[2] = reduce [kind=max, axes=[1]] %2
                %4:f32[2, 1] = reshape [shape=[2, 1]] %3
                %5:f32[2, 2] = sub %2 %4
                %6:f32[2, 2] = exp %5
                %7:f32[2] = reduce [kind=sum, axes=[1]] %6
                %8:f32[2, 1] = reshape [shape=[2, 1]] %7
                %9:f32[2, 2] = div %6 %8
                () = reference_write %1 %9
            in ()"
        },
    );
    let definition = rows::definition(&input.r#type()).unwrap();
    let instructions = definition.body().instructions();
    let (call, origin) = instructions[4].provenance().as_scope().unwrap();
    assert_eq!(call.name(), format!("{}:{NORMALIZE_LINE}:22", file!()));
    assert_eq!(origin.as_scope().unwrap().0.name(), format!("{}:{EXP_LINE}:19", file!()));
    check_definition(&expected, definition);
    check_definition(&expected, ordinary::definition(&input.r#type()).unwrap());
    let eager = softmax(&input);
    assert_eq!(direct(&input), eager);
    assert_eq!(ordinary(&input), eager);
    assert_eq!(rows(&input), eager);
    let typed = typed::definition(&input.r#type()).unwrap();
    assert_eq!(typed.interpret(vec![input], 1), Ok(vec![eager.unwrap()]));
    check_definition(&expected, typed);
}

/// Updates the two arrays simultaneously.
fn update<V: Add + Sub>(x: &V, y: &V) -> Result<(V, V), ProgramError> {
    Ok((x.add(y)?, x.sub(y)?))
}

/// Updates the same two arrays without requiring explicit capability bounds.
#[kernel(crate = "crate::kernels_alias", inline)]
fn butterfly(x: &Array, y: &Array) -> (Array, Array) {
    (x + y, x - y)
}

/// Uses a nested inline call in a staged branch of a loop.
#[kernel(inline, crate = "kernels_alias")]
fn transform(a: &Array, b: &Array) -> (Array, Array) {
    let mut x = a;
    let mut y = b;
    for i in 0..3 {
        if i != 1 {
            (x, y) = butterfly(x, y);
        }
    }
    (x, y)
}

#[test]
fn test_kernel_inline_tuple() {
    /// Saves the sum before replacing the second input.
    #[kernel(crate = "kernels_alias")]
    fn direct(#[inout(data_type = I32, rank = 0)] a: &mut Array, #[inout(data_type = I32, rank = 0)] b: &mut Array) {
        let mut x = a.load();
        let mut y = b.load();
        for i in 0..3 {
            if i != 1 {
                let sum = x + y;
                y = x - y;
                x = sum;
            }
        }
        a.store(x);
        b.store(y);
    }

    /// Calls an ordinary two-result helper from a branch inside a loop.
    #[kernel(crate = "kernels_alias")]
    fn ordinary(#[inout(data_type = I32, rank = 0)] a: &mut Array, #[inout(data_type = I32, rank = 0)] b: &mut Array) {
        let mut x = a.load();
        let mut y = b.load();
        for i in 0..3 {
            if i != 1 {
                (x, y) = update(x, y);
            }
        }
        a.store(x);
        b.store(y);
    }

    /// Stages the inline helper in a nested portable region.
    #[kernel(crate = "kernels_alias")]
    fn portable(#[inout(data_type = I32, rank = 0)] a: &mut Array, #[inout(data_type = I32, rank = 0)] b: &mut Array) {
        let mut x = a.load();
        let mut y = b.load();
        for i in 0..3 {
            if i != 1 {
                (x, y) = butterfly(x, y);
            }
        }
        a.store(x);
        b.store(y);
    }

    /// Stages the same helper in a nested region using a distinct operation family.
    #[kernel(crate = "kernels_alias", extension = self::Family)]
    fn typed(#[inout(data_type = I32, rank = 0)] a: &mut Array, #[inout(data_type = I32, rank = 0)] b: &mut Array) {
        let (x, y) = transform(a.load(), b.load());
        a.store(x);
        b.store(y);
    }

    let r#type = ArrayType::scalar(DataType::I32);
    let expected = direct::definition(&r#type, &r#type).unwrap();
    expected.verify().unwrap();
    assert_eq!(
        expected.body().to_string(),
        indoc! {"
            lambda %0:ref<i32[]>, %1:ref<i32[]> .
            let %2:i32[] = reference_read %0
                %3:i32[] = reference_read %1
                %4:i64[] = const 0
                %5:i64[], %6:i32[], %7:i32[] = while [iteration_bound=3] %4 %2 %3 [
                    condition={
                        lambda %0:i64[], %1:i32[], %2:i32[] .
                        let %3:i64[] = const 3
                            %4:bool[] = compare [direction=LessThan] %0 %3
                        in (%4)
                    },
                    body={
                        lambda %0:i64[], %1:i32[], %2:i32[] .
                        let %3:i64[] = const 1
                            %4:bool[] = compare [direction=NotEqual] %0 %3
                            %5:i32[], %6:i32[] = condition %4 %1 %2 [
                                true={
                                    lambda %0:i32[], %1:i32[] .
                                    let %2:i32[] = add %0 %1
                                        %3:i32[] = sub %0 %1
                                    in (%2, %3)
                                },
                                false={
                                    lambda %0:i32[], %1:i32[] .
                                    in (%0, %1)
                                },
                            ]
                            %7:i64[] = const 1
                            %8:i64[] = add %0 %7
                        in (%8, %5, %6)
                    },
                ]
                () = reference_write %0 %6
                () = reference_write %1 %7
            in ()"
        },
    );
    check_definition(&expected, ordinary::definition(&r#type, &r#type).unwrap());
    check_definition(&expected, portable::definition(&r#type, &r#type).unwrap());
    let definition = typed::definition(&r#type, &r#type).unwrap();
    let left = Array::scalar(3i32).unwrap();
    let right = Array::scalar(5i32).unwrap();
    let output = (Array::scalar(6i32).unwrap(), Array::scalar(10i32).unwrap());
    assert_eq!(direct(&left, &right), Ok(output.clone()));
    assert_eq!(ordinary(&left, &right), Ok(output.clone()));
    assert_eq!(portable(&left, &right), Ok(output.clone()));
    assert_eq!(definition.interpret(vec![left, right], 1), Ok(vec![output.0, output.1]));
    check_definition(&expected, definition);
}

/// Checks that relative paths are resolved in the same module as the original function.
mod nested {
    use ryft_core::ProgramError;
    use ryft_macros::kernel;

    /// This name is visible directly because the inline function does not generate a definition module.
    fn definition<V: Clone>(x: &V) -> Result<V, ProgramError> {
        Ok(x.clone())
    }

    /// Uses a const axis, a type bound from the parent module and the shape of a projected array.
    #[kernel(inline, crate = "super::kernels_alias")]
    #[inline]
    pub(super) fn shifted<T, const AXIS: usize>(input: &Array) -> Array
    where
        T: super::ArrayElement,
    {
        let values = definition(input);
        let (shifted, _) = super::butterfly(values, ones::<T>([input.shape()[AXIS]]));
        shifted
    }
}

#[test]
fn test_kernel_inline_specialization() {
    /// The helper's input rank is only known when the caller traces it.
    #[kernel(crate = "kernels_alias")]
    fn shift<const AXIS: usize>(#[inout(data_type = I32, rank = 1)] values: &mut Array) {
        values.store(self::nested::shifted::<i32, AXIS, _, _>(values.load()));
    }

    let input = Array::vector(vec![3i32, 5, 8]).unwrap();
    assert_eq!(shift::<0, _>(&input), Ok(Array::vector(vec![4i32, 6, 9]).unwrap()));
    assert_eq!(
        shift::definition::<1>(&input.r#type()).unwrap_err(),
        KernelError::Program(ProgramError::custom(KernelError::Type(TypeError::invalid(
            "shape axis `1` is out of bounds for kernel input `input` with rank `1`",
        )))),
    );
}

/// Counts iterations without adding instructions to the body.
#[kernel(inline, crate = "kernels_alias")]
fn repeated<const N: usize>(input: &Array) -> Array {
    let mut value = input;
    #[unroll]
    for i in 0..N {
        value = count(value);
    }
    value
}

#[test]
fn test_kernel_inline_unroll_budget() {
    /// Both invocations charge their iterations to the same definition.
    #[kernel(crate = "kernels_alias")]
    fn twice<const N: usize>(#[inout(data_type = I32, rank = 0)] value: &mut Array) {
        value.store(repeated::<N, _, _>(repeated::<N, _, _>(value.load())));
    }

    let r#type = ArrayType::scalar(DataType::I32);
    CALLS.set(0);
    twice::definition::<512>(&r#type).unwrap().verify().unwrap();
    assert_eq!(CALLS.get(), 1024);
    CALLS.set(0);
    assert_eq!(
        twice::definition::<513>(&r#type).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel definition exceeds the limit of `1024` unrolled iterations",
        ))),
    );
    assert_eq!(CALLS.get(), 1024);
}
