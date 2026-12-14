//! The generated companion binds the same definition as the default callable and checks its returned arrays.

use std::cell::Cell;

use pretty_assertions::assert_eq;
use ryft_core::{Array, ArrayType, DataType, ProgramError, TypeError, Typed};
use ryft_kernels::{KernelCall, KernelDefinition};
use ryft_macros::kernel;

use crate::kernels_alias;

/// This helper's name also occurs in the generated module. Its call must resolve in the author's scope.
fn call_with<V: Clone>(input: &V) -> Result<V, ProgramError> {
    Ok(input.clone())
}

/// Reuses the caller's helper at an unqualified path.
#[kernel(crate = "self::kernels_alias")]
fn copy(
    #[input(data_type = F32, rank = 1)] x: &Array,
    #[output(data_type = F32, shape = [x.shape()[0]])] output: &mut Array,
) {
    output.store(call_with(x.load()));
}

/// The offset comes first in the public signature but last in the bound call. The mutable state precedes the
/// write-only result in both the kernel signature and the returned tuple.
#[kernel(crate = "kernels_alias", grid(i = 1))]
fn update<const WIDTH: usize>(
    #[prefetch(data_type = I32)] offset: &Array,
    #[input(data_type = F32, rank = 1, block = [WIDTH], index = [offset])] input: &Array,
    #[inout(data_type = F32, rank = 1)] state: &mut Array,
    #[output(data_type = F32, shape = [WIDTH])] previous: &mut Array,
) {
    previous.store(state.load());
    state.store(input.load());
}

/// A no-input kernel still has a concrete definition and output type.
#[kernel(crate = "kernels_alias")]
fn one(#[output(data_type = I32, shape = [])] value: &mut Array) {
    value.store(ones::<i32>([]));
}

#[test]
fn test_kernel_call_with() {
    let input = Array::vector(vec![1.0f32, 3.0]).unwrap();
    let expected = copy::definition(&input.r#type()).unwrap();
    let calls = &Cell::new(0);
    let callback = move |definition: &KernelDefinition, x: Array| {
        calls.set(calls.get() + 1);
        assert_eq!(definition.semantic_key().unwrap(), expected.semantic_key().unwrap());
        let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), expected.semantic_key().unwrap());
        Array::call_kernel(&restored, &[x])
    };
    assert_eq!(copy::call_with(&callback, &input), copy(&input));
    assert_eq!(copy::call_with(callback, &input), Ok(input.clone()));
    assert_eq!(calls.get(), 2);
}

#[test]
fn test_kernel_call_with_prefetch() {
    let offset = Array::scalar(1i32).unwrap();
    let input = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let state = Array::vector(vec![5.0f32, 6.0]).unwrap();
    let actual = update::call_with::<2, _>(
        |definition, (values, initial, index)| {
            assert_eq!(values, input);
            assert_eq!(initial, state);
            assert_eq!(index, offset);
            Array::call_kernel(definition, &[values, initial, index])
        },
        &offset,
        &input,
        &state,
    );
    assert_eq!(actual, update::<2, _>(&offset, &input, &state));
    assert_eq!(actual, Ok((Array::vector(vec![3.0f32, 4.0]).unwrap(), state)));
}

#[test]
fn test_kernel_call_with_no_inputs() {
    let output = one::call_with(|definition, ()| {
        assert_eq!(definition.operation().input_types(), vec![]);
        Array::call_kernel(definition, &[])
    });
    assert_eq!(output, one::<Array>());
    assert_eq!(output, Ok(Array::scalar(1i32).unwrap()));
}

#[test]
fn test_kernel_call_with_errors() {
    let input = Array::vector(vec![1.0f32, 3.0]).unwrap();
    assert_eq!(
        copy::call_with(|_, _| Ok(vec![]), &input),
        Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }),
    );
    assert_eq!(
        copy::call_with(|_, x| Ok(vec![x.clone(), x]), &input),
        Err(ProgramError::InvalidOutputCount { expected: 1, actual: 2 }),
    );
    let wrong = Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[1i32, 3]).unwrap();
    assert_eq!(
        copy::call_with(|_, _| Ok(vec![wrong]), &input),
        Err(ProgramError::Type(TypeError::invalid("kernel callback result type does not match the kernel signature"))),
    );
    let error = ProgramError::MalformedProgram("callback failed".to_owned());
    assert_eq!(copy::call_with(|_, _| Err(error.clone()), &input), Err(error));

    // Validate the definition before invoking the callback.
    let scalar = Array::scalar(1.0f32).unwrap();
    assert_eq!(copy::call_with(|_, _| unreachable!(), &scalar), copy(&scalar));
}
