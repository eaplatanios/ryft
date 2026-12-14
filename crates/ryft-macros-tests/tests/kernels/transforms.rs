//! Preparing a call constructs the same definition as the ordinary callable and validates placed results.

use std::borrow::Cow;
use std::cell::Cell;

use pretty_assertions::assert_eq;
use ryft::xla::{ArrayTracer, Operation, trace_with_context};
use ryft::{Parameter, Parameterized};
use ryft_core::{
    Array, ArrayType, DataType, LogicalMesh, MeshAxis, MeshAxisType, ProgramError, Sharding, TypeError, Typed,
    projected_composite,
};
use ryft_kernels::{KernelCall, KernelDefinition};
use ryft_macros::kernel;

use crate::kernels_alias;

/// This helper's name also occurs in the generated module. Its call must resolve in the author's scope.
fn prepare<V: Clone>(input: &V) -> Result<V, ProgramError> {
    Ok(input.clone())
}

/// Reuses the caller's helper at an unqualified path.
#[kernel(crate = "self::kernels_alias")]
fn copy(
    #[input(data_type = F32, rank = 1)] x: &Array,
    #[output(data_type = F32, shape = [x.shape()[0]])] output: &mut Array,
) {
    output.store(prepare(x.load()));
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
fn test_kernel_prepare() {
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
    let (definition, x, finish) = copy::prepare(&input).unwrap();
    assert_eq!(finish(callback(&definition, x).unwrap()), copy(&input));
    let (definition, x, finish) = copy::prepare(&input).unwrap();
    assert_eq!(finish(callback(&definition, x).unwrap()), Ok(input));
    assert_eq!(calls.get(), 2);
}

#[test]
fn test_kernel_prepare_prefetch() {
    let offset = Array::scalar(1i32).unwrap();
    let input = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let state = Array::vector(vec![5.0f32, 6.0]).unwrap();
    let (definition, (values, initial, index), finish) = update::prepare::<2, _>(&offset, &input, &state).unwrap();
    assert_eq!(values, input);
    assert_eq!(initial, state);
    assert_eq!(index, offset);
    let actual = finish(Array::call_kernel(&definition, &[values, initial, index]).unwrap());
    assert_eq!(actual, update::<2, _>(&offset, &input, &state));
    assert_eq!(actual, Ok((Array::vector(vec![3.0f32, 4.0]).unwrap(), state)));
}

#[test]
fn test_kernel_prepare_no_inputs() {
    let (definition, (), finish) = one::prepare::<Array>().unwrap();
    assert_eq!(definition.operation().input_types(), vec![]);
    let output = finish(Array::call_kernel(&definition, &[]).unwrap());
    assert_eq!(output, one::<Array>());
    assert_eq!(output, Ok(Array::scalar(1i32).unwrap()));
}

#[test]
fn test_kernel_prepare_errors() {
    let input = Array::vector(vec![1.0f32, 3.0]).unwrap();
    let (_, _, finish) = copy::prepare(&input).unwrap();
    assert_eq!(finish(vec![]), Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }));
    let (_, x, finish) = copy::prepare(&input).unwrap();
    assert_eq!(finish(vec![x.clone(), x]), Err(ProgramError::InvalidOutputCount { expected: 1, actual: 2 }));
    let wrong = Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[1i32, 3]).unwrap();
    let (_, _, finish) = copy::prepare(&input).unwrap();
    assert_eq!(
        finish(vec![wrong.clone(), wrong]),
        Err(ProgramError::Type(TypeError::invalid("kernel callback result type does not match the kernel signature"))),
    );
    let error = ProgramError::MalformedProgram("callback failed".to_owned());
    let (_, _, finish) = copy::prepare(&input).unwrap();
    assert_eq!(Err(error.clone()).and_then(finish), Err(error));

    // Definition validation precedes dispatch.
    let scalar = Array::scalar(1.0f32).unwrap();
    assert_eq!(copy::prepare(&scalar).map(|_| ()), copy(&scalar).map(|_| ()));
}

#[test]
fn test_kernel_prepare_placement() {
    let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
    let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["x"]).unwrap();
    let placed = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding).unwrap();
    let input = Array::from_elements(placed, &[1.0f32, 3.0]).unwrap();
    let (_, _, finish) = copy::prepare(&input).unwrap();
    assert_eq!(
        finish(vec![Array::vector(vec![1.0f32, 3.0]).unwrap()]),
        Err(ProgramError::Type(TypeError::invalid("kernel callback result type does not match the kernel signature"))),
    );
}

#[test]
fn test_kernel_prepare_external_value() {
    #[derive(Clone)]
    struct External(Array);

    impl Typed for External {
        type Type = ArrayType;

        fn r#type(&self) -> Cow<'_, ArrayType> {
            self.0.r#type()
        }
    }

    impl KernelCall for External {
        fn call_kernel(_: &KernelDefinition, _: &[Self]) -> Result<Vec<Self>, ProgramError> {
            panic!("preparing a kernel must not dispatch it")
        }
    }

    // Neither the inputs nor the result packer borrow the temporary value.
    let input = Array::vector(vec![1.0f32, 3.0]).unwrap();
    let (_, x, finish) = copy::prepare(&External(input.clone())).unwrap();
    assert_eq!(finish(vec![x]).unwrap().0, input);
}

#[test]
fn test_kernel_prepare_large_tuple() {
    // The result tuple exceeds the arity of Rust's standard tuple trait implementations.
    #[kernel(crate = "kernels_alias")]
    fn many(
        #[inout(data_type = F32, rank = 0)] a: &mut Array,
        #[inout(data_type = F32, rank = 0)] b: &mut Array,
        #[inout(data_type = F32, rank = 0)] c: &mut Array,
        #[inout(data_type = F32, rank = 0)] d: &mut Array,
        #[inout(data_type = F32, rank = 0)] e: &mut Array,
        #[inout(data_type = F32, rank = 0)] f: &mut Array,
        #[inout(data_type = F32, rank = 0)] g: &mut Array,
        #[inout(data_type = F32, rank = 0)] h: &mut Array,
        #[inout(data_type = F32, rank = 0)] i: &mut Array,
        #[inout(data_type = F32, rank = 0)] j: &mut Array,
        #[inout(data_type = F32, rank = 0)] k: &mut Array,
        #[inout(data_type = F32, rank = 0)] l: &mut Array,
        #[inout(data_type = F32, rank = 0)] m: &mut Array,
    ) {
        a.store(m.load());
    }

    let x = Array::scalar(1.0f32).unwrap();
    let (_, inputs, finish) = many::prepare(&x, &x, &x, &x, &x, &x, &x, &x, &x, &x, &x, &x, &x).unwrap();
    assert_eq!(inputs.12, x);
    let results = finish(vec![x.clone(); 13]).unwrap();
    assert_eq!(results.12, x);
}

#[test]
fn test_kernel_projected_composite() {
    #[derive(Parameterized, Clone, Debug, PartialEq, Eq)]
    struct Inputs<P: Parameter> {
        values: P,
        state: P,
        offset: P,
    }

    let function =
        projected_composite(|input: Inputs<ArrayTracer>| update::<2, _>(&input.offset, &input.values, &input.state));
    let types = Inputs {
        values: ArrayType::new_static(DataType::F32, [4]),
        state: ArrayType::new_static(DataType::F32, [2]),
        offset: ArrayType::scalar(DataType::I32),
    };
    let program = trace_with_context(|_, input| function.call(input), types).unwrap().into_flat_program();
    let call = &program.instructions()[0];
    assert!(matches!(call.operation(), Operation::Composite(_)));
    let primal = program.region(call.regions()[0]).unwrap();
    assert!(matches!(primal.instructions()[0].operation(), Operation::Kernel(_)));
}
