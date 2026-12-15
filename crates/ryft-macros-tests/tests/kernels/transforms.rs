//! Reusing a specialization preserves the placed signature and result structure of the ordinary callable.

use std::borrow::Cow;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use pretty_assertions::assert_eq;

use ryft::xla::{ArrayTracer, Operation, trace_with_context};
use ryft::{Parameter, Parameterized};
use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, ArrayType, DataType, Execution, Layout, LogicalMesh, Memory, MeshAxis,
    MeshAxisType, ParameterProjection, ProgramError, ReferenceCompletion, ReferenceCompletionBackend, Sharding,
    TiledLayout, TracingContext, TypeError, Typed, composite,
};
use ryft_kernels::{
    KernelCall, KernelCatalog, KernelContract, KernelDefinition, KernelEnvironment, KernelInputBatch,
    KernelInputBuffers, KernelNumerics, KernelOperation, KernelPipeline, KernelRequest, KernelTracer, KernelVariant,
};
use ryft_macros::kernel;

use crate::kernels_alias;

use super::helpers::{CALLS, count as specialize};
use super::views::update_cache;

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
#[kernel(crate = "kernels_alias", grid(i = 1), batch(input, r#offset))]
fn update<const WIDTH: usize>(
    #[prefetch(data_type = I32)] offset: &Array,
    #[input(data_type = F32, rank = 1, block = [WIDTH], index = [offset])] input: &Array,
    #[inout(data_type = F32, rank = 1)] state: &mut Array,
    #[output(data_type = F32, shape = [WIDTH])] previous: &mut Array,
) {
    previous.store(state.load());
    state.store(specialize(input.load()));
}

/// A no-input kernel still has a concrete definition and output type.
#[kernel(crate = "kernels_alias")]
fn one(#[output(data_type = I32, shape = [])] value: &mut Array) {
    value.store(ones::<i32>([]));
}

#[test]
fn test_kernel_input_batch() {
    CALLS.set(0);
    let input = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let initial = Array::vector(vec![5.0f32, 6.0]).unwrap();
    let offset = Array::scalar(1i32).unwrap();
    let (definition, binder) = update::specialize::<2>(&offset.r#type(), &input.r#type(), &initial.r#type()).unwrap();
    assert_eq!(binder.batch().input_types(), &[input.r#type().into_owned(), offset.r#type().into_owned()]);
    assert_eq!(binder.batch().packed_type(), &ArrayType::new_static(DataType::U8, [20]));
    assert_eq!(
        binder.pack(&offset, &input),
        Err(ProgramError::Type(TypeError::invalid(
            "kernel input batch expected input 0 of type `f32[4]` but got `i32[]`",
        ))),
    );
    assert_eq!(
        binder.unpack(&initial),
        Err(ProgramError::Type(TypeError::invalid(
            "kernel input batch expected packed type `u8[20]` but got `f32[2]`",
        ))),
    );

    // The batch order, declaration order and bound input order differ. Only the state crosses the call separately.
    for (index, expected) in [(1i32, [3.0f32, 4.0]), (0, [1.0, 2.0])] {
        let offset = Array::scalar(index).unwrap();
        let packed = binder.pack(&input, &offset).unwrap();
        let (values, index) = binder.unpack(&packed).unwrap();
        assert_eq!((&values, &index), (&input, &offset));
        let ((values, state, index), finish) = binder.bind(&index, &values, &initial).unwrap();
        let results = definition.interpret(vec![values, state, index], 1).unwrap();
        assert_eq!(finish(results), Ok((Array::vector(expected.to_vec()).unwrap(), initial.clone())));
    }

    let program = trace_with_context(
        |_, (packed, state)| {
            let (input, offset) = binder.unpack(&packed)?;
            let ((values, state, index), finish) = binder.bind(&offset, &input, &state)?;
            finish(ArrayTracer::call_kernel(&definition, &[values, state, index])?)
        },
        (binder.batch().packed_type().clone(), initial.r#type().into_owned()),
    )
    .unwrap()
    .into_flat_program();
    assert!(matches!(program.instructions().last().unwrap().operation(), Operation::Kernel(_)));
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn test_kernel_input_batch_group() {
    CALLS.set(0);
    let first = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let second = Array::vector(vec![5.0f32, 6.0, 7.0, 8.0]).unwrap();
    let initial = Array::vector(vec![0.0f32, 0.0]).unwrap();
    let zero = Array::scalar(0i32).unwrap();
    let one = Array::scalar(1i32).unwrap();
    let (definition, binder) = update::specialize::<2>(&zero.r#type(), &first.r#type(), &initial.r#type()).unwrap();
    let group = binder.group::<2>(16).unwrap();
    assert_eq!(group.batch().packed_type(), &ArrayType::new_static(DataType::U8, [52]));
    let requests = [binder.prepare_inputs(&first, &one).unwrap(), binder.prepare_inputs(&second, &zero).unwrap()];
    let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
    let bytes = group.try_pack(&mut buffers, &requests).unwrap().unwrap();
    let packed = Array::new(group.batch().packed_type().clone(), bytes.to_vec()).unwrap();

    // Each prefetch belongs to its own request. The binder takes it first and places it last in the call.
    let outputs = binder.unpack_group(&group, &packed).unwrap().map(|(input, offset)| {
        let ((values, state, index), finish) = binder.bind(&offset, &input, &initial).unwrap();
        finish(definition.interpret(vec![values, state, index], 1).unwrap()).unwrap()
    });
    assert_eq!(outputs[0], (Array::vector(vec![3.0f32, 4.0]).unwrap(), initial.clone()));
    assert_eq!(outputs[1], (Array::vector(vec![5.0f32, 6.0]).unwrap(), initial));
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn test_kernel_input_batch_pack_into() {
    let input = Array::vector(vec![1.0f32, -0.0]).unwrap();
    let offset = Array::scalar(0i32).unwrap();
    let (_, binder) = update::specialize::<2>(&offset.r#type(), &input.r#type(), &input.r#type()).unwrap();
    let mut bytes = [0xa5u8; 12];
    assert_eq!(
        binder.pack_into(&mut bytes[..11], &input, &offset),
        Err(ProgramError::Type(TypeError::invalid("kernel input batch expected 12 destination bytes but got 11"))),
    );
    assert_eq!(
        binder.pack_into(&mut bytes, &input, &Array::scalar(0u32).unwrap()),
        Err(ProgramError::Type(TypeError::invalid(
            "kernel input batch expected input 1 of type `i32[]` but got `u32[]`",
        ))),
    );
    assert_eq!(bytes, [0xa5; 12]);
    assert_eq!(binder.pack_into(&mut bytes, &input, &offset), Ok(()));
    assert_eq!(&bytes[..], binder.pack(&input, &offset).unwrap().storage_bytes());
}

#[test]
fn test_kernel_input_batch_try_pack() {
    // These argument names are also natural choices for the generated storage parameters.
    #[kernel(crate = "kernels_alias", batch(destination, buffers))]
    fn difference(
        #[input(data_type = I32, rank = 0)] buffers: &Array,
        #[input(data_type = I32, rank = 0)] destination: &Array,
        #[output(data_type = I32, shape = [])] result: &mut Array,
    ) {
        result.store(buffers.load() - destination.load());
    }

    let first = Array::scalar(1i32).unwrap();
    let second = Array::scalar(2i32).unwrap();
    let (_, binder) = difference::specialize(&first.r#type(), &second.r#type()).unwrap();
    let mut buffers = KernelInputBuffers::new(binder.batch(), 1).unwrap();
    let packed = binder.try_pack(&mut buffers, &second, &first).unwrap().unwrap();
    let retained = packed.clone();
    drop(packed);
    assert_eq!(binder.try_pack(&mut buffers, &first, &second), Ok(None));
    assert_eq!(
        binder.try_pack(&mut buffers, &first, &Array::scalar(2u32).unwrap()),
        Err(ProgramError::Type(TypeError::invalid(
            "kernel input batch expected input 1 of type `i32[]` but got `u32[]`",
        ))),
    );
    assert_eq!(retained.as_ref(), &[2, 0, 0, 0, 1, 0, 0, 0]);

    // Releasing the last consumer makes this slot available to the next upload.
    let address = retained.as_ptr();
    drop(retained);
    let reused = binder.try_pack(&mut buffers, &first, &second).unwrap().unwrap();
    assert_eq!(reused.as_ptr(), address);
    assert_eq!(reused.as_ref(), &[1, 0, 0, 0, 2, 0, 0, 0]);
}

#[test]
fn test_kernel_input_batch_prepare_inputs() {
    let input = Array::vector(vec![1.0f32, -0.0]).unwrap();
    let offset = Array::scalar(0i32).unwrap();
    let (_, binder) = update::specialize::<2>(&offset.r#type(), &input.r#type(), &input.r#type()).unwrap();
    assert_eq!(
        binder.prepare_inputs(&offset, &input).unwrap_err(),
        ProgramError::Type(TypeError::invalid("kernel input batch expected input 0 of type `f32[2]` but got `i32[]`")),
    );
    let mut buffers = KernelInputBuffers::new(binder.batch(), 1).unwrap();
    let prepared = binder.prepare_inputs(&input, &offset).unwrap();
    let pending = prepared.try_pack(&mut buffers).unwrap().unwrap();
    assert_eq!(prepared.try_pack(&mut buffers), Ok(None));
    drop(pending);
    let packet = prepared.try_pack(&mut buffers).unwrap().unwrap();
    assert_eq!(&*packet, binder.pack(&input, &offset).unwrap().storage_bytes());
}

#[test]
fn test_kernel_input_batch_unpack() {
    #[kernel(crate = "kernels_alias", batch(x))]
    fn identity<T: ryft_core::ArrayElement>(
        #[input(data_type = T, rank = 1)] x: &Array,
        #[output(data_type = T, shape = [x.shape()[0]])] output: &mut Array,
    ) {
        output.store(x.load());
    }

    let input = Array::vector(vec![1i16, -3]).unwrap();
    let (_, binder) = identity::specialize::<i16>(&input.r#type()).unwrap();
    assert_eq!(binder.unpack(&binder.pack(&input).unwrap()), Ok(input.clone()));
    let group = binder.group::<2>(1).unwrap();
    let packed = group.batch().pack(&[&input, &input]).unwrap();
    assert_eq!(binder.unpack_group(&group, &packed), Ok([input.clone(), input]));

    // A placed input is valid for an ordinary call even though it cannot be packed for transport.
    let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
    let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["x"]).unwrap();
    let placed = ArrayType::new_static(DataType::I16, [2]).with_sharding(sharding).unwrap();
    let input = Array::from_elements(placed.clone(), &[1i16, -3]).unwrap();
    assert_eq!(
        identity::specialize::<i16>(&placed).map(|_| ()),
        Err(ProgramError::Type(TypeError::invalid(
            "kernel input batch requires default memory and no layout or sharding for input 0",
        ))),
    );
    let (_, value, finish) = identity::prepare::<i16, _>(&input).unwrap();
    assert_eq!(finish(vec![value]), Ok(input));
}

#[test]
fn test_kernel_input_batch_unpack_group() {
    let input = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let initial = Array::vector(vec![0.0f32, 0.0]).unwrap();
    let empty = Array::vector(vec![0.0f32; 4]).unwrap();
    let zero = Array::scalar(0i32).unwrap();
    let one = Array::scalar(1i32).unwrap();
    let (_, binder) = update::specialize::<2>(&zero.r#type(), &input.r#type(), &initial.r#type()).unwrap();
    let group = binder.group::<2>(4).unwrap();
    let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
    let padding = binder.prepare_inputs(&empty, &zero).unwrap();
    let lanes = [None, Some(binder.prepare_inputs(&input, &one).unwrap())];
    let bytes = group.try_pack_partial(&mut buffers, &lanes, &padding).unwrap().unwrap();
    let packed = Array::new(group.batch().packed_type().clone(), bytes.to_vec()).unwrap();

    // Identical packet sizes do not establish that the fields are in the declared batch order.
    let reversed = KernelInputBatch::new(vec![zero.r#type().into_owned(), input.r#type().into_owned()]).unwrap();
    let other = reversed.group::<2>(4).unwrap();
    assert_eq!(other.batch().packed_type(), group.batch().packed_type());
    assert_eq!(
        binder.unpack_group(&other, &packed),
        Err(TypeError::invalid("input group has a different request batch").into()),
    );

    let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
        |inputs: Vec<KernelTracer>| {
            let inputs = inputs.project_parameters::<ArrayType>()?;
            let lanes = binder.unpack_group(&group, &inputs[0])?;
            Ok(lanes
                .into_iter()
                .flat_map(|(input, offset)| [input.into_value(), offset.into_value()])
                .collect::<Vec<_>>())
        },
        vec![ArrayIrType::Array(group.batch().packed_type().clone())],
    )
    .unwrap();
    let expected = vec![empty, zero, input, one].into_iter().map(ArrayIrValue::Array).collect::<Vec<_>>();
    assert_eq!(program.interpret(vec![ArrayIrValue::Array(packed)]), Ok(expected));
}

#[test]
fn test_kernel_input_batch_try_submit() {
    /// A request completes only when explicitly drained.
    struct Delayed(AtomicBool);

    impl ReferenceCompletionBackend for Delayed {
        fn r#await(&self) -> Result<(), Arc<str>> {
            self.0.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    // Every input has the same type. The packing order matters even when all type checks pass.
    #[kernel(crate = "kernels_alias", batch(submit, pipeline, key))]
    fn product(
        #[input(data_type = I32, rank = 0)] key: &Array,
        #[input(data_type = I32, rank = 0)] pipeline: &Array,
        #[input(data_type = I32, rank = 0)] submit: &Array,
        #[output(data_type = I32, shape = [])] result: &mut Array,
    ) {
        result.store((key.load() - pipeline.load()) * submit.load());
    }

    let scalar = ArrayType::scalar(DataType::I32);
    let (definition, binder) = product::specialize(&scalar, &scalar, &scalar).unwrap();
    let contract = KernelContract::from_kernel(
        &definition.verify().unwrap(),
        1,
        KernelEnvironment::Interpreter,
        KernelNumerics::Exact,
        vec![scalar; 3],
    )
    .unwrap();
    let variant = KernelVariant::new("host", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO).unwrap();
    let mut catalog = KernelCatalog::new(0);
    catalog.publish(&contract, variant, definition).unwrap();
    let mut pipeline = KernelPipeline::new(binder.batch(), 2).unwrap();
    let submit = |bytes: Arc<[u8]>, completion| -> Result<_, Box<ProgramError>> {
        let packed = Array::new(binder.batch().packed_type().clone(), bytes.to_vec())?;
        let (scale, right, left) = binder.unpack(&packed)?;
        let ((left, right, scale), finish) = binder.bind(&left, &right, &scale)?;
        let selection = catalog.select(&contract, KernelRequest::new(0, 1)).unwrap();
        let pending = selection
            .submit(vec![left, right, scale], |program, inputs| {
                let output = finish(program.interpret(inputs, 1).unwrap()).unwrap();
                Execution::pending(Ok(output), completion, |error| error)
            })
            .unwrap();
        Ok(pending)
    };
    let skipped = |_| -> Result<_, Box<ProgramError>> { panic!("rejected request reached the backend") };
    let [two, three, ten] = [2i32, 3, 10].map(|value| Array::scalar(value).unwrap());
    let wrong = Array::scalar(10u32).unwrap();
    assert_eq!(
        binder.try_submit(&mut pipeline, 1, &two, &three, &wrong, skipped),
        Err(Box::new(ProgramError::Type(TypeError::invalid(
            "kernel input batch expected input 2 of type `i32[]` but got `u32[]`",
        )))),
    );
    let error = Box::new(ProgramError::MalformedProgram("submission failed".to_string()));
    assert_eq!(binder.try_submit(&mut pipeline, 1, &two, &three, &ten, |_| Err(error.clone())), Err(error));
    assert!(pipeline.is_empty());

    let delayed = ReferenceCompletion::new(Delayed(AtomicBool::new(false)));
    let mut retained = Vec::new();
    assert_eq!(
        binder.try_submit(&mut pipeline, 1, &two, &three, &ten, |bytes| {
            retained.push(bytes.clone());
            submit(bytes, delayed.clone())
        }),
        Ok(true),
    );
    assert_eq!(binder.try_submit(&mut pipeline, 1, &three, &two, &ten, skipped), Ok(false));
    assert_eq!(pipeline.try_complete(), None);
    assert_eq!(
        binder.try_submit(&mut pipeline, 2, &three, &two, &ten, |bytes| {
            retained.push(bytes.clone());
            submit(bytes, ReferenceCompletion::ready(Ok(())))
        }),
        Ok(true),
    );
    assert_eq!(binder.try_submit(&mut pipeline, 3, &two, &three, &ten, skipped), Ok(false));
    assert_eq!(pipeline.try_complete(), Some((2, Ok(Array::scalar(24i32).unwrap()))));
    assert_eq!(delayed.is_ready(), Ok(false));

    // The key is free, but both transfers still retain their bytes.
    assert_eq!(binder.try_submit(&mut pipeline, 2, &two, &three, &ten, skipped), Ok(false));
    drop(retained);
    assert_eq!(
        binder.try_submit(&mut pipeline, 2, &two, &three, &ten, |bytes| {
            submit(bytes, ReferenceCompletion::ready(Err("readback failed".into())))
        }),
        Ok(true),
    );
    assert_eq!(catalog.invalidate(&contract), 1);
    assert_eq!(pipeline.try_complete(), Some((2, Err("readback failed".into()))));
    assert_eq!(pipeline.complete(), Some((1, Ok(Array::scalar(14i32).unwrap()))));
    assert_eq!(delayed.is_ready(), Ok(true));
    assert!(pipeline.is_empty());
}

#[test]
fn test_kernel_input_batch_try_dispatch() {
    // The user arguments share names with the generated dispatch parameters. Packing reverses their order.
    #[kernel(crate = "kernels_alias", batch(dispatcher, submit))]
    fn difference(
        #[input(data_type = I32, rank = 0)] submit: &Array,
        #[input(data_type = I32, rank = 0)] dispatcher: &Array,
        #[output(data_type = I32, shape = [])] result: &mut Array,
    ) {
        result.store(submit.load() - dispatcher.load());
    }

    let scalar = ArrayType::scalar(DataType::I32);
    let (definition, binder) = difference::specialize(&scalar, &scalar).unwrap();
    let contract = KernelContract::from_kernel(
        &definition.verify().unwrap(),
        1,
        KernelEnvironment::Interpreter,
        KernelNumerics::Exact,
        vec![scalar; 2],
    )
    .unwrap();
    let variant = KernelVariant::new("host", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO).unwrap();
    let mut catalog = KernelCatalog::new(0);
    catalog.publish(&contract, variant, definition).unwrap();
    let caller = thread::current().id();
    let [two, seven] = [2i32, 7].map(|value| Array::scalar(value).unwrap());
    thread::scope(|scope| {
        let mut pipeline = KernelPipeline::new(binder.batch(), 2).unwrap();
        let dispatcher = pipeline.dispatcher(scope, 1).unwrap();
        let submit = |packet: Arc<[u8]>| {
            assert_ne!(thread::current().id(), caller);
            let (right, left) = binder.unpack(&Array::vector(packet.to_vec())?)?;
            let selection = catalog.select(&contract, KernelRequest::new(0, 1)).unwrap();
            Ok(selection
                .submit(vec![left, right], |program, inputs| Execution::ready(program.interpret(inputs, 1)))
                .unwrap())
        };
        let skipped = |_| panic!("rejected request reached the worker");
        let wrong = Array::scalar(7u32).unwrap();
        assert_eq!(
            binder.try_dispatch(&mut pipeline, &dispatcher, 1, &two, &wrong, skipped),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel input batch expected input 1 of type `i32[]` but got `u32[]`",
            ))),
        );
        assert_eq!(binder.try_dispatch(&mut pipeline, &dispatcher, 1, &two, &seven, submit), Ok(true));
        assert_eq!(binder.try_dispatch(&mut pipeline, &dispatcher, 1, &seven, &two, skipped), Ok(false));
        assert_eq!(pipeline.complete(), Some((1, Ok(vec![Array::scalar(5i32).unwrap()]))));

        // Input errors are synchronous. A callback failure arrives with the accepted key.
        let fail = |_| Err(ProgramError::MalformedProgram("upload failed".to_string()));
        assert_eq!(binder.try_dispatch(&mut pipeline, &dispatcher, 1, &seven, &two, fail), Ok(true));
        assert_eq!(pipeline.complete(), Some((1, Err(ProgramError::MalformedProgram("upload failed".to_string())))));

        // Prepared handoff keeps the same reversed binder order and rechecks keys on every admission.
        let mut pipeline = KernelPipeline::prepared(binder.batch(), 1).unwrap();
        let inputs = binder.prepare_inputs(&seven, &two).unwrap();
        let packet = pipeline.try_prepare(1, &inputs).unwrap().unwrap();
        assert_eq!(packet.try_dispatch(&dispatcher, submit), Ok(true));
        assert!(pipeline.try_prepare(1, &inputs).unwrap().is_none());
        assert_eq!(pipeline.complete(), Some((1, Ok(vec![Array::scalar(-5i32).unwrap()]))));
    });
}

#[test]
fn test_kernel_specialize() {
    CALLS.set(0);
    let input = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let initial = Array::vector(vec![5.0f32, 6.0]).unwrap();
    let offset = Array::scalar(1i32).unwrap();
    let (definition, binder) = update::specialize::<2>(&offset.r#type(), &input.r#type(), &initial.r#type()).unwrap();
    assert_eq!(CALLS.get(), 1);
    assert_eq!(
        binder.bind(&Array::scalar(1u32).unwrap(), &input, &initial).map(|_| ()),
        Err(ProgramError::Type(TypeError::invalid(
            "kernel argument `offset` has type `u32[]` but the specialization requires `i32[]`",
        )))
    );

    // A restored definition can use the original binder.
    let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
    drop(definition);
    let ((values, state, index), finish) = binder.bind(&offset, &input, &initial).unwrap();
    assert_eq!((&values, &state, &index), (&input, &initial, &offset));
    let (state, previous) = finish(restored.interpret(vec![values, state, index], 1).unwrap()).unwrap();
    assert_eq!(state, Array::vector(vec![3.0f32, 4.0]).unwrap());
    assert_eq!(previous, initial);

    // Change the prefetch and the data, threading the first result into the next call.
    let changed = Array::vector(vec![8.0f32, 9.0, 10.0, 11.0]).unwrap();
    let ((values, next, index), finish) = binder.bind(&Array::scalar(0i32).unwrap(), &changed, &state).unwrap();
    drop(binder);
    let outputs = restored.interpret(vec![values, next, index], 1).unwrap();
    assert_eq!(finish(outputs), Ok((Array::vector(vec![8.0f32, 9.0]).unwrap(), state)));
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn test_kernel_specialize_cache_updates() {
    let (definition, binder) = update_cache::specialize(
        &ArrayType::scalar(DataType::I32),
        &ArrayType::new_static(DataType::I32, [6]),
        &ArrayType::new_static(DataType::I32, [3, 6]),
    )
    .unwrap();
    let mut cache = Array::matrix(3, 6, (0i32..18).collect()).unwrap();
    let mut expected = (0i32..18).collect::<Vec<_>>();
    // The second tile of each write has only two valid entries. Keep both untouched rows and updated neighbors.
    for (row, first) in [(1i32, 20i32), (2, 30), (1, 40)] {
        let input = Array::vector((first..first + 6).collect()).unwrap();
        let ((index, values, previous), finish) = binder.bind(&Array::scalar(row).unwrap(), &input, &cache).unwrap();
        cache = finish(definition.interpret(vec![index, values, previous], 1).unwrap()).unwrap();
        let offset = row as usize * 6;
        expected[offset..offset + 6].copy_from_slice(&input.elements::<i32>().unwrap());
        assert_eq!(cache.elements::<i32>().unwrap(), expected);
    }
}

#[test]
fn test_kernel_specialize_mismatches() {
    let input = Array::vector(vec![1.0f32, 3.0]).unwrap();
    let scalar = Array::scalar(1.0f32).unwrap();
    assert_eq!(copy::specialize(&scalar.r#type()).map(|_| ()), copy(&scalar).map(|_| ()));

    let (_, binder) = copy::specialize(&input.r#type()).unwrap();
    let host = input.r#type().into_owned().with_memory(Memory::Host { pinned: true });
    let tiled = input.r#type().into_owned().with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
    for changed in [
        scalar,
        Array::vector(vec![1.0f32]).unwrap(),
        Array::vector(vec![1i32, 3]).unwrap(),
        Array::from_elements(host, &[1.0f32, 3.0]).unwrap(),
        Array::from_elements(tiled, &[1.0f32, 3.0]).unwrap(),
    ] {
        assert_eq!(
            binder.bind(&changed).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "kernel argument `x` has type `{}` but the specialization requires `f32[2]`",
                changed.r#type(),
            ))))
        );
    }
    let (x, finish) = binder.bind(&input).unwrap();
    assert_eq!(finish(vec![x]), Ok(input));
}

#[test]
fn test_kernel_specialize_placement() {
    let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
    let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["x"]).unwrap();
    let placed = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding).unwrap();
    let input = Array::from_elements(placed.clone(), &[1.0f32, 3.0]).unwrap();
    let unplaced = Array::vector(vec![1.0f32, 3.0]).unwrap();
    let (definition, binder) = copy::specialize(&placed).unwrap();
    assert_eq!(definition.operation().input_types(), vec![unplaced.r#type().into_owned().into()]);
    assert_eq!(
        binder.bind(&unplaced).map(|_| ()),
        Err(ProgramError::Type(TypeError::invalid(format!(
            "kernel argument `x` has type `f32[2]` but the specialization requires `{placed}`",
        ))))
    );
    let (x, finish) = binder.bind(&input).unwrap();
    let (_, pending) = binder.bind(&input).unwrap();
    assert_eq!(finish(vec![x]), Ok(input));
    assert_eq!(
        pending(vec![unplaced]),
        Err(ProgramError::Type(TypeError::invalid("kernel callback result type does not match the kernel signature"))),
    );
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

    // The same specialization works across value types with the same placed signature.
    let (_, binder) = copy::specialize(&input.r#type()).unwrap();
    let (x, check_array) = binder.bind(&input).unwrap();
    let (y, check_external) = binder.bind(&External(input.clone())).unwrap();
    assert_eq!(check_external(vec![y]).unwrap().0, input);
    assert_eq!(check_array(vec![x]), Ok(input));
}

#[allow(clippy::too_many_arguments)]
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
fn test_kernel_composite_projected_inputs() {
    #[derive(Parameterized, Clone, Debug, PartialEq, Eq)]
    struct Inputs<P: Parameter> {
        values: P,
        state: P,
        offset: P,
    }

    let function = composite(|input: Inputs<ArrayTracer>| update::<2, _>(&input.offset, &input.values, &input.state));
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
