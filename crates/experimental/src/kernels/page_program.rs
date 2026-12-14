//! Stage the traffic workload with one transfer for the changing inputs. The policy and the resident KV
//! buffers remain separate. Neither executable donates inputs, so discarded results need no rollback copy.

use pretty_assertions::assert_eq;
use ryft_core::{
    ArrayIrType, ArrayType, BroadcastLike, CompilationTracer, Concatenate, DataType, DomainTracingContext, Mul,
    ProgramError, Typed, ValueProjection, ZeroLike,
};
use ryft_kernels::{KernelDefinition, KernelInputBatch, KernelSchedule};
use ryft_xla::{KernelStagingContext, Operation, Session, Value as XlaValue};

use super::cache;
use super::execution::{DeviceRunner, Program};
use super::page_kernel::{self, append_and_attend};
use super::qualification::Sample;

/// Keeps the whole-pool append and decode calls unchanged and replaces their seven host transfers with one.
pub(super) fn batched(runner: &DeviceRunner, sample: &Sample) -> (Program, KernelInputBatch) {
    let (append, decode) = cache::definitions();
    let binding = runner.binding_for(&[&append, &decode], KernelSchedule::default(), false).unwrap();
    let fields = sample.inputs[2..9].iter().map(|input| input.r#type().into_owned()).collect();
    let batch = KernelInputBatch::new(fields).unwrap();
    let types = vec![
        ArrayIrType::Array(sample.inputs[0].r#type().into_owned()),
        ArrayIrType::Array(sample.inputs[1].r#type().into_owned()),
        ArrayIrType::Array(batch.packed_type().clone()),
        ArrayIrType::Array(sample.inputs[9].r#type().into_owned()),
    ];
    let program = runner
        .compile_inputs("traffic_batched", types, Some(binding), None, |inputs| {
            stage_pools(&append, &decode, &batch, inputs)
        })
        .unwrap();
    (program, batch)
}

/// Specializes one program per active row mask. Each active row contributes its prefix and tail pairs
/// in row order, followed by a single batch and the policy shared across all rows.
pub(super) fn paged(runner: &DeviceRunner, mask: usize, sample: &Sample) -> (Program, append_and_attend::Binder) {
    let (definitions, binder) = kernels(mask);
    let calls = definitions.iter().collect::<Vec<_>>();
    let binding = runner.binding_for(&calls, KernelSchedule::default(), false).unwrap();
    let mut types = Vec::new();
    for definition in &definitions {
        types.extend(definition.operation().input_types().into_iter().take(4));
    }
    types.push(ArrayIrType::Array(binder.batch().packed_type().clone()));
    types.push(ArrayIrType::Array(sample.inputs[9].r#type().into_owned()));
    let program = runner
        .compile_inputs("traffic_paged", types, Some(binding), None, |inputs| {
            stage_pages(mask, &definitions, &binder, inputs)
        })
        .unwrap();
    (program, binder)
}

/// Both updated pools feed the decoder and remain visible to the caller for publication.
fn stage_pools(
    append: &KernelDefinition,
    decode: &KernelDefinition,
    batch: &KernelInputBatch,
    mut inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let weights = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
    let packet = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
    let [key, value, rows, offsets, queries, table, lengths] = batch.unpack(&packet)?.try_into().unwrap();
    let queries = queries.mul(&weights.broadcast_like(&queries, &[1])?)?;
    inputs.extend([key, value, rows, offsets].map(|field| field.into_value()));
    let context = inputs[0].context();
    let mut outputs = context.stage_kernel(append, &inputs)?;
    let decode_inputs =
        [queries.into_value(), outputs[0].clone(), outputs[1].clone(), table.into_value(), lengths.into_value()];
    outputs.extend(context.stage_kernel(decode, &decode_inputs)?);
    Ok(outputs)
}

/// The row specializations select different indices within the same four batched inputs.
fn kernels(mask: usize) -> (Vec<KernelDefinition>, append_and_attend::Binder) {
    let (first, binder) = match mask {
        1 | 3 => page_kernel::define::<0>(),
        2 => page_kernel::define::<1>(),
        _ => panic!("expected a nonempty two-row mask"),
    };
    let mut definitions = vec![first];
    if mask == 3 {
        let (second, other) = page_kernel::define::<1>();
        assert_eq!(binder.batch(), other.batch());
        definitions.push(second);
    }
    (definitions, binder)
}

/// Returns only the replacement tails and a dense pair of attention rows. An inactive row receives exact
/// zeros and has no page inputs, kernel call or state outputs.
fn stage_pages(
    mask: usize,
    definitions: &[KernelDefinition],
    binder: &append_and_attend::Binder,
    mut inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let weights = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
    let packet = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
    let (key, value, queries, lengths) = binder.unpack(&packet)?;
    let queries = queries.mul(&weights.broadcast_like(&queries, &[1])?)?;
    let shared = [key, value, queries, lengths].map(|field| field.into_value());
    let mut outputs = Vec::new();
    let mut rows = Vec::new();
    let (pages, remainder) = inputs.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert_eq!(pages.len(), definitions.len());
    for (definition, pages) in definitions.iter().zip(pages) {
        let mut arguments = pages.to_vec();
        arguments.extend_from_slice(&shared);
        let mut results = pages[0].context().stage_kernel(definition, &arguments)?;
        rows.push(ValueProjection::<ArrayType>::into_projected(results.pop().unwrap())?);
        outputs.extend(results);
    }
    if rows.len() == 1 {
        let inactive = if mask == 1 { 1 } else { 0 };
        rows.insert(inactive, rows[0].zero_like()?);
    }
    outputs.push(rows[0].concatenate_with([&rows[1]], 0)?.into_value());
    Ok(outputs)
}

#[test]
fn test_stage_pools() {
    let (append, decode) = cache::definitions();
    let step = cache::Step::new(cache::TABLE, [16, 16], [true, true]).unwrap();
    let sample = step.sample(&cache::initial_state(), 0);
    let fields = sample.inputs[2..9].iter().map(|input| input.r#type().into_owned()).collect();
    let batch = KernelInputBatch::new(fields).unwrap();
    let mut inputs = append.operation().input_types();
    inputs.truncate(2);
    inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::U8, [24_656])));
    inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [32])));
    let (outputs, program) = DomainTracingContext::<Session, XlaValue>::trace(
        |inputs| stage_pools(&append, &decode, &batch, inputs),
        inputs,
    )
    .unwrap();
    let expected = sample
        .expected
        .iter()
        .map(|array| ArrayIrType::Array(array.r#type().into_owned()))
        .collect::<Vec<_>>();
    assert_eq!(outputs, expected);
    let calls = program
        .instructions()
        .iter()
        .filter(|call| matches!(call.operation(), Operation::Kernel(_)))
        .collect::<Vec<_>>();
    let [append, decode] = calls.as_slice() else { panic!("expected an append and a decode") };
    assert_eq!(append.outputs(), &decode.inputs()[1..3]);
    assert_eq!(append.outputs(), &program.output_ids()[..2]);
}

#[test]
fn test_stage_pages() {
    let page = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [8, 16, 128]));
    for (mask, active) in [(1, 1), (2, 1), (3, 2)] {
        let (definitions, binder) = kernels(mask);
        let mut inputs = vec![page.clone(); 4 * active];
        inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::U8, [24_592])));
        inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [32])));
        let (outputs, program) = DomainTracingContext::<Session, XlaValue>::trace(
            |inputs| stage_pages(mask, &definitions, &binder, inputs),
            inputs,
        )
        .unwrap();
        let mut expected = vec![page.clone(); 2 * active];
        expected.push(ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [2, 32, 128])));
        assert_eq!(outputs, expected);

        // Every call sees its own four pages followed by the same unpacked inputs. Keep tail replacement
        // order independent of which physical row supplied the attention result.
        let calls = program
            .instructions()
            .iter()
            .filter(|call| matches!(call.operation(), Operation::Kernel(_)))
            .collect::<Vec<_>>();
        assert_eq!(calls.len(), active);
        let rows = program.instructions().last().unwrap().inputs();
        for (index, call) in calls.iter().enumerate() {
            assert_eq!(&call.inputs()[..4], &program.input_ids()[index * 4..index * 4 + 4]);
            assert_eq!(&call.inputs()[4..], &calls[0].inputs()[4..]);
            assert_eq!(&call.outputs()[..2], &program.output_ids()[index * 2..index * 2 + 2]);
            let row = if mask == 2 { 1 } else { index };
            assert_eq!(rows[row], call.outputs()[2]);
        }
    }
}
