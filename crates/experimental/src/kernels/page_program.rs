//! Stage the traffic workload with one transfer for the changing inputs. The policy and the resident KV
//! buffers remain separate. Neither executable donates inputs, so discarded results need no rollback copy.

use pretty_assertions::assert_eq;
use ryft_core::{
    Array, ArrayIrType, ArrayType, BroadcastLike, CompilationTracer, Concatenate, DataType, DomainTracingContext, Mul,
    ParameterProjection, ProgramError, Reshape, Slice, Typed, ValueProjection, ZeroLike,
};
use ryft_kernels::{KernelCallContext, KernelDefinition, KernelInputBatch, KernelInputGroup, KernelSchedule};
use ryft_xla::{Operation, Session, Value as XlaValue};

use super::cache;
use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::execution::{DeviceRunner, Program};
use super::page_kernel::{self, append_and_attend};
use super::qualification::{Sample, compare_attention};

/// The same append and attention computation with one boundary changed at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Path {
    /// One packet input and a dense attention output.
    Dense,
    /// Already resident fields instead of one packet. Only compared on resident inputs.
    Unpacked,
    /// One result per live row. No concatenation or inactive zero row on the device.
    Rows,
    /// Combine the two rows of a single key only when both are active.
    Grouped,
}

impl Path {
    /// Number of trailing attention arrays after the KV replacements.
    pub(super) fn results(self, mask: usize) -> usize {
        if self == Self::Rows { mask.count_ones() as usize } else { 1 }
    }
}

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
pub(super) fn paged(
    runner: &DeviceRunner,
    mask: usize,
    sample: &Sample,
    path: Path,
) -> (Program, append_and_attend::Binder) {
    let (mut definitions, binder) = kernels(mask);
    let mut types = Vec::new();
    for definition in &definitions {
        types.extend(definition.operation().input_types().into_iter().take(4));
    }
    if path == Path::Unpacked {
        types.extend(binder.batch().input_types().iter().cloned().map(ArrayIrType::Array));
    } else {
        types.push(ArrayIrType::Array(binder.batch().packed_type().clone()));
    }
    types.push(ArrayIrType::Array(sample.inputs[9].r#type().into_owned()));
    if path == Path::Grouped && mask == 3 {
        definitions = vec![grouped()];
    }
    let calls = definitions.iter().collect::<Vec<_>>();
    let binding = runner.binding_for(&calls, KernelSchedule::default(), false).unwrap();
    let program = runner
        .compile_inputs("traffic_paged", types, Some(binding), None, |inputs| {
            stage_pages(path, mask, &definitions, &binder, inputs)
        })
        .unwrap();
    (program, binder)
}

/// Mosaic can consume a slice of the packet directly and requires each device pointer to be aligned.
pub(super) const FIELD_ALIGNMENT: usize = 256;

/// Compile a single invocation over independent requests with identical row masks. Keep each explicit
/// launch and replacement pair unchanged. Only the host boundary and the dense result assembly are shared.
pub(super) fn requests<const LANES: usize>(
    runner: &DeviceRunner,
    mask: usize,
    sample: &Sample,
) -> (Program, append_and_attend::Binder) {
    let (definitions, binder) = kernels(mask);
    let group = binder.group::<LANES>(FIELD_ALIGNMENT).unwrap();
    let mut types = Vec::new();
    for _ in 0..LANES {
        for definition in &definitions {
            types.extend(definition.operation().input_types().into_iter().take(4));
        }
    }
    types.push(ArrayIrType::Array(group.batch().packed_type().clone()));
    types.push(ArrayIrType::Array(sample.inputs[9].r#type().into_owned()));
    let calls = definitions.iter().collect::<Vec<_>>();
    let binding = runner.binding_for(&calls, KernelSchedule::default(), false).unwrap();
    let program = runner
        .compile_inputs("traffic_requests", types, Some(binding), None, |inputs| {
            stage_requests(mask, &definitions, &binder, &group, inputs)
        })
        .unwrap();
    (program, binder)
}

/// Reuse the unpacked single-request computation. Each invocation has its own page inputs and private
/// outputs. All requests observe the same weight generation.
fn stage_requests<const LANES: usize>(
    mask: usize,
    definitions: &[KernelDefinition],
    binder: &append_and_attend::Binder,
    group: &KernelInputGroup<LANES>,
    mut inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let weights = inputs.pop().unwrap();
    let packet = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
    let pages = definitions.len() * 4;
    assert_eq!(inputs.len(), LANES * pages);
    let mut outputs = Vec::new();
    let mut rows = Vec::with_capacity(LANES);
    for (pages, fields) in inputs.chunks_exact(pages).zip(group.unpack(&packet)?) {
        let mut arguments = pages.to_vec();
        arguments.extend(fields.into_iter().map(|field| field.into_value()));
        arguments.push(weights.clone());
        let mut results = stage_pages(Path::Unpacked, mask, definitions, binder, arguments)?;
        rows.push(ValueProjection::<ArrayType>::into_projected(results.pop().unwrap())?);
        outputs.extend(results);
    }
    outputs.push(rows[0].concatenate_with(&rows[1..], 0)?.into_value());
    Ok(outputs)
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
    let mut outputs = context.call_kernel(append, &inputs)?;
    let decode_inputs =
        [queries.into_value(), outputs[0].clone(), outputs[1].clone(), table.into_value(), lengths.into_value()];
    outputs.extend(context.call_kernel(decode, &decode_inputs)?);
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

/// Specialize to a single token row and lift the verified kernel over two independent rows. This adds a
/// grid axis without changing the attention arithmetic or the ownership of each key/value head.
fn grouped() -> KernelDefinition {
    let page = ArrayType::new_static(DataType::BF16, [8, 16, 128]);
    let token = ArrayType::new_static(DataType::BF16, [1, 8, 128]);
    let queries = ArrayType::new_static(DataType::BF16, [1, 32, 128]);
    let lengths = ArrayType::new_static(DataType::U32, [1, 2]);
    let (row, _) =
        append_and_attend::specialize::<0>(&page, &page, &page, &page, &token, &token, &queries, &lengths).unwrap();
    row.batched(2, &[Some(0); 11], 16).unwrap()
}

/// Pack pages by role and restore the two replacement pairs in request order. Both rows have already
/// arrived, so there is no padding or batching delay. No call holds results for a different request.
fn stage_group(
    definition: &KernelDefinition,
    inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let fields = inputs.project_parameters::<ArrayType>()?;
    let mut arguments = Vec::with_capacity(8);
    for index in 0..4 {
        let pages = fields[index].concatenate_with([&fields[index + 4]], 0)?;
        arguments.push(pages.reshape([2, 8, 16, 128])?.into_value());
    }
    arguments.push(fields[8].reshape([2, 1, 8, 128])?.into_value());
    arguments.push(fields[9].reshape([2, 1, 8, 128])?.into_value());
    arguments.push(fields[10].reshape([2, 1, 32, 128])?.into_value());
    arguments.push(fields[11].reshape([2, 1, 2])?.into_value());
    let results = arguments[0].context().call_kernel(definition, &arguments)?.project_parameters::<ArrayType>()?;
    let mut outputs = Vec::with_capacity(5);
    for row in 0..2 {
        for page in &results[..2] {
            outputs.push(page.slice_axis(0, row, row + 1, 1)?.reshape([8, 16, 128])?.into_value());
        }
    }
    outputs.push(results[2].reshape([2, 32, 128])?.into_value());
    Ok(outputs)
}

/// Return replacement tails and either the live attention rows or a dense pair with exact inactive zeros.
fn stage_pages(
    path: Path,
    mask: usize,
    definitions: &[KernelDefinition],
    binder: &append_and_attend::Binder,
    mut inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let weights = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
    let (key, value, queries, lengths) = if path == Path::Unpacked {
        let fields = inputs.split_off(inputs.len() - 4).project_parameters::<ArrayType>()?;
        let [key, value, queries, lengths] = fields.try_into().unwrap();
        (key, value, queries, lengths)
    } else {
        let packet = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
        binder.unpack(&packet)?
    };
    let queries = queries.mul(&weights.broadcast_like(&queries, &[1])?)?;
    let shared = [key, value, queries, lengths].map(|field| field.into_value());
    if path == Path::Grouped && mask == 3 {
        inputs.extend(shared);
        return stage_group(&definitions[0], inputs);
    }
    let mut outputs = Vec::new();
    let mut rows = Vec::new();
    let (pages, remainder) = inputs.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert_eq!(pages.len(), definitions.len());
    for (definition, pages) in definitions.iter().zip(pages) {
        let mut arguments = pages.to_vec();
        arguments.extend_from_slice(&shared);
        let mut results = pages[0].context().call_kernel(definition, &arguments)?;
        rows.push(ValueProjection::<ArrayType>::into_projected(results.pop().unwrap())?);
        outputs.extend(results);
    }
    if path == Path::Rows {
        outputs.extend(rows.into_iter().map(|row| row.into_value()));
        return Ok(outputs);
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
fn test_grouped() {
    let state = cache::initial_state();
    let sample = cache::Step::new(cache::TABLE, [31, 16], [true, true]).unwrap().sample(&state, 1);
    let pages = |pool: &Array, first, second| {
        page_kernel::page(pool, first)
            .concatenate_with([&page_kernel::page(pool, second)], 0)
            .unwrap()
            .reshape([2, 8, 16, 128])
            .unwrap()
    };
    let inputs = vec![
        pages(&state[0], 0, 0),
        pages(&state[1], 0, 0),
        pages(&state[0], 1, 2),
        pages(&state[1], 1, 2),
        sample.inputs[2].reshape([2, 1, 8, 128]).unwrap(),
        sample.inputs[3].reshape([2, 1, 8, 128]).unwrap(),
        sample.inputs[6].reshape([2, 1, 32, 128]).unwrap(),
        sample.inputs[8].reshape([2, 1, 2]).unwrap(),
    ];
    let results = grouped().interpret(inputs, 16).unwrap();
    assert_eq!(results.len(), 3);
    for (index, actual) in results[..2].iter().enumerate() {
        cache::check_bytes(&actual.logical_bytes(), &pages(&sample.expected[index], 1, 2));
    }
    compare_attention("grouped", &results[2].logical_bytes(), &sample.expected[2]);
}

#[test]
fn test_grouped_admission() {
    let definition = grouped();
    let verified = definition.verify().unwrap();
    check_mosaic("grouped", &verified);
    check_cutile("grouped", &verified);
    assert!(!matches!(check_triton("grouped", &verified), TritonResult::MissingBarrier));
}

#[test]
fn test_stage_requests() {
    let page = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [8, 16, 128]));
    for mask in [1usize, 2, 3] {
        let (definitions, binder) = kernels(mask);
        let group = binder.group::<4>(FIELD_ALIGNMENT).unwrap();
        let calls = 4 * mask.count_ones() as usize;
        let mut inputs = vec![page.clone(); 4 * calls];
        inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::U8, [99_088])));
        inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [32])));
        let (outputs, program) = DomainTracingContext::<Session, XlaValue>::trace(
            |inputs| stage_requests(mask, &definitions, &binder, &group, inputs),
            inputs,
        )
        .unwrap();
        let mut expected = vec![page.clone(); 2 * calls];
        expected.push(ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [8, 32, 128])));
        assert_eq!(outputs, expected);
        let kernels = program.instructions().iter().filter(|call| matches!(call.operation(), Operation::Kernel(_)));
        assert_eq!(kernels.count(), calls);
    }
}

#[test]
fn test_stage_page_paths() {
    let page = ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [8, 16, 128]));
    for path in [Path::Unpacked, Path::Rows, Path::Grouped] {
        let (mut definitions, binder) = kernels(3);
        let mut inputs = vec![page.clone(); 8];
        if path == Path::Unpacked {
            inputs.extend(binder.batch().input_types().iter().cloned().map(ArrayIrType::Array));
        } else {
            inputs.push(ArrayIrType::Array(binder.batch().packed_type().clone()));
        }
        inputs.push(ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [32])));
        if path == Path::Grouped {
            definitions = vec![grouped()];
        }
        let (outputs, program) = DomainTracingContext::<Session, XlaValue>::trace(
            |inputs| stage_pages(path, 3, &definitions, &binder, inputs),
            inputs,
        )
        .unwrap();
        let mut expected = vec![page.clone(); 4];
        let shape = if path == Path::Rows { [1, 32, 128] } else { [2, 32, 128] };
        expected.extend(vec![ArrayIrType::Array(ArrayType::new_static(DataType::BF16, shape)); path.results(3)]);
        assert_eq!(outputs, expected);
        let calls = program.instructions().iter().filter(|call| matches!(call.operation(), Operation::Kernel(_)));
        assert_eq!(calls.count(), definitions.len());
    }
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
            |inputs| stage_pages(Path::Dense, mask, &definitions, &binder, inputs),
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
