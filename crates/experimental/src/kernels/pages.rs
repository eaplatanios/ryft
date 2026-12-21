//! Check the page and packet boundaries against the whole-cache reference. Each active row replaces its
//! private key and value pages. The prefix and every input must survive the call unchanged.

use pretty_assertions::assert_eq;
use ryft_core::{
    Array, ArrayIrType, ArrayType, BroadcastLike, CompilationTracer, Concatenate, DataType, DomainTracingContext, Mul,
    ParameterProjection, ProgramError, Reshape, Slice, ValueProjection, ZeroLike, bf16,
};
use ryft_kernels::{KernelCallContext, KernelDefinition, KernelInputGroup, KernelSchedule};
use ryft_xla::{Operation, Session, Value};

use super::cache::{Step, TABLE, check_bytes, initial_state};
use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::execution::{Backend, DeviceRunner, check_inputs, input_types, run};
use super::page_kernel::{self, append_and_attend, page};
use super::qualification::{Sample, compare_attention};
use super::readback::{ROW_BYTES, readback_row, readback_rows, readback_with_layout};

/// Mosaic can consume a slice of a packet directly and requires aligned device pointers.
const FIELD_ALIGNMENT: usize = 256;

const LANES: usize = 4;

/// The same append and attention computation with one boundary changed at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    /// One packet input and a dense attention output.
    Dense,
    /// Four separate inputs for the two tokens, queries and lengths.
    Unpacked,
    /// One result per live row. No concatenation or inactive zero row on the device.
    Rows,
    /// Run both active rows in a single batched kernel.
    Grouped,
}

impl Path {
    /// Number of trailing attention arrays after the KV replacements.
    fn results(self, mask: usize) -> usize {
        if self == Self::Rows { mask.count_ones() as usize } else { 1 }
    }
}

fn weights() -> Array {
    Array::vector((0..32).map(|head| bf16::from_f32(1.0 + (head % 2) as f32 * 0.25)).collect::<Vec<_>>()).unwrap()
}

/// The two rows share a prefix. Each request has distinct tokens so an exchange of lanes changes the result.
fn sample(mask: usize, lane: usize, weights: &Array) -> Sample {
    let step = Step::new(TABLE, [31, 16], [mask & 1 != 0, mask & 2 != 0]).unwrap();
    let mut sample = step.sample(&initial_state(), lane);
    let weights = weights.elements::<bf16>().unwrap();
    let mut queries = sample.inputs[6].elements::<bf16>().unwrap();
    for (head, query) in queries.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        query[0] = bf16::from_f32(query[0].to_f32() * weights[head % 32].to_f32());
    }
    let pools = std::array::from_fn(|index| sample.expected[index].elements::<bf16>().unwrap());
    sample.expected[2] = step.attention(&queries, &pools);
    sample
}

fn pages(sample: &Sample, mask: usize) -> Vec<Array> {
    let mut inputs = Vec::new();
    for (row, table) in TABLE.iter().enumerate() {
        if mask & (1 << row) != 0 {
            for &number in &table[..2] {
                inputs.extend(sample.inputs[..2].iter().map(|pool| page(pool, number as usize)));
            }
        }
    }
    inputs
}

fn fields(sample: &Sample) -> [&Array; 4] {
    [2, 3, 6, 8].map(|index| &sample.inputs[index])
}

fn packet(group: &KernelInputGroup<LANES>, samples: &[Sample; LANES]) -> Array {
    group.batch().pack(&samples.iter().flat_map(fields).collect::<Vec<_>>()).unwrap()
}

/// Reuse the unpacked single-request computation. Each invocation has its own page inputs and private
/// outputs. All requests observe the same weight generation.
fn stage_requests(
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
        let mut call_inputs = pages.to_vec();
        call_inputs.extend(fields.into_iter().map(|field| field.into_value()));
        call_inputs.push(weights.clone());
        let mut results = stage_pages(Path::Unpacked, mask, definitions, binder, call_inputs)?;
        rows.push(ValueProjection::<ArrayType>::into_projected(results.pop().unwrap())?);
        outputs.extend(results);
    }
    outputs.push(rows[0].concatenate_with(&rows[1..], 0)?.into_value());
    Ok(outputs)
}

/// The row specializations select different indices within the same four batched inputs.
fn kernels(mask: usize) -> (Vec<KernelDefinition>, append_and_attend::Binder) {
    let (first, binder) = match mask {
        1 | 3 => page_kernel::define::<0>(),
        2 => page_kernel::define::<1>(),
        _ => panic!("expected a non-empty two-row mask"),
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
    let mut call_inputs = Vec::with_capacity(8);
    for index in 0..4 {
        let pages = fields[index].concatenate_with([&fields[index + 4]], 0)?;
        call_inputs.push(pages.reshape([2, 8, 16, 128])?.into_value());
    }
    call_inputs.push(fields[8].reshape([2, 1, 8, 128])?.into_value());
    call_inputs.push(fields[9].reshape([2, 1, 8, 128])?.into_value());
    call_inputs.push(fields[10].reshape([2, 1, 32, 128])?.into_value());
    call_inputs.push(fields[11].reshape([2, 1, 2])?.into_value());
    let results = call_inputs[0].context().call_kernel(definition, &call_inputs)?.project_parameters::<ArrayType>()?;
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
    if path == Path::Grouped {
        inputs.extend(shared);
        return stage_group(&definitions[0], inputs);
    }
    let mut outputs = Vec::new();
    let mut rows = Vec::new();
    let (pages, remainder) = inputs.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert_eq!(pages.len(), definitions.len());
    for (definition, pages) in definitions.iter().zip(pages) {
        let mut call_inputs = pages.to_vec();
        call_inputs.extend_from_slice(&shared);
        let mut results = pages[0].context().call_kernel(definition, &call_inputs)?;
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

fn check_replacements(outputs: &[Value], sample: &Sample, mask: usize) {
    let mut outputs = outputs.iter();
    for (row, table) in TABLE.iter().enumerate() {
        if mask & (1 << row) != 0 {
            for pool in &sample.expected[..2] {
                let Some(Value::Array(output)) = outputs.next() else { panic!("expected a replacement page") };
                check_bytes(&output.copy_to_host_bytes().unwrap(), &page(pool, table[1] as usize));
            }
        }
    }
    assert!(outputs.next().is_none());
}

fn check_rows(runner: &DeviceRunner, mask: usize, path: Path) {
    let (mut definitions, binder) = kernels(mask);
    let weights = weights();
    let sample = sample(mask, 0, &weights);
    let mut inputs = pages(&sample, mask);
    let [key, value, queries, lengths] = fields(&sample);
    if path == Path::Unpacked {
        inputs.extend([key, value, queries, lengths].into_iter().cloned());
    } else {
        inputs.push(binder.pack(key, value, queries, lengths).unwrap());
    }
    inputs.push(weights);

    if path == Path::Grouped {
        assert_eq!(mask, 3);
        definitions = vec![grouped()];
    }
    let calls = definitions.iter().collect::<Vec<_>>();
    let binding = runner.binding_for(&calls, KernelSchedule::default(), false).unwrap();
    let program = runner
        .compile_inputs("paged_rows", input_types(&inputs), Some(binding), None, |inputs| {
            stage_pages(path, mask, &definitions, &binder, inputs)
        })
        .unwrap();
    let placed = program.upload_inputs(&inputs);
    let outputs = program.submit(placed.clone()).r#await().unwrap();
    let mut bytes = vec![0; 2 * ROW_BYTES];
    if path == Path::Rows {
        let (replacements, rows) = outputs.split_at(outputs.len() - path.results(mask));
        check_replacements(replacements, &sample, mask);
        let mut rows = rows.iter();
        for (row, target) in bytes.as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
            if mask & (1 << row) != 0 {
                let copy = readback_row(rows.next().unwrap(), vec![0; ROW_BYTES]).r#await().unwrap();
                target.copy_from_slice(&copy.into_buffer().unwrap());
            }
        }
    } else {
        let (outputs, copy, _) = readback_with_layout(outputs, bytes, true).r#await().unwrap();
        check_replacements(&outputs[..outputs.len() - 1], &sample, mask);
        bytes = copy.into_buffer().unwrap();
    }
    compare_attention("paged rows", &bytes, &sample.expected[2]);
    check_inputs("paged rows", &placed, &inputs);
}

/// Pack four requests into one aligned input and transfer all eight attention rows together.
fn check_requests(runner: &DeviceRunner, mask: usize) {
    let (definitions, binder) = kernels(mask);
    let group = binder.group::<LANES>(FIELD_ALIGNMENT).unwrap();
    let weights = weights();
    let samples = std::array::from_fn(|lane| sample(mask, lane, &weights));
    let mut inputs = samples.iter().flat_map(|sample| pages(sample, mask)).collect::<Vec<_>>();
    inputs.push(packet(&group, &samples));
    inputs.push(weights);

    let calls = definitions.iter().collect::<Vec<_>>();
    let binding = runner.binding_for(&calls, KernelSchedule::default(), false).unwrap();
    let program = runner
        .compile_inputs("paged_requests", input_types(&inputs), Some(binding), None, |inputs| {
            stage_requests(mask, &definitions, &binder, &group, inputs)
        })
        .unwrap();
    let placed = program.upload_inputs(&inputs);
    let outputs = program.submit(placed.clone()).r#await().unwrap();
    let (outputs, copy) = readback_rows(outputs, vec![0; LANES * 2 * ROW_BYTES], LANES * 2).r#await().unwrap();
    let bytes = copy.into_buffer().unwrap();
    let count = mask.count_ones() as usize * 2;
    assert_eq!(outputs.len(), LANES * count + 1);
    assert_eq!(bytes.len(), LANES * 2 * ROW_BYTES);
    for (lane, sample) in samples.iter().enumerate() {
        check_replacements(&outputs[lane * count..(lane + 1) * count], sample, mask);
        let rows = &bytes[lane * 2 * ROW_BYTES..(lane + 1) * 2 * ROW_BYTES];
        compare_attention("grouped requests", rows, &sample.expected[2]);
    }
    check_inputs("grouped requests", &placed, &inputs);
}

#[test]
fn test_grouped() {
    let weights = weights();
    let sample = sample(3, 1, &weights);
    let queries = &sample.inputs[6];
    let queries = queries.mul(&weights.broadcast_like(queries, &[1]).unwrap()).unwrap();
    let pages = |pool: &Array, first, second| {
        page(pool, first)
            .concatenate_with([&page(pool, second)], 0)
            .unwrap()
            .reshape([2, 8, 16, 128])
            .unwrap()
    };
    let inputs = vec![
        pages(&sample.inputs[0], 0, 0),
        pages(&sample.inputs[1], 0, 0),
        pages(&sample.inputs[0], 1, 2),
        pages(&sample.inputs[1], 1, 2),
        sample.inputs[2].reshape([2, 1, 8, 128]).unwrap(),
        sample.inputs[3].reshape([2, 1, 8, 128]).unwrap(),
        queries.reshape([2, 1, 32, 128]).unwrap(),
        sample.inputs[8].reshape([2, 1, 2]).unwrap(),
    ];
    let results = grouped().interpret(inputs, 16).unwrap();
    assert_eq!(results.len(), 3);
    for (index, actual) in results[..2].iter().enumerate() {
        check_bytes(&actual.logical_bytes(), &pages(&sample.expected[index], 1, 2));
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
        let group = binder.group::<LANES>(FIELD_ALIGNMENT).unwrap();
        let weights = weights();
        let samples = std::array::from_fn(|lane| sample(mask, lane, &weights));
        let packed = packet(&group, &samples);
        for (lane, sample) in group.unpack(&packed).unwrap().iter().zip(&samples) {
            for (actual, expected) in lane.iter().zip(fields(sample)) {
                check_bytes(&actual.logical_bytes(), expected);
            }
        }

        let calls = LANES * mask.count_ones() as usize;
        let mut inputs = vec![page.clone(); 4 * calls];
        inputs.extend(input_types(&[packed, weights]));
        assert_eq!(inputs[4 * calls], ArrayIrType::Array(ArrayType::new_static(DataType::U8, [99_088])));
        let (outputs, program) = DomainTracingContext::<Session, Value>::trace(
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
        let (outputs, program) = DomainTracingContext::<Session, Value>::trace(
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
        let (outputs, program) = DomainTracingContext::<Session, Value>::trace(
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

#[test]
fn test_page_boundaries_on_cuda() {
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            for mask in 1..=3 {
                check_rows(runner, mask, Path::Dense);
                check_rows(runner, mask, Path::Rows);
                check_requests(runner, mask);
            }
            check_rows(runner, 3, Path::Unpacked);
            check_rows(runner, 3, Path::Grouped);
        });
    }
}
