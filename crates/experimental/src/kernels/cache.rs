//! Stateful paged attention with a shared prefix, private tails and one device-resident pair of KV buffers.
//!
//! The two rows share page zero. Before submission the host validates all resident pages, even for a row that
//! pauses this step. It derives the append map and the attention inputs from the same logical lengths. Each
//! writable page has one owner, so separate GPU programs can update the two tails without a cross-worker fence.
//! The dependent attention call consumes both returned buffers before either can be donated to another step.

use pretty_assertions::assert_eq;
use ryft::{bf16, kernel};
use ryft_core::{Array, ArrayType, DataType, Typed};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_core::{
    ArrayIrType, Broadcast, BroadcastLike, Compare, CompilationTracer, Concatenate, Gather, GatherMode, Iota,
    ParameterProjection, ProgramError, Select, Slice, Transpose, Value, ValueProjection,
};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_kernels::KernelSchedule;
use ryft_kernels::{KernelDefinition, KernelTransformError};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_xla::{Array as XlaArray, KernelStagingContext, Session, Value as XlaValue};

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::adapters::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::attention::fused_paged_decode;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::attention_xla;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::execution::{Backend, DeviceRunner, Program, run};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::leases::Pages;
use super::qualification::{Sample, compare_attention};

/// Row zero finishes page one and continues on page three. Row one uses page two.
pub(super) const TABLE: [[u32; 4]; 2] = [[0, 1, 3, 0], [0, 2, 0, 0]];

/// Each entry specifies the lengths before the call and the rows that receive a new token.
pub(super) const STEPS: [([usize; 2], [bool; 2]); 4] = [
    ([31, 16], [true, true]),
    ([32, 17], [true, true]),
    ([33, 18], [false, true]),
    // Retire the first request and give its old tail to a new request sharing only the prefix.
    ([16, 19], [true, true]),
];

/// A checked assignment of logical rows to physical pages for this fixed capacity.
#[derive(Debug)]
pub(super) struct Step {
    /// Page numbers for the two pairs of slots consumed by each query.
    table: [[u32; 4]; 2],

    /// Lengths after appending, with zero for inactive queries.
    lengths: [usize; 2],

    /// Source row for each destination page.
    rows: [u32; 4],

    /// Token offset within each page, or 16 to suppress the write entirely.
    offsets: [u32; 4],
}

impl Step {
    /// Protects every occupied page against writes by another row. The first page is always read-only.
    pub(super) fn new(
        mut table: [[u32; 4]; 2],
        mut lengths: [usize; 2],
        active: [bool; 2],
    ) -> Result<Self, &'static str> {
        let mut rows = [0; 4];
        let mut offsets = [16; 4];
        let mut uses = [0; 4];
        for row in 0..2 {
            let length = lengths[row];
            if length > 64 || (active[row] && length == 64) {
                return Err("sequence exceeds the four page slots");
            }
            let live = length + usize::from(active[row]);
            for &page in &table[row][..live.div_ceil(16)] {
                let count = uses.get_mut(page as usize).ok_or("physical page out of bounds")?;
                *count += 1;
            }
            if active[row] {
                let page = table[row][length / 16] as usize;
                if page == 0 {
                    return Err("cannot append to the shared prefix");
                }
                rows[page] = row as u32;
                offsets[page] = (length % 16) as u32;
            }
            lengths[row] = if active[row] { live } else { 0 };
            // Ordinary XLA gathers inactive slots before masking them. Keep every submitted index in bounds.
            table[row][lengths[row].div_ceil(16)..].fill(0);
        }
        if offsets.iter().zip(uses).any(|(&offset, count)| offset < 16 && count != 1) {
            return Err("append requires exclusive use of the destination page");
        }
        Ok(Self { table, lengths, rows, offsets })
    }

    /// Builds the active tokens, including different data for the two rows, and updates a separate host oracle
    /// using logical positions rather than the kernel's physical-page map.
    pub(super) fn sample(&self, state: &[Array; 2], iteration: usize) -> Sample {
        let mut queries = vec![bf16::ZERO; 2 * 32 * 128];
        for (head, query) in queries.chunks_mut(128).enumerate() {
            query[0] = bf16::from_f32((head % 4 + 1) as f32);
        }
        let mut expected = state.each_ref().map(|array| array.elements::<bf16>().unwrap());
        let mut keys = vec![bf16::NAN; 2 * 8 * 128];
        let mut values = keys.clone();
        for (row, &length) in self.lengths.iter().enumerate() {
            if length == 0 {
                continue;
            }
            let position = length - 1;
            let page = self.table[row][position / 16] as usize;
            for head in 0..8 {
                let destination = ((head * 4 + page) * 16 + position % 16) * 128;
                let source = (row * 8 + head) * 128;
                for channel in 0..128 {
                    let key = bf16::from_f32(-((1 + iteration + row) as f32));
                    let value = bf16::from_f32((20 + 50 * row + 10 * iteration + head + channel % 7) as f32);
                    keys[source + channel] = key;
                    values[source + channel] = value;
                    expected[0][destination + channel] = key;
                    expected[1][destination + channel] = value;
                }
            }
        }
        let output = self.attention(&queries, &expected);
        let table =
            Array::from_elements(ArrayType::new_static(DataType::U32, [2, 2, 2]), self.table.as_flattened()).unwrap();
        let lengths = self.lengths.map(|length| [length.min(32) as u32, length.saturating_sub(32) as u32]);
        let tokens = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
        Sample {
            inputs: vec![
                state[0].clone(),
                state[1].clone(),
                Array::from_elements(tokens.clone(), &keys).unwrap(),
                Array::from_elements(tokens, &values).unwrap(),
                Array::vector(self.rows.to_vec()).unwrap(),
                Array::vector(self.offsets.to_vec()).unwrap(),
                Array::from_elements(output.r#type().into_owned(), &queries).unwrap(),
                table,
                Array::matrix(2, 2, lengths.as_flattened().to_vec()).unwrap(),
            ],
            expected: vec![pool(&expected[0]), pool(&expected[1]), output],
        }
    }

    /// Only channel zero contributes to each score. Each active row starts with a complete page of zero keys
    /// and appends strictly negative keys. The first split's maximum stays zero, so its weights are rounded to BF16
    /// relative to zero. The second split here contains at most one token and rescales a unit weight in F32.
    pub(super) fn attention(&self, queries: &[bf16], state: &[Vec<bf16>; 2]) -> Array {
        let mut output = vec![bf16::ZERO; 2 * 32 * 128];
        for (row, &length) in self.lengths.iter().enumerate() {
            assert!(length == 0 || (16..=33).contains(&length));
            for head in 0..32 {
                let query = (row * 32 + head) * 128;
                let mut weighted = [0f32; 128];
                let mut sum = 0f32;
                for token in 0..length {
                    let page = self.table[row][token / 16] as usize;
                    let offset = ((head / 4 * 4 + page) * 16 + token % 16) * 128;
                    let score = f32::from(queries[query]) * f32::from(state[0][offset]) / 128.0f32.sqrt();
                    let weight = score.exp();
                    sum += weight;
                    let rounded = if token < 32 { f32::from(bf16::from_f32(weight)) } else { weight };
                    for (channel, result) in weighted.iter_mut().enumerate() {
                        *result += rounded * f32::from(state[1][offset + channel]);
                    }
                }
                for (channel, weight) in weighted.into_iter().enumerate() {
                    output[query + channel] = bf16::from_f32(weight / sum.max(1.0));
                }
            }
        }
        Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 32, 128]), &output).unwrap()
    }
}

/// Builds one dense key or value pool.
fn pool(elements: &[bf16]) -> Array {
    Array::from_elements(ArrayType::new_static(DataType::BF16, [8, 4, 16, 128]), elements).unwrap()
}

/// Initializes the shared prefix and row zero's partial page. Every unused lane is poisoned.
pub(super) fn initial_state() -> [Array; 2] {
    let mut keys = vec![bf16::NAN; 8 * 4 * 16 * 128];
    let mut values = keys.clone();
    for head in 0..8 {
        let start = head * 4 * 16 * 128;
        keys[start..start + 31 * 128].fill(bf16::ZERO);
        values[start..start + 16 * 128].fill(bf16::ONE);
        values[start + 16 * 128..start + 31 * 128].fill(bf16::from_f32(3.0));
    }
    [pool(&keys), pool(&values)]
}

/// Each program owns one page of one key/value head. An offset of 16 selects an entirely masked tile.
/// Two active rows can therefore append in parallel without a dynamic write set in the verifier.
#[kernel(
    grid(head = 8, page = 4),
    requires = keys.shape()[0] == 8 && keys.shape()[1] == 4 && keys.shape()[2] == 16 && keys.shape()[3] == 128
        && values.shape()[0] == 8 && values.shape()[1] == 4 && values.shape()[2] == 16 && values.shape()[3] == 128
        && key.shape()[0] == 2 && key.shape()[1] == 8 && key.shape()[2] == 128
        && value.shape()[0] == 2 && value.shape()[1] == 8 && value.shape()[2] == 128
        && rows.shape()[0] == 4 && offsets.shape()[0] == 4,
)]
fn append(
    #[inout(data_type = BF16, rank = 4, block = [1, 1, 16, 128], index = [head, page, 0, 0])] keys: &mut Array,
    #[inout(data_type = BF16, rank = 4, block = [1, 1, 16, 128], index = [head, page, 0, 0])] values: &mut Array,
    #[input(data_type = BF16, rank = 3)] key: &Array,
    #[input(data_type = BF16, rank = 3)] value: &Array,
    #[input(data_type = U32, rank = 1, block = [1], index = [page])] rows: &Array,
    #[input(data_type = U32, rank = 1, block = [1], index = [page])] offsets: &Array,
) {
    let row = rows.load().reshape([]);
    let offset = offsets.load().reshape([]);
    let new_keys = key.tiles([1, 1, 128]).pad(0.0);
    let new_values = value.tiles([1, 1, 128]).pad(0.0);
    let key_tokens = keys.tiles([1, 1, 1, 128]);
    let value_tokens = values.tiles([1, 1, 1, 128]);
    key_tokens.store([0u32, 0u32, offset, 0u32], new_keys.load([row, head, 0u32]).reshape([1, 1, 1, 128]));
    value_tokens.store([0u32, 0u32, offset, 0u32], new_values.load([row, head, 0u32]).reshape([1, 1, 1, 128]));
}

/// Verifies both definitions for the precise physical contract before either is submitted.
pub(super) fn definitions() -> (KernelDefinition, KernelDefinition) {
    let cache = ArrayType::new_static(DataType::BF16, [8, 4, 16, 128]);
    let token = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
    let pages = ArrayType::new_static(DataType::U32, [4]);
    let append = append::definition(&cache, &cache, &token, &token, &pages, &pages).unwrap();
    let attention = fused_paged_decode::definition(
        &ArrayType::new_static(DataType::BF16, [2, 32, 128]),
        &cache,
        &cache,
        &ArrayType::new_static(DataType::U32, [2, 2, 2]),
        &ArrayType::new_static(DataType::U32, [2, 2]),
    )
    .unwrap();
    append.verify().unwrap();
    attention.verify().unwrap();
    (append, attention)
}

/// Reports the first differing byte, including padding and pages unrelated to the append.
pub(super) fn check_bytes(actual: &[u8], expected: &Array) {
    let expected = expected.logical_bytes();
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.iter().zip(expected.iter()).position(|(a, b)| a != b), None);
}

/// Each page selects its assigned row and replaces only the selected token within that page.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
pub(super) fn ordinary_append(
    inputs: &[CompilationTracer<Session>],
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let inputs = inputs.to_vec().project_parameters::<ArrayType>()?;
    let [keys, values, key, value, rows, offsets] = inputs.as_slice() else {
        return Err(ProgramError::InvalidInputCount { expected: 6, actual: inputs.len() });
    };
    let shape = ArrayType::new_static(DataType::U32, [4, 16]);
    let positions = offsets.domain().iota(&shape, 1)?;
    let selected = positions.equal(&offsets.broadcast(shape, &[0])?)?.broadcast_like(keys, &[1, 2])?;
    let key = key.gather_axis(rows, 0, GatherMode::Clip)?.transpose([1, 0, 2])?;
    let value = value.gather_axis(rows, 0, GatherMode::Clip)?.transpose([1, 0, 2])?;
    let keys = selected.select(&key.broadcast_like(keys, &[0, 1, 3])?, keys)?;
    let values = selected.select(&value.broadcast_like(values, &[0, 1, 3])?, values)?;
    Ok(vec![keys.into_value(), values.into_value()])
}

/// The same append and dependent attention expressed entirely with ordinary Ryft operations.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
pub(super) fn ordinary(
    inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    if inputs.len() != 9 {
        return Err(ProgramError::InvalidInputCount { expected: 9, actual: inputs.len() });
    }
    let mut result = ordinary_append(&inputs[..6])?;
    let tail = inputs[6..].to_vec().project_parameters::<ArrayType>()?;
    let [queries, table, lengths] = &tail[..] else { unreachable!() };
    let mut outputs = Vec::new();
    for row in 0..2 {
        let inputs = vec![
            queries.slice_axis(0, row, row + 1, 1)?.into_value(),
            result[0].clone(),
            result[1].clone(),
            table.slice_axis(0, row, row + 1, 1)?.into_value(),
            lengths.slice_axis(0, row, row + 1, 1)?.into_value(),
        ];
        let output = attention_xla::decode(inputs)?.pop().unwrap();
        outputs.push(ValueProjection::<ArrayType>::into_projected(output)?);
    }
    let output = outputs[0].concatenate_with([&outputs[1]], 0)?;
    result.push(output.into_value());
    Ok(result)
}

/// Compares the device addresses before and after a call without retaining a handle that would prevent donation.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
pub(super) fn address(array: &XlaArray) -> usize {
    array.block_until_ready().unwrap();
    let [shard] = array.shards() else { panic!("expected a single cache shard") };
    let buffer = shard.buffer().unwrap();
    // SAFETY: The owning array is live and its producer has completed. We only compare integer addresses and
    // never access device memory through them.
    unsafe { buffer.unsafe_pointer() }.unwrap()
}

/// Checks output metadata and every returned cache byte, then accounts for the addresses that changed. A
/// changed address measures replacement storage at this boundary. It cannot identify internal compiler copies.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn check_outputs(
    name: &str,
    sample: &Sample,
    outputs: Vec<XlaValue>,
    before: [usize; 2],
    retained: Option<&[XlaArray]>,
) -> Vec<XlaArray> {
    let mut pools = outputs
        .into_iter()
        .map(|output| {
            let XlaValue::Array(array) = output else { panic!("expected an array") };
            array
        })
        .collect::<Vec<_>>();
    assert_eq!(pools.len(), 3);
    for (actual, expected) in pools.iter().zip(&sample.expected) {
        assert_eq!(actual.data_type(), DataType::BF16);
        assert_eq!(actual.r#type().static_dimensions(), expected.r#type().static_dimensions());
    }
    let output = pools.pop().unwrap();
    compare_attention(name, &output.copy_to_host_bytes().unwrap(), &sample.expected[2]);
    let after = [address(&pools[0]), address(&pools[1])];
    assert!(before[0] != before[1] && after[0] != after[1]);
    let reused = [before[0] == after[0], before[1] == after[1]];
    let mut replaced_bytes = 0;
    for (index, pool) in pools.iter().enumerate() {
        check_bytes(&pool.copy_to_host_bytes().unwrap(), &sample.expected[index]);
        if !reused[index] {
            replaced_bytes += pool.size_in_bytes().unwrap();
        }
        if let Some(original) = retained {
            assert!(!before.contains(&after[index]));
            check_bytes(&original[index].copy_to_host_bytes().unwrap(), &sample.inputs[index]);
        }
    }
    eprintln!("{name}, retained {}, KV reuse {reused:?}, replaced {replaced_bytes} bytes", retained.is_some());
    pools
}

/// Submits two independent pairs of pools while sharing the read-only query and all page metadata. Each
/// executable replaces whole pools, so different writers may overlap only when their pools are disjoint.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn concurrent(name: &str, program: &Program) {
    let pages = Pages::new(8);
    let step = Step::new(TABLE, [31, 16], [true, true]).unwrap();
    let state = initial_state();
    let samples = [step.sample(&state, 0), step.sample(&state, 1)];
    let shared = program.upload_inputs(&samples[0].inputs[4..]);
    let inputs = samples.each_ref().map(|sample| {
        let mut inputs = program.upload_inputs(&sample.inputs[..4]);
        inputs.extend(shared.iter().cloned());
        inputs
    });
    let before = inputs.each_ref().map(|inputs| [address(&inputs[0]), address(&inputs[1])]);
    assert!(before[0].iter().all(|address| !before[1].contains(address)));
    let mut pending = Vec::new();
    for (index, inputs) in inputs.into_iter().enumerate() {
        let base = index * 4;
        let lease = pages.reserve(&[(base, 0), (base + 3, 0)], &[(base + 1, 0), (base + 2, 0)]).unwrap();
        let tokens = inputs[2..4].to_vec();
        pending.push((index, tokens, lease.submit(|| program.submit(inputs))));
    }
    assert_eq!(pages.reserve(&[], &[(1, 0), (6, 0)]).err(), Some("page in use"));
    // Wait in reverse order. Each invocation must return its own replacement state and attention.
    for (index, tokens, call) in pending.into_iter().rev() {
        let outputs = call.wait().unwrap();
        let sample = &samples[index];
        check_outputs(&format!("{name} concurrent {index}"), sample, outputs, before[index], None);
        for (original, expected) in tokens.iter().chain(&shared).zip(&sample.inputs[2..]) {
            check_bytes(&original.copy_to_host_bytes().unwrap(), expected);
        }
    }
    assert_eq!(std::array::from_fn(|page| pages.generation(page)), [0, 1, 1, 0, 0, 1, 1, 0]);
}

/// Reports allocator high water marks for the client. These include other programs that used the same device.
/// Resetting the counters here would affect other sessions sharing this client.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
pub(super) fn report_memory(name: &str, session: &Session) {
    for (device, statistics) in session.device_memory_statistics().unwrap() {
        if let Some(statistics) = statistics {
            eprintln!(
                "{name} device {device} allocator bytes in use {}, cumulative peak in use {:?}, peak allocated {:?}",
                statistics.bytes_in_use, statistics.peak_bytes_in_use, statistics.peak_allocated_bytes,
            );
        } else {
            eprintln!("{name} device {device} allocator statistics unavailable");
        }
    }
}

/// Uploads the initial cache only once. Every subsequent step consumes the preceding device outputs directly.
/// The host snapshots track the expected logical contents and allow byte comparisons after synchronization.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn exercise(name: &str, program: Program) {
    let pages = Pages::new(4);
    let mut generations = [0u64; 4];
    let mut state = initial_state();
    let mut buffers = program.upload_inputs(&state);
    let session = buffers[0].session().clone();
    report_memory(&format!("{name} initial"), &session);
    for (iteration, (lengths, active)) in STEPS.into_iter().enumerate() {
        let step = Step::new(TABLE, lengths, active).unwrap();
        let sample = step.sample(&state, iteration);
        // Each result preserves the entire previous pool. A page outside the write set must stay readable even
        // when the allocator has to copy it to a fresh destination.
        let (reads, writes): (Vec<_>, Vec<_>) =
            generations.into_iter().enumerate().partition(|&(page, _)| step.offsets[page] == 16);
        let lease = pages.reserve(&reads, &writes).unwrap();
        let before = [address(&buffers[0]), address(&buffers[1])];
        let retained = (iteration == 1).then(|| buffers.clone());
        let inputs = program.upload_inputs(&sample.inputs[2..]);
        buffers.extend(inputs.iter().cloned());
        let pending = lease.submit(|| program.submit(buffers));
        assert_eq!(pages.reserve(&[], &writes).err(), Some("page in use"));
        let outputs = pending.wait().unwrap();
        for &(page, generation) in &writes {
            generations[page] += 1;
            assert_eq!(pages.reserve(&[], &[(page, generation)]).err(), Some("stale page generation"));
        }
        assert_eq!(std::array::from_fn(|page| pages.generation(page)), generations);
        let label = format!("{name} step {iteration}");
        buffers = check_outputs(&label, &sample, outputs, before, retained.as_deref());
        state = std::array::from_fn(|index| sample.expected[index].clone());
        for (original, expected) in inputs.iter().zip(&sample.inputs[2..]) {
            check_bytes(&original.copy_to_host_bytes().unwrap(), expected);
        }
        report_memory(&label, &session);
    }

    // Cancellation drains the submitted work and discards its outputs. Even a completed device write cannot
    // publish the new generation when the request was cancelled.
    let sample = Step::new(TABLE, [17, 20], [false, true]).unwrap().sample(&state, STEPS.len());
    let lease = pages
        .reserve(&[(0, generations[0]), (1, generations[1]), (3, generations[3])], &[(2, generations[2])])
        .unwrap();
    buffers.extend(program.upload_inputs(&sample.inputs[2..]));
    lease.submit(|| program.submit(buffers)).cancel().unwrap();
    assert_eq!(pages.generation(2), generations[2]);
    assert_eq!(pages.reserve(&[], &[(2, generations[2])]).err(), Some("page is quarantined"));
    // Donation consumed both whole pools. Cancellation discarded the only handles to their replacements,
    // so even the read-only pages have no backing storage to reuse. Retire this ledger with its pools.
    drop(pages);
    concurrent(name, &program);
    report_memory(&format!("{name} after cancellation and concurrent calls"), &session);
}

/// Keeps the input ABI and donation policy identical for both programs. The staged data dependencies order both
/// KV writes before the first attention read within the executable.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn qualify(runner: &DeviceRunner) {
    let sample = Step::new(TABLE, [31, 16], [true, true]).unwrap().sample(&initial_state(), 0);
    let types = sample.inputs.iter().map(|input| ArrayIrType::from(input.r#type().into_owned())).collect::<Vec<_>>();
    let donation = Some(vec![true, true, false, false, false, false, false, false, false]);
    let baseline = runner.compile_inputs("cache_xla", types.clone(), None, donation.clone(), ordinary).unwrap();
    exercise("cache_xla", baseline);
    let (append, decode) = definitions();
    let binding = runner.binding_for(&[&append, &decode], KernelSchedule::default(), false).unwrap();
    let kernels = runner
        .compile_inputs("cache_kernels", types, Some(binding), donation, |inputs| {
            let context = inputs[0].context();
            let mut outputs = context.stage_kernel(&append, &inputs[..6])?;
            let decode_inputs =
                [inputs[6].clone(), outputs[0].clone(), outputs[1].clone(), inputs[7].clone(), inputs[8].clone()];
            outputs.extend(context.stage_kernel(&decode, &decode_inputs)?);
            Ok(outputs)
        })
        .unwrap();
    exercise("cache_kernels", kernels);
}

#[test]
fn test_step_new() {
    let step = Step::new(TABLE, [31, 16], [true, true]).unwrap();
    assert_eq!(step.rows, [0, 0, 1, 0]);
    assert_eq!(step.offsets, [16, 15, 0, 16]);
    assert_eq!(step.lengths, [32, 17]);
    let inactive = Step::new(TABLE, [33, 18], [false, true]).unwrap();
    assert_eq!(inactive.table[0], [0; 4]);
    assert_eq!(inactive.offsets, [16, 16, 2, 16]);
    assert_eq!(inactive.lengths, [0, 19]);
    for length in [64, usize::MAX] {
        assert_eq!(Step::new(TABLE, [length, 16], [true, true]).unwrap_err(), "sequence exceeds the four page slots");
    }
    assert_eq!(Step::new(TABLE, [15, 16], [true, true]).unwrap_err(), "cannot append to the shared prefix");
    let mut table = TABLE;
    table[0][3] = u32::MAX;
    assert_eq!(Step::new(table, [31, 16], [true, true]).unwrap().table[0], [0, 1, 0, 0]);
    table[1][1] = 4;
    assert_eq!(Step::new(table, [31, 16], [true, true]).unwrap_err(), "physical page out of bounds");
    table[1][1] = 1;
    for active in [[true, true], [false, true]] {
        assert_eq!(
            Step::new(table, [31, 16], active).unwrap_err(),
            "append requires exclusive use of the destination page",
        );
    }
}

#[test]
fn test_append() {
    let (append, decode) = definitions();
    let mut state = initial_state();
    for (iteration, (lengths, active)) in STEPS.into_iter().enumerate() {
        let sample = Step::new(TABLE, lengths, active).unwrap().sample(&state, iteration);
        state = append.interpret(sample.inputs[..6].to_vec(), 1024).unwrap().try_into().unwrap();
        for (actual, expected) in state.iter().zip(&sample.expected) {
            check_bytes(&actual.logical_bytes(), expected);
        }
        let inputs = vec![
            sample.inputs[6].clone(),
            state[0].clone(),
            state[1].clone(),
            sample.inputs[7].clone(),
            sample.inputs[8].clone(),
        ];
        let output = decode.interpret(inputs, 1024).unwrap();
        assert_eq!(output.len(), 1);
        compare_attention("host append", &output[0].logical_bytes(), &sample.expected[2]);
    }
}

#[test]
fn test_append_batched() {
    let (append, decode) = definitions();
    let step = Step::new(TABLE, [31, 16], [true, true]).unwrap();
    let state = initial_state();
    let first = step.sample(&state, 0);
    let second = step.sample(&state, 1);
    // A batch may reuse the read-only append map, queries and attention metadata. Sharing either writable
    // pool would let separate batch items race on the same physical pages.
    let axes = [Some(0), Some(0), Some(0), Some(0), None, None];
    for index in 0..2 {
        let mut shared = axes;
        shared[index] = None;
        assert!(matches!(
            append.batched(2, &shared, 1024),
            Err(KernelTransformError::Unsupported { message })
                if message == format!("writable parameter {index} requires a mapped batch axis"),
        ));
    }
    let stack = |left: &Array, right: &Array| {
        let mut dimensions = left.r#type().static_dimensions().unwrap();
        dimensions.insert(0, 2);
        let shape = ArrayType::new_static(DataType::BF16, dimensions);
        Array::from_logical_bytes(shape, &[left.logical_bytes(), right.logical_bytes()].concat()).unwrap()
    };
    let mut inputs = (0..4).map(|index| stack(&first.inputs[index], &second.inputs[index])).collect::<Vec<_>>();
    inputs.extend_from_slice(&first.inputs[4..6]);
    let outputs = append.batched(2, &axes, 1024).unwrap().interpret(inputs, 1024).unwrap();
    assert_eq!(outputs.len(), 2);
    for (index, pool) in outputs.iter().enumerate() {
        check_bytes(&pool.logical_bytes(), &stack(&first.expected[index], &second.expected[index]));
    }
    let mut inputs = vec![first.inputs[6].clone()];
    inputs.extend(outputs);
    inputs.extend_from_slice(&first.inputs[7..]);
    let axes = [None, Some(0), Some(0), None, None, Some(0)];
    let outputs = decode.batched(2, &axes, 1024).unwrap().interpret(inputs, 1024).unwrap();
    assert_eq!(outputs.len(), 1);
    compare_attention("batched append", &outputs[0].logical_bytes(), &stack(&first.expected[2], &second.expected[2]));
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_adapter_admission() {
    let (append, decode) = definitions();
    for (name, definition) in [("append", append), ("decode", decode)] {
        let kernel = definition.verify().unwrap();
        check_mosaic(name, &kernel);
        check_cutile(name, &kernel);
        assert!(!matches!(check_triton(name, &kernel), TritonResult::MissingBarrier));
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_cache_on_cuda() {
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, qualify);
    }
}
