//! Isolates input submission and page replacement on the existing two-row traffic trace. Direct and
//! batched execute the same whole-pool kernels. The paged variant binds only active rows and fuses
//! the append with attention, so a change in its latency cannot be attributed to ownership alone.
//!
//! A second comparison uses the same warmed paged executables for all three transfer policies. Each
//! step depends on the previous publication. Overlap is limited to the current call and the two policy
//! replacements. No upload or readback for a future request moves outside the measured interval.
//!
//! The independent comparison admits four requests together at each tick. They share both read-only
//! prefixes and own separate writable tails. All four calls drain before their next inputs arrive.

use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use std::{env, thread};

use pretty_assertions::assert_eq;
use serde_json::{Value as Json, json};

use ryft_core::{Array, ArrayType, DataType, Execution, bf16};
use ryft_kernels::KernelPageAccess::{Read, Replace};
use ryft_kernels::{
    KernelCatalog, KernelInputBatch, KernelInputBuffers, KernelPageAccess, KernelPagePool, KernelPageSubmission,
    KernelPageUpdate, KernelPipeline, KernelProfile, KernelRequest, KernelSubmission, KernelVariant,
};
use ryft_pjrt::BufferType;
use ryft_xla::{Array as DeviceArray, ArrayTypeExtension, Error, Session, Value};

use crate::tests::test_for_each_platform;

use super::cache::{address, check_bytes};
use super::execution::{Backend, DeviceRunner, Program, run};
use super::page_kernel::{append_and_attend, page};
use super::page_program::{self, Path};
use super::qualification::{Sample, compare_attention};
use super::readback::{Readback, readback, readback_row, readback_rows, readback_with_layout};
use super::traffic::{self, COHORTS, Consumption, Frame, StreamSink, types};

/// One weight allocation per policy generation, shared across the warmed row masks.
type Owner = (Arc<Program>, Arc<DeviceArray>);

/// Logical pages zero and three are shared. Lane zero also describes the original single-request trace.
const LANES: [[usize; 4]; 4] = [[0, 1, 2, 3], [0, 4, 5, 3], [0, 6, 7, 3], [0, 8, 9, 3]];

/// The independent streams retain completed rows for comparison after the timed interval.
type Streams = [[StreamSink; COHORTS]; LANES.len()];

/// Host order is row, head, channel, with inactive rows filled with exact zeroes.
const ROW_BYTES: usize = 32 * 128 * size_of::<bf16>();

/// A successful invocation yields the ordered arrays and, for independent pages, publication rights.
struct Completed<'o> {
    values: Vec<Value>,
    update: Option<KernelPageUpdate<'o, DeviceArray, 2>>,
    attention: Option<Vec<u8>>,
}

/// The same asynchronous execution for both storage policies.
enum Pending<'o> {
    Whole(KernelSubmission<Owner, Vec<Value>, Error>),
    Paged(KernelPageSubmission<'o, DeviceArray, 2, Owner, Vec<Value>, Error>),
    Readback(KernelPageSubmission<'o, DeviceArray, 2, Owner, (Vec<Value>, Readback), Error>),
}

impl<'o> Pending<'o> {
    /// Observe pending work only in the untimed validation pass.
    fn is_ready(&self) -> bool {
        match self {
            Self::Whole(call) => call.is_ready().unwrap(),
            Self::Paged(call) => call.is_ready().unwrap(),
            Self::Readback(call) => call.is_ready().unwrap(),
        }
    }

    /// Resolve the old policy's call even when a replacement has already been published. Cancellation
    /// waits for completion without reading the attention output or exposing the reserved pages.
    fn finish(self, generation: u64, cancelled: bool) -> Option<Completed<'o>> {
        match self {
            Self::Whole(call) => {
                assert_eq!(call.generation(), generation);
                if cancelled {
                    call.discard().unwrap();
                    return None;
                }
                Some(Completed { values: call.r#await().unwrap(), update: None, attention: None })
            }
            Self::Paged(call) => {
                assert_eq!(call.generation(), generation);
                if cancelled {
                    call.discard().unwrap();
                    return None;
                }
                let (values, update) = call.r#await().unwrap();
                Some(Completed { values, update: Some(update), attention: None })
            }
            Self::Readback(call) => {
                assert!(!cancelled);
                assert_eq!(call.generation(), generation);
                let ((values, attention), update) = call.r#await().unwrap();
                Some(Completed { values, update: Some(update), attention: Some(attention.into_buffer().unwrap()) })
            }
        }
    }
}

/// Input contracts for the three implementations.
enum Inputs {
    Direct,
    Batched(KernelInputBatch),
    Paged(Box<append_and_attend::Binder>),
}

impl Inputs {
    /// Pack on every tick, including validation. Both the metadata and the token values change.
    fn pack(&self, inputs: &[Array]) -> Option<Array> {
        match self {
            Self::Direct => None,
            Self::Batched(batch) => Some(batch.pack(&inputs[2..9].iter().collect::<Vec<_>>()).unwrap()),
            Self::Paged(binder) => Some(binder.pack(&inputs[2], &inputs[3], &inputs[6], &inputs[8]).unwrap()),
        }
    }
}

/// One fixed executable for both rows, or a small, exhaustive set indexed by active row mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Direct,
    Batched,
    Paged,
}

/// The latter two policies reuse the same two host upload slots across all three row masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transfer {
    Blocking,
    Upload,
    Readback,
}

/// Storage allocated once per trial. The transport can retain the two immutable packets independently.
/// One output allocation suffices because the consumer finishes each tick before the next arrival.
struct Buffers {
    uploads: KernelInputBuffers,
    upload_addresses: Vec<usize>,
    output: Option<Vec<u8>>,
    output_address: Option<usize>,
}

impl Buffers {
    /// The three row masks share one input signature and the same dense attention result.
    fn new(inputs: &Inputs, transfer: Transfer) -> Option<Self> {
        if transfer == Transfer::Blocking {
            return None;
        }
        let Inputs::Paged(binder) = inputs else { panic!("expected a paged program") };
        let uploads = KernelInputBuffers::new(binder.batch(), 2).unwrap();
        let output = (transfer == Transfer::Readback).then(|| vec![0u8; 2 * 32 * 128 * size_of::<bf16>()]);
        let output_address = output.as_ref().map(|bytes| bytes.as_ptr() as usize);
        Some(Self { uploads, upload_addresses: Vec::with_capacity(2), output, output_address })
    }

    /// Check actual address reuse without keeping an extra owner that could delay slot retirement.
    fn pack(&mut self, binder: &append_and_attend::Binder, inputs: &[Array]) -> Arc<[u8]> {
        let packet = binder
            .try_pack(&mut self.uploads, &inputs[2], &inputs[3], &inputs[6], &inputs[8])
            .unwrap()
            .expect("both packets still in use after the previous call drained");
        let address = packet.as_ptr() as usize;
        if !self.upload_addresses.contains(&address) {
            self.upload_addresses.push(address);
            assert!(self.upload_addresses.len() <= 2);
        }
        packet
    }
}

/// A compiled and reloaded program, the checked host bindings and actual device signature.
struct Warm {
    program: Arc<Program>,
    inputs: Inputs,
    profile: KernelProfile,
    variant: KernelVariant,
}

/// Host boundaries for one trace, in submission order.
#[derive(Default)]
struct Times {
    pack: Vec<u128>,
    upload: Vec<u128>,
    dispatch: Vec<u128>,
    wait: Vec<u128>,
    commit: Vec<u128>,
    step: Vec<u128>,
    pending_uploads: usize,
    pending_calls: usize,
}

/// Resolve the same physical page table used by the whole-pool call. An active row must have
/// exactly one full prefix and a token in its private tail.
fn accesses(sample: &Sample, mask: usize, generations: &[u64; 4], lane: usize) -> Vec<KernelPageAccess> {
    let table = sample.inputs[7].elements::<u32>().unwrap();
    let lengths = sample.inputs[8].elements::<u32>().unwrap();
    let mut accesses = Vec::with_capacity(4);
    for row in 0..2 {
        if mask & (1 << row) == 0 {
            continue;
        }
        assert!((17..=32).contains(&lengths[row * 2]) && lengths[row * 2 + 1] == 0);
        let prefix = table[row * 4] as usize;
        let tail = table[row * 4 + 1] as usize;
        assert!(matches!(prefix, 0 | 3));
        assert_eq!(tail, row + 1);
        accesses.push(Read { page: LANES[lane][prefix], generation: generations[prefix] });
        accesses.push(Replace { page: LANES[lane][tail], generation: generations[tail] });
    }
    accesses
}

/// Slice only on the host during setup and validation. Each pair has its own device storage.
fn pair(pools: &[Array], number: usize) -> [Array; 2] {
    [page(&pools[0], number), page(&pools[1], number)]
}

/// Keep identical values and binding order across the warmup and the resident device controls.
fn host_inputs(inputs: &Inputs, mask: usize, sample: &Sample, path: Path) -> Vec<Array> {
    let mut host = Vec::new();
    if matches!(inputs, Inputs::Paged(_)) {
        for access in accesses(sample, mask, &[0; 4], 0) {
            let (Read { page, .. } | Replace { page, .. }) = access;
            host.extend(pair(&sample.inputs, page));
        }
    } else {
        host.extend_from_slice(&sample.inputs[..2]);
    }
    if path == Path::Unpacked {
        host.extend([2, 3, 6, 8].map(|index| sample.inputs[index].clone()));
    } else if let Some(batch) = inputs.pack(&sample.inputs) {
        host.push(batch);
    } else {
        host.extend_from_slice(&sample.inputs[2..9]);
    }
    host.push(sample.inputs[9].clone());
    host
}

/// Reassemble live rows only on the host for the direct-result control.
fn attention_bytes(outputs: &[DeviceArray], path: Path, mask: usize) -> Vec<u8> {
    if path != Path::Rows {
        return outputs.last().unwrap().copy_to_host_bytes().unwrap();
    }
    let mut attention = vec![0u8; 2 * ROW_BYTES];
    let mut rows = outputs[outputs.len() - path.results(mask)..].iter();
    for (row, bytes) in attention.as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
        if mask & (1 << row) != 0 {
            bytes.copy_from_slice(&rows.next().unwrap().copy_to_host_bytes().unwrap());
        }
    }
    attention
}

/// This fixture has one dense U8 packet and one local weight shard in the same device memory.
/// Borrow the live generation's placement instead of resolving the device list for every packet.
/// PJRT retains the input until its transfer callback and the XLA constructor checks the new buffer.
fn upload_prepared(weights: &DeviceArray, packet: Arc<[u8]>, batch: &KernelInputBatch) -> DeviceArray {
    let session = weights.session();
    let memory = weights.shards()[0].buffer().unwrap().memory().unwrap();
    let shape = [packet.len() as u64];
    let buffer = session.client().buffer(packet, BufferType::U8, shape, None, memory, None).unwrap();
    DeviceArray::from_addressable_buffers(
        session,
        batch.packed_type().clone(),
        weights.mesh().clone(),
        None,
        vec![buffer],
    )
    .unwrap()
}

/// Run each signature before admitting it, including the second-row-only specialization absent
/// from the trace. Warm both one-row masks on a two-row sample and verify exact masked zeros.
fn warm(runner: &DeviceRunner, mode: Mode, mask: usize, sample: &Sample) -> Warm {
    warm_path(runner, mode, mask, sample, Path::Dense)
}

/// Bind the selected device boundary and verify its actual number of attention results.
fn warm_path(runner: &DeviceRunner, mode: Mode, mask: usize, sample: &Sample, path: Path) -> Warm {
    let start = Instant::now();
    let (program, inputs) = match mode {
        Mode::Direct => (traffic::compile(runner, sample, true), Inputs::Direct),
        Mode::Batched => {
            let (program, batch) = page_program::batched(runner, sample);
            (program, Inputs::Batched(batch))
        }
        Mode::Paged => {
            let (program, binder) = page_program::paged(runner, mask, sample, path);
            (program, Inputs::Paged(Box::new(binder)))
        }
    };
    let placed = program.upload_inputs(&host_inputs(&inputs, mask, sample, path));
    if mode == Mode::Paged && path != Path::Unpacked {
        let [packet, weights] = &placed[placed.len() - 2..] else { unreachable!() };
        assert_eq!(packet.data_type(), DataType::U8);
        assert_eq!(packet.shards().len(), 1);
        assert_eq!(weights.shards().len(), 1);
        assert_eq!(packet.mesh(), weights.mesh());
        let memory = |array: &DeviceArray| array.shards()[0].buffer().unwrap().memory().unwrap().id().unwrap();
        assert_eq!(memory(packet), memory(weights));
    }
    let (outputs, _) = program.invoke(&placed);
    let startup = start.elapsed();
    let replacements = &outputs[..outputs.len() - path.results(mask)];
    let mut expected = sample.expected[2].clone();
    if mode == Mode::Paged {
        check_replacements(replacements, sample, mask);
        let (rows, remainder) = expected.storage_bytes_mut().as_chunks_mut::<{ 32 * 128 * size_of::<bf16>() }>();
        assert!(remainder.is_empty() && rows.len() == 2);
        for (row, slice) in rows.iter_mut().enumerate() {
            if mask & (1 << row) == 0 {
                slice.fill(0);
            }
        }
    } else {
        traffic::check_pools(replacements, sample);
    }
    compare_attention("warm", &attention_bytes(&outputs, path, mask), &expected);
    let name = format!("{mode:?} {path:?} mask {mask}");
    let profile = traffic::attention_profile(runner, name, &placed, &outputs, path.results(mask));
    let mut costs: [Duration; 9] = std::array::from_fn(|_| program.invoke(&placed).1);
    costs.sort_unstable();
    let count = mask.count_ones() as usize;
    let occupancy = if mode == Mode::Paged { count..=count } else { 1..=2 };
    let variant = KernelVariant::new(format!("{mode:?}"), occupancy, startup, costs[4], costs[8])
        .unwrap()
        .with_scratch_bytes(program.scratch_bytes())
        .with_changing_membership(true);
    Warm { program: Arc::new(program), inputs, profile, variant }
}

/// Qualify the wider boundary on identical rows before comparing distinct per-request data. Pages stay
/// separate so each request can publish its replacements without a device copy of another request's state.
fn warm_requests(runner: &DeviceRunner, mask: usize, sample: &Sample) -> Warm {
    let start = Instant::now();
    let (program, binder) = page_program::requests::<{ LANES.len() }>(runner, mask, sample);
    let group = binder.group::<{ LANES.len() }>(page_program::FIELD_ALIGNMENT).unwrap();
    let inputs = Inputs::Paged(Box::new(binder));
    let mut pages = host_inputs(&inputs, mask, sample, Path::Unpacked);
    let weights = pages.pop().unwrap();
    let fields = pages.split_off(pages.len() - 4);
    let mut host = (0..LANES.len()).flat_map(|_| pages.iter().cloned()).collect::<Vec<_>>();
    let fields = (0..LANES.len()).flat_map(|_| fields.iter()).collect::<Vec<_>>();
    let packet = group.batch().pack(&fields).unwrap();
    host.extend([packet, weights]);
    let placed = program.upload_inputs(&host);
    let (outputs, _) = program.invoke(&placed);
    let startup = start.elapsed();
    let count = mask.count_ones() as usize;
    let (attention, replacements) = outputs.split_last().unwrap();
    assert_eq!(replacements.len(), LANES.len() * count * 2);
    for arrays in replacements.chunks_exact(count * 2) {
        check_replacements(arrays, sample, mask);
    }
    let mut expected = sample.expected[2].clone();
    for (row, bytes) in expected.storage_bytes_mut().as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
        if mask & (1 << row) == 0 {
            bytes.fill(0);
        }
    }
    let bytes = attention.copy_to_host_bytes().unwrap();
    assert_eq!(bytes.len(), LANES.len() * 2 * ROW_BYTES);
    for result in bytes.as_chunks::<{ 2 * ROW_BYTES }>().0 {
        compare_attention("warm requests", result, &expected);
    }
    let profile = traffic::attention_profile(runner, format!("requests mask {mask}"), &placed, &outputs, 1);
    let mut costs: [Duration; 9] = std::array::from_fn(|_| program.invoke(&placed).1);
    costs.sort_unstable();
    let occupancy = count * LANES.len();
    let variant = KernelVariant::new("requests", occupancy..=occupancy, startup, costs[4], costs[8])
        .unwrap()
        .with_scratch_bytes(program.scratch_bytes())
        .with_changing_membership(true);
    Warm { program: Arc::new(program), inputs, profile, variant }
}

/// Upload the new policy exactly once and publish all its variants together.
fn publish(programs: &[Warm], generation: usize, frame: &Frame) -> KernelCatalog<Owner> {
    let mut catalog = KernelCatalog::new(generation as u64);
    let weights = Arc::new(programs[0].program.upload_inputs(&frame.sample().inputs[9..]).pop().unwrap());
    for warm in programs {
        catalog
            .publish(&warm.profile, warm.variant.clone(), (warm.program.clone(), weights.clone()))
            .unwrap();
    }
    catalog
}

/// Check all written and unwritten bytes in the new tails, including speculative results.
fn check_replacements(replacements: &[DeviceArray], sample: &Sample, mask: usize) {
    let mut replacements = replacements.iter();
    for row in 0..2 {
        if mask & (1 << row) != 0 {
            for expected in pair(&sample.expected, row + 1) {
                check_bytes(&replacements.next().unwrap().copy_to_host_bytes().unwrap(), &expected);
            }
        }
    }
    assert!(replacements.next().is_none());
}

/// Match every attention byte across policies, including speculative results. Verify the ordered
/// replacement pairs against the independent page oracle before publishing or discarding them.
fn validate_lane(
    outputs: &mut [Vec<u8>],
    tick: usize,
    lane: usize,
    frame: &Frame,
    arrays: &[DeviceArray],
    attention: &[u8],
) {
    compare_attention("independent", attention, &frame.sample().expected[2]);
    check_replacements(arrays, frame.sample(), frame.mask());
    let previous = &mut outputs[tick * LANES.len() + lane];
    if previous.is_empty() {
        previous.extend_from_slice(attention);
    } else {
        assert!(previous.as_slice() == attention, "changed result at tick {tick}, lane {lane}");
    }
}

/// Verify the entire published state, including unbound pages and generations.
fn check_pages(pool: &KernelPagePool<DeviceArray, 2>, generations: &[u64; 4], expected: &[Array], lane: usize) {
    for (number, &generation) in generations.iter().enumerate() {
        let (actual, arrays) = pool.page(LANES[lane][number]).unwrap();
        assert_eq!(actual, generation);
        for (array, reference) in arrays.iter().zip(pair(expected, number)) {
            check_bytes(&array.copy_to_host_bytes().unwrap(), &reference);
        }
    }
}

/// Keep snapshots only during validation so that a changed address cannot be a recycled allocation.
fn snapshots(pool: &KernelPagePool<DeviceArray, 2>, lane: usize) -> [Arc<[DeviceArray; 2]>; 4] {
    LANES[lane].map(|page| pool.page(page).unwrap().1)
}

/// Both prefixes and every inactive or rolled back tail must retain their device addresses.
/// Also verify that the old pages survived intact even after publication.
fn check_snapshots(
    pool: &KernelPagePool<DeviceArray, 2>,
    old: &[Arc<[DeviceArray; 2]>; 4],
    frame: &Frame,
    lane: usize,
) {
    let published = snapshots(pool, lane);
    for (number, previous) in old.iter().enumerate() {
        let written = frame.commits() && ((frame.mask() << 1) & (1 << number) != 0);
        for (index, expected) in pair(&frame.sample().inputs, number).iter().enumerate() {
            check_bytes(&previous[index].copy_to_host_bytes().unwrap(), expected);
            let current = address(&published[number][index]);
            if written {
                assert!(old.iter().flat_map(|page| page.iter()).all(|array| address(array) != current));
            } else {
                assert_eq!(address(&previous[index]), current);
            }
        }
    }
}

/// Separate the dense attention output from the ordered KV replacement pairs.
fn results(values: Vec<Value>, warm: &Warm) -> (Vec<DeviceArray>, DeviceArray) {
    let mut arrays = values
        .into_iter()
        .map(|value| {
            let Value::Array(array) = value else { panic!("expected device arrays") };
            array
        })
        .collect::<Vec<_>>();
    assert_eq!(types(&arrays), warm.profile.output_types());
    let attention = arrays.pop().unwrap();
    (arrays, attention)
}

/// Advance only those private tails published by this call.
fn commit(
    update: KernelPageUpdate<'_, DeviceArray, 2>,
    arrays: Vec<DeviceArray>,
    generations: &mut [u64; 4],
    frame: &Frame,
) {
    let mut arrays = arrays.into_iter();
    let replacements = (0..frame.occupancy()).map(|_| [arrays.next().unwrap(), arrays.next().unwrap()]).collect();
    assert!(arrays.next().is_none());
    update.commit(replacements).unwrap();
    for row in 0..2 {
        generations[row + 1] += ((frame.mask() >> row) & 1) as u64;
    }
}

/// Run once with full state readbacks, then repeat without retaining input snapshots. Distinctive
/// readback sizes bracket only the measured trace. The weight uploads remain inside that interval.
fn exercise(programs: &[Warm], frames: &[Frame], transfer: Transfer, validate: bool) -> (Times, Duration) {
    let paged = matches!(programs[0].inputs, Inputs::Paged(_));
    let mut buffers = Buffers::new(&programs[0].inputs, transfer);
    let mut times = Times::default();
    let mut streams: [StreamSink; COHORTS] = std::array::from_fn(|_| StreamSink::default());
    let mut catalog = publish(programs, 0, &frames[0]);
    let program = &programs[0].program;
    let initial = &frames[0].sample().inputs[..2];
    let mut pools = Vec::new();
    let mut generations = [0; 4];
    let pages = if paged {
        let pairs = (0..4).map(|number| program.upload_inputs(&pair(initial, number)).try_into().unwrap()).collect();
        Some(KernelPagePool::new(pairs).unwrap())
    } else {
        pools = program.upload_inputs(initial);
        None
    };
    let marker = (!validate).then(|| program.upload_inputs(&[Array::vector(vec![0u32; 327]).unwrap()]));
    let mark = || {
        if let Some(marker) = &marker {
            assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1308);
        }
    };
    let cohort = frames.len() / COHORTS;
    mark();
    let origin = Instant::now();
    for (index, frame) in frames.iter().enumerate() {
        let start = Instant::now();
        let generation = index / cohort;
        let mask = frame.mask();
        let warm = &programs[if paged { mask - 1 } else { 0 }];
        let request = KernelRequest::new(generation as u64, frame.occupancy())
            .with_changing_membership(frame.changing())
            .with_scratch_limit(warm.variant.scratch_bytes());
        let selected = catalog.select(&warm.profile, request).unwrap();
        let (program, weights) = selected.program();
        let previous = Arc::downgrade(weights);
        let sample = frame.sample();
        let retained = validate.then(|| pools.clone());
        let old = pages.as_ref().filter(|_| validate).map(|pool| snapshots(pool, 0));
        let packing = Instant::now();
        let (uploading, mut inputs) = if let Some(buffers) = &mut buffers {
            let Inputs::Paged(binder) = &warm.inputs else { unreachable!() };
            let packet = buffers.pack(binder, &sample.inputs);
            let uploading = Instant::now();
            let array = program.upload_packet(packet, binder.batch().packed_type());
            if validate {
                let event = array.shards()[0].buffer().unwrap().ready().unwrap();
                times.pending_uploads += usize::from(!event.ready().unwrap());
            }
            (uploading, vec![array])
        } else {
            let packet = warm.inputs.pack(&sample.inputs);
            let uploading = Instant::now();
            let host = packet.as_ref().map_or(&sample.inputs[2..9], std::slice::from_ref);
            (uploading, program.upload_inputs(host))
        };
        let dispatch = Instant::now();
        inputs.push(weights.as_ref().clone());
        let pending = if let Some(pool) = &pages {
            let accesses = accesses(sample, mask, &generations, 0);
            let call = pool.submit(selected, &accesses, inputs, |(program, _), inputs| program.submit(inputs)).unwrap();
            if transfer == Transfer::Readback && !frame.cancelled() {
                let destination = buffers.as_mut().unwrap().output.take().unwrap();
                Pending::Readback(call.then(|values| readback(values, destination)))
            } else {
                Pending::Paged(call)
            }
        } else {
            let mut args = pools.clone();
            args.extend(inputs);
            Pending::Whole(selected.submit(args, |(program, _), inputs| program.submit(inputs)).unwrap())
        };
        let submitted = Instant::now();
        if validate {
            times.pending_calls += usize::from(!pending.is_ready());
        }
        let replacing = index + 1 < frames.len() && (index + 1).is_multiple_of(cohort);
        if replacing {
            catalog.replace(publish(programs, generation + 1, &frames[index + 1])).unwrap();
            assert!(previous.upgrade().is_some());
            assert!(catalog.select(&warm.profile, request).is_err());
        }
        let completed = pending.finish(generation as u64, frame.cancelled());
        let ready = Instant::now();
        if replacing {
            assert!(previous.upgrade().is_none());
        }
        if let Some(Completed { values, update, attention }) = completed {
            let (next, result) = results(values, warm);
            let attention = attention.unwrap_or_else(|| result.copy_to_host_bytes().unwrap());
            if validate {
                compare_attention("pages", &attention, &sample.expected[2]);
                if paged {
                    check_replacements(&next, sample, mask);
                } else {
                    traffic::check_pools(&next, sample);
                }
            }
            if frame.commits() {
                if let Some(update) = update {
                    commit(update, next, &mut generations, frame);
                } else {
                    pools = next;
                }
                frame.deliver(&mut streams[generation], &attention);
            }
            if transfer == Transfer::Readback {
                let buffers = buffers.as_mut().unwrap();
                assert_eq!(Some(attention.as_ptr() as usize), buffers.output_address);
                assert!(buffers.output.replace(attention).is_none());
            }
        }
        let delivered = Instant::now();
        times.pack.push((uploading - packing).as_nanos());
        times.upload.push((dispatch - uploading).as_nanos());
        times.dispatch.push((submitted - dispatch).as_nanos());
        times.wait.push((ready - submitted).as_nanos());
        times.commit.push((delivered - ready).as_nanos());
        times.step.push((delivered - start).as_nanos());
        if validate {
            let published = if frame.commits() { &sample.expected } else { &sample.inputs };
            if let Some(pool) = &pages {
                check_snapshots(pool, &old.unwrap(), frame, 0);
                check_pages(pool, &generations, published, 0);
            } else {
                for (index, before) in retained.unwrap().iter().enumerate() {
                    check_bytes(&before.copy_to_host_bytes().unwrap(), &sample.inputs[index]);
                    check_bytes(&pools[index].copy_to_host_bytes().unwrap(), &published[index]);
                }
            }
        }
    }
    let mut consumption = Consumption::default();
    for (generation, sink) in streams.iter().enumerate() {
        consumption.consume(sink, catalog.generation() as usize - generation);
    }
    let elapsed = origin.elapsed();
    mark();
    if let Some(buffers) = buffers {
        assert_eq!(buffers.upload_addresses.len(), 2);
        assert_eq!(buffers.output.is_some(), transfer == Transfer::Readback);
    }
    let last = frames.last().unwrap().sample();
    if let Some(pool) = &pages {
        check_pages(pool, &generations, &last.expected, 0);
    } else {
        traffic::check_pools(&pools, last);
    }
    (times, elapsed)
}

/// Preserve all samples in trace order so the profiler can match each device interval to its call.
fn benchmark(
    runner: &DeviceRunner,
    mode: Mode,
    transfer: Transfer,
    reverse: bool,
    frames: &[Frame],
    programs: &[Warm],
) -> Json {
    let (checks, _) = exercise(programs, frames, transfer, true);
    let (times, elapsed) = exercise(programs, frames, transfer, false);
    let name = if transfer == Transfer::Blocking { format!("{mode:?}") } else { format!("{transfer:?}") };
    json!({
        "backend": format!("{:?}", runner.backend),
        "mode": name,
        "validation_pending_uploads": checks.pending_uploads,
        "validation_pending_calls": checks.pending_calls,
        "reverse": reverse,
        "masks": frames.iter().map(Frame::mask).collect::<Vec<_>>(),
        "startup_ns": programs.iter().map(|warm| warm.variant.startup()).sum::<Duration>().as_nanos(),
        "scratch_bytes": programs.iter().map(|warm| warm.variant.scratch_bytes()).collect::<Vec<_>>(),
        "elapsed_ns": elapsed.as_nanos(),
        "pack_ns": times.pack,
        "upload_ns": times.upload,
        "dispatch_ns": times.dispatch,
        "wait_ns": times.wait,
        "commit_ns": times.commit,
        "step_ns": times.step,
    })
}

/// One bounded host dispatch and readback policy for an entire trace.
#[derive(Clone, Copy)]
struct Dispatch {
    /// Maximum number of outstanding requests and reusable host packets.
    depth: usize,

    /// Zero runs the submission callback on the caller.
    workers: usize,

    /// Request a raw readback when the result already has the exact host layout.
    direct: bool,

    /// Select reusable worker bookkeeping and checked field bindings.
    prepared: bool,

    /// Select how the device program consumes input fields and returns attention.
    path: Path,

    /// Enable detailed per-request attribution for the fixed-depth comparison.
    phase2: bool,
}

impl Dispatch {
    fn new(depth: usize, workers: usize, direct: bool) -> Self {
        Self { depth, workers, direct, prepared: false, path: Path::Dense, phase2: false }
    }

    fn name(self) -> &'static str {
        match self.path {
            Path::Dense if self.prepared => "prepared",
            Path::Dense => "dense",
            Path::Unpacked => "unpacked",
            Path::Rows => "rows",
            Path::Grouped => "grouped",
        }
    }
}

/// One writer per accepted key. The caller reads the timestamps only after every callback has drained.
struct Worker {
    thread: u32,
    start: u128,
    upload: u128,
    uploaded: u128,
    launched: u128,
    copy: u128,
}

/// Resources borrowed by the scoped submission callbacks.
struct Resources {
    pages: KernelPagePool<DeviceArray, 2>,
    destinations: Mutex<Vec<Vec<u8>>>,
    workers: Vec<OnceLock<Worker>>,
}

/// CUPTI records Linux thread IDs. Elsewhere leave the correlation unknown.
fn worker_thread() -> u32 {
    thread_local! {
        static ID: u32 = std::fs::read_link("/proc/thread-self")
            .ok()
            .and_then(|path| path.file_name()?.to_str()?.parse().ok())
            .unwrap_or_default();
    }
    ID.with(|id| *id)
}

/// The workers and the single group submission share the same initial state and physical aliasing.
fn shared_pool(program: &Program, traces: &[Vec<Frame>; LANES.len()]) -> KernelPagePool<DeviceArray, 2> {
    let mut pairs = Vec::new();
    for (lane, numbers) in LANES.iter().enumerate() {
        for (logical, &physical) in numbers.iter().enumerate() {
            if lane != 0 && matches!(logical, 0 | 3) {
                continue;
            }
            assert_eq!(physical, pairs.len());
            let initial = pair(&traces[lane][0].sample().inputs, logical);
            pairs.push(program.upload_inputs(&initial).try_into().unwrap());
        }
    }
    KernelPagePool::new(pairs).unwrap()
}

/// Bind one shared pool and one set of readback destinations for the full lifetime of the workers.
fn independent_trial(
    programs: &[Warm],
    traces: &[Vec<Frame>; LANES.len()],
    dispatch: Dispatch,
    reference: Option<&mut [Vec<u8>]>,
) -> (Streams, Json) {
    let slots = if dispatch.path == Path::Rows { 2 } else { 1 };
    let resources = Resources {
        pages: shared_pool(&programs[0].program, traces),
        destinations: Mutex::new(vec![vec![0u8; 2 * ROW_BYTES / slots]; dispatch.depth * slots]),
        workers: (0..traces[0].len() * LANES.len()).map(|_| OnceLock::new()).collect(),
    };
    thread::scope(|scope| run_independent(scope, programs, traces, &resources, dispatch, reference))
}

/// Each tick is a barrier between dependent steps. Within the tick any lane may complete first.
/// Only validation retains snapshots and reads back intermediate state. Record the first policy's attention
/// bytes in request order so all other policies must reproduce even rejected results exactly.
fn run_independent<'t>(
    scope: &'t thread::Scope<'t, '_>,
    programs: &'t [Warm],
    traces: &[Vec<Frame>; LANES.len()],
    resources: &'t Resources,
    dispatch: Dispatch,
    mut reference: Option<&mut [Vec<u8>]>,
) -> (Streams, Json) {
    let Dispatch { depth, workers, direct, prepared, path, phase2 } = dispatch;
    let Resources { pages, destinations, workers: callbacks } = resources;
    let validate = reference.is_some();
    let program = &programs[0].program;
    let mut catalog = Arc::new(publish(programs, 0, &traces[0][0]));
    let mut generations = [[0; 4]; LANES.len()];
    let mut streams = Streams::default();
    let Inputs::Paged(binder) = &programs[0].inputs else { unreachable!() };
    let mut assembly = vec![0u8; if path == Path::Rows { 2 * ROW_BYTES } else { 0 }];
    let buffers = destinations.lock().unwrap().len();
    let start = Instant::now();
    let mut pipeline = if prepared {
        KernelPipeline::prepared(binder.batch(), depth).unwrap()
    } else {
        KernelPipeline::new(binder.batch(), depth).unwrap()
    };
    let dispatcher = pipeline.dispatcher(scope, workers).unwrap();
    let startup = start.elapsed();
    let marker = (!validate).then(|| program.upload_inputs(&[Array::vector(vec![0u32; 331]).unwrap()]));
    let mark = || {
        if let Some(marker) = &marker {
            assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1324);
        }
    };
    let cohort = traces[0].len() / COHORTS;
    let masks = traces[0].iter().flat_map(|frame| [frame.mask(); LANES.len()]).collect::<Vec<_>>();
    let mut arrival = vec![0; masks.len()];
    let mut submit = vec![0; masks.len()];
    let mut pack = vec![0; masks.len()];
    let mut handoff = vec![0; masks.len()];
    let mut queued = vec![0; masks.len()];
    let mut occupancy = vec![0; masks.len()];
    let mut wait = vec![0; masks.len()];
    let mut wake = vec![0; masks.len()];
    let mut publish_times = vec![0; masks.len()];
    let mut finish = vec![0; masks.len()];
    let mut retries = 0usize;
    let mut slot_retries = 0usize;
    let mut peak = 0;
    let mut raw_copies = 0usize;
    let marker_start = Instant::now();
    mark();
    let origin = Instant::now();
    for (tick, first) in traces[0].iter().enumerate() {
        let base = tick * LANES.len();
        let arrived = Instant::now();
        arrival[base..base + LANES.len()].fill((arrived - origin).as_nanos());
        let old = validate.then(|| std::array::from_fn::<_, { LANES.len() }, _>(|lane| snapshots(pages, lane)));
        let generation = tick / cohort;
        let replacing = tick + 1 < traces[0].len() && (tick + 1).is_multiple_of(cohort);
        let mut previous = None;
        let mask = first.mask();
        let warm = &programs[mask - 1];
        let Inputs::Paged(binder) = &warm.inputs else { unreachable!() };
        let request = KernelRequest::new(generation as u64, first.occupancy())
            .with_changing_membership(first.changing())
            .with_scratch_limit(warm.variant.scratch_bytes());
        let mut next = 0;
        let mut completed = 0;
        let mut fields = None;
        while completed < LANES.len() {
            if next < LANES.len() {
                let frame = &traces[next][tick];
                let sample = frame.sample();
                let inputs = &sample.inputs;
                let start = origin.elapsed().as_nanos();
                // The selection can run after a policy update. Capture the generation that admitted the request.
                let owner = catalog.clone();
                let profile = &warm.profile;
                let batch = binder.batch();
                let bindings = accesses(sample, mask, &generations[next], next);
                let cancelled = frame.cancelled();
                let stamp = &callbacks[base + next];
                let enqueue = move |packet| {
                    let worker = origin.elapsed().as_nanos();
                    let selected = owner.select(profile, request).unwrap();
                    let (program, weights) = selected.program();
                    // PJRT allocates the destination and enqueues the upload in the same API call.
                    let upload = origin.elapsed().as_nanos();
                    let packet = if prepared {
                        upload_prepared(weights, packet, batch)
                    } else {
                        program.upload_packet(packet, batch.packed_type())
                    };
                    let uploaded = origin.elapsed().as_nanos();
                    let arguments = [packet, weights.as_ref().clone()];
                    let launch = |(program, _): &Owner, inputs| program.submit(inputs);
                    let call = if prepared {
                        pages.submit_with_inputs(selected, &bindings, arguments, launch)
                    } else {
                        pages.submit(selected, &bindings, Vec::from(arguments), launch)
                    }
                    .unwrap();
                    let launched = origin.elapsed().as_nanos();
                    assert_eq!(call.generation(), generation as u64);
                    let mut call = call.then(|values| {
                        if cancelled || path == Path::Rows {
                            Execution::ready(Ok((values, [None, None], false)))
                        } else {
                            let destination = destinations.lock().unwrap().pop().unwrap();
                            readback_with_layout(values, destination, direct)
                                .and_then(|(values, copy, raw)| Ok((values, [Some(copy), None], raw)))
                        }
                    });
                    if path == Path::Rows && !cancelled {
                        let count = path.results(mask);
                        for row in 0..count {
                            call = call.then(|(values, mut copies, raw)| {
                                let destination = destinations.lock().unwrap().pop().unwrap();
                                readback_row(&values[values.len() - count + row], destination).and_then(|copy| {
                                    copies[row] = Some(copy);
                                    Ok((values, copies, raw))
                                })
                            });
                        }
                    }
                    if phase2 {
                        let copy = origin.elapsed().as_nanos();
                        let stamp_value =
                            Worker { thread: worker_thread(), start: worker, upload, uploaded, launched, copy };
                        assert!(stamp.set(stamp_value).is_ok());
                    }
                    Ok(call)
                };
                let accepted = if phase2 {
                    pack[base + next] = origin.elapsed().as_nanos();
                    let packet = if prepared {
                        let fields = fields.get_or_insert_with(|| {
                            binder.prepare_inputs(&inputs[2], &inputs[3], &inputs[6], &inputs[8]).unwrap()
                        });
                        pipeline.try_prepare(next, fields).unwrap()
                    } else {
                        pipeline.try_pack(batch, next, &[&inputs[2], &inputs[3], &inputs[6], &inputs[8]]).unwrap()
                    };
                    if let Some(packet) = packet {
                        handoff[base + next] = origin.elapsed().as_nanos();
                        packet.try_dispatch(&dispatcher, enqueue).unwrap()
                    } else {
                        false
                    }
                } else {
                    binder
                        .try_dispatch(
                            &mut pipeline,
                            &dispatcher,
                            next,
                            &inputs[2],
                            &inputs[3],
                            &inputs[6],
                            &inputs[8],
                            enqueue,
                        )
                        .unwrap()
                };
                if accepted {
                    fields = None;
                    submit[base + next] = start;
                    queued[base + next] = origin.elapsed().as_nanos();
                    occupancy[base + next] = pipeline.len();
                    peak = peak.max(pipeline.len());
                    next += 1;
                    if next == LANES.len() && replacing {
                        previous = Some(Arc::downgrade(&catalog.select(profile, request).unwrap().program().1));
                        catalog = Arc::new(publish(programs, generation + 1, &traces[0][tick + 1]));
                        assert!(previous.as_ref().unwrap().upgrade().is_some());
                        assert!(catalog.select(&warm.profile, request).is_err());
                    }
                    continue;
                }
                retries += 1;
                slot_retries += usize::from(pipeline.len() < depth);
                if pipeline.is_empty() {
                    // The transport callback can run after the last completion releases its submission.
                    assert!(arrived.elapsed() < Duration::from_secs(5), "upload packets still retained");
                    std::thread::yield_now();
                    continue;
                }
            }

            // All four cancellations occur on the same tick. Drain them by key without any readback.
            let waiting = origin.elapsed().as_nanos();
            let lane = if first.cancelled() {
                pipeline.cancel(&completed).unwrap().unwrap();
                wake[base + completed] = origin.elapsed().as_nanos();
                publish_times[base + completed] = wake[base + completed];
                completed
            } else {
                let (lane, result) = pipeline.complete().unwrap();
                wake[base + lane] = origin.elapsed().as_nanos();
                let ((values, mut copies, raw), update) = result.unwrap();
                raw_copies += usize::from(raw);
                let attention = if path == Path::Rows {
                    let mut copies = copies.into_iter().flatten();
                    for (row, bytes) in assembly.as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
                        if mask & (1 << row) != 0 {
                            let buffer = copies.next().unwrap().into_buffer().unwrap();
                            bytes.copy_from_slice(&buffer);
                            destinations.lock().unwrap().push(buffer);
                        } else {
                            bytes.fill(0);
                        }
                    }
                    assert!(copies.next().is_none());
                    Cow::Borrowed(assembly.as_slice())
                } else {
                    Cow::Owned(copies[0].take().unwrap().into_buffer().unwrap())
                };
                let (mut arrays, _) = results(values, warm);
                let frame = &traces[lane][tick];
                arrays.truncate(2 * frame.occupancy());
                if let Some(outputs) = reference.as_deref_mut() {
                    validate_lane(outputs, tick, lane, frame, &arrays, &attention);
                }
                if frame.commits() {
                    commit(update, arrays, &mut generations[lane], frame);
                    publish_times[base + lane] = origin.elapsed().as_nanos();
                    frame.deliver(&mut streams[lane][generation], &attention);
                } else {
                    drop(update);
                    publish_times[base + lane] = origin.elapsed().as_nanos();
                }
                if let Cow::Owned(buffer) = attention {
                    destinations.lock().unwrap().push(buffer);
                }
                lane
            };
            wait[base + lane] = waiting;
            finish[base + lane] = origin.elapsed().as_nanos();
            completed += 1;
        }
        assert!(pipeline.is_empty());
        assert_eq!(destinations.lock().unwrap().len(), buffers);
        if let Some(previous) = previous {
            assert!(previous.upgrade().is_none());
        }
        if let Some(old) = old {
            for (lane, snapshots) in old.iter().enumerate() {
                let frame = &traces[lane][tick];
                let sample = frame.sample();
                let published = if frame.commits() { &sample.expected } else { &sample.inputs };
                check_snapshots(pages, snapshots, frame, lane);
                check_pages(pages, &generations[lane], published, lane);
            }
        }
    }
    let mut consumption = Consumption::default();
    for lane in &streams {
        for (generation, sink) in lane.iter().enumerate() {
            consumption.consume(sink, catalog.generation() as usize - generation);
        }
    }
    let elapsed = origin.elapsed();
    mark();
    let marker_end = marker_start.elapsed();
    assert_eq!(peak, depth);
    for (lane, trace) in traces.iter().enumerate() {
        check_pages(pages, &generations[lane], &trace.last().unwrap().sample().expected, lane);
    }
    let mut result = json!({
        "workload": "Pages",
        "workers": workers,
        "direct": direct,
        "raw_copies": raw_copies,
        "startup_ns": startup.as_nanos(),
        "depth": depth,
        "peak": peak,
        "retries": retries,
        "elapsed_ns": elapsed.as_nanos(),
        "arrival_ns": arrival,
        "submit_ns": submit,
        "queued_ns": queued,
        "finish_ns": finish,
        "masks": masks,
    });
    if phase2 {
        let pre = (origin - marker_start).as_nanos();
        let stamps =
            |field: fn(&Worker) -> u128| callbacks.iter().map(|stamp| field(stamp.get().unwrap())).collect::<Vec<_>>();
        let packet_bytes = binder.batch().packed_type().dense_size_in_bytes().unwrap();
        let details = json!({
            "phase2": true,
            "path": dispatch.name(),
            "marker_ns": [0, pre, pre + elapsed.as_nanos(), marker_end.as_nanos()],
            "host_bytes": depth * (packet_bytes + 2 * ROW_BYTES) + assembly.len(),
            "program_ns": programs.iter().map(|warm| warm.variant.startup()).sum::<Duration>().as_nanos(),
            "scratch_bytes": programs.iter().map(|warm| warm.program.scratch_bytes()).max().unwrap(),
            "slot_retries": slot_retries,
            "occupancy": occupancy,
            "pack_ns": pack,
            "handoff_ns": handoff,
            "worker_tid": stamps(|stamp| u128::from(stamp.thread)),
            "worker_ns": stamps(|stamp| stamp.start),
            "upload_ns": stamps(|stamp| stamp.upload),
            "uploaded_ns": stamps(|stamp| stamp.uploaded),
            "launched_ns": stamps(|stamp| stamp.launched),
            "submission_ns": stamps(|stamp| stamp.launched - stamp.uploaded),
            "submissions": callbacks.len(),
            "copy_ns": stamps(|stamp| stamp.copy),
            "wait_ns": wait,
            "wake_ns": wake,
            "publish_ns": publish_times,
        });
        let Json::Object(details) = details else { unreachable!() };
        result.as_object_mut().unwrap().extend(details);
    }
    (streams, result)
}

/// Submit all four arrived requests together. The joint completion covers the dependent copy. Each
/// successful lane still owns its own page update, which can be discarded independently of the others.
fn request_trial(
    programs: &[Warm],
    traces: &[Vec<Frame>; LANES.len()],
    mut reference: Option<&mut [Vec<u8>]>,
) -> (Streams, Json) {
    let validate = reference.is_some();
    let program = &programs[0].program;
    let pages = shared_pool(program, traces);
    let mut catalog = publish(programs, 0, &traces[0][0]);
    let mut generations = [[0; 4]; LANES.len()];
    let mut streams = Streams::default();
    let start = Instant::now();
    let Inputs::Paged(binder) = &programs[0].inputs else { unreachable!() };
    let group = binder.group::<{ LANES.len() }>(page_program::FIELD_ALIGNMENT).unwrap();
    let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
    let mut destination = vec![0u8; LANES.len() * 2 * ROW_BYTES];
    let startup = start.elapsed();
    let marker = (!validate).then(|| program.upload_inputs(&[Array::vector(vec![0u32; 331]).unwrap()]));
    let mark = || {
        if let Some(marker) = &marker {
            assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1324);
        }
    };
    let cohort = traces[0].len() / COHORTS;
    let masks = traces[0].iter().flat_map(|frame| [frame.mask(); LANES.len()]).collect::<Vec<_>>();
    let mut arrival = vec![0; masks.len()];
    let mut submit = vec![0; masks.len()];
    let mut queued = vec![0; masks.len()];
    let mut finish = vec![0; masks.len()];
    let mut submission = Vec::with_capacity(traces[0].len());
    let mut retries = 0;
    mark();
    let origin = Instant::now();
    for (tick, first) in traces[0].iter().enumerate() {
        let base = tick * LANES.len();
        let indices = base..base + LANES.len();
        let arrived = Instant::now();
        arrival[indices.clone()].fill((arrived - origin).as_nanos());
        let frames = traces.each_ref().map(|trace| &trace[tick]);
        let mask = first.mask();
        let generation = tick / cohort;
        let warm = &programs[mask - 1];
        let Inputs::Paged(binder) = &warm.inputs else { unreachable!() };
        let old = validate.then(|| std::array::from_fn::<_, { LANES.len() }, _>(|lane| snapshots(&pages, lane)));
        submit[indices.clone()].fill(origin.elapsed().as_nanos());
        let fields = frames.map(|frame| {
            assert_eq!(frame.mask(), mask);
            assert_eq!(frame.cancelled(), first.cancelled());
            let inputs = &frame.sample().inputs;
            binder.prepare_inputs(&inputs[2], &inputs[3], &inputs[6], &inputs[8]).unwrap()
        });
        let bindings = std::array::from_fn::<_, { LANES.len() }, _>(|lane| {
            accesses(frames[lane].sample(), mask, &generations[lane], lane)
        });
        let request = KernelRequest::new(generation as u64, first.occupancy() * LANES.len())
            .with_changing_membership(first.changing())
            .with_scratch_limit(warm.variant.scratch_bytes());
        let selected = catalog.select(&warm.profile, request).unwrap();
        let packet = loop {
            if let Some(bytes) = group.try_pack(&mut buffers, &fields).unwrap() {
                break bytes;
            }
            retries += 1;
            assert!(arrived.elapsed() < Duration::from_secs(5), "upload packet still retained");
            thread::yield_now();
        };
        let (program, weights) = selected.program();
        let packet = program.upload_packet(packet, group.batch().packed_type());
        let arguments = [packet, weights.as_ref().clone()];
        let start = Instant::now();
        let call = pages
            .submit_group(selected, bindings.each_ref().map(Vec::as_slice), arguments, |(program, _), inputs| {
                program.submit(inputs)
            })
            .unwrap();
        submission.push(start.elapsed().as_nanos());
        assert_eq!(call.generation(), generation as u64);
        let call = call.then(|values| {
            if first.cancelled() {
                Execution::ready(Ok((values, None)))
            } else {
                readback_rows(values, std::mem::take(&mut destination), LANES.len() * 2)
                    .and_then(|(arrays, readback)| Ok((arrays, Some(readback))))
            }
        });
        queued[indices.clone()].fill(origin.elapsed().as_nanos());
        let replacing = tick + 1 < traces[0].len() && (tick + 1).is_multiple_of(cohort);
        let previous = replacing.then(|| {
            let old = Arc::downgrade(&catalog.select(&warm.profile, request).unwrap().program().1);
            catalog = publish(programs, generation + 1, &traces[0][tick + 1]);
            assert!(old.upgrade().is_some());
            assert!(catalog.select(&warm.profile, request).is_err());
            old
        });
        if first.cancelled() {
            call.discard().unwrap();
            finish[indices].fill(origin.elapsed().as_nanos());
        } else {
            let ((values, copy), updates) = call.await_group().unwrap();
            destination = copy.unwrap().into_buffer().unwrap();
            let (arrays, _) = results(values, warm);
            let mut arrays = arrays.into_iter();
            for (lane, update) in updates.into_iter().enumerate() {
                let frame = frames[lane];
                let replacements = arrays.by_ref().take(2 * frame.occupancy()).collect::<Vec<_>>();
                let start = lane * 2 * ROW_BYTES;
                let attention = &destination[start..start + 2 * ROW_BYTES];
                if let Some(outputs) = reference.as_deref_mut() {
                    validate_lane(outputs, tick, lane, frame, &replacements, attention);
                }
                if frame.commits() {
                    commit(update, replacements, &mut generations[lane], frame);
                    frame.deliver(&mut streams[lane][generation], attention);
                } else {
                    drop(update);
                }
                finish[base + lane] = origin.elapsed().as_nanos();
            }
            assert!(arrays.next().is_none());
        }
        if let Some(previous) = previous {
            assert!(previous.upgrade().is_none());
        }
        if let Some(old) = old {
            for (lane, snapshots) in old.iter().enumerate() {
                let frame = frames[lane];
                let sample = frame.sample();
                let published = if frame.commits() { &sample.expected } else { &sample.inputs };
                check_snapshots(&pages, snapshots, frame, lane);
                check_pages(&pages, &generations[lane], published, lane);
            }
        }
    }
    let mut consumption = Consumption::default();
    for lane in &streams {
        for (generation, sink) in lane.iter().enumerate() {
            consumption.consume(sink, catalog.generation() as usize - generation);
        }
    }
    let elapsed = origin.elapsed();
    mark();
    for (lane, trace) in traces.iter().enumerate() {
        check_pages(&pages, &generations[lane], &trace.last().unwrap().sample().expected, lane);
    }
    let result = json!({
        "elapsed_ns": elapsed.as_nanos(),
        "arrival_ns": arrival,
        "submit_ns": submit,
        "queued_ns": queued,
        "finish_ns": finish,
        "masks": masks,
        "retries": retries,
        "submission_ns": submission,
        "submissions": submission.len(),
        "startup_ns": startup.as_nanos(),
        "host_bytes": group.batch().packed_type().dense_size_in_bytes().unwrap() + destination.len(),
        "program_ns": programs.iter().map(|warm| warm.variant.startup()).sum::<Duration>().as_nanos(),
        "scratch_bytes": programs.iter().map(|warm| warm.program.scratch_bytes()).max().unwrap(),
    });
    (streams, result)
}

/// Compare the same held-out arrivals and device work in either order. The first validation pass fixes
/// the exact returned bytes, including the proposals the caller rejects without publishing.
pub(super) fn submission(runner: &DeviceRunner, reverse: bool) {
    let traces = std::array::from_fn(|lane| traffic::trace_with_offset(lane + 2 * LANES.len()));
    let sample = traces[0][1].sample();
    let dense = (1..=3).map(|mask| warm(runner, Mode::Paged, mask, sample)).collect::<Vec<_>>();
    let groups = (1..=3).map(|mask| warm_requests(runner, mask, sample)).collect::<Vec<_>>();
    let mut policies = ["inline", "workers", "group"];
    if reverse {
        policies.reverse();
    }
    let mut reference = vec![Vec::new(); traces[0].len() * LANES.len()];
    for policy in policies {
        let trial = |outputs| {
            if policy == "group" {
                request_trial(&groups, &traces, outputs)
            } else {
                let workers = if policy == "workers" { LANES.len() } else { 0 };
                let dispatch = Dispatch { phase2: true, ..Dispatch::new(LANES.len(), workers, false) };
                independent_trial(&dense, &traces, dispatch, outputs)
            }
        };
        let (expected, _) = trial(Some(&mut reference));
        let (streams, mut result) = trial(None);
        assert!(streams == expected);
        result["backend"] = json!(format!("{:?}", runner.backend));
        result["reverse"] = json!(reverse);
        result["policy"] = json!(policy);
        eprintln!("\nsubmission {result}");
    }
}

/// Compile and warm each mask once, then compare queue depths or host dispatch policies.
pub(super) fn independent(runner: &DeviceRunner, reverse: bool, short: bool) {
    let traces = std::array::from_fn(traffic::trace_with_offset);
    let programs = (1..=3).map(|mask| warm(runner, Mode::Paged, mask, traces[0][1].sample())).collect::<Vec<_>>();
    let mut reference = vec![Vec::new(); traces[0].len() * LANES.len()];
    let mut policies = if short {
        vec![
            Dispatch::new(4, 0, false),
            Dispatch::new(4, 4, false),
            Dispatch::new(4, 0, true),
            Dispatch::new(4, 4, true),
        ]
    } else {
        vec![Dispatch::new(1, 0, false), Dispatch::new(4, 0, false)]
    };
    if reverse {
        policies.reverse();
    }
    for policy in policies {
        let (expected, _) = independent_trial(&programs, &traces, policy, Some(&mut reference));
        let (streams, mut result) = independent_trial(&programs, &traces, policy, None);
        assert!(streams == expected);
        result["short"] = json!(short);
        result["backend"] = json!(format!("{:?}", runner.backend));
        result["reverse"] = json!(reverse);
        eprintln!("overlap {result}");
    }
}

/// Keep all inputs resident to isolate unpacking and output assembly from the number of PJRT copies.
/// Hold every result through the timing window, then check the replacement pairs and each attention byte.
fn resident_control(
    runner: &DeviceRunner,
    reverse: bool,
    warm: &Warm,
    path: Path,
    sample: &Sample,
    reference: &mut Vec<u8>,
) {
    let program = &warm.program;
    let inputs = program.upload_inputs(&host_inputs(&warm.inputs, 3, sample, path));
    let marker = program.upload_inputs(&[Array::vector(vec![0u32; 333]).unwrap()]);
    let mark = || assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1332);
    let mut outputs = Vec::with_capacity(32);
    let mut times = Vec::with_capacity(32);
    let marker_start = Instant::now();
    mark();
    let origin = Instant::now();
    for _ in 0..32 {
        let (arrays, elapsed) = program.invoke(&inputs);
        times.push(elapsed.as_nanos());
        outputs.push(arrays);
    }
    let elapsed = origin.elapsed();
    mark();
    let marker_end = marker_start.elapsed();
    let pre = (origin - marker_start).as_nanos();
    for arrays in &outputs {
        check_replacements(&arrays[..4], sample, 3);
        let attention = attention_bytes(arrays, path, 3);
        if reference.is_empty() {
            compare_attention("resident", &attention, &sample.expected[2]);
            reference.extend_from_slice(&attention);
        } else {
            assert!(*reference == attention, "resident {path:?} attention changed");
        }
    }
    let result = json!({
        "backend": format!("{:?}", runner.backend),
        "reverse": reverse,
        "path": format!("{path:?}").to_lowercase(),
        "mask": 3,
        "marker_ns": [0, pre, pre + elapsed.as_nanos(), marker_end.as_nanos()],
        "step_ns": times,
        "elapsed_ns": elapsed.as_nanos(),
        "startup_ns": warm.variant.startup().as_nanos(),
        "scratch_bytes": warm.variant.scratch_bytes(),
    });
    eprintln!("\noverlap_control {result}");
}

/// Compare policies on fresh token values held out of the original dispatch measurements. The arrival
/// schedule is unchanged. Only a single key's already active pair of rows may share an explicit launch.
pub(super) fn phase2(runner: &DeviceRunner, reverse: bool) {
    let traces = std::array::from_fn(|lane| traffic::trace_with_offset(lane + LANES.len()));
    let sample = traces[0][1].sample();
    let compile = |path| (1..=3).map(|mask| warm_path(runner, Mode::Paged, mask, sample, path)).collect::<Vec<_>>();
    let dense = compile(Path::Dense);
    let rows = compile(Path::Rows);
    let grouped = compile(Path::Grouped);
    let unpacked = warm_path(runner, Mode::Paged, 3, sample, Path::Unpacked);
    let prepared = Dispatch { prepared: true, ..Dispatch::new(4, 4, false) };
    let mut policies = [
        Dispatch::new(4, 0, false),
        Dispatch::new(4, 4, false),
        Dispatch::new(4, 0, true),
        Dispatch::new(4, 4, true),
        prepared,
        Dispatch { direct: true, ..prepared },
        Dispatch { path: Path::Rows, ..prepared },
        Dispatch { path: Path::Grouped, ..prepared },
    ];
    let mut controls =
        [(Path::Dense, &dense[2]), (Path::Unpacked, &unpacked), (Path::Rows, &rows[2]), (Path::Grouped, &grouped[2])];
    if reverse {
        policies.reverse();
        controls.reverse();
    }
    let mut reference = vec![Vec::new(); traces[0].len() * LANES.len()];
    for mut policy in policies {
        policy.phase2 = true;
        let programs = match policy.path {
            Path::Dense => &dense,
            Path::Unpacked => unreachable!(),
            Path::Rows => &rows,
            Path::Grouped => &grouped,
        };
        let (expected, _) = independent_trial(programs, &traces, policy, Some(&mut reference));
        let (streams, mut result) = independent_trial(programs, &traces, policy, None);
        assert!(streams == expected);
        result["short"] = json!(true);
        result["backend"] = json!(format!("{:?}", runner.backend));
        result["reverse"] = json!(reverse);
        eprintln!("\noverlap {result}");
    }
    let mut expected = Vec::new();
    for (path, warm) in controls {
        resident_control(runner, reverse, warm, path, sample, &mut expected);
    }
}

#[test]
fn test_accesses() {
    let frames = traffic::trace();
    let generations = [0, 4, 3, 0];
    assert_eq!(
        accesses(frames[1].sample(), frames[1].mask(), &generations, 0),
        [
            Read { page: 0, generation: 0 },
            Replace { page: 1, generation: 4 },
            Read { page: 0, generation: 0 },
            Replace { page: 2, generation: 3 }
        ],
    );
    assert_eq!(
        accesses(frames[8].sample(), frames[8].mask(), &generations, 0),
        [Read { page: 3, generation: 0 }, Replace { page: 1, generation: 4 }],
    );
}

#[test]
fn test_upload_prepared() {
    test_for_each_platform!(|_plugin, client, _platform| {
        let session = Session::builder().client(client).build().unwrap();
        let r#type = ArrayType::new_static(DataType::U8, [4]);
        let batch = KernelInputBatch::new(vec![r#type.clone()]).unwrap();
        let weights = DeviceArray::from_host_buffer(&session, r#type, None, None, [1, 2, 3, 4]).unwrap();
        let bytes = [0u8, 127, 128, 255];
        let packet = upload_prepared(&weights, Arc::from(bytes), &batch);
        assert_eq!(packet.mesh(), weights.mesh());
        assert_eq!(packet.copy_to_host_bytes().unwrap(), bytes);
        assert_eq!(weights.copy_to_host_bytes().unwrap(), [1, 2, 3, 4]);
    });
}

#[test]
fn test_independent_traces() {
    let traces: [_; LANES.len()] = std::array::from_fn(traffic::trace_with_offset);
    for (lane, frames) in traces.iter().enumerate() {
        let tails = [[1, 2], [4, 5], [6, 7], [8, 9]][lane];
        for (tick, prefix) in [(1, 0), (7, 3)] {
            let frame = &frames[tick];
            assert_eq!(
                accesses(frame.sample(), frame.mask(), &[0, 4, 3, 0], lane),
                [
                    Read { page: prefix, generation: 0 },
                    Replace { page: tails[0], generation: 4 },
                    Read { page: prefix, generation: 0 },
                    Replace { page: tails[1], generation: 3 },
                ],
            );
        }
        for (tick, frame) in frames.iter().enumerate() {
            let first = &traces[0][tick];
            assert_eq!(frame.mask(), first.mask());
            assert_eq!(frame.cancelled(), first.cancelled());
            assert_eq!(frame.commits(), first.commits());
            assert_eq!(frame.sample().inputs[9], first.sample().inputs[9]);
            for other in &traces[..lane] {
                let inputs = &other[tick].sample().inputs;
                assert_ne!(frame.sample().inputs[2].storage_bytes(), inputs[2].storage_bytes());
                assert_ne!(frame.sample().inputs[3].storage_bytes(), inputs[3].storage_bytes());
            }
        }
    }
}

#[test]
fn test_pages_on_cuda() {
    let Ok(direction) = env::var("RYFT_KERNEL_PAGES") else { return };
    let reverse = match direction.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
    };
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    let mut modes = [Mode::Direct, Mode::Batched, Mode::Paged];
    if reverse {
        modes.reverse();
    }
    let frames = traffic::trace();
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            for mode in modes {
                let masks = if mode == Mode::Paged { 1..=3 } else { 3..=3 };
                let programs = masks.map(|mask| warm(runner, mode, mask, frames[1].sample())).collect::<Vec<_>>();
                let result = benchmark(runner, mode, Transfer::Blocking, reverse, &frames, &programs);
                eprintln!("pages {result}");
            }
            launched = true;
        });
    }
    assert!(launched, "enable at least one CUDA 13 kernel adapter");
}

#[test]
fn test_transfers_on_cuda() {
    let Ok(direction) = env::var("RYFT_KERNEL_TRANSFERS") else { return };
    let reverse = match direction.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
    };
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    let mut transfers = [Transfer::Blocking, Transfer::Upload, Transfer::Readback];
    if reverse {
        transfers.reverse();
    }
    let frames = traffic::trace();
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            let programs = (1..=3).map(|mask| warm(runner, Mode::Paged, mask, frames[1].sample())).collect::<Vec<_>>();
            for transfer in transfers {
                let result = benchmark(runner, Mode::Paged, transfer, reverse, &frames, &programs);
                eprintln!("pages {result}");
            }
            launched = true;
        });
    }
    assert!(launched, "enable at least one CUDA 13 kernel adapter");
}
