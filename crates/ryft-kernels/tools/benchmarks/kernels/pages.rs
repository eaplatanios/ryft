//! Isolates input submission and page replacement on the existing two-row traffic trace. Direct and batched execute the
//! same whole-pool kernels. The paged variant binds only active rows and fuses the append with attention, so a change
//! in its latency cannot be attributed to ownership alone.
//!
//! A second comparison uses the same warmed paged executables for all three transfer policies. Each step depends on the
//! previous publication. Overlap is limited to the current call and the two policy replacements. No upload or readback
//! for a future request moves outside the measured interval.

use std::env;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use serde_json::{Value as Json, json};

use ryft::kernels::KernelPageAccess::{Read, Replace};
use ryft::kernels::{
    KernelCatalog, KernelContract, KernelInputBatch, KernelInputBuffers, KernelPageAccess, KernelPagePool,
    KernelPageSubmission, KernelPageUpdate, KernelRequest, KernelSubmission, KernelVariant,
};
use ryft::xla::{Array as DeviceArray, Error, Value};
use ryft::{Array, DataType};

use super::cache::{address, check_bytes};
use super::execution::{Backend, DeviceRunner, Program, run, sample_digest};
use super::page_kernel::{append_and_attend, page};
use super::page_program;
use super::qualification::{Sample, compare_attention};
use super::readback::{BYTE_COUNT, Readback, dense_attention, readback};
use super::traffic::{self, COHORTS, Consumption, Frame, StreamSink, types};

/// One weight allocation per policy generation, shared across the warmed row masks.
type Owner = (Arc<Program>, Arc<DeviceArray>);

/// A successful invocation yields the ordered arrays and, for paged storage, publication rights.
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

    /// Resolve the old policy's call even when a replacement has already been published. Cancellation waits for
    /// completion without reading the attention output or exposing the reserved pages.
    fn finish(self, generation: u64, canceled: bool) -> Option<Completed<'o>> {
        match self {
            Self::Whole(call) => {
                assert_eq!(call.generation(), generation);
                if canceled {
                    call.discard().unwrap();
                    return None;
                }

                Some(Completed { values: call.r#await().unwrap(), update: None, attention: None })
            }
            Self::Paged(call) => {
                assert_eq!(call.generation(), generation);
                if canceled {
                    call.discard().unwrap();
                    return None;
                }

                let (values, update) = call.r#await().unwrap();
                Some(Completed { values, update: Some(update), attention: None })
            }
            Self::Readback(call) => {
                assert!(!canceled);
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

/// Storage allocated once per trial. The transport can retain the two immutable packets independently. One output
/// allocation suffices because the consumer finishes each tick before the next arrival.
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
        let output = (transfer == Transfer::Readback).then(|| vec![0u8; BYTE_COUNT]);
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
    contract: KernelContract,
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

/// Resolve the same physical page table used by the whole-pool call. An active row must have exactly one full prefix
/// and a token in its private tail.
fn accesses(sample: &Sample, mask: usize, generations: &[u64; 4]) -> Vec<KernelPageAccess> {
    let table = sample.inputs()[7].elements::<u32>().unwrap();
    let lengths = sample.inputs()[8].elements::<u32>().unwrap();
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
        accesses.push(Read { page: prefix, generation: generations[prefix] });
        accesses.push(Replace { page: tail, generation: generations[tail] });
    }
    accesses
}

/// Slice only on the host during setup and validation. Each pair has its own device storage.
fn pair(pools: &[Array], number: usize) -> [Array; 2] {
    [page(&pools[0], number), page(&pools[1], number)]
}

/// Binds the selected pages or whole pools in the order used during measured requests.
fn host_inputs(inputs: &Inputs, mask: usize, sample: &Sample) -> Vec<Array> {
    let mut host = Vec::new();
    if matches!(inputs, Inputs::Paged(_)) {
        for access in accesses(sample, mask, &[0; 4]) {
            let (Read { page, .. } | Replace { page, .. }) = access;
            host.extend(pair(sample.inputs(), page));
        }
    } else {
        host.extend_from_slice(&sample.inputs()[..2]);
    }

    if let Some(batch) = inputs.pack(sample.inputs()) {
        host.push(batch);
    } else {
        host.extend_from_slice(&sample.inputs()[2..9]);
    }

    host.push(sample.inputs()[9].clone());
    host
}

/// Run each signature before admitting it, including the second-row-only specialization absent from the trace. Warm
/// both one-row masks on a two-row sample and verify exact masked zeros.
fn warm(runner: &DeviceRunner, mode: Mode, mask: usize, sample: &Sample) -> Warm {
    let start = Instant::now();
    let (program, inputs) = match mode {
        Mode::Direct => (traffic::compile(runner, sample), Inputs::Direct),
        Mode::Batched => {
            let (program, batch) = page_program::batched(runner, sample);
            (program, Inputs::Batched(batch))
        }
        Mode::Paged => {
            let (program, binder) = page_program::paged(runner, mask, sample);
            (program, Inputs::Paged(Box::new(binder)))
        }
    };

    let placed = program.upload_inputs(&host_inputs(&inputs, mask, sample));
    if mode == Mode::Paged {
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
    let (attention, replacements) = outputs.split_last().unwrap();
    let mut expected = sample.expected()[2].clone();

    if mode == Mode::Paged {
        check_replacements(replacements, sample, mask);
        let (rows, remainder) = expected.storage_bytes_mut().as_chunks_mut::<{ BYTE_COUNT / 2 }>();
        assert!(remainder.is_empty() && rows.len() == 2);
        for (row, slice) in rows.iter_mut().enumerate() {
            if mask & (1 << row) == 0 {
                slice.fill(0);
            }
        }
    } else {
        traffic::check_pools(replacements, sample);
    }

    compare_attention("warm", &attention.copy_to_host_bytes().unwrap(), &expected);

    let name = format!("{mode:?} mask {mask}");
    let contract = traffic::attention_contract(name, &placed, &outputs);
    let mut costs: [Duration; 9] = std::array::from_fn(|_| program.invoke(&placed).1);
    costs.sort_unstable();
    let count = mask.count_ones() as usize;
    let occupancy = if mode == Mode::Paged { count..=count } else { 1..=2 };
    let variant = KernelVariant::new(format!("{mode:?}"), occupancy, startup, costs[4], costs[8])
        .unwrap()
        .with_scratch_bytes(program.scratch_bytes())
        .with_changing_membership(true);

    Warm { program: Arc::new(program), inputs, contract, variant }
}

/// Upload the new policy exactly once and publish all its variants together.
fn publish(programs: &[Warm], generation: usize, frame: &Frame) -> KernelCatalog<Owner> {
    let mut catalog = KernelCatalog::new(generation as u64);
    let weights = Arc::new(programs[0].program.upload_inputs(&frame.sample().inputs()[9..]).pop().unwrap());

    for warm in programs {
        catalog
            .publish(&warm.contract, warm.variant.clone(), (warm.program.clone(), weights.clone()))
            .unwrap();
    }
    catalog
}

/// Check all written and unwritten bytes in the new tails, including speculative results.
fn check_replacements(replacements: &[DeviceArray], sample: &Sample, mask: usize) {
    let mut replacements = replacements.iter();

    for row in 0..2 {
        if mask & (1 << row) != 0 {
            for expected in pair(sample.expected(), row + 1) {
                check_bytes(&replacements.next().unwrap().copy_to_host_bytes().unwrap(), &expected);
            }
        }
    }
    assert!(replacements.next().is_none());
}

/// Verify the entire published state, including unbound pages and generations.
fn check_pages(pool: &KernelPagePool<DeviceArray, 2>, generations: &[u64; 4], expected: &[Array]) {
    for (number, &generation) in generations.iter().enumerate() {
        let (actual, arrays) = pool.page(number).unwrap();
        assert_eq!(actual, generation);

        for (array, reference) in arrays.iter().zip(pair(expected, number)) {
            check_bytes(&array.copy_to_host_bytes().unwrap(), &reference);
        }
    }
}

/// Keep snapshots only during validation so that a changed address cannot be a recycled allocation.
fn snapshots(pool: &KernelPagePool<DeviceArray, 2>) -> [Arc<[DeviceArray; 2]>; 4] {
    std::array::from_fn(|page| pool.page(page).unwrap().1)
}

/// Both prefixes and every inactive or rolled back tail must retain their device addresses. Also verify that the old
/// pages survived intact even after publication.
fn check_snapshots(pool: &KernelPagePool<DeviceArray, 2>, old: &[Arc<[DeviceArray; 2]>; 4], frame: &Frame) {
    let published = snapshots(pool);
    for (number, previous) in old.iter().enumerate() {
        let written = frame.commits() && ((frame.mask() << 1) & (1 << number) != 0);
        for (index, expected) in pair(frame.sample().inputs(), number).iter().enumerate() {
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
    assert_eq!(types(&arrays), warm.contract.output_types());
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

/// Run once with full state readbacks, then repeat without retaining input snapshots. Distinctive readback sizes
/// bracket only the measured trace. The weight uploads remain inside that interval.
fn exercise(programs: &[Warm], frames: &[Frame], transfer: Transfer, validate: bool) -> (Times, Duration) {
    let paged = matches!(programs[0].inputs, Inputs::Paged(_));

    // The catalog only replaces the weights. Check the reloaded layouts once for all masks before dispatch.
    let dense = transfer == Transfer::Readback
        && programs.iter().all(|warm| dense_attention(warm.program.last_output_layout()));
    let mut buffers = Buffers::new(&programs[0].inputs, transfer);
    let mut times = Times::default();
    let mut streams: [StreamSink; COHORTS] = std::array::from_fn(|_| StreamSink::default());
    let mut catalog = publish(programs, 0, &frames[0]);

    let program = &programs[0].program;
    let initial = &frames[0].sample().inputs()[..2];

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
        let selected = catalog.select(&warm.contract, request).unwrap();
        let (program, weights) = selected.program();

        let previous = Arc::downgrade(weights);
        let sample = frame.sample();
        let retained = validate.then(|| pools.clone());
        let old = pages.as_ref().filter(|_| validate).map(snapshots);

        let packing = Instant::now();
        let (uploading, mut inputs) = if let Some(buffers) = &mut buffers {
            let Inputs::Paged(binder) = &warm.inputs else { unreachable!() };
            let packet = buffers.pack(binder, sample.inputs());
            let uploading = Instant::now();
            let array = program.upload_packet(packet, binder.batch().packed_type());
            if validate {
                let event = array.shards()[0].buffer().unwrap().ready().unwrap();
                times.pending_uploads += usize::from(!event.ready().unwrap());
            }
            (uploading, vec![array])
        } else {
            let packet = warm.inputs.pack(sample.inputs());
            let uploading = Instant::now();
            let host = packet.as_ref().map_or(&sample.inputs()[2..9], std::slice::from_ref);
            (uploading, program.upload_inputs(host))
        };

        let dispatch = Instant::now();
        inputs.push(weights.as_ref().clone());
        let pending = if let Some(pool) = &pages {
            let accesses = accesses(sample, mask, &generations);
            let call = pool.submit(selected, &accesses, inputs, |(program, _), inputs| program.submit(inputs)).unwrap();

            if transfer == Transfer::Readback && !frame.canceled() {
                let destination = buffers.as_mut().unwrap().output.take().unwrap();
                Pending::Readback(call.then(|values| readback(values, destination, dense)))
            } else {
                Pending::Paged(call)
            }
        } else {
            let mut arguments = pools.clone();
            arguments.extend(inputs);
            Pending::Whole(selected.submit(arguments, |(program, _), inputs| program.submit(inputs)).unwrap())
        };

        let submitted = Instant::now();
        if validate {
            times.pending_calls += usize::from(!pending.is_ready());
        }

        let replacing = index + 1 < frames.len() && (index + 1).is_multiple_of(cohort);
        if replacing {
            catalog.replace(publish(programs, generation + 1, &frames[index + 1])).unwrap();
            assert!(previous.upgrade().is_some());
            assert!(catalog.select(&warm.contract, request).is_err());
        }

        let completed = pending.finish(generation as u64, frame.canceled());

        let ready = Instant::now();
        if replacing {
            assert!(previous.upgrade().is_none());
        }

        if let Some(Completed { values, update, attention }) = completed {
            let (next, result) = results(values, warm);
            let attention = attention.unwrap_or_else(|| result.copy_to_host_bytes().unwrap());
            if validate {
                compare_attention("pages", &attention, &sample.expected()[2]);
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
            let published = if frame.commits() { sample.expected() } else { sample.inputs() };
            if let Some(pool) = &pages {
                check_snapshots(pool, &old.unwrap(), frame);
                check_pages(pool, &generations, published);
            } else {
                for (index, before) in retained.unwrap().iter().enumerate() {
                    check_bytes(&before.copy_to_host_bytes().unwrap(), &sample.inputs()[index]);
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

    consumption.check();
    if let Some(buffers) = buffers {
        assert_eq!(buffers.upload_addresses.len(), 2);
        assert_eq!(buffers.output.is_some(), transfer == Transfer::Readback);
    }

    let last = frames.last().unwrap().sample();
    if let Some(pool) = &pages {
        check_pages(pool, &generations, last.expected());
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
        "backend": format!("{:?}", runner.backend()),
        "mode": name,
        "validation_pending_uploads": checks.pending_uploads,
        "validation_pending_calls": checks.pending_calls,
        "samples_sha256": sample_digest(frames.iter().map(Frame::sample)),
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

/// Runs each requested adapter against the same two-row trace, in the order selected by the host runner.
fn run_trace(switch: &str, trial: impl Fn(&DeviceRunner, bool, &[Frame])) {
    let direction = env::var(switch).expect("missing page measurement order");
    let reverse = match direction.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
    };

    let frames = traffic::trace();
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            trial(runner, reverse, &frames);
            launched = true;
        });
    }
    assert!(launched, "enable at least one CUDA 13 kernel adapter");
}

#[test]
fn test_pages_on_cuda() {
    run_trace("RYFT_KERNEL_PAGES", |runner, reverse, frames| {
        let mut modes = [Mode::Direct, Mode::Batched, Mode::Paged];
        if reverse {
            modes.reverse();
        }

        for mode in modes {
            let masks = if mode == Mode::Paged { 1..=3 } else { 3..=3 };
            let programs = masks.map(|mask| warm(runner, mode, mask, frames[1].sample())).collect::<Vec<_>>();
            let result = benchmark(runner, mode, Transfer::Blocking, reverse, frames, &programs);
            eprintln!("pages {result}");
        }
    });
}

#[test]
fn test_transfers_on_cuda() {
    run_trace("RYFT_KERNEL_TRANSFERS", |runner, reverse, frames| {
        let mut transfers = [Transfer::Blocking, Transfer::Upload, Transfer::Readback];
        if reverse {
            transfers.reverse();
        }

        let programs = (1..=3).map(|mask| warm(runner, Mode::Paged, mask, frames[1].sample())).collect::<Vec<_>>();
        for transfer in transfers {
            let result = benchmark(runner, Mode::Paged, transfer, reverse, frames, &programs);
            eprintln!("pages {result}");
        }
    });
}
