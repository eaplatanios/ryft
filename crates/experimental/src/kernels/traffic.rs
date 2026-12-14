//! A fixed arrival trace for two paged attention rows on one GPU. Each tick admits arrivals at a step
//! boundary. A prefill chunk contains one token. The local stream sink receives a row of attention values
//! after completion. This measures a kernel workload, with no tokenizer, client transport or learner.
//!
//! Each cohort shares immutable prefix pages and owns two private tails. A fresh vector of query weights
//! replaces the old policy while the last call of a cohort is outstanding. The next cohort starts only
//! after draining that call. There is no input donation, so rejecting speculative work or cancelling a
//! submitted call preserves the last published pools.

use std::env;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use ryft::bf16;
use ryft_core::{Array, ArrayIrType, ArrayType, BroadcastLike, Mul, Tolerance, Typed, ValueProjection};
use ryft_kernels::{
    KernelCallContext, KernelCatalog, KernelNumerics, KernelProfile, KernelProfileTarget, KernelRequest,
    KernelSchedule, KernelVariant,
};
use ryft_xla::{Array as DeviceArray, KernelExecutionFacts, Value};
use serde_json::{Value as Json, json};

use self::Action::{Cancel, Idle, Prefill, Reject, Stream};
use super::cache::{self, Step, check_bytes};
use super::execution::{Backend, DeviceRunner, Program, run};
use super::qualification::{BF16_ATTENTION_RELATIVE_TOLERANCE, Sample, compare_attention};

/// One row of the trace. Reject and cancel run alone because publication replaces both pools atomically.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Action {
    Idle,
    Prefill(usize),
    Stream(usize),
    Reject(usize),
    Cancel(usize),
}

impl Action {
    /// An idle row takes no work, including when its stream is backpressured.
    fn request(self) -> Option<usize> {
        match self {
            Idle => None,
            Prefill(id) | Stream(id) | Reject(id) | Cancel(id) => Some(id),
        }
    }
}

/// Arrival ticks of two interactive requests (0 and 3), rollout siblings (1 and 2) and the retry of 2 (4).
const ARRIVALS: [usize; 5] = [0, 1, 2, 3, 9];

/// The retry arrives after cancellation. Its first two inputs reproduce the abandoned attempt. The
/// interactive stream for request 3 pauses at tick 10 while the retry continues in the other row.
const TICKS: [[Action; 2]; 13] = [
    [Prefill(0), Idle],
    [Prefill(0), Prefill(1)],
    [Stream(0), Prefill(1)],
    [Stream(0), Stream(1)],
    [Reject(0), Idle],
    [Stream(0), Stream(1)],
    [Prefill(2), Stream(1)],
    [Stream(2), Prefill(3)],
    [Cancel(2), Idle],
    [Prefill(4), Stream(3)],
    [Stream(4), Idle],
    [Stream(4), Stream(3)],
    [Stream(4), Stream(3)],
];

/// The consumer accepts complete groups up to one policy update old. One group deliberately expires.
pub(super) const COHORTS: usize = 3;

/// A host oracle and runtime metadata for one invocation. None of the changing values enter the compilation key.
pub(super) struct Frame {
    /// Work assigned to each physical row.
    actions: [Action; 2],

    /// Whether the active requests differ from the previous invocation.
    changing: bool,

    /// Independent host inputs and expected outputs, including the two complete KV pools.
    sample: Sample,
}

impl Frame {
    /// Each bit identifies one active physical row.
    pub(super) fn mask(&self) -> usize {
        self.actions
            .iter()
            .enumerate()
            .fold(0, |mask, (row, action)| mask | (usize::from(*action != Idle) << row))
    }

    /// Whether membership changed since the preceding tick.
    pub(super) fn changing(&self) -> bool {
        self.changing
    }

    /// The independent input and result oracle for this invocation.
    pub(super) fn sample(&self) -> &Sample {
        &self.sample
    }

    /// Cancellation drains the submission without reading the results.
    pub(super) fn cancelled(&self) -> bool {
        matches!(self.actions[0], Cancel(_))
    }

    /// Emits only the completed streaming rows for this tick.
    pub(super) fn deliver(&self, sink: &mut StreamSink, attention: &[u8]) {
        sink.deliver(self.actions, attention);
    }

    /// A discarded speculative result and a cancelled submission both leave the previous state committed.
    pub(super) fn commits(&self) -> bool {
        !matches!(self.actions[0], Reject(_) | Cancel(_))
    }

    /// Number of active rows, independent of the fixed batch shape.
    pub(super) fn occupancy(&self) -> usize {
        self.mask().count_ones() as usize
    }
}

/// Compare identical arrivals on each implementation and on a conservative membership policy.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Mode {
    Ordinary,
    Direct,
    Mixed,
}

/// One executable reloaded once and reused across all policy generations and both admission rules.
struct Warm {
    /// The device program owns its own session on the shared client.
    program: Arc<Program>,

    /// Staging, compilation, reload and first synchronized invocation.
    startup: Duration,

    /// Nine warmed, resident invocation samples, sorted for the catalog.
    costs: [Duration; 9],
}

/// Each generation owns its device weight vector. Replacing the catalog leaves pending calls as its only owners.
type Catalog = KernelCatalog<(Arc<Program>, Arc<DeviceArray>)>;

/// Monotonic timestamps for a single call, relative to the start of one trial.
#[derive(Copy, Clone, Default)]
struct Timing {
    /// Before selecting a variant and uploading fresh metadata.
    start: Duration,

    /// Immediately before submission.
    dispatch: Duration,

    /// Immediately after submission.
    submitted: Duration,

    /// All outputs ready or the cancellation drained.
    ready: Duration,

    /// Attention output copied into the local stream.
    delivered: Duration,
}

/// The stream sink keeps complete rows until the consumer accounts for actions and retries.
#[derive(Default, PartialEq, Eq)]
pub(super) struct StreamSink {
    /// Successive outputs of each attempt in this cohort.
    rows: [Vec<Vec<u8>>; 5],
}

impl StreamSink {
    /// Publish only completed decoding rows. Prefill and inactive contexts stay out of the client stream.
    fn deliver(&mut self, actions: [Action; 2], attention: &[u8]) {
        let (rows, tail) = attention.as_chunks::<{ 32 * 128 * size_of::<bf16>() }>();
        assert!(tail.is_empty() && rows.len() == actions.len());
        for (action, row) in actions.into_iter().zip(rows) {
            if let Stream(id) = action {
                self.rows[id].push(row.to_vec());
            }
        }
    }
}

/// Consumption is all-or-nothing per pair of complete siblings. Only the successful retry contributes.
#[derive(Default)]
pub(super) struct Consumption {
    /// Completed groups accepted before the lag limit.
    groups: usize,

    /// Unique streamed actions in accepted groups.
    useful: usize,

    /// Completed actions rejected for policy lag.
    stale: usize,

    /// Actions observed before cancellation and regenerated on retry.
    duplicates: usize,
}

impl Consumption {
    /// Acknowledge each complete group once. The only allowed retry repeats the cancelled sibling's first
    /// action. Check its contents as well as the action count before crediting any work.
    pub(super) fn consume(&mut self, sink: &StreamSink, lag: usize) {
        assert_eq!(sink.rows.each_ref().map(Vec::len), [3, 3, 1, 3, 3]);
        assert_eq!(sink.rows[2][0], sink.rows[4][0]);
        self.duplicates += sink.rows[2].len();
        let actions = sink.rows[1].len() + sink.rows[4].len();
        if lag <= 1 {
            self.groups += 1;
            self.useful += actions;
        } else {
            self.stale += actions;
        }
    }
}

/// Wall-clock observations and actual execution choices. The host trace generator runs before this interval.
#[derive(Default)]
struct Trial {
    /// All step boundaries, including cancelled and rejected calls.
    times: Vec<Timing>,

    /// Per-step catalog selection.
    kernels: Vec<bool>,

    /// Weight upload and catalog replacement costs after the initial publication.
    updates: Vec<Duration>,

    /// Whether the preceding submission was still incomplete when each update began.
    outstanding: Vec<bool>,

    /// One local stream per cohort.
    streams: [StreamSink; COHORTS],

    /// Work credited by the local consumer after the last policy update.
    consumption: Consumption,

    /// Time through publication of all outputs and consumption of eligible groups.
    elapsed: Duration,

    /// Steady bytes with the final pools resident, and the cumulative client high water mark if reported.
    allocator: Option<(u64, Option<u64>)>,
}

/// Materializes a second, distinguishable prefix on page three. Pages one and two stay private to their rows.
fn initial_state() -> [Array; 2] {
    let mut state = cache::initial_state();
    for (array, fill) in state.iter_mut().zip([bf16::ZERO, bf16::from_f32(2.0)]) {
        let mut data = array.elements::<bf16>().unwrap();
        for head in data.as_chunks_mut::<{ 4 * 16 * 128 }>().0 {
            head[3 * 16 * 128..].fill(fill);
        }
        *array = Array::from_elements(array.r#type().into_owned(), &data).unwrap();
    }
    state
}

/// Generates the trace and the scalar oracle before timing. A released private tail starts again at offset
/// zero. Unwritten slots retain the old request's bytes, making stale reads and incomplete overwrites visible.
pub(super) fn trace() -> Vec<Frame> {
    trace_with_offset(0)
}

/// Vary the appended keys and values across independent traces while preserving arrivals and retries.
pub(super) fn trace_with_offset(offset: usize) -> Vec<Frame> {
    let mut state = initial_state();
    let mut frames = Vec::new();
    let mut previous = [None; 2];
    for generation in 0..COHORTS {
        let weights =
            (0..32).map(|head| bf16::from_f32(1.0 + (generation + head % 2) as f32 * 0.25)).collect::<Vec<_>>();
        let mut lengths = [16; 5];
        let mut owners = [None; 2];
        for (tick, actions) in TICKS.into_iter().enumerate() {
            let requests = actions.map(Action::request);
            for (owner, request) in owners.iter_mut().zip(requests) {
                if let Some(id) = request {
                    assert!(ARRIVALS[id] <= tick);
                    *owner = Some(id);
                }
            }
            let table = std::array::from_fn(|row| {
                let prefix = if owners[row].is_some_and(|id| id >= 2) { 3 } else { 0 };
                [prefix, 1 + row as u32, 0, 0]
            });
            let before = owners.map(|owner| owner.map_or(0, |id| lengths[id]));
            let step = Step::new(table, before, requests.map(|request| request.is_some())).unwrap();
            let iteration = if tick >= 9 { tick - 3 } else { tick };
            let mut sample = step.sample(&state, offset + iteration);
            let mut queries = sample.inputs[6].elements::<bf16>().unwrap();
            for (head, query) in queries.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                query[0] = bf16::from_f32(query[0].to_f32() * weights[head % 32].to_f32());
            }
            sample.inputs.push(Array::vector(weights.clone()).unwrap());
            let pools = std::array::from_fn(|index| sample.expected[index].elements::<bf16>().unwrap());
            sample.expected[2] = step.attention(&queries, &pools);
            let frame = Frame { actions, changing: previous != requests, sample };
            if frame.commits() {
                for id in requests.into_iter().flatten() {
                    lengths[id] += 1;
                }
                state = std::array::from_fn(|index| frame.sample.expected[index].clone());
            } else {
                assert_eq!(requests[1], None);
            }
            previous = requests;
            frames.push(frame);
        }
        assert_eq!(lengths, [21, 21, 18, 20, 20]);
    }
    frames
}

/// Stages the same query weighting for both implementations. Device data dependencies order both appends
/// before attention. The executable accepts runtime page tables, lengths, active rows and weights.
pub(super) fn compile(runner: &DeviceRunner, sample: &Sample, direct: bool) -> Program {
    let (append, decode) = cache::definitions();
    let binding = direct.then(|| runner.binding_for(&[&append, &decode], KernelSchedule::default(), false).unwrap());
    let types = sample.inputs.iter().map(|array| ArrayIrType::from(array.r#type().into_owned())).collect();
    let name = if direct { "traffic_kernels" } else { "traffic_xla" };
    runner
        .compile_inputs(name, types, binding, None, |mut inputs| {
            let weights = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
            let queries = ValueProjection::<ArrayType>::into_projected(inputs[6].clone())?;
            inputs[6] = queries.mul(&weights.broadcast_like(&queries, &[1])?)?.into_value();
            if !direct {
                return cache::ordinary(inputs);
            }
            let context = inputs[0].context();
            let mut outputs = context.call_kernel(&append, &inputs[..6])?;
            let decode_inputs =
                [inputs[6].clone(), outputs[0].clone(), outputs[1].clone(), inputs[7].clone(), inputs[8].clone()];
            outputs.extend(context.call_kernel(&decode, &decode_inputs)?);
            Ok(outputs)
        })
        .unwrap()
}

/// Collects the actual placed types, including their device sharding and memory.
pub(super) fn types(arrays: &[DeviceArray]) -> Vec<ArrayType> {
    arrays.iter().map(|array| array.r#type().into_owned()).collect()
}

/// Target identity shared by the attention profiles and the independent vector control.
pub(super) fn target(runner: &DeviceRunner, input: &DeviceArray) -> KernelProfileTarget {
    let mesh = input.mesh();
    let facts = KernelExecutionFacts::from_target(input.session().target().unwrap(), mesh).unwrap();
    let binding = runner.binding_for(&[], KernelSchedule::default(), false).unwrap();
    KernelProfileTarget::Device {
        mesh: mesh.clone(),
        execution: facts.configuration_key().unwrap().into(),
        compiler: binding.configuration().into(),
    }
}

/// Qualifies each KV result by its bits and the final attention result by the same tolerance as the
/// host oracle. Competing programs share the adapter configuration of the run, including the XLA control.
pub(super) fn profile(
    runner: &DeviceRunner,
    name: impl Into<String>,
    inputs: &[DeviceArray],
    outputs: &[DeviceArray],
) -> KernelProfile {
    attention_profile(runner, name, inputs, outputs, 1)
}

/// The direct row control exposes a distinct attention array for every active row.
pub(super) fn attention_profile(
    runner: &DeviceRunner,
    name: impl Into<String>,
    inputs: &[DeviceArray],
    outputs: &[DeviceArray],
    attention_results: usize,
) -> KernelProfile {
    let target = target(runner, &inputs[0]);
    let mut policies = vec![KernelNumerics::Exact; outputs.len()];
    let tolerance = Tolerance::new(0.0, f64::from(BF16_ATTENTION_RELATIVE_TOLERANCE), 0).unwrap();
    policies[outputs.len() - attention_results..].fill(KernelNumerics::Approximate(tolerance));
    KernelProfile::new(name, target, KernelNumerics::PerOutput(policies.into()), types(inputs), types(outputs)).unwrap()
}

/// Verifies the returned pools against the independent logical-index oracle, including poisoned stale slots.
pub(super) fn check_pools(pools: &[DeviceArray], sample: &Sample) {
    assert_eq!(pools.len(), 2);
    for (actual, expected) in pools.iter().zip(&sample.expected) {
        check_bytes(&actual.copy_to_host_bytes().unwrap(), expected);
    }
}

/// The two programs must have the same placed signature before sharing a profile. Measure their resident
/// costs on two active rows and check the results before publication.
fn warm(runner: &DeviceRunner, sample: &Sample, direct: bool) -> (Warm, KernelProfile) {
    let start = Instant::now();
    let program = Arc::new(compile(runner, sample, direct));
    let inputs = program.upload(sample);
    let (outputs, _) = program.invoke(&inputs);
    let startup = start.elapsed();
    check_pools(&outputs[..2], sample);
    compare_attention("warm", &outputs[2].copy_to_host_bytes().unwrap(), &sample.expected[2]);
    let profile = profile(runner, "weighted paged append and attention", &inputs, &outputs);
    let mut costs = std::array::from_fn(|_| program.invoke(&inputs).1);
    costs.sort_unstable();
    eprintln!(
        "traffic warm direct={direct} startup={startup:?} resident={costs:?} scratch={}",
        program.scratch_bytes(),
    );
    (Warm { program, startup, costs }, profile)
}

/// The mixed trial admits the kernel pair only on stable, full batches. The direct trial separately tests
/// every transition on the same pair. No catalog miss triggers compilation.
fn publish(programs: &[Warm; 2], profile: &KernelProfile, mode: Mode, generation: usize, frame: &Frame) -> Catalog {
    let mut catalog = KernelCatalog::new(generation as u64);
    let weights = Arc::new(programs[0].program.upload_inputs(&frame.sample.inputs[9..]).pop().unwrap());
    for (index, warm) in programs.iter().enumerate() {
        let direct = index == 1;
        if (mode == Mode::Ordinary && direct) || (mode == Mode::Direct && !direct) {
            continue;
        }
        let limited = mode == Mode::Mixed && direct;
        let variant = KernelVariant::new(
            if direct { "direct" } else { "ordinary" },
            if limited { 2..=2 } else { 1..=2 },
            warm.startup,
            warm.costs[4],
            warm.costs[8],
        )
        .unwrap()
        .with_scratch_bytes(warm.program.scratch_bytes())
        .with_changing_membership(!limited)
        .with_fallback(mode == Mode::Mixed && !direct);
        catalog.publish(profile, variant, (warm.program.clone(), weights.clone())).unwrap();
    }
    catalog
}

/// Runs the same workload twice. The validation pass checks every unchanged input and replacement byte.
/// The measured pass only reads back attention for the local stream and checks its final pools after timing.
fn exercise(programs: &[Warm; 2], profile: &KernelProfile, frames: &[Frame], mode: Mode, validate: bool) -> Trial {
    let mut trial = Trial::default();
    let mut catalog = publish(programs, profile, mode, 0, &frames[0]);
    let mut pools = programs[0].program.upload_inputs(&frames[0].sample.inputs[..2]);
    let scratch = programs.iter().map(|warm| warm.program.scratch_bytes()).max().unwrap();
    // Two distinctive readbacks bracket each measured trial in the CUDA trace. Neither marker
    // contributes to the host timings or live pool bytes. Validation has its own untimed readbacks.
    let marker = (!validate).then(|| programs[0].program.upload_inputs(&[Array::vector(vec![0u32; 301]).unwrap()]));
    let mark = || {
        if let Some(marker) = &marker {
            assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1204);
        }
    };
    mark();
    let origin = Instant::now();
    for (index, frame) in frames.iter().enumerate() {
        let start = origin.elapsed();
        let generation = index / TICKS.len();
        let request = KernelRequest::new(generation as u64, frame.occupancy())
            .with_changing_membership(frame.changing)
            .with_scratch_limit(scratch);
        let selected = catalog.select(profile, request).unwrap();
        let direct = selected.variant().name() == "direct";
        assert_eq!(direct, mode == Mode::Direct || (mode == Mode::Mixed && !frame.changing && frame.occupancy() == 2));
        trial.kernels.push(direct);
        let (program, weights) = selected.program();
        let previous = Arc::downgrade(weights);
        let mut inputs = pools.clone();
        inputs.extend(program.upload_inputs(&frame.sample.inputs[2..9]));
        inputs.push(weights.as_ref().clone());
        let retained = validate.then(|| inputs.clone());
        let dispatch = origin.elapsed();
        let pending = selected.submit(inputs, |(program, _), inputs| program.submit(inputs)).unwrap();
        let submitted = origin.elapsed();
        let replacing = index + 1 < frames.len() && (index + 1).is_multiple_of(TICKS.len());
        if replacing {
            trial.outstanding.push(!pending.is_ready().unwrap());
            let update = Instant::now();
            catalog.replace(publish(programs, profile, mode, generation + 1, &frames[index + 1])).unwrap();
            trial.updates.push(update.elapsed());
            assert!(catalog.select(profile, request).is_err());
            assert!(previous.upgrade().is_some());
        }
        assert_eq!(pending.generation(), generation as u64);
        let result = if frame.cancelled() {
            pending.discard().unwrap();
            None
        } else {
            Some(pending.r#await().unwrap())
        };
        let ready = origin.elapsed();
        if replacing {
            assert!(previous.upgrade().is_none());
        }
        if let Some(result) = result {
            let mut next = result
                .into_iter()
                .map(|value| {
                    let Value::Array(array) = value else { panic!("expected device arrays") };
                    array
                })
                .collect::<Vec<_>>();
            assert_eq!(types(&next), profile.output_types());
            let attention = next.pop().unwrap().copy_to_host_bytes().unwrap();
            if validate {
                compare_attention("traffic", &attention, &frame.sample.expected[2]);
                check_pools(&next, &frame.sample);
            }
            if frame.commits() {
                pools = next;
                frame.deliver(&mut trial.streams[generation], &attention);
            }
        }
        let delivered = origin.elapsed();
        trial.times.push(Timing { start, dispatch, submitted, ready, delivered });
        if let Some(inputs) = retained {
            for (input, expected) in inputs.iter().zip(&frame.sample.inputs) {
                check_bytes(&input.copy_to_host_bytes().unwrap(), expected);
            }
        }
    }
    for (generation, sink) in trial.streams.iter().enumerate() {
        trial.consumption.consume(sink, catalog.generation() as usize - generation);
    }
    trial.elapsed = origin.elapsed();
    mark();
    drop(marker);
    let memory = pools[0].session().device_memory_statistics().unwrap();
    trial.allocator = memory
        .first()
        .and_then(|(_, statistics)| statistics.as_ref().map(|stats| (stats.bytes_in_use, stats.peak_bytes_in_use)));
    check_pools(&pools, &frames.last().unwrap().sample);
    trial
}

/// Nearest-rank percentiles with the samples retained in trace order.
fn distribution(values: impl IntoIterator<Item = Duration>) -> Json {
    let samples = values.into_iter().map(|value| value.as_nanos() as u64).collect::<Vec<_>>();
    let mut sorted = samples.clone();
    sorted.sort_unstable();
    let rank = |p: usize| sorted[(p * sorted.len()).div_ceil(100) - 1];
    json!({"samples": samples, "p50": rank(50), "p95": rank(95), "p99": rank(99)})
}

/// Count whole interactive sessions meeting all three local deadlines. Keep rollout attempts separate
/// from client goodput. Arrival ticks belong to a trace, so also report actual wall time spent queued.
fn sessions(trial: &Trial) -> Json {
    let mut ttft = Vec::new();
    let mut itl = Vec::new();
    let mut end_to_end = Vec::new();
    let mut waits = Vec::new();
    let mut queued = Vec::new();
    let mut rates = Vec::new();
    let mut good = 0;
    for times in trial.times.as_chunks::<{ TICKS.len() }>().0 {
        for (id, arrival) in ARRIVALS.into_iter().enumerate() {
            let first = TICKS.iter().position(|rows| rows.iter().any(|row| row.request() == Some(id))).unwrap();
            waits.push(first - arrival);
            let start = times[arrival].start;
            queued.push(times[first].start - start);
            if !matches!(id, 0 | 3) {
                continue;
            }
            let delivered = TICKS
                .iter()
                .zip(times)
                .filter(|(rows, _)| rows.contains(&Stream(id)))
                .map(|(_, time)| time.delivered)
                .collect::<Vec<_>>();
            let first = delivered[0] - start;
            let gaps = delivered.windows(2).map(|pair| pair[1] - pair[0]).collect::<Vec<_>>();
            let end = *delivered.last().unwrap() - start;
            if first <= Duration::from_millis(100)
                && gaps.iter().all(|&gap| gap <= Duration::from_millis(100))
                && end <= Duration::from_millis(250)
            {
                good += 1;
            }
            ttft.push(first);
            itl.extend(gaps);
            end_to_end.push(end);
            rates.push(delivered.len() as f64 / end.as_secs_f64());
        }
    }
    let fairness = rates.iter().sum::<f64>().powi(2) / (rates.len() as f64 * rates.iter().map(|x| x * x).sum::<f64>());
    json!({
        "queued_ticks": waits, "queue_ns": distribution(queued),
        "starved_over_four_ticks": waits.iter().filter(|&&wait| wait > 4).count(),
        "interactive_offered": ttft.len(), "met_deadlines": good,
        "ttft_ns": distribution(ttft), "itl_ns": distribution(itl), "end_to_end_ns": distribution(end_to_end),
        "interactive_rows_per_second": rates, "jain_index": fairness,
        "local_sessions_per_second": good as f64 / trial.elapsed.as_secs_f64(),
    })
}

/// The measured window includes selection, uploads, execution, generation changes, streaming, retry and
/// draining. Submission through readiness can overlap publication. The gap between calls includes host work
/// and transfers and does not measure GPU idle time.
fn report(trial: &Trial, frames: &[Frame]) -> Json {
    let times = &trial.times;
    let mut prefill = 0;
    let mut stream = 0;
    let mut discarded = 0;
    let mut rollback = Vec::new();
    let mut cancelled = Vec::new();
    for (index, (frame, time)) in frames.iter().zip(times).enumerate() {
        for action in frame.actions {
            match action {
                Idle => continue,
                Prefill(_) => prefill += 1,
                Stream(_) => stream += 1,
                Reject(_) => rollback.push(time.ready - time.dispatch),
                Cancel(_) => cancelled.push(time.ready - time.submitted),
            }
            let stale = COHORTS - 1 - index / TICKS.len() > 1;
            if !frame.commits() || action.request() == Some(2) || (stale && matches!(action.request(), Some(1 | 4))) {
                discarded += 1;
            }
        }
    }
    let consumption = &trial.consumption;
    let rows = prefill + stream + rollback.len() + cancelled.len();
    let work = json!({
        "active": rows, "masked": frames.len() * 2 - rows, "prefill": prefill, "stream": stream,
        "discarded": discarded, "useful": rows - discarded,
        "rollout_lag": (0..COHORTS).rev().collect::<Vec<_>>(), "offered_groups": COHORTS,
        "retries": cancelled.len(), "duplicate_actions": consumption.duplicates, "stale_actions": consumption.stale,
        "consumed_groups": consumption.groups, "consumed_actions": consumption.useful,
        "local_actions_per_second": consumption.useful as f64 / trial.elapsed.as_secs_f64(),
    });
    json!({
        "elapsed_ns": trial.elapsed.as_nanos(), "work": work, "sessions": sessions(trial),
        "resident_bytes": trial.allocator.map(|(current, _)| current),
        "client_peak_bytes": trial.allocator.and_then(|(_, peak)| peak),
        "direct": trial.kernels, "direct_calls": trial.kernels.iter().filter(|&&direct| direct).count(),
        "membership_changes": frames.iter().filter(|frame| frame.changing).count(),
        "start_offsets_ns": times.iter().map(|time| time.start.as_nanos()).collect::<Vec<_>>(),
        "select_upload_ns": distribution(times.iter().map(|time| time.dispatch - time.start)),
        "dispatch_ns": distribution(times.iter().map(|time| time.submitted - time.dispatch)),
        "wait_ns": distribution(times.iter().map(|time| time.ready - time.submitted)),
        "resident_ns": distribution(times.iter().map(|time| time.ready - time.dispatch)),
        "step_ns": distribution(times.iter().map(|time| time.delivered - time.start)),
        "between_calls_ns": distribution(times.windows(2).map(|times| times[1].dispatch - times[0].ready)),
        "stream_ns": distribution(times.iter().map(|time| time.delivered - time.ready)),
        "cancel_drain_ns": distribution(cancelled), "rollback_ns": distribution(rollback),
        "publish_ns": distribution(trial.updates.iter().copied()), "pending_at_update": trial.outstanding,
    })
}

/// A fresh serial process runs the ordinary and direct controls and then the changing-membership policy.
/// Device allocator peaks are cumulative across the client and include the warmup and qualification passes.
fn benchmark(runner: &DeviceRunner, reverse: bool) {
    let frames = trace();
    let sample = &frames[3].sample;
    let (ordinary, profile) = warm(runner, sample, false);
    let (direct, second) = warm(runner, sample, true);
    assert_eq!(profile, second);
    let programs = [ordinary, direct];
    let mut modes = [Mode::Ordinary, Mode::Direct, Mode::Mixed];
    if reverse {
        modes.reverse();
    }
    for mode in modes {
        let validated = exercise(&programs, &profile, &frames, mode, true);
        let measured = exercise(&programs, &profile, &frames, mode, false);
        assert!(measured.streams == validated.streams);
        let mut result = report(&measured, &frames);
        result["backend"] = json!(format!("{:?}", runner.backend));
        result["mode"] = json!(format!("{mode:?}"));
        result["reverse"] = json!(reverse);
        result["startup_ns"] = json!(programs.each_ref().map(|warm| warm.startup.as_nanos()));
        result["warm_ns"] = json!(programs.each_ref().map(|warm| distribution(warm.costs)));
        result["scratch_bytes"] = json!(programs.each_ref().map(|warm| warm.program.scratch_bytes()));
        eprintln!("traffic {result}");
    }
}

#[test]
fn test_trace() {
    let frames = trace();
    assert_eq!(frames.len(), 39);
    assert_eq!(frames.iter().filter(|frame| frame.occupancy() == 2 && !frame.changing).count(), 9);
    let inputs = |index: usize| &frames[index].sample.inputs;
    assert_eq!(inputs(3)[7].elements::<u32>().unwrap(), [0, 1, 0, 0, 0, 2, 0, 0]);
    assert_eq!(inputs(7)[7].elements::<u32>().unwrap(), [3, 1, 0, 0, 3, 2, 0, 0]);
    assert_eq!(inputs(9)[8].elements::<u32>().unwrap(), [17, 0, 18, 0]);
    assert_eq!(inputs(10)[8].elements::<u32>().unwrap(), [18, 0, 0, 0]);
    for tick in [4, 8] {
        for (pool, expected) in frames[tick].sample.expected[..2].iter().enumerate() {
            assert_ne!(inputs(tick)[pool].logical_bytes(), expected.logical_bytes());
            check_bytes(&inputs(tick + 1)[pool].logical_bytes(), &inputs(tick)[pool]);
        }
    }
    let output = |index: usize| frames[index].sample.expected[2].elements::<bf16>().unwrap();
    assert_eq!(output(7)[..32 * 128], output(10)[..32 * 128]);
    assert_ne!(output(0), output(TICKS.len()));
}

#[test]
fn test_report() {
    let frames = trace();
    let mut trial = Trial::default();
    for (index, frame) in frames.iter().enumerate() {
        let start = Duration::from_millis(index as u64);
        let end = start + Duration::from_millis(1);
        trial.times.push(Timing { start, dispatch: start, submitted: start, ready: end, delivered: end });
        trial.elapsed = end;
        if frame.commits() {
            trial.streams[index / TICKS.len()].deliver(frame.actions, &frame.sample.expected[2].logical_bytes());
        }
    }
    trial.updates = vec![Duration::from_millis(1); COHORTS - 1];
    for (generation, stream) in trial.streams.iter().enumerate() {
        trial.consumption.consume(stream, COHORTS - generation - 1);
    }
    let result = report(&trial, &frames);
    let work = &result["work"];
    assert_eq!(work["active"], 66);
    assert_eq!(work["discarded"], 21);
    assert_eq!(work["useful"], 45);
    assert_eq!(work["consumed_groups"], 2);
    assert_eq!(work["consumed_actions"], 12);
    assert_eq!(work["stale_actions"], 6);
    assert_eq!(work["duplicate_actions"], 3);
    assert_eq!(result["sessions"]["met_deadlines"], 6);
    assert_eq!(result["sessions"]["starved_over_four_ticks"], 0);
    assert_eq!(result["sessions"]["queued_ticks"], json!([0, 0, 4, 4, 0].repeat(3)));
    assert_eq!(result["sessions"]["ttft_ns"]["p95"], 7_000_000);
}

#[test]
fn test_traffic_on_cuda() {
    let Ok(direction) = env::var("RYFT_KERNEL_TRAFFIC") else { return };
    let reverse = match direction.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
    };
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            benchmark(runner, reverse);
            launched = true;
        });
    }
    assert!(launched, "enable at least one CUDA 13 kernel adapter");
}
