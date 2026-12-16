//! A fixed arrival trace for two concurrent requests sharing cache prefixes. Each cohort starts with a new set of query
//! weights. The host generates every expected output before timing begins.

use pretty_assertions::assert_eq;

use ryft::kernels::{KernelCallContext, KernelContract, KernelNumerics, KernelSchedule};
use ryft::xla::Array as DeviceArray;
use ryft::{ArrayIrType, ArrayType, BroadcastLike, Mul, Tolerance, Typed, ValueProjection, bf16};

use super::cache::{self, Step, check_bytes};
use super::execution::{DeviceRunner, Program};
use super::qualification::{BF16_ATTENTION_RELATIVE_TOLERANCE, Sample};

use self::Action::{Cancel, Idle, Prefill, Reject, Stream};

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

/// The retry arrives after cancellation. Its first two inputs reproduce the abandoned attempt. The interactive stream
/// for request 3 pauses at tick 10 while the retry continues in the other row.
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

/// The stream sink keeps complete rows until the consumer accounts for actions and retries.
#[derive(Default)]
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
    /// Acknowledge each complete group once. The only allowed retry repeats the cancelled sibling's first action. Check
    /// its contents as well as the action count before crediting any work.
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

    /// The first cohort expires and the next two are accepted. Each cohort retries one streamed action.
    pub(super) fn check(&self) {
        assert_eq!((self.groups, self.useful, self.stale, self.duplicates), (2, 12, 6, 3));
    }
}

/// Generates the trace and the scalar oracle before timing. A released private tail starts again at offset zero.
/// Unwritten slots retain the old request's bytes, making stale reads and incomplete overwrites visible.
pub(super) fn trace() -> Vec<Frame> {
    let mut state = cache::initial_state();
    let mut frames = Vec::with_capacity(COHORTS * TICKS.len());
    let mut previous = [None; 2];

    for generation in 0..COHORTS {
        let weights = std::array::from_fn(|head| bf16::from_f32(1.0 + (generation + head % 2) as f32 * 0.25));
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

            // The retry reproduces the canceled request's first two tokens.
            let iteration = if tick >= 9 { tick - 3 } else { tick };
            let sample = step.sample(&state, iteration, &weights);
            let frame = Frame { actions, changing: previous != requests, sample };
            if frame.commits() {
                for id in requests.into_iter().flatten() {
                    lengths[id] += 1;
                }

                state = std::array::from_fn(|index| frame.sample.expected()[index].clone());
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

/// Compile the direct upload control. The append outputs feed the attention call, and the query weights remain device
/// inputs so replacing a policy does not require recompilation.
pub(super) fn compile(runner: &DeviceRunner, sample: &Sample) -> Program {
    let (append, decode) = cache::definitions();
    let binding = runner.binding_for(&[&append, &decode], KernelSchedule::default()).unwrap();
    let types = sample.inputs().iter().map(|array| ArrayIrType::from(array.r#type().into_owned())).collect();
    runner
        .compile_inputs("traffic_kernels", types, binding, |mut inputs| {
            let weights = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
            let queries = ValueProjection::<ArrayType>::into_projected(inputs[6].clone())?;
            inputs[6] = queries.mul(&weights.broadcast_like(&queries, &[1])?)?.into_value();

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

/// Check replacement bytes exactly and apply the `BF16` tolerance only to the last output, attention. Every input stays
/// live through the call, so the contract declares no output aliases.
pub(super) fn attention_contract(
    name: impl Into<String>,
    inputs: &[DeviceArray],
    outputs: &[DeviceArray],
) -> KernelContract {
    let input = &inputs[0];
    let environment = input.session().kernel_environment(input.mesh()).unwrap();
    let mut policies = vec![KernelNumerics::Exact; outputs.len()];
    let tolerance = Tolerance::new(0.0, f64::from(BF16_ATTENTION_RELATIVE_TOLERANCE), 0).unwrap();
    *policies.last_mut().unwrap() = KernelNumerics::Approximate(tolerance);

    KernelContract::new(
        name,
        1,
        environment,
        KernelNumerics::PerOutput(policies.into()),
        types(inputs),
        types(outputs),
        vec![],
    )
    .unwrap()
}

/// Verifies the returned pools against the independent logical-index oracle, including poisoned stale slots.
pub(super) fn check_pools(pools: &[DeviceArray], sample: &Sample) {
    assert_eq!(pools.len(), 2);
    for (actual, expected) in pools.iter().zip(sample.expected()) {
        check_bytes(&actual.copy_to_host_bytes().unwrap(), expected);
    }
}
