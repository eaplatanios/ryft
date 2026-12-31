//! Check whether XLA command buffers replay around kernel calls. Every step appends to the paged cache and then runs
//! attention between two ordinary products, so XLA has fusions to capture before and after the attention call.
//!
//! Only XLA fusions may enter command buffers next to Triton and cuTile calls. For Mosaic the append is also a kernel
//! and PJRT decides whether it can capture either call. Capture alone does not show that a graph ran. The analyzer in
//! `crates/ryft-cuda/tools/benchmarks/replay.py` reads the log of this test and a trace to find out.

use std::collections::HashSet;
use std::env;
use std::time::Instant;

use pretty_assertions::assert_eq;
use serde_json::json;

use ryft::kernels::{KernelCallContext, KernelDefinition, KernelSchedule};
use ryft::xla::{Array as XlaArray, Session, Value as XlaValue};
use ryft::{
    Array, ArrayIrType, ArrayType, Broadcast, BroadcastLike, Compare, CompilationTracer, DataType,
    DomainTracingContext, Gather, GatherMode, Iota, Mul, ParameterProjection, ProgramError, Select, Slice, Transpose,
    Typed, Value, ValueProjection, bf16,
};

use super::boundary;
use super::cache::{self, Step, check_bytes};
use super::execution::{Backend, Program, run_with_flags};
use super::qualification::{Sample, compare_attention};

/// Number of steps that extend the same initial cache.
const STEPS: usize = 4;

/// Disables all command buffers for the control run.
const CONTROL: &str = "--xla_gpu_enable_command_buffer=";

/// Allows only fusions in command buffers. The Ryft CUDA launcher does not support capture by XLA.
const FUSIONS: &str = "--xla_gpu_enable_command_buffer=FUSION --xla_gpu_graph_min_graph_size=1";

/// Also allows native Mosaic calls in command buffers.
const NATIVE: &str = "--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL --xla_gpu_graph_min_graph_size=1";

/// The implementation of the append and attention in one process.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Region {
    Xla,
    Triton,
    CuTile,
    Mosaic,
}

impl Region {
    /// Selects a region and checks its flags before creating a client. Any other flags could capture the launcher or
    /// make the runs incomparable.
    fn select(name: &str, flags: &str) -> Result<(Self, &'static str), &'static str> {
        let region = match name {
            "xla" => Self::Xla,
            "triton" => Self::Triton,
            "cutile" => Self::CuTile,
            "mosaic" => Self::Mosaic,
            _ => return Err("expected xla, triton, cutile or mosaic"),
        };
        let allowed = if region == Self::Mosaic { NATIVE } else { FUSIONS };
        if flags == CONTROL {
            Ok((region, "control"))
        } else if flags == allowed {
            Ok((region, "replay"))
        } else {
            Err(allowed)
        }
    }

    /// Ordinary XLA needs no adapter and runs on the same client as Mosaic.
    fn backend(self) -> Backend {
        match self {
            Self::Xla | Self::Mosaic => Backend::Mosaic,
            Self::Triton => Backend::Triton,
            Self::CuTile => Backend::CuTile,
        }
    }

    /// Stages the append, the attention and the products with the weights before and after it.
    fn stage(
        self,
        inputs: &[CompilationTracer<Session>],
        append: &KernelDefinition,
        decode: &KernelDefinition,
    ) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
        let context = inputs[0].context();
        let mut outputs = if self == Self::Mosaic {
            context.call_kernel(append, &inputs[..6])?
        } else {
            ordinary_append(&inputs[..6])?
        };

        let projected = inputs[6..].to_vec().project_parameters::<ArrayType>()?;
        let [queries, table, lengths, weights] = projected.as_slice() else { unreachable!() };
        let weights = weights.broadcast_like(queries, &[1])?;
        let queries = queries.mul(&weights)?;
        let attention = if self == Self::Xla {
            // The second split of these samples is always empty.
            let pools = outputs.clone().project_parameters::<ArrayType>()?;
            let [keys, values] = pools.as_slice() else { unreachable!() };
            let table = table.slice_axis(1, 0, 1, 1)?;
            let lengths = lengths.slice_axis(1, 0, 1, 1)?;
            let inputs = [queries, keys.clone(), values.clone(), table, lengths];
            boundary::decode(&inputs, boundary::ordinary_scores)?
        } else {
            let arguments =
                [queries.into_value(), outputs[0].clone(), outputs[1].clone(), inputs[7].clone(), inputs[8].clone()];
            let output = context.call_kernel(decode, &arguments)?.remove(0);
            ValueProjection::<ArrayType>::into_projected(output)?
        };
        outputs.push(attention.mul(&weights)?.into_value());
        Ok(outputs)
    }
}

/// Replaces the selected token of each page, like the append kernel in [`cache`].
fn ordinary_append(inputs: &[CompilationTracer<Session>]) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let inputs = inputs.to_vec().project_parameters::<ArrayType>()?;
    let [keys, values, key, value, rows, offsets] = inputs.as_slice() else { unreachable!() };
    let shape = ArrayType::new_static(DataType::U32, [4, 16]);
    let positions = offsets.domain().iota(&shape, 1)?;
    let selected = positions.equal(&offsets.broadcast(shape, &[0])?)?.broadcast_like(keys, &[1, 2])?;
    let append = |pool: &_, token: &_| -> Result<_, ProgramError> {
        let token = Gather::gather_axis(token, rows, 0, GatherMode::Clip)?.transpose([1, 0, 2])?;
        selected.select(&token.broadcast_like(pool, &[0, 1, 3])?, pool)
    };
    Ok(vec![append(keys, key)?.into_value(), append(values, value)?.into_value()])
}

/// Returns two sequences of steps with different tokens and weights. Both start from the same cache. The weights are
/// powers of two, so the last product is exact. The last step replaces a finished request with another one.
fn samples() -> Vec<Sample> {
    let mut samples = Vec::new();
    for generation in 0..2 {
        let mut state = cache::initial_state();
        let weights = std::array::from_fn(|head| bf16::from_f32([2.0, 0.5][(generation + head) % 2]));
        for (index, (prefix, lengths, active)) in [
            (0, [30, 16], [true, true]),
            (0, [31, 17], [true, true]),
            (0, [32, 18], [false, true]),
            (3, [16, 19], [true, true]),
        ]
        .into_iter()
        .enumerate()
        {
            let step = Step::new([[prefix, 1, 0, 0], [0, 2, 0, 0]], lengths, active).unwrap();
            let sample = step.sample(&state, index + generation * STEPS, &weights);
            let [keys, values, output] = sample.expected() else { unreachable!() };
            state = [keys.clone(), values.clone()];
            let weighted = output
                .elements::<bf16>()
                .unwrap()
                .into_iter()
                .enumerate()
                .map(|(index, value)| bf16::from_f32(value.to_f32() * weights[index / 128 % 32].to_f32()));
            let output = Array::from_elements(output.r#type().into_owned(), &weighted.collect::<Vec<_>>()).unwrap();
            samples.push(Sample::new(sample.inputs().to_vec(), vec![keys.clone(), values.clone(), output]));
        }
    }
    assert_eq!(samples.len(), 2 * STEPS);
    samples
}

/// Returns the input types of all samples.
fn input_types(sample: &Sample) -> Vec<ArrayIrType> {
    sample.inputs().iter().map(|input| ArrayIrType::Array(input.r#type().into_owned())).collect()
}

/// Checks both pools exactly, including unused pages, and the attention within its tolerance.
fn check(outputs: &[XlaArray], sample: &Sample) {
    let [keys, values, attention] = outputs else { panic!("expected three outputs") };
    check_bytes(&keys.copy_to_host_bytes().unwrap(), &sample.expected()[0]);
    check_bytes(&values.copy_to_host_bytes().unwrap(), &sample.expected()[1]);
    compare_attention("replay", &attention.copy_to_host_bytes().unwrap(), &sample.expected()[2]);
}

/// Runs the validation, warmup and measured calls. Readbacks with distinct sizes separate the phases in the trace.
fn exercise(name: &str, program: Program, samples: &[Sample], policy: &str, flags: &str) {
    // Only the first step of each sequence takes its cache from the host.
    let start = Instant::now();
    let resident = samples
        .iter()
        .enumerate()
        .map(|(index, sample)| {
            let first = if index.is_multiple_of(STEPS) { 0 } else { 2 };
            program.upload_inputs(&sample.inputs()[first..])
        })
        .collect::<Vec<_>>();
    let placement = start.elapsed();
    let compilation = program.compilation_duration();
    eprintln!("replay_scratch {name} {}", program.scratch_bytes());

    let mut arguments = Vec::with_capacity(40);
    let mut invocations = Vec::with_capacity(40);
    let mut retained = 0;
    for (phase, words, calls, offset) in
        [("validation", 257, 4, 0), ("warmup", 258, 4, STEPS), ("measured", 259, 32, 0)]
    {
        let marker = program.upload_inputs(&[Array::vector(vec![0u32; words]).unwrap()]);
        let mark = || assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 4 * words);
        let mut results = Vec::<Vec<XlaArray>>::with_capacity(calls);
        let mut times = Vec::with_capacity(calls);
        eprintln!("replay_begin {name} {phase} {} {calls}", 4 * words);
        mark();
        for index in 0..calls {
            let start = Instant::now();
            let step = (index + offset) % samples.len();
            let mut inputs = Vec::with_capacity(10);
            if !step.is_multiple_of(STEPS) {
                inputs.extend_from_slice(&results[index - 1][..2]);
            }
            inputs.extend_from_slice(&resident[step]);
            arguments.push(start.elapsed().as_nanos());

            let (outputs, elapsed) = program.invoke(&inputs);
            times.push(elapsed.as_nanos());

            // The analyzer expects the validation outputs inside their window and no transfers inside the others.
            if phase == "validation" {
                check(&outputs, &samples[step]);
            }
            results.push(outputs);
        }
        mark();
        eprintln!("replay_end {name} {phase}");
        eprintln!("replay_ns {name} {phase} {times:?}");
        invocations.extend(times);

        // All results of a phase stay live until here, so every call had to bind new output addresses.
        let mut addresses = HashSet::new();
        retained = 0;
        for (index, outputs) in results.iter().enumerate() {
            if phase != "validation" {
                check(outputs, &samples[(index + offset) % samples.len()]);
            }
            for output in outputs {
                assert!(addresses.insert(cache::address(output)));
                retained += output.size_in_bytes().unwrap();
            }
        }
        eprintln!("replay_retained {name} {phase} {retained} bytes {} addresses", addresses.len());
    }

    // A rejected call must not affect later ones. The last call then outlives the handle of its executable.
    let failure = program.submit(resident[0][..9].to_vec()).r#await().err();
    assert_eq!(failure, Some(ProgramError::InvalidInputCount { expected: 10, actual: 9 }.into()));
    let start = Instant::now();
    let pending = program.submit(resident[0].clone());
    drop(program);
    let outputs = pending.r#await().unwrap();
    let drain = start.elapsed().as_nanos();
    eprintln!("replay_drain_ns {name} {drain}");
    let outputs = outputs.into_iter().map(|output| {
        let XlaValue::Array(output) = output else { panic!("expected an array output") };
        output
    });
    check(&outputs.collect::<Vec<_>>(), &samples[0]);
    for (buffers, sample) in resident.iter().zip(samples) {
        let first = sample.inputs().len() - buffers.len();
        for (buffer, input) in buffers.iter().zip(&sample.inputs()[first..]) {
            check_bytes(&buffer.copy_to_host_bytes().unwrap(), input);
        }
    }

    let cost = json!({
        "policy": policy,
        "flags": flags,
        "compile_ns": compilation.as_nanos(),
        "placement_ns": placement.as_nanos(),
        "argument_ns": arguments,
        "first_ns": &invocations[..4],
        "warmup_ns": &invocations[4..8],
        "steady_ns": &invocations[8..],
        "retained_bytes": retained,
        "drain_ns": drain,
    });
    eprintln!("replay_cost {name} {cost}");
}

#[test]
fn test_region_select() {
    for name in ["xla", "triton", "cutile", "mosaic"] {
        assert_eq!(Region::select(name, CONTROL).unwrap().1, "control");
        let (allowed, other) = if name == "mosaic" { (NATIVE, FUSIONS) } else { (FUSIONS, NATIVE) };
        assert_eq!(Region::select(name, allowed).unwrap().1, "replay");
        for flags in ["", other, &format!("{allowed} {other}")] {
            assert_eq!(Region::select(name, flags), Err(allowed));
        }
    }
    assert_eq!(Region::select("unknown", CONTROL), Err("expected xla, triton, cutile or mosaic"));
}

#[test]
fn test_region_stage() {
    let (append, decode) = cache::definitions();
    let samples = samples();
    let types = input_types(&samples[0]);
    for region in [Region::Xla, Region::Triton, Region::CuTile, Region::Mosaic] {
        let stage = |inputs: Vec<_>| region.stage(&inputs, &append, &decode);
        let (outputs, _) = DomainTracingContext::<Session, XlaValue>::trace(stage, types.clone()).unwrap();
        assert_eq!(outputs, [types[0].clone(), types[1].clone(), types[6].clone()]);
    }
}

#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and a single GPU, and a region in `RYFT_KERNEL_REPLAY`"]
fn test_replay_on_cuda() {
    let name = env::var("RYFT_KERNEL_REPLAY").expect("set `RYFT_KERNEL_REPLAY` to xla, triton, cutile or mosaic");
    let flags = env::var("XLA_FLAGS").unwrap_or_default();
    let (region, mode) = Region::select(&name, &flags).unwrap_or_else(|expected| panic!("expected {expected}"));
    let policy = match (mode, region) {
        ("control", _) => "uncaptured",
        (_, Region::Triton | Region::CuTile) => "segmented",
        (_, Region::Xla | Region::Mosaic) => "eligible",
    };
    eprintln!("\nreplay_mode {name} {mode}");

    let mut launched = false;
    run_with_flags(region.backend(), &flags, |runner| {
        let samples = samples();
        let (append, decode) = cache::definitions();
        let called = if region == Region::Mosaic { vec![&append, &decode] } else { vec![&decode] };
        let binding = runner.binding_for(&called, KernelSchedule::default()).unwrap();
        let program = runner
            .compile_inputs("replay", input_types(&samples[0]), binding, |inputs| {
                region.stage(&inputs, &append, &decode)
            })
            .unwrap();
        exercise(&name, program, &samples, policy, &flags);
        launched = true;
    });
    assert!(launched, "enable the adapter of the selected region");
}
