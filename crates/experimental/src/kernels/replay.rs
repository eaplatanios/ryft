//! Qualify XLA command buffers on a fixed sequence of stateful cache updates in a fresh, serial process.
//!
//! An ordinary append and output weighting surround the Triton and cuTile attention calls. Only XLA fusions
//! may enter command buffers in these sessions. The native Mosaic test also stages the append as a custom
//! call, leaving command-buffer compatibility to PJRT's own handler. No graph stores a Ryft launcher handle.
//! Check the device trace separately. Selecting commands for capture does not establish that any graph ran.

use std::collections::HashSet;
use std::env;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use ryft::bf16;
use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayIrType, ArrayType, CompilationTracer, DataType, DomainTracingContext, Mul, ParameterProjection,
    ProgramError, Typed,
};
use ryft_kernels::{KernelCallContext, KernelDefinition, KernelSchedule};
use ryft_xla::{Array as XlaArray, Session, Value as XlaValue};
use serde_json::json;

use super::attention_xla;
use super::cache::{self, STEPS, Step, TABLE};
use super::execution::{Backend, DeviceRunner, Program, run};
use super::qualification::{Sample, compare_attention};

/// A control run disables every command type. Use an exact allowlist so additional flags cannot enable
/// capture of the Ryft CUDA launcher or alter the comparison after validation.
const CONTROL: &str = "--xla_gpu_enable_command_buffer=";

/// Supported ordinary segments around the CUDA launcher.
const FUSIONS: &str = "--xla_gpu_enable_command_buffer=FUSION --xla_gpu_graph_min_graph_size=1";

/// Only the native Mosaic process may ask the plugin to record eligible custom calls.
const NATIVE: &str = "--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL --xla_gpu_graph_min_graph_size=1";

/// A separate process selects exactly one region and command policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    /// Use the same client as the native Mosaic control without any compiler binding.
    Xla,

    /// Surround the uncaptured Triton attention call with ordinary XLA work.
    Triton,

    /// Surround the uncaptured cuTile attention call with ordinary XLA work.
    CuTile,

    /// Allow both native Mosaic calls to use the plugin's own support for command buffers.
    Mosaic,
}

impl Region {
    /// Validate the command policy before creating the PJRT client or initializing a runtime provider.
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

    /// Selects the existing CUDA 13 adapter switch for this process.
    fn backend(self) -> Backend {
        match self {
            Self::Xla | Self::Mosaic => Backend::Mosaic,
            Self::Triton => Backend::Triton,
            Self::CuTile => Backend::CuTile,
        }
    }

    /// Keep the two updated buffers and the weighted context at the same boundary for every region.
    fn stage(
        self,
        inputs: Vec<CompilationTracer<Session>>,
        append: &KernelDefinition,
        decode: &KernelDefinition,
    ) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
        check_count!("input", inputs, 10, ProgramError);
        let context = inputs[0].context();
        let mut pools = if self == Self::Mosaic {
            context.call_kernel(append, &inputs[..6])?
        } else {
            cache::ordinary_append(&inputs[..6])?
        };
        let attention =
            vec![inputs[6].clone(), pools[0].clone(), pools[1].clone(), inputs[7].clone(), inputs[8].clone()];
        let mut output = if self == Self::Xla {
            attention_xla::decode(attention)?
        } else {
            context.call_kernel(decode, &attention)?
        };
        output.push(inputs[9].clone());
        let output = output.project_parameters::<ArrayType>()?;
        pools.push(output[0].mul(&output[1])?.into_value());
        Ok(pools)
    }

    /// Admission, staging, lowering, compilation and reload precede the first capture window.
    fn compile(self, runner: &DeviceRunner, types: Vec<ArrayIrType>) -> Program {
        let (append, decode) = cache::definitions();
        let schedule = KernelSchedule::default();
        let binding = match self {
            Self::Xla => None,
            Self::Triton | Self::CuTile => Some(runner.binding_for(&[&decode], schedule, false).unwrap()),
            Self::Mosaic => Some(runner.binding_for(&[&append, &decode], schedule, false).unwrap()),
        };
        runner
            .compile_inputs("replay", types, binding, None, |inputs| self.stage(inputs, &append, &decode))
            .unwrap()
    }
}

/// Two generations change the token values and per-channel weights. Powers of two preserve the BF16
/// rounding contract. Each four-call chain starts from the same immutable prefix and consumes its own
/// previous pool outputs. Reusing a retired tail changes a page number as well as the lengths.
fn samples() -> Vec<Sample> {
    let mut result = Vec::new();
    for generation in 0..2 {
        let mut state = cache::initial_state();
        let weights = (0..128)
            .map(|channel| bf16::from_f32(if (generation + channel) % 2 == 0 { 2.0 } else { -0.5 }))
            .collect::<Vec<_>>();
        for (index, (lengths, active)) in STEPS.into_iter().enumerate() {
            let mut table = TABLE;
            if index == STEPS.len() - 1 {
                table[0][1] = 3;
            }
            let step = Step::new(table, lengths, active).unwrap();
            let mut sample = step.sample(&state, index + generation * STEPS.len());
            state = [sample.expected[0].clone(), sample.expected[1].clone()];
            let output = &sample.expected[2];
            let values = output
                .elements::<bf16>()
                .unwrap()
                .into_iter()
                .zip(weights.iter().cycle())
                .map(|(value, &weight)| bf16::from_f32(value.to_f32() * weight.to_f32()))
                .collect::<Vec<_>>();
            sample.inputs.push(Array::vector(weights.clone()).unwrap());
            sample.expected[2] = Array::from_elements(output.r#type().into_owned(), &values).unwrap();
            result.push(sample);
        }
    }
    result
}

/// All ten inputs, including page metadata and weights, remain executable parameters.
fn input_types(sample: &Sample) -> Vec<ArrayIrType> {
    sample.inputs.iter().map(|array| ArrayIrType::Array(array.r#type().into_owned())).collect()
}

/// Validate metadata, both entire pools including poison bytes, and every weighted query channel.
fn check(outputs: &[XlaArray], sample: &Sample) {
    assert_eq!(outputs.len(), 3);
    for (index, (array, expected)) in outputs.iter().zip(&sample.expected).enumerate() {
        assert_eq!(array.data_type(), DataType::BF16);
        assert_eq!(array.r#type().static_dimensions(), expected.r#type().static_dimensions());
        let bytes = array.copy_to_host_bytes().unwrap();
        if index < 2 {
            cache::check_bytes(&bytes, expected);
        } else {
            compare_attention("replay", &bytes, expected);
        }
    }
}

/// Distinct readback lengths separate first use, warmup and steady execution in the CUDA trace.
fn exercise(name: &str, program: Program, samples: &[Sample], compile: Duration, policy: &str, flags: &str) {
    let placement = Instant::now();
    let resident = samples
        .iter()
        .enumerate()
        .map(|(index, sample)| {
            let start = if index.is_multiple_of(STEPS.len()) { 0 } else { 2 };
            program.upload_inputs(&sample.inputs[start..])
        })
        .collect::<Vec<_>>();
    let session = resident[0][0].session();
    let placement = placement.elapsed();
    let mut arguments = Vec::with_capacity(40);
    let mut invocations = Vec::with_capacity(40);
    let mut retained_bytes = 0;
    eprintln!("replay_scratch {name} {}", program.scratch_bytes());
    cache::report_memory("replay inputs", session);
    let first = &resident[0];
    let second = &resident[STEPS.len()];
    assert!(first.iter().zip(second).all(|(a, b)| cache::address(a) != cache::address(b)));
    for (phase, words, calls) in [("validation", 257, 4), ("warmup", 258, 4), ("measured", 259, 32)] {
        let marker = program.upload_inputs(&[Array::vector(vec![0u32; words]).unwrap()]);
        let bytes = 4 * words;
        let mark = || assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), bytes);
        let mut results = Vec::<Vec<XlaArray>>::with_capacity(calls);
        let mut times = Vec::with_capacity(calls);
        let offset = if phase == "warmup" { STEPS.len() } else { 0 };
        eprintln!("replay_begin {name} {phase} {bytes} {calls}");
        mark();
        for index in 0..calls {
            let binding = Instant::now();
            let step = (index + offset) % samples.len();
            let mut inputs = Vec::with_capacity(10);
            if !step.is_multiple_of(STEPS.len()) {
                inputs.extend_from_slice(&results[index - 1][..2]);
            }
            inputs.extend_from_slice(&resident[step]);
            arguments.push(binding.elapsed().as_nanos());
            let (outputs, elapsed) = program.invoke(&inputs);
            times.push(elapsed.as_nanos());
            if phase == "validation" {
                check(&outputs, &samples[step]);
            }
            results.push(outputs);
        }
        mark();
        eprintln!("replay_end {name} {phase}");
        eprintln!("replay_ns {name} {phase} {times:?}");
        invocations.extend(times);
        // Keep every result live until its check. This forces address changes without adding any transfers
        // to the warmup or measured windows. Report the corresponding retention separately from graph memory.
        cache::report_memory(&format!("replay {phase} retained"), session);
        let mut addresses = HashSet::new();
        let mut retained = 0;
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
        if phase == "measured" {
            retained_bytes = retained;
        }
        drop(results);
        cache::report_memory(&format!("replay {phase} released"), session);
    }

    // Reject an incomplete generation without changing state. Then discard the program handle while a valid
    // execution owns its completion, inputs and graph. The caller cannot publish the replacement until it waits.
    let failure = program.submit(first[..9].to_vec()).r#await().err();
    assert_eq!(failure, Some(ProgramError::InvalidInputCount { expected: 10, actual: 9 }.into()));
    let start = Instant::now();
    let pending = program.submit(first.clone());
    drop(program);
    let outputs = pending.r#await().unwrap();
    let drain = start.elapsed();
    eprintln!("replay_drain_ns {name} {}", drain.as_nanos());
    let outputs = outputs
        .into_iter()
        .map(|output| {
            let XlaValue::Array(array) = output else { panic!("expected an array") };
            array
        })
        .collect::<Vec<_>>();
    check(&outputs, &samples[0]);
    for (buffers, sample) in resident.iter().zip(samples) {
        let start = sample.inputs.len() - buffers.len();
        for (actual, expected) in buffers.iter().zip(&sample.inputs[start..]) {
            cache::check_bytes(&actual.copy_to_host_bytes().unwrap(), expected);
        }
    }
    drop(outputs);
    cache::report_memory("replay after executable release", session);
    // Binding measures the host argument list. Graph creation and any address patching inside PJRT
    // are included in the observed calls. The trace determines which commands actually replayed.
    let cost = json!({
        "policy": policy,
        "flags": flags,
        "compile_ns": compile.as_nanos(),
        "placement_ns": placement.as_nanos(),
        "argument_ns": arguments,
        "first_ns": &invocations[..4],
        "warmup_ns": &invocations[4..8],
        "steady_ns": &invocations[8..],
        "retained_bytes": retained_bytes,
        "drain_ns": drain.as_nanos(),
    });
    eprintln!("replay_cost {name} {cost}");
}

#[test]
fn test_region_select() {
    for name in ["xla", "triton", "cutile", "mosaic"] {
        assert_eq!(Region::select(name, CONTROL).unwrap().1, "control");
        let flags = if name == "mosaic" { NATIVE } else { FUSIONS };
        assert_eq!(Region::select(name, flags).unwrap().1, "replay");
        assert_eq!(Region::select(name, ""), Err(flags));
        assert_eq!(Region::select(name, &format!("{flags} {NATIVE}")), Err(flags));
    }
    for name in ["triton", "cutile", "xla"] {
        assert_eq!(Region::select(name, NATIVE), Err(FUSIONS));
    }
    assert_eq!(Region::select("unknown", CONTROL), Err("expected xla, triton, cutile or mosaic"));
}

#[test]
fn test_region_stage() {
    let (append, decode) = cache::definitions();
    let samples = samples();
    let first = &samples[0];
    assert_ne!(first.inputs[9], samples[STEPS.len()].inputs[9]);
    assert_ne!(first.inputs[7], samples[STEPS.len() - 1].inputs[7]);
    assert_ne!(first.expected[2], samples[STEPS.len()].expected[2]);
    let types = input_types(first);
    for region in [Region::Xla, Region::Triton, Region::CuTile, Region::Mosaic] {
        let stage = |inputs| region.stage(inputs, &append, &decode);
        let (outputs, _) = DomainTracingContext::<Session, XlaValue>::trace(stage, types.clone()).unwrap();
        assert_eq!(outputs, [types[0].clone(), types[1].clone(), types[6].clone()]);
        assert_eq!(stage(Vec::new()).unwrap_err(), ProgramError::InvalidInputCount { expected: 10, actual: 0 });
    }
}

#[test]
fn test_replay_on_cuda() {
    let Ok(name) = env::var("RYFT_KERNEL_REPLAY") else { return };
    let flags = env::var("XLA_FLAGS").unwrap_or_default();
    let (region, mode) = Region::select(&name, &flags).unwrap_or_else(|expected| panic!("expected {expected}"));
    eprintln!("\nreplay_mode {name} {mode}");
    let mut launched = false;
    run(region.backend(), |runner| {
        let samples = samples();
        let start = Instant::now();
        let program = region.compile(runner, input_types(&samples[0]));
        let compile = start.elapsed();
        let policy = match (mode, region) {
            ("control", _) => "uncaptured",
            (_, Region::Triton | Region::CuTile) => "segmented",
            (_, Region::Xla | Region::Mosaic) => "eligible",
        };
        exercise(&name, program, &samples, compile, policy, &flags);
        launched = true;
    });
    assert!(launched, "enable the selected CUDA 13 adapter switch");
}
