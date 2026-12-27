//! Measures how the reduction length affects a tiled matrix product. Each program multiplies one pair of matrices. Only
//! the left operand is prefetched. The right operand and accumulation order are fixed.

use std::env;
use std::num::NonZeroUsize;

use serde_json::{Value, json};

use ryft::kernels::{KernelCallContext, KernelCompilationError, KernelCompiler};
use ryft::mosaic::kernels::gpu::{Compiler, Error, Options};
use ryft::xla::Array as DeviceArray;

use super::execution::{Backend, DeviceRunner, Program, run, sample_digest};
use super::qualification::Sample;

use self::products::{Variant, sample, variants};

pub mod products;

/// Check the result and every resident input bit for bit, including signed zeros.
pub(super) fn check_product(program: &Program, inputs: &[DeviceArray], sample: &Sample) {
    let (outputs, _) = program.invoke(inputs);
    let [output] = outputs.as_slice() else { panic!("expected one product") };
    let [expected] = sample.expected() else { unreachable!() };
    assert!(output.copy_to_host_bytes().unwrap() == expected.storage_bytes(), "incorrect matrix product");
    assert_eq!(inputs.len(), sample.inputs().len());
    for (actual, original) in inputs.iter().zip(sample.inputs()) {
        assert!(actual.copy_to_host_bytes().unwrap() == original.storage_bytes(), "matrix input changed");
    }
}

/// Compile and reload each candidate once. A reverse run reverses compilation and call order.
fn measure<const TILES: usize>(runner: &DeviceRunner, reverse: bool) {
    let batches = 1024;
    let samples = [false, true].map(|tail| {
        let (inputs, expected) = sample(batches, TILES, tail);
        Sample::new(inputs, vec![expected])
    });
    let digest = sample_digest(&samples);
    let mut variants = variants::<TILES>(samples[0].inputs());
    if reverse {
        variants.reverse();
    }

    let target = runner.mosaic_target();
    let programs = variants
        .into_iter()
        .filter_map(|Variant { name, definition, window, stages, schedule }| {
            let kernel = definition.verify().unwrap();
            let requested_depth = schedule.buffering_depth().map_or(0, NonZeroUsize::get);

            let compiled = match Compiler.compile(&kernel, &target, &Options::default(), &schedule) {
                Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                    if window == TILES && TILES >= 32 && required > maximum =>
                {
                    let limit = json!({
                        "tiles": TILES, "batches": batches, "variant": name, "reverse": reverse,
                        "window": window, "stages": stages, "requested_depth": requested_depth,
                        "required": required, "maximum": maximum,
                    });
                    eprintln!("\nmatrix_limit {limit}");
                    return None;
                }
                result => result.unwrap(),
            };

            let report = Compiler.report(&kernel, &target, &Options::default(), &schedule);
            let depth = report.effective_schedule().buffering_depth().map_or(0, NonZeroUsize::get);
            let binding = runner.binding_for(&[&definition], schedule).unwrap();
            let program = runner
                .compile_inputs(name, definition.operation().input_types(), binding, |inputs| {
                    inputs[0].context().call_kernel(&definition, &inputs)
                })
                .unwrap();

            // Count the predicate and body of each loop once regardless of its trip count.
            let instructions: usize =
                definition.body().regions().iter().map(|region| region.instructions().len()).sum();

            let record = json!({
                "tiles": TILES, "batches": batches, "variant": name, "window": window, "stages": stages,
                "requested_depth": requested_depth, "depth": depth, "instructions": instructions,
                "samples_sha256": digest,
                "module_bytes": compiled.module().len(), "shared_bytes": compiled.shared_memory_bytes(),
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
                "reverse": reverse, "poll_ns": null,
            });

            Some((program, &samples, record))
        })
        .collect::<Vec<_>>();

    measure_products("matrix_scale", programs);
}

/// Upload each program's inputs in its own layout and alternate the first resident program in each round. Check each
/// result before and after timing, then replace every input and check the same executable again.
pub(super) fn measure_products(name: &str, programs: Vec<(Program, &[Sample; 2], Value)>) {
    assert!(!programs.is_empty());
    let programs = programs
        .into_iter()
        .map(|(program, samples, record)| {
            let inputs = program.upload_inputs(samples[0].inputs());
            check_product(&program, &inputs, &samples[0]);
            (program, inputs, samples, record)
        })
        .collect::<Vec<_>>();

    let mut times = vec![Vec::with_capacity(32); programs.len()];
    for round in 0..36 {
        for offset in 0..programs.len() {
            let index = (round + offset) % programs.len();
            let (program, inputs, _, _) = &programs[index];
            let (_, elapsed) = program.invoke(inputs);
            if round >= 4 {
                times[index].push(elapsed.as_nanos());
            }
        }
    }

    for (program, inputs, samples, _) in &programs {
        check_product(program, inputs, &samples[0]);
    }

    for ((program, _, samples, mut record), times) in programs.into_iter().zip(times) {
        let replacement = program.upload_inputs(samples[1].inputs());
        check_product(&program, &replacement, &samples[1]);
        record["host_ns"] = json!(times);
        eprintln!("\n{name} {record}");
    }
}

#[test]
fn test_scaling_on_cuda() {
    let order = env::var("RYFT_KERNEL_MATRIX_SCALE").expect("missing matrix measurement order");
    let reverse = match order.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected `forward` or `reverse`"),
    };

    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        measure::<2>(runner, reverse);
        measure::<4>(runner, reverse);
        measure::<8>(runner, reverse);
        measure::<16>(runner, reverse);
        measure::<24>(runner, reverse);
        measure::<32>(runner, reverse);
        launched = true;
    });
    assert!(launched, "enable RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 for matrix timings");
}
