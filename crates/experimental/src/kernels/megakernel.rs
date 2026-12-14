//! A finite, statically assigned decode region. Hold the input layouts, page arithmetic and final output fixed
//! while varying how workers divide the splits and whether they materialize partial results.

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use std::env;

use pretty_assertions::assert_eq;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_core::{CompilationTracer, ProgramError};
use ryft_core::{Operation, TypeIdentityRenaming, Typed};
use ryft_kernels::{Grid, GridExecution, KernelCallOperation, KernelDefinition};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_kernels::{KernelCallContext, KernelSchedule};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use ryft_xla::Session;

use super::attention::fused_paged_decode;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::attention_xla;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::execution::{Backend, DeviceRunner, Program, run};
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::qualification::compare_attention;
use super::qualification::{Case, Sample, attention, pages};

/// Builds the original two-split comparison with one extra sample whose first split is empty.
pub(super) fn implementations(size: usize) -> [Case; 3] {
    schedules(parallel(size))
}

/// The split and merge pair shares its page tables and expected final outputs with the fused worker.
pub(super) fn parallel(size: usize) -> Case {
    let mut parallel = attention::<1>(size);
    parallel.name = "parallel";
    parallel.samples.push(pages(size, [0, size]));
    parallel
}

/// The sequential control changes only the order of the split axis. It still writes the three intermediate
/// arrays and uses the same merge. The fused worker keeps the split state local and normalizes once.
pub(super) fn schedules(parallel: Case) -> [Case; 3] {
    let operation = parallel.definition.operation();
    let mut axes = operation.grid().axes().to_vec();
    let split = operation.grid().axis_index_by_name("split").unwrap();
    axes[split] = axes[split].clone().with_execution(GridExecution::Sequential);
    let call = KernelCallOperation::new(Grid::new(axes).unwrap(), operation.parameters().to_vec()).unwrap();
    // A new call has fresh grid coordinate identities. Bind them to the coordinates in the original body.
    let mut renaming = TypeIdentityRenaming::new();
    for (new, old) in call.coordinate_types().iter().zip(operation.coordinate_types()) {
        renaming.insert(new.variable().unwrap().clone(), old.variable().unwrap().clone()).unwrap();
    }
    let call = call.rename_type_identities(&renaming).unwrap();
    let sequential = Case {
        name: "sequential",
        definition: KernelDefinition::new(call, parallel.definition.body().clone()).unwrap(),
        merge: parallel.merge.clone(),
        samples: parallel.samples.clone(),
    };
    let (fused, _) = fused("fused", &parallel.samples);
    [parallel, sequential, fused]
}

/// Bind the fused signature once for both direct calls and whole-region comparisons.
pub(super) fn fused(name: &'static str, samples: &[Sample]) -> (Case, fused_paged_decode::Binder) {
    let [query, keys, values, table, lengths] = &samples[0].inputs[..] else { unreachable!() };
    let (definition, binder) = fused_paged_decode::specialize(
        &query.r#type(),
        &keys.r#type(),
        &values.r#type(),
        &table.r#type(),
        &lengths.r#type(),
    )
    .unwrap();
    let fused = Case {
        name,
        definition,
        merge: None,
        samples: samples
            .iter()
            .map(|sample| Sample { inputs: sample.inputs.clone(), expected: vec![sample.expected[3].clone()] })
            .collect(),
    };
    (fused, binder)
}

#[test]
fn test_implementations() {
    for size in [16, 32, 64] {
        let cases = implementations(size);
        let [parallel, sequential, fused] = &cases;
        assert_eq!(parallel.definition.body().to_string(), sequential.definition.body().to_string());
        assert_ne!(parallel.definition.semantic_key().unwrap(), sequential.definition.semantic_key().unwrap());
        assert_eq!(fused.definition.operation().grid().axes().len(), 2);
        assert_eq!(fused.definition.operation().output_types().len(), 1);
        for case in cases {
            case.check();
        }
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_compiler_admission() {
    for size in [16, 32, 64] {
        // The existing qualification suite covers the parallel kernel and the shared merge.
        for case in implementations(size).into_iter().skip(1) {
            let kernel = case.definition.verify().unwrap();
            check_mosaic(case.name, &kernel);
            check_cutile(case.name, &kernel);
            assert!(!matches!(check_triton(case.name, &kernel), TritonResult::MissingBarrier));
        }
    }
}

/// Expose only normalized attention as the public result. Returning the partial arrays would bias measurements
/// against the two-kernel implementation. The separate qualification suite checks those values.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
pub(super) fn decode(
    case: &Case,
    inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    let context = inputs[0].context();
    let outputs = context.call_kernel(&case.definition, &inputs)?;
    match &case.merge {
        Some(merge) => context.call_kernel(merge, &outputs),
        None => Ok(outputs),
    }
}

/// Compile the same final-output-only programs for numerical qualification and host timeline measurements.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
pub(super) fn compile(runner: &DeviceRunner, cases: &[Case; 3]) -> Vec<(&'static str, Program)> {
    let mut programs = vec![("xla", runner.compile_program("xla", &cases[0], None, attention_xla::decode).unwrap())];
    for case in cases {
        let binding = runner.binding(case, KernelSchedule::default(), false).unwrap();
        let program = runner.compile_program(case.name, case, Some(binding), |inputs| decode(case, inputs)).unwrap();
        programs.push((case.name, program));
    }
    programs
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_decode_on_cuda() {
    let measure = env::var("RYFT_KERNEL_COMPARE_MEGAKERNELS").as_deref() == Ok("1");
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            for size in [16, 32, 64] {
                let cases = implementations(size);
                let programs = compile(runner, &cases);
                for sample in &cases[2].samples {
                    let lengths = sample.inputs[4].elements::<u32>().unwrap();
                    eprintln!("decode {backend:?} size {size} lengths {lengths:?}");
                    let inputs = programs.iter().map(|(_, program)| program.upload(sample)).collect::<Vec<_>>();
                    let validate = || {
                        for ((name, program), inputs) in programs.iter().zip(&inputs) {
                            let (outputs, _) = program.invoke(inputs);
                            let [output] = &outputs[..] else { panic!("expected one output from {name}") };
                            let expected = &sample.expected[0];
                            assert_eq!(output.data_type(), expected.r#type().data_type());
                            assert_eq!(output.r#type().static_dimensions(), expected.r#type().static_dimensions());
                            compare_attention(name, &output.copy_to_host_bytes().unwrap(), expected);
                            for (input, original) in inputs.iter().zip(&sample.inputs) {
                                assert_eq!(input.copy_to_host_bytes().unwrap(), original.logical_bytes(), "{name}");
                            }
                        }
                    };
                    validate();
                    launched = true;
                    if measure {
                        // Each implementation appears once in each position and follows every other one once
                        // per cycle. Warm all four, then retain raw paired samples for repeated-run comparisons.
                        let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
                        let mut times = [const { Vec::new() }; 4];
                        for round in 0..68 {
                            for index in orders[round % orders.len()] {
                                let (_, elapsed) = programs[index].1.invoke(&inputs[index]);
                                if round >= orders.len() {
                                    times[index].push(elapsed.as_nanos());
                                }
                            }
                        }
                        for ((name, _), mut samples) in programs.iter().zip(times) {
                            eprintln!("decode_ns {backend:?} {size} {lengths:?} {name} {samples:?}");
                            samples.sort_unstable();
                            let median = (samples[31] + samples[32]) / 2;
                            eprintln!("decode {name} n=64 median {median} ns p95 {} ns", samples[60]);
                        }
                    }
                    validate();
                }
            }
        });
    }
    assert!(!measure || launched, "enable a CUDA 13 adapter for the megakernel comparison");
}
