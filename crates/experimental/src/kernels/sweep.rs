//! Compare static paged attention schedules with matched logical inputs and final outputs.
//!
//! Each shape is compiled once per backend and schedule. Lengths, page reuse and page permutations change
//! at runtime. The single-split control visits the same tokens in the same order but changes the points at
//! which the page maximum resets. Each layout therefore has its own scalar result.

use pretty_assertions::assert_eq;
use ryft_core::Typed;

use super::megakernel::{fused, schedules};
use super::qualification::{Case, Sample, compare_attention, decoder};
use super::workloads::{Pattern, Workload};

/// Include one worker, a non-power-of-two row count, an eight-group baseline and a pair differing only in
/// the number of rows. Four physical split lanes allow zero through four live splits without changing the ABI.
const SHAPES: [Workload; 7] = [
    Workload::new(1, 1, 2, 3, 16),
    Workload::new(1, 8, 2, 2, 16),
    Workload::new(3, 2, 4, 1, 64),
    Workload::new(1, 8, 4, 4, 32),
    Workload::new(4, 8, 4, 4, 32),
    Workload::new(8, 8, 4, 2, 16),
    Workload::new(4, 3, 3, 3, 32),
];

/// Distinguish configurations in compiler diagnostics.
pub(super) fn label(shape: Workload) -> String {
    format!("r{}g{}s{}n{}p{}", shape.rows(), shape.groups(), shape.splits(), shape.slots(), shape.page_size())
}

/// Builds a one-worker-per-group control and four split implementations with the same page arithmetic.
fn implementations(sample: &Sample, single: &Sample) -> [Case; 5] {
    let (single, _) = fused("single", std::slice::from_ref(single));
    let guarded = decoder::<0>("guarded", vec![sample.clone()]);
    let [bounded, sequential, fused] = schedules(decoder::<1>("bounded", vec![sample.clone()]));
    [single, guarded, bounded, sequential, fused]
}

#[test]
fn test_sweep_shapes() {
    let names = SHAPES.map(label);
    let mut live = [false; 5];
    for (index, shape) in SHAPES.into_iter().enumerate() {
        assert!(!names[..index].contains(&names[index]));
        let lengths = shape.lengths(Pattern::Skewed);
        for row in lengths.chunks_exact(shape.splits()) {
            live[row.iter().filter(|&&length| length > 0).count()] = true;
        }
        let cases = implementations(&shape.sample(Pattern::Empty), &shape.single_sample(Pattern::Empty));
        for case in cases {
            case.definition.verify().unwrap();
            let workers = shape.rows() * shape.groups();
            let parallel = if matches!(case.name, "bounded" | "guarded") { workers * shape.splits() } else { workers };
            assert_eq!(case.definition.operation().grid().parallel_count(), Some(parallel), "{}", case.name);
            if let Some(merge) = case.merge {
                merge.verify().unwrap();
                assert_eq!(merge.operation().grid().parallel_count(), Some(workers * 4));
            }
        }
    }
    assert_eq!(live, [true; 5]);
}

#[test]
fn test_sweep_on_host() {
    // Keep the interpreted cases small. Exercise four split lanes and all three page widths across two
    // independent query groups, a partial page and the entirely empty worker.
    for (shape, pattern) in [
        (Workload::new(1, 1, 2, 1, 64), Pattern::Empty),
        (Workload::new(1, 1, 4, 1, 32), Pattern::Full),
        (Workload::new(3, 2, 4, 1, 16), Pattern::Skewed),
        (Workload::new(3, 2, 4, 1, 16), Pattern::Permuted),
        (Workload::new(1, 1, 3, 3, 16), Pattern::Rescale),
    ] {
        let cases = implementations(&shape.sample(pattern), &shape.single_sample(pattern));
        for case in cases {
            let sample = &case.samples[0];
            let mut outputs = case.definition.interpret(sample.inputs.clone(), 1024).unwrap();
            if let Some(merge) = case.merge {
                outputs.extend(merge.interpret(outputs.clone(), 1024).unwrap());
            }
            assert_eq!(outputs.len(), sample.expected.len());
            for (output, expected) in outputs.iter().zip(&sample.expected) {
                assert_eq!(output.r#type(), expected.r#type());
                compare_attention(case.name, &output.logical_bytes(), expected);
            }
        }
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_sweep_admission() {
    use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};

    for shape in SHAPES {
        let cases = implementations(&shape.sample(Pattern::Empty), &shape.single_sample(Pattern::Empty));
        for case in cases {
            let name = format!("{} {}", label(shape), case.name);
            // The two split workers and the sequential control share one merge for this shape.
            let merge = case.merge.as_ref().filter(|_| case.name == "bounded");
            for definition in std::iter::once(&case.definition).chain(merge) {
                let kernel = definition.verify().unwrap();
                check_mosaic(&name, &kernel);
                check_cutile(&name, &kernel);
                assert!(!matches!(check_triton(&name, &kernel), TritonResult::MissingBarrier));
            }
        }
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_sweep_on_cuda() {
    use ryft_kernels::KernelSchedule;

    use super::execution::{Backend, run};
    use super::megakernel::{compile, decode};

    if std::env::var("RYFT_KERNEL_SWEEP").as_deref() != Ok("1") {
        return;
    }
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            for shape in SHAPES {
                let cases = implementations(&shape.sample(Pattern::Empty), &shape.single_sample(Pattern::Empty));
                let programs = compile(runner, &cases[1..]);
                let single = &cases[0];
                let binding = runner.binding(single, KernelSchedule::default(), false).unwrap();
                let program = runner
                    .compile_program(single.name, single, Some(binding), |inputs| decode(single, inputs))
                    .unwrap();

                // Changing the split boundary changes the points at which weights are rounded.
                for pattern in Pattern::ALL {
                    let split = shape.sample(pattern);
                    for (name, program) in &programs {
                        program.check_attention(name, &split.inputs, &split.expected[3]);
                    }
                    let sample = shape.single_sample(pattern);
                    program.check_attention(single.name, &sample.inputs, &sample.expected[3]);
                }
            }
            launched = true;
        });
    }
    assert!(launched, "enable a CUDA 13 adapter for the attention sweep");
}
