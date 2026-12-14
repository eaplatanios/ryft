//! Compare static paged attention schedules with matched logical inputs and final outputs.
//!
//! Each shape is compiled once per backend and schedule. Lengths, page reuse and page permutations change
//! at runtime. The single-split control visits the same tokens in the same order but changes the points at
//! which the page maximum resets. Each layout therefore has its own scalar result.

use pretty_assertions::assert_eq;
use ryft_core::Typed;

use super::attention::fused_paged_decode;
use super::megakernel::schedules;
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

/// Returns a stable identifier for filtering shapes and joining profiler records to unprofiled runs.
pub(super) fn label(shape: Workload) -> String {
    format!("r{}g{}s{}n{}p{}", shape.rows(), shape.groups(), shape.splits(), shape.slots(), shape.page_size())
}

/// Builds a one-worker-per-group control and four split implementations with the same page arithmetic.
fn implementations(sample: &Sample, single: &Sample) -> [Case; 5] {
    let [query, keys, values, table, lengths] = &single.inputs[..] else { unreachable!() };
    let definition = fused_paged_decode::definition(
        &query.r#type(),
        &keys.r#type(),
        &values.r#type(),
        &table.r#type(),
        &lengths.r#type(),
    )
    .unwrap();
    let single = Case::new("single", definition, single.inputs.clone(), single.expected[3].clone());
    let guarded = decoder::<0>("guarded", vec![sample.clone()]);
    let [bounded, sequential, fused] = schedules(decoder::<1>("bounded", vec![sample.clone()]));
    [single, guarded, bounded, sequential, fused]
}

/// Builds a balanced cycle of invocation orders. Each round rotates the alternating low and high indices.
/// For odd counts the reflected orders balance the directed pairs of consecutive invocations.
pub(super) fn orders(count: usize, reverse: bool) -> Vec<Vec<usize>> {
    let rounds = if count.is_multiple_of(2) { count } else { 2 * count };
    (0..rounds)
        .map(|round| {
            let mut order = (0..count)
                .map(|index| {
                    let offset = if index % 2 == 0 { count - index / 2 } else { index.div_ceil(2) };
                    (offset + round) % count
                })
                .collect::<Vec<_>>();
            if (round >= count) != reverse {
                order.reverse();
            }
            order
        })
        .collect()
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

#[test]
fn test_orders() {
    for count in 2..=16 {
        for reverse in [false, true] {
            let cycle = orders(count, reverse);
            let repetitions = cycle.len() / count;
            let mut positions = vec![vec![0; count]; count];
            let mut pairs = vec![vec![0; count]; count];
            for order in cycle {
                for (position, &index) in order.iter().enumerate() {
                    positions[position][index] += 1;
                }
                for pair in order.windows(2) {
                    pairs[pair[0]][pair[1]] += 1;
                }
            }
            assert_eq!(positions, vec![vec![repetitions; count]; count]);
            for (index, row) in pairs.iter_mut().enumerate() {
                assert_eq!(row[index], 0);
                row[index] = repetitions;
            }
            assert_eq!(pairs, positions);
        }
    }
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_sweep_admission() {
    use super::adapters::{TritonResult, check_cutile, check_mosaic, check_triton};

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
    device::sweep();
}

/// Executes each shape in a fresh set of sessions, reusing resident inputs for all the paired rounds.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod device {
    use std::collections::HashSet;
    use std::env;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Typed};
    use ryft_kernels::KernelSchedule;
    use ryft_xla::KernelStagingContext;

    use super::super::attention_xla;
    use super::super::execution::{Backend, DeviceRunner, Program, run};
    use super::{Case, Pattern, SHAPES, Sample, Workload, compare_attention, implementations, label, orders};

    /// A reloaded program returning only the final normalized values.
    struct Candidate {
        /// Schedule identifier, independent of the order of measurement.
        name: String,

        /// Compiled program and its session.
        program: Program,

        /// Whether the page table and lengths use the single-split representation.
        single: bool,

        /// Number of explicit launches. Zero denotes the ordinary program whose fusion is chosen by XLA.
        launches: usize,
    }

    /// Runs both the adapters and the shapes in the requested direction. A filter that selects no workload or
    /// a run with no enabled CUDA adapter must not pass as a successful comparison.
    pub(super) fn sweep() {
        let Ok(direction) = env::var("RYFT_KERNEL_SWEEP") else { return };
        let reverse = match direction.as_str() {
            "forward" => false,
            "reverse" => true,
            _ => panic!("expected forward or reverse"),
        };
        let mut backends = [Backend::Triton, Backend::CuTile, Backend::Mosaic];
        let mut shapes = SHAPES;
        let mut patterns = Pattern::ALL;
        if reverse {
            backends.reverse();
            shapes.reverse();
            patterns.reverse();
        }
        let shape_filter = env::var("RYFT_KERNEL_SWEEP_SHAPE").ok();
        let pattern_filter = env::var("RYFT_KERNEL_SWEEP_PATTERN").ok();
        let patterns = patterns
            .into_iter()
            .filter(|pattern| pattern_filter.as_ref().is_none_or(|name| name == pattern.name()))
            .collect::<Vec<_>>();
        assert!(!patterns.is_empty(), "unrecognized pattern {pattern_filter:?}");
        let mut series = 0;
        for backend in backends {
            run(backend, |runner| {
                for shape in shapes {
                    let name = label(shape);
                    if shape_filter.as_ref().is_some_and(|selected| selected != &name) {
                        continue;
                    }
                    let cases = implementations(&shape.sample(Pattern::Empty), &shape.single_sample(Pattern::Empty));
                    let programs = compile(runner, &name, &cases);
                    for &pattern in &patterns {
                        measure(backend, shape, pattern, &programs, series, reverse);
                        series += 1;
                    }
                }
            });
        }
        assert!(series > 0, "enable a CUDA 13 adapter and select a registered shape, got {shape_filter:?}");
        eprintln!("sweep_series {series}");
    }

    /// Change one effective option at a time. Only Triton's pipeline depth applies to this page loop.
    /// cuTile and Mosaic ignore buffering depth and Triton rejects it.
    fn compile(runner: &DeviceRunner, shape: &str, cases: &[Case; 5]) -> Vec<Candidate> {
        let backend = runner.backend;
        eprintln!("sweep_config {backend:?} {shape} xla");
        let xla = runner.compile_program("xla", &cases[1], None, attention_xla::decode).unwrap();
        let mut programs = vec![Candidate { name: "xla".to_string(), program: xla, single: false, launches: 0 }];
        let mut configurations = HashSet::new();
        for (suffix, alternate, stages) in [("", false, 0), ("_alt", true, 0), ("_s1", false, 1), ("_s3", false, 3)] {
            if stages != 0 && !matches!(backend, Backend::Triton) {
                continue;
            }
            let schedule = match NonZeroUsize::new(stages) {
                None => KernelSchedule::default(),
                Some(stages) => KernelSchedule::default().with_pipeline_stages(stages),
            };
            let settings = match backend {
                Backend::Triton => {
                    let warps = if alternate { 8 } else { ryft_triton::kernels::Options::default().warp_count() };
                    let stages = schedule.pipeline_stages().map_or(2, NonZeroUsize::get);
                    format!("warps={warps} stages={stages} buffering=unsupported")
                }
                Backend::CuTile => {
                    let level =
                        if alternate { 2 } else { ryft_cuda::kernels::cutile::Options::default().optimization_level() };
                    format!("optimization={level} stages=compiler buffering=compiler")
                }
                Backend::Mosaic => {
                    let threads = if alternate { 64 } else { 32 };
                    format!("threads={threads} stages=unused buffering=ignored")
                }
            };
            for case in cases {
                // Keep the sequential scheduling control matched to the default bounded split worker.
                if (case.name == "sequential" && !suffix.is_empty()) || (case.name == "single" && stages != 0) {
                    continue;
                }
                let name = format!("{}{suffix}", case.name);
                eprintln!("sweep_config {backend:?} {shape} {name} {settings}");
                let binding = match runner.binding(case, schedule, alternate) {
                    Ok(binding) => binding,
                    Err(error) if !suffix.is_empty() => {
                        eprintln!("sweep_reject {backend:?} {shape} {name} {error}");
                        continue;
                    }
                    Err(error) => panic!("{backend:?} {shape} {name} admission failed, {error}"),
                };
                if !configurations.insert((case.name, binding.configuration().to_owned())) {
                    eprintln!("sweep_reject {backend:?} {shape} {name} duplicate compiler configuration");
                    continue;
                }
                let program = runner
                    .compile_program(&name, case, Some(binding), |inputs| {
                        let context = inputs[0].context();
                        let outputs = context.stage_kernel(&case.definition, &inputs)?;
                        match &case.merge {
                            Some(merge) => context.stage_kernel(merge, &outputs),
                            None => Ok(outputs),
                        }
                    })
                    .unwrap_or_else(|error| panic!("{backend:?} {shape} {name} compilation failed, {error}"));
                programs.push(Candidate {
                    name,
                    program,
                    single: case.name == "single",
                    launches: if case.merge.is_some() { 2 } else { 1 },
                });
            }
        }
        programs
    }

    /// Bracket the resident calls with two reads of a uniquely sized buffer. The trace can match kernels
    /// to the logged order without adding an event or transfer between consecutive invocations.
    fn measure(
        backend: Backend,
        shape: Workload,
        pattern: Pattern,
        programs: &[Candidate],
        series: usize,
        reverse: bool,
    ) {
        let id = format!("{backend:?} {} {}", label(shape), pattern.name());
        let samples = [shape.sample(pattern), shape.single_sample(pattern)];
        let inputs = samples.each_ref().map(|sample| programs[0].program.upload(sample));
        let validate = || {
            for candidate in programs {
                let index = usize::from(candidate.single);
                let name = &candidate.name;
                let (outputs, _) = candidate.program.invoke(&inputs[index]);
                let [output] = &outputs[..] else { panic!("expected one output from {name}") };
                let expected = &samples[index].expected[3];
                assert_eq!(output.data_type(), expected.r#type().data_type());
                assert_eq!(output.r#type().static_dimensions(), expected.r#type().static_dimensions());
                compare_attention(name, &output.copy_to_host_bytes().unwrap(), expected);
            }
            for (Sample { inputs: originals, .. }, buffers) in samples.iter().zip(&inputs) {
                for (index, (input, original)) in buffers.iter().zip(originals).enumerate() {
                    assert!(
                        input.copy_to_host_bytes().unwrap() == original.storage_bytes(),
                        "{id} changed input {index}"
                    );
                }
            }
        };
        eprintln!("sweep_lengths {id} {:?}", shape.lengths(pattern));
        validate();

        let cycle = orders(programs.len(), reverse);
        let warmups = 2 * cycle.len();
        let rounds = 32usize.div_ceil(cycle.len()) * cycle.len();
        let names = programs.iter().map(|candidate| &candidate.name).collect::<Vec<_>>();
        let counts = programs.iter().map(|candidate| candidate.launches).collect::<Vec<_>>();
        let sentinel = Array::vector(vec![0u32; 257 + series]).unwrap();
        let bytes = sentinel.storage_bytes().len();
        let marker = programs[0].program.upload_inputs(&[sentinel]);
        let mut times = vec![vec![0u128; rounds]; programs.len()];
        eprintln!("sweep_begin {id} {rounds} {warmups} {names:?}");
        eprintln!("sweep_order {id} {cycle:?}");
        eprintln!("sweep_marker {id} {bytes} {counts:?}");
        assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), bytes);
        for round in 0..warmups + rounds {
            for &index in &cycle[round % cycle.len()] {
                let candidate = &programs[index];
                let (_, elapsed) = candidate.program.invoke(&inputs[usize::from(candidate.single)]);
                if round >= warmups {
                    times[index][round - warmups] = elapsed.as_nanos();
                }
            }
        }
        assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), bytes);
        eprintln!("sweep_end {id}");
        for (name, samples) in names.into_iter().zip(times) {
            eprintln!("sweep_ns {id} {name} {samples:?}");
        }
        validate();
    }
}
