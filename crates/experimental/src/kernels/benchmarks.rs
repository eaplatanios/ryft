//! Opt-in paired measurements. The benchmark checks each candidate before collecting synchronized host timings.

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::num::NonZeroUsize;
use std::time::Duration;

use ryft_kernels::KernelSchedule;

use super::execution::{Backend, DeviceRunner, Timings, run};
use super::kernel_cases;
use super::qualification::{Case, attention, cases};

/// Sorted samples are reported as the median and the observed range. The odd sample count gives an exact median.
fn statistics(samples: &[Timings], field: impl Fn(&Timings) -> Duration) -> (Duration, Duration, Duration) {
    let mut times = samples.iter().map(field).collect::<Vec<_>>();
    times.sort_unstable();
    (times[times.len() / 2], times[0], times[times.len() - 1])
}

/// Varies one request at a time. Identical compiler configurations do not represent distinct implementations.
fn measure(runner: &DeviceRunner, cases: &[Case]) {
    let default = KernelSchedule::default();
    let two = NonZeroUsize::new(2).unwrap();
    let alternate = match runner.backend {
        Backend::Triton => "warps=8",
        Backend::CuTile => "optimization=2",
        Backend::Mosaic => "threads=64",
    };
    let candidates = [
        ("default", default),
        ("stages=1", default.with_pipeline_stages(NonZeroUsize::new(1).unwrap())),
        ("stages=2", default.with_pipeline_stages(two)),
        ("stages=3", default.with_pipeline_stages(NonZeroUsize::new(3).unwrap())),
        ("buffers=2", default.with_buffering_depth(two)),
        ("scratch=0", default.with_maximum_scratch_bytes(0)),
        ("scratch=49152", default.with_maximum_scratch_bytes(49_152)),
        (alternate, default),
    ];
    let backend = runner.backend;
    for case in cases {
        eprintln!("{backend:?} {} shapes {:?}", case.name, case.definition.operation().input_types());
    }
    let mut configurations = HashSet::new();
    let mut programs = Vec::new();
    for (label, schedule) in candidates {
        for case in cases {
            let name = case.name;
            let binding = match runner.binding(case, schedule, label == alternate) {
                Ok(binding) => binding,
                Err(error) if label != "default" => {
                    eprintln!("{backend:?} {name} {label} rejected by admission, {error}");
                    continue;
                }
                Err(error) => panic!("{backend:?} {name} default failed admission, {error}"),
            };
            if !configurations.insert((name, binding.configuration().to_owned())) {
                eprintln!("{backend:?} {name} {label} ignored or equivalent");
                continue;
            }
            let program = match runner.compile(case, binding) {
                Ok(program) => program,
                Err(error) if schedule.maximum_scratch_bytes().is_some() => {
                    // Some native compilers report temporary storage only after allocating their shared buffers.
                    eprintln!("{backend:?} {name} {label} rejected during compilation, {error}");
                    continue;
                }
                Err(error) => panic!("{backend:?} {name} {label} failed compilation, {error}"),
            };
            // Validate once before warmup and once more after runtime initialization. Every timed call is also checked.
            for _ in 0..2 {
                program.execute(case, &case.samples[0]);
            }
            programs.push((case, label, program, Vec::new()));
        }
    }

    // Keep requests paired by round, reversing the order on alternating rounds to reduce ordering bias.
    for round in 0..11 {
        for offset in 0..programs.len() {
            let index = if round % 2 == 0 { offset } else { programs.len() - 1 - offset };
            let (case, _, program, samples) = &mut programs[index];
            samples.push(program.execute(case, &case.samples[0]));
        }
    }
    let mut best = BTreeMap::new();
    for (case, label, _, samples) in programs {
        let name = case.name;
        let upload = statistics(&samples, |sample| sample.upload);
        let execution = statistics(&samples, |sample| sample.execution);
        let readback = statistics(&samples, |sample| sample.readback);
        let total = statistics(&samples, |sample| sample.total);
        eprintln!(
            "{backend:?} {name} {label} n={} (median, min, max) upload {upload:?}, synchronized execution \
             {execution:?}, readback {readback:?}, end-to-end {total:?}",
            samples.len(),
        );
        let candidate = best.entry(name).or_insert((label, execution.0));
        if execution.0 < candidate.1 {
            *candidate = (label, execution.0);
        }
    }
    assert_eq!(best.len(), cases.len());
    for (name, (label, time)) in best {
        eprintln!("{backend:?} {name} lowest observed median synchronized execution {label} {time:?}");
    }
}

/// Uses identical input values and output checks across adapters and schedules. The existing tuning tests cover
/// the session tuner and its persistent cache independently of this optional comparison.
#[test]
fn test_schedules_on_cuda() {
    if env::var("RYFT_KERNEL_COMPARE_SCHEDULES").as_deref() != Ok("1") {
        return;
    }
    let mut enabled = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            enabled = true;
            let product = kernel_cases().into_iter().find(|case| case.name == "matmul_tail").unwrap();
            measure(runner, &[Case::new(product.name, product.definition, product.inputs, product.expected)]);
            for case in cases() {
                match case.name {
                    "batched_copy" | "update_cache" => measure(runner, &[case]),
                    "paged_decode" => measure(runner, &[case, attention::<1>(16)]),
                    _ => (),
                }
            }
        });
    }
    assert!(enabled, "enable at least one adapter when requesting a schedule comparison");
}
