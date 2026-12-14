//! Measures how the reduction length affects a tiled matrix product. Each program multiplies one pair
//! of matrices. Only the left operand is prefetched. The right operand and accumulation order are fixed.

use std::collections::BTreeMap;
use std::env;
use std::num::NonZeroUsize;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayType, DataType, Typed, bf16};
use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelDefinition, KernelSchedule};
use ryft_mosaic::kernels::gpu::{Compiler, Error, Options, Target};
use serde_json::json;

use super::execution::{Backend, DeviceRunner, run};
use super::qualification::{Case, Sample};

/// Reduces a sequence of 8 by 16 and 16 by 16 blocks. A full-length window unrolls the entire product.
/// A shorter window drains the copies before the next step uses the same storage for different tiles.
#[kernel(
    grid(batch = left.shape()[0], step = sequential(left.shape()[1].div_ceil(WINDOW))),
    requires = left.shape()[1] == right.shape()[1] && left.shape()[1] % WINDOW == 0,
)]
fn product<const WINDOW: usize, const STAGES: usize>(
    #[input(data_type = BF16, rank = 4, block = [1, WINDOW, 8, 16], index = [batch, step, 0, 0])] left: &Array,
    #[input(data_type = BF16, rank = 4, block = [1, WINDOW, 16, 16], index = [batch, step, 0, 0])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], 8, 16], block = [1, 8, 16], index = [batch, 0, 0])]
    output: &mut Array,
) {
    if step == 0 {
        output.store(zeros::<f32>([1, 8, 16]));
    }
    let mut total = output.index(0, 0).load();
    #[specialize]
    if STAGES == 0 {
        #[unroll]
        for i in 0..WINDOW {
            let a = left.index(0, 0).index(0, i).load();
            total += a.dot::<f32>(right.index(0, 0).index(0, i).load());
        }
    } else {
        #[pipeline(WINDOW, stages = STAGES)]
        for (i, a) in left.index(0, 0) {
            total += a.dot::<f32>(right.index(0, 0).index(0, i).load());
        }
    }
    output.index(0, 0).store(total);
}

/// Keep the accumulator inside the loop. Unlike the grid version, the body can use the absolute
/// contracting tile index and a final window can contain fewer than `WINDOW` complete tiles.
#[kernel(grid(batch = left.shape()[0]), requires = left.shape()[1] == right.shape()[1])]
fn compact<const TILES: usize, const WINDOW: usize, const STAGES: usize>(
    #[input(data_type = BF16, rank = 4, block = [1, TILES, 8, 16], index = [batch, 0, 0, 0])] left: &Array,
    #[input(data_type = BF16, rank = 4, block = [1, TILES, 16, 16], index = [batch, 0, 0, 0])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], 8, 16], block = [1, 8, 16], index = [batch, 0, 0])]
    output: &mut Array,
) {
    let mut total = zeros::<f32>([8, 16]);
    #[specialize]
    if STAGES == 0 {
        for i in 0..TILES {
            let a = left.index(0, 0).dynamic_index(0, i).load();
            total += a.dot::<f32>(right.index(0, 0).dynamic_index(0, i).load());
        }
    } else {
        #[pipeline(TILES, window = WINDOW, stages = STAGES)]
        for (i, a) in left.index(0, 0) {
            total += a.dot::<f32>(right.index(0, 0).dynamic_index(0, i).load());
        }
    }
    output.index(0, 0).store(total);
}

/// Small signed integers keep every partial product and sum exact in F32. The second sample changes both
/// operands and pads the last five contracting positions with zeroes in the left matrix only.
fn sample(batches: usize, tiles: usize, tail: bool) -> Sample {
    let seed = usize::from(tail);
    let mut left = Vec::with_capacity(batches * tiles * 128);
    let mut right = Vec::with_capacity(batches * tiles * 256);
    let mut expected = vec![0.0f32; batches * 128];
    for batch in 0..batches {
        for tile in 0..tiles {
            for i in 0..128 {
                let value = if tail && tile + 1 == tiles && i % 16 >= 11 {
                    0.0
                } else {
                    ((batch * 7 + tile * 13 + i * 3 + seed) % 31) as f32 - 15.0
                };
                left.push(bf16::from_f32(value));
            }
            for i in 0..256 {
                let value = ((batch * 5 + tile * 11 + i * 7 + seed) % 37) as f32 - 18.0;
                right.push(bf16::from_f32(value));
            }
            let index = batch * tiles + tile;
            for row in 0..8 {
                for k in 0..16 {
                    let a = f32::from(left[index * 128 + row * 16 + k]);
                    for column in 0..16 {
                        let b = f32::from(right[index * 256 + k * 16 + column]);
                        expected[batch * 128 + row * 16 + column] += a * b;
                    }
                }
            }
        }
    }
    let left = Array::from_elements(ArrayType::new_static(DataType::BF16, [batches, tiles, 8, 16]), &left).unwrap();
    let right = Array::from_elements(ArrayType::new_static(DataType::BF16, [batches, tiles, 16, 16]), &right).unwrap();
    let output = Array::from_elements(ArrayType::new_static(DataType::F32, [batches, 8, 16]), &expected).unwrap();
    Sample { inputs: vec![left, right], expected: vec![output] }
}

/// Each policy uses the same samples. The drained and partial schedules bind the same definition.
fn cases<const TILES: usize>(batches: usize) -> Vec<(Case, usize, usize, KernelSchedule)> {
    let samples = [false, true].map(|tail| sample(batches, TILES, tail));
    let [left, right] = samples[0].inputs.as_slice() else { unreachable!() };
    let (left, right) = (&left.r#type(), &right.r#type());
    let serial = KernelSchedule::default();
    let partial = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
    let double = product::definition::<TILES, 2>(left, right).unwrap();
    let case = |name, definition| Case { name, definition, merge: None, samples: samples.to_vec() };
    let mut cases = vec![
        (case("direct", product::definition::<TILES, 0>(left, right).unwrap()), TILES, 0, serial),
        (case("single", product::definition::<TILES, 1>(left, right).unwrap()), TILES, 1, serial),
        (case("drained", double.clone()), TILES, 2, serial),
        (case("partial", double), TILES, 2, partial),
    ];
    if TILES > 4 && TILES.is_multiple_of(4) {
        cases.push((case("window", product::definition::<4, 2>(left, right).unwrap()), 4, 2, partial));
    }
    if TILES > 2 && TILES.is_multiple_of(2) {
        cases.push((case("window_pair", product::definition::<2, 2>(left, right).unwrap()), 2, 2, partial));
    }
    let triple = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(3).unwrap());
    let loop_body = compact::definition::<TILES, 4, 2>(left, right).unwrap();
    let pair = compact::definition::<TILES, 2, 2>(left, right).unwrap();
    let direct = compact::definition::<TILES, 1, 0>(left, right).unwrap();
    let unit = compact::definition::<TILES, 1, 1>(left, right).unwrap();
    let single = compact::definition::<TILES, 2, 1>(left, right).unwrap();
    cases.extend([
        (case("loop_direct", direct), 1, 0, serial),
        (case("loop_unit", unit), 1, 1, serial),
        (case("loop_single", single), 2, 1, serial),
        (case("loop_drained", loop_body.clone()), 4, 2, serial),
        (case("loop", loop_body), 4, 2, partial),
        (case("loop_pair_drained", pair.clone()), 2, 2, serial),
        (case("loop_pair", pair), 2, 2, partial),
        (case("loop_three", compact::definition::<TILES, 4, 3>(left, right).unwrap()), 4, 3, triple),
    ]);
    cases
}

/// Compile and reload each candidate once, keeping inputs resident. The start of each round rotates so
/// that a fixed variant does not always run first. A reverse run reverses compilation and call order.
fn measure<const TILES: usize>(runner: &DeviceRunner, reverse: bool) {
    let batches = 1024;
    let mut cases = cases::<TILES>(batches);
    if reverse {
        cases.reverse();
    }
    let programs = cases
        .iter()
        .filter_map(|(case, window, stages, schedule)| {
            let variant = case.name;
            let kernel = case.definition.verify().unwrap();
            let target = Target::new(12, 1).unwrap();
            let compiled = match Compiler.compile(&kernel, &target, &Options::default(), schedule) {
                Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                    if *window == TILES && TILES >= 32 && required > maximum =>
                {
                    let limit = json!({
                        "tiles": TILES, "batches": batches, "variant": variant, "reverse": reverse,
                        "required": required, "maximum": maximum,
                    });
                    eprintln!("\nmatrix_limit {limit}");
                    return None;
                }
                result => result.unwrap(),
            };
            let report = Compiler.report(&kernel, &target, &Options::default(), schedule);
            let depth = report.effective().buffering_depth().map_or(0, NonZeroUsize::get);
            let binding = runner.binding(case, *schedule, false).unwrap();
            let program = runner.compile(case, binding).unwrap();
            let inputs = program.upload(&case.samples[0]);
            let record = json!({
                "tiles": TILES, "batches": batches, "variant": variant, "window": window, "stages": stages,
                "depth": depth, "instructions": instruction_count(&case.definition),
                "module_bytes": compiled.module().len(), "shared_bytes": compiled.shared_memory_bytes(),
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
                "reverse": reverse,
            });
            Some((case, program, inputs, record))
        })
        .collect::<Vec<_>>();
    assert!(!programs.is_empty());
    let validate = || {
        for (case, program, inputs, _) in &programs {
            let (outputs, _) = program.invoke(inputs);
            let [output] = outputs.as_slice() else { unreachable!() };
            case.compare(&output.copy_to_host_bytes().unwrap(), &case.samples[0].expected[0]);
            for (actual, original) in inputs.iter().zip(&case.samples[0].inputs) {
                assert!(actual.copy_to_host_bytes().unwrap() == original.storage_bytes());
            }
        }
    };
    validate();
    let mut samples = vec![Vec::with_capacity(32); programs.len()];
    for round in 0..36 {
        for offset in 0..programs.len() {
            let index = (round + offset) % programs.len();
            let (_, program, inputs, _) = &programs[index];
            let (_, elapsed) = program.invoke(inputs);
            if round >= 4 {
                samples[index].push(elapsed.as_nanos());
            }
        }
    }
    validate();
    for ((case, program, _, mut record), times) in programs.into_iter().zip(samples) {
        program.execute(case, &case.samples[1]);
        record["host_ns"] = json!(times);
        eprintln!("\nmatrix_scale {record}");
    }
}

/// Count the predicate and body of a loop exactly once regardless of the trip count.
fn instruction_count(definition: &KernelDefinition) -> usize {
    definition.body().regions().iter().map(|region| region.instructions().len()).sum()
}

#[test]
fn test_product() {
    for (case, _, _, _) in cases::<2>(2).into_iter().chain(cases::<7>(2)).chain(cases::<8>(2)) {
        case.check();
        let restored = KernelDefinition::from_source(case.definition.to_source().unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), case.definition.semantic_key().unwrap());
    }
}

#[test]
fn test_product_storage() {
    let target = Target::new(12, 1).unwrap();
    let mut previous = BTreeMap::new();
    for group in [cases::<8>(1), cases::<16>(1), cases::<32>(1)] {
        for (case, window, _, schedule) in group {
            let kernel = case.definition.verify().unwrap();
            let compiled = Compiler.compile(&kernel, &target, &Options::default(), &schedule);
            if case.name.starts_with("window") || case.name.starts_with("loop") {
                let usage = (instruction_count(&case.definition), compiled.unwrap().shared_memory_bytes());
                if let Some(prior) = previous.insert(case.name, usage) {
                    assert_eq!(usage, prior);
                }
            } else if window == 32 {
                assert!(matches!(
                    compiled,
                    Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                        if required > maximum && maximum == target.maximum_shared_memory_bytes()
                ));
            } else {
                compiled.unwrap();
            }
        }
    }
}

/// Exercise the F32 copy path with an absolute index into a second input and a shorter final window.
#[kernel(requires = matrix.shape()[0] == weights.shape()[0])]
fn weighted_sum(
    #[input(data_type = F32, rank = 2)] matrix: &Array,
    #[input(data_type = F32, rank = 1)] weights: &Array,
    #[output(data_type = F32, shape = [matrix.shape()[1]])] output: &mut Array,
) {
    let mut sums = zeros::<f32>([matrix.shape()[1]]);
    #[pipeline(4096, window = 4, stages = 2)]
    for (i, row) in matrix {
        sums += row * weights.dynamic_index(0, i).load();
    }
    output.store(sums);
}

#[test]
fn test_weighted_sum_admission() {
    use std::path::PathBuf;

    use ryft_cuda::kernels::cutile;
    use ryft_triton::kernels as triton;

    use super::adapters::{MISSING_TILEIRAS, check_mosaic};

    let matrix = ArrayType::new_static(DataType::F32, [7, 128]);
    let weights = ArrayType::new_static(DataType::F32, [7]);
    let definition = weighted_sum::definition(&matrix, &weights).unwrap();
    let kernel = definition.verify().unwrap();
    check_mosaic("weighted_sum", &kernel);
    // Entry-only scratch promotion must not silently turn a copy in a loop into a static snapshot.
    let schedule = KernelSchedule::default();
    let target = triton::Target::Cuda { major: 12, minor: 1 };
    let result = triton::Compiler::new().admit(&kernel, &target, &triton::Options::default(), &schedule);
    assert!(
        matches!(&result, Err(KernelCompilationError::Unsupported { operation: "scratch", location: Some(_), .. })),
        "{result:?}"
    );
    let target = cutile::Target::new(12, 1).unwrap();
    let compiler = cutile::Compiler::new(PathBuf::from(MISSING_TILEIRAS));
    let result = compiler.admit(&kernel, &target, &cutile::Options::default(), &schedule);
    assert!(
        matches!(&result, Err(KernelCompilationError::Unsupported { operation: "scratch", location: Some(_), .. })),
        "{result:?}"
    );
}

/// Each row's contribution depends on its absolute position in the reduction.
fn weighted(rows: usize) -> Case {
    let values = (0..rows * 128).map(|i| (i % 23) as f32).collect::<Vec<_>>();
    let weights = (0..rows).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>();
    let mut expected = vec![0.0f32; 128];
    for (row, weight) in values.as_chunks::<128>().0.iter().zip(&weights) {
        for (sum, value) in expected.iter_mut().zip(row) {
            *sum += weight * value;
        }
    }
    let matrix = Array::matrix(rows, 128, values).unwrap();
    let weights = Array::vector(weights).unwrap();
    let definition = weighted_sum::definition(&matrix.r#type(), &weights.r#type()).unwrap();
    Case::new("weighted_sum", definition, vec![matrix, weights], Array::vector(expected).unwrap())
}

#[test]
fn test_product_tail_on_cuda() {
    // The second reduction exceeds the definition-wide budget of a fully unrolled pipeline.
    let reductions = [weighted(7), weighted(1025)];
    for case in &reductions {
        case.check();
    }
    run(Backend::Mosaic, |runner| {
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        for case in &reductions {
            let binding = runner.binding(case, schedule, false).unwrap();
            runner.compile(case, binding).unwrap().execute(case, &case.samples[0]);
        }
        for group in [cases::<1>(3), cases::<2>(3), cases::<3>(3), cases::<7>(3), cases::<9>(3)] {
            for (case, _, _, schedule) in group {
                if case.name.starts_with("loop") {
                    let binding = runner.binding(&case, schedule, false).unwrap();
                    let program = runner.compile(&case, binding).unwrap();
                    for sample in &case.samples {
                        program.execute(&case, sample);
                    }
                }
            }
        }
    });
}

#[test]
fn test_scaling_on_cuda() {
    let Ok(order) = env::var("RYFT_KERNEL_MATRIX_SCALE") else { return };
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    let reverse = match order.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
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
