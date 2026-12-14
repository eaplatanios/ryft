//! Measures how the reduction length affects a tiled matrix product. Each program multiplies one pair
//! of matrices. Only the left operand is prefetched. The right operand and accumulation order are fixed.

use std::collections::BTreeMap;
use std::env;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayType, DataType, Dot, DotDimensionNumbers, ParameterProjection, Typed, bf16};
use ryft_kernels::{
    KernelCatalog, KernelCompilationError, KernelCompiler, KernelContract, KernelDefinition, KernelNumerics,
    KernelRequest, KernelSchedule,
};
use ryft_mosaic::kernels::gpu::{Compiler, Error, Options, Target};
use ryft_xla::{
    CompilationOptions, KernelRegion, KernelSelectionOptions, KernelTuner, KernelTuningBudget, PreparedKernel, Session,
};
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
fn measure<const TILES: usize>(runner: &DeviceRunner, reverse: bool, budget: Option<Duration>) {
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
            let depth = report.effective_schedule().buffering_depth().map_or(0, NonZeroUsize::get);
            let binding = runner.binding(case, *schedule, false).unwrap();
            let program = runner.compile(case, binding).unwrap();
            let inputs = program.upload(&case.samples[0]);
            let record = json!({
                "tiles": TILES, "batches": batches, "variant": variant, "window": window, "stages": stages,
                "depth": depth, "instructions": instruction_count(&case.definition),
                "module_bytes": compiled.module().len(), "shared_bytes": compiled.shared_memory_bytes(),
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
                "reverse": reverse, "poll_ns": budget.map(|duration| duration.as_nanos()),
            });
            Some((case, program, inputs, record))
        })
        .collect::<Vec<_>>();
    assert!(!programs.is_empty());
    let validate = || {
        for (case, program, inputs, _) in &programs {
            let (outputs, _) = program.invoke_with_polling(inputs, budget);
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
            let (_, elapsed) = program.invoke_with_polling(inputs, budget);
            if round >= 4 {
                samples[index].push(elapsed.as_nanos());
            }
        }
    }
    validate();
    for ((case, program, _, mut record), times) in programs.into_iter().zip(samples) {
        program.execute_with_transfers(case, &case.samples[1], None, budget);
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
                // A single-use dot no longer needs its own shared tile. Even the unrolled schedules
                // should now fit. Tightening the budget by one byte must reject the same definition.
                let bytes = compiled.unwrap().shared_memory_bytes();
                assert!(bytes <= target.maximum_shared_memory_bytes());
                let limited = schedule.with_maximum_scratch_bytes(bytes - 1);
                assert!(matches!(
                    Compiler.compile(&kernel, &target, &Options::default(), &limited),
                    Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                        if required == bytes && maximum == bytes - 1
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

    use super::compilers::{MISSING_TILEIRAS, check_mosaic};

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
fn test_counted_loop() {
    /// Keep the previous row and its index alive across an update. The final index selects the next row.
    #[kernel]
    fn rows<const END: usize>(
        #[input(data_type = I64, rank = 2)] matrix: &Array,
        #[output(data_type = I64, shape = [matrix.shape()[1]])] output: &mut Array,
    ) {
        let mut index = 1i64;
        let mut last = 0i64;
        let mut total = matrix.index(0, 0).load();
        let mut previous = total;
        #[bound(2)]
        while index < scalar::<i64>(END) {
            last = index;
            previous = total;
            total += matrix.dynamic_index(0, index).load();
            index += 1i64;
        }
        output.store(previous + total + matrix.dynamic_index(0, index).load() + last);
    }

    let matrix = Array::matrix(4, 2, vec![1i64, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let empty = rows::definition::<1>(&matrix.r#type()).unwrap();
    let clipped = rows::definition::<4>(&matrix.r#type()).unwrap();
    let cases = [
        Case::new("empty", empty, vec![matrix.clone()], Array::vector(vec![5i64, 8]).unwrap()),
        Case::new("clipped", clipped, vec![matrix], Array::vector(vec![22i64, 28]).unwrap()),
    ];
    for (case, expected) in cases.iter().zip([1..1, 1..3]) {
        case.check();
        let kernel = case.definition.verify().unwrap();
        let entry = case.definition.body().entry_region_ref();
        let loops = entry.instructions_in_closure().filter_map(|(id, _)| kernel.counted_loop(id));
        // The captured reference to the matrix occupies the first position.
        assert_eq!(loops.collect::<Vec<_>>(), [(1, expected)]);
    }
    run(Backend::Mosaic, |runner| {
        for case in &cases {
            let binding = runner.binding(case, KernelSchedule::default(), false).unwrap();
            runner.compile(case, binding).unwrap().execute(case, &case.samples[0]);
        }
    });
}

#[test]
fn test_product_rounding() {
    // The first tile contributes one. The second contributes 2^24 and -2^24. Starting its dot
    // with the previous total would round away the one before the two products cancel.
    let mut left = vec![bf16::from_f32(0.0); 2 * 8 * 16];
    let mut right = vec![bf16::from_f32(0.0); 2 * 16 * 16];
    for row in 0..8 {
        left[row * 16] = bf16::from_f32(1.0);
        let start = (8 + row) * 16;
        left[start..start + 2].fill(bf16::from_f32(4096.0));
    }
    right[..16].fill(bf16::from_f32(1.0));
    right[256..272].fill(bf16::from_f32(4096.0));
    right[272..288].fill(bf16::from_f32(-4096.0));
    let left = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 2, 8, 16]), &left).unwrap();
    let right = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 2, 16, 16]), &right).unwrap();
    let expected = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 8, 16]), &[1.0f32; 128]).unwrap();
    let definition = compact::definition::<2, 1, 0>(&left.r#type(), &right.r#type()).unwrap();
    let case = Case::new("cancellation", definition, vec![left, right], expected);
    case.check();
    run(Backend::Mosaic, |runner| {
        let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
        runner.compile(&case, binding).unwrap().execute(&case, &case.samples[0]);
    });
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

/// Both experiments use separate processes for opposite call orders, with command buffers disabled.
fn reverse_order(variable: &str) -> Option<bool> {
    let order = env::var(variable).ok()?;
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    Some(match order.as_str() {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
    })
}

#[test]
fn test_scaling_on_cuda() {
    let Some(reverse) = reverse_order("RYFT_KERNEL_MATRIX_SCALE") else { return };
    let budget = env::var("RYFT_KERNEL_MATRIX_POLL_US")
        .ok()
        .map(|value| Duration::from_micros(value.parse().unwrap()));
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        measure::<2>(runner, reverse, budget);
        measure::<4>(runner, reverse, budget);
        measure::<8>(runner, reverse, budget);
        measure::<16>(runner, reverse, budget);
        measure::<24>(runner, reverse, budget);
        measure::<32>(runner, reverse, budget);
        launched = true;
    });
    assert!(launched, "enable RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 for matrix timings");
}

/// Prepare the ordinary matrix product with the same input contract and session as the reloaded loop.
/// Only its upload path participates in the comparison. Every timed launch uses the same loop executable.
fn prepare_uploads(session: &Session, case: &Case) -> (KernelCatalog<PreparedKernel>, KernelContract) {
    let mesh = session.device_mesh().unwrap();
    let environment = session.kernel_environment(mesh).unwrap();
    let sample = &case.samples[0];
    let types = sample.inputs.iter().map(|input| input.r#type().into_owned()).collect();
    let contract =
        KernelContract::from_kernel(&case.definition.verify().unwrap(), 1, environment, KernelNumerics::Exact, types)
            .unwrap();
    let reference = KernelRegion::new("matrix", CompilationOptions::new(mesh.clone()), |inputs| {
        let inputs = inputs.project_parameters::<ArrayType>()?;
        let dimensions = DotDimensionNumbers::new(vec![1, 3], vec![1, 2], vec![0], vec![0]);
        Ok(vec![inputs[0].dot_with_accumulation_type(&inputs[1], &dimensions, DataType::F32)?.into_value()])
    });
    let budget = KernelTuningBudget::new(1, 0, 1, Duration::from_secs(60)).unwrap();
    let options = KernelSelectionOptions::new(budget, b"matrix uploads").with_expected(vec![sample.expected.clone()]);
    let mut catalog = KernelCatalog::new(0);
    KernelTuner::for_session(session)
        .prepare_contract(
            session,
            &contract,
            reference,
            vec![],
            std::slice::from_ref(&sample.inputs),
            &options,
            &AtomicBool::new(false),
            &mut catalog,
            1,
        )
        .unwrap();
    (catalog, contract)
}

/// Compare waits on a single reloaded executable. Rotate through all six orders so that no wait
/// systematically follows another. Each invocation finishes before the next one starts.
fn measure_completion<const TILES: usize>(runner: &DeviceRunner, reverse: bool) {
    let (case, _, _, schedule) =
        cases::<TILES>(1024).into_iter().find(|(case, ..)| case.name == "loop_direct").unwrap();
    let binding = runner.binding(&case, schedule, false).unwrap();
    let program = runner.compile(&case, binding).unwrap();
    let inputs = program.upload(&case.samples[0]);
    let budgets = [None, Some(Duration::ZERO), Some(Duration::from_millis(1))];
    let order = |round: usize| {
        let mut indices = [0, 1, 2];
        indices.rotate_left(round % 3);
        if reverse != round.is_multiple_of(2) {
            indices.reverse();
        }
        indices
    };
    let mut resident = budgets.map(|_| Vec::with_capacity(384));
    for round in 0..396 {
        for index in order(round) {
            let (outputs, elapsed) = program.invoke_with_polling(&inputs, budgets[index]);
            if round >= 12 {
                resident[index].push(elapsed.as_nanos());
            }
            if round == 0 || round == 395 {
                case.compare(&outputs[0].copy_to_host_bytes().unwrap(), &case.samples[0].expected[0]);
            }
        }
    }
    for (actual, original) in inputs.iter().zip(&case.samples[0].inputs) {
        assert!(actual.copy_to_host_bytes().unwrap() == original.storage_bytes());
    }
    let (catalog, contract) = prepare_uploads(&program.upload_session(), &case);
    let selected = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
    let uploads = [None, Some(selected.program())];
    // Cross each wait with both upload orders. Within six rounds every combination occupies each
    // position once and follows each other combination once within a round.
    let mut fresh = budgets.map(|_| [false, true].map(|_| Vec::with_capacity(48)));
    for round in 0..54 {
        for policy in transfer_order(round, reverse) {
            let (index, upload) = (policy / 2, policy % 2);
            let timings = program.execute_with_transfers(&case, &case.samples[1], uploads[upload], budgets[index]);
            if round >= 6 {
                fresh[index][upload].push(timings);
            }
        }
    }
    for (index, budget) in budgets.into_iter().enumerate() {
        let mut record = json!({
            "tiles": TILES, "reverse": reverse, "poll_ns": budget.map(|duration| duration.as_nanos()),
            "resident_ns": resident[index],
        });
        for (name, times) in ["serial", "together"].into_iter().zip(&fresh[index]) {
            record[name] = json!({
                "upload_ns": times.iter().map(|time| time.upload.as_nanos()).collect::<Vec<_>>(),
                "execution_ns": times.iter().map(|time| time.execution.as_nanos()).collect::<Vec<_>>(),
                "readback_ns": times.iter().map(|time| time.readback.as_nanos()).collect::<Vec<_>>(),
                "total_ns": times.iter().map(|time| time.total.as_nanos()).collect::<Vec<_>>(),
            });
        }
        eprintln!("\nmatrix_completion {record}");
    }
}

/// A balanced Latin square for the six combinations of wait and upload order.
fn transfer_order(round: usize, reverse: bool) -> [usize; 6] {
    let mut order = [0, 1, 5, 2, 4, 3].map(|index| (index + round) % 6);
    if reverse {
        order.reverse();
    }
    order
}

#[test]
fn test_transfer_order() {
    for reverse in [false, true] {
        let mut positions = [[0; 6]; 6];
        let mut successors = [[0; 6]; 6];
        for round in 0..6 {
            let order = transfer_order(round, reverse);
            for (position, policy) in order.into_iter().enumerate() {
                positions[position][policy] += 1;
            }
            for [first, second] in order.array_windows() {
                successors[*first][*second] += 1;
            }
        }
        assert_eq!(positions, [[1; 6]; 6]);
        for (index, row) in successors.into_iter().enumerate() {
            assert_eq!(row, std::array::from_fn(|other| i32::from(index != other)));
        }
    }
}

#[test]
fn test_completion_on_cuda() {
    let Some(reverse) = reverse_order("RYFT_KERNEL_MATRIX_COMPLETION") else { return };
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        measure_completion::<2>(runner, reverse);
        measure_completion::<24>(runner, reverse);
        launched = true;
    });
    assert!(launched, "enable RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 for matrix timings");
}
