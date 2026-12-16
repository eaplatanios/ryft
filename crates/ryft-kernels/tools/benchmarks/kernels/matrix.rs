//! Measures how the reduction length affects a tiled matrix product. Each program multiplies one pair of matrices. Only
//! the left operand is prefetched. The right operand and accumulation order are fixed.

use std::env;
use std::num::NonZeroUsize;

use serde_json::{Value, json};

use ryft::kernels::{KernelCallContext, KernelCompilationError, KernelCompiler, KernelDefinition, KernelSchedule};
use ryft::mosaic::kernels::gpu::{Compiler, Error, Options};
use ryft::xla::Array as DeviceArray;
use ryft::{Array, ArrayType, DataType, Typed, bf16, kernel};

use super::execution::{Backend, DeviceRunner, Program, run, sample_digest};
use super::qualification::Sample;

/// One schedule of the same product. Labels and resource reports use the kernel's const parameters.
struct Variant {
    name: &'static str,
    definition: KernelDefinition,
    window: usize,
    stages: usize,
    schedule: KernelSchedule,
}

impl Variant {
    /// Unroll a complete window and use a sequential grid dimension for any remaining windows.
    fn finite<const WINDOW: usize, const STAGES: usize>(
        name: &'static str,
        left: &ArrayType,
        right: &ArrayType,
        schedule: KernelSchedule,
    ) -> Self {
        let definition = product::definition::<WINDOW, STAGES>(left, right).unwrap();
        Self { name, definition, window: WINDOW, stages: STAGES, schedule }
    }

    /// Keep the accumulator in a loop, including any short last window.
    fn compact<const TILES: usize, const WINDOW: usize, const STAGES: usize>(
        name: &'static str,
        left: &ArrayType,
        right: &ArrayType,
        schedule: KernelSchedule,
    ) -> Self {
        let definition = compact::definition::<TILES, WINDOW, STAGES>(left, right).unwrap();
        Self { name, definition, window: WINDOW, stages: STAGES, schedule }
    }
}

/// Reduces a sequence of 8 by 16 and 16 by 16 blocks. A full-length window unrolls the entire product. A shorter window
/// drains the copies before the next step uses the same storage for different tiles.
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

/// Keep the accumulator inside the loop. Unlike the grid version, the body can use the absolute contracting tile index
/// and a final window can contain fewer than `WINDOW` complete tiles.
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

/// Small signed integers keep every partial product and sum exact in `F32`. The second sample changes both operands and
/// pads the last five contracting positions with zeroes in the left matrix only.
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
    Sample::new(vec![left, right], vec![output])
}

/// Both drained and partially drained cases use identical kernels and differ only in requested buffering depth.
fn variants<const TILES: usize>(sample: &Sample) -> Vec<Variant> {
    let [left, right] = sample.inputs() else { unreachable!() };
    let (left, right) = (&left.r#type(), &right.r#type());
    let serial = KernelSchedule::default();
    let partial = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
    let triple = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(3).unwrap());
    let mut variants = vec![
        Variant::finite::<TILES, 0>("direct", left, right, serial),
        Variant::finite::<TILES, 1>("single", left, right, serial),
        Variant::finite::<TILES, 2>("drained", left, right, serial),
        Variant::finite::<TILES, 2>("partial", left, right, partial),
    ];

    if TILES > 4 && TILES.is_multiple_of(4) {
        variants.push(Variant::finite::<4, 2>("window", left, right, partial));
    }

    if TILES > 2 && TILES.is_multiple_of(2) {
        variants.push(Variant::finite::<2, 2>("window_pair", left, right, partial));
    }

    variants.extend([
        Variant::compact::<TILES, 1, 0>("loop_direct", left, right, serial),
        Variant::compact::<TILES, 1, 1>("loop_unit", left, right, serial),
        Variant::compact::<TILES, 2, 1>("loop_single", left, right, serial),
        Variant::compact::<TILES, 4, 2>("loop_drained", left, right, serial),
        Variant::compact::<TILES, 4, 2>("loop", left, right, partial),
        Variant::compact::<TILES, 2, 2>("loop_pair_drained", left, right, serial),
        Variant::compact::<TILES, 2, 2>("loop_pair", left, right, partial),
        Variant::compact::<TILES, 4, 3>("loop_three", left, right, triple),
    ]);

    variants
}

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
    let samples = [false, true].map(|tail| sample(batches, TILES, tail));
    let digest = sample_digest(&samples);
    let mut variants = variants::<TILES>(&samples[0]);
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
            let inputs = program.upload_inputs(samples[0].inputs());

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

            Some((program, inputs, record))
        })
        .collect::<Vec<_>>();

    measure_products("matrix_scale", programs, &samples);
}

/// Alternate the first resident program in each round. Check each result before and after timing, then replace every
/// input and check the same reloaded executable again before reporting its measurements.
pub(super) fn measure_products(name: &str, programs: Vec<(Program, Vec<DeviceArray>, Value)>, samples: &[Sample; 2]) {
    assert!(!programs.is_empty());
    for (program, inputs, _) in &programs {
        check_product(program, inputs, &samples[0]);
    }

    let mut times = vec![Vec::with_capacity(32); programs.len()];
    for round in 0..36 {
        for offset in 0..programs.len() {
            let index = (round + offset) % programs.len();
            let (program, inputs, _) = &programs[index];
            let (_, elapsed) = program.invoke(inputs);
            if round >= 4 {
                times[index].push(elapsed.as_nanos());
            }
        }
    }

    for (program, inputs, _) in &programs {
        check_product(program, inputs, &samples[0]);
    }

    for ((program, _, mut record), times) in programs.into_iter().zip(times) {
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
