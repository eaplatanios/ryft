//! A bounded tile recurrence with identical arithmetic for direct loads and both scratch schedules.
//! The host oracle uses scalar arithmetic. The CUDA comparison also runs the double-buffered definition
//! with a forced drain to isolate the effect of the wait policy from the extra scratch allocation.

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use std::env;
#[cfg(feature = "mosaic-gpu")]
use std::num::NonZeroUsize;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayElement, ArrayType, DataType, Typed, bf16};
use ryft_kernels::KernelDefinition;
#[cfg(feature = "mosaic-gpu")]
use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};
#[cfg(feature = "mosaic-gpu")]
use ryft_mlir::dialects::nvgpu;
#[cfg(feature = "mosaic-gpu")]
use ryft_mlir::{Context, Operation, WalkOrder, WalkResult};
#[cfg(feature = "mosaic-gpu")]
use ryft_mosaic::kernels::gpu::{Compiler, Error, Options, Target};

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
use super::execution::{Backend, DeviceRunner, run};
use super::qualification::{Case, Sample};

/// Halving the previous value makes the order of the tiles observable. Convert each input before arithmetic.
#[kernel(inline)]
fn accumulate(previous: &Array, tile: &Array) -> Array {
    previous * 0.5f32 + (tile as f32)
}

/// One program owns one output row. Every input tile starts on an aligned row of 128 elements.
#[kernel(grid(row = input.shape()[0]), requires = input.shape()[1] == TILES && input.shape()[2] == 128)]
fn reduce_tiles<T: ArrayElement, const TILES: usize, const BUFFERS: usize>(
    #[input(data_type = T, rank = 3, block = [1, TILES, 128], index = [row, 0, 0])] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0], 128], block = [1, 128], index = [row, 0])] output: &mut Array,
) {
    let mut total = zeros::<f32>([128]);
    #[specialize]
    if BUFFERS == 0 {
        #[unroll]
        for i in 0..TILES {
            total = accumulate(total, input.index(0, 0).index(0, i).load());
        }
    } else if BUFFERS == 1 {
        let slot = scratch_aligned::<T>([128], 16);
        #[unroll]
        for i in 0..TILES {
            input.index(0, 0).index(0, i).copy_to(slot).wait();
            total = accumulate(total, slot.load());
        }
    } else {
        #[pipeline(8)]
        for (_, tile) in input.index(0, 0) {
            total = accumulate(total, tile);
        }
    }
    output.index(0, 0).store(total);
}

/// Removes the outer grid to exercise an empty reduction and a final unpaired BF16 element.
#[kernel]
fn one_row<T: ArrayElement>(
    #[input(data_type = T, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[1]])] output: &mut Array,
) {
    let mut total = zeros::<f32>([input.shape()[1]]);
    #[pipeline(8)]
    for (_, tile) in input {
        total = accumulate(total, tile);
    }
    output.store(total);
}

/// Each signed integer fits in BF16 and every partial sum of up to eight terms is exact in F32.
/// The second sample changes all live values and zeroes a suffix of the final tile on every row.
fn sample<T: ArrayElement>(shape: &[usize], tail: bool, convert: fn(f32) -> T) -> Sample {
    let [tiles, width] = shape[shape.len() - 2..] else { unreachable!() };
    let mut output_shape = shape.to_vec();
    output_shape.remove(shape.len() - 2);
    let mut expected = vec![0.0f32; output_shape.iter().product()];
    let mut values = Vec::with_capacity(shape.iter().product());
    for (row, output) in expected.chunks_exact_mut(width).enumerate() {
        for tile in 0..tiles {
            for (column, total) in output.iter_mut().enumerate() {
                let value = if tail && tile + 1 == tiles && column >= width - 13 {
                    0.0
                } else {
                    ((row * 13 + tile * 7 + column * 17 + usize::from(tail)) % 251) as f32 - 125.0
                };
                values.push(convert(value));
                *total = *total * 0.5 + value;
            }
        }
    }
    let input = Array::from_elements(ArrayType::new_static(T::data_type(), shape), &values).unwrap();
    let expected = Array::from_elements(ArrayType::new_static(DataType::F32, output_shape), &expected).unwrap();
    Sample { inputs: vec![input], expected: vec![expected] }
}

/// Shares both samples across the three definitions, including their original storage.
fn cases<T: ArrayElement, const TILES: usize>(rows: usize, convert: fn(f32) -> T) -> [Case; 3] {
    let samples = [false, true].map(|tail| sample(&[rows, TILES, 128], tail, convert));
    let input = samples[0].inputs[0].r#type();
    [
        ("scalar", reduce_tiles::definition::<T, TILES, 0>(&input).unwrap()),
        ("single", reduce_tiles::definition::<T, TILES, 1>(&input).unwrap()),
        ("double", reduce_tiles::definition::<T, TILES, 2>(&input).unwrap()),
    ]
    .map(|(name, definition)| Case { name, definition, merge: None, samples: samples.to_vec() })
}

/// The source has no outer block mapping. A single odd-width tile still begins at an aligned address.
fn row<T: ArrayElement>(tiles: usize, convert: fn(f32) -> T) -> Case {
    let sample = sample(&[tiles, 127], false, convert);
    let definition = one_row::definition::<T>(&sample.inputs[0].r#type()).unwrap();
    Case { name: "row", definition, merge: None, samples: vec![sample] }
}

/// Includes the same double-buffered definition at depths one and two to expose the scheduling decision.
#[cfg(feature = "mosaic-gpu")]
fn schedules([scalar, single, double]: &[Case; 3]) -> [(&str, &Case, KernelSchedule); 4] {
    [
        ("scalar", scalar, KernelSchedule::default()),
        ("single", single, KernelSchedule::default()),
        ("drained", double, KernelSchedule::default()),
        ("double", double, KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap())),
    ]
}

/// Compile once per configuration and reload in a fresh session. Keep the four input allocations resident.
/// An untimed readback before and after the series checks the output and the original input bytes.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
fn compare(runner: &DeviceRunner, cases: [Case; 3], measure: bool, reverse: bool) {
    let input = &cases[0].samples[0].inputs[0];
    let element = input.r#type().data_type();
    let shape = input.r#type().static_dimensions().unwrap();
    let bytes = input.storage_bytes().len();
    let [rows, tiles, width] = shape[..] else { unreachable!() };
    let mut variants = schedules(&cases);
    if reverse {
        variants.reverse();
    }
    let programs = variants.map(|(name, case, schedule)| {
        let binding = runner.binding(case, schedule, false).unwrap();
        let program = runner.compile(case, binding).unwrap();
        let inputs = program.upload(&case.samples[0]);
        let temporary = program.scratch_bytes();
        eprintln!("tiles_program {element} {rows} {tiles} {width} {name} input_bytes={bytes} temporary={temporary}");
        (name, case, program, inputs)
    });
    let validate = || {
        for (name, case, program, inputs) in &programs {
            let (outputs, _) = program.invoke(inputs);
            assert_eq!(outputs.len(), 1, "{name}");
            let output = &outputs[0];
            assert_eq!(output.data_type(), DataType::F32);
            assert_eq!(output.r#type().static_dimensions(), Some(vec![rows, width]));
            case.compare(&output.copy_to_host_bytes().unwrap(), &case.samples[0].expected[0]);
            assert!(inputs[0].copy_to_host_bytes().unwrap() == input.logical_bytes(), "{name} changed its input");
        }
    };
    validate();
    if measure {
        // Each program occupies every position and follows each of the other programs once per cycle.
        let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
        let mut times = [const { Vec::new() }; 4];
        let names = programs.each_ref().map(|(name, ..)| *name);
        eprintln!("tiles_begin {element} {rows} {tiles} {width} {names:?} warmup=4 samples=64");
        for round in 0..68 {
            for index in orders[round % orders.len()] {
                let (_, _, program, inputs) = &programs[index];
                let (_, elapsed) = program.invoke(inputs);
                if round >= orders.len() {
                    times[index].push(elapsed.as_nanos());
                }
            }
        }
        for (name, mut samples) in names.into_iter().zip(times) {
            eprintln!("tiles_ns {element} {rows} {tiles} {width} {name} {samples:?}");
            samples.sort_unstable();
            let median = (samples[31] + samples[32]) / 2;
            let p95 = samples[60];
            eprintln!("tiles {element} {rows} {tiles} {width} {name} median_ns={median} p95_ns={p95}");
        }
        validate();
    }
    for (_, case, program, _) in programs {
        program.execute(case, &case.samples[1]);
    }
}

#[test]
fn test_reduce_tiles() {
    for case in cases::<f32, 1>(3, f32::from)
        .into_iter()
        .chain(cases::<bf16, 1>(3, bf16::from_f32))
        .chain(cases::<f32, 2>(3, f32::from))
        .chain(cases::<bf16, 2>(3, bf16::from_f32))
        .chain(cases::<f32, 7>(3, f32::from))
        .chain(cases::<bf16, 8>(3, bf16::from_f32))
    {
        case.check();
        let restored = KernelDefinition::from_source(case.definition.to_source().unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), case.definition.semantic_key().unwrap());
        let sample = &case.samples[1];
        assert_eq!(restored.interpret(sample.inputs.clone(), 3).unwrap(), sample.expected);
    }
}

#[test]
fn test_one_row() {
    for tiles in [0, 1, 2, 8] {
        row(tiles, f32::from).check();
        row(tiles, bf16::from_f32).check();
    }
}

#[cfg(feature = "mosaic-gpu")]
#[test]
fn test_mosaic_waits() {
    let context = Context::new();
    let target = Target::new(12, 1).unwrap();
    let options = Options::default();
    for cases in [cases::<f32, 8>(3, f32::from), cases::<bf16, 8>(3, bf16::from_f32)] {
        for (name, case, schedule) in schedules(&cases) {
            let kernel = case.definition.verify().unwrap();
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut copies = 0;
            let mut groups = 0;
            let mut waits = Vec::new();
            let mut pending = 0;
            let mut consumers = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "nvgpu.device_async_copy" => copies += 1,
                    "nvgpu.device_async_create_group" => {
                        groups += 1;
                        pending += 1;
                    }
                    "nvgpu.device_async_wait" => {
                        pending = operation.integer_attribute(nvgpu::NUM_GROUPS_ATTRIBUTE).unwrap().signless_value();
                        waits.push(pending);
                    }
                    "arith.addf" => consumers.push(pending),
                    _ => {}
                }
                WalkResult::Advance
            });
            let compiled = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            let shared = compiled.shared_memory_bytes();
            let bytes = compiled.module().len();
            let element = case.samples[0].inputs[0].r#type().data_type();
            let depth = report.effective_schedule().buffering_depth().map_or(0, NonZeroUsize::get);
            eprintln!(
                "tiles_mlir {element} {name} bytes={bytes} shared={shared} depth={depth} copies={copies} \
                 groups={groups} waits={waits:?} pending_at_add={consumers:?}",
            );
            assert_eq!(
                depth,
                if name == "scalar" {
                    0
                } else if name == "double" {
                    2
                } else {
                    1
                }
            );
            assert_eq!(groups, if name == "scalar" { 0 } else { 8 });
            assert_eq!(copies, groups);
            // Even a depth-one drain may issue the next copy before the preceding tile's arithmetic.
            let prefetch = matches!(name, "drained" | "double");
            assert_eq!(consumers, if prefetch { [1, 1, 1, 1, 1, 1, 1, 0] } else { [0; 8] });
            if name == "double" {
                assert_eq!(waits, [1, 1, 1, 1, 1, 1, 1, 0]);
                let limited = schedule.with_maximum_scratch_bytes(shared - 1);
                assert!(matches!(
                    Compiler.compile(&kernel, &target, &options, &limited),
                    Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                        if required == shared && maximum == shared - 1
                ));
            } else {
                assert_eq!(waits, vec![0; groups]);
            }
        }
    }
}

#[cfg(feature = "mosaic-gpu")]
#[test]
fn test_mosaic_bf16_alignment() {
    let target = Target::new(12, 1).unwrap();
    let compile = |tiles| {
        let case = row(tiles, bf16::from_f32);
        let kernel = case.definition.verify().unwrap();
        Compiler.compile(&kernel, &target, &Options::default(), &KernelSchedule::default())
    };
    // A scalar cleanup is legal on the first row. A second 127-element row starts two bytes out of alignment.
    compile(1).unwrap();
    assert!(matches!(
        compile(2),
        Err(KernelCompilationError::Unsupported { operation: "async_copy", requested, .. })
            if requested == "each 16-bit copy row must start at a four-byte boundary in every program",
    ));
}

#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
#[test]
fn test_tiles_on_cuda() {
    let (measure, reverse) = match env::var("RYFT_KERNEL_TILES").as_deref() {
        Err(_) => (false, false),
        Ok("1") => (true, false),
        Ok("reverse") => (true, true),
        _ => panic!("set RYFT_KERNEL_TILES to 1 or reverse"),
    };
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        // A BF16 tail of one element cannot be served by an aligned pair.
        let case = row(1, bf16::from_f32);
        let binding = runner.binding(&case, KernelSchedule::default(), false).unwrap();
        runner.compile(&case, binding).unwrap().execute(&case, &case.samples[0]);
        compare(runner, cases::<f32, 1>(3, f32::from), false, reverse);
        compare(runner, cases::<bf16, 2>(3, bf16::from_f32), false, reverse);
        for rows in [64, 8192] {
            compare(runner, cases::<f32, 8>(rows, f32::from), measure, reverse);
            compare(runner, cases::<bf16, 8>(rows, bf16::from_f32), measure, reverse);
        }
        launched = true;
    });
    assert!(!measure || launched, "enable RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 for tile timings");
}
