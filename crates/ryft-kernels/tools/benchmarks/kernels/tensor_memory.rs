//! Compare a native tensor-memory product and an accumulated pair against ordinary XLA on the same device. Both paths
//! use identical `BF16` matrices, `F32` accumulation and an independently computed integer reference. A separate device
//! test checks two-block `MXFP8` and `NVFP4` products.

use std::env;
use std::num::NonZeroUsize;

use serde_json::json;

use ryft::kernels::{
    Grid, KernelCallContext, KernelCallOperation, KernelCompiler, KernelDefinition, KernelOperation, KernelParameter,
    KernelParameterAccess, KernelSchedule,
};
use ryft::mosaic::kernels::gpu::{
    Compiler, GpuOperation, Options, Target, TmemOperation, tmem_matmul, tmem_matmul_sum, with_tmem_accumulator,
};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::KernelCompilerBinding;
use ryft::{
    Add, Array, ArrayElement, ArrayIrType, ArrayType, Context, DataType, Dot, DotDimensionNumbers, ParameterProjection,
    ProgramError, ProjectedValue, ReferenceRead, ReferenceWrite, StagingContext, Tracer, Typed, bf16, f4e2m1fn,
    f8e4m3fn, f16, kernel,
};

use super::execution::{Backend, DeviceRunner, Program, run, sample_digest};
use super::matrix::{check_product, measure_products};
use super::qualification::Sample;

const ROWS: usize = 128;
const CONTRACTION: usize = 16;
const COLUMNS: usize = 32;

/// A projected matrix in the enclosing kernel trace.
type Matrix<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Issue the second product into the first product's accumulator before loading the result.
fn accumulate<C>(
    left: &Matrix<C>,
    right: &Matrix<C>,
    next_left: &Matrix<C>,
    next_right: &Matrix<C>,
) -> Result<Matrix<C>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    with_tmem_accumulator(left, right, |accumulator| accumulator.accumulate(next_left, next_right))
}

/// Allocate, issue, wait, load and release a single product.
#[kernel(extension = GpuOperation)]
pub(super) fn product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(tmem_matmul(left.load(), right.load()));
}

/// Use distinct inputs for both products so stale operand storage and dropped accumulation change the answer.
#[kernel(extension = GpuOperation)]
fn sum_of_products(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(data_type = BF16, rank = 2)] next_left: &Array,
    #[input(data_type = BF16, rank = 2)] next_right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(accumulate(left.load(), right.load(), next_left.load(), next_right.load()));
}

/// Borrow both inputs so their loads stay inside the accumulator lifetime.
#[kernel(extension = GpuOperation)]
fn pipelined(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(data_type = BF16, rank = 2)] next_left: &Array,
    #[input(data_type = BF16, rank = 2)] next_right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(tmem_matmul_sum([&left, &next_left], [&right, &next_right]));
}

/// A two-by-three grid checks non-zero row and column offsets. Seven products exercise both alternating buffers with
/// different contents on reuse and an odd tail.
#[kernel(extension = GpuOperation, grid(row = a.shape()[0].div_ceil(128), column = b.shape()[1].div_ceil(32)))]
fn series<T: ArrayElement>(
    #[input(data_type = T, rank = 2, block = [128, 16], index = [row, 0])] a: &Array,
    #[input(data_type = T, rank = 2, block = [16, 32], index = [0, column])] b: &Array,
    #[input(data_type = T, rank = 2, block = [128, 16], index = [row, 0])] c: &Array,
    #[input(data_type = T, rank = 2, block = [16, 32], index = [0, column])] d: &Array,
    #[output(data_type = F32, shape = [a.shape()[0], b.shape()[1]], block = [128, 32], index = [row, column])]
    output: &mut Array,
) {
    output.store(tmem_matmul_sum([&a, &c, &c, &a, &a, &c, &a], [&b, &d, &d, &b, &b, &d, &b]));
}

/// A prime period of 251 gives adjacent tiles distinct inputs. Every partial sum has magnitude at most 7 × 16 × 125²,
/// well inside the exact `F32` integer range.
fn sample<T: ArrayElement>(shape: [usize; 2], counts: &[i32], seed: usize, convert: fn(f32) -> T) -> Sample {
    let [rows, columns] = shape;
    let mut inputs = Vec::with_capacity(counts.len() * 2);
    let mut expected = vec![0i32; rows * columns];

    for (pair, count) in counts.iter().enumerate() {
        let offset = seed * 2 + pair;
        let left = (0..rows * CONTRACTION).map(|i| ((73 * i + 37 * offset) % 251) as i32 - 125).collect::<Vec<_>>();
        let right =
            (0..CONTRACTION * columns).map(|i| ((131 * i + 97 * offset) % 251) as i32 - 125).collect::<Vec<_>>();

        for row in 0..rows {
            for column in 0..columns {
                for k in 0..CONTRACTION {
                    expected[row * columns + column] +=
                        count * left[row * CONTRACTION + k] * right[k * columns + column];
                }
            }
        }

        let encode = |values: Vec<i32>| values.into_iter().map(|v| convert(v as f32)).collect();
        inputs.push(Array::matrix(rows, CONTRACTION, encode(left)).unwrap());
        inputs.push(Array::matrix(CONTRACTION, columns, encode(right)).unwrap());
    }

    let expected = Array::matrix(rows, columns, expected.into_iter().map(|v| v as f32).collect()).unwrap();
    Sample::new(inputs, vec![expected])
}

/// Keep the compilation, reload, upload and synchronization paths identical. Only the native program stages a kernel
/// call. The control stages ordinary array operations for XLA to optimize.
fn measure(runner: &DeviceRunner, reverse: bool) {
    let target = runner.mosaic_target().with_threads_per_block(128).unwrap();
    let left = ArrayType::new_static(DataType::BF16, [ROWS, CONTRACTION]);
    let right = ArrayType::new_static(DataType::BF16, [CONTRACTION, COLUMNS]);
    let single = product::definition(&left, &right).unwrap();
    let pair = sum_of_products::definition(&left, &right, &left, &right).unwrap();
    let pipeline = pipelined::definition(&left, &right, &left, &right).unwrap();

    let serial = KernelSchedule::default();
    let shared = serial.with_buffering_depth(NonZeroUsize::new(2).unwrap());
    let specialized = shared.with_producer_warps(NonZeroUsize::new(3).unwrap());

    let options = Options::default();
    let report = Compiler.report(&pipeline.verify().unwrap(), &target, &options, &specialized);
    report.require_applied("producer_warps").unwrap();
    report.require_applied("buffering_depth").unwrap();

    for (products, mut variants) in [
        (1, vec![("tmem", &single, serial), ("xla", &single, serial)]),
        (
            2,
            vec![
                ("tmem", &pair, serial),
                ("shared", &pipeline, shared),
                ("specialized", &pipeline, specialized),
                ("xla", &pair, serial),
            ],
        ),
    ] {
        if reverse {
            variants.reverse();
        }

        let samples = [0, 1].map(|seed| sample([ROWS, COLUMNS], &[1, 1][..products], seed, bf16::from_f32));
        let digest = sample_digest(&samples);
        let mut programs = Vec::new();

        for (variant, definition, schedule) in variants {
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                target.clone(),
                options.clone(),
                schedule,
                MosaicGpuCustomCallAdapter,
                1024,
            )
            .unwrap();

            let program = runner
                .compile_inputs(variant, definition.operation().input_types(), binding, |inputs| {
                    if variant != "xla" {
                        return inputs[0].context().call_kernel(definition, &inputs);
                    }

                    let inputs = inputs.project_parameters::<ArrayType>()?;
                    let dimensions = DotDimensionNumbers::matmul();
                    let mut total = inputs[0].dot_with_accumulation_type(&inputs[1], &dimensions, DataType::F32)?;
                    if products == 2 {
                        let next = inputs[2].dot_with_accumulation_type(&inputs[3], &dimensions, DataType::F32)?;
                        total = total.add(&next)?;
                    }
                    Ok(vec![total.into_value()])
                })
                .unwrap();

            let inputs = program.upload_inputs(samples[0].inputs());
            let record = json!({
                "variant": variant, "products": products, "reverse": reverse, "samples_sha256": digest,
                "rows": ROWS, "contraction": CONTRACTION, "columns": COLUMNS,
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
            });
            programs.push((program, inputs, record));
        }

        measure_products("tensor_memory", programs, &samples);
    }
}

/// Compile and reload one native product before checking it on successive inputs.
fn compile_product(
    runner: &DeviceRunner,
    name: &str,
    definition: &KernelDefinition<GpuOperation>,
    target: Target,
    schedule: KernelSchedule,
) -> Program {
    let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
        Compiler,
        target,
        Options::default(),
        schedule,
        MosaicGpuCustomCallAdapter,
        1024,
    )
    .unwrap();

    runner
        .compile_inputs(name, definition.operation().input_types(), binding, |inputs| {
            inputs[0].context().call_kernel(definition, &inputs)
        })
        .unwrap()
}

/// Exercise both half-precision encodings under the same bounded storage and warp schedules.
fn check_series<T: ArrayElement>(runner: &DeviceRunner, convert: fn(f32) -> T) {
    let target = runner.mosaic_target().with_threads_per_block(128).unwrap();
    let rows = 2 * ROWS;
    let columns = 3 * COLUMNS;
    let left = ArrayType::new_static(T::data_type(), [rows, CONTRACTION]);
    let right = ArrayType::new_static(T::data_type(), [CONTRACTION, columns]);
    let definition = series::definition::<T>(&left, &right, &left, &right).unwrap();

    for warps in 1..=3 {
        let schedule = KernelSchedule::new()
            .with_producer_warps(NonZeroUsize::new(warps).unwrap())
            .with_buffering_depth(NonZeroUsize::new(2).unwrap())
            .with_maximum_scratch_bytes(16 * 1024);
        let program = compile_product(runner, "series", &definition, target.clone(), schedule);

        for seed in [0, 1, 0] {
            let sample = sample([rows, columns], &[4, 3], seed, convert);
            check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
        }
    }
}

/// Trace the two scale copies and the product with a separate completion wait for each operation.
fn scaled_product(sample: &Sample) -> KernelDefinition<GpuOperation> {
    let mut parameters = sample
        .inputs()
        .iter()
        .map(|input| {
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
        })
        .collect::<Vec<_>>();
    let output = sample.expected()[0].r#type().into_owned();
    parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
    let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();

    KernelDefinition::trace(call, |(references, _)| {
        let context = references[0].context();
        let bind = |operation, inputs: &[_]| {
            context.bind(KernelOperation::Extension(GpuOperation::Tmem(operation)), vec![], inputs)
        };
        let complete = |operation, inputs: &[_]| -> Result<(), ProgramError> {
            let token = bind(operation, inputs)?.remove(0);
            bind(TmemOperation::Commit, std::slice::from_ref(&token))?;
            bind(TmemOperation::Wait, &[token])?;
            Ok(())
        };

        let mut operands = vec![references[0].read()?, references[1].read()?];
        let scale_type = sample.inputs()[2].r#type();
        let data_type = scale_type.data_type();
        let blocks = scale_type.static_shape().unwrap().dimensions()[1] as u16;
        for (index, rows) in [(2, 2 * ROWS), (3, COLUMNS)] {
            let source = references[index].read()?;
            let allocation = TmemOperation::AllocateScales { rows: rows as u16, blocks, data_type };
            let scales = bind(allocation, &[])?.remove(0);
            complete(TmemOperation::CopyScales, &[source, scales.clone()])?;
            operands.push(scales);
        }

        let allocation = TmemOperation::Allocate { rows: (2 * ROWS) as u16, columns: COLUMNS as u16 };
        operands.push(bind(allocation, &[])?.remove(0));
        let product = if data_type == DataType::F8E4M3FN {
            TmemOperation::MmaNvfp4 { accumulate: false }
        } else {
            TmemOperation::MmaBlockScaled { accumulate: false }
        };
        complete(product, &operands)?;

        let result = bind(TmemOperation::Load, &operands[4..])?.remove(0);
        references[4].write(&result)?;
        for allocation in &operands[2..] {
            bind(TmemOperation::Release, std::slice::from_ref(allocation))?;
        }
        Ok(())
    })
    .unwrap()
}

/// Unit operands isolate the change in left scale at row 128. The second sample varies both operands and scales across
/// rows, columns and contraction blocks. Each term is an exact multiple of 1/16, with magnitude at most 64.
fn scaled_sample(scale_type: DataType, mixed: bool) -> Sample {
    let packed = scale_type == DataType::F8E4M3FN;
    let (contraction, width) = if packed { (128, 16) } else { (64, 32) };
    let blocks = contraction / width;
    let operand = |rows: usize, right: bool| {
        let mut values = Vec::with_capacity(rows * contraction);
        let mut scales = Vec::with_capacity(rows * blocks);
        let mut bytes = vec![0; rows * if packed { contraction / 2 } else { contraction }];
        let side = usize::from(right);

        for row in 0..rows {
            for block in 0..blocks {
                let mut scale = if mixed {
                    [0.5, 1.0, 2.0][(row + block + side) % 3]
                } else if row >= ROWS {
                    2.0
                } else {
                    1.0
                };
                if packed && mixed && (row / 5 + block + side) % 5 < 2 {
                    scale = -scale;
                }
                scales.push(scale);

                for k in block * width..(block + 1) * width {
                    let value = if mixed {
                        let index = (row * 3 + k * (5 + side) + row * k / 37) % 7;
                        [-3.0f32, 0.5, -1.0, 2.0, 1.5, -0.5, 4.0][index]
                    } else {
                        1.0
                    };
                    values.push(value * scale);

                    // `NVFP4` stores the contraction axis last in both operands, with the even element in the low
                    // nibble.
                    if packed {
                        let nibble = f4e2m1fn::from_f64(value.into()).unwrap().to_bits();
                        bytes[(row * contraction + k) / 2] |= nibble << (4 * (k % 2));
                    } else {
                        let index = if right { k * rows + row } else { row * contraction + k };
                        bytes[index] = f8e4m3fn::from_f64(value.into()).unwrap().to_bits();
                    }
                }
            }
        }

        let matrix = if packed {
            Array::matrix(rows, contraction / 2, bytes).unwrap()
        } else {
            let shape = if right { [contraction, rows] } else { [rows, contraction] };
            Array::new(ArrayType::new_static(DataType::F8E4M3FN, shape), bytes).unwrap()
        };
        let scales = Array::matrix(rows, blocks, scales).unwrap().converted_to(scale_type).unwrap();
        (matrix, scales, values)
    };

    let (left, left_scales, a) = operand(2 * ROWS, false);
    let (right, right_scales, b) = operand(COLUMNS, true);
    let mut expected = Vec::with_capacity(2 * ROWS * COLUMNS);
    for row in a.chunks_exact(contraction) {
        for column in b.chunks_exact(contraction) {
            expected.push(row.iter().zip(column).map(|(x, y)| x * y).sum::<f32>());
        }
    }
    let output = Array::matrix(2 * ROWS, COLUMNS, expected).unwrap();
    Sample::new(vec![left, right, left_scales, right_scales], vec![output])
}

#[test]
#[ignore = "requires a CUDA 13 device with two-block tensor memory products"]
fn test_tensor_memory_block_scaled_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        let target = runner.mosaic_target().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        for (name, scale_type) in [("MXFP8", DataType::F8E8M0FNU), ("NVFP4", DataType::F8E4M3FN)] {
            let samples = [false, true].map(|mixed| scaled_sample(scale_type, mixed));
            let definition = scaled_product(&samples[0]);
            let program = compile_product(runner, name, &definition, target.clone(), KernelSchedule::default());

            for sample in samples {
                check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
            }
        }
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_tensor_memory_reuse_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        check_series(runner, bf16::from_f32);
        check_series(runner, f16::from_f32);
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_tensor_memory_on_cuda() {
    let reverse = match env::var("RYFT_KERNEL_TENSOR_MEMORY").as_deref() {
        Ok("forward") | Err(env::VarError::NotPresent) => false,
        Ok("reverse") => true,
        _ => panic!("expected `forward` or `reverse`"),
    };
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        measure(runner, reverse);
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}
