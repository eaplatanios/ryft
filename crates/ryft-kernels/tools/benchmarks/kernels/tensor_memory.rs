//! Compare a native tensor-memory product and an accumulated pair against ordinary XLA on the same device. Both paths
//! use identical `BF16` matrices, `F32` accumulation and an independently computed integer reference. Separate device
//! tests check opt-in shared memory, `I32` and `F16` accumulators, pipelined products across loop iterations, packed
//! attention tiles, centered projections, split output channels and `MXFP8` and `NVFP4` products with per-block scales.

use std::env;
use std::num::NonZeroUsize;

use serde_json::json;

use ryft::kernels::KernelOperation::Extension;
use ryft::kernels::{
    Grid, KernelCallContext, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition,
    KernelExtension, KernelOperation, KernelParameter, KernelParameterAccess, KernelSchedule, KernelSetting,
};
use ryft::mosaic::kernels::gpu::GpuOperation::Tmem;
use ryft::mosaic::kernels::gpu::{
    Compiler, GpuOperation, Launch, Mma, Options, Target, TmemOperation, tmem_matmul, tmem_matmul_sum,
    tmem_scaled_matmul, with_tmem_accumulator,
};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{KernelCompilerBinding, KernelExtension as XlaKernelExtension};
use ryft::{
    Add, Array, ArrayElement, ArrayIrType, ArrayType, BlockQuantizedValue, Compare, Context, ConvertElementType,
    DataType, Dot, DotDimensionNumbers, ParameterProjection, ProgramError, ProjectedValue, ReferenceRead,
    ReferenceWrite, ScaledDot, Slice, StagingContext, Tracer, Transpose, Typed, ValueProjection, bf16, f4e2m1fn,
    f8e4m3fn, f8e8m0fnu, f16, kernel,
};

use super::execution::{Backend, DeviceRunner, Program, run, sample_digest};
use super::matrix::{check_product, measure_products};
use super::qualification::Sample;

const ROWS: usize = 128;
const CONTRACTION: usize = 16;
const COLUMNS: usize = 32;
const LOOP_ITERATIONS: usize = 7;
const TOKENS: usize = 64;
const CELL: usize = 8;

/// Mixed inputs use signed scales when the format permits them. The cuDNN comparison requires positive scales.
#[derive(Copy, Clone, PartialEq, Eq)]
enum ScaledInputs {
    Unit,
    PositiveScales,
    Mixed,
}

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

/// Reduce packed tiles of output gradients or values. For scores the left matrix contracts the channel axis instead,
/// so the same packed cells describe a transposed key matrix.
#[kernel(extension = GpuOperation)]
fn attention_product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] packed: &Array,
    #[input(data_type = U32, rank = 0)] limit: &Array,
    #[output(data_type = F32, shape = [ROWS, packed.shape()[1] / left.shape()[1]])] output: &mut Array,
) {
    let matrix = left.load();
    let tiles = packed.tiles([1, packed.shape()[1]]).pad(0.0);
    let count = limit.load();
    let mut total = zeros::<f32>([ROWS, packed.shape()[1] / left.shape()[1]]);
    let mut index = 0u32;
    #[bound(LOOP_ITERATIONS)]
    while index < count {
        let tile = tiles
            .load([index, 0u32])
            .reshape([packed.shape()[1] / TOKENS / CELL, TOKENS / CELL, CELL, CELL])
            .transpose([1, 2, 0, 3])
            .reshape([TOKENS, packed.shape()[1] / TOKENS]);
        #[specialize]
        let right = if left.shape()[1] == TOKENS { tile } else { tile.transpose([1, 0]) };
        total += matrix.dot::<f32>(right);
        index += 1u32;
    }
    output.store(total);
}

/// Center each row of a projection and mask its originally non-positive entries. Load the two tiles in reverse product
/// order so that their uses determine which tile supplies each product.
#[kernel]
fn centered_projection(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] projections: &Array,
    #[input(data_type = BF16, rank = 2)] weights: &Array,
    #[input(data_type = U32, rank = 0)] limit: &Array,
    #[output(data_type = F32, shape = [ROWS, COLUMNS])] output: &mut Array,
) {
    let matrix = left.load();
    let first = projections.tiles([1, projections.shape()[1]]).pad(0.0);
    let second = weights.tiles([1, weights.shape()[1]]).pad(0.0);
    let count = limit.load();
    let mut total = full::<f32>([ROWS, COLUMNS], 3.0);
    let mut index = 0u32;
    #[bound(LOOP_ITERATIONS)]
    while index < count {
        let weight = second
            .load([index, 0u32])
            .reshape([COLUMNS / CELL, weights.shape()[1] / COLUMNS / CELL, CELL, CELL])
            .transpose([1, 2, 0, 3])
            .reshape([weights.shape()[1] / COLUMNS, COLUMNS]);
        let projection = first
            .load([index, 0u32])
            .reshape([projections.shape()[1] / COLUMNS / CELL, COLUMNS / CELL, CELL, CELL])
            .transpose([1, 2, 0, 3])
            .reshape([COLUMNS, projections.shape()[1] / COLUMNS]);
        let projected = matrix.dot::<f32>(projection);
        let mean = projected.sum_keep_dims([1]) / scalar::<f32>(projections.shape()[1] / COLUMNS);
        let centered = select(projected > 0.0, projected - mean, 0.0);
        total = total * (mean + 1.0) + (centered as bf16).dot::<f32>(weight);
        index += 1u32;
    }
    output.store(total);
}

/// Write each group of output channels directly to its final position.
#[kernel(extension = GpuOperation)]
fn split_product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(left.load().dot::<f32>(right.load()));
}

/// Read the output width from the scales. The right-hand side input stores channels along different axes in `MXFP8` and
/// `NVFP4`.
#[kernel(extension = GpuOperation)]
fn scaled_product<T: ArrayElement, S: ArrayElement>(
    #[input(data_type = T, rank = 2)] left: &Array,
    #[input(data_type = T, rank = 2)] right: &Array,
    #[input(data_type = S, rank = 2)] left_scales: &Array,
    #[input(data_type = S, rank = 2)] right_scales: &Array,
    #[output(data_type = F32, shape = [ROWS, right_scales.shape()[0]])] output: &mut Array,
) {
    output.store(tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load()));
}

/// Each iteration reads four consecutive tiles. An out-of-bounds scale would need a non-zero fill in `F8E8M0FNU`.
#[kernel(extension = GpuOperation)]
fn scaled_loop<T: ArrayElement, S: ArrayElement>(
    #[input(data_type = T, rank = 2)] left: &Array,
    #[input(data_type = T, rank = 2)] right: &Array,
    #[input(data_type = S, rank = 2)] left_scales: &Array,
    #[input(data_type = S, rank = 2)] right_scales: &Array,
    #[input(data_type = U32, rank = 0)] limit: &Array,
    #[output(data_type = F32, shape = [ROWS, COLUMNS])] output: &mut Array,
) {
    let a = left.tiles([ROWS, left.shape()[1]]).pad(0);
    let b = right.tiles([right.shape()[0] / LOOP_ITERATIONS, right.shape()[1]]).pad(0);
    let scales_a = left_scales.tiles([ROWS, left_scales.shape()[1]]).pad(1);
    let scales_b = right_scales.tiles([COLUMNS, right_scales.shape()[1]]).pad(1);
    let count = limit.load();
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    let mut index = 0u32;
    #[bound(LOOP_ITERATIONS)]
    while index < count {
        total += tmem_scaled_matmul(
            a.load([index, 0u32]),
            b.load([index, 0u32]),
            scales_a.load([index, 0u32]),
            scales_b.load([index, 0u32]),
        );
        index += 1u32;
    }
    output.store(total);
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
    let target = runner.mosaic_target();
    let left = ArrayType::new_static(DataType::BF16, [ROWS, CONTRACTION]);
    let right = ArrayType::new_static(DataType::BF16, [CONTRACTION, COLUMNS]);
    let single = product::definition(&left, &right).unwrap();
    let pair = sum_of_products::definition(&left, &right, &left, &right).unwrap();
    let pipeline = pipelined::definition(&left, &right, &left, &right).unwrap();

    let serial = KernelSchedule::default();
    let shared = serial.with_buffering_depth(NonZeroUsize::new(2).unwrap());
    let specialized = shared.with_producer_warps(NonZeroUsize::new(3).unwrap());

    let options = Options::default().with_launch(Launch::new(128).unwrap());
    let report = Compiler.report(&pipeline.verify().unwrap(), &target, &options, &specialized);
    report.require_applied("producer_warps").unwrap();
    report.require_applied("buffering_depth").unwrap();

    // By default, both forms of the sum run as one joint pair. A request for a buffering depth keeps the copies.
    assert_eq!(joint_products(&pair, &target, &options, &serial), 1);
    assert_eq!(joint_products(&pipeline, &target, &options, &serial), 1);
    assert_eq!(joint_products(&pipeline, &target, &options, &shared), 0);
    assert_eq!(joint_products(&pipeline, &target, &options, &specialized), 0);

    for (products, mut variants) in [
        (1, vec![("tmem", &single, serial), ("xla", &single, serial)]),
        (
            2,
            vec![
                ("tmem", &pair, serial),
                ("default", &pipeline, serial),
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

            let record = json!({
                "variant": variant, "products": products, "reverse": reverse, "samples_sha256": digest,
                "rows": ROWS, "contraction": CONTRACTION, "columns": COLUMNS,
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
            });
            programs.push((program, &samples, record));
        }

        measure_products("tensor_memory", programs);
    }
}

/// Returns the number of products that the compiler issues together with the next one.
fn joint_products(
    definition: &KernelDefinition<GpuOperation>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> usize {
    let report = Compiler.report(&definition.verify().unwrap(), target, options, schedule);
    let joint = KernelSetting::Emulated {
        requested: "mosaic_gpu.tmem.mma".to_owned(),
        effective: "joint with the next product".to_owned(),
    };
    report.settings().values().filter(|setting| **setting == joint).count()
}

/// Compile and reload a native matrix kernel before checking it on the device.
fn compile_product(
    runner: &DeviceRunner,
    name: &str,
    definition: &KernelDefinition<impl KernelExtension + Into<XlaKernelExtension>>,
    target: Target,
    options: Options,
    schedule: KernelSchedule,
) -> (Program, Program) {
    let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
        Compiler,
        target,
        options,
        schedule,
        MosaicGpuCustomCallAdapter,
        1024,
    )
    .unwrap();

    runner
        .compile_and_reload(name, definition.operation().input_types(), binding, |inputs| {
            inputs[0].context().call_kernel(definition, &inputs)
        })
        .unwrap()
}

/// Exercise both half-precision encodings under the same bounded storage and warp schedules.
fn check_series<T: ArrayElement>(runner: &DeviceRunner, convert: fn(f32) -> T) {
    let target = runner.mosaic_target();
    let options = Options::default().with_launch(Launch::new(128).unwrap());
    let rows = 2 * ROWS;
    let columns = 3 * COLUMNS;
    let left = ArrayType::new_static(T::data_type(), [rows, CONTRACTION]);
    let right = ArrayType::new_static(T::data_type(), [CONTRACTION, columns]);
    let definition = series::definition::<T>(&left, &right, &left, &right).unwrap();

    // By default, the seven products run in three pairs and a single one. The other schedules request copies.
    let joint = KernelSchedule::new().with_maximum_scratch_bytes(16 * 1024);
    let buffered = joint.with_buffering_depth(NonZeroUsize::new(2).unwrap());
    let mut schedules = vec![(joint, 3), (buffered, 0)];
    schedules.extend((1..=3).map(|warps| (buffered.with_producer_warps(NonZeroUsize::new(warps).unwrap()), 0)));

    for (schedule, joint) in schedules {
        assert_eq!(joint_products(&definition, &target, &options, &schedule), joint);
        let (_, program) = compile_product(runner, "series", &definition, target.clone(), options.clone(), schedule);

        for seed in [0, 1, 0] {
            let sample = sample([rows, columns], &[4, 3], seed, convert);
            check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
        }
    }
}

/// Give each matrix kernel read-only inputs and one write-only result.
fn product_call(sample: &Sample) -> KernelCallOperation {
    let mut parameters = sample
        .inputs()
        .iter()
        .map(|input| {
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
        })
        .collect::<Vec<_>>();
    let output = sample.expected()[0].r#type().into_owned();
    parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
    KernelCallOperation::new(Grid::empty(), parameters).unwrap()
}

/// Publish a product or scale copy before the next tensor memory access.
fn issue_and_wait<C>(operation: TmemOperation, inputs: &[Tracer<C>]) -> Result<(), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let context = inputs[0].context();
    let token = context.bind(Extension(Tmem(operation.into())), vec![], inputs)?;
    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
    Ok(())
}

/// Continue a product from an initial matrix. The element type of the result selects the type of the accumulator. If
/// `transfer` is a store or copy, use it to place the left matrix in tensor memory before the product.
fn continued_product(sample: &Sample, transfer: Option<TmemOperation>) -> KernelDefinition<GpuOperation> {
    KernelDefinition::trace(product_call(sample), |(references, _)| {
        let [left, right, initial, output] = references.as_slice() else { unreachable!() };
        let context = left.context();
        let left_type = sample.inputs()[0].r#type();
        let columns = left_type.dimension(1).value().unwrap() as u16;
        let input = TmemOperation::AllocateInput { rows: ROWS as u16, columns, data_type: left_type.data_type() };
        let data_type = sample.expected()[0].r#type().data_type();
        let allocation = TmemOperation::Allocate { rows: ROWS as u16, columns: COLUMNS as u16, data_type };

        let mut left = left.read()?;
        let mut product = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false };
        if let Some(transfer) = transfer {
            let input = context.bind(Extension(Tmem(input.into())), vec![], &[])?.remove(0);
            let inputs = [left, input.clone()];
            if transfer == TmemOperation::Copy {
                issue_and_wait(transfer, &inputs)?;
            } else {
                context.bind(Extension(Tmem(transfer.into())), vec![], &inputs)?;
            }
            left = input;
            product = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: true };
        }

        let accumulator = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
        context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[initial.read()?, accumulator.clone()])?;
        issue_and_wait(product, &[left.clone(), right.read()?, accumulator.clone()])?;

        let result =
            context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], std::slice::from_ref(&accumulator))?;
        output.write(&result[0])?;
        context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[accumulator])?;
        if transfer.is_some() {
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[left])?;
        }

        Ok(())
    })
    .unwrap()
}

/// Multiply matrices whose integer elements span `period` consecutive values centered at zero, then add `initial`. Sums
/// wrap like `I32` accumulators.
fn continued_sample(inputs: [DataType; 2], accumulator: DataType, period: usize, initial: i32) -> Sample {
    // The smallest left matrix of `I8` elements that tensor memory accepts has 64 columns.
    let contraction = 64;
    let matrix =
        |count, factor| (0..count).map(|i| (factor * i % period) as i32 - period as i32 / 2).collect::<Vec<_>>();
    let left = matrix(ROWS * contraction, 73);
    let right = matrix(contraction * COLUMNS, 131);
    let expected = (0..ROWS * COLUMNS).map(|i| {
        let row = &left[i / COLUMNS * contraction..][..contraction];
        row.iter()
            .enumerate()
            .fold(initial, |sum, (k, left)| sum.wrapping_add(left * right[k * COLUMNS + i % COLUMNS]))
    });
    let expected = expected.collect::<Vec<_>>();

    let encode = |rows, values: Vec<i32>, data_type| {
        Array::matrix(rows, values.len() / rows, values).unwrap().convert_element_type(data_type).unwrap()
    };
    let inputs = vec![
        encode(ROWS, left, inputs[0]),
        encode(contraction, right, inputs[1]),
        encode(ROWS, vec![initial; ROWS * COLUMNS], accumulator),
    ];
    Sample::new(inputs, vec![encode(ROWS, expected, accumulator)])
}

/// Keep the left-hand side input and accumulator in tensor memory across a runtime number of iterations.
fn loop_product(sample: &Sample) -> KernelDefinition<GpuOperation> {
    KernelDefinition::trace(product_call(sample), |(references, _)| {
        let [left, first, second, initial, limit, output] = references.as_slice() else { unreachable!() };
        let context = left.context();
        let input =
            TmemOperation::AllocateInput { rows: ROWS as u16, columns: COLUMNS as u16, data_type: DataType::BF16 };
        let allocation =
            TmemOperation::Allocate { rows: ROWS as u16, columns: COLUMNS as u16, data_type: DataType::F32 };
        let operand = context.bind(Extension(Tmem(input.into())), vec![], &[])?.remove(0);
        let accumulator = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);

        context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[left.read()?, operand.clone()])?;
        context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[initial.read()?, accumulator.clone()])?;

        let state = vec![context.scalar::<i64>(0)?, limit.read()?, accumulator, operand, first.clone(), second.clone()];
        let results = context.while_loop(
            LOOP_ITERATIONS,
            None,
            state,
            |_, state| state[0].less_than(&state[1]),
            |body, mut state| {
                let [index, _, accumulator, left, first, second] = state.as_slice() else { unreachable!() };
                let indices = [index.clone(), body.scalar::<i64>(0)?];
                let first = body.tile_load(first, [COLUMNS, COLUMNS], &indices, None::<bf16>)?;
                let product = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: true };
                issue_and_wait(product, &[left.clone(), first, accumulator.clone()])?;

                let sum = body
                    .bind(Extension(Tmem(TmemOperation::Load.into())), vec![], std::slice::from_ref(accumulator))?
                    .remove(0);
                body.bind(
                    Extension(Tmem(TmemOperation::Store.into())),
                    vec![],
                    &[sum.add(&sum)?, accumulator.clone()],
                )?;

                let second = body.tile_load(second, [COLUMNS, COLUMNS], &indices, None::<bf16>)?;
                issue_and_wait(product, &[left.clone(), second, accumulator.clone()])?;

                state[0] = state[0].add(&body.scalar::<i64>(1)?)?;
                Ok(state)
            },
        )?;

        let result = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &results[2..3])?;
        output.write(&result[0])?;
        for allocation in &results[2..4] {
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], std::slice::from_ref(allocation))?;
        }
        Ok(())
    })
    .unwrap()
}

/// Different column rotations in each iteration expose stale tiles after a slot wraps. The first product rotates by the
/// iteration number and the second subtracts a rotation by one more column. All sums are exact integers in `F32`.
fn loop_sample(limit: i64) -> Sample {
    let left = (0..ROWS * COLUMNS).map(|i| bf16::from_f32((i % 251) as f32 - 125.0)).collect::<Vec<_>>();
    let rows = LOOP_ITERATIONS * COLUMNS;
    let mut first = vec![bf16::ZERO; rows * COLUMNS];
    let mut second = first.clone();
    for iteration in 0..LOOP_ITERATIONS {
        let offset = iteration * COLUMNS * COLUMNS;
        for column in 0..COLUMNS {
            first[offset + (column + iteration) % COLUMNS * COLUMNS + column] = bf16::ONE;
            second[offset + (column + iteration + 1) % COLUMNS * COLUMNS + column] = -bf16::ONE;
        }
    }

    let initial = (1..=ROWS * COLUMNS).map(|i| i as f32).collect::<Vec<_>>();
    let mut expected = initial.clone();
    for iteration in 0..limit.clamp(0, LOOP_ITERATIONS as i64) as usize {
        for (row, input) in expected.chunks_exact_mut(COLUMNS).zip(left.chunks_exact(COLUMNS)) {
            for (column, sum) in row.iter_mut().enumerate() {
                let index = (column + iteration) % COLUMNS;
                *sum = 2.0 * (*sum + input[index].to_f32()) - input[(index + 1) % COLUMNS].to_f32();
            }
        }
    }

    let inputs = vec![
        Array::matrix(ROWS, COLUMNS, left).unwrap(),
        Array::matrix(rows, COLUMNS, first).unwrap(),
        Array::matrix(rows, COLUMNS, second).unwrap(),
        Array::matrix(ROWS, COLUMNS, initial).unwrap(),
        Array::scalar(limit).unwrap(),
    ];

    Sample::new(inputs, vec![Array::matrix(ROWS, COLUMNS, expected).unwrap()])
}

/// Compute each product in logical matrix order before packing any tiles. A runtime limit selects a prefix of the
/// packed rows. Without a limit the kernel reads a single ordinary matrix and splits the output channels.
fn attention_sample([contraction, columns]: [usize; 2], limit: Option<u32>) -> Sample {
    let tiles = if limit.is_some() { LOOP_ITERATIONS } else { 1 };
    let width = contraction * columns;
    let left = (0..ROWS * contraction).map(|i| (73 * i % 137) as i32 - 68).collect::<Vec<_>>();

    // Vary the stride after 257 columns so even the 512-channel result has distinct columns. The largest possible
    // partial sum is bounded by 7 × 256 × 68 × 128, below the exact integer limit of `F32`.
    let right = (0..tiles * width)
        .map(|i| ((131 * i + (i / columns) * (i % columns / 257)) % 257) as i32 - 128)
        .collect::<Vec<_>>();
    let mut expected = vec![0i32; ROWS * columns];
    for tile in right.chunks_exact(width).take(limit.unwrap_or(1) as usize) {
        for (row, result) in left.chunks_exact(contraction).zip(expected.chunks_exact_mut(columns)) {
            for (&value, values) in row.iter().zip(tile.chunks_exact(columns)) {
                for (sum, &input) in result.iter_mut().zip(values) {
                    *sum += value * input;
                }
            }
        }
    }

    let left = left.into_iter().map(|value| bf16::from_f32(value as f32)).collect();
    let mut inputs = vec![Array::matrix(ROWS, contraction, left).unwrap()];
    if let Some(limit) = limit {
        // Store eight channels of every token before moving to the next eight channels. Keys have tokens on the column
        // axis of the logical right matrix.
        let mut packed = Vec::with_capacity(right.len());
        for tile in right.chunks_exact(width) {
            for group in (0..width / TOKENS).step_by(CELL) {
                for token in 0..TOKENS {
                    for channel in group..group + CELL {
                        let index =
                            if contraction == TOKENS { token * columns + channel } else { channel * columns + token };
                        packed.push(bf16::from_f32(tile[index] as f32));
                    }
                }
            }
        }
        inputs.push(Array::matrix(tiles, width, packed).unwrap());
        inputs.push(Array::scalar(limit).unwrap());
    } else {
        let right = right.into_iter().map(|value| bf16::from_f32(value as f32)).collect();
        inputs.push(Array::matrix(contraction, columns, right).unwrap());
    }

    let expected = Array::matrix(ROWS, columns, expected.into_iter().map(|value| value as f32).collect()).unwrap();
    Sample::new(inputs, vec![expected])
}

/// Both right-hand side inputs use packed eight-by-eight cells. For repeated products each group of eight projection
/// columns has four ones, so the row scales are 0.5, 1 or 1.5 and every accumulation is exact in `F32`.
fn projection_sample(definition: &KernelDefinition, width: usize, limit: u32) -> Sample {
    let size = COLUMNS * width;
    let mut left = (0..ROWS * COLUMNS).map(|index| bf16::from_f32((index % 3) as f32 - 1.0)).collect::<Vec<_>>();
    left[COLUMNS..2 * COLUMNS].fill(bf16::ZERO);
    let mut projections = (0..LOOP_ITERATIONS * size)
        .map(|index| {
            let shift = index / CELL + index / (CELL * COLUMNS) + index / size;
            if (index + shift) % CELL < CELL / 2 { bf16::ONE } else { bf16::ZERO }
        })
        .collect::<Vec<_>>();
    let mut weights = (0..LOOP_ITERATIONS * size)
        .map(|index| bf16::from_f32((index % 5) as f32 - 2.0))
        .collect::<Vec<_>>();

    // The first projected row sums to one in source order. Read only its fifth entry so that a reassociated sum changes
    // both the scale of the non-zero seed and the centered value.
    if limit == 1 {
        left[0] = bf16::ONE;
        projections[..size].fill(bf16::ZERO);
        projections[0] = bf16::from_f32(16_777_216.0);
        projections[2] = -projections[0];
        projections[4] = bf16::ONE;
        weights[..size].fill(bf16::ZERO);
        weights[4 * CELL] = bf16::ONE;
    }

    let inputs = vec![
        Array::matrix(ROWS, COLUMNS, left).unwrap(),
        Array::matrix(LOOP_ITERATIONS, size, projections).unwrap(),
        Array::matrix(LOOP_ITERATIONS, size, weights).unwrap(),
        Array::scalar(limit).unwrap(),
    ];
    let expected = definition.interpret(inputs.clone(), 1).unwrap();
    Sample::new(inputs, expected)
}

/// XLA accepts logical elements with the contraction axis last in both operands. Prepare this layout on the host before
/// uploading either sample. All three implementations use the same scales and independent reference.
fn xla_scaled_sample(sample: &Sample) -> Sample {
    let mut inputs = sample.inputs().to_vec();
    if inputs[0].r#type().data_type() == DataType::U8 {
        for operand in &mut inputs[..2] {
            let shape = operand.r#type().static_shape().unwrap();
            let [rows, bytes] = shape.dimensions() else { unreachable!() };
            let r#type = ArrayType::new_static(DataType::F4E2M1FN, [*rows, bytes * 2]);
            let codes = operand.storage_bytes().iter().flat_map(|byte| [byte & 15, byte >> 4]).collect();
            *operand = Array::new(r#type, codes).unwrap();
        }
    } else {
        inputs[1] = inputs[1].matrix_transpose().unwrap();
    }
    Sample::new(inputs, sample.expected().to_vec())
}

/// Submit the portable four-input scaled dot to XLA for cuDNN selection.
fn xla_scaled_product(runner: &DeviceRunner, sample: &Sample) -> (Program, Program) {
    let binding = runner.binding_for(&[], KernelSchedule::default()).unwrap();
    let types = sample.inputs().iter().map(|input| ArrayIrType::from(input.r#type().into_owned())).collect();
    runner
        .compile_and_reload("xla", types, binding, |inputs| {
            let [left, right, left_scales, right_scales]: [_; 4] = inputs.try_into().unwrap();
            let left = BlockQuantizedValue::new(left, left_scales);
            let right = BlockQuantizedValue::new(right, right_scales);
            let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
            Ok(vec![left.scaled_dot(&right, Some(&dimensions), Some(DataType::F32))?])
        })
        .unwrap()
}

/// Give both implementations the same block size and shared memory budget.
fn scaled_configuration(runner: &DeviceRunner) -> (Target, Options) {
    let target = runner.mosaic_target_with_opt_in_memory();
    let options = Options::default().with_launch(Launch::new(128).unwrap());
    (target, options)
}

/// Let Mosaic place the scales, input tiles and accumulator.
fn native_scaled_product<T: ArrayElement, S: ArrayElement>(sample: &Sample) -> KernelDefinition<GpuOperation> {
    let [left, right, left_scales, right_scales] = sample.inputs() else { unreachable!() };
    scaled_product::definition::<T, S>(&left.r#type(), &right.r#type(), &left_scales.r#type(), &right_scales.r#type())
        .unwrap()
}

/// Trace the two scale copies and the product with a separate completion wait for each operation.
fn explicit_scaled_product(sample: &Sample) -> KernelDefinition<GpuOperation> {
    KernelDefinition::trace(product_call(sample), |(references, _)| {
        let context = references[0].context();

        let mut operands = vec![references[0].read()?, references[1].read()?];
        let scale_type = sample.inputs()[2].r#type();
        let data_type = scale_type.data_type();
        let shape = scale_type.static_shape().unwrap();
        let rows = shape.dimensions()[0] as u16;
        let blocks = shape.dimensions()[1] as u16;
        let columns = sample.inputs()[3].r#type().static_shape().unwrap().dimensions()[0] as u16;

        // Tensor memory allocations must be issued in nonincreasing column order.
        let allocation = TmemOperation::Allocate { rows, columns, data_type: DataType::F32 };
        let accumulator = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
        for (index, rows) in [(2, rows), (3, columns)] {
            let source = references[index].read()?;
            let allocation = TmemOperation::AllocateScales { rows, blocks, data_type };
            let scales = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
            issue_and_wait(TmemOperation::CopyScales, &[source, scales.clone()])?;
            operands.push(scales);
        }

        operands.push(accumulator);
        let product = if data_type == DataType::F8E4M3FN {
            TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false }
        } else {
            TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false }
        };
        issue_and_wait(product, &operands)?;

        let result = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &operands[4..])?.remove(0);
        references[4].write(&result)?;
        for allocation in &operands[2..] {
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], std::slice::from_ref(allocation))?;
        }
        Ok(())
    })
    .unwrap()
}

/// Unit inputs isolate the change in left scale at row 128. The mixed sample varies both inputs and scales across rows,
/// columns, contraction blocks and iterations. Each term is an exact multiple of 1/16 with magnitude at most 64, so
/// even seven products with 128 terms per element add exactly in `F32`.
fn scaled_sample(
    scale_type: DataType,
    [rows, contraction, columns]: [usize; 3],
    limit: Option<u32>,
    inputs: ScaledInputs,
) -> Sample {
    let mixed = inputs != ScaledInputs::Unit;
    let packed = scale_type == DataType::F8E4M3FN;
    let width = if packed { 16 } else { 32 };
    let blocks = contraction / width;
    let iterations = if limit.is_some() { LOOP_ITERATIONS } else { 1 };
    let operand = |rows: usize, right: bool| {
        let lines = iterations * rows;
        let mut values = Vec::with_capacity(lines * contraction);
        let mut scales = Vec::with_capacity(lines * blocks);
        let mut bytes = vec![0; lines * if packed { contraction / 2 } else { contraction }];
        let side = usize::from(right);

        for line in 0..lines {
            let row = line % rows;
            let iteration = line / rows;
            for block in 0..blocks {
                // Change the scale when a three-stage ring reuses a slot.
                let mut scale = if mixed {
                    [0.5, 1.0, 2.0][(row + block + side + iteration + iteration / 3) % 3]
                } else if row >= ROWS {
                    2.0
                } else {
                    1.0
                };
                if packed && inputs == ScaledInputs::Mixed && (row / 5 + block + side + iteration) % 5 < 2 {
                    scale = -scale;
                }
                scales.push(scale);

                for k in block * width..(block + 1) * width {
                    let value = if mixed {
                        let index = (row * 3 + k * (5 + side) + row * k / 37 + iteration) % 7;
                        [-3.0f32, 0.5, -1.0, 2.0, 1.5, -0.5, 4.0][index]
                    } else {
                        1.0
                    };
                    values.push(value * scale);

                    // `NVFP4` stores the contraction axis last in both operands, with the even element in the low
                    // nibble.
                    if packed {
                        let nibble = f4e2m1fn::from_f64(value.into()).unwrap().to_bits();
                        bytes[(line * contraction + k) / 2] |= nibble << (4 * (k % 2));
                    } else {
                        let index =
                            if right { (iteration * contraction + k) * rows + row } else { line * contraction + k };
                        bytes[index] = f8e4m3fn::from_f64(value.into()).unwrap().to_bits();
                    }
                }
            }
        }

        let matrix = if packed {
            Array::matrix(lines, contraction / 2, bytes).unwrap()
        } else {
            let shape = if right { [iterations * contraction, rows] } else { [lines, contraction] };
            Array::new(ArrayType::new_static(DataType::F8E4M3FN, shape), bytes).unwrap()
        };
        let scales = Array::matrix(lines, blocks, scales).unwrap().converted_to(scale_type).unwrap();
        (matrix, scales, values)
    };

    let (left, left_scales, a) = operand(rows, false);
    let (right, right_scales, b) = operand(columns, true);
    let mut inputs = vec![left, right, left_scales, right_scales];
    if let Some(limit) = limit {
        inputs.push(Array::scalar(limit).unwrap());
    }

    let mut expected = vec![0.0f32; rows * columns];
    let products = a.chunks_exact(rows * contraction).zip(b.chunks_exact(columns * contraction));
    for (left, right) in products.take(limit.unwrap_or(1) as usize) {
        for (row, result) in left.chunks_exact(contraction).zip(expected.chunks_exact_mut(columns)) {
            for (column, sum) in right.chunks_exact(contraction).zip(result) {
                *sum += row.iter().zip(column).map(|(x, y)| x * y).sum::<f32>();
            }
        }
    }

    Sample::new(inputs, vec![Array::matrix(rows, columns, expected).unwrap()])
}

/// Compare explicit tensor memory operations, automatic placement and XLA on the same prepacked products.
fn measure_scaled_product<T: ArrayElement, S: ArrayElement>(runner: &DeviceRunner, format: &str) {
    let (target, options) = scaled_configuration(runner);
    let schedule = KernelSchedule::default();
    let shape = [ROWS, 128, 128];
    let samples = [ScaledInputs::PositiveScales, ScaledInputs::Unit]
        .map(|inputs| scaled_sample(S::data_type(), shape, None, inputs));
    let explicit = explicit_scaled_product(&samples[0]);
    let (explicit, reloaded_explicit) =
        compile_product(runner, "explicit", &explicit, target.clone(), options.clone(), schedule);

    let native = native_scaled_product::<T, S>(&samples[0]);
    let options = options.with_mma(Mma::Tmem);
    let report = Compiler.report(&native.verify().unwrap(), &target, &options, &schedule);
    report.require_applied("mma").unwrap();
    let (native, reloaded_native) = compile_product(runner, "native", &native, target, options, schedule);

    // Native cuDNN can ignore scale signs. Check signed scales separately on both Mosaic paths.
    if T::data_type() == DataType::U8 {
        let signed = scaled_sample(S::data_type(), shape, None, ScaledInputs::Mixed);
        for program in [&explicit, &reloaded_explicit, &native, &reloaded_native] {
            check_product(program, &program.upload_inputs(signed.inputs()), &signed);
        }
    }

    let xla_samples = samples.each_ref().map(xla_scaled_sample);
    let (xla, reloaded_xla) = xla_scaled_product(runner, &xla_samples[0]);
    let mut programs = Vec::new();
    for (variant, samples, original, restored) in [
        ("explicit", &samples, explicit, reloaded_explicit),
        ("native", &samples, native, reloaded_native),
        ("xla", &xla_samples, xla, reloaded_xla),
    ] {
        for (reloaded, program) in [(false, original), (true, restored)] {
            let cudnn = variant == "xla" && program.uses_cudnn_block_scaled_dot();
            let record = json!({
                "format": format, "variant": variant, "cudnn": cudnn, "reloaded": reloaded,
                "rows": ROWS, "contraction": 128, "columns": 128, "stages": (variant != "xla").then_some(1),
                "samples_sha256": sample_digest(samples),
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
                "peak_bytes": program.peak_bytes(),
            });
            programs.push((program, samples, record));
        }
    }
    measure_products("tensor_memory_scaled_product", programs);
}

/// The complete output occupies 512 tensor memory columns before reserving any scales. Check each half against the same
/// columns of the reference using an independently allocated explicit product.
fn check_scaled_split<T: ArrayElement, S: ArrayElement>(runner: &DeviceRunner) {
    let (target, options) = scaled_configuration(runner);
    let schedule = KernelSchedule::default();
    let sample = scaled_sample(S::data_type(), [ROWS, 64, 512], None, ScaledInputs::Mixed);
    let [left, right, left_scales, right_scales] = sample.inputs() else { unreachable!() };
    let definition = native_scaled_product::<T, S>(&sample);
    let native = options.clone().with_mma(Mma::Tmem);
    let report = Compiler.report(&definition.verify().unwrap(), &target, &native, &schedule);
    let packed = T::data_type() == DataType::U8;
    let kind = if packed { "mxf4nvf4" } else { "mxf8f6f4" };
    let split =
        KernelSetting::Applied(format!("tcgen05.mma.kind::{kind}, left in shared memory, 2 × 256 output channels"));
    assert!(report.settings().values().any(|setting| setting == &split), "{report:?}");

    let (original, restored) = compile_product(runner, "split", &definition, target.clone(), native, schedule);
    for program in [original, restored] {
        check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
    }

    let axis = usize::from(!packed);
    let halves = [0, 256].map(|start| {
        let right = right.slice_axis(axis, start, start + 256, 1).unwrap();
        let scales = right_scales.slice_axis(0, start, start + 256, 1).unwrap();
        let output = sample.expected()[0].slice_axis(1, start, start + 256, 1).unwrap();
        Sample::new(vec![left.clone(), right, left_scales.clone(), scales], vec![output])
    });
    let definition = explicit_scaled_product(&halves[0]);
    let (original, restored) = compile_product(runner, "half", &definition, target, options, schedule);
    for program in [original, restored] {
        for half in &halves {
            check_product(&program, &program.upload_inputs(half.inputs()), half);
        }
    }
}

/// Reuse the same programs at zero, one, the full bound and a limit above it.
fn measure_scaled_loop<T: ArrayElement, S: ArrayElement>(runner: &DeviceRunner, format: &str) {
    let (target, options) = scaled_configuration(runner);
    let options = options.with_mma(Mma::Tmem);
    let shape = [ROWS, 128, COLUMNS];
    let samples = [7, 1].map(|limit| scaled_sample(S::data_type(), shape, Some(limit), ScaledInputs::Mixed));
    let checks = [0, 8].map(|limit| scaled_sample(S::data_type(), shape, Some(limit), ScaledInputs::Mixed));
    let [left, right, left_scales, right_scales, limit] = samples[0].inputs() else { unreachable!() };
    let definition = scaled_loop::definition::<T, S>(
        &left.r#type(),
        &right.r#type(),
        &left_scales.r#type(),
        &right_scales.r#type(),
        &limit.r#type(),
    )
    .unwrap();
    let kernel = definition.verify().unwrap();

    let mut programs = Vec::new();
    for stages in [1, 3] {
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        report.require_applied("mma").unwrap();
        if stages > 1 {
            report.require_applied("pipeline_stages").unwrap();
            let copies = report
                .settings()
                .values()
                .filter(|setting| matches!(setting, KernelSetting::Applied(name) if name == "cp.async.bulk"))
                .count();
            assert_eq!(copies, 4, "{report:?}");
        }

        let (original, restored) =
            compile_product(runner, "scaled_loop", &definition, target.clone(), options.clone(), schedule);
        for (reloaded, program) in [(false, original), (true, restored)] {
            for sample in &checks {
                check_product(&program, &program.upload_inputs(sample.inputs()), sample);
            }

            let record = json!({
                "format": format, "reloaded": reloaded, "stages": stages, "iterations": LOOP_ITERATIONS,
                "rows": ROWS, "contraction": 128, "columns": COLUMNS, "samples_sha256": sample_digest(&samples),
                "peak_bytes": program.peak_bytes(),
                "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
                "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(),
            });
            programs.push((program, &samples, record));
        }
    }
    measure_products("tensor_memory_scaled_loop", programs);
}

#[test]
#[ignore = "requires a CUDA 13 device with 225 KiB of shared memory per block"]
fn test_dynamic_shared_memory_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        // Two shared arrays of 28,800 `F32` elements require exactly 225 KiB. The transpose exchanges data across
        // threads and exercises the end of both allocations.
        let bytes = 225 * 1024;
        let target = runner.mosaic_target().with_maximum_shared_memory_bytes(bytes).unwrap();
        let input = Array::matrix(192, 150, (0..28_800).map(|index| index as f32).collect()).unwrap();
        let expected = input.matrix_transpose().unwrap();
        let sample = Sample::new(vec![input], vec![expected]);
        let definition = KernelDefinition::<GpuOperation>::trace(product_call(&sample), |(references, _)| {
            let input = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            references[1].write(input.matrix_transpose()?.value())
        })
        .unwrap();

        let schedule = KernelSchedule::default();
        let compiled =
            Compiler.compile(&definition.verify().unwrap(), &target, &Options::default(), &schedule).unwrap();
        assert_eq!(compiled.shared_memory_bytes(), bytes);

        let (_, program) = compile_product(runner, "transpose", &definition, target, Options::default(), schedule);
        check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for dynamic shared memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_tensor_memory_accumulation_type_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        let target = runner.mosaic_target();

        // Sums can cross either limit of `I32`. All partial sums of the floating-point products are exact in `F16`.
        let mut cases = vec![
            (continued_sample([DataType::I8; 2], DataType::I32, 251, i32::MAX), None),
            (continued_sample([DataType::I8; 2], DataType::I32, 251, i32::MIN), Some(TmemOperation::Store)),
            (continued_sample([DataType::I8; 2], DataType::I32, 251, i32::MIN), Some(TmemOperation::Copy)),
            (continued_sample([DataType::F16; 2], DataType::F16, 7, 1024), None),
        ];
        for left in [DataType::F8E4M3FN, DataType::F8E5M2] {
            for right in [DataType::F8E4M3FN, DataType::F8E5M2] {
                for accumulator in [DataType::F16, DataType::F32] {
                    for transfer in [None, Some(TmemOperation::Store), Some(TmemOperation::Copy)] {
                        cases.push((continued_sample([left, right], accumulator, 7, 1024), transfer));
                    }
                }
            }
        }
        for (sample, transfer) in cases {
            let definition = continued_product(&sample, transfer);
            assert_eq!(definition.interpret(sample.inputs().to_vec(), 1).unwrap(), sample.expected());
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let (_, program) =
                compile_product(runner, "continued", &definition, target.clone(), options, KernelSchedule::default());
            check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
        }
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_tensor_memory_loop_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        let target = runner.mosaic_target().with_maximum_shared_memory_bytes(64 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let samples = [-1, 0, 1, 3, 7, 8].map(loop_sample);
        let definition = loop_product(&samples[0]);
        let kernel = definition.verify().unwrap();
        for stages in [1, 3] {
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            if stages > 1 {
                let report = Compiler.report(&kernel, &target, &options, &schedule);
                report.require_applied("pipeline_stages").unwrap();
                let copies = report
                    .settings()
                    .values()
                    .filter(|setting| matches!(setting, KernelSetting::Applied(name) if name == "cp.async.bulk"))
                    .count();
                assert_eq!(copies, 2, "{report:?}");
            }

            let (_, program) = compile_product(runner, "loop", &definition, target.clone(), options.clone(), schedule);
            for sample in &samples {
                check_product(&program, &program.upload_inputs(sample.inputs()), sample);
            }
        }
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_tensor_memory_attention_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        let target = runner.mosaic_target_with_opt_in_memory();
        let options = Options::default().with_mma(Mma::Tmem);

        // Start with the value gradient Pᵀ × dO. Keep Pᵀ fixed while the output gradient changes on each iteration.
        for (name, shape, variants) in [
            ("value_gradient", [64, 64], &[(128, 1), (192, 1), (128, 3), (192, 3)][..]),
            ("values", [64, 256], &[(192, 2)]),
            ("split_values", [64, 512], &[(192, 2)]),
            ("keys", [256, 64], &[(192, 3)]),
        ] {
            let samples = [7, 1].map(|limit| attention_sample(shape, Some(limit)));
            let [left, packed, limit] = samples[0].inputs() else { unreachable!() };
            let definition = attention_product::definition(&left.r#type(), &packed.r#type(), &limit.r#type()).unwrap();
            let kernel = definition.verify().unwrap();

            let mut programs = Vec::new();
            for &(threads, stages) in variants {
                let options = options.clone().with_launch(Launch::new(threads).unwrap());
                let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
                let report = Compiler.report(&kernel, &target, &options, &schedule);
                report.require_applied("mma").unwrap();
                if stages > 1 {
                    report.require_applied("pipeline_stages").unwrap();
                }

                if shape[1] == 512 {
                    // The full sum alone needs 256 KiB. Each block must copy only its own half of each packed row.
                    let split = KernelSetting::Applied(
                        "tcgen05, left in tensor memory, 2 × 256 output channels across 2 blocks".into(),
                    );
                    assert!(report.settings().values().any(|setting| setting == &split), "{report:?}");
                }

                let (_, program) = compile_product(runner, name, &definition, target.clone(), options, schedule);
                for limit in [0, 3, 8, 0] {
                    let sample = attention_sample(shape, Some(limit));
                    check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
                }

                let record = json!({
                    "product": name, "threads": threads, "stages": stages, "iterations": 7,
                    "rows": ROWS, "contraction": shape[0], "columns": shape[1],
                });
                programs.push((program, &samples, record));
            }
            measure_products("tensor_memory_attention", programs);
        }

        // Check every channel on both sides of the split.
        let sample = attention_sample([64, 512], None);
        let [left, right] = sample.inputs() else { unreachable!() };
        let definition = split_product::definition(&left.r#type(), &right.r#type()).unwrap();
        let options = options.with_launch(Launch::new(192).unwrap());
        let schedule = KernelSchedule::default();
        let report = Compiler.report(&definition.verify().unwrap(), &target, &options, &schedule);
        let split = KernelSetting::Applied("tcgen05, left in tensor memory, 2 × 256 output channels".into());
        assert!(report.settings().values().any(|setting| setting == &split), "{report:?}");

        let (_, program) = compile_product(runner, "split", &definition, target, options, schedule);
        check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with tensor memory"]
fn test_tensor_memory_projection_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        let target = runner.mosaic_target_with_opt_in_memory();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let left = ArrayType::new_static(DataType::BF16, [ROWS, COLUMNS]);
        let limit = ArrayType::scalar(DataType::U32);

        for width in [32, 64] {
            let packed = ArrayType::new_static(DataType::BF16, [LOOP_ITERATIONS, COLUMNS * width]);
            let definition = centered_projection::definition(&left, &packed, &packed, &limit).unwrap();
            let kernel = definition.verify().unwrap();
            let samples = [7, 1].map(|limit| projection_sample(&definition, width, limit));
            let checks = [0, 2, 8].map(|limit| projection_sample(&definition, width, limit));
            let mut programs = Vec::new();
            for stages in [1, 2, 3] {
                let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
                let report = Compiler.report(&kernel, &target, &options, &schedule);
                report.require_applied("mma").unwrap();
                assert_eq!(report.require_applied("product_pipeline").is_ok(), stages > 1, "{report:?}");

                let (_, program) =
                    compile_product(runner, "projection", &definition, target.clone(), options.clone(), schedule);
                for sample in &checks {
                    check_product(&program, &program.upload_inputs(sample.inputs()), sample);
                }

                let record = json!({ "width": width, "stages": stages, "iterations": LOOP_ITERATIONS });
                programs.push((program, &samples, record));
            }
            measure_products("tensor_memory_projection", programs);
        }
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with two-block tensor memory products"]
fn test_tensor_memory_block_scaled_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        let target = runner.mosaic_target();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch);
        let schedule = KernelSchedule::default();
        for (name, scale_type, contraction) in [("MXFP8", DataType::F8E8M0FNU, 64), ("NVFP4", DataType::F8E4M3FN, 128)]
        {
            let samples = [ScaledInputs::Unit, ScaledInputs::Mixed]
                .map(|inputs| scaled_sample(scale_type, [2 * ROWS, contraction, COLUMNS], None, inputs));
            let definition = explicit_scaled_product(&samples[0]);
            let (_, program) = compile_product(runner, name, &definition, target.clone(), options.clone(), schedule);

            for sample in samples {
                check_product(&program, &program.upload_inputs(sample.inputs()), &sample);
            }
        }
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with block-scaled tensor memory products"]
fn test_tensor_memory_scaled_product_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        measure_scaled_product::<f8e4m3fn, f8e8m0fnu>(runner, "MXFP8");
        measure_scaled_product::<u8, f8e4m3fn>(runner, "NVFP4");

        check_scaled_split::<f8e4m3fn, f8e8m0fnu>(runner);
        check_scaled_split::<u8, f8e4m3fn>(runner);
        launched = true;
    });
    assert!(launched, "enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for tensor memory");
}

#[test]
#[ignore = "requires a CUDA 13 device with block-scaled tensor memory products"]
fn test_tensor_memory_scaled_loop_on_cuda() {
    let mut launched = false;
    run(Backend::Mosaic, |runner| {
        measure_scaled_loop::<f8e4m3fn, f8e8m0fnu>(runner, "MXFP8");
        measure_scaled_loop::<u8, f8e4m3fn>(runner, "NVFP4");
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
