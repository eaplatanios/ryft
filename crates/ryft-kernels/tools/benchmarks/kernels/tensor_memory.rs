//! Compare a native tensor-memory product and an accumulated pair against ordinary XLA on the same device.
//! Both paths use identical BF16 matrices, F32 accumulation and an independently computed integer reference.

use std::env;

use serde_json::json;

use ryft::kernels::{KernelCallContext, KernelOperation, KernelSchedule};
use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, Options, tmem_matmul, with_tmem_accumulator};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::KernelCompilerBinding;
use ryft::{
    Add, Array, ArrayIrType, ArrayType, DataType, Dot, DotDimensionNumbers, ParameterProjection, ProgramError,
    ProjectedValue, StagingContext, Tracer, bf16, kernel,
};

use super::execution::{Backend, DeviceRunner, run, sample_digest};
use super::matrix::measure_products;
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
fn product(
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

/// The prime period exceeds both dimensions. Every row and column is distinct, all inputs fit exactly
/// in BF16, and every partial sum has magnitude at most 32 × 125², well inside the exact F32 integer range.
fn sample(products: usize, seed: usize) -> Sample {
    let mut inputs = Vec::with_capacity(products * 2);
    let mut expected = vec![0i32; ROWS * COLUMNS];
    for pair in 0..products {
        let offset = seed * 2 + pair;
        let left = (0..ROWS * CONTRACTION).map(|i| ((73 * i + 37 * offset) % 251) as i32 - 125).collect::<Vec<_>>();
        let right =
            (0..CONTRACTION * COLUMNS).map(|i| ((131 * i + 97 * offset) % 251) as i32 - 125).collect::<Vec<_>>();
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                for k in 0..CONTRACTION {
                    expected[row * COLUMNS + column] += left[row * CONTRACTION + k] * right[k * COLUMNS + column];
                }
            }
        }
        let encode = |values: Vec<i32>| values.into_iter().map(|v| bf16::from_f32(v as f32)).collect();
        inputs.push(Array::matrix(ROWS, CONTRACTION, encode(left)).unwrap());
        inputs.push(Array::matrix(CONTRACTION, COLUMNS, encode(right)).unwrap());
    }
    let expected = Array::matrix(ROWS, COLUMNS, expected.into_iter().map(|v| v as f32).collect()).unwrap();
    Sample::new(inputs, vec![expected])
}

/// Keep the compilation, reload, upload and synchronization paths identical. Only the native program
/// stages a kernel call. The control stages ordinary array operations for XLA to optimize.
fn measure(runner: &DeviceRunner, reverse: bool) {
    let target = runner.mosaic_target().with_threads_per_block(128).unwrap();
    let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
        Compiler,
        target,
        Options::default(),
        KernelSchedule::default(),
        MosaicGpuCustomCallAdapter,
        1024,
    )
    .unwrap();
    let left = ArrayType::new_static(DataType::BF16, [ROWS, CONTRACTION]);
    let right = ArrayType::new_static(DataType::BF16, [CONTRACTION, COLUMNS]);
    for (products, definition) in [
        (1, product::definition(&left, &right).unwrap()),
        (2, sum_of_products::definition(&left, &right, &left, &right).unwrap()),
    ] {
        let samples = [0, 1].map(|seed| sample(products, seed));
        let digest = sample_digest(&samples);
        let mut programs = Vec::new();
        for native in [!reverse, reverse] {
            let variant = if native { "tmem" } else { "xla" };
            let program = runner
                .compile_inputs(variant, definition.operation().input_types(), binding.clone(), |inputs| {
                    if native {
                        return inputs[0].context().call_kernel(&definition, &inputs);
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
