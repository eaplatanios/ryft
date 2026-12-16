//! Check the cyclic and chunked assignments from the native worker control against the same ragged statistics.

use ryft::kernels::{KernelCallContext, KernelDefinition, KernelSchedule};
use ryft::{Array, Typed, kernel};

use super::execution::{Backend, run};
use super::qualification::Sample;

/// Every task owns one row of each result. A masked tail reads a zero length and does no work.
#[kernel(
    grid(task = cyclic(WORKERS, lengths.shape()[0].div_ceil(WORKERS * CHUNK), CHUNK)),
    requires = starts.shape()[0] == lengths.shape()[0] && values.shape()[1] == 128,
)]
fn statistics<const WORKERS: usize, const CHUNK: usize>(
    #[input(data_type = F32, rank = 2)] values: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [task], boundary = masked)] starts: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [task], boundary = masked)] lengths: &Array,
    #[output(data_type = F32, shape = [starts.shape()[0], 128], block = [1, 128], index = [task, 0], boundary = masked)]
    sums: &mut Array,
    #[output(data_type = F32, shape = [starts.shape()[0], 128], block = [1, 128], index = [task, 0], boundary = masked)]
    squares: &mut Array,
) {
    let start = starts.load_or(0i32).reshape([]);
    let length = lengths.load_or(0i32).reshape([]);
    let mut sum = zeros::<f32>([128]);
    let mut squared = zeros::<f32>([128]);
    let mut row = 0i32;
    #[bound(255)]
    while row < length {
        let value = values.dynamic_index(0, start + row).load();
        sum += value;
        squared += value * value;
        row += 1i32;
    }
    sums.store(sum.reshape([1, 128]));
    squares.store(squared.reshape([1, 128]));
}

/// Match the two changes of inputs in `workers.cu`. Share a single shape and poison unused capacity.
fn samples(tasks: usize) -> [Sample; 2] {
    let lengths = [0, 13].map(|offset| {
        (offset..offset + tasks)
            .map(|index| match index % 64 {
                0 => 255,
                16 | 32 | 48 => 63,
                position if position % 4 == 0 => 15,
                _ => (index * 3 % 7) as i32,
            })
            .collect::<Vec<_>>()
    });
    let capacity = lengths.iter().map(|rows| rows.iter().sum::<i32>()).max().unwrap().max(1) as usize;

    [0, 1].map(|generation| {
        let mut starts = Vec::with_capacity(tasks);
        let mut values = Vec::with_capacity(capacity * 128);
        let mut sums = vec![0.0f32; tasks * 128];
        let mut squares = vec![0.0f32; tasks * 128];
        for (task, &count) in lengths[generation].iter().enumerate() {
            starts.push((values.len() / 128) as i32);
            for row in 0..count as usize {
                for channel in 0..128 {
                    let value = (((task + generation * 13) * 3 + row * 7 + channel * 11) % 61) as f32 - 30.0;
                    values.push(value);
                    sums[task * 128 + channel] += value;
                    squares[task * 128 + channel] += value * value;
                }
            }
        }
        values.resize(capacity * 128, f32::NAN);
        let inputs = vec![
            Array::matrix(capacity, 128, values).unwrap(),
            Array::vector(starts).unwrap(),
            Array::vector(lengths[generation].clone()).unwrap(),
        ];
        let expected = vec![Array::matrix(tasks, 128, sums).unwrap(), Array::matrix(tasks, 128, squares).unwrap()];
        Sample::new(inputs, expected)
    })
}

/// Build both static assignments using identical arrays and task indices.
fn definitions<const WORKERS: usize>(sample: &Sample) -> [KernelDefinition; 2] {
    let [values, starts, lengths] = sample.inputs() else { unreachable!() };
    let (values, starts, lengths) = (&values.r#type(), &starts.r#type(), &lengths.r#type());
    [
        statistics::definition::<WORKERS, 1>(values, starts, lengths).unwrap(),
        statistics::definition::<WORKERS, 2>(values, starts, lengths).unwrap(),
    ]
}

#[test]
fn test_statistics() {
    for sample in samples(17) {
        for definition in definitions::<4>(&sample) {
            assert_eq!(definition.interpret(sample.inputs().to_vec(), 24).unwrap(), sample.expected());
        }
    }
}

#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and a single GPU"]
fn test_statistics_on_triton() {
    // Match the two task counts used by the native control on a B200 with 148 SMs.
    const WORKERS: usize = 4 * 148;

    run(Backend::Triton, |runner| {
        for tasks in [WORKERS + 13, 16 * WORKERS + 13] {
            let samples = samples(tasks);
            for definition in definitions::<WORKERS>(&samples[0]) {
                let binding = runner.binding_for(&[&definition], KernelSchedule::default()).unwrap();
                let program = runner
                    .compile_inputs("statistics", definition.operation().input_types(), binding, |inputs| {
                        inputs[0].context().call_kernel(&definition, &inputs)
                    })
                    .unwrap();
                for sample in &samples {
                    let inputs = program.upload_inputs(sample.inputs());
                    let (outputs, _) = program.invoke(&inputs);
                    assert_eq!(outputs.len(), sample.expected().len());
                    for (actual, expected) in outputs.iter().zip(sample.expected()) {
                        assert!(actual.copy_to_host_bytes().unwrap() == expected.storage_bytes());
                    }
                    for (actual, original) in inputs.iter().zip(sample.inputs()) {
                        assert!(actual.copy_to_host_bytes().unwrap() == original.storage_bytes());
                    }
                }
            }
        }
    });
}
