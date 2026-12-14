//! Freeze a single set of bytes for ordinary XLA, three explicit adapters and independent Python implementations.
//! The timing protocol and numerical checks are shared with `tools/kernel_comparison.py`.

use std::env;
use std::time::Instant;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{
    Array, ArrayType, CompilationTracer, DataType, Dot, DotDimensionNumbers, Gather, GatherMode, ParameterProjection,
    ProgramError, Reshape, Typed,
};
use ryft_kernels::KernelSchedule;
use ryft_xla::Session;
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};

use super::execution::{Backend, DeviceRunner, Program, run};
use super::qualification::{Case, Sample, compare_attention};
use super::workloads::{Pattern, Workload};
use super::{attention_xla, matmul, megakernel};

/// One program per route. Repeated routes must produce a result in every requested position.
#[kernel(grid(slot = indices.shape()[0]))]
fn routed(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[input(data_type = F32, rank = 3)] weights: &Array,
    #[input(data_type = U32, rank = 1, block = [1], index = [slot])] indices: &Array,
    #[output(data_type = F32, shape = [indices.shape()[0], 32], block = [1, 32], index = [slot, 0])] output: &mut Array,
) {
    let expert = indices.load().reshape([]);
    let matrices = weights.tiles([1, 32, 32]).pad(0.0);
    let matrix = matrices.load([expert, 0u32, 0u32]).reshape([32, 32]);
    output.store((matrix * input.load()).sum([1]).reshape([1, 32]));
}

/// Exact dyadic inputs keep even the largest partial sum representable in F32 for any reduction order.
fn elements(size: usize, stride: usize) -> Vec<f32> {
    (0..size).map(|i| ((i * stride % 29) as f32 - 14.0) / 8.0).collect()
}

fn product(name: &'static str, m: usize, k: usize, n: usize) -> Case {
    let left = elements(m * k, 7);
    let right = elements(k * n, 13);
    let mut expected = vec![0f32; m * n];
    for row in 0..m {
        for column in 0..n {
            expected[row * n + column] = (0..k).map(|i| left[row * k + i] * right[i * n + column]).sum();
        }
    }
    let left = Array::matrix(m, k, left).unwrap();
    let right = Array::matrix(k, n, right).unwrap();
    let definition = matmul::definition(&left.r#type(), &right.r#type()).unwrap();
    Case::new(name, definition, vec![left, right], Array::matrix(m, n, expected).unwrap())
}

fn projection() -> Case {
    let input = elements(32, 9);
    let weights = elements(4 * 32 * 32, 11);
    let routes = vec![3u32, 0, 3, 1];
    let mut expected = Vec::new();
    for &expert in &routes {
        let start = expert as usize * 32 * 32;
        for row in weights[start..start + 32 * 32].as_chunks::<32>().0 {
            expected.push(row.iter().zip(&input).map(|(a, b)| a * b).sum::<f32>());
        }
    }
    let input = Array::matrix(1, 32, input).unwrap();
    let weights = Array::from_elements(ArrayType::new_static(DataType::F32, [4, 32, 32]), &weights).unwrap();
    let indices = Array::vector(routes).unwrap();
    let definition = routed::definition(&input.r#type(), &weights.r#type(), &indices.r#type()).unwrap();
    Case::new("routed", definition, vec![input, weights, indices], Array::matrix(4, 32, expected).unwrap())
}

fn fixtures() -> Vec<Case> {
    let mut cases = vec![product("product", 64, 64, 64), product("tail", 29, 35, 17), projection()];
    for (name, rows, slots, pattern) in [
        ("short", 1, 1, Pattern::Full),
        ("skewed", 4, 3, Pattern::Skewed),
        ("permuted", 4, 3, Pattern::Permuted),
        ("empty", 1, 1, Pattern::Empty),
    ] {
        let sample = Workload::new(rows, 1, 1, slots, 16).sample(pattern);
        let (fused, _) = megakernel::fused(name, &[sample]);
        cases.push(fused);
    }
    cases
}

fn ordinary(inputs: Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    if inputs.len() == 5 {
        return attention_xla::decode(inputs);
    }
    let inputs = inputs.project_parameters::<ArrayType>()?;
    let output = match inputs.as_slice() {
        [left, right] => left.dot_with_accumulation_type(
            right,
            &DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![]),
            DataType::F32,
        )?,
        [input, weights, indices] => weights.gather_axis(indices, 0, GatherMode::Clip)?.dot_with_accumulation_type(
            &input.reshape([32])?,
            &DotDimensionNumbers::new(vec![2], vec![0], vec![], vec![]),
            DataType::F32,
        )?,
        _ => unreachable!(),
    };
    Ok(vec![output.into_value()])
}

fn encode(array: &Array) -> Json {
    let ty = array.r#type();
    json!({
        "shape": ty.static_shape().unwrap().dimensions(),
        "dtype": format!("{:?}", ty.data_type()),
        "hex": hex::encode(array.logical_bytes()),
    })
}

fn fixture(case: &Case) -> Json {
    let Sample { inputs, expected } = &case.samples[0];
    let data = json!({
        "case": case.name, "inputs": inputs.iter().map(encode).collect::<Vec<_>>(), "expected": encode(&expected[0]),
    });
    let hash = Sha256::digest(serde_json::to_vec(&data).unwrap());
    json!({"data": data, "id": hex::encode(hash)})
}

#[test]
fn test_fixtures() {
    let cases = fixtures();
    for case in &cases {
        if case.samples[0].inputs.len() == 5 {
            let sample = &case.samples[0];
            let result = case.definition.interpret(sample.inputs.clone(), 1024).unwrap();
            compare_attention(case.name, &result[0].logical_bytes(), &sample.expected[0]);
        } else {
            case.check();
        }
    }
    if let Some(path) = env::var_os("RYFT_KERNEL_FIXTURES") {
        std::fs::write(path, serde_json::to_vec(&cases.iter().map(fixture).collect::<Vec<_>>()).unwrap()).unwrap();
    }
}

/// A trace-only readback of a distinctive size brackets each resident call with its normal output readback.
/// Leave both transfers outside the synchronized resident measurement.
fn measure(case: &Case, program: Program, start: Instant, profile: bool) -> Json {
    let sample = &case.samples[0];
    let inputs = program.upload(sample);
    let check = |bytes: &[u8]| {
        if inputs.len() == 5 {
            compare_attention(case.name, bytes, &sample.expected[0]);
        } else {
            case.compare(bytes, &sample.expected[0]);
        }
    };
    let first = program.invoke(&inputs).0[0].copy_to_host_bytes().unwrap();
    check(&first);
    let first_ns = start.elapsed().as_nanos();
    for _ in 0..3 {
        assert_eq!(program.invoke(&inputs).0[0].copy_to_host_bytes().unwrap(), first);
    }
    let marker = profile.then(|| program.upload_inputs(&[Array::vector(vec![0u32; 331]).unwrap()]));
    let mut samples = Vec::new();
    for index in 0..15 {
        if let Some(marker) = &marker {
            assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1324);
        }
        let (output, elapsed) = program.invoke(&inputs);
        assert_eq!(output[0].copy_to_host_bytes().unwrap(), first);
        let start = Instant::now();
        let delivered = program.invoke(&program.upload(sample)).0[0].copy_to_host_bytes().unwrap();
        let delivery = start.elapsed();
        assert_eq!(delivered, first);
        samples.push(json!([index, elapsed.as_nanos(), delivery.as_nanos()]));
    }
    for (array, expected) in inputs.iter().zip(&sample.inputs) {
        assert_eq!(array.copy_to_host_bytes().unwrap(), expected.logical_bytes());
    }
    json!({
        "output": hex::encode(first), "samples": samples, "first_ns": first_ns,
        "compile_ns": program.compilation_duration().as_nanos(), "reload_ns": program.reload_duration().as_nanos(),
        "artifact": program.artifact_bytes(), "workspace": program.scratch_bytes(),
    })
}

fn trial(runner: &DeviceRunner, case: &Case, variant: &str, profile: bool) {
    let start = Instant::now();
    let implementation = if variant == "ordinary" { "XLA".to_owned() } else { format!("Ryft-{:?}", runner.backend) };
    let result = if variant == "ordinary" {
        runner.compile_program(case.name, case, None, ordinary).map_err(|error| error.to_string())
    } else {
        runner
            .binding(case, KernelSchedule::default(), variant == "alternate")
            .and_then(|binding| runner.compile(case, binding).map_err(|error| error.to_string()))
    };
    let result = match result {
        Ok(program) => measure(case, program, start, profile),
        Err(reason) => json!({"rejected": reason}),
    };
    let row = json!({
        "id": fixture(case)["id"], "case": case.name, "implementation": implementation, "variant": variant,
        "profile": profile, "result": result,
    });
    eprintln!("comparison {row}");
}

#[test]
fn test_comparison_on_cuda() {
    let Ok(mode) = env::var("RYFT_KERNEL_COMPARISON") else { return };
    assert!(matches!(mode.as_str(), "run" | "trace"));
    let cases = fixtures();
    for backend in [Backend::Mosaic, Backend::Triton, Backend::CuTile] {
        run(backend, |runner| {
            for case in &cases {
                if matches!(backend, Backend::Mosaic) {
                    trial(runner, case, "ordinary", mode == "trace");
                }
                for variant in ["default", "alternate"] {
                    trial(runner, case, variant, mode == "trace");
                }
            }
        });
    }
    eprintln!("comparison_end ryft");
}
