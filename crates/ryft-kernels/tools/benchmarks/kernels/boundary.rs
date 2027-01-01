//! Measure the complete read-only attention call on two post-append snapshots. Input pages and query rows stay
//! resident. The active page indices and lengths vary without specializing the program to a particular request.

use std::path::PathBuf;
use std::time::{Duration, Instant};
use std::{env, fs};

use pretty_assertions::assert_eq;
use serde_json::json;

use ryft::cuda::kernels::cutile;
use ryft::cuda::xla::CuTileBinding;
use ryft::kernels::{
    KernelCallContext, KernelCompiler, KernelDefinition, KernelNumerics, KernelPending, KernelSchedule,
};
use ryft::xla::{Array as XlaArray, CompilationOptions, KernelRegion, Session};
use ryft::{
    Array, ArrayIrType, ArrayType, Broadcast, BroadcastLike, Compare, CompilationTracer, ConvertElementType, DataType,
    Div, Dot, DotDimensionNumbers, Exp, FillLike, Gather, GatherMode, IotaLike, Maximum, Mul, OneLike,
    ParameterProjection, ProgramError, Reduce, ReductionKind, Reshape, Select, Sub, Tolerance, Transpose, Typed,
    ValueProjection, ZeroLike, bf16, kernel,
};

use super::attention::fused_paged_decode;
use super::execution::{Backend, DeviceRunner, run, upload_inputs};
use super::qualification::{BF16_ATTENTION_RELATIVE_TOLERANCE, Sample, compare_attention};
use super::selection::compare;

/// The isolated dot receives the gathered keys. Its caller must materialize those keys and consume the scores.
#[kernel(grid(row = 2, head = 8))]
fn scores(
    #[input(data_type = BF16, rank = 4, block = [1, 1, 4, 128], index = [row, head, 0, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 4, block = [1, 1, 32, 128], index = [row, head, 0, 0])] keys: &Array,
    #[output(data_type = F32, shape = [2, 8, 4, 32], block = [1, 1, 4, 32], index = [row, head, 0, 0])]
    output: &mut Array,
) {
    let query = queries.load().reshape([4, 128]);
    let key = keys.load().reshape([32, 128]);
    output.store((query.dot::<f32>(key.transpose([1, 0])) * 128.0f32.rsqrt()).reshape([1, 1, 4, 32]));
}

/// A shared prefix and separate tails. Unused positions contain NaNs so a missing value mask remains observable.
/// Reverse the order of the page maxima and stress the softmax with large logits on the held-out sample.
fn sample(seed: usize, pages: [[u32; 2]; 2], lengths: [u32; 2]) -> Sample {
    let scale = [1.0, -1.0, -128.0][seed];
    let queries = (0..2 * 32 * 128)
        .map(|i| bf16::from_f32(scale * ((i * 17 + i / 23 + seed * 5) % 31) as f32 / 64.0))
        .collect::<Vec<_>>();
    let mut keys = vec![bf16::NAN; 8 * 4 * 16 * 128];
    let mut values = keys.clone();
    for head in 0..8 {
        for row in 0..2 {
            for token in 0..lengths[row] as usize {
                let page = pages[row][token / 16] as usize;
                let start = ((head * 4 + page) * 16 + token % 16) * 128;
                for i in start..start + 128 {
                    let sign = if token < 16 { 1.0 } else { -1.0 };
                    keys[i] = bf16::from_f32(sign * ((i * 7 + i / 41 + seed) % 37) as f32 / 64.0);
                    values[i] = bf16::from_f32((1 + (i * 13 + i / 11 + seed) % 29) as f32 / 16.0);
                }
            }
        }
    }

    // Follow logical token order directly. This reference uses neither the gathered arrays nor the kernel's
    // partial reductions. The contract rounds unnormalized weights before the value dot.
    let mut expected = vec![bf16::ZERO; queries.len()];
    for row in 0..2 {
        for head in 0..32 {
            let q = (row * 32 + head) * 128;
            let mut logits = Vec::new();
            for token in 0..lengths[row] as usize {
                let page = pages[row][token / 16] as usize;
                let k = ((head / 4 * 4 + page) * 16 + token % 16) * 128;
                let dot = (0..128).map(|i| queries[q + i].to_f32() * keys[k + i].to_f32()).sum::<f32>();
                logits.push((dot / 128.0f32.sqrt(), k));
            }
            let maximum = logits.iter().map(|&(score, _)| score).fold(f32::NEG_INFINITY, f32::max);
            let mut weighted = [0f32; 128];
            let mut denominator = 0.0;
            for (score, k) in logits {
                let weight = (score - maximum).exp();
                denominator += weight;
                for i in 0..128 {
                    weighted[i] += bf16::from_f32(weight).to_f32() * values[k + i].to_f32();
                }
            }
            for i in 0..128 {
                expected[q + i] = bf16::from_f32(weighted[i] / denominator.max(1.0));
            }
        }
    }
    let rows = ArrayType::new_static(DataType::BF16, [2, 32, 128]);
    let pool = ArrayType::new_static(DataType::BF16, [8, 4, 16, 128]);
    Sample::new(
        vec![
            Array::from_elements(rows.clone(), &queries).unwrap(),
            Array::from_elements(pool.clone(), &keys).unwrap(),
            Array::from_elements(pool, &values).unwrap(),
            Array::from_elements(ArrayType::new_static(DataType::U32, [2, 1, 2]), pages.as_flattened()).unwrap(),
            Array::matrix(2, 1, lengths.to_vec()).unwrap(),
        ],
        vec![Array::from_elements(rows, &expected).unwrap()],
    )
}

/// Alternate full and partial tails and change prefix placement. The last sample is reserved for qualification
/// after deployment and includes an inactive row.
fn samples() -> [Sample; 3] {
    [sample(0, [[0, 1], [0, 2]], [17, 32]), sample(1, [[3, 2], [3, 1]], [31, 21]), sample(2, [[3, 1], [0, 2]], [0, 25])]
}

/// The ordinary XLA and scores-only callers share all operations surrounding the score dot.
pub(super) fn decode<T>(inputs: &[T], score: impl FnOnce(T, T) -> Result<T, ProgramError>) -> Result<T, ProgramError>
where
    T: Typed<Type = ArrayType>
        + Gather
        + Transpose
        + Reshape
        + Broadcast
        + BroadcastLike
        + IotaLike
        + Compare
        + Select
        + FillLike
        + ZeroLike
        + OneLike
        + Reduce
        + Sub
        + Exp
        + ConvertElementType
        + Dot
        + Div
        + Maximum,
{
    let [queries, keys, values, table, lengths] = inputs else { unreachable!() };
    let indices = table.reshape([2, 2])?;
    let gather = |pool: &T| {
        pool.gather_axis(&indices, 1, GatherMode::Clip)?
            .transpose([1, 0, 2, 3, 4])?
            .reshape([2, 8, 32, 128])
    };
    let scores = score(queries.reshape([2, 8, 4, 128])?, gather(keys)?)?;
    let values = gather(values)?;
    let lengths = lengths.reshape([2])?.broadcast(ArrayType::new_static(DataType::U32, [2, 32]), &[0])?;
    let active = lengths.iota_like(1, DataType::U32)?.less_than(&lengths)?;
    let values = active.broadcast_like(&values, &[0, 2])?.select(&values, &values.zero_like()?)?;
    let mask = active.broadcast_like(&scores, &[0, 3])?;
    let scores = mask.select(&scores, &scores.fill_like(f32::MIN)?)?;
    let maximum = scores.reduce(&[3], ReductionKind::Max)?.reshape([2, 8, 4, 1])?;
    let weights = scores.sub(&maximum)?.exp()?;
    let weights = mask.select(&weights, &weights.zero_like()?)?;
    let sum = weights.reduce(&[3], ReductionKind::Sum)?.reshape([2, 8, 4, 1])?;
    let product = weights.convert_element_type(DataType::BF16)?.dot_with_accumulation_type(
        &values,
        &DotDimensionNumbers::new(vec![3], vec![2], vec![0, 1], vec![0, 1]),
        DataType::F32,
    )?;
    product
        .div(&sum.maximum(&sum.one_like()?)?)?
        .convert_element_type(DataType::BF16)?
        .reshape([2, 32, 128])
}

/// Batched ordinary dot with the same accumulation and scale as the explicit call.
pub(super) fn ordinary_scores<T: Dot + Mul + FillLike>(query: T, key: T) -> Result<T, ProgramError> {
    let dimensions = DotDimensionNumbers::new(vec![3], vec![3], vec![0, 1], vec![0, 1]);
    let dot = query.dot_with_accumulation_type(&key, &dimensions, DataType::F32)?;
    dot.mul(&dot.fill_like(128.0f32.sqrt().recip())?)
}

/// The definition sees already gathered keys with the row and head axes grouped like the queries.
fn score_kernel() -> KernelDefinition {
    scores::definition(
        &ArrayType::new_static(DataType::BF16, [2, 8, 4, 128]),
        &ArrayType::new_static(DataType::BF16, [2, 8, 32, 128]),
    )
    .unwrap()
}

/// Keep all three choices on the same input signature. Only the scores-only call has private gathered operands.
fn definition(variant: &str, inputs: &[ArrayType]) -> KernelDefinition {
    let [queries, keys, values, table, lengths] = inputs else { unreachable!() };
    match variant {
        "scores" => score_kernel(),
        "fused" => fused_paged_decode::definition::<0, bf16, bf16>(queries, keys, values, table, lengths).unwrap(),
        "unrolled" => fused_paged_decode::definition::<2, bf16, bf16>(queries, keys, values, table, lengths).unwrap(),
        _ => unreachable!(),
    }
}

/// Keep the remaining reductions and the value dot visible to XLA when only the scores are explicit.
fn explicit(
    scores_only: bool,
    definition: &KernelDefinition,
    inputs: Vec<CompilationTracer<Session>>,
) -> Result<Vec<CompilationTracer<Session>>, ProgramError> {
    if !scores_only {
        return inputs[0].context().call_kernel(definition, &inputs);
    }
    let inputs = inputs.project_parameters::<ArrayType>()?;
    let output = decode(&inputs, |query, key| {
        let arguments = [query.into_value(), key.into_value()];
        let result = arguments[0].context().call_kernel(definition, &arguments)?.remove(0);
        Ok(ValueProjection::<ArrayType>::into_projected(result)?)
    })?;
    Ok(vec![output.into_value()])
}

/// Check the explicit caller directly against the host oracle too. Approximate equality with the tuner's
/// ordinary reference alone would allow two successive rounding errors.
fn check_explicit(runner: &DeviceRunner, scores_only: bool, definition: &KernelDefinition, samples: &[Sample]) {
    let types = samples[0].inputs().iter().map(|input| ArrayIrType::Array(input.r#type().into_owned())).collect();
    let binding = runner.binding_for(&[definition], KernelSchedule::default()).unwrap();
    let program = runner
        .compile_inputs("boundary", types, binding, |inputs| explicit(scores_only, definition, inputs))
        .unwrap();
    for sample in samples {
        let (outputs, _) = program.invoke(&program.upload_inputs(sample.inputs()));
        let [output] = outputs.as_slice() else { panic!("expected one attention output") };
        let output = output.copy_to_host().unwrap();
        compare_attention("explicit", &output.logical_bytes(), &sample.expected()[0]);
    }
}

#[test]
fn test_boundary_samples() {
    let scores = score_kernel();
    for sample in samples() {
        let arrays = sample.inputs();
        let expected = &sample.expected()[0];
        let ordinary = decode(arrays, ordinary_scores).unwrap();
        let explicit = decode(arrays, |query, key| Ok(scores.interpret(vec![query, key], 16)?.remove(0))).unwrap();
        let types = arrays.iter().map(|a| a.r#type().into_owned()).collect::<Vec<_>>();
        assert_eq!(ordinary, explicit);
        compare_attention("ordinary", &ordinary.logical_bytes(), expected);
        for variant in ["fused", "unrolled"] {
            let fused = definition(variant, &types).interpret(arrays.to_vec(), 16).unwrap();
            compare_attention(variant, &fused[0].logical_bytes(), expected);
        }
    }
}

/// Export the exact snapshots and independent answers for a separate library process.
#[test]
#[ignore = "writes inputs for the external attention comparison"]
fn test_export_boundary_samples() {
    let directory = PathBuf::from(env::var_os("RYFT_BOUNDARY_INPUTS").unwrap());
    fs::create_dir(&directory).unwrap();
    for (seed, sample) in samples().iter().enumerate() {
        for (index, array) in sample.inputs().iter().chain(sample.expected()).enumerate() {
            fs::write(directory.join(format!("{seed}-{index}")), array.logical_bytes()).unwrap();
        }
    }
}

#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and one GPU"]
fn test_boundary_on_cuda() {
    let samples = samples();
    let mut variants = ["scores", "fused", "unrolled"];
    let workload = env::var("RYFT_RESUBMISSION").ok();
    if let Some(name) = &workload {
        assert!(variants.contains(&name.as_str()), "unknown attention workload");
    }
    let mut backends = [Backend::Triton, Backend::CuTile];
    if env::var("RYFT_BOUNDARY_ORDER").as_deref() == Ok("reverse") {
        variants.reverse();
        backends.reverse();
    }
    let mut checked = false;
    for backend in backends {
        run(backend, |runner| {
            for variant in variants {
                if workload.as_deref().is_some_and(|name| name != variant) {
                    continue;
                }
                let scores_only = variant == "scores";
                let define = |inputs: &[ArrayType]| definition(variant, inputs);
                let tolerance = Tolerance::new(0.0, f64::from(BF16_ATTENTION_RELATIVE_TOLERANCE), 0).unwrap();
                let row = compare(
                    runner,
                    variant,
                    &samples[..2],
                    &samples[2],
                    KernelNumerics::Approximate(tolerance),
                    define,
                    |options, binding, definition| {
                        let reference = KernelRegion::new("ordinary", options.clone(), |inputs| {
                            let inputs = inputs.project_parameters::<ArrayType>()?;
                            Ok(vec![decode(&inputs, ordinary_scores)?.into_value()])
                        });
                        let options = options.with_kernel_compiler_binding(binding);
                        let alternative = KernelRegion::new(variant, options, move |inputs| {
                            explicit(scores_only, definition, inputs)
                        });
                        (reference, alternative)
                    },
                );
                let types = samples[0].inputs().iter().map(|a| a.r#type().into_owned()).collect::<Vec<_>>();
                check_explicit(runner, scores_only, &define(&types), &samples);
                eprintln!("boundary {row}");
            }
            checked = true;
        });
    }
    assert!(checked, "enable the Triton or cuTile adapter for this check");
}

/// Include output release and the last wait. Every request must finish before the next one starts.
fn measure_completion(
    path: &str,
    binding: Duration,
    mut call: impl FnMut(usize, Instant) -> (Duration, Vec<XlaArray>),
) {
    for i in 0..32 {
        drop(call(i % 2, Instant::now()));
    }
    let mut calls = Vec::with_capacity(512);
    let start = Instant::now();
    for i in 0..512 {
        let begin = Instant::now();
        let (submit, results) = call(i % 2, begin);
        let ready = begin.elapsed();
        drop(results);
        let elapsed = begin.elapsed();
        calls.push([submit, ready - submit, elapsed - ready, elapsed].map(|time| time.as_nanos()));
    }
    let elapsed = start.elapsed();
    let fields = json!({
        "path": path,
        "binding_ns": binding.as_nanos(),
        "elapsed_ns": elapsed.as_nanos(),
        "calls_ns": calls,
    });
    eprintln!("completion {fields}");
}

/// Keep selection out of the comparison. Both paths use the same authored kernel, schedule and resident inputs.
#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and one GPU"]
fn test_single_completion_on_cuda() {
    let mut checked = false;
    run(Backend::CuTile, |runner| {
        let samples = samples();
        let types = samples[0].inputs().iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
        let definition = definition("fused", &types);
        let session = runner.session_builder().unwrap().build().unwrap().with_device_mesh(runner.mesh.clone());
        let schedule = KernelSchedule::default();
        let binding = runner.binding_for(&[&definition], schedule).unwrap();
        let options = CompilationOptions::new(runner.mesh.clone()).with_kernel_compiler_binding(binding.clone());
        let compiled = session.compile_kernel(&definition, options, 128).unwrap();
        let loaded = session.load_kernel(&compiled, &binding, &runner.mesh).unwrap();
        let verified = definition.verify().unwrap();
        let target = runner.cutile_target();
        let compiled = cutile::Compiler::from_env()
            .compile(&verified, &target, &cutile::Options::default(), &schedule)
            .unwrap();
        let snapshots = samples.each_ref().map(|sample| upload_inputs(&session, sample.inputs()));
        let start = Instant::now();
        let calls = snapshots.clone().map(|inputs| loaded.bind(inputs).unwrap());
        let pjrt = start.elapsed();
        let start = Instant::now();
        let mut direct = snapshots.map(|inputs| {
            // SAFETY: The local compiler generated this exact, fully writing program. The three snapshots have
            // valid page indices and lengths. We keep the primary context and inputs live without donation or capture.
            unsafe { CuTileBinding::new(&verified, compiled.clone(), inputs) }.unwrap()
        });
        let native = start.elapsed();
        let mut paths = ["pjrt", "direct"];
        if env::var("RYFT_BOUNDARY_ORDER").as_deref() == Ok("reverse") {
            paths.reverse();
        }
        for path in paths {
            if path == "direct" {
                measure_completion(path, native, |i, start| {
                    let pending = direct[i].submit().unwrap();
                    (start.elapsed(), pending.r#await().unwrap())
                });
            } else {
                measure_completion(path, pjrt, |i, start| {
                    let pending = calls[i].submit();
                    (start.elapsed(), pending.r#await().unwrap())
                });
            }
        }

        for ((mut binding, call), sample) in direct.into_iter().zip(calls).zip(samples) {
            let expected = call.submit().r#await().unwrap();
            let outputs = binding.submit().unwrap().r#await().unwrap();
            binding.shutdown().unwrap();
            let reference = expected[0].copy_to_host().unwrap().logical_bytes();
            compare_attention("pjrt", &reference, &sample.expected()[0]);
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].copy_to_host().unwrap().logical_bytes(), reference);
        }
        checked = true;
    });
    assert!(checked, "enable cuTile for the single-request benchmark");
}
