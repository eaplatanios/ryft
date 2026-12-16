//! Compare ordinary XLA with an explicit CUDA kernel. Each workload has a private compilation cache. A fresh session
//! must reproduce the choice before we validate the held-out sample.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};
use std::{env, fs};

use pretty_assertions::assert_eq;
use serde_json::{Value, json};

use ryft::kernels::{
    KernelCatalog, KernelContract, KernelDefinition, KernelNumerics, KernelPipeline, KernelRequest, KernelSchedule,
};
use ryft::xla::{
    Array as XlaArray, CompilationOptions, Error, KernelCandidateReport, KernelCompilerBinding, KernelRegion,
    KernelSelectionOptions, KernelTuner, KernelTuningBudget, PreparedKernel,
};
use ryft::{
    Array, ArrayType, DataType, DiskCache, Dot, DotDimensionNumbers, Execution, Mul, ParameterProjection, ProgramError,
    Transpose, Typed, bf16, kernel,
};

use super::execution::{Backend, DeviceRunner, run, sample_digest};
use super::qualification::Sample;

/// Reads the complete contraction window for each tile. Use 32 rows for the selection comparison so Triton can
/// lower the dot on SM100 without tensor memory. Hopper WGMMA requires 64 rows.
#[kernel(grid(row = left.shape()[0] / ROWS, column = right.shape()[1] / 64))]
fn matrix_product<const ROWS: usize>(
    #[input(data_type = BF16, rank = 2, block = [ROWS, left.shape()[1]], index = [row, 0])] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 64], index = [0, column])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [ROWS, 64], index = [row, column])]
    output: &mut Array,
) {
    output.store(left.load().dot::<f32>(right.load()));
}

/// Transposes only the current key tile and applies the scale after accumulation.
#[kernel(grid(row = queries.shape()[0] / 32, column = keys.shape()[0] / 64))]
fn scaled_scores(
    #[input(data_type = BF16, rank = 2, block = [32, queries.shape()[1]], index = [row, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [64, keys.shape()[1]], index = [column, 0])] keys: &Array,
    #[input(data_type = F32, rank = 0)] scale: &Array,
    #[output(data_type = F32, shape = [queries.shape()[0], keys.shape()[0]], block = [32, 64], index = [row, column])]
    output: &mut Array,
) {
    output.store(queries.load().dot::<f32>(keys.load().transpose([1, 0])) * scale.load());
}

/// Matrix computations with independent host references and explicit tiled implementations.
#[derive(Clone, Copy, Debug)]
enum Workload {
    MatrixProduct,
    ScaledScores,
}

impl Workload {
    /// Trace the alternative on the same inputs as the ordinary region.
    fn definition(self, inputs: &[ArrayType]) -> KernelDefinition {
        match self {
            Self::MatrixProduct => matrix_product::definition::<32>(&inputs[0], &inputs[1]).unwrap(),
            Self::ScaledScores => scaled_scores::definition(&inputs[0], &inputs[1], &inputs[2]).unwrap(),
        }
    }
}

/// Generate two sets of rows with small signed values. The integer products and sums fit exactly in `F32`, and all
/// fractional inputs and scales are multiples of powers of two. Compute each answer independently of Ryft's dot.
fn sample(workload: Workload, size: usize, depth: usize, seed: usize) -> Sample {
    let unit = [1.0, 0.25, 0.125][seed];
    let left = (0..size * depth).map(|i| ((7 * i + i / 19 + 5 * seed) % 23) as i32 - 11).collect::<Vec<_>>();
    let right = (0..size * depth).map(|i| ((3 * i + i / 13 + 9 * seed) % 17) as i32 - 8).collect::<Vec<_>>();
    let scale = match workload {
        Workload::MatrixProduct => 1.0,
        Workload::ScaledScores => [2.0, 0.125, 0.375][seed],
    };
    let mut expected = Vec::with_capacity(size * size);
    for row in left.chunks_exact(depth) {
        for column in right.chunks_exact(depth) {
            let sum = row.iter().zip(column).map(|(a, b)| a * b).sum::<i32>();
            expected.push(sum as f32 * unit * unit * scale);
        }
    }

    let left = left.into_iter().map(|x| bf16::from_f32(x as f32 * unit)).collect();
    let right = right.into_iter().map(|x| bf16::from_f32(x as f32 * unit)).collect::<Vec<_>>();
    let mut inputs = vec![Array::matrix(size, depth, left).unwrap()];
    match workload {
        Workload::MatrixProduct => {
            let data = (0..right.len()).map(|i| right[(i % size) * depth + i / size]).collect();
            inputs.push(Array::matrix(depth, size, data).unwrap());
        }
        Workload::ScaledScores => {
            inputs.push(Array::matrix(size, depth, right).unwrap());
            inputs.push(Array::scalar(scale).unwrap());
        }
    }
    Sample::new(inputs, vec![Array::matrix(size, size, expected).unwrap()])
}

/// The same product with changing input values for checking reuse of a reloaded executable.
pub(super) fn product_samples<const ROWS: usize>() -> (KernelDefinition, [Sample; 3]) {
    let samples = [0, 1, 2].map(|seed| sample(Workload::MatrixProduct, 64, 32, seed));
    let [left, right] = samples[0].inputs() else { unreachable!() };
    (matrix_product::definition::<ROWS>(&left.r#type(), &right.r#type()).unwrap(), samples)
}

/// Use ordinary operations both eagerly and inside the tuner. Only the alternative can call a kernel.
fn ordinary<T: Dot + Transpose + Mul>(inputs: &[T]) -> Result<T, ProgramError> {
    let dimensions = DotDimensionNumbers::matmul();
    match inputs {
        [left, right] => left.dot_with_accumulation_type(right, &dimensions, DataType::F32),
        [queries, keys, scale] => {
            queries.dot_with_accumulation_type(&keys.transpose([1, 0])?, &dimensions, DataType::F32)?.mul(scale)
        }
        _ => unreachable!(),
    }
}

/// Emit costs in nanoseconds and retain the complete compiler decisions alongside the measured samples.
fn candidate(report: &KernelCandidateReport) -> Value {
    json!({
        "name": report.name(),
        "identity": report.identity(),
        "configuration": report.configuration(),
        "compiler_reports": report.compiler_reports(),
        "compile_ns": report.compile_time().as_nanos(),
        "startup_ns": report.startup().as_nanos(),
        "artifact_bytes": report.artifact_bytes(),
        "scratch_bytes": report.scratch_bytes(),
        "samples_ns": report.samples().iter().map(Duration::as_nanos).collect::<Vec<_>>(),
        "median_ns": report.median().unwrap().as_nanos(),
        "p95_ns": report.p95().unwrap().as_nanos(),
    })
}

/// Measure cold selection, reload and held-out qualification with the same compiler settings.
fn measure(runner: &DeviceRunner, workload: Workload, size: usize, depth: usize) {
    let seeds = [sample(workload, size, depth, 0), sample(workload, size, depth, 1)];
    let held_out = sample(workload, size, depth, 2);
    let mut row = compare(
        runner,
        &format!("{workload:?}-{size}-{depth}"),
        &seeds,
        &held_out,
        KernelNumerics::Exact,
        |inputs| workload.definition(inputs),
        |options, binding, definition| {
            let reference = KernelRegion::new("ordinary", options.clone(), |inputs| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                Ok(vec![ordinary(&inputs)?.into_value()])
            });
            let alternative =
                KernelRegion::kernel("explicit", options.with_kernel_compiler_binding(binding), definition);
            (reference, alternative)
        },
    );
    row["workload"] = json!(format!("{workload:?}"));
    row["size"] = json!(size);
    row["depth"] = json!(depth);
    eprintln!("selection {row}");
}

/// Compare two complete callers. Retrace the definition on reload and requalify both candidates on an unseen sample.
pub(super) fn compare(
    runner: &DeviceRunner,
    name: &str,
    seeds: &[Sample],
    held_out: &Sample,
    numerics: KernelNumerics,
    define: impl Fn(&[ArrayType]) -> KernelDefinition,
    regions: impl for<'a> Fn(
        CompilationOptions,
        KernelCompilerBinding,
        &'a KernelDefinition,
    ) -> (KernelRegion<'a>, KernelRegion<'a>),
) -> Value {
    let inputs = seeds[0].inputs().iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
    let outputs = seeds[0].expected().iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
    let options = CompilationOptions::new(runner.mesh.clone());
    let backend = format!("{:?}", runner.backend());
    let root =
        PathBuf::from(env::var_os("RYFT_SELECTION_CACHE").expect("set RYFT_SELECTION_CACHE to a private directory"));
    let directory = root.join(format!("{backend}-{name}"));
    fs::create_dir(&directory).unwrap();

    let mut catalog = KernelCatalog::new(0);
    let mut prepare = |samples: &[Sample], warmups, repeats, generation| {
        let cache = DiskCache::open(&directory).unwrap().with_write_thresholds(Duration::ZERO, 0);
        let session = runner.session_builder().unwrap().disk_cache(cache).build().unwrap();
        let contract = KernelContract::new(
            name,
            1,
            session.kernel_environment(&runner.mesh).unwrap(),
            numerics.clone(),
            inputs.clone(),
            outputs.clone(),
            vec![],
        )
        .unwrap();
        let budget = KernelTuningBudget::new(2, warmups, repeats, Duration::from_secs(120)).unwrap();
        let selection = KernelSelectionOptions::new(budget, format!("{backend}-cuda13-uncaptured-v1"))
            .with_expected(samples.iter().map(|sample| sample.expected().to_vec()).collect());
        let arguments = samples.iter().map(|sample| sample.inputs().to_vec()).collect::<Vec<_>>();

        let start = Instant::now();
        let binding = runner.binding_for(&[], KernelSchedule::default()).unwrap();
        let definition = define(&inputs);
        let (reference, alternative) = regions(options.clone(), binding, &definition);
        let report = KernelTuner::for_session(&session)
            .prepare_contract(
                &session,
                &contract,
                reference,
                vec![alternative],
                &arguments,
                &selection,
                &AtomicBool::new(false),
                &mut catalog,
                generation,
            )
            .unwrap();
        let elapsed = start.elapsed();
        let statistics = session.compilation_cache().statistics();
        assert_eq!(statistics.persistent_errors, 0);
        let [reference, proposed] = report.candidates() else { panic!("expected two candidates") };
        for result in [reference, proposed] {
            assert_eq!(result.rejection(), None);
            assert_eq!(result.samples().len(), repeats);
            assert!(result.artifact_bytes() > 0);
        }
        assert!(reference.compiler_reports().is_empty());
        assert_eq!(proposed.compiler_reports().len(), 1);

        // A warm selection can retain just the ordinary executable. Check the actual deployed winner either way.
        if report.cache_hit() {
            let selected = catalog.select(&contract, KernelRequest::new(generation, 1)).unwrap();
            assert_eq!(selected.variant().name(), report.winner());
            if env::var("RYFT_RESUBMISSION").as_deref() == Ok(name) {
                for mut row in measure_resubmission(selected.program(), &contract, seeds, held_out) {
                    row["backend"] = json!(backend);
                    row["workload"] = json!(name);
                    row["winner"] = json!(report.winner());
                    eprintln!("resubmission {row}");
                }
            }
            let pending = selected.submit(held_out.inputs().to_vec(), PreparedKernel::submit_host).unwrap();
            let outputs = pending.r#await().unwrap();
            let [output] = outputs.as_slice() else { panic!("expected one output") };
            let output = output.as_array().unwrap().copy_to_host().unwrap();
            contract.validate_outputs(held_out.expected(), &[output]).unwrap();
        }
        (report, elapsed, statistics)
    };

    let (report, prepare_time, cold) = prepare(seeds, 8, 96, 1);
    assert!(!report.cache_hit());
    assert_eq!(cold.compilations, 2);
    assert_eq!(cold.persistent_hits, 0);
    let (restored, reload_time, warm) = prepare(seeds, 8, 96, 2);
    assert!(restored.cache_hit());
    assert_eq!(restored.candidates(), report.candidates());
    assert_eq!(restored.winner(), report.winner());
    assert_eq!(warm.compilations, 0);
    assert_eq!(warm.persistent_hits, if restored.winner() == "ordinary" { 1 } else { 2 });

    // Requalify both executables on unseen data, including any alternative dropped from the deployed catalog.
    let (checked, _, validation) = prepare(std::slice::from_ref(held_out), 0, 1, 3);
    assert!(!checked.cache_hit());
    assert_eq!(validation.persistent_hits, 2);
    assert_eq!(catalog.generation(), 3);
    json!({
        "backend": backend, "workload": name,
        "seeds": sample_digest(seeds), "held_out": sample_digest([held_out]),
        "prepare_ns": prepare_time.as_nanos(), "reload_ns": reload_time.as_nanos(),
        "backend_compile_ns": cold.compilation_duration.as_nanos(),
        "persistent_lookup_ns": warm.persistent_lookup_duration.as_nanos(),
        "cache_hit": restored.cache_hit(), "persistent_hits": warm.persistent_hits,
        "held_out_hits": validation.persistent_hits,
        "winner": report.winner(), "identity": report.identity(),
        "candidates": report.candidates().iter().map(candidate).collect::<Vec<_>>(),
    })
}

/// Compare both paths on the same reloaded winner. Only the two tuning seeds contribute to timed calls.
fn measure_resubmission(
    program: &PreparedKernel,
    contract: &KernelContract,
    seeds: &[Sample],
    held_out: &Sample,
) -> Vec<Value> {
    let snapshots = seeds.iter().chain([held_out]).collect::<Vec<_>>();
    let resident = snapshots.iter().map(|row| program.upload(row.inputs()).unwrap()).collect::<Vec<_>>();
    let start = Instant::now();
    let bound = resident.iter().map(|inputs| program.bind(inputs.clone()).unwrap()).collect::<Vec<_>>();
    let binding = start.elapsed();
    let mut cases = [
        (1, false, 0),
        (1, true, 0),
        (1, true, 25),
        (2, false, 0),
        (2, true, 0),
        (2, true, 25),
        (4, false, 0),
        (4, true, 0),
    ];
    if env::var("RYFT_BOUNDARY_ORDER").as_deref() == Ok("reverse") {
        cases.reverse();
    }
    let mut rows = Vec::new();
    for (depth, reuse, poll_us) in cases {
        let budget = Duration::from_micros(poll_us);
        let mut row = if reuse {
            resubmit(depth, budget, &snapshots, contract, |i| bound[i].submit(), |array| array)
        } else {
            resubmit(
                depth,
                budget,
                &snapshots,
                contract,
                |i| program.submit(resident[i].clone()),
                |value| value.as_array().unwrap(),
            )
        };
        row["poll_us"] = json!(poll_us);
        row["bound"] = json!(reuse);
        row["binding_ns"] = json!(binding.as_nanos());
        rows.push(row);
    }
    rows
}

/// Measure the full stream including its final drain. The last pass checks all snapshots by request key after
/// timing. Submission and collection can both include device work. Only the residence time is per-request latency.
fn resubmit<T>(
    depth: usize,
    budget: Duration,
    snapshots: &[&Sample],
    contract: &KernelContract,
    submit: impl Fn(usize) -> Execution<Vec<T>, Error>,
    array: impl Fn(&T) -> &XlaArray,
) -> Value {
    let mut pipeline = KernelPipeline::resident(depth).unwrap();
    let mut result = Value::Null;
    for (count, timed, check) in [(32, false, false), (512, true, false), (snapshots.len() * depth, false, true)] {
        let rows = if check { snapshots.len() } else { snapshots.len() - 1 };
        let mut stamps = Vec::with_capacity(count);
        let mut calls = Vec::with_capacity(count);
        let start = Instant::now();
        for _ in 0..count {
            while stamps.len() < count && pipeline.len() < depth {
                let key = stamps.len();
                let begin = Instant::now();
                assert!(pipeline.try_submit_resident(key, || submit(key % rows)));
                stamps.push((begin, begin.elapsed().as_nanos()));
            }
            let collect = Instant::now();
            let (key, output) = pipeline.complete_with_polling(budget).unwrap();
            let output = output.unwrap();
            let ready = Instant::now();
            if check {
                let outputs = output.iter().map(|v| array(v).copy_to_host().unwrap()).collect::<Vec<_>>();
                contract.validate_outputs(snapshots[key % rows].expected(), &outputs).unwrap();
            }
            drop(output);
            let end = Instant::now();
            let (begin, submission) = stamps[key];
            calls.push([submission, (ready - collect).as_nanos(), (end - ready).as_nanos(), (end - begin).as_nanos()]);
        }
        let elapsed = start.elapsed();
        assert!(pipeline.is_empty());
        if timed {
            result = json!({"depth": depth, "elapsed_ns": elapsed.as_nanos(), "calls_ns": calls});
        }
    }
    result
}

#[test]
fn test_selection_samples() {
    for workload in [Workload::MatrixProduct, Workload::ScaledScores] {
        for seed in 0..3 {
            let sample = sample(workload, 64, 16, seed);
            let inputs = sample.inputs().iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
            let definition = workload.definition(&inputs);
            assert_eq!(definition.interpret(sample.inputs().to_vec(), 2).unwrap(), sample.expected());
            assert_eq!(ordinary(sample.inputs()).unwrap(), sample.expected()[0]);
        }
    }
}

#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and one GPU"]
fn test_selection_on_cuda() {
    let depth = env::var("RYFT_SELECTION_DEPTH").map_or(64, |value| value.parse().unwrap());
    assert!(matches!(depth, 16 | 32 | 64 | 128));
    let mut checked = false;
    for backend in [Backend::Triton, Backend::CuTile] {
        run(backend, |runner| {
            for workload in [Workload::MatrixProduct, Workload::ScaledScores] {
                for size in [256, 1024] {
                    measure(runner, workload, size, depth);
                }
            }
            checked = true;
        });
    }
    assert!(checked, "enable the Triton or cuTile adapter for this check");
}
