//! Select one implementation of paged attention. The ordinary program, a pair of split and merge kernels
//! and a fused worker all expose the same five inputs and one normalized result. A separate scalar oracle
//! covers partial pages, non-finite padding and empty splits before any of the candidates can be timed.

use std::env;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use pretty_assertions::assert_eq;
use ryft_core::{DiskCache, MeshAxis, MeshAxisType, Tolerance};
use ryft_kernels::{
    KernelCatalog, KernelNumerics, KernelProfileError, KernelProfileTarget, KernelRequest, KernelSchedule,
};
use ryft_xla::{
    CompilationOptions, KernelExecutionFacts, KernelRegion, KernelSelectionOptions, KernelTuner, KernelTuningBudget,
    PreparedKernel, Session, Value,
};

use crate::tests::{TestPlatform, test_for_each_platform};

use super::execution::{Backend, DeviceRunner, run};
use super::qualification::{BF16_ATTENTION_RELATIVE_TOLERANCE, compare_attention, pages};
use super::{attention_xla, megakernel};

/// A CPU session can execute the ordinary reference even though none of these GPU adapters is eligible.
fn qualify(session: &Session, runner: Option<&DeviceRunner>, reload: bool) {
    let mesh = session.device_mesh().unwrap();
    let facts = KernelExecutionFacts::from_target(session.target().unwrap(), mesh).unwrap();
    let binding = runner.map(|runner| runner.binding_for(&[], KernelSchedule::default(), false).unwrap());
    let compiler = match &binding {
        Some(binding) => binding.configuration().into(),
        None => b"ordinary XLA on CPU".as_slice().into(),
    };
    let target = KernelProfileTarget::Device {
        mesh: mesh.clone(),
        execution: facts.configuration_key().unwrap().into(),
        compiler,
    };
    let split = megakernel::parallel(16);
    let (fused, binder) = megakernel::fused("fused", &split.samples);
    let tolerance = Tolerance::new(0.0, f64::from(BF16_ATTENTION_RELATIVE_TOLERANCE), 0).unwrap();
    let family = binder.family("paged decode", 1, target, KernelNumerics::Approximate(tolerance)).unwrap();
    let seeds = fused.samples.iter().map(|sample| sample.inputs.clone()).collect::<Vec<_>>();
    let expected = fused.samples.iter().map(|sample| sample.expected.clone()).collect();
    let budget = KernelTuningBudget::new(3, 4, 32, Duration::from_secs(300)).unwrap();
    let options = KernelSelectionOptions::new(budget, b"paged decode, resident, uncaptured".to_vec())
        .with_compilation_limit(6)
        .with_expected(expected);
    let compilation = CompilationOptions::new(mesh.clone());
    let ordinary = || KernelRegion::new("ordinary", compilation.clone(), attention_xla::decode);
    let candidates = match binding {
        Some(binding) => {
            let options = compilation.clone().with_kernel_compiler_binding(binding);
            vec![
                KernelRegion::new("split", options.clone(), |inputs| megakernel::decode(&split, inputs)),
                KernelRegion::kernel("fused", options, &fused.definition),
            ]
        }
        None => vec![
            KernelRegion::unsupported("split", "requires a CUDA adapter"),
            KernelRegion::unsupported("fused", "requires a CUDA adapter"),
        ],
    };
    let tuner = KernelTuner::for_session(session);
    let cancelled = AtomicBool::new(false);
    let mut catalog = KernelCatalog::new(0);
    let report = tuner
        .prepare_family(session, &family, ordinary(), candidates, &seeds, &options, &cancelled, &mut catalog, 1)
        .unwrap();
    assert_eq!(report.cache_hit(), reload);
    let statistics = session.compilation_cache().statistics();
    eprintln!("attention winner {} reload {reload} cache {statistics:?}", report.winner());
    if reload {
        assert_eq!(statistics.compilations, 0);
        assert!(statistics.persistent_hits > 0);
    }
    assert_eq!(report.candidates().len(), 3);
    for (candidate, kernels) in report.candidates().iter().zip([0, 2, 1]) {
        eprintln!("attention {candidate:?}");
        if runner.is_none() && kernels > 0 {
            assert_eq!(candidate.rejection(), Some("invalid kernel tuning request: requires a CUDA adapter"));
            assert!(candidate.samples().is_empty());
        } else {
            assert_eq!(candidate.rejection(), None);
            assert_eq!(candidate.configuration().len(), kernels);
            assert_eq!(candidate.samples().len(), 32);
        }
    }
    if runner.is_none() {
        assert_eq!(report.winner(), "ordinary");
    } else {
        let best = report.candidates().iter().min_by_key(|case| (case.median(), case.p95())).unwrap();
        assert_eq!(report.winner(), best.name());
    }

    // Repeated requests include an unseen combination of lengths. Neither the shared signature nor the
    // generation changes with the live mask. Keep the final call outstanding across catalog replacement.
    let unseen = pages(16, [1, 31]);
    let request = KernelRequest::new(1, 1);
    for sample in &fused.samples {
        let selected = catalog.select(family.profile(), request).unwrap();
        assert_eq!(selected.variant().name(), report.winner());
        assert_eq!(selected.variant().is_fallback(), report.winner() == "ordinary");
        let submission = selected.submit(sample.inputs.clone(), PreparedKernel::submit_host).unwrap();
        let outputs = submission.r#await().unwrap();
        let [Value::Array(result)] = &outputs[..] else { panic!("expected normalized attention") };
        compare_attention(report.winner(), &result.copy_to_host_bytes().unwrap(), &sample.expected[0]);
    }
    let previous = catalog
        .select(family.profile(), request)
        .unwrap()
        .submit(unseen.inputs.clone(), PreparedKernel::submit_host)
        .unwrap();
    assert_eq!(session.compilation_cache().statistics(), statistics);
    let replacement = tuner
        .prepare_family(session, &family, ordinary(), vec![], &seeds, &options, &cancelled, &mut catalog, 2)
        .unwrap();
    assert_eq!(replacement.winner(), "ordinary");
    assert_eq!(replacement.cache_hit(), reload);
    assert!(matches!(
        catalog.select(family.profile(), request),
        Err(KernelProfileError::Generation { requested: 1, published: 2 }),
    ));
    assert_eq!(previous.generation(), 1);
    let outputs = previous.r#await().unwrap();
    let [Value::Array(result)] = &outputs[..] else { panic!("expected normalized attention") };
    let previous = result.copy_to_host().unwrap();
    compare_attention(report.winner(), &previous.logical_bytes(), &unseen.expected[3]);
    let current = catalog.select(family.profile(), KernelRequest::new(2, 1)).unwrap();
    assert_eq!(current.variant().name(), "ordinary");
    assert!(current.variant().is_fallback());
    let outputs = current.submit(unseen.inputs, PreparedKernel::submit_host).unwrap().r#await().unwrap();
    let [Value::Array(result)] = &outputs[..] else { panic!("expected normalized attention") };
    family.validate_outputs(&[result.copy_to_host().unwrap()], &[previous]).unwrap();
}

#[test]
fn test_attention_fallback() {
    test_for_each_platform!(|_plugin, client, platform| {
        if platform == TestPlatform::Cpu {
            let session = Session::builder().client(client).build().unwrap();
            let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
            qualify(&session.with_device_mesh(mesh), None, false);
        }
    });
}

#[test]
fn test_attention_on_cuda() {
    let Ok(mode) = env::var("RYFT_KERNEL_SELECTION") else { return };
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            let cache = match mode.as_str() {
                "1" => None,
                "prepare" | "reload" => {
                    let path = env::var_os("RYFT_KERNEL_SELECTION_CACHE").unwrap();
                    Some(DiskCache::open(path).unwrap().with_write_thresholds(Duration::ZERO, 0))
                }
                _ => panic!("expected `1`, `prepare` or `reload`"),
            };
            let session = runner.session(true, cache).unwrap().with_device_mesh(runner.mesh().clone());
            qualify(&session, Some(runner), mode == "reload");
            launched = true;
        });
    }
    assert!(launched, "enable at least one CUDA 13 adapter");
}
