//! Checks the cache append independently and compares ordinary and direct expert projections on resident routes.
//!
//! For a dedicated CUDA run, configure `RYFT_CUTILE_TILEIRAS`
//! and disable command buffers with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`. Run
//! `test_append_on_cuda` with `RYFT_INKLING_2_COMPARE_APPEND=1` for the cache update or
//! `test_projections_on_cuda` with `RYFT_INKLING_2_COMPARE_PROJECTIONS=1` for the integer controls.
//! For the rounding probes, run `test_gate_up_on_cuda` with `RYFT_INKLING_2_COMPARE_GATE_UP=1` or
//! `test_down_on_cuda` with `RYFT_INKLING_2_COMPARE_DOWN=1`. Run each in isolation with `--nocapture`.
//! Each shape emits one JSON record in execution order. Use `RYFT_KERNEL_SELECTION=prepare` with
//! `test_selection_on_cuda` and an empty `RYFT_KERNEL_SELECTION_CACHE` directory to qualify and publish a
//! gate and up implementation. Repeat with `RYFT_KERNEL_SELECTION=reload` in a fresh process to check reuse.

use std::error::Error;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use ryft_core::{
    Add, Array as HostArray, ArrayType, Compare, ConvertElementType, DataType, DiskCache, Div, FillLike, Iota,
    MeshAxis, MeshAxisType, Mul, ParameterProjection, ProgramError, Reduce, ReductionKind, Rem, Reshape, Select, Sub,
    Typed, Value, bf16,
};
use ryft_cuda::xla::CUDA_KERNEL_CUSTOM_CALL_TARGET;
use ryft_kernels::{KernelCatalog, KernelContract, KernelNumerics, KernelRequest};
use ryft_models::{ExpertProjector, FloatingExpertProjector, Inkling2Configuration};
use ryft_xla::{
    Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, KernelRegion, KernelSelectionOptions,
    KernelTuner, KernelTuningBudget, Platform, PreparedKernel, RuntimeExtensions, RuntimeRequirement, Session,
    Value as XlaValue,
};
use serde_json::json;

use super::{DirectExpertProjector, append, binding, target};

/// Shared and grouped integer controls followed by the corresponding rounding probes.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Fixture {
    Shared,
    Grouped,
    GateUp,
    Down,
}

/// The selection probe shares both the input generator and the standalone ordinary executable with the
/// paired comparison. It has its own measurement budget and always leaves the grouped down projection alone.
#[derive(Copy, Clone)]
enum Trial {
    Reference,
    Paired,
    Select { cuda: bool, reload: bool },
}

/// The decoder widens the grouped results and sums them over experts. Compiling just the widening can retain a `BF16`
/// round trip that XLA eliminates when it can see the reduction.
#[derive(Copy, Clone)]
enum Consumer {
    Standalone,
    Widened,
    Summed,
}

/// The ordinary GPU dot can round products to `BF16` before reducing them. Keep every product representable even with
/// that lowering. A prime period distinguishes successive matrix rows.
const PERIOD: i32 = 61;

/// Builds the full `BF16` stack on the device from a runtime scalar. The largest fixture occupies 1.27 GiB. Only the
/// contract selection test copies that stack to the host to supply an immutable tuning seed.
fn weights(seed: &ArrayCompilationTracer, shape: [usize; 3]) -> Result<ArrayCompilationTracer, ProgramError> {
    let indices = ArrayType::new_static(DataType::I32, [shape.iter().product()]);
    seed.domain()
        .iota(&indices, 0)?
        .add(seed)?
        .rem(&seed.fill_like(PERIOD)?)?
        .sub(&seed.fill_like(PERIOD / 2)?)?
        .convert_element_type(DataType::BF16)?
        .reshape(shape)
}

/// Even rows have three terms whose sum depends on the order of `F32` additions. Rotate their positions through columns
/// whose activation is one. Vary the spacing in powers of two so that the three terms can fall in one, two or three
/// partial sums. Odd rows have mixed signs, fractional products and a wider range of exponents on alternate pairs.
fn rounding_weights(
    seed: &ArrayCompilationTracer,
    shape: [usize; 3],
    grouped: bool,
) -> Result<ArrayCompilationTracer, ProgramError> {
    let [experts, rows, depth] = shape;
    let domain = seed.domain();
    let row = domain.iota(&ArrayType::new_static(DataType::I32, [experts * rows, 1]), 0)?;
    let column = domain.iota(&ArrayType::new_static(DataType::I32, [1, depth]), 1)?;
    let scalar = |value: i32| seed.fill_like(value);
    let pair = row.div(&scalar(2)?)?;
    let start = pair.mul(&scalar(103)?)?.add(seed)?;
    let minimum = if grouped { 1 } else { 4 };
    let choices = (depth / minimum).ilog2() as i32 - 1;
    let choice = pair.rem(&scalar(choices)?)?;
    let cycle = pair.div(&scalar(choices)?)?;
    let first = if grouped {
        // Start at column zero or one of an eight-column group. All three terms then skip the
        // two fractional inputs at the end of each group, even at spacings one and two.
        let group = start.rem(&scalar((depth / 8) as i32)?)?.mul(&scalar(8)?)?;
        group.add(&cycle.div(&scalar(3)?)?.rem(&scalar(2)?)?)?
    } else {
        let index = start.rem(&scalar((3 * depth / 4) as i32)?)?;
        index.add(&index.div(&scalar(3)?)?)?
    };
    let mut step = scalar(minimum as i32)?;
    for i in 1..choices {
        step = choice.equal(&scalar(i)?)?.select(&scalar((minimum << i) as i32)?, &step)?;
    }
    let term = |multiple, value| {
        let target = first.add(&step.mul(&scalar(multiple)?)?)?.rem(&scalar(depth as i32)?)?;
        column.equal(&target)?.select(&scalar(value)?, &scalar(0)?)
    };
    // The down projection also puts the unit before both large terms. In columns 1, 2, 3 this
    // distinguishes left-to-right addition from adding adjacent pairs within a four-element vector.
    let order = cycle.rem(&scalar(if grouped { 3 } else { 2 })?)?;
    let swap = order.equal(&scalar(1)?)?;
    let second = swap.select(&term(1, 1)?, &term(1, -(1 << 30))?)?;
    let third = swap.select(&term(2, -(1 << 30))?, &term(2, 1)?)?;
    let sparse = term(0, 1 << 30)?.add(&second)?.add(&third)?;
    let sparse = if grouped {
        let leading = term(0, 1)?.add(&term(1, 1 << 30)?)?.add(&term(2, -(1 << 30))?)?;
        order.equal(&scalar(2)?)?.select(&leading, &sparse)?
    } else {
        sparse
    };
    let dense = column.mul(&column.add(&pair)?)?.add(&start)?.rem(&scalar(509)?)?.sub(&scalar(254)?)?;
    let scale = column.rem(&scalar(7)?)?.equal(&scalar(0)?)?.select(&scalar(1 << 14)?, &scalar(1)?)?;
    let dense = pair.rem(&scalar(2)?)?.equal(&scalar(0)?)?.select(&dense.mul(&scale)?, &dense)?;
    row.rem(&scalar(2)?)?
        .equal(&scalar(0)?)?
        .select(&sparse, &dense)?
        .convert_element_type(DataType::BF16)?
        .reshape(shape)
}

/// Compares both routes to the ordinary projector bit for bit. Report each kind of row independently
/// so a difference in the product precision cannot hide a difference in the addition order.
fn rounding_differences(
    [ordinary, direct]: &[Vec<bf16>; 2],
    indices: &[Vec<i32>; 2],
    rows: usize,
    report: &mut serde_json::Value,
) -> usize {
    let selected = indices[0].len();
    assert_eq!(ordinary.len(), 2 * selected * rows);
    assert_eq!(direct.len(), ordinary.len());
    let mut total = 0;
    for (parity, name) in ["triples", "dense"].into_iter().enumerate() {
        let mut first = None;
        let mut mismatches = 0;
        for index in (parity..ordinary.len()).step_by(2) {
            if ordinary[index].to_bits() != direct[index].to_bits() {
                mismatches += 1;
                first.get_or_insert_with(|| {
                    let route = index / rows / selected;
                    json!({
                        "route": route,
                        "expert": indices[route][index / rows % selected],
                        "row": index % rows,
                        "ordinary_bits": ordinary[index].to_bits(),
                        "direct_bits": direct[index].to_bits(),
                    })
                });
            }
        }
        report[name] = json!({"compared": ordinary.len() / 2, "mismatches": mismatches, "first": first});
        total += mismatches;
    }
    total
}

/// Checks the output against an independent contraction of the routed rows. Every partial sum fits exactly in `F32`
/// since 2,304 terms of magnitude at most 8 × 30 sum to less than 2²⁴ in any order.
fn check_output(
    output: &Array,
    input: &[bf16],
    indices: &[i32],
    [_, rows, depth]: [usize; 3],
) -> Result<(), Box<dyn Error>> {
    assert_eq!(output.r#type().static_dimensions(), Some(vec![1, indices.len(), rows]));
    let actual = output.copy_to_host()?.elements::<bf16>()?;
    for (slot, &expert) in indices.iter().enumerate() {
        let start = slot * depth % input.len();
        for row in 0..rows {
            let offset = (expert as usize * rows + row) * depth;
            let sum = input[start..start + depth]
                .iter()
                .enumerate()
                .map(|(column, value)| value.to_f32() as i32 * (((offset + column + 1) as i32 % PERIOD) - PERIOD / 2))
                .sum::<i32>();
            let expected = bf16::from_f32(sum as f32);
            assert_eq!(actual[slot * rows + row].to_bits(), expected.to_bits(), "expert {expert}, row {row}");
        }
    }
    Ok(())
}

/// Runs the ordinary projection on the host in routine tests. The explicit CUDA run uses the same fixtures
/// and checks for both paths, and times complete asynchronous calls on the same resident operands.
fn compare(
    session: &Session,
    configuration: &Inkling2Configuration,
    fixture: Fixture,
    trial: Trial,
) -> Result<usize, Box<dyn Error>> {
    let grouped = matches!(fixture, Fixture::Grouped | Fixture::Down);
    let sensitive = matches!(fixture, Fixture::GateUp | Fixture::Down);
    let make_weights = |seed: &ArrayCompilationTracer, shape| {
        if sensitive { rounding_weights(seed, shape, grouped) } else { weights(seed, shape) }
    };
    let experts = configuration.expert_count();
    let selected = configuration.experts_per_token();
    let hidden = configuration.hidden_size();
    let width = configuration.expert_size();
    let shape = if grouped { [experts, hidden, width] } else { [experts, 2 * width, hidden] };
    let [_, rows, depth] = shape;
    let options = CompilationOptions::new(session.device_mesh()?.clone());
    let upload = |host: &HostArray| {
        Array::from_host_buffer(session, host.r#type().into_owned(), None, None, host.logical_bytes())
    };
    let seed = upload(&HostArray::scalar(1i32)?)?;
    let stack = CompiledFunction::<ArrayType, ArrayType>::compile(
        |_, _, seed| Ok(make_weights(&seed, shape)?),
        vec![],
        ArrayType::scalar(DataType::I32),
        session,
        options.clone(),
    )?
    .into_executable()
    .execute_async(session, seed.clone())
    .r#await()?;

    let dimensions = if grouped { vec![1, selected, depth] } else { vec![1, depth] };
    let input = (0..dimensions.iter().product::<usize>())
        .map(|i| {
            // The fractional sequence runs across slot boundaries, giving each slot its own vector.
            match fixture {
                Fixture::Shared | Fixture::Grouped => bf16::from_f32((7 * i % 17) as f32 - 8.0),
                Fixture::GateUp if i % 4 != 3 => bf16::ONE,
                Fixture::Down if i % 8 < 6 => bf16::ONE,
                _ => bf16::from_f32((129 + 19 * i % 127) as f32 / 128.0),
            }
        })
        .collect::<Vec<_>>();
    if fixture == Fixture::Down {
        for (slot, vector) in input.chunks_exact(depth).enumerate() {
            assert!(!input[..slot * depth].chunks_exact(depth).any(|previous| previous == vector));
        }
    }
    let activations = HostArray::from_elements(ArrayType::new_static(DataType::BF16, dimensions), &input)?;
    let resident = upload(&activations)?;
    let stride = experts / selected;
    let indices =
        [0, stride - 1].map(|offset| (0..selected).map(|slot| (slot * stride + offset) as i32).collect::<Vec<_>>());
    let routes = [upload(&HostArray::vector(indices[0].clone())?)?, upload(&HostArray::vector(indices[1].clone())?)?];
    let arguments = |route: usize| (resident.clone(), stack.clone(), routes[route].clone());
    let types = (resident.r#type().into_owned(), stack.r#type().into_owned(), routes[0].r#type().into_owned());
    let compile = |projector: &dyn ExpertProjector<ArrayCompilationTracer>,
                   options: CompilationOptions,
                   consumer: Consumer| {
        let start = Instant::now();
        let executable = CompiledFunction::<(ArrayType, ArrayType, ArrayType), ArrayType>::compile(
            |_, _, (input, weights, indices)| {
                let output = if grouped {
                    projector.project_selected_grouped(0, &input, &weights, &indices)?
                } else {
                    projector.project_selected_shared(0, &input, &weights, &indices)?
                };
                Ok(match consumer {
                    Consumer::Standalone => output,
                    Consumer::Widened => output.convert_element_type(DataType::F32)?,
                    Consumer::Summed => output.convert_element_type(DataType::F32)?.reduce(&[1], ReductionKind::Sum)?,
                })
            },
            vec![],
            types.clone(),
            session,
            options,
        )?
        .into_executable();
        let elapsed = start.elapsed();
        let memory = executable.compiled_program().executable().executable()?.memory_statistics()?;
        let report = json!({
            "compile_ns": elapsed.as_nanos() as u64,
            "input_bytes": memory.device_input_size_in_bytes,
            "temporary_bytes": memory.device_temporary_size_in_bytes,
            "output_bytes": memory.device_output_size_in_bytes,
            "alias_bytes": memory.device_alias_size_in_bytes,
        });
        Ok::<_, Box<dyn Error>>((executable, report))
    };
    let mut mismatches = 0;
    let mut outputs = [Vec::new(), Vec::new()];
    let mut check = |output: &Array, variant: usize, route: usize| {
        if sensitive {
            assert_eq!(output.r#type().static_dimensions(), Some(vec![1, selected, rows]));
            outputs[variant].extend(output.copy_to_host()?.elements::<bf16>()?);
            Ok(())
        } else {
            check_output(output, &input, &indices[route], shape)
        }
    };
    let reference = FloatingExpertProjector::new(DataType::BF16);
    let (ordinary, ordinary_report) = compile(&reference, options.clone(), Consumer::Standalone)?;
    assert!(ordinary.compiled_program().invocation().runtime_requirements().is_empty());
    let initial = ordinary.execute_async(session, arguments(0)).r#await()?;
    check(&initial, 0, 0)?;
    if let Trial::Select { cuda, reload } = trial {
        assert!(fixture == Fixture::GateUp);
        let second = ordinary.execute_async(session, arguments(1)).r#await()?;
        check(&second, 0, 1)?;
        select_gate_up(session, &resident, &stack, &routes, &[initial, second], cuda, reload)?;
    } else if matches!(trial, Trial::Paired) {
        let direct_options = options.clone().with_kernel_compiler_binding(binding(session.client())?);
        let projector = DirectExpertProjector::new(true, target(session.client())?);
        let (direct, direct_report) = compile(&projector, direct_options.clone(), Consumer::Standalone)?;
        assert_eq!(
            direct.compiled_program().invocation().runtime_requirements(),
            &[RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)],
        );
        let initial = direct.execute_async(session, arguments(0)).r#await()?;
        check(&initial, 1, 0)?;

        // The second and third output downloads bracket 4 warmup and 32 measured pairs. In each
        // eight-pair cycle both orders see both routes twice, once after a switch and once after a
        // repeat. Otherwise the same implementation would always read the new weights first.
        let functions = [ordinary, direct];
        let mut times = [Vec::with_capacity(32), Vec::with_capacity(32)];
        let mut last = [None, None];
        for pair in 0..36 {
            let route = [0, 0, 1, 1, 0, 1, 1, 0][pair % 8];
            for variant in [pair % 2, 1 - pair % 2] {
                let arguments = arguments(route);
                let start = Instant::now();
                let output = functions[variant].execute_async(session, arguments).r#await()?;
                let elapsed = start.elapsed();
                if pair >= 4 {
                    times[variant].push(elapsed.as_nanos() as u64);
                }
                if pair == 35 {
                    last[variant] = Some(output);
                }
            }
        }
        for (variant, output) in last.into_iter().enumerate() {
            check(&output.unwrap(), variant, 1)?;
        }
        let mut report = json!({
            "shape": shape,
            "grouped": grouped,
            "routes": indices,
            "selected_weight_bytes": selected * rows * depth * 2,
            "ordinary": ordinary_report,
            "direct": direct_report,
            "ordinary_ns": times[0],
            "direct_ns": times[1],
        });
        if sensitive {
            mismatches = rounding_differences(&outputs, &indices, rows, &mut report);
        }
        if fixture == Fixture::Down {
            for (consumer, name, count) in
                [(Consumer::Widened, "widened", selected * rows), (Consumer::Summed, "summed", rows)]
            {
                let (ordinary, _) = compile(&reference, options.clone(), consumer)?;
                let (direct, _) = compile(&projector, direct_options.clone(), consumer)?;
                let mut differences = 0;
                for route in 0..routes.len() {
                    let expected = ordinary.execute_async(session, arguments(route)).r#await()?.copy_to_host()?;
                    let actual = direct.execute_async(session, arguments(route)).r#await()?.copy_to_host()?;
                    let expected = expected.elements::<f32>()?;
                    let actual = actual.elements::<f32>()?;
                    assert_eq!(expected.len(), count);
                    assert_eq!(actual.len(), count);
                    assert!(expected.iter().all(|value| value.is_finite()));
                    differences += expected.iter().zip(actual).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
                report[name] = json!({"compared": routes.len() * count, "mismatches": differences});
                mismatches += differences;
            }
        }
        eprintln!("{report}");
    } else {
        let output = ordinary.execute_async(session, arguments(1)).r#await()?;
        check(&output, 0, 1)?;
    }
    if sensitive {
        let mut triples = outputs[0].iter().step_by(2);
        assert!(triples.all(|value| *value == bf16::ZERO || *value == bf16::ONE));
        let dense = outputs[0].iter().skip(1).step_by(2);
        assert!(dense.clone().all(|value| value.is_finite()));
        assert!(dense.clone().any(|value| *value < bf16::ZERO));
        assert!(dense.clone().any(|value| *value > bf16::ZERO));
    }

    assert_eq!(resident.copy_to_host_bytes()?, activations.logical_bytes());
    for (route, expected) in routes.iter().zip(indices) {
        assert_eq!(route.copy_to_host()?.elements::<i32>()?, expected);
    }
    let unchanged = CompiledFunction::<(ArrayType, ArrayType), ArrayType>::compile(
        |_, _, (seed, stack)| {
            let expected = make_weights(&seed, shape)?.bitcast_element_type(DataType::U16)?;
            Ok(stack.bitcast_element_type(DataType::U16)?.equal(&expected)?.reduce_all(&[0, 1, 2])?)
        },
        vec![],
        (ArrayType::scalar(DataType::I32), stack.r#type().into_owned()),
        session,
        options,
    )?
    .into_executable()
    .execute_async(session, (seed, stack))
    .r#await()?;
    assert_eq!(unchanged.copy_to_host()?.elements::<bool>()?, [true]);
    Ok(mismatches)
}

/// The reference and direct programs receive the same three arguments and return only the final `BF16` result.
fn gate_up_region<'o>(
    name: &str,
    options: CompilationOptions,
    projector: &'o dyn ExpertProjector<ArrayCompilationTracer>,
) -> KernelRegion<'o> {
    KernelRegion::new(name, options, move |inputs| {
        let inputs = inputs.project_parameters::<ArrayType>()?;
        let [input, weights, route] = &inputs[..] else { unreachable!() };
        let output = projector.project_selected_shared(0, input, weights, route)?;
        Ok(vec![output.into_value()])
    })
}

/// Register the two resident routes with identical activation and weight bytes. Qualify against the full ordinary
/// `BF16` output, including the cancellation triples and dense signed products. The coordinator receives immutable host
/// seeds only during preparation. Repeated calls use the original device buffers.
fn select_gate_up(
    session: &Session,
    input: &Array,
    weights: &Array,
    routes: &[Array; 2],
    reference: &[Array; 2],
    cuda: bool,
    reload: bool,
) -> Result<(), Box<dyn Error>> {
    let mesh = session.device_mesh()?;
    let binding = cuda.then(|| binding(session.client())).transpose()?;
    let environment = session.kernel_environment(mesh)?;
    let inputs = [input, weights, &routes[0]].map(|array| array.r#type().into_owned());
    let contract = KernelContract::new(
        "routed gate and up",
        1,
        environment,
        KernelNumerics::Exact,
        inputs.into(),
        vec![reference[0].r#type().into_owned()],
        vec![],
    )?;
    let activations = input.copy_to_host()?;
    let stack = weights.copy_to_host()?;
    let mut seeds = Vec::new();
    let mut expected = Vec::new();
    for (route, output) in routes.iter().zip(reference) {
        seeds.push(vec![activations.clone(), stack.clone(), route.copy_to_host()?]);
        expected.push(vec![output.copy_to_host()?]);
    }

    let options = CompilationOptions::new(mesh.clone());
    let floating = FloatingExpertProjector::new(DataType::BF16);
    let ordinary = gate_up_region("ordinary", options.clone(), &floating);
    let projector;
    let direct = match binding {
        Some(binding) => {
            projector = DirectExpertProjector::new(false, target(session.client())?);
            gate_up_region("direct", options.with_kernel_compiler_binding(binding), &projector)
        }
        None => KernelRegion::unsupported("direct", "requires cuTile"),
    };
    let budget = KernelTuningBudget::new(2, 4, 32, Duration::from_secs(300))?;
    let options = KernelSelectionOptions::new(budget, b"BF16 gate and up, sorted routes, uncaptured".to_vec())
        .with_compilation_limit(3)
        .with_expected(expected);
    let tuner = KernelTuner::for_session(session);
    let mut catalog = KernelCatalog::new(0);
    let report = tuner.prepare_contract(
        session,
        &contract,
        ordinary,
        vec![direct],
        &seeds,
        &options,
        &AtomicBool::new(false),
        &mut catalog,
        1,
    )?;
    assert_eq!(report.cache_hit(), reload);
    let after = session.compilation_cache().statistics();
    eprintln!("gate and up {} winner {} reload {reload} cache {after:?}", weights.r#type(), report.winner());
    if reload {
        // The independent reference may already have loaded the winning executable from disk.
        assert_eq!(after.compilations, 0);
        assert!(after.persistent_hits > 0);
    }
    let [ordinary, direct] = report.candidates() else { panic!("expected two candidates") };
    eprintln!("ordinary {ordinary:?}");
    eprintln!("direct {direct:?}");
    assert_eq!(ordinary.rejection(), None);
    assert!(ordinary.configuration().is_empty());
    assert_eq!(ordinary.samples().len(), 32);
    if cuda {
        assert_eq!(direct.rejection(), None);
        assert_eq!(direct.configuration().len(), 1);
        assert_eq!(direct.samples().len(), 32);
        let faster = (direct.median(), direct.p95()) < (ordinary.median(), ordinary.p95());
        assert_eq!(report.winner(), if faster { "direct" } else { "ordinary" });
    } else {
        assert_eq!(direct.rejection(), Some("invalid kernel tuning request: requires cuTile"));
        assert!(direct.samples().is_empty());
        assert_eq!(report.winner(), "ordinary");
    }
    for (route, expected) in routes.iter().zip(reference) {
        let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
        assert_eq!(selected.variant().name(), report.winner());
        assert_eq!(selected.variant().is_fallback(), report.winner() == "ordinary");
        let inputs = vec![input.clone(), weights.clone(), route.clone()];
        let outputs = selected.submit(inputs, PreparedKernel::submit)?.r#await()?;
        let [XlaValue::Array(result)] = &outputs[..] else { panic!("expected one projected array") };
        assert_eq!(result.copy_to_host_bytes()?, expected.copy_to_host_bytes()?);
    }
    assert_eq!(session.compilation_cache().statistics(), after);
    Ok(())
}

/// Creates a dedicated single-device session for the opt-in CUDA tests.
fn cuda_session(cache: Option<DiskCache>) -> Result<Session, Box<dyn Error>> {
    let flags = std::env::var("XLA_FLAGS").unwrap_or_default();
    let command_buffer = flags.split_whitespace().rfind(|flag| flag.starts_with("--xla_gpu_enable_command_buffer"));
    if command_buffer != Some("--xla_gpu_enable_command_buffer=") {
        return Err("disable CUDA graph capture with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`".into());
    }
    // SAFETY: Only these verified kernels use the private provider. All buffers stay live through
    // completion and the dedicated run owns its device context without graph capture through teardown.
    let provider = unsafe { ryft_cuda::xla::runtime_provider() };
    let mut builder = Session::builder()
        .platform(Platform::Cuda)
        .runtime_extensions(RuntimeExtensions::new().with_provider(provider)?);
    if let Some(cache) = cache {
        builder = builder.disk_cache(cache);
    }
    let session = builder.build()?;
    Ok(session.with_device_mesh(session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?))
}

#[test]
fn test_rounding_differences() {
    let routes = [vec![0, 2], vec![1, 3]];
    let mut values = [vec![bf16::ZERO; 8], vec![bf16::ZERO; 8]];
    let mut report = json!({});
    assert_eq!(rounding_differences(&values, &routes, 2, &mut report), 0);
    assert_eq!(report["triples"], json!({"compared": 4, "mismatches": 0, "first": null}));
    values[1][2] = bf16::from_f32(-0.0);
    values[1][4] = bf16::ONE;
    values[0][7] = bf16::ONE;
    assert_eq!(rounding_differences(&values, &routes, 2, &mut report), 3);
    assert_eq!(report["triples"]["mismatches"], 2);
    assert_eq!(
        report["triples"]["first"],
        json!({"route": 0, "expert": 2, "row": 0, "ordinary_bits": 0, "direct_bits": 0x8000}),
    );
    assert_eq!(
        report["dense"]["first"],
        json!({"route": 1, "expert": 3, "row": 1, "ordinary_bits": 0x3f80, "direct_bits": 0}),
    );
}

#[test]
fn test_projection_reference() -> Result<(), Box<dyn Error>> {
    let session = Session::builder().platform(Platform::Cpu).build()?;
    let session = session.with_device_mesh(session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?);
    for fixture in [Fixture::Shared, Fixture::Grouped, Fixture::GateUp, Fixture::Down] {
        compare(&session, &Inkling2Configuration::reduced(), fixture, Trial::Reference)?;
    }
    Ok(())
}

#[test]
fn test_append_on_cuda() -> Result<(), Box<dyn Error>> {
    if std::env::var("RYFT_INKLING_2_COMPARE_APPEND").as_deref() != Ok("1") {
        return Ok(());
    }
    let session = cuda_session(None)?;
    let options = CompilationOptions::new(session.device_mesh()?.clone())
        .with_kernel_compiler_binding(binding(session.client())?);
    let cache = ArrayType::new_static(DataType::BF16, [2, 8, 2, 8]);
    let token = ArrayType::new_static(DataType::BF16, [2, 1, 2, 8]);
    let lengths = ArrayType::new_static(DataType::I32, [2, 1]);
    let active = ArrayType::new_static(DataType::Boolean, [2, 1]);
    let types = vec![cache.clone(), cache, token.clone(), token, lengths, active];
    let executable = CompiledFunction::<Vec<ArrayType>, (ArrayType, ArrayType)>::compile(
        |_, _, inputs| {
            let [keys, values, key, value, lengths, active] = &inputs[..] else { unreachable!() };
            Ok(append(keys, values, key, value, lengths, active)?)
        },
        vec![],
        types.clone(),
        &session,
        options,
    )?
    .into_executable();
    // Distinct raw patterns isolate the stores from upstream projections and `BF16` rounding.
    let pattern = |base: u16, count: u16| (0..count).flat_map(|i| (base + i).to_ne_bytes()).collect::<Vec<_>>();
    for (positions, mask) in [([0i32, 7], [true, true]), ([3, 2], [false, true]), ([-1, 8], [true, true])] {
        let sources = [
            pattern(0x4000, 256),
            pattern(0xc000, 256),
            pattern(0x3800, 32),
            pattern(0xb800, 32),
            positions.into_iter().flat_map(i32::to_ne_bytes).collect(),
            mask.map(u8::from).to_vec(),
        ];
        let inputs = types
            .iter()
            .zip(&sources)
            .map(|(ty, bytes)| Array::from_host_buffer(&session, ty.clone(), None, None, bytes))
            .collect::<Result<Vec<_>, _>>()?;
        drop(executable.execute_async(&session, inputs.clone()).r#await()?);
        let (keys, values) = executable.execute_async(&session, inputs.clone()).r#await()?;
        for (index, result) in [keys, values].iter().enumerate() {
            let mut expected = sources[index].clone();
            for (row, position) in positions.into_iter().enumerate() {
                if mask[row] && (0..8).contains(&position) {
                    let offset = (row * 8 + position as usize) * 32;
                    expected[offset..offset + 32].copy_from_slice(&sources[index + 2][row * 32..(row + 1) * 32]);
                }
            }
            assert_eq!(result.copy_to_host_bytes()?, expected);
            assert_eq!(inputs[index].copy_to_host_bytes()?, sources[index]);
        }
    }
    Ok(())
}

#[test]
fn test_projections_on_cuda() -> Result<(), Box<dyn Error>> {
    if std::env::var("RYFT_INKLING_2_COMPARE_PROJECTIONS").as_deref() != Ok("1") {
        return Ok(());
    }
    let session = cuda_session(None)?;
    for configuration in [Inkling2Configuration::reduced(), Inkling2Configuration::mini()] {
        compare(&session, &configuration, Fixture::Shared, Trial::Paired)?;
        compare(&session, &configuration, Fixture::Grouped, Trial::Paired)?;
    }
    Ok(())
}

#[test]
fn test_gate_up_on_cuda() -> Result<(), Box<dyn Error>> {
    if std::env::var("RYFT_INKLING_2_COMPARE_GATE_UP").as_deref() != Ok("1") {
        return Ok(());
    }
    let session = cuda_session(None)?;
    let mut mismatches = 0;
    for configuration in [Inkling2Configuration::reduced(), Inkling2Configuration::mini()] {
        mismatches += compare(&session, &configuration, Fixture::GateUp, Trial::Paired)?;
    }
    assert_eq!(mismatches, 0);
    Ok(())
}

#[test]
fn test_down_on_cuda() -> Result<(), Box<dyn Error>> {
    if std::env::var("RYFT_INKLING_2_COMPARE_DOWN").as_deref() != Ok("1") {
        return Ok(());
    }
    let session = cuda_session(None)?;
    let mut mismatches = 0;
    for configuration in [Inkling2Configuration::reduced(), Inkling2Configuration::mini()] {
        mismatches += compare(&session, &configuration, Fixture::Down, Trial::Paired)?;
    }
    assert_eq!(mismatches, 0);
    Ok(())
}

#[test]
fn test_selection_fallback() -> Result<(), Box<dyn Error>> {
    let session = Session::builder().platform(Platform::Cpu).build()?;
    let session = session.with_device_mesh(session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?);
    let trial = Trial::Select { cuda: false, reload: false };
    compare(&session, &Inkling2Configuration::reduced(), Fixture::GateUp, trial)?;
    Ok(())
}

#[test]
fn test_selection_on_cuda() -> Result<(), Box<dyn Error>> {
    let Ok(mode) = std::env::var("RYFT_KERNEL_SELECTION") else { return Ok(()) };
    let cache = match mode.as_str() {
        "1" => None,
        "prepare" | "reload" => {
            let path = std::env::var_os("RYFT_KERNEL_SELECTION_CACHE").ok_or("missing RYFT_KERNEL_SELECTION_CACHE")?;
            Some(DiskCache::open(path)?.with_write_thresholds(Duration::ZERO, 0))
        }
        _ => return Err("expected `1`, `prepare` or `reload`".into()),
    };
    let session = cuda_session(cache)?;
    let trial = Trial::Select { cuda: true, reload: mode == "reload" };
    for configuration in [Inkling2Configuration::reduced(), Inkling2Configuration::mini()] {
        compare(&session, &configuration, Fixture::GateUp, trial)?;
    }
    Ok(())
}
