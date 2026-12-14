//! Matches ordinary gather and dot against direct expert projections on resident, sorted routes.
//!
//! For a dedicated CUDA run, set `RYFT_INKLING2_COMPARE_PROJECTIONS=1`, configure `RYFT_CUTILE_TILEIRAS`
//! and disable command buffers with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`. Run only
//! `test_projections_on_cuda` with `--nocapture`. Each shape emits one JSON record in execution order.

use std::error::Error;
use std::time::Instant;

use pretty_assertions::assert_eq;
use ryft_core::{
    Add, Array as HostArray, ArrayType, Compare, ConvertElementType, DataType, FillLike, Iota, MeshAxis, MeshAxisType,
    ProgramError, Reduce, Rem, Reshape, Sub, Typed, Value, bf16,
};
use ryft_cuda::xla::CUDA_KERNEL_CUSTOM_CALL_TARGET;
use ryft_models::{ExpertProjector, FloatingExpertProjector, Inkling2Configuration};
use ryft_xla::{
    Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, Platform, RuntimeExtensions,
    RuntimeRequirement, Session,
};
use serde_json::json;

use super::{DirectExpertProjector, binding};

/// The ordinary GPU dot can round products to BF16 before reducing them. Keep every product
/// representable even with that lowering. A prime period distinguishes successive matrix rows.
const PERIOD: i32 = 61;

/// Builds the full BF16 stack on the device from a runtime scalar. The largest fixture occupies 1.27 GiB
/// and neither its generation nor the bitwise comparison after the last call needs a host copy.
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

/// Checks the output against an independent contraction of the routed rows. Every partial sum fits
/// exactly in F32 since 2,304 terms of magnitude at most 8 × 30 sum to less than 2²⁴ in any order.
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
    grouped: bool,
    cuda: bool,
) -> Result<(), Box<dyn Error>> {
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
        |_, _, seed| Ok(weights(&seed, shape)?),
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
        .map(|i| bf16::from_f32((7 * i % 17) as f32 - 8.0))
        .collect::<Vec<_>>();
    let activations = HostArray::from_elements(ArrayType::new_static(DataType::BF16, dimensions), &input)?;
    let resident = upload(&activations)?;
    let stride = experts / selected;
    let indices =
        [0, stride - 1].map(|offset| (0..selected).map(|slot| (slot * stride + offset) as i32).collect::<Vec<_>>());
    let routes = [upload(&HostArray::vector(indices[0].clone())?)?, upload(&HostArray::vector(indices[1].clone())?)?];
    let arguments = |route: usize| (resident.clone(), stack.clone(), routes[route].clone());
    let types = (resident.r#type().into_owned(), stack.r#type().into_owned(), routes[0].r#type().into_owned());
    let compile = |projector: &dyn ExpertProjector<ArrayCompilationTracer>, options: CompilationOptions| {
        let start = Instant::now();
        let executable = CompiledFunction::<(ArrayType, ArrayType, ArrayType), ArrayType>::compile(
            |_, _, (input, weights, indices)| {
                Ok(if grouped {
                    projector.project_selected_grouped(0, &input, &weights, &indices)?
                } else {
                    projector.project_selected_shared(0, &input, &weights, &indices)?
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
    let (ordinary, ordinary_report) = compile(&FloatingExpertProjector::new(DataType::BF16), options.clone())?;
    assert!(ordinary.compiled_program().invocation().runtime_requirements().is_empty());
    let initial = ordinary.execute_async(session, arguments(0)).r#await()?;
    check_output(&initial, &input, &indices[0], shape)?;
    if cuda {
        let direct_options = options.clone().with_kernel_compiler_binding(binding(session.client())?);
        let (direct, direct_report) = compile(&DirectExpertProjector::new(true), direct_options)?;
        assert_eq!(
            direct.compiled_program().invocation().runtime_requirements(),
            &[RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)],
        );
        let initial = direct.execute_async(session, arguments(0)).r#await()?;
        check_output(&initial, &input, &indices[0], shape)?;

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
        for output in last {
            check_output(&output.unwrap(), &input, &indices[1], shape)?;
        }
        eprintln!(
            "{}",
            json!({
                "shape": shape,
                "grouped": grouped,
                "routes": indices,
                "selected_weight_bytes": selected * rows * depth * 2,
                "ordinary": ordinary_report,
                "direct": direct_report,
                "ordinary_ns": times[0],
                "direct_ns": times[1],
            })
        );
    } else {
        let output = ordinary.execute_async(session, arguments(1)).r#await()?;
        check_output(&output, &input, &indices[1], shape)?;
    }

    assert_eq!(resident.copy_to_host_bytes()?, activations.logical_bytes());
    for (route, expected) in routes.iter().zip(indices) {
        assert_eq!(route.copy_to_host()?.elements::<i32>()?, expected);
    }
    let unchanged = CompiledFunction::<(ArrayType, ArrayType), ArrayType>::compile(
        |_, _, (seed, stack)| {
            let expected = weights(&seed, shape)?.bitcast_element_type(DataType::U16)?;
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
    Ok(())
}

#[test]
fn test_projection_reference() -> Result<(), Box<dyn Error>> {
    let session = Session::builder().platform(Platform::Cpu).build()?;
    let session = session.with_device_mesh(session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?);
    compare(&session, &Inkling2Configuration::reduced(), false, false)?;
    compare(&session, &Inkling2Configuration::reduced(), true, false)
}

#[test]
fn test_projections_on_cuda() -> Result<(), Box<dyn Error>> {
    if std::env::var("RYFT_INKLING2_COMPARE_PROJECTIONS").as_deref() != Ok("1") {
        return Ok(());
    }
    // SAFETY: Only these verified projections use the private provider. All buffers stay live through
    // completion and the dedicated run owns its device context without graph capture through teardown.
    let provider = unsafe { ryft_cuda::xla::runtime_provider() };
    let session = Session::builder()
        .platform(Platform::Cuda)
        .runtime_extensions(RuntimeExtensions::new().with_provider(provider)?)
        .build()?;
    let session = session.with_device_mesh(session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?);
    for configuration in [Inkling2Configuration::reduced(), Inkling2Configuration::inkling_2_mini()] {
        compare(&session, &configuration, false, true)?;
        compare(&session, &configuration, true, true)?;
    }
    Ok(())
}
