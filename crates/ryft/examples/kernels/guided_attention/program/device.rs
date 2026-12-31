//! Run both forms with fixed registers. All expected non-zero entries are exactly representable in `BF16`.

use std::f32::consts::LOG2_E;

use ryft::kernels::{KernelCallContext, KernelCompiler, KernelSchedule};
use ryft::mosaic::kernels::gpu::scheduling::WarpLayout;
use ryft::mosaic::kernels::gpu::{Compiler, Exponential, Launch, Mma, Options, Target};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::pjrt::Value as PjrtValue;
use ryft::xla::{
    CompilationOptions, FromPjrt, KernelCompilerBinding, PlacementOptions, Platform, Session, Type, Value,
};
use ryft::{
    Broadcast, CompilationTracer, Device, DeviceMesh, FillLike, LogicalMesh, Mul, StagedFunction, ZeroLike, bf16,
};

use crate::mixed_exponentials;
use crate::placement::{backward_roles, forward_roles};
use crate::schedule::{backward_schedule, forward_schedule, unpack_schedule};
use crate::tests::{alternative_layouts, ordered_channel_totals};

use super::*;

const HEADS: usize = 32;
const GROUPS: usize = 8;
const CHANNELS: usize = 128;

/// Constructs a token-major matrix with one populated channel per head.
fn vectors(
    tokens: usize,
    heads: usize,
    channel: usize,
    value: impl Fn(usize, usize) -> f32,
) -> Result<Array, ProgramError> {
    let mut data = vec![bf16::ZERO; tokens * heads * CHANNELS];
    for (index, row) in data.as_chunks_mut::<CHANNELS>().0.iter_mut().enumerate() {
        row[channel] = bf16::from_f32(value(index / heads, index % heads));
    }
    Array::matrix(tokens, heads * CHANNELS, data)
}

/// Checks both pullbacks against the causal average and its gradients on a B200.
fn check_attention(tokens: usize) -> Result<(), Box<dyn Error>> {
    let pack = pack_width(tokens)?;
    let session = &Session::builder().client(Platform::Cuda.client(None)?).build()?;
    let device = session.client().addressable_devices()?.remove(0);
    let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&device)?])?;
    let PjrtValue::String(capability) = device.attribute("compute_capability")? else { panic!() };
    assert_eq!(capability.as_str(), "10.0");
    let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;

    // Orthogonal queries and keys make every causal prefix uniform. Values start with 1, 3, then stay at 2. Seed only
    // two power-of-two prefixes, each with mean 2.
    let offset = |row| match row {
        0 => -1.,
        1 => 1.,
        _ => 0.,
    };
    let seed =
        |row: usize, head: usize| if row + 1 == tokens / 2 || row + 1 == tokens { (head + 1) as f32 } else { 0. };
    let inputs = [
        vectors(tokens, HEADS, 0, |_, _| 1.)?,
        vectors(tokens, GROUPS, 63, |row, _| offset(row))?,
        vectors(tokens, GROUPS, 127, |row, _| 2. + offset(row))?,
        vectors(tokens, HEADS, 127, seed)?,
    ];
    let types = inputs.iter().map(|input| Type::Array(input.r#type().into_owned())).collect::<Vec<_>>();
    let placed = session.place(inputs, PlacementOptions::default())?;

    // dS = seed * (V - 2) / prefix. The two non-zero offsets each contribute once to dQ. Each key and value receives
    // four consecutive heads, with seeds summing to 10 + 16 * group.
    let total =
        |row: usize, group: usize| (10 + 16 * group) as f32 * if row < tokens / 2 { 3. } else { 1. } / tokens as f32;
    let expected = [
        vectors(tokens, HEADS, 127, |row, _| if row == 0 { 1. } else { 2. })?,
        vectors(tokens, HEADS, 63, |row, head| 2. * seed(row, head) / (row + 1) as f32)?,
        vectors(tokens, GROUPS, 0, |row, group| offset(row) * total(row, group))?,
        vectors(tokens, GROUPS, 127, total)?,
    ];

    let unpack = unpack_definition(tokens)?;
    let (store, schedule) = unpack_schedule(&unpack.verify_with_limit(32768)?, &target)?;
    let standard = (WarpLayout::new(forward_roles)?, WarpLayout::new(backward_roles)?);
    let alternate = alternative_layouts()?;
    // Only the 8K ordered reduction benefits from a separate transpose. At 2K the reduction already reads contiguous
    // channels. At 32K each subgroup has one head.
    let pairs = if tokens == 8192 {
        Some(packed_totals::definition::<8192>(&ArrayType::new_static(DataType::F32, [tokens, HEADS]))?)
    } else {
        None
    };
    let mut cases = vec![("ordered", &standard, true)];
    if tokens == 2048 {
        cases.extend([("standard", &standard, false), ("alternate", &alternate, false)]);
    }
    cases.push(("base-two", &standard, true));
    for (name, (forward_layout, backward_layout), ordered) in cases {
        let packing = pairs.as_ref();
        let (forward_exp, backward_exp) =
            if ordered { mixed_exponentials()? } else { (Exponential::Approximate, Exponential::Approximate) };
        let base_two = name == "base-two";
        let backward_exp = if base_two { Exponential::BaseTwoDifferences } else { backward_exp };
        let define = if base_two {
            scaled_definitions::<1, 1>
        } else if ordered {
            normalized_definitions::<1>
        } else {
            definitions
        };
        for implementation in [Backward::Explicit, Backward::Derived] {
            let (forward, backward) = define(tokens, implementation)?;
            let options = Options::default().with_mma(Mma::Tmem);
            let (left, first) = forward_schedule(
                &forward.verify_with_limit(0)?,
                options
                    .clone()
                    .with_exponential(forward_exp)
                    .with_reassociated_rows(true)
                    .with_fused_log_add(ordered),
                Some(forward_layout.clone()),
            )?;
            let verified = backward.verify_with_limit(0)?;
            let (right, second) =
                backward_schedule(&verified, options.with_exponential(backward_exp), Some(backward_layout.clone()))?;
            if base_two {
                Compiler.report(&verified, &target, &right, &second).require_applied("base_two_shift")?;
            }
            let binding =
                KernelCompilerBinding::new(Compiler, target.clone(), left, first, MosaicGpuCustomCallAdapter, 32768)?
                    .with_kernel(
                    &backward,
                    KernelCompilerBinding::new(
                        Compiler,
                        target.clone(),
                        right,
                        second,
                        MosaicGpuCustomCallAdapter,
                        32768,
                    )?,
                )?;
            let binding = binding.with_kernel(
                &unpack,
                KernelCompilerBinding::new(
                    Compiler,
                    target.clone(),
                    store.clone(),
                    schedule,
                    MosaicGpuCustomCallAdapter,
                    32768,
                )?,
            )?;
            let binding = if let Some(definition) = packing {
                let verified = definition.verify_with_limit(32768)?;
                let launch = Launch::new(256)?;
                let options = Options::default().with_launch(launch).with_native_grid([tokens / 32, 1, 1]);
                let schedule = KernelSchedule::new();
                Compiler.report(&verified, &target, &options, &schedule).require_applied("native_grid")?;
                assert_eq!(verified.compile(&Compiler, &target, &options, &schedule)?.launch(), launch);
                let adapter = MosaicGpuCustomCallAdapter;
                let compiler = KernelCompilerBinding::new(Compiler, target.clone(), options, schedule, adapter, 32768)?;
                binding.with_kernel(definition, compiler)?
            } else {
                binding
            };
            let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                |_, _, inputs: Vec<CompilationTracer<Session>>| {
                    let context = inputs[0].context();
                    let saved = context.call_kernel(&forward, &inputs[..3])?;
                    let shape = [tokens, HEADS, CHANNELS];
                    let normalized = saved[1].convert_element_type(DataType::F32)?;
                    let total = saved[0].one_like()?;
                    let (output, weighted, correction) = if ordered {
                        // Move the broadcast outside differentiation to expose its transpose. The quotient still
                        // supplies both cotangents, including the negative sign.
                        let divisor = total
                            .transpose([1, 0])?
                            .reshape([tokens, HEADS, 1])?
                            .broadcast_to(shape)?
                            .reshape([tokens, HEADS * CHANNELS])?;
                        let (output, pullback) = differentiate_at((normalized, divisor))
                            .vjp(|(sums, total)| channel_quotients(&sums, &total))?;
                        let (weighted, contributions) = pullback.apply_materialized(inputs[3].clone())?;
                        (output, weighted, ordered_channel_totals(&contributions, tokens, HEADS)?)
                    } else {
                        let (output, pullback) = differentiate_at((normalized, total))
                            .vjp(|(sums, total)| quotient(&sums, &total, shape))?;
                        let (weighted, correction) = pullback.apply_materialized(inputs[3].clone())?;
                        (output, weighted, correction)
                    };

                    let packed = if let Some(definition) = packing {
                        // Return to token-major order before crossing the kernel boundary.
                        let mut rows = context.call_kernel(definition, &[correction.transpose([1, 0])?])?;
                        rows.remove(0)
                    } else {
                        pack_stats(&correction, shape, pack)?
                    };
                    let zeros = |i: usize, heads: usize| {
                        inputs[i].convert_element_type(DataType::F32)?.zero_like()?.reshape([heads * tokens, CHANNELS])
                    };
                    let shift = if base_two { saved[0].mul(&saved[0].fill_like(LOG2_E)?)? } else { saved[0].clone() };
                    let gradients = context.call_kernel(
                        &backward,
                        &[
                            inputs[0].clone(),
                            inputs[1].clone(),
                            inputs[2].clone(),
                            pack_stats(&shift, shape, pack)?,
                            weighted.convert_element_type(DataType::BF16)?,
                            packed,
                            zeros(0, HEADS)?,
                            zeros(1, GROUPS)?,
                            zeros(2, GROUPS)?,
                        ],
                    )?;
                    let mut rows = context.call_kernel(&unpack, &gradients[..1])?;
                    Ok(vec![
                        output,
                        rows.remove(0),
                        unpack_fixed(&gradients[1], shape, 4, 256)?.convert_element_type(DataType::BF16)?,
                        unpack_fixed(&gradients[2], shape, 4, 256)?.convert_element_type(DataType::BF16)?,
                    ])
                },
                vec![],
                types.clone(),
                CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
            )?;
            let compiled = staged.lower(session)?.compile(session)?;
            let outputs = compiled
                .executable()
                .execute(session, placed.clone().into_iter().map(Value::Array).collect::<Vec<_>>())?;
            assert_eq!(outputs.len(), expected.len());
            for ((actual, reference), output) in outputs.iter().zip(&expected).zip(["output", "dQ", "dK", "dV"]) {
                let Value::Array(array) = actual else { panic!("expected an array for {output}") };
                let host = array.copy_to_host()?;
                assert_eq!(host.r#type(), reference.r#type());
                let values = host.elements::<bf16>()?;
                assert!(values.iter().any(|x| *x != bf16::ZERO));
                for (i, (x, y)) in values.into_iter().zip(reference.elements::<bf16>()?).enumerate() {
                    assert!(
                        x.is_finite() && x == y,
                        "{tokens} tokens, {name} {implementation:?} {output}[{i}] expected {y}, got {x}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires one B200 with CUDA 13"]
fn test_guided_attention() -> Result<(), Box<dyn Error>> {
    for tokens in [2048, 8192, 32768] {
        check_attention(tokens)?;
    }
    Ok(())
}
