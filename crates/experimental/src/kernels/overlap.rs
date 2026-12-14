//! Measures whether independent kernel requests keep the device busy during host transfers. The page trace
//! represents short stateful requests. A larger integer recurrence gives the copy engines time to overlap a
//! single macro-authored kernel. Its inputs and outputs are distinguishable by request and position.

use std::env;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use serde_json::json;

use ryft::kernel;
use ryft_core::{Array, ArrayIrType, ArrayType, DataType, ProgramError, Typed, ValueProjection};
use ryft_kernels::{
    KernelCallContext, KernelCatalog, KernelContract, KernelNumerics, KernelPipeline, KernelRequest, KernelSchedule,
    KernelVariant,
};
use ryft_pjrt::Layout;
use ryft_xla::Value;

use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::execution::{Backend, DeviceRunner, Program, run};
use super::readback::transfer;
use super::{pages, traffic};

/// Each request uploads and reads back four MiB.
const ELEMENTS: usize = 1 << 20;

/// All vector requests are independent and arrive at time zero.
const REQUESTS: usize = 24;

/// A long dependency chain prevents a single short launch from hiding the limits of host submission.
const ROUNDS: usize = 8192;

/// Iterate the discrete tent map. The lower half maps to even words and the upper half to odd words.
#[kernel(batch(input), grid(tile = input.shape()[0] / 128), requires = input.shape()[0] % 128 == 0)]
fn permute<const COUNT: usize>(
    #[input(data_type = F32, rank = 1, block = [128], index = [tile])] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]], block = [128], index = [tile])] output: &mut Array,
) {
    let mut value = input.load();
    for _step in 0..COUNT {
        let doubled = value * 2.0f32;
        value = select(value < 32768.0f32, doubled, 131071.0f32 - doubled);
    }
    output.store(value);
}

/// Mix the tile and element indices so that swapping the contents of two aligned requests remains observable.
fn sample(key: usize, index: usize) -> usize {
    (key + (index ^ (index >> 8) ^ (index >> 16))) % 256
}

/// Compute each distinct answer once on the host, independently of the tiling and the device execution order.
fn answers(rounds: usize) -> Vec<f32> {
    (0..256u32)
        .map(|start| (0..rounds).fold(start * 257, |x, _| (2 * x).min(131071 - 2 * x)) as f32)
        .collect()
}

/// Warm the same reloaded executable once for both depths. The batch is one raw byte vector at the XLA boundary.
fn vectors(runner: &DeviceRunner, reverse: bool) {
    let inputs = (0..REQUESTS)
        .map(|key| Array::vector((0..ELEMENTS).map(|i| (sample(key, i) * 257) as f32).collect::<Vec<_>>()).unwrap())
        .collect::<Vec<_>>();
    let answers = answers(ROUNDS);
    let start = Instant::now();
    let (definition, binder) = permute::specialize::<ROUNDS>(&inputs[0].r#type()).unwrap();
    let binding = runner.binding_for(&[&definition], KernelSchedule::default(), false).unwrap();
    let types = vec![ArrayIrType::Array(binder.batch().packed_type().clone())];
    let program = runner
        .compile_inputs("independent_vectors", types, Some(binding), None, |mut inputs| {
            let packet = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
            let input = binder.unpack(&packet)?.into_value();
            input.context().call_kernel(&definition, std::slice::from_ref(&input))
        })
        .unwrap();
    let placed = program.upload_inputs(&[binder.pack(&inputs[0]).unwrap()]);
    let (output, _) = program.invoke(&placed);
    let startup = start.elapsed();
    check_vector(0, &output[0].copy_to_host_bytes().unwrap(), &answers);
    let contract = KernelContract::new(
        "independent vectors",
        1,
        placed[0].session().kernel_environment(placed[0].mesh()).unwrap(),
        KernelNumerics::Exact,
        traffic::types(&placed),
        traffic::types(&output),
        vec![],
    )
    .unwrap();
    let mut costs: [Duration; 9] = std::array::from_fn(|_| program.invoke(&placed).1);
    costs.sort_unstable();
    let variant = KernelVariant::new("permute", 1..=1, startup, costs[4], costs[8]).unwrap();
    let mut catalog = KernelCatalog::new(0);
    catalog.publish(&contract, variant, program).unwrap();
    let selected = catalog.select(&contract, KernelRequest::new(0, 1)).unwrap();
    let marker = selected.program().upload_inputs(&[Array::vector(vec![0u32; 331]).unwrap()]);
    let mark = || assert_eq!(marker[0].copy_to_host_bytes().unwrap().len(), 1324);

    for depth in if reverse { [4, 1] } else { [1, 4] } {
        let bytes = ELEMENTS * size_of::<f32>();
        let mut buffers = vec![vec![0u8; bytes]; depth];
        let mut pipeline = KernelPipeline::new(binder.batch(), depth).unwrap();
        let mut submit = [0u128; REQUESTS];
        let mut queued = submit;
        let mut finish = submit;
        let mut retries = 0;
        let mut peak = 0;
        let mut next = 0;
        mark();
        let origin = Instant::now();
        let mut uploads = selected.program().packet_uploads(binder.batch(), depth);
        while next < REQUESTS || !pipeline.is_empty() {
            if next < REQUESTS {
                let start = origin.elapsed();
                let accepted = binder
                    .try_submit(&mut pipeline, next, &inputs[next], |packet| {
                        let selected = catalog.select(&contract, KernelRequest::new(0, 1)).unwrap();
                        let input = uploads.upload(packet);
                        let call = selected.submit(vec![input], Program::submit).unwrap();
                        Ok::<_, ProgramError>(call.then(|values| {
                            let [Value::Array(output)] = values.as_slice() else { panic!("expected one vector") };
                            assert_eq!(output.data_type(), DataType::F32);
                            assert_eq!(output.shape().as_slice(), [ELEMENTS]);
                            let [shard] = output.shards() else { panic!("expected one shard") };
                            let buffer = shard.buffer().unwrap();
                            let layout = Layout::dense_major_to_minor(1);
                            let event = buffer.copy_to_host_buffer(Some(layout), buffers.pop().unwrap()).unwrap();
                            transfer(event).and_then(|copy| Ok((values, copy)))
                        }))
                    })
                    .unwrap();
                if accepted {
                    submit[next] = start.as_nanos();
                    queued[next] = origin.elapsed().as_nanos();
                    peak = peak.max(pipeline.len());
                    next += 1;
                    continue;
                }
                retries += 1;
                if pipeline.is_empty() {
                    assert!(origin.elapsed() < Duration::from_secs(30), "upload packets still retained");
                    std::thread::yield_now();
                    continue;
                }
            }

            let (key, result) = pipeline.complete().unwrap();
            let (_values, copy) = result.unwrap();
            let output = copy.into_buffer().unwrap();
            check_vector(key, &output, &answers);
            buffers.push(output);
            finish[key] = origin.elapsed().as_nanos();
        }
        uploads.drain();
        let elapsed = origin.elapsed();
        mark();
        assert_eq!(buffers.len(), depth);
        assert_eq!(peak, depth);
        let result = json!({
            "backend": format!("{:?}", runner.backend),
            "workload": "Vector",
            "reverse": reverse,
            "depth": depth,
            "peak": peak,
            "retries": retries,
            "elapsed_ns": elapsed.as_nanos(),
            "arrival_ns": ([0u128; REQUESTS]),
            "submit_ns": submit,
            "queued_ns": queued,
            "finish_ns": finish,
            "masks": [],
            "bytes": bytes,
            "grid": ELEMENTS / 128,
        });
        eprintln!("overlap {result}");
    }
}

/// Check the complete result before recycling the host buffer. Include the consumer in the timed interval.
fn check_vector(key: usize, output: &[u8], answers: &[f32]) {
    let (words, remainder) = output.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert_eq!(words.len(), ELEMENTS);
    for (i, &bytes) in words.iter().enumerate() {
        assert_eq!(u32::from_le_bytes(bytes), answers[sample(key, i)].to_bits());
    }
}

#[test]
fn test_overlap_on_cuda() {
    if let Ok(order) = env::var("RYFT_KERNEL_OVERLAP") {
        compare(&order, |runner, reverse| {
            pages::independent(runner, reverse, false);
            vectors(runner, reverse);
        });
    }
}

#[test]
fn test_short_on_cuda() {
    if let Ok(order) = env::var("RYFT_KERNEL_SHORT") {
        compare(&order, |runner, reverse| pages::independent(runner, reverse, true));
    }
}

#[test]
fn test_phase2_on_cuda() {
    if let Ok(order) = env::var("RYFT_KERNEL_PHASE2") {
        compare(&order, pages::phase2);
    }
}

#[test]
fn test_submission_on_cuda() {
    if let Ok(order) = env::var("RYFT_KERNEL_SUBMISSION") {
        compare(&order, pages::submission);
    }
}

/// Require each enabled adapter to launch the same workloads in one process.
fn compare(order: &str, benchmark: impl Fn(&DeviceRunner, bool)) {
    let reverse = match order {
        "forward" => false,
        "reverse" => true,
        _ => panic!("expected forward or reverse"),
    };
    assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
    let mut launched = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            benchmark(runner, reverse);
            launched = true;
        });
    }
    assert!(launched, "enable at least one CUDA 13 kernel adapter");
}

#[test]
fn test_permute() {
    let data = Array::vector(answers(0)).unwrap();
    let (definition, _) = permute::specialize::<7>(&data.r#type()).unwrap();
    let expected = Array::vector(answers(7)).unwrap();
    assert_eq!(definition.interpret(vec![data], 2).unwrap(), vec![expected]);
}

#[test]
fn test_permute_admission() {
    let (definition, _) = permute::specialize::<ROUNDS>(&ArrayType::new_static(DataType::F32, [ELEMENTS])).unwrap();
    let verified = definition.verify().unwrap();
    check_mosaic("permute", &verified);
    check_cutile("permute", &verified);
    assert!(!matches!(check_triton("permute", &verified), TritonResult::MissingBarrier));
}
