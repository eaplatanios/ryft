//! Submit distinguishable requests through a bounded pipeline. Verify every output before recycling
//! its host buffer, including transfers queued while the corresponding device result is pending.

use std::sync::Arc;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{Array, ArrayIrType, ArrayType, DataType, ProgramError, Typed, ValueProjection};
use ryft_kernels::{
    KernelCallContext, KernelCatalog, KernelContract, KernelNumerics, KernelPipeline, KernelRequest, KernelSchedule,
    KernelVariant,
};
use ryft_pjrt::{BufferType, Layout};
use ryft_xla::{Array as DeviceArray, Value};

use super::compilers::{TritonResult, check_cutile, check_mosaic, check_triton};
use super::execution::{Backend, DeviceRunner, Program, placed_types, run};
use super::readback::transfer;

const ELEMENTS: usize = 1 << 13;

/// Reuse each of the four readback buffers and drain a partially full pipeline.
const REQUESTS: usize = 9;

/// Keep the long loop to exercise compact lowering and the dependency between iterations.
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
fn vectors(runner: &DeviceRunner) {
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
    let (output, elapsed) = program.invoke(&placed);
    let startup = start.elapsed();
    check_vector(0, &output[0].copy_to_host_bytes().unwrap(), &answers);
    let [packet] = placed.as_slice() else { panic!("expected one packed input") };
    let contract = KernelContract::new(
        "independent vectors",
        1,
        packet.session().kernel_environment(packet.mesh()).unwrap(),
        KernelNumerics::Exact,
        placed_types(&placed),
        placed_types(&output),
        vec![],
    )
    .unwrap();
    let variant = KernelVariant::new("permute", 1..=1, startup, elapsed, elapsed).unwrap();
    let mut catalog = KernelCatalog::new(0);
    catalog.publish(&contract, variant, program).unwrap();

    let [shard] = packet.shards() else { panic!("expected one shard") };
    let buffer = shard.buffer().unwrap();
    let bytes = ELEMENTS * size_of::<f32>();
    for depth in [1, 4] {
        // Allocate the destinations together. On the Spark, allocating each one on submission serialized
        // its upload behind the preceding kernel. The pipeline still bounds the number of pending calls.
        let uploads = packet
            .client()
            .host_to_device_transfer_manager_with_default_layouts(
                vec![(BufferType::U8, buffer.dimensions().unwrap()); REQUESTS],
                buffer.memory().unwrap(),
            )
            .unwrap();
        let mut transfers = Vec::with_capacity(REQUESTS);
        let mut upload = |index, data: Arc<[u8]>| {
            transfers.push(uploads.transfer_data(index, Arc::new(data), 0, true).unwrap());
            DeviceArray::from_addressable_buffers(
                packet.session(),
                binder.batch().packed_type().clone(),
                packet.mesh().clone(),
                None,
                vec![uploads.retrieve_buffer(index).unwrap()],
            )
            .unwrap()
        };

        let mut buffers = vec![vec![0u8; bytes]; depth];
        let mut pipeline = KernelPipeline::new(binder.batch(), depth).unwrap();
        let mut peak = 0;
        let mut next = 0;
        let mut seen = [false; REQUESTS];
        let origin = Instant::now();
        while next < REQUESTS || !pipeline.is_empty() {
            if next < REQUESTS {
                let accepted = binder
                    .try_submit(&mut pipeline, next, &inputs[next], |data| {
                        let selected = catalog.select(&contract, KernelRequest::new(0, 1)).unwrap();
                        let call = selected.submit(vec![upload(next, data)], Program::submit).unwrap();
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
                    peak = peak.max(pipeline.len());
                    next += 1;
                    continue;
                }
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
            assert!(!std::mem::replace(&mut seen[key], true));
        }
        assert_eq!(transfers.len(), REQUESTS);
        for event in transfers {
            event.r#await().unwrap();
        }
        assert_eq!(buffers.len(), depth);
        assert_eq!(peak, depth);
        assert_eq!(seen, [true; REQUESTS]);
    }
}

fn check_vector(key: usize, output: &[u8], answers: &[f32]) {
    let (words, remainder) = output.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert_eq!(words.len(), ELEMENTS);
    for (i, &bytes) in words.iter().enumerate() {
        assert_eq!(u32::from_le_bytes(bytes), answers[sample(key, i)].to_bits());
    }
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

#[test]
fn test_pipeline_on_cuda() {
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, vectors);
    }
}
