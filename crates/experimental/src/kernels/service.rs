//! Fixed-width kernel calls with changing lane membership. Stage two calls from the same grouped packet,
//! return one compact result and retain each page reservation until the result copy drains.

use std::sync::Arc;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{
    Array, ArrayIrType, ArrayType, Concatenate, ConvertElementType, DataType, Log, Neg, ParameterProjection,
    ValueProjection,
};
use ryft_kernels::{
    KernelCallContext, KernelCatalog, KernelContract, KernelInputBuffers, KernelNumerics, KernelPageAccess,
    KernelPagePool, KernelPageUpdate, KernelReadbackBuffers, KernelRequest, KernelSchedule, KernelVariant,
};
use ryft_pjrt::Layout;
use ryft_xla::{Array as DeviceArray, Value};

use super::compilers::{TritonResult, check_triton};
use super::execution::{Backend, run};
use super::{readback, traffic};

/// Advances one binary recurrence. A zero length leaves the page untouched.
#[kernel(batch(token, length))]
fn advance(
    #[input(data_type = F32, rank = 1)] page: &Array,
    #[input(data_type = F32, rank = 0)] token: &Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
    #[input(data_type = F32, rank = 0)] weight: &Array,
    #[output(data_type = F32, shape = [8])] replacement: &mut Array,
    #[output(data_type = I32, shape = [1])] selected: &mut Array,
    #[output(data_type = F32, shape = [1])] normalizer: &mut Array,
) {
    let positions = iota::<u32>(8) + 1u32;
    let end = length.load();
    let current = page.load();
    let previous = select(positions + 1u32 == end, current, zeros::<f32>([8])).sum([0]);
    let next = previous * 0.5f32 + (1.0f32 - 2.0f32 * token.load());
    let score = (weight.load() * next).broadcast([2], []);
    let logits = select(iota::<u32>(2) == 0u32, score, -score);
    replacement.store(select(positions == end, next.broadcast([8], []), current));
    selected.store(logits.argmax(0).reshape([1]));
    normalizer.store((logits - logits.reduce_max([0])).exp().sum([0]).reshape([1]));
}

/// Computes the updated page, the winning index and its log probability without calling Ryft operations.
fn reference(mut page: [f32; 8], token: u32, length: usize, weight: f32) -> ([f32; 8], i32, f64) {
    let previous = if length == 1 { 0.0 } else { page[length - 2] };
    let next = previous * 0.5 + if token == 0 { 1.0 } else { -1.0 };
    page[length - 1] = next;
    let score = f64::from(weight * next);
    (page, i32::from(score < 0.0), -(-2.0 * score.abs()).exp().ln_1p())
}

#[test]
fn test_advance() {
    let scalar = ArrayType::scalar(DataType::F32);
    let definition = advance::definition(
        &ArrayType::new_static(DataType::F32, [8]),
        &scalar,
        &ArrayType::scalar(DataType::U32),
        &scalar,
    )
    .unwrap();
    let verified = definition.verify().unwrap();
    assert!(!matches!(check_triton("advance", &verified), TritonResult::MissingBarrier));
    let mut state = [99.0f32; 8];
    for (end, token) in [0, 1, 0, 1].into_iter().enumerate() {
        let page = Array::vector(state.to_vec()).unwrap();
        let value = Array::scalar(token as f32).unwrap();
        let length = Array::scalar(end as u32).unwrap();
        let weight = Array::scalar(-1.0f32).unwrap();
        let (page, selected, normalizer) = advance(&page, &value, &length, &weight).unwrap();
        if end > 0 {
            let (updated, id, score) = reference(state, token, end, -1.0);
            state = updated;
            assert_eq!(selected.elements::<i32>().unwrap(), [id]);
            let sum = normalizer.elements::<f32>().unwrap()[0];
            assert!((f64::from(-sum.ln()) - score).abs() < 1e-6);
        }
        assert_eq!(page.elements::<f32>().unwrap(), state);
    }
}

#[test]
fn test_service_on_cuda() {
    run(Backend::Triton, |runner| {
        let page = ArrayType::new_static(DataType::F32, [8]);
        let scalar = ArrayType::scalar(DataType::F32);
        let (definition, binder) =
            advance::specialize(&page, &scalar, &ArrayType::scalar(DataType::U32), &scalar).unwrap();
        let group = binder.group::<2>(1).unwrap();
        let types = vec![page.clone(), page, group.batch().packed_type().clone(), scalar]
            .into_iter()
            .map(ArrayIrType::Array)
            .collect();
        let binding = runner.binding_for(&[&definition], KernelSchedule::default(), false).unwrap();
        let program = runner
            .compile_inputs("service", types, Some(binding), None, |mut inputs| {
                let weight = inputs.pop().unwrap();
                let packet = ValueProjection::<ArrayType>::into_projected(inputs.pop().unwrap())?;
                let mut outputs = Vec::new();
                let mut tokens = Vec::new();
                let mut sums = Vec::new();
                for (page, (token, length)) in inputs.into_iter().zip(binder.unpack_group(&group, &packet)?) {
                    let args = [page, token.into_value(), length.into_value(), weight.clone()];
                    let results = args[0].context().call_kernel(&definition, &args)?;
                    let [page, token, sum] = results.project_parameters::<ArrayType>()?.try_into().unwrap();
                    outputs.push(page.into_value());
                    tokens.push(token);
                    sums.push(sum);
                }
                let ids = tokens[0].concatenate_with([&tokens[1]], 0)?;
                let scores = sums[0].concatenate_with([&sums[1]], 0)?.log()?.neg()?;
                let bits = scores.bitcast_element_type(DataType::I32)?;
                outputs.push(ids.concatenate_with([&bits], 0)?.into_value());
                Ok(outputs)
            })
            .unwrap();
        let [padding, first, second] = program
            .upload_inputs(&[
                Array::vector(vec![99.0f32; 8]).unwrap(),
                Array::scalar(1.0f32).unwrap(),
                Array::scalar(-1.0f32).unwrap(),
            ])
            .try_into()
            .unwrap();
        let packet = group
            .batch()
            .pack(&[
                &Array::scalar(0.0f32).unwrap(),
                &Array::scalar(1u32).unwrap(),
                &Array::scalar(1.0f32).unwrap(),
                &Array::scalar(1u32).unwrap(),
            ])
            .unwrap();
        let packet = program.upload_inputs(&[packet]).remove(0);
        let program = Arc::new(program);
        let warm = |generation, weight: DeviceArray| {
            let inputs = [padding.clone(), padding.clone(), packet.clone(), weight.clone()];
            let (outputs, cost) = program.invoke(&inputs);
            let contract = KernelContract::new(
                "changing membership",
                1,
                padding.session().kernel_environment(padding.mesh()).unwrap(),
                KernelNumerics::Custom("exact pages and IDs, selected scores within 1e-6".into()),
                traffic::types(&inputs),
                traffic::types(&outputs),
                vec![],
            )
            .unwrap();
            let variant = KernelVariant::new("two lanes", 1..=2, program.compilation_duration(), cost, cost)
                .unwrap()
                .with_changing_membership(true);
            let mut catalog = KernelCatalog::new(generation);
            catalog.publish(&contract, variant, Arc::clone(&program)).unwrap();
            (catalog, contract, weight)
        };
        let profiles = [warm(0, first), warm(1, second)];
        let pool = KernelPagePool::new(vec![[padding]; 3]).unwrap();
        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        let destinations = KernelReadbackBuffers::new(4 * size_of::<i32>(), 1).unwrap();
        let destination = destinations.try_acquire().unwrap().as_ref().as_ptr();
        let zero = Array::scalar(0.0f32).unwrap();
        let empty = Array::scalar(0u32).unwrap();
        let pad = binder.prepare_inputs(&zero, &empty).unwrap();
        let mut versions = [0u64; 2];
        let mut pages = [[99.0f32; 8]; 2];
        // Both weight generations reuse the same compiled program. Drop lane 1 on the second call, then
        // retry its uncommitted position. An absent lane binds only the immutable padding page.
        for (generation, rows, cancel) in [
            (0, [Some((0, 1)), Some((1, 1))], None),
            (0, [Some((1, 2)), Some((0, 2))], Some(1)),
            (0, [None, Some((0, 2))], None),
            (0, [Some((1, 3)), None], None),
            (1, [Some((0, 1)), Some((1, 1))], None),
            (1, [Some((1, 2)), None], None),
        ] {
            let (catalog, contract, weight) = &profiles[generation];
            let request =
                KernelRequest::new(generation as u64, rows.iter().flatten().count()).with_changing_membership(true);
            let selection = catalog.select(contract, request).unwrap();
            let fields = rows.map(|row| {
                row.map(|(token, length)| (Array::scalar(token as f32).unwrap(), Array::scalar(length as u32).unwrap()))
            });
            let lanes = fields
                .each_ref()
                .map(|field| field.as_ref().map(|(token, length)| binder.prepare_inputs(token, length).unwrap()));
            let bytes = group.try_pack_partial(&mut buffers, &lanes, &pad).unwrap().unwrap();
            let packet = program.upload_packet(bytes, group.batch().packed_type());
            let accesses = [0, 1].map(|lane| {
                [if rows[lane].is_some() {
                    KernelPageAccess::Replace { page: lane, generation: versions[lane] }
                } else {
                    KernelPageAccess::Read { page: 2, generation: 0 }
                }]
            });
            let target = destinations.try_acquire().unwrap();
            assert_eq!(target.as_ref().as_ptr(), destination);
            let call = pool
                .submit_group(
                    selection,
                    accesses.each_ref().map(|a| a.as_slice()),
                    [packet, weight.clone()],
                    |program, inputs| program.submit(inputs),
                )
                .unwrap()
                .then(|values| {
                    let [Value::Array(a), Value::Array(b), Value::Array(packet)] = &values[..] else { unreachable!() };
                    let [shard] = packet.shards() else { unreachable!() };
                    let event = shard
                        .buffer()
                        .unwrap()
                        .copy_to_host_buffer(Some(Layout::dense_major_to_minor(1)), target)
                        .unwrap();
                    readback::transfer(event).and_then(|result| Ok(([a.clone(), b.clone()], result)))
                });
            assert!(destinations.try_acquire().is_none());
            let ((outputs, copy), updates) = call.await_group().unwrap();
            let bytes = copy.into_buffer().unwrap();
            let words = bytes.as_ref().as_chunks::<4>().0;
            let replacements = [0, 1].map(|lane| {
                let (token, length) = rows[lane]?;
                let weight = if generation == 0 { 1.0 } else { -1.0 };
                let (page, id, score) = reference(pages[lane], token, length, weight);
                assert_eq!(i32::from_ne_bytes(words[lane]), id);
                assert!((f64::from(f32::from_ne_bytes(words[lane + 2])) - score).abs() < 1e-6);
                if Some(lane) == cancel {
                    return None;
                }
                pages[lane] = page;
                versions[lane] += 1;
                Some(vec![[outputs[lane].clone()]])
            });
            KernelPageUpdate::commit_group(updates, replacements).unwrap();
            // Validation snapshots are separate from the single 16-byte transfer that each call needs.
            for lane in 0..2 {
                let (version, state) = pool.page(lane).unwrap();
                assert_eq!(version, versions[lane]);
                assert_eq!(state[0].copy_to_host().unwrap().elements::<f32>().unwrap(), pages[lane]);
            }
            assert_eq!(pool.page(2).unwrap().0, 0);
        }
    });
}
