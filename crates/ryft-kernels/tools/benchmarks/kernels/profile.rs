//! Exercise an interchangeable routed projection in a two-lane host trace. Each page holds one activation vector.
//! The ordinary down projection supplies the next vector. No accelerator, checkpoint or service is required.

use std::sync::Arc;
use std::time::Duration;

use pretty_assertions::assert_eq;

use ryft_core::{
    Array, ArrayType, DataType, Dot, DotDimensionNumbers, Execution, Gather, GatherMode, Mul, ProgramError, Reduce,
    ReductionKind, Reshape, Slice, Typed, bf16,
};
use ryft_kernels::KernelPageAccess::{Read, Replace};
use ryft_kernels::{
    KernelCatalog, KernelContract, KernelContractError, KernelDefinition, KernelEnvironment, KernelNumerics,
    KernelPagePool, KernelPageUpdate, KernelRequest, KernelVariant,
};
use ryft_macros::kernel;

/// Each block reads one selected matrix per lane. Clip signed routes before converting them to tile indices.
#[kernel(crate = "ryft_kernels", grid(slot = 2))]
fn gate_up(
    #[input(data_type = BF16, rank = 1)] first: &Array,
    #[input(data_type = BF16, rank = 1)] second: &Array,
    #[input(data_type = BF16, rank = 3)] weights: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [slot])] first_routes: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [slot])] second_routes: &Array,
    #[output(data_type = BF16, shape = [2, 2], block = [1, 2], index = [slot, 0])] left: &mut Array,
    #[output(data_type = BF16, shape = [2, 2], block = [1, 2], index = [slot, 0])] right: &mut Array,
) {
    let stack = weights.tiles([1, 2, 2]).pad(0.0);
    let left_route = first_routes.load().reshape([]).maximum(0i32).minimum(2i32) as u32;
    let right_route = second_routes.load().reshape([]).maximum(0i32).minimum(2i32) as u32;
    let left_matrix = stack.load([left_route, 0u32, 0u32]).reshape([2, 2]) as f32;
    let right_matrix = stack.load([right_route, 0u32, 0u32]).reshape([2, 2]) as f32;
    left.store((left_matrix * (first.load() as f32)).sum([1]).reshape([1, 2]) as bf16);
    right.store((right_matrix * (second.load() as f32)).sum([1]).reshape([1, 2]) as bf16);
}

/// Gather the selected expert matrices before contracting. The small integral operands have exact products.
pub(crate) fn ordinary<T: Typed<Type = ArrayType> + Gather + Reshape + Dot>(
    inputs: &[T],
) -> Result<Vec<T>, ProgramError> {
    let [first, second, weights, left, right] = inputs else { unreachable!() };
    let dimensions = DotDimensionNumbers::new(vec![0], vec![2], vec![], vec![]);
    [(first, left), (second, right)]
        .into_iter()
        .map(|(input, routes)| input.dot(&weights.gather_axis(routes, 0, GatherMode::Clip)?, &dimensions))
        .collect()
}

/// Multiply gate and up, apply the ordinary grouped down projection and sum the two experts.
fn down(projected: &Array, routes: &Array, weights: &Array) -> Result<Array, ProgramError> {
    let activation = projected.slice_axis(1, 0, 1, 1)?.mul(&projected.slice_axis(1, 1, 2, 1)?)?;
    let stack = weights.gather_axis(routes, 0, GatherMode::Clip)?;
    let dimensions = DotDimensionNumbers::new(vec![1], vec![2], vec![0], vec![0]);
    activation.dot(&stack, &dimensions)?.reduce(&[0], ReductionKind::Sum)
}

/// Publish both implementations with the same resident stack. Occupancy alone determines admission in this
/// correctness check. The zero durations carry no timing information.
fn publish(
    contract: &KernelContract,
    direct: &KernelDefinition,
    generation: u64,
    inputs: &[Array],
) -> KernelCatalog<(Option<KernelDefinition>, Arc<Array>)> {
    let expected = ordinary(inputs).unwrap();
    let input_types = inputs.iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
    let output_types = expected.iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
    contract.validate_region(&input_types, &output_types, &[]).unwrap();
    let actual = direct.interpret(inputs.to_vec(), 2).unwrap();
    contract.validate_outputs(&expected, &actual).unwrap();

    let weights = Arc::new(inputs[2].clone());
    let mut catalog = KernelCatalog::new(generation);
    for (name, occupancy, program) in [("direct", 1..=1, Some(direct.clone())), ("ordinary", 1..=2, None)] {
        let variant = KernelVariant::new(name, occupancy, Duration::ZERO, Duration::ZERO, Duration::ZERO)
            .unwrap()
            .with_changing_membership(true)
            .with_fallback(program.is_none());
        catalog.publish(contract, variant, (program, weights.clone())).unwrap();
    }
    catalog
}

#[test]
fn test_routed_profile() {
    trace(|_, _, _| {});
}

/// Replay the host decisions and expose each input packet and its exact ordinary results to device checks.
pub(crate) fn trace(mut check: impl FnMut(&KernelDefinition, &[Array], &[Array])) {
    let page = ArrayType::new_static(DataType::BF16, [2]);
    let stack = ArrayType::new_static(DataType::BF16, [3, 2, 2]);
    let indices = ArrayType::new_static(DataType::I32, [2]);
    let (direct, binder) = gate_up::specialize(&page, &page, &stack, &indices, &indices).unwrap();
    let contract = binder.contract("routed pair", 1, KernelEnvironment::Interpreter, KernelNumerics::Exact).unwrap();
    contract.validate_kernel(&direct.verify().unwrap()).unwrap();
    assert!(contract.aliases().is_empty());

    let pages =
        [[1.0, 2.0], [1.0, 1.0], [0.0, 0.0]].map(|values| Array::vector(values.map(bf16::from_f32).to_vec()).unwrap());
    let mut versions = [0u64; 3];
    let pool = KernelPagePool::new(pages.clone().map(|value| [value]).to_vec()).unwrap();
    let weights = [
        [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    ]
    .map(|values| Array::from_elements(stack.clone(), &values.map(bf16::from_f32)).unwrap());
    let down_weights = Array::from_elements(
        ArrayType::new_static(DataType::BF16, [3, 2, 1]),
        &[1.0, 0.0, 0.0, -0.5, -1.0, 1.0].map(bf16::from_f32),
    )
    .unwrap();
    let seed = [
        pages[0].clone(),
        pages[1].clone(),
        weights[0].clone(),
        Array::vector(vec![0i32, 1]).unwrap(),
        Array::vector(vec![1i32, 2]).unwrap(),
    ];
    let mut catalog = publish(&contract, &direct, 0, &seed);
    let mut published = pages;

    // Cancel the second lane of the first mixed request. Its retry uses the original page and routes on the
    // direct path. Replace the weights while the next mixed submission still owns both pages.
    for (generation, routes, cancel, replace, state) in [
        (0, [Some([-1, 2]), None], None, false, [[-1.0, 3.0], [1.0, 1.0]]),
        (0, [Some([0, 1]), Some([1, 3])], Some(1), false, [[-3.0, -3.0], [1.0, 1.0]]),
        (0, [None, Some([1, 3])], None, false, [[-3.0, -3.0], [-2.0, 1.0]]),
        (0, [Some([1, 2]), Some([0, 2])], None, true, [[-18.0, 9.0], [-4.0, 2.0]]),
        (1, [None, Some([-2, 1])], None, false, [[-18.0, 9.0], [-4.0, -4.0]]),
        (1, [Some([0, 2]), Some([0, 1])], Some(0), false, [[-18.0, 9.0], [32.0, -16.0]]),
    ] {
        let occupancy = routes.iter().flatten().count();
        let request = KernelRequest::new(generation, occupancy).with_changing_membership(true);
        let selection = catalog.select(&contract, request).unwrap();
        assert_eq!(selection.variant().is_fallback(), occupancy == 2);
        let (_, resident) = selection.program();
        let previous = Arc::downgrade(resident);
        assert_eq!(resident.as_ref(), &weights[generation as usize]);

        let slots = [0, 1].map(|lane| if routes[lane].is_some() { lane } else { 2 });
        let accesses = slots.map(|page| {
            if page == 2 { Read { page, generation: 0 } } else { Replace { page, generation: versions[page] } }
        });
        let [left, right] = routes.map(|route| Array::vector(route.unwrap_or([0, 1]).to_vec()).unwrap());
        let inputs = [resident.as_ref().clone(), left, right];
        let snapshots = [0, 1, 2].map(|page| pool.page(page).unwrap());
        let mut reference = slots.map(|page| published[page].clone()).to_vec();
        reference.extend_from_slice(&inputs);
        let expected = ordinary(&reference).unwrap();
        check(&direct, &reference, &expected);

        let call = pool
            .submit_group(selection, [&accesses[..1], &accesses[1..]], inputs.clone(), |(program, _), inputs| {
                Execution::ready(match program {
                    Some(kernel) => kernel.interpret(inputs, 2),
                    None => ordinary(&inputs),
                })
            })
            .unwrap();

        if replace {
            let mut next = seed.clone();
            next[2] = weights[1].clone();
            catalog.replace(publish(&contract, &direct, 1, &next)).unwrap();
            assert!(previous.upgrade().is_some());
            assert_eq!(
                catalog.select(&contract, request).err(),
                Some(KernelContractError::Generation { requested: 0, published: 1 })
            );
        }

        assert_eq!(call.generation(), generation);
        let (outputs, updates) = call.await_group().unwrap();
        assert_eq!(previous.upgrade().is_none(), replace);
        contract.validate_outputs(&expected, &outputs).unwrap();

        let replacements = [0, 1].map(|lane| {
            if slots[lane] == 2 || cancel == Some(lane) {
                return None;
            }

            let replacement = down(&outputs[lane], &inputs[lane + 1], &down_weights).unwrap();
            versions[lane] += 1;
            Some(vec![[replacement]])
        });
        KernelPageUpdate::commit_group(updates, replacements).unwrap();

        // Check all three pages against the independently calculated trace, including the shared padding.
        for (page, (version, before)) in snapshots.into_iter().enumerate() {
            let (current, after) = pool.page(page).unwrap();
            assert_eq!(current, versions[page]);
            assert_eq!(before[0].logical_bytes(), published[page].logical_bytes());
            assert_eq!(Arc::ptr_eq(&before, &after), version == current);

            let values = state.get(page).copied().unwrap_or([0.0, 0.0]);
            published[page] = Array::vector(values.map(bf16::from_f32).to_vec()).unwrap();
            assert_eq!(after[0].logical_bytes(), published[page].logical_bytes());
        }
    }
    assert_eq!(versions, [3, 4, 0]);
}
