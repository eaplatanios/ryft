//! Emitted sites and dependency checks for layouts with two terminal reductions.

use std::mem::replace;

use ryft_core::{ArrayType, DataType};
use ryft_kernels::{KernelDefinition, KernelSchedule};
use ryft_macros::kernel;
use ryft_mlir::{Block, Context, Operation, Region, Value};

use crate::kernels::gpu::lowering::dual::tests::{cluster_options, target};
use crate::kernels::gpu::lowering::tests::{evaluate, producer};
use crate::kernels::gpu::lowering::{EntrySchedule, Plan};
use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};
use crate::kernels::gpu::tests::{named_operations, operations};
use crate::kernels::gpu::{Compiler, GpuOperation};

use super::tests::check_sites;

/// Fixture with an in-loop reduction and two terminal stores in reverse sum order. Cases 1 through 4 introduce a wrong
/// layout, incomplete tile, padded row and repeated destination.
pub(super) fn definition<const CASE: usize>() -> KernelDefinition<GpuOperation> {
    /// Accumulates two products and writes their terminal reductions in reverse order.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = 2))]
    fn product<const CASE: usize>(
        #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, 0])] left: &Array,
        #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, 0])] right: &Array,
        #[input(data_type = BF16, rank = 2)] first: &Array,
        #[input(data_type = BF16, rank = 2)] second: &Array,
        #[inout(data_type = F32, rank = 2)] totals: &mut Array,
        #[inout(data_type = F32, rank = 2)] accumulators: &mut Array,
        #[inout(data_type = F32, rank = 2)] other: &mut Array,
    ) {
        let l = left.load();
        let r = right.load();
        let a_tiles = first.tiles([128, 128]).pad(0.0);
        let b_tiles = second.tiles([128, 128]).pad(0.0);
        let reductions = totals.tiles([128, 128]);
        let x = accumulators.tiles([256, 128]);
        let y = other.tiles([256, 128]);
        let target = tile as u32;
        let mut first_sum = zeros::<f32>([256, 128]);
        let mut second_sum = zeros::<f32>([256, 128]);
        let mut row = 0u32;

        #[bound(4)]
        while row < 4u32 {
            let a = a_tiles.load([row, 0u32]);
            let b = b_tiles.load([row, 0u32]);
            let projection = l.dot::<f32>(a, contracting = ([1], [1]));
            let other_projection = r.dot::<f32>(b, contracting = ([1], [1]));
            let weight = (projection * other_projection) as bf16;
            first_sum += weight.dot::<f32>(a);
            second_sum += (projection as bf16).dot::<f32>(b);
            let partial = weight.dot::<f32>(l, contracting = ([0], [0]));
            let transposed = partial.reshape([2, 64, 2, 16, 4]).transpose([0, 3, 2, 1, 4]);
            reductions.reduce_sum([row, 0u32], transposed.reshape([128, 128]));
            row += 1u32;
        }

        let packed = second_sum.reshape([2, 128, 32, 4]);
        #[specialize]
        let transposed = if CASE == 1 { packed.transpose([0, 1, 3, 2]) } else { packed.transpose([0, 2, 1, 3]) };
        y.reduce_sum([target, 0u32], transposed.reshape([256, 128]));
        let result = first_sum.reshape([2, 128, 32, 4]).transpose([0, 2, 1, 3]).reshape([256, 128]);
        #[specialize]
        if CASE == 4 {
            y.reduce_sum([target, 0u32], result);
        } else {
            x.reduce_sum([target, 0u32], result);
        }
    }

    let input = ArrayType::new_static(DataType::BF16, [512, 128]);
    let output = ArrayType::new_static(DataType::F32, [512, 128]);
    let other = ArrayType::new_static(
        DataType::F32,
        match CASE {
            2 => [511, 128],
            3 => [512, 256],
            _ => [512, 128],
        },
    );
    product::definition::<CASE>(&input, &input, &input, &input, &output, &output, &other).unwrap()
}

#[test]
fn test_terminal_accumulations() {
    let options = cluster_options(SPLIT_PRODUCT_THREADS)
        .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
    let schedule = KernelSchedule::new();
    let valid = definition::<0>();
    let kernel = valid.verify().unwrap();
    let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
    let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
    let protocol = products.protocol.as_ref().unwrap();
    protocol.validate(&products, i32::MAX as usize, true).unwrap();
    check_sites(&valid, &schedule, options.clone(), 4);
    for invalid in [definition::<1>(), definition::<2>(), definition::<3>(), definition::<4>()] {
        assert!(Plan::new(&invalid.verify().unwrap(), &target(), &options, &schedule).is_err());
    }

    // A missing wait before the second sum risks overwriting the first source. Redirect that dependency to the final
    // wait so the launch still drains all global writes on exit.
    let mut graph = protocol.graph(&products, 2);
    let waits = graph.additions.len();
    let first = graph.additions[waits - 4];
    let last = graph.additions[waits - 1];
    for node in &mut graph.nodes {
        node.predecessors.retain(|&before| before != first);
        if node.predecessors.contains(&last) {
            node.predecessors.push(first);
        }
    }
    let reason = graph.validate(protocol, &products, false).unwrap_err();
    assert!(reason.to_string().contains("unordered"), "{reason}");

    let mut graph = protocol.graph(&products, 2);
    let last = *graph.additions.last().unwrap();
    for node in &mut graph.nodes {
        node.predecessors.retain(|&before| before != last);
    }
    let reason = graph.validate(protocol, &products, false).unwrap_err();
    assert!(reason.to_string().contains("pending global addition"), "{reason}");
}

// Recover every scalar's global destination from the emitted vector store and bulk pointers. The reference order is
// `[block, quartet, row, inner]`. Two blocks cover a complete output.
#[test]
fn test_terminal_addresses() {
    let options = cluster_options(SPLIT_PRODUCT_THREADS)
        .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
    let valid = definition::<0>();
    let kernel = valid.verify().unwrap();
    let context = Context::new();
    let module = Compiler.module(&context, &kernel, &target(), &options, &KernelSchedule::new()).unwrap();
    let [launch] = named_operations(&module, "gpu.launch");
    let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
    let block = body.argument(0).unwrap().as_ref();
    let thread = body.argument(3).unwrap().as_ref();
    let cluster = body.argument(12).unwrap().as_ref();
    let all = operations(&module);
    let issues = all
        .iter()
        .filter(|op| {
            op.name().as_str() == Ok("llvm.inline_asm")
                && op
                    .string_attribute("asm_string")
                    .unwrap()
                    .string()
                    .as_str()
                    .unwrap()
                    .starts_with("cp.reduce.async.bulk.")
        })
        .skip(8)
        .collect::<Vec<_>>();
    assert_eq!(issues.len(), 4);
    let stores = all.iter().filter(|op| op.name().as_str() == Ok("llvm.store")).collect::<Vec<_>>();
    let stores = &stores[stores.len() - 32..];

    for sum in 0..2 {
        let mut covered = vec![false; 256 * 128];
        for rank in 0..2 {
            for group in 0..2 {
                for panel in 0..2 {
                    let issue = issues[2 * sum + panel];
                    let target = issue.operand_value(0).unwrap();
                    let mut address = target;
                    for _ in 0..3 {
                        address = producer(address).operand_value(0).unwrap();
                    }
                    assert_eq!(producer(address).name().as_str().unwrap(), "memref.extract_aligned_pointer_as_index");
                    let leader = vec![(block, 2 + rank), (thread, group * 128), (address, 0), (cluster, 1)];
                    let global = evaluate(target, leader.clone());
                    let shared = evaluate(issue.operand_value(1).unwrap(), leader);
                    for quartet in 0..8 {
                        let store = stores[sum * 16 + panel * 8 + quartet];
                        let ptr = store.operand_value(1).unwrap();
                        for row in 0..128 {
                            let slot = evaluate(ptr, vec![(block, rank), (thread, group * 128 + row)]);
                            let delta = slot - shared;
                            assert!(delta < 16384 && delta.is_multiple_of(16));
                            for inner in 0..4 {
                                let column = group * 64 + panel * 32 + quartet * 4 + inner;
                                let expected = ((rank * 32 + column / 4) * 128 + row) * 4 + column % 4;
                                let scalar = (global + delta) / 4 + inner - 256 * 128;
                                assert_eq!(scalar, expected);
                                assert!(!replace(&mut covered[scalar], true));
                            }
                        }
                    }
                }
            }
        }
        assert!(covered.into_iter().all(|seen| seen));
    }
}
