//! Compare two-device peer products with a gather followed by a local tensor memory product or an XLA dot.
//! XLA owns the collective and its dependencies. The local kernel only sees ordinary device buffers.

use std::sync::Arc;

use serde_json::json;

use ryft::kernels::{KernelCallContext, KernelSchedule};
use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, Launch, Options};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{ArrayError, ArrayTracer, Error, KernelCompilerBinding, KernelStagingContext};
use ryft::{
    Array, ArrayType, DataType, DeviceMesh, Dot, DotDimensionNumbers, MeshAxis, MeshAxisType, ParallelAllGather,
    ParallelVary, ParameterProjection, ShardMapOptions, Sharding, ShardingDimension, bf16, kernel, shard_map,
};

use super::execution::{Backend, DeviceRunner, runner};
use super::tensor_memory::product;

/// The peer interpreter returns both the rank-ordered rows and the product with each rank's own weights.
#[kernel]
fn gathered_product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(gather = left)] gathered: &Array,
    #[output(data_type = F32, shape = [gathered.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(gathered.load().dot::<f32>(right.load()));
}

/// Receive the other rank's product and multiply that rank's left input by this rank's own weights as well.
#[kernel]
fn exchanged_products(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(peer, data_type = F32, shape = [left.shape()[0], right.shape()[1]])] sent: &mut Array,
    #[input(peer = left)] remote: &Array,
    #[output(data_type = F32, shape = [remote.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    let weights = right.load();
    sent.store(left.load().dot::<f32>(weights));
    output.store(remote.load().dot::<f32>(weights));
}

/// The first three cases return the same values. The exchange checks transfers on both sides of the local kernel.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Product {
    TensorMemory,
    Gather,
    Dot,
    Exchange,
}

/// Small integer entries give exact `BF16` operands and `F32` sums for either reduction order.
fn matrix(rows: usize, columns: usize, seed: usize) -> Array {
    let data = (0..rows * columns).map(|i| bf16::from_f32(((i * 7 + seed) % 13) as f32 - 6.0)).collect();
    Array::matrix(rows, columns, data).unwrap()
}

/// Place consecutive rows on consecutive ranks. Compare each returned shard in logical rank order.
fn measure(runner: &DeviceRunner, variant: Product) {
    let mesh = runner.mesh.logical_mesh();
    let rows = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["device"]), ShardingDimension::Replicated])
        .unwrap();
    let bf16_matrix = |shape: [usize; 2]| ArrayType::new_static(DataType::BF16, shape);
    let name = match variant {
        Product::TensorMemory => "gather_tmem",
        Product::Gather => "gather_peer",
        Product::Dot => "gather_dot",
        Product::Exchange => "exchange_peer",
    };
    let peer = if variant == Product::Exchange {
        exchanged_products::definition(&bf16_matrix([64, 16]), &bf16_matrix([16, 32])).unwrap()
    } else {
        gathered_product::definition(&bf16_matrix([64, 16]), &bf16_matrix([16, 32])).unwrap()
    };
    let local = product::definition(&bf16_matrix([128, 16]), &bf16_matrix([16, 32])).unwrap();
    let types = [[128, 16], [32, 32]].map(|shape| bf16_matrix(shape).with_sharding(rows.clone()).unwrap());
    let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
        Compiler,
        runner.mosaic_target(),
        Options::default().with_launch(Launch::new(128).unwrap()),
        KernelSchedule::default(),
        MosaicGpuCustomCallAdapter,
        1024,
    )
    .unwrap();

    let program = runner
        .compile_inputs(name, types.clone().map(Into::into).into(), binding, |inputs| {
            let inputs = inputs.project_parameters::<ArrayType>()?;
            let (first, output) = shard_map(
                |(left, right): (ArrayTracer, ArrayTracer)| {
                    if matches!(variant, Product::Gather | Product::Exchange) {
                        let inputs = [left.into_value(), right.into_value()];
                        let outputs = inputs[0].context().stage_peer_kernel(&peer, "device", &inputs)?;
                        let [first, output]: [ArrayTracer; 2] =
                            outputs.project_parameters::<ArrayType>()?.try_into().unwrap();
                        // Keep one physical copy per rank at the boundary, as for the explicit all-gather controls.
                        let first = if variant == Product::Gather { first.parallel_vary("device")? } else { first };
                        return Ok((first, output));
                    }

                    let gathered = left.parallel_all_gather_tiled("device", 0)?;
                    let output = if variant == Product::TensorMemory {
                        let context = gathered.value().context();
                        context.call_projected_kernel(&local, &[gathered.clone(), right])?.remove(0)
                    } else {
                        gathered.dot_with_accumulation_type(&right, &DotDimensionNumbers::matmul(), DataType::F32)?
                    };
                    Ok((gathered, output))
                },
                (inputs[0].clone(), inputs[1].clone()),
                mesh.clone(),
                (rows.clone(), rows.clone()),
                (rows.clone(), rows.clone()),
                ShardMapOptions::new(),
            )?;
            Ok(vec![first.into_value(), output.into_value()])
        })
        .unwrap();

    // Reject an absent participant before dispatch. A complete generation must still run on the same session.
    let incomplete = program.upload_shards(&types[0], [Arc::from(matrix(64, 16, 0).storage_bytes())]);
    assert!(matches!(incomplete, Err(Error::Array(error)) if matches!(*error, ArrayError::MissingHostShard { .. })));

    let mut times = Vec::with_capacity(32);
    for generation in [0, 1, 0] {
        let host = [0, 1].map(|rank| {
            let seed = 4 * generation + 2 * rank;
            [matrix(64, 16, seed), matrix(16, 32, seed + 1)]
        });
        let expected = peer.interpret(host.each_ref().map(|inputs| inputs.as_slice()), 1).unwrap();

        // Submit immediately after upload. XLA must honor dependencies on the remote inputs and local weights.
        let inputs = [0, 1].map(|i| {
            let packets = host.each_ref().map(|rank| Arc::from(rank[i].storage_bytes()));
            program.upload_shards(&types[i], packets).unwrap()
        });
        let check = || {
            let (outputs, _) = program.invoke(&inputs);
            assert_eq!(outputs.len(), 2);
            for (rank, device) in runner.mesh.devices().iter().enumerate() {
                let arrays = inputs.iter().chain(&outputs);
                let reference = host[rank].iter().chain(&expected[rank]);
                let first = if variant == Product::Exchange { "peer product" } else { "gather" };
                for ((array, expected), label) in arrays.zip(reference).zip(["left", "right", first, "product"]) {
                    let shard = array.device_shard(device.id()).unwrap();
                    assert!(
                        shard.copy_to_host_bytes().unwrap() == expected.storage_bytes(),
                        "{name} generation {generation} rank {rank} returned incorrect {label}",
                    );
                }
            }
        };

        // Time resident buffers between exact checks, then replace both inputs and replay the original values.
        check();
        if times.is_empty() {
            for _ in 0..4 {
                program.invoke(&inputs);
            }
            times.extend((0..32).map(|_| program.invoke(&inputs).1.as_nanos()));
            check();
        }
    }

    let record = json!({
        "variant": name, "devices": runner.mesh.devices().iter().map(|device| device.id()).collect::<Vec<_>>(),
        "artifact_bytes": program.artifact_bytes(), "compile_ns": program.compilation_duration().as_nanos(),
        "reload_ns": program.reload_duration().as_nanos(), "temporary_bytes": program.scratch_bytes(), "host_ns": times,
    });
    eprintln!("\ngather {record}");
}

#[test]
#[ignore = "requires two CUDA 13 devices with tensor memory"]
fn test_mosaic_gather_on_cuda() {
    let axis = MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap();
    let mut runner = runner(Backend::Mosaic, axis).expect("enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1`");
    let mut variants = [Product::TensorMemory, Product::Gather, Product::Dot, Product::Exchange];
    for reverse in [false, true] {
        if reverse {
            let devices = runner.mesh.devices().iter().rev().cloned().collect();
            runner.mesh = DeviceMesh::new(runner.mesh.logical_mesh().clone(), devices).unwrap();
            variants.reverse();
        }
        for variant in variants {
            measure(&runner, variant);
        }
    }
}
