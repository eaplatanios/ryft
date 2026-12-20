// ANCHOR: imports
use std::env;
use std::io::Read;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use ryft::pjrt::{
    ClientOptions, DistributedRuntimeClientOptions,
    DistributedRuntimeServiceOptions, GpuClientOptions,
};
use ryft::xla::{
    DistributedRuntime, Error, PlacementOptions, Platform, Session,
};
use ryft::{
    Array, MeshAxis, MeshAxisType, ParallelReduce, Placement, Reduce,
    ReductionKind, ShardMapOptions, Sharding, ShardingDimension, shard_map,
};
// ANCHOR_END: imports

// ANCHOR: process
/// Runs one process of the job on its own GPU of this host.
fn run_process(
    process_index: usize,
    address: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Join the job before asking the CUDA plugin to create a client.
    let runtime = connect(Platform::Cuda, process_index, address)?;

    // Create a session that takes part in the job. Each process uses one
    // GPU, and the CUDA client lists the GPUs of both processes.
    let options = GpuClientOptions {
        visible_devices: Some(vec![process_index]),
        ..Default::default()
    };
    let session = Session::builder()
        .platform(Platform::Cuda)
        .client_options(ClientOptions::GPU(options))
        .distributed_runtime(runtime.clone())
        .build()?;
    let index = runtime.process_index();
    let addressable = session.addressable_devices()?;
    println!("process {index}: addressable = {addressable:?}");

    // Split four samples over a mesh with one device per process.
    // The session checks that both processes place the same samples.
    let axis = MeshAxis::new("x", PROCESS_COUNT, MeshAxisType::Manual)?;
    let mesh = session.mesh([axis])?;
    let logical_mesh = mesh.logical_mesh().clone();
    let split = vec![ShardingDimension::sharded(["x"])];
    let split = Sharding::new(logical_mesh.clone(), split)?;
    let samples = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0])?;
    let target = Placement::new(mesh, split.clone())?;
    let samples = session.place(samples, PlacementOptions::to(target))?;

    // Sum the local samples on each device, then add the two local sums
    // with a collective that both processes take part in.
    let total = shard_map(
        |local| {
            let sum = local.reduce(&[0], ReductionKind::Sum)?;
            sum.parallel_reduce(ReductionKind::Sum, "x")
        },
        samples,
        logical_mesh.clone(),
        split,
        Sharding::replicated(logical_mesh, 0),
        ShardMapOptions::new(),
    )?;
    let total = total.copy_to_host()?.elements::<f32>()?;
    println!("process {index}: total = {total:?}");
    assert_eq!(total, [10.0]);

    // Disconnect from the coordination service.
    runtime.shutdown()?;

    Ok(())
}
// ANCHOR_END: process
