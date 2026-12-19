// ANCHOR: imports
use ryft::xla::{self, Error, PlacementOptions, Session};
use ryft::{
    Array, Div, MeshAxis, MeshAxisType, ParallelReduce, Placement, Reduce,
    ReductionKind, ShardMapOptions, Sharding, ShardingDimension, Typed,
    shard_map,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a mesh whose only axis `x` spans the four CPU
    // devices. A manual axis is one along which the program, rather than
    // XLA, decides what each device computes and communicates.
    let session = Session::new()?;
    let mesh = session.mesh([MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
    let logical_mesh = mesh.logical_mesh().clone();

    // Split eight samples along `x`, so that each device holds two.
    let split = vec![ShardingDimension::sharded(["x"])];
    let split = Sharding::new(logical_mesh.clone(), split)?;
    let replicated = Sharding::replicated(logical_mesh.clone(), 0);
    let samples = Array::vector((1..=8).map(|i| i as f32).collect())?;
    let target = Placement::new(mesh, split.clone())?;
    let samples = session.place(samples, PlacementOptions::to(target))?;
    println!("global input: {}", samples.r#type());

    // Normalize the samples so that they sum to one. Each device sums its
    // own samples, `parallel_reduce` adds the local sums of all devices
    // along `x`, and each device divides its samples by that total.
    let (normalized, total) = shard_map(
        |local| {
            println!("local input: {}", local.r#type());
            let sum = local.reduce(&[0], ReductionKind::Sum)?;
            println!("local sum: {}", sum.r#type());
            let total = sum.parallel_reduce(ReductionKind::Sum, "x")?;
            println!("total: {}", total.r#type());
            Ok((local.div(&total)?, total))
        },
        samples.clone(),
        logical_mesh.clone(),
        split.clone(),
        (split.clone(), replicated.clone()),
        ShardMapOptions::new(),
    )?;
    println!("normalized:");
    print_shards(&normalized)?;
    println!("total:");
    print_shards(&total)?;

    // Check the global results against the same calculation on the host.
    let normalized = normalized.copy_to_host()?.elements::<f32>()?;
    for (index, value) in normalized.into_iter().enumerate() {
        let expected = (index + 1) as f32 / 36.0;
        assert!((value - expected).abs() < 1e-6);
    }
    assert_eq!(total.copy_to_host()?.elements::<f32>()?, [36.0]);

    // Return the local sum without the collective. Each device holds a
    // different sum, so the replicated output sharding is rejected.
    let result = shard_map(
        |local| local.reduce(&[0], ReductionKind::Sum),
        samples,
        logical_mesh,
        split,
        replicated,
        ShardMapOptions::new(),
    );
    match result {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("the local sums differ across devices"),
    }

    Ok(())
}
// ANCHOR_END: main
