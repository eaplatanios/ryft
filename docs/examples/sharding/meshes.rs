// ANCHOR: imports
use ryft::xla::{self, Error, PlacementOptions, Session};
use ryft::{
    Array, ConstrainSharding, MeshAxis, MeshAxisType, Placement, Reduce,
    Reshard, Sharding, ShardingDimension, Typed,
};
// ANCHOR_END: imports

// ANCHOR: print_shards
/// Prints the placement of `array` and the shard that each device holds.
fn print_shards(array: &xla::Array) -> Result<(), Error> {
    // Compare the sharding in the type with the actual placement, then
    // read each local shard as a dense array of `F32` values.
    println!("  type = {}", array.r#type());
    println!("  sharding = {}", array.sharding());
    for shard in array.addressable_shards() {
        let values: Vec<f32> = shard
            .copy_to_host_bytes()?
            .chunks_exact(4)
            .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect();
        println!(
            "  device {}: shape = {}, values = {values:?}",
            shard.device().id(),
            shard.shape(),
        );
    }

    Ok(())
}
// ANCHOR_END: print_shards

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a mesh that arranges its four CPU devices in a
    // 2x2 grid. Placement along the explicit axis `x` is part of an array's
    // type, while placement along the auto axis `y` is left to XLA.
    let session = Session::new()?;
    let mesh = session.mesh([
        MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
        MeshAxis::new("y", 2, MeshAxisType::Auto)?,
    ])?;
    let logical_mesh = mesh.logical_mesh().clone();

    // Split the rows of a 4x2 matrix along `x` and place it on the mesh.
    let matrix = Array::matrix(4, 2, (0..8).map(|i| i as f32).collect())?;
    let rows = Sharding::new(
        logical_mesh.clone(),
        vec![
            ShardingDimension::sharded(["x"]),
            ShardingDimension::replicated(),
        ],
    )?;
    let placement = Placement::new(mesh.clone(), rows)?;
    let placed =
        session.place(matrix.clone(), PlacementOptions::to(placement))?;
    println!("after place:");
    print_shards(&placed)?;

    // Move the split to the columns. A reshard changes the type.
    let columns = Sharding::new(
        logical_mesh.clone(),
        vec![
            ShardingDimension::replicated(),
            ShardingDimension::sharded(["x"]),
        ],
    )?;
    let resharded = placed.reshard(&columns)?;
    println!("after reshard:");
    print_shards(&resharded)?;

    // Also split the rows along the auto axis `y`. A constraint changes the
    // placement but not the type.
    let constraint = Sharding::new(
        logical_mesh,
        vec![
            ShardingDimension::sharded(["y"]),
            ShardingDimension::replicated(),
        ],
    )?;
    let constrained = resharded.constrain_sharding(&constraint)?;
    println!("after constrain_sharding:");
    print_shards(&constrained)?;

    // Sum each column on the devices, copy the global result to the host
    // and compare it with the same sum of the matrix on the host.
    let sums = constrained.reduce_sum(&[0], None)?;
    println!("column sums: type = {}", sums.r#type());
    let sums = sums.copy_to_host()?;
    let expected = matrix.reduce_sum(&[0], None)?;
    println!("column sums = {sums}");
    assert_eq!(sums.elements::<f32>()?, expected.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
