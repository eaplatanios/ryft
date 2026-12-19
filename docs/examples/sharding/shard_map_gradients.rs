// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, CompiledFunction, ExportOptions, PlacementOptions,
    Session,
};
use ryft::{
    Array, ArrayType, Dot, DotDimensionNumbers, MeshAxis, MeshAxisType, Mul,
    ParallelCast, ParallelCastTarget, ParallelReduce, Placement, ProgramError,
    Reduce, ReductionKind, ShardMapOptions, Sharding, ShardingDimension, Typed,
    differentiate_at, shard_map,
};
// ANCHOR_END: imports

// ANCHOR: main
/// A compiled function of the weights and the samples.
type Compiled = CompiledFunction<(ArrayType, ArrayType), ArrayType>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a mesh with one manual axis `x` over the four CPU
    // devices. Split the samples along `x` and replicate the weights.
    let session = Session::new()?;
    let mesh = session.mesh([MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
    let logical_mesh = mesh.logical_mesh().clone();
    let samples = (0..16).map(|i| (i % 5) as f32 - 2.0).collect();
    let samples = Array::matrix(8, 2, samples)?;
    let weights = Array::vector(vec![0.5f32, 1.0])?;
    let split = vec![
        ShardingDimension::sharded(["x"]),
        ShardingDimension::replicated(),
    ];
    let split = Sharding::new(logical_mesh.clone(), split)?;
    let replicated = Sharding::replicated(logical_mesh.clone(), 1);
    let inputs = session.place(
        (weights.clone(), samples.clone()),
        PlacementOptions::to((
            Placement::new(mesh.clone(), replicated.clone())?,
            Placement::new(mesh.clone(), split.clone())?,
        )),
    )?;
    let types =
        (inputs.0.r#type().into_owned(), inputs.1.r#type().into_owned());

    // Compute the expected loss and gradients on the host. All values are
    // multiples of 0.25, so both sides compute them exactly.
    let (expected_loss, expected_gradients) =
        differentiate_at((weights, samples))
            .value_and_gradient(|(weights, samples)| loss(weights, samples))?;

    // Either sum the loss over the devices inside the map, which makes it
    // replicated, or leave it unreduced, as one partial sum per device.
    let total = Sharding::replicated(logical_mesh.clone(), 0);
    let partial = total.clone().with_unreduced_axes(["x"])?;
    for output in [total, partial] {
        let reduce = output.unreduced_axes().is_empty();

        // Compile the loss and derive its gradient with respect to both
        // inputs.
        let compiled_loss = Compiled::compile(
            |_, _, (weights, samples)| {
                let loss = shard_map(
                    |(weights, samples)| {
                        let loss = loss(weights, samples)?;
                        if reduce {
                            loss.parallel_reduce(ReductionKind::Sum, "x")
                        } else {
                            loss.parallel_cast(
                                "x",
                                ParallelCastTarget::Unreduced,
                            )
                        }
                    },
                    (weights, samples),
                    logical_mesh.clone(),
                    (replicated.clone(), split.clone()),
                    output.clone(),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?;
                Ok(loss)
            },
            Vec::new(),
            types.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let compiled_gradients = compiled_loss.gradient(&session)?;

        // Count the collectives in the lowered programs.
        let options = ExportOptions::new();
        let count = |text: String| text.matches("stablehlo.all_reduce").count();
        let staged = session
            .export_staged_function(&compiled_loss.staged(), &options)?;
        let loss_collectives = count(staged.to_stable_hlo()?);
        let staged = session
            .export_staged_function(&compiled_gradients.staged(), &options)?;
        let gradient_collectives = count(staged.to_stable_hlo()?);
        println!("loss sharding = {output}");
        println!("  all_reduce in the loss = {loss_collectives}");
        println!("  all_reduce in the gradients = {gradient_collectives}");

        // Run both programs and print the loss that each device holds.
        let value =
            compiled_loss.executable().execute(&session, inputs.clone())?;
        for shard in value.addressable_shards() {
            let bytes = shard.copy_to_host_bytes()?;
            let shard_value = f32::from_ne_bytes(bytes.as_slice().try_into()?);
            println!("  device {}: loss = {shard_value}", shard.device().id());
        }
        let (weights_gradient, samples_gradient) = compiled_gradients
            .executable()
            .execute(&session, inputs.clone())?;
        println!("  weights gradient: {}", weights_gradient.r#type());
        println!("  samples gradient: {}", samples_gradient.r#type());

        // Compare the global values with the host.
        let value = value.copy_to_host()?.elements::<f32>()?;
        let weights_gradient = weights_gradient.copy_to_host()?;
        let samples_gradient = samples_gradient.copy_to_host()?;
        println!("  loss = {value:?}");
        assert_eq!(value, expected_loss.elements::<f32>()?);
        assert_eq!(
            weights_gradient.elements::<f32>()?,
            expected_gradients.0.elements::<f32>()?
        );
        assert_eq!(
            samples_gradient.elements::<f32>()?,
            expected_gradients.1.elements::<f32>()?
        );
    }

    Ok(())
}
// ANCHOR_END: main
