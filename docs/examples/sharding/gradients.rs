// ANCHOR: imports
use ryft::xla::{
    self, ArrayCompilationTracer, CompilationOptions, CompiledFunction, Error,
    PlacementOptions, Session, StagedFunction,
};
use ryft::{
    Array, ArrayType, Dot, DotDimensionNumbers, MeshAxis, MeshAxisType, Mul,
    Placement, ProgramError, Reduce, Sharding, ShardingDimension, Typed,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: loss
/// Computes the sum of the squared predictions `samples · weights`.
fn loss<A: Dot + Mul + Reduce>(
    weights: A,
    samples: A,
) -> Result<A, ProgramError> {
    let predictions = samples.dot(&weights, &DotDimensionNumbers::matmul())?;
    predictions.mul(&predictions)?.sum(&[0])
}
// ANCHOR_END: loss

// ANCHOR: compile_gradient
/// A compiled function of the weights and the samples.
type Compiled = CompiledFunction<(ArrayType, ArrayType), ArrayType>;

/// Compiles `function` for inputs placed like `weights` and `samples`.
fn compile_gradient<F>(
    session: &Session,
    weights: &xla::Array,
    samples: &xla::Array,
    function: F,
) -> Result<Compiled, Error>
where
    F: FnOnce(
        ArrayCompilationTracer,
        ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError>,
{
    let types = (weights.r#type().into_owned(), samples.r#type().into_owned());
    let staged = StagedFunction::stage(
        |_, _, (weights, samples)| Ok(function(weights, samples)?),
        Vec::new(),
        types,
        CompilationOptions::new(weights.mesh().clone()),
    )?;
    session.compile_staged_function(staged)
}

/// Looks for the name `all-reduce` in the optimized program's bytes. This
/// quick check neither parses the program nor counts its collectives.
fn has_all_reduce(function: &Compiled) -> Result<bool, Error> {
    let optimized = function.executable().compiled_program().optimized()?;
    let opcode = b"all-reduce";
    Ok(optimized.bytes().windows(opcode.len()).any(|bytes| bytes == opcode))
}
// ANCHOR_END: compile_gradient

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a mesh with one explicit axis `x` over the four
    // CPU devices.
    let session = Session::new()?;
    let mesh =
        session.mesh([MeshAxis::new("x", 4, MeshAxisType::Explicit)?])?;
    let logical_mesh = mesh.logical_mesh().clone();

    // Split eight samples of two features along `x`, and replicate the
    // weights on every device. The inputs are multiples of 0.5, so the
    // gradients below are computed exactly and can be compared for equality.
    let samples = (0..16).map(|i| (i % 5) as f32 - 2.0).collect();
    let samples = Array::matrix(8, 2, samples)?;
    let weights = Array::vector(vec![0.5f32, 1.0])?;
    let split = vec![
        ShardingDimension::sharded(["x"]),
        ShardingDimension::replicated(),
    ];
    let split = Sharding::new(logical_mesh.clone(), split)?;
    let replicated = Sharding::replicated(logical_mesh, 1);
    let (placed_weights, placed_samples) = session.place(
        (weights.clone(), samples.clone()),
        PlacementOptions::to((
            Placement::new(mesh.clone(), replicated)?,
            Placement::new(mesh, split)?,
        )),
    )?;
    let inputs = (placed_weights.clone(), placed_samples.clone());

    // Compile and run the gradient with respect to the samples, which are
    // partitioned. Each device computes the gradient of its own samples.
    let samples_gradient = compile_gradient(
        &session,
        &placed_weights,
        &placed_samples,
        |weights, samples| {
            let gradient = differentiate_at(samples)
                .with_captures(weights)
                .gradient(|samples, weights| loss(weights, samples))?;
            Ok(gradient)
        },
    )?;
    println!("gradient with respect to the samples:");
    println!("  all-reduce = {}", has_all_reduce(&samples_gradient)?);
    let gradient =
        samples_gradient.executable().execute(&session, inputs.clone())?;
    print_shards(&gradient)?;
    let expected = differentiate_at(samples.clone())
        .with_captures(weights.clone())
        .gradient(|samples, weights| loss(weights, samples))?;
    let gradient = gradient.copy_to_host()?;
    assert_eq!(gradient.elements::<f32>()?, expected.elements::<f32>()?);

    // Compile and run the gradient with respect to the weights, which are
    // replicated. Every device contributes to every element of it.
    let weights_gradient = compile_gradient(
        &session,
        &placed_weights,
        &placed_samples,
        |weights, samples| {
            let gradient = differentiate_at(weights)
                .with_captures(samples)
                .gradient(loss)?;
            Ok(gradient)
        },
    )?;
    println!("gradient with respect to the weights:");
    println!("  all-reduce = {}", has_all_reduce(&weights_gradient)?);
    let gradient = weights_gradient.executable().execute(&session, inputs)?;
    print_shards(&gradient)?;
    let expected =
        differentiate_at(weights).with_captures(samples).gradient(loss)?;
    let gradient = gradient.copy_to_host()?;
    assert_eq!(gradient.elements::<f32>()?, expected.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
