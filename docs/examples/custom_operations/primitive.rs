// ANCHOR: imports
use ryft::{ConstantOperation, Context, EagerContext, TracingContext, Value};
// ANCHOR_END: imports

// ANCHOR: family
/// Operations that the programs of this example can contain.
#[derive(Clone, Debug, ryft::Operation)]
enum ExtendedOperation<V: Value<Type = ArrayType>> {
    Constant(ConstantOperation<V>),
    Hypotenuse(HypotenuseOperation),
}

/// Eager context whose programs can contain `hypotenuse`.
type ExtendedContext = EagerContext<Array, ExtendedOperation<Array>>;

/// Computes `hypotenuse` in the context that `left` belongs to.
fn bind_hypotenuse<V: Value>(left: &V, right: &V) -> Result<V, ProgramError>
where
    V::Domain: Context<Value = V, Operation: From<HypotenuseOperation>>,
{
    let inputs = [left.clone(), right.clone()];
    let mut outputs =
        left.domain().bind(HypotenuseOperation, Vec::new(), &inputs)?;
    Ok(outputs.remove(0))
}
// ANCHOR_END: family

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pair the sides of three triangles. Squaring the last pair of
    // sides overflows `F32` even though their hypotenuse fits.
    let left = Array::vector(vec![3.0f32, 5.0, 1e20])?;
    let right = Array::vector(vec![4.0f32, 12.0, 1e20])?;

    // Infer the output type of two inputs of the same type.
    let input_types = [left.r#type().into_owned(), right.r#type().into_owned()];
    let output_types =
        HypotenuseOperation.infer_output_types(&input_types, &[])?;
    println!("output type = {}", output_types[0]);

    // Reject two inputs whose shapes differ.
    let short = Array::vector(vec![1.0f32, 2.0])?;
    let input_types = [left.r#type().into_owned(), short.r#type().into_owned()];
    let error =
        HypotenuseOperation.infer_output_types(&input_types, &[]).unwrap_err();
    println!("error: {error}");

    // Run the operation eagerly in a context whose family contains it.
    let context = ExtendedContext::new();
    let inputs = [left.clone(), right.clone()];
    let outputs = context.bind(HypotenuseOperation, Vec::new(), &inputs)?;
    println!("eager = {:?}", outputs[0].elements::<f32>()?);

    // Trace the length of a vector with three components, which uses the
    // operation twice, and run the program.
    let depth = Array::vector(vec![12.0f32, 84.0, 0.0])?;
    let (_, program) =
        TracingContext::<Array, ExtendedOperation<Array>>::trace(
            |(left, right, depth)| {
                bind_hypotenuse(&bind_hypotenuse(&left, &right)?, &depth)
            },
            (
                left.r#type().into_owned(),
                right.r#type().into_owned(),
                depth.r#type().into_owned(),
            ),
        )?;
    println!("{program}");
    let output = program.interpret((left, right, depth))?;
    println!("interpreted = {:?}", output.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
