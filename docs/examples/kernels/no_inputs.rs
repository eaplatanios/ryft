// ANCHOR: imports
use ryft::kernels::KernelCallContext;
use ryft::xla::{ArrayTracer, trace_with_context};
use ryft::{Array, kernel};
// ANCHOR_END: imports

// ANCHOR: kernel
/// Writes five equal weights that sum to one.
#[kernel]
fn mean_weights(#[output(data_type = F32, shape = [5])] weights: &mut Array) {
    weights.store(full::<f32>([5], 0.2));
}
// ANCHOR_END: kernel

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Call the kernel on the host. No input fixes the array type, so name it.
    let weights = mean_weights::<Array>()?;
    println!("host = {:?}", weights.elements::<f32>()?);

    // Call the kernel in a trace through the generated function.
    match trace_with_context(|_, ()| mean_weights::<ArrayTracer>(), ()) {
        Ok(_) => return Err("expected a missing context".into()),
        Err(error) => println!("{error}"),
    }

    // Call the kernel through the context of the trace.
    let definition = mean_weights::definition()?;
    let program = trace_with_context(
        |context, ()| context.call_projected_kernel(&definition, &[]),
        (),
    )?;
    println!("{program}");

    Ok(())
}
// ANCHOR_END: main
