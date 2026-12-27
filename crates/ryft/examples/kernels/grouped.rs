//! Trace a grouped expert projection and its gradients on the host.
//!
//! The projector selects the Mosaic GPU kernels for 64 or 128 input channels, 128 output channels and 128 or 256 tokens
//! on unsharded device arrays with default layouts. Other shapes or layouts keep the portable projection. Differentiate
//! in the enclosing XLA context so the reverse rule can decode the saved inputs.
//!
//! To run on a B200, bind the Mosaic GPU compiler with `GpuOperation` extensions and `Mma::Tmem`. Set the shared memory
//! limit to the device's opt-in capacity. Use `options.with_launch(Launch::new(192)?)` to reproduce the benchmark
//! launch. A verification budget of 2,048 grid points covers all four launches. Tracing alone requires no GPU.
//!
//! ```sh
//! cargo run -p ryft --features models,mosaic --example kernels_grouped
//! ```

use std::error::Error;

use ryft::models::{ExpertProjector, MosaicNvfp4ExpertKernel, Nvfp4ExpertProjector};
use ryft::xla::{Session, trace_with_context};
use ryft::{ArrayType, DataType, ProjectedContext, differentiate_in_parent_at};

fn main() -> Result<(), Box<dyn Error>> {
    // Project 32 columns per block and pack the weights of each expert across multiple blocks.
    let projector = Nvfp4ExpertProjector::<ProjectedContext<Session, ArrayType>>::new(1, DataType::F32)?
        .with_grouped_kernel(MosaicNvfp4ExpertKernel::<32>::new(true));
    let input = ArrayType::new_static(DataType::F32, [128, 16, 128]);
    let weights = ArrayType::new_static(DataType::F32, [16, 128, 128]);

    let program = trace_with_context(
        |_, (input, weights, seed)| {
            let (output, pullback) = differentiate_in_parent_at((input, weights))
                .vjp(|(input, weights)| projector.project_grouped(0, &input, &weights))?;
            Ok((output, pullback.apply_materialized(seed)?))
        },
        (input.clone(), weights, input),
    )?;

    // Look for the two packers, one product and one decoder followed by two batched gradient products.
    println!("{}", program.into_flat_program());
    Ok(())
}
