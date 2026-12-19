//! Squares five signal samples in the host interpreter, as the `ryft-kernels` README example does, and compiles the
//! same kernel with Mosaic GPU for NVIDIA compute capability 12.1. Compilation produces a binary MLIR module and needs
//! no GPU. Nothing runs the compiled kernel.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --features mosaic --example kernels_mosaic
//! ```

use std::error::Error;

use ryft::kernels::KernelSchedule;
use ryft::mosaic::kernels::gpu::{Compiler, Options, Target};
use ryft::{Array, Typed, kernel};

/// Squares the samples in tiles of two. The last tile of five samples is padded on load and masked on store.
#[kernel]
fn square_samples(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]], tile = [2], boundary = masked)] squares: &mut Array,
) {
    let [i] = squares.tile_index();
    let tiles = samples.tiles([2]).pad(0.0);
    let tile = tiles.load([i]);
    squares.store(tile * tile);
}

fn main() -> Result<(), Box<dyn Error>> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let squares = square_samples(&samples)?;
    assert_eq!(squares.elements::<f32>()?, vec![4.0, 1.0, 9.0, 16.0, 25.0]);

    // The definition depends only on the input type. Verification checks it before Mosaic GPU compiles it.
    let definition = square_samples::definition(&samples.r#type())?;
    let verified = definition.verify()?;
    let compiler = Compiler;
    let target = Target::new(12, 1)?;
    let compiled = verified.compile(&compiler, &target, &Options::default(), &KernelSchedule::default())?;
    assert!(!compiled.module().is_empty());

    Ok(())
}
