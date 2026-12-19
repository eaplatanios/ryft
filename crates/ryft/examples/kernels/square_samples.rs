//! Squares five signal samples in tiles of two, as the `ryft-kernels` README example does, and then reuses the same
//! kernel on the host in three ways: through its prepared call, through a specialization that accepts new samples
//! and through a contract that checks the kernel and its outputs. Every step runs in the host interpreter.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_square_samples
//! ```

use std::error::Error;

use ryft::kernels::{KernelEnvironment, KernelNumerics};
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

    // `prepare` builds the same definition as the ordinary call and returns its inputs with an output checker. Here
    // the interpreter examines all three grid points.
    let (definition, input, finish) = square_samples::prepare(&samples)?;
    let checked = finish(definition.interpret(vec![input], 3)?)?;
    assert_eq!(checked, squares);

    // A specialization traces the definition once. Its binder accepts any five samples with the same type.
    let (definition, binder) = square_samples::specialize(&samples.r#type())?;
    let next = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0, 5.0])?;
    let (input, finish) = binder.bind(&next)?;
    let result = finish(definition.interpret(vec![input], 3)?)?;
    assert_eq!(result.elements::<f32>()?, vec![1.0, 4.0, 9.0, 16.0, 25.0]);

    // The contract checks the kernel's placed signature and compares its outputs with an ordinary Rust calculation.
    let contract = binder.contract("square", 1, KernelEnvironment::Interpreter, KernelNumerics::Exact)?;
    let reference = Array::vector(next.elements::<f32>()?.into_iter().map(|x| x * x).collect())?;
    contract.validate_kernel(&definition.verify()?)?;
    contract.validate_outputs(&[reference], &[result])?;

    Ok(())
}
