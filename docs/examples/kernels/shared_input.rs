// ANCHOR: imports
use ryft::{Array, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: kernel
#[kernel(grid(i = x.shape()[0], j = w.shape()[0]))]
fn outer_product(
    #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
    #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
    #[output(
        data_type = F32,
        shape = [x.shape()[0], w.shape()[0]],
        block = [1, 1],
        index = [i, j]
    )]
    y: &mut Array,
) {
    y.store((x.load() * w.load()).reshape([1, 1]));
}
// ANCHOR_END: kernel

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Derive the pullback for both inputs. It takes `x`, `w` and one weight
    // for each element of `y`.
    let x = Array::vector(vec![2.0f32, 4.0])?;
    let w = Array::vector(vec![3.0f32, 5.0, 7.0])?;
    let weights =
        Array::matrix(2, 3, vec![1.0f32, 10.0, 100.0, 2.0, 20.0, 200.0])?;
    let definition = outer_product::definition(&x.r#type(), &w.r#type())?;
    let pullback = definition.verify()?.pullback(&[0, 1], &[0])?;

    // Print what the derived kernels store before Ryft adds up the parts.
    for definition in pullback.definitions() {
        for output in definition.operation().parameter_output_types() {
            println!("stores {output}");
        }
    }

    // Run the kernels and the sums on the host.
    let gradients = pullback.interpret(vec![x, w, weights], 6)?;
    println!("x: {}", gradients[0]);
    println!("w: {}", gradients[1]);

    Ok(())
}
// ANCHOR_END: main
