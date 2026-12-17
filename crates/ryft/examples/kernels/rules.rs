//! Defines a forward mode derivative for a kernel that squares a scalar. The host interpreter checks the value,
//! and the printed XLA trace shows how Ryft computes the derivative. Both steps work without a GPU.
//!
//! ```sh
//! cargo run -p ryft --example kernels_rules
//! ```

use std::error::Error;
use std::ops::{Add, Mul};

use ryft::xla::{ArrayTracer, trace_with_context};
use ryft::{Array, ArrayType, DataType, composite, kernel};

/// Squares one scalar.
#[kernel]
fn square(
    #[input(data_type = F32, rank = 0)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    output.store(input.load() * input.load());
}

/// Returns the primal value `x²` and its Jacobian-vector product `2x · dx`. The same operations work on eager arrays
/// and on the tracers that Ryft supplies while transforming the program.
fn square_jvp<A: Clone + Add<Output = A> + Mul<Output = A>>(x: A, dx: A) -> (A, A) {
    (x.clone() * x.clone(), (x.clone() + x) * dx)
}

/// Checks the rule at `x = 3` with `dx = 2`, then stages it for any scalar.
fn main() -> Result<(), Box<dyn Error>> {
    // The tangent is the slope at x multiplied by the input direction. At x = 3 the slope is 6, so the direction
    // dx = 2 gives a tangent of 12 even though the primal value is 9.
    let x = Array::scalar(3.0f32)?;
    let (value, tangent) = square_jvp(x.clone(), Array::scalar(2.0f32)?);
    assert_eq!(value, square(&x)?);
    assert_eq!(tangent, Array::scalar(12.0f32)?);
    println!("For x = 3 and dx = 2, the value is {value} and the tangent is {tangent}.");

    // A composite gives Ryft a single call to differentiate. Its JVP rule expresses the derivative in ordinary
    // array operations, so the transform can use it without differentiating the kernel's loads and stores.
    let function = composite(|x: ArrayTracer| square(&x)).with_jvp(|x, dx| Ok(square_jvp(x, dx)));

    // Tracing needs only the input type. Look for two inputs in the transformed program, one for x and one for dx.
    let program = trace_with_context(|_, x| function.call(x), ArrayType::scalar(DataType::F32))?;
    println!("{}", program.into_flat_program().jvp()?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_square_jvp() {
        for (x, dx, y, dy) in [(3.0f32, 2.0f32, 9.0f32, 12.0f32), (-2.0, 4.0, 4.0, -16.0), (0.0, 1.0, 0.0, 0.0)] {
            let x = Array::scalar(x).unwrap();
            let (primal, tangent) = square_jvp(x.clone(), Array::scalar(dx).unwrap());
            assert_eq!(square(&x), Ok(primal.clone()));
            assert_eq!(primal, Array::scalar(y).unwrap());
            assert_eq!(tangent, Array::scalar(dy).unwrap());
        }
    }
}
