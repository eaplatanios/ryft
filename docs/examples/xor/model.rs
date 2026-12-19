// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized,
    ProgramError, ReductionKind, differentiate_at,
};
use ryft_optimizers::{Adam, Optimizer, UpdateArguments, apply_updates};
// ANCHOR_END: imports

// ANCHOR: model
#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

#[derive(Clone, Parameterized)]
struct Mlp<P: Parameter> {
    hidden: Linear<P>,
    output: Linear<P>,
}

// ANCHOR: forward
impl<A: ArrayOperations> Linear<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        Ok(inputs.dot(&self.weights, &DotDimensionNumbers::matmul())?
            + self.bias.clone())
    }
}

impl<A: ArrayOperations> Mlp<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        self.output.forward(&self.hidden.forward(inputs)?.tanh()?)
    }
}
// ANCHOR_END: forward

/// Mean squared error of the model predictions.
fn loss<A: ArrayOperations>(
    model: &Mlp<A>,
    inputs: &A,
    targets: &A,
) -> Result<A, ProgramError> {
    // Subtract the targets from the predictions, square the differences
    // and average them over all examples.
    let errors = model.forward(inputs)? - targets.clone();
    (errors.clone() * errors).reduce(&[0, 1], ReductionKind::Mean)
}

/// An initial model, and the four examples of the XOR problem with their
/// targets.
fn xor_problem() -> Result<(Mlp<Array>, Array, Array), ProgramError> {
    // Create the data. Each row of `inputs` is one example, and the same
    // row of `targets` holds the value the model should predict for it.
    let inputs = Array::matrix(
        4,
        2,
        vec![-1.0f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0],
    )?;
    let targets = Array::matrix(4, 1, vec![-1.0f32, 1.0, 1.0, -1.0])?;

    // Create a model with fixed initial weights, so that every run prints
    // the same numbers.
    let model = Mlp {
        hidden: Linear {
            weights: Array::matrix(
                2,
                4,
                vec![0.5f32, -0.4, 0.3, 0.2, -0.3, 0.6, 0.2, -0.5],
            )?,
            bias: Array::vector(vec![0.0f32; 4])?,
        },
        output: Linear {
            weights: Array::matrix(4, 1, vec![0.4f32, -0.5, 0.3, 0.2])?,
            bias: Array::vector(vec![0.0f32])?,
        },
    };

    Ok((model, inputs, targets))
}
// ANCHOR_END: model
