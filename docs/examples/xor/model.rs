// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized,
    ProgramError, ReductionKind, differentiate_at,
};
use ryft_optimizers::{Adam, Optimizable, Optimizer, UpdateArguments};
// ANCHOR_END: imports

// ANCHOR: model
/// A layer with one weight for each input and output pair and one bias
/// per output. Ryft visits both arrays when differentiating the model.
#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

/// Two layers whose four arrays are the leaves of the model.
#[derive(Clone, Parameterized)]
struct Mlp<P: Parameter> {
    hidden: Linear<P>,
    output: Linear<P>,
}

// ANCHOR: forward
impl<A: ArrayOperations> Linear<A> {
    /// Multiplies each row by the weights and adds the same bias to each row.
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        Ok(inputs.dot(&self.weights, &DotDimensionNumbers::matmul())?
            + self.bias.clone())
    }
}

impl<A: ArrayOperations> Mlp<A> {
    /// Applies `tanh` between the two layers so the model can learn XOR.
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

    // Fix the initial weights to compare runs from the same starting point.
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
