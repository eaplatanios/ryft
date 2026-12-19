// ANCHOR: imports
use ryft::ArrayType;
use ryft::xla::{
    ArrayCompilationTracer, CompilationOptions, PlacementOptions, Session, jit,
};
// ANCHOR_END: imports

// ANCHOR: model
#[derive(Clone, PartialEq, Eq, Hash, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

#[derive(Clone, PartialEq, Eq, Hash, Parameterized)]
struct Mlp<P: Parameter> {
    hidden: Linear<P>,
    output: Linear<P>,
}
// ANCHOR_END: model

// ANCHOR: functions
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
// ANCHOR_END: functions

// ANCHOR: main
/// The model, the inputs, the targets and the learning rate of one step.
type StepInputs<P> = (Mlp<P>, P, P, P);

/// The next model and the loss before the update.
type StepOutputs<P> = (Mlp<P>, P);

/// Performs one training step on the tracers of a compiled function.
fn train_step(
    (model, inputs, targets, learning_rate): StepInputs<ArrayCompilationTracer>,
) -> Result<StepOutputs<ArrayCompilationTracer>, ProgramError> {
    // Compute the loss function and its gradients.
    let (loss, gradients) = differentiate_at(model.clone())
        .with_captures((inputs, targets))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;

    // Move each parameter against its gradient.
    let next = Parameterwise::from(model)
        - Parameterwise::from(gradients) * learning_rate;

    Ok((next.into_inner(), loss))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, inputs, targets) = xor_problem()?;
    let learning_rate = Array::scalar(0.2f32)?;

    // Create a session and copy the model and the data to a device.
    let session = Session::new()?;
    let (mut model, inputs, targets, learning_rate) = session.place(
        (model, inputs, targets, learning_rate),
        PlacementOptions::default(),
    )?;

    // Compile the whole step for one device. Donating the model lets XLA
    // reuse its buffers for the next model.
    let mesh = session.mesh([])?;
    let options = CompilationOptions::new(mesh.clone()).with_donation_flags((
        vec![true; model.parameter_count()],
        false,
        false,
        false,
    ));
    let step = jit::<_, StepInputs<ArrayType>, StepOutputs<ArrayType>, _>(
        |(), inputs| Ok(train_step(inputs)?),
        &session,
        options,
    );

    for index in 0..200 {
        // Pass the model by value and keep the data for the next step.
        let arguments =
            (model, inputs.clone(), targets.clone(), learning_rate.clone());
        let (next, loss) = step.execute((), arguments)?;
        model = next;

        // Copy the loss to the host only when we want to print it.
        if index % 50 == 0 {
            let loss = loss.copy_to_host()?.elements::<f32>()?[0];
            println!("step {index:>3}: loss = {loss:.4}");
        }
    }

    // Compile the forward pass for the same device, run it to get the
    // predictions and copy them to the host.
    let predict = jit::<_, (Mlp<ArrayType>, ArrayType), ArrayType, _>(
        |(), (model, inputs)| Ok(model.forward(&inputs)?),
        &session,
        CompilationOptions::new(mesh),
    );
    let predictions = predict.execute((), (model, inputs))?;
    let predictions = predictions.copy_to_host()?.elements::<f32>()?;

    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), 4);
    for (prediction, target) in
        predictions.iter().zip([-1.0f32, 1.0, 1.0, -1.0])
    {
        assert!((prediction - target).abs() < 0.01);
    }

    // Check that the dispatcher compiled the step once and reused it.
    let statistics = step.statistics();
    println!(
        "compiled {} time, reused {} times",
        statistics.dispatch_misses, statistics.dispatch_hits,
    );
    assert_eq!(
        (statistics.dispatch_misses, statistics.dispatch_hits),
        (1, 199),
    );

    Ok(())
}
// ANCHOR_END: main
