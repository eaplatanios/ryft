// ANCHOR: imports
use ryft::optimizers::{Adam, AdamState, Optimizable, Optimizer};
use ryft::xla::{
    ArrayCompilationTracer, CompilationOptions, PlacementOptions, Session, jit,
};
use ryft::{
    Array, ArrayOperations, ArrayType, DotDimensionNumbers, Parameter,
    Parameterized, ProgramError, ReductionKind, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: model
/// A linear layer whose parameter structure is part of the dispatch key.
#[derive(Clone, PartialEq, Eq, Hash, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

/// A two-layer network with a `tanh` activation between layers.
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
// ANCHOR_END: functions

// ANCHOR: main
/// The Adam state of a model whose leaves have type `P`.
type State<P> = AdamState<P, Mlp<P>>;

/// The model, the Adam state, the inputs and the targets of one step.
type StepInputs<P> = (Mlp<P>, State<P>, P, P);

/// The next model, the next Adam state and the loss of one step.
type StepOutputs<P> = (Mlp<P>, State<P>, P);

/// Performs one training step on the tracers of a compiled function.
fn train_step(
    optimizer: &Adam<f64>,
    (model, state, inputs, targets): StepInputs<ArrayCompilationTracer>,
) -> Result<StepOutputs<ArrayCompilationTracer>, ProgramError> {
    // Differentiate the loss with respect to the model. The mini-batch
    // is captured data and receives no gradients.
    let (loss, gradients) = differentiate_at(model.clone())
        .with_captures((inputs, targets))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;

    // Apply Adam's update and return the running statistics for reuse.
    let (update, state) = optimizer.update(&model, gradients, state)?;
    let model = model.apply_update(update)?;

    Ok((model, state, loss))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start with the same model, inputs and targets as the eager XOR loop.
    let (model, inputs, targets) = xor_problem()?;

    // Create a session and copy the model and the data to a device.
    let session = Session::new()?;
    let (mut model, inputs, targets) =
        session.place((model, inputs, targets), PlacementOptions::default())?;

    // Create the optimizer and its initial state for this model.
    let optimizer = Adam::new(0.05);
    let mut state = optimizer.initialize(&model)?;

    // Create a dispatcher for the whole step on one device. Donating the
    // model and state lets XLA reuse their buffers for the next step.
    let mesh = session.mesh([])?;
    let options = CompilationOptions::new(mesh.clone()).with_donation_flags((
        vec![true; model.parameter_count()],
        vec![true; state.parameter_count()],
        false,
        false,
    ));
    let step = jit::<_, StepInputs<ArrayType>, StepOutputs<ArrayType>, _>(
        |(), inputs| Ok(train_step(&optimizer, inputs)?),
        &session,
        options,
    );

    for index in 0..200 {
        // Run one step. The first call traces it and asks the session for
        // an executable. Later calls reuse the same specialization.
        let arguments = (model, state, inputs.clone(), targets.clone());
        let (next_model, next_state, loss) = step.execute((), arguments)?;
        model = next_model;
        state = next_state;

        // Copy only the loss to the host every 50 steps. The next step
        // uses the updated model and Adam state on the device.
        if index % 50 == 0 {
            println!(
                "step {:>3}: loss = {:.4}",
                index,
                loss.copy_to_host()?.elements::<f32>()?[0],
            );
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

    // Check that only the first call needed a new specialization.
    let statistics = step.statistics();
    println!(
        "dispatch misses = {}, hits = {}",
        statistics.dispatch_misses, statistics.dispatch_hits,
    );
    assert_eq!(
        (statistics.dispatch_misses, statistics.dispatch_hits),
        (1, 199),
    );

    Ok(())
}
// ANCHOR_END: main
