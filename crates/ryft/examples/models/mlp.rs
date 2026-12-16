//! Trains a multilayer perceptron to learn XOR using reverse mode automatic differentiation.
//!
//! The model, its loss, and its training loop are written once over [`ArrayOperations`], which both homogeneous array
//! values and array IR values implement. The default runner uses the transparent `ryft-core` reference array backend,
//! and the `core-ir` runner trains the same model over array IR values with reference array members.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example models_mlp
//! cargo run -p ryft --no-default-features --example models_mlp -- core-ir
//! ```
//!
//! Enabling `xla` adds XLA runners over XLA arrays (`xla`) and over array IR values with XLA array members (`xla-ir`).
//!
//! ```sh
//! cargo run -p ryft --features xla --example models_mlp -- xla
//! cargo run -p ryft --features xla --example models_mlp -- xla-ir
//! ```
//!
//! If the crate is built with `cuda-12` or `cuda-13`, the XLA runner tries the corresponding CUDA PJRT plugin before
//! falling back to the built-in XLA CPU plugin.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --features cuda-13 --example models_mlp -- xla
//! ```
//!
//! Replace `cuda-13` with `cuda-12` to use the CUDA 12 plugin. The `parity` mode checks that each array IR runner
//! matches its homogeneous counterpart on the same backend, comparing each step's loss and the final predictions.
//!
//! ```sh
//! cargo run -p ryft --features xla --example models_mlp -- parity
//! ```

use std::error::Error;

use ryft::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayOperations, Context, DifferentiableOperation, Domain,
    DotDimensionNumbers, EagerContext, LinearizationTracer, OneOperation, OperationProvider, Parameter, Parameterized,
    Parameterwise, PartialEvaluationContext, ProgramError, ReductionKind, ReferenceFreezeOperation,
    ReferenceMemberType, ReferenceNewOperation, ReverseModeDifferentiate, Value, Zero, differentiate_at,
};

/// A linear layer with a weight matrix and an optional bias vector.
#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: Option<P>,
}

impl<P: Parameter> Linear<P> {
    /// Projects each row of the batch into the layer's output space.
    fn forward(&self, inputs: &P) -> Result<P, ProgramError>
    where
        P: ArrayOperations,
    {
        // The first layer maps four rows of two XOR inputs to four rows of four hidden features. The bias
        // has one entry per feature, so Ryft broadcasts it over the four rows.
        let outputs = inputs.dot(&self.weights, &DotDimensionNumbers::matmul())?;
        Ok(match &self.bias {
            Some(bias) => outputs + bias.clone(),
            None => outputs,
        })
    }
}

/// A sequence of linear layers with a nonlinear activation between consecutive layers.
#[derive(Clone, Parameterized)]
struct Mlp<P: Parameter> {
    layers: Vec<Linear<P>>,
}

impl<P: Parameter> Mlp<P> {
    /// Applies each hidden layer followed by a hyperbolic tangent, then applies the final linear output layer.
    fn forward(&self, inputs: &P) -> Result<P, ProgramError>
    where
        P: ArrayOperations,
    {
        let (output_layer, hidden_layers) = self.layers.split_last().ok_or_else(|| ProgramError::InvalidArgument {
            message: "an MLP must contain at least one layer".to_string(),
        })?;
        let hidden = hidden_layers
            .iter()
            .try_fold(inputs.clone(), |activations, layer| layer.forward(&activations)?.tanh())?;
        output_layer.forward(&hidden)
    }
}

/// Number of full-batch gradient-descent steps.
const STEP_COUNT: usize = 300;

/// Result type used by backend adapters in this example.
type ExampleResult<T> = Result<T, Box<dyn Error>>;

/// Computes the mean squared error of the MLP predictions.
fn loss<A: ArrayOperations>(model: &Mlp<A>, inputs: &A, targets: &A, mean_scale: &A) -> Result<A, ProgramError> {
    // Reverse mode starts from a scalar loss. Sum over the batch and output axes of the [4, 1] residuals
    // after squaring them, then multiply by 1/4 to give each XOR example equal weight.
    let residuals = model.forward(inputs)? - targets.clone();
    Ok((residuals.clone() * residuals).reduce(&[0, 1], ReductionKind::Sum)? * mean_scale.clone())
}

/// Applies one gradient-descent update to all trainable arrays.
fn gradient_descent_step<A: ArrayOperations>(
    model: impl Into<Parameterwise<A, Mlp<A>>>,
    gradients: impl Into<Parameterwise<A, Mlp<A>>>,
    learning_rate: &A,
) -> Mlp<A> {
    // Deriving `Parameterized` on both structs gives the gradients the same nested structure as the model.
    // `Parameterwise` applies this update to each weight matrix and each bias that is present.
    (model.into() - gradients.into() * learning_rate.clone()).into_inner()
}

/// Execution context in which [`train`] computes the loss value and the gradient of an MLP over `A`. Like
/// [`ReverseModeDifferentiate`], it states its partial-evaluation bound as a `where` clause, which is not implied for
/// users, so generic code bounded by this trait restates it.
trait TrainingDomain<A: Value>:
    ReverseModeDifferentiate<
        Operation: OperationProvider<
            Self::Type,
            ReferenceNewOperation<<Self::Type as ReferenceMemberType>::Referent, Self::Type>,
            Operation = Self::Operation,
        > + OperationProvider<
            Self::Type,
            ReferenceFreezeOperation<<Self::Type as ReferenceMemberType>::Referent, Self::Type>,
            Operation = Self::Operation,
        > + OperationProvider<Self::Type, OneOperation<Self::Type>, Operation = Self::Operation>,
    > + Zero<A>
where
    <PartialEvaluationContext<Self> as Domain>::Operation: DifferentiableOperation<PartialEvaluationContext<Self>>,
{
}

impl<A: Value, C> TrainingDomain<A> for C
where
    C: ReverseModeDifferentiate<
            Operation: OperationProvider<
                C::Type,
                ReferenceNewOperation<<C::Type as ReferenceMemberType>::Referent, C::Type>,
                Operation = C::Operation,
            > + OperationProvider<
                C::Type,
                ReferenceFreezeOperation<<C::Type as ReferenceMemberType>::Referent, C::Type>,
                Operation = C::Operation,
            > + OperationProvider<C::Type, OneOperation<C::Type>, Operation = C::Operation>,
        > + Zero<A>,
    <PartialEvaluationContext<C> as Domain>::Operation: DifferentiableOperation<PartialEvaluationContext<C>>,
{
}

/// Losses and predictions that the `parity` mode compares across runners.
struct Training {
    /// Loss of the model before each gradient-descent step.
    losses: Vec<f64>,

    /// Predictions of the trained model for every training example.
    predictions: Vec<f64>,
}

/// Trains an MLP in `context` using a backend adapter only for host value materialization, and checks that every loss
/// and prediction is finite and that the final loss is below `1e-3` and below 10% of the initial loss. The context is
/// explicit because array IR values whose array members need session state (e.g., XLA arrays) cannot recover a
/// session-backed execution domain from every leaf (e.g., from a first-class dimension), and so free transforms do not
/// serve them.
fn train<A, C, ReadValues>(
    backend: &str,
    context: &C,
    mut model: Mlp<A>,
    inputs: A,
    targets: A,
    learning_rate: A,
    mean_scale: A,
    mut read_values: ReadValues,
) -> ExampleResult<Training>
where
    A: ArrayOperations<Type = C::Type>,
    C: Context<Value = A> + TrainingDomain<A>,
    LinearizationTracer<C>: ArrayOperations,
    <PartialEvaluationContext<C> as Domain>::Operation: DifferentiableOperation<PartialEvaluationContext<C>>,
    ReadValues: FnMut(&A) -> ExampleResult<Vec<f64>>,
{
    let mut losses = Vec::with_capacity(STEP_COUNT);
    for step in 0..STEP_COUNT {
        // Only the model is active. Captures supply the other runtime inputs to the loss without asking Ryft
        // for their gradients. The same call gives us the loss at the current weights and its gradient.
        let (step_loss, gradients) = differentiate_at(model.clone())
            .in_context(context)
            .with_captures((inputs.clone(), targets.clone(), mean_scale.clone()))
            .value_and_gradient(|model, (inputs, targets, mean_scale)| loss(&model, &inputs, &targets, &mean_scale))?;

        let &[step_loss] = read_values(&step_loss)?.as_slice() else {
            return Err(format!("expected a scalar loss from `{backend}`").into());
        };
        if step % 50 == 0 || step + 1 == STEP_COUNT {
            println!("{backend} step {step:>3}: loss = {step_loss:.6}");
        }
        losses.push(step_loss);

        // Each loss above describes the model before the update. The final predictions use the updated weights.
        model = gradient_descent_step(model, gradients, &learning_rate);
    }

    let predictions = read_values(&model.forward(&inputs)?)?;
    let (initial_loss, final_loss) = (losses[0], losses[STEP_COUNT - 1]);
    if !losses.iter().chain(&predictions).all(|value| value.is_finite())
        || final_loss >= 1e-3
        || final_loss >= initial_loss * 0.1
    {
        return Err(
            format!("{backend} training did not converge: loss changed from {initial_loss} to {final_loss}").into()
        );
    }
    println!("{backend} predictions: {predictions:?}");
    Ok(Training { losses, predictions })
}

/// Checks that an array IR runner matches its homogeneous counterpart at every step and on every prediction, using
/// `|a - b| <= atol + rtol * max(|a|, |b|)` with `atol = 1e-6` and `rtol = 1e-5` for losses and `atol = 1e-4` and
/// `rtol = 1e-4` for predictions.
fn check_parity(
    array_ir_backend: &str,
    array_ir: &Training,
    homogeneous_backend: &str,
    homogeneous: &Training,
) -> ExampleResult<()> {
    let pairs = [
        ("loss", &array_ir.losses, &homogeneous.losses, 1e-6, 1e-5),
        ("prediction", &array_ir.predictions, &homogeneous.predictions, 1e-4, 1e-4),
    ];
    for (kind, array_ir_values, homogeneous_values, absolute_tolerance, relative_tolerance) in pairs {
        if array_ir_values.len() != homogeneous_values.len() {
            return Err(format!("`{array_ir_backend}` and `{homogeneous_backend}` have different {kind} counts").into());
        }
        for (index, (&left, &right)) in array_ir_values.iter().zip(homogeneous_values).enumerate() {
            if (left - right).abs() > absolute_tolerance + relative_tolerance * left.abs().max(right.abs()) {
                return Err(format!(
                    "{kind} {index} of `{array_ir_backend}` ({left}) differs from `{homogeneous_backend}` ({right})"
                )
                .into());
            }
        }
    }
    println!("`{array_ir_backend}` matches `{homogeneous_backend}`");
    Ok(())
}

/// Builds the same model and dataset for each runner. `lift` converts a host array into the value type that
/// `context` operates on, and `read_values` brings the losses and predictions back to the host.
fn run<A, C, ReadValues>(
    backend: &str,
    context: &C,
    lift: impl Fn(Array) -> ExampleResult<A>,
    read_values: ReadValues,
) -> ExampleResult<Training>
where
    A: ArrayOperations<Type = C::Type>,
    C: Context<Value = A> + TrainingDomain<A>,
    LinearizationTracer<C>: ArrayOperations,
    <PartialEvaluationContext<C> as Domain>::Operation: DifferentiableOperation<PartialEvaluationContext<C>>,
    ReadValues: FnMut(&A) -> ExampleResult<Vec<f64>>,
{
    // Fix the initial weights so that each runner starts from the same point. The hidden layer expands
    // each pair of inputs to four features and the output layer combines them into one prediction.
    let model = Mlp {
        layers: vec![
            Linear {
                weights: Array::matrix(2, 4, vec![0.5f32, -0.4, 0.3, 0.2, -0.3, 0.6, 0.2, -0.5])?,
                bias: Some(Array::vector(vec![0.1f32, -0.1, 0.05, 0.0])?),
            },
            Linear {
                weights: Array::matrix(4, 1, vec![0.4f32, -0.5, 0.3, 0.2])?,
                bias: Some(Array::vector(vec![0.0f32])?),
            },
        ],
    };

    // The derived traversal visits each weight matrix and bias while preserving the layer structure. Encode
    // false as −1 and true as 1, so XOR is positive exactly when the signs of the two inputs differ.
    let model = model.try_map_parameters(&lift)?;
    let inputs = lift(Array::matrix(4, 2, vec![-1.0f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])?)?;
    let targets = lift(Array::matrix(4, 1, vec![-1.0f32, 1.0, 1.0, -1.0])?)?;
    let learning_rate = lift(Array::scalar(0.1f32)?)?;
    let mean_scale = lift(Array::scalar(0.25f32)?)?;

    train(backend, context, model, inputs, targets, learning_rate, mean_scale, read_values)
}

/// Runs MLP training with the `ryft-core` reference CPU array backend over homogeneous arrays.
fn run_core_arrays() -> ExampleResult<Training> {
    run("core", &EagerContext::<Array, ArrayOperation<Array>>::new(), Ok, |array| Ok(array.to_f64s()))
}

/// Runs MLP training with the `ryft-core` reference CPU array backend over array IR values.
fn run_core_ir() -> ExampleResult<Training> {
    let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
    run(
        "core-ir",
        &context,
        |array| Ok(ArrayIrValue::Array(array)),
        |value| match value {
            ArrayIrValue::Array(array) => Ok(array.to_f64s()),
            _ => Err("core-ir result is not an array".into()),
        },
    )
}

/// Runs the same training loop on XLA arrays or on array IR values that contain XLA arrays.
#[cfg(feature = "xla")]
fn run_xla(array_ir: bool) -> ExampleResult<Training> {
    use ryft::ProjectedContext;
    use ryft::xla::{PlacementOptions, Session, Value as XlaValue};

    let session = Session::new()?;
    println!("XLA platform: {}", session.target()?.platform_name());

    // `place` transfers each host array to the session's default device. The training loop reads back only
    // scalar losses and the final predictions.
    let upload = |array: Array| Ok(session.place(array, PlacementOptions::default())?);

    // The session works with array IR values, which can also represent dimensions and references. Projecting
    // the session onto arrays lets the same training loop work directly with XLA arrays.
    if array_ir {
        run(
            "xla-ir",
            &session,
            |array| upload(array).map(XlaValue::Array),
            |value| match value {
                XlaValue::Array(array) => Ok(array.copy_to_host()?.to_f64s()),
                _ => Err("xla-ir result is not an array".into()),
            },
        )
    } else {
        run("xla", &ProjectedContext::new(session.clone()), upload, |array| Ok(array.copy_to_host()?.to_f64s()))
    }
}

/// Selects and runs the requested backend, or every available backend for `parity`.
fn main() -> ExampleResult<()> {
    let mut arguments = std::env::args().skip(1);
    let backend = arguments.next();
    if let Some(extra) = arguments.next() {
        return Err(format!("unexpected argument `{extra}`").into());
    }

    match backend.as_deref().unwrap_or("core") {
        "core" => run_core_arrays().map(|_| ()),
        "core-ir" => run_core_ir().map(|_| ()),
        #[cfg(feature = "xla")]
        "xla" => run_xla(false).map(|_| ()),
        #[cfg(feature = "xla")]
        "xla-ir" => run_xla(true).map(|_| ()),
        #[cfg(not(feature = "xla"))]
        "xla" | "xla-ir" => Err("the XLA backends require building this example with the `xla` feature".into()),
        "parity" => {
            let core = run_core_arrays()?;
            let core_ir = run_core_ir()?;
            check_parity("core-ir", &core_ir, "core", &core)?;
            #[cfg(feature = "xla")]
            {
                let xla = run_xla(false)?;
                let xla_ir = run_xla(true)?;
                check_parity("xla-ir", &xla_ir, "xla", &xla)?;
            }
            Ok(())
        }
        backend => {
            Err(format!("unknown backend `{backend}`, expected `core`, `core-ir`, `xla`, `xla-ir`, or `parity`").into())
        }
    }
}
