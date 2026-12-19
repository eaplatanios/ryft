// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, ArrayOperations, Context, DifferentiableOperation,
    DifferentiationError, Domain, DotDimensionNumbers, LinearizationTracer,
    OneOperation, OperationProvider, Parameter, Parameterized, Parameterwise,
    PartialEvaluationContext, ProgramError, ProjectedContext, ReductionKind,
    ReferenceFreezeOperation, ReferenceMemberType, ReferenceNewOperation,
    ReverseModeDifferentiate, Zero, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build the XOR model, data and learning rate before placing them.
    let (model, inputs, targets) = xor_problem()?;
    let learning_rate = Array::scalar(0.1f32)?;

    // Create a session, which connects this program to the devices that XLA
    // can run on, and copy the model and the data to a device.
    let session = Session::new()?;
    let (mut model, inputs, targets, learning_rate) = session.place(
        (model, inputs, targets, learning_rate),
        PlacementOptions::default(),
    )?;

    // Run the generic forward pass on XLA arrays.
    let predictions = model.forward(&inputs)?.copy_to_host()?;
    let predictions = predictions.elements::<f32>()?;
    println!("initial predictions = {predictions:.3?}");

    // Train in the session, viewed as a context over arrays.
    let context = ProjectedContext::new(session.clone());
    for step in 0..300 {
        let (loss, next) =
            train_step(&context, model, &inputs, &targets, &learning_rate)?;
        model = next;
        if step % 100 == 0 {
            let loss = loss.copy_to_host()?.elements::<f32>()?[0];
            println!("step {step:>3}: loss = {loss:.4}");
        }
    }

    // Check all four predictions against the XOR targets.
    let predictions = model.forward(&inputs)?.copy_to_host()?;
    let predictions = predictions.elements::<f32>()?;
    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), 4);
    for (prediction, target) in
        predictions.iter().zip([-1.0f32, 1.0, 1.0, -1.0])
    {
        assert!((prediction - target).abs() < 0.1);
    }

    Ok(())
}
// ANCHOR_END: main
