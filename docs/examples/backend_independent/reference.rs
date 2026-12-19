// ANCHOR: imports
use ryft::{
    Array, ArrayOperation, ArrayOperations, Context, DifferentiableOperation,
    DifferentiationError, Domain, DotDimensionNumbers, EagerContext,
    LinearizationTracer, OneOperation, OperationProvider, Parameter,
    Parameterized, Parameterwise, PartialEvaluationContext, ProgramError,
    ReductionKind, ReferenceFreezeOperation, ReferenceMemberType,
    ReferenceNewOperation, ReverseModeDifferentiate, Zero, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build the XOR model, data and scalar learning rate on the host.
    let (mut model, inputs, targets) = xor_problem()?;
    let learning_rate = Array::scalar(0.1f32)?;

    // Run the generic forward pass on built-in arrays.
    let predictions = model.forward(&inputs)?.elements::<f32>()?;
    println!("initial predictions = {predictions:.3?}");

    // Train in the eager context of built-in arrays.
    let context = EagerContext::<Array, ArrayOperation<Array>>::new();
    for step in 0..300 {
        let (loss, next) =
            train_step(&context, model, &inputs, &targets, &learning_rate)?;
        model = next;
        if step % 100 == 0 {
            println!(
                "step {:>3}: loss = {:.4}",
                step,
                loss.elements::<f32>()?[0],
            );
        }
    }

    // Check all four predictions against the XOR targets.
    let predictions = model.forward(&inputs)?.elements::<f32>()?;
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
