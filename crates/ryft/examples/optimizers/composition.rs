//! Accumulate gradients before clipping, decay only the weight and advance both schedules once per update.
//!
//! Run with `cargo run -p ryft --no-default-features --features optimizers --example optimizers_composition`.

use ryft::optimizers::{
    Chain, ClipByGlobalNorm, LinearSchedule, Masked, MultiSteps, Optimizer, ScaleBySchedule, ScheduledWeightDecay,
    UpdateArguments, apply_updates,
};
use ryft::{Array, ParameterPath};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut parameters = (Array::scalar(2f32)?, Array::scalar(1f32)?);
    let weight = ParameterPath::root().tuple_index(0);
    let decay = ScheduledWeightDecay::new(LinearSchedule::new(0.1, 0.0, 1)?);
    let rate = LinearSchedule::new(0.5, 0.25, 1)?;

    // Mask just the decay term. The bias still contributes to the norm and receives the learning rate.
    let step = Chain::new(ClipByGlobalNorm::new(1.0)?, Masked::new(decay, move |path| path == &weight))
        .then(ScaleBySchedule::learning_rate(rate));
    let optimizer = MultiSteps::new(step, 2)?;
    let mut state = optimizer.initialize(&parameters)?;

    for (weight_gradient, bias_gradient) in [(6f32, 0f32), (0.0, 8.0)].into_iter().cycle().take(4) {
        let gradients = (Array::scalar(weight_gradient)?, Array::scalar(bias_gradient)?);
        let (updates, next_state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
        parameters = apply_updates(parameters, updates)?;
        state = next_state;

        let weight = parameters.0.elements::<f32>()?[0];
        let bias = parameters.1.elements::<f32>()?[0];
        println!("weight = {weight:.2}, bias = {bias:.2}");
    }

    // Each pair averages to (3, 4), then clips to (0.6, 0.8). The first update subtracts (0.4, 0.4).
    // With decay now zero and half the learning rate, the second subtracts (0.15, 0.2).
    assert!((parameters.0.elements::<f32>()?[0] - 1.45).abs() < 1e-6);
    assert!((parameters.1.elements::<f32>()?[0] - 0.4).abs() < 1e-6);
    Ok(())
}
