// ANCHOR: imports
use ryft_core::{Array, DataType, Parameterized, ProgramError, Typed};
use ryft_models::{DecoderInputs, Inkling2Configuration, Inkling2Decoder};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Describe the reduced decoder, computing in `F32`, and create its
    // parameters from a fixed seed, so that every run computes the same
    // logits.
    let configuration =
        Inkling2Configuration::reduced().with_compute_type(DataType::F32);
    let decoder = Inkling2Decoder::random(&configuration, 7)?;
    describe(&configuration, &decoder);

    // Bind the parameters to the configuration and compute the logits
    // of every position, along with the state after every layer visit.
    let model = configuration.bind(&decoder)?;
    let inputs = one_document(&TOKENS)?;
    let (logits, diagnostics) = model.logits_with_diagnostics(&inputs)?;
    println!(
        "{} states of type {}",
        diagnostics.states().len(),
        diagnostics.states()[0].r#type()
    );
    println!("logits: {}", logits.r#type());

    // Check the prediction. The reference backend always computes on the
    // CPU of the host.
    check_prediction(
        &logits.elements::<f32>()?,
        configuration.usable_vocabulary_size(),
        true,
    );

    Ok(())
}
// ANCHOR_END: main
