// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{Array, DataType, Parameterized, ProgramError, Typed};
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

    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy the parameters and the inputs to a device.
    let session = Session::new()?;
    let inputs = one_document(&TOKENS)?;
    let (decoder, inputs) =
        session.place((decoder, inputs), PlacementOptions::default())?;

    // Bind the parameters to the configuration and compute the logits of
    // every position, along with the state after every layer visit. Each
    // operation runs on the device as the decoder reaches it.
    let model = configuration.bind(&decoder)?;
    let (logits, diagnostics) = model.logits_with_diagnostics(&inputs)?;
    println!(
        "{} states of type {}",
        diagnostics.states().len(),
        diagnostics.states()[0].r#type()
    );
    println!("logits: {}", logits.r#type());

    // Copy the logits to the host to read them, and check the prediction.
    let on_cpu = session.target()?.platform_name() == "cpu";
    check_prediction(
        &logits.copy_to_host()?.elements::<f32>()?,
        configuration.usable_vocabulary_size(),
        on_cpu,
    );

    Ok(())
}
// ANCHOR_END: main
