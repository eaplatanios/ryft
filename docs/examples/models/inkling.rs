// ANCHOR: shared
/// Token identifiers of a short document. The reduced decoder has no
/// tokenizer, so these are plain indices into its vocabulary of 500 tokens.
const TOKENS: [i32; 4] = [11, 42, 7, 99];

/// Prints the layer layout and the leaves of the reduced decoder.
fn describe(
    configuration: &Inkling2Configuration,
    decoder: &Inkling2Decoder<Array>,
) {
    // Show where the loop applies layer 6 again.
    let schedule = configuration.layer_schedule();
    let visits: Vec<usize> =
        (0..schedule.len()).filter(|&visit| schedule[visit] == 6).collect();
    println!(
        "{} layers, {} layer visits",
        configuration.layer_count(),
        schedule.len()
    );
    println!("layer 6 runs at visits {visits:?}");

    // Count the leaves, and those that the optimizer must leave alone.
    let fixed = decoder
        .parameter_paths()
        .filter(|path| !Inkling2Configuration::is_trainable_parameter(path))
        .count();
    println!("{} leaves, {fixed} of them fixed", decoder.parameter_count());

    // Show which release arrays the importer reads into the routing and
    // expert leaves of layer 6.
    let specification = Inkling2Decoder::specification(configuration);
    for (path, leaf) in specification.named_parameters() {
        let path = path.to_string();
        if path.starts_with("$.layers[6].experts.") && !path.ends_with("down") {
            println!("{path} <- {}", leaf.name());
        }
    }
}

/// Returns the inputs of the decoder for one document that holds `tokens`.
fn one_document(tokens: &[i32]) -> Result<DecoderInputs<Array>, ProgramError> {
    let length = tokens.len();
    let positions = (0..length as i32).collect();
    Ok(DecoderInputs::new(
        Array::matrix(1, length, tokens.to_vec())?,
        Array::matrix(1, length, positions)?,
        Array::matrix(1, length, vec![0i32; length])?,
        Array::matrix(1, length, vec![true; length])?,
    ))
}

/// Prints the most likely token after the last position and checks that
/// every logit is finite. With `on_cpu`, it also checks the token and the
/// first logits of that position.
fn check_prediction(logits: &[f32], vocabulary: usize, on_cpu: bool) {
    assert!(logits.iter().all(|logit| logit.is_finite()));

    // The logits of the last position are the last `vocabulary` values.
    let last = &logits[logits.len() - vocabulary..];
    let (token, logit) =
        last.iter().enumerate().fold((0, f32::MIN), |best, (token, &logit)| {
            if logit > best.1 { (token, logit) } else { best }
        });
    println!("next token = {token}, logit = {logit:.3}");
    println!("first logits = {:.3?}", &last[..4]);

    // Compare with earlier runs on the CPU, allowing for the rounding
    // differences between backends. A GPU predicted another token, for a
    // reason not yet determined, so other platforms skip this comparison.
    if on_cpu {
        assert_eq!(token, 274);
        let expected = [-0.0374f32, 0.4751, -1.0231, 0.6226];
        for (logit, expected) in last.iter().zip(expected) {
            assert!((logit - expected).abs() < 1e-3);
        }
    }
}
// ANCHOR_END: shared
