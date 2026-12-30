// ANCHOR: imports
use std::error::Error;

use ryft::sequences::{
    AnnotatedText, BytePairEncodingTokenizer, Processor, Projection,
    SpecialTokenDecoding, SpecialTokenEncoding, SplitTokenEncoder, Tokenizer,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn Error>> {
    // Give the tokenizer one token per byte and three longer tokens.
    // The pattern keeps a whole string together, even across newlines.
    let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
    ranks.extend([b"rain".to_vec(), b"bow".to_vec(), b"rainbow".to_vec()]);
    let tokenizer =
        BytePairEncodingTokenizer::from_ranks(ranks, "(?s).+", vec![])?;

    // Label the completion as we write it. AnnotatedText remembers the
    // byte range from the call to annotate up to the call to extend.
    let mut text = AnnotatedText::from("rain");
    let answer = text.annotate("completion");
    text.push_str("bow");
    text.extend(answer);

    // Encode the entire word as ordinary text, ignoring the label.
    let mode = SpecialTokenEncoding::Literal;
    println!("Together: {:?}", tokenizer.encode(text.text(), mode)?);

    // Split at each label. The alignment relates bytes to token positions.
    let encoder = SplitTokenEncoder::new(&tokenizer, mode, |_| true);
    let (tokens, alignment) =
        encoder.process_with_alignment(&text)?.into_parts();
    println!("Split: {tokens:?}");

    // Mark tokens that come entirely from the labeled bytes.
    let labels = text.annotations();
    let projected = labels.project(&alignment, Projection::Contained)?;
    let mut mask = vec![false; tokens.len()];
    for (range, _) in projected.indexed().entries() {
        mask[range.clone()].fill(true);
    }
    println!("Predict: {mask:?}");

    // Check that the split preserved the text.
    let decoded = tokenizer.decode(&tokens, SpecialTokenDecoding::Keep)?;
    assert_eq!(decoded, text.text());

    Ok(())
}
// ANCHOR_END: main
