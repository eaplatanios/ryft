// ANCHOR: sentences
/// Number of tokens in each row of a batch, including the padding.
const ROW_LENGTH: usize = 6;

/// Returns the dataset, which is a vector of sentences here.
fn sentences() -> Vec<&'static str> {
    vec!["yes", "to be", "a cat sat", "the sun is up", "we walk home at night"]
}

/// Turns each word into one token. The token is the number of letters,
/// which stands in for the vocabulary of a real tokenizer.
fn tokenize(sentence: &str) -> impl Iterator<Item = u32> {
    sentence.split(' ').map(|word| word.len() as u32)
}
// ANCHOR_END: sentences
