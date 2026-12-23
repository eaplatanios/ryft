// ANCHOR: imports
use std::error::Error;

use ryft::datasets::{
    BatchPlanner, DataLoader, ExampleSize, ExampleStatistics, PackedPlanner,
    Remainder,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn Error>> {
    let sentences = sentences();

    // Count the tokens of each sentence. A sentence uses that much of the
    // capacity of its row, and its cost is the same number here.
    let sizes = sentences.iter().map(|sentence| {
        let count = tokenize(sentence).count() as u64;
        ExampleSize::new([count], count)
    });
    let sizes = ExampleStatistics::new(sizes.collect::<Vec<_>>());

    // Plan batches of two rows. Each row can hold several sentences.
    let capacity = ROW_LENGTH as u64;
    let planner = PackedPlanner::new(sizes, [capacity], 2, Remainder::Pad)?;
    let padding = 100.0 * planner.plan(0)?.padding_fractions()[0];
    println!("{padding:.1}% of the tokens are padding");

    // Load the batches. Next to its tokens, a row holds the number of the
    // sentence that each token belongs to, starting at one.
    let loader = DataLoader::new(sentences, planner, |_, sentences| {
        let mut tokens = Vec::with_capacity(ROW_LENGTH);
        let mut segments = Vec::with_capacity(ROW_LENGTH);
        for (index, sentence) in sentences.into_iter().enumerate() {
            tokens.extend(tokenize(sentence));
            segments.resize(tokens.len(), index + 1);
        }

        tokens.resize(ROW_LENGTH, 0);
        segments.resize(ROW_LENGTH, 0);
        Ok((tokens, segments))
    })?;

    // Show which tokens belong to the same sentence in each row.
    for batch in loader {
        let batch = batch?;
        println!("step {}:", batch.plan().step());
        for (tokens, segments) in batch.value() {
            println!("  tokens {tokens:?}, segments {segments:?}");
        }
    }

    Ok(())
}
// ANCHOR_END: main
