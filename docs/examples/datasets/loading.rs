// ANCHOR: imports
use std::error::Error;

use ryft::datasets::{
    Batch, DataLoader, DatasetError, FixedPlanner, Order, Remainder,
};
// ANCHOR_END: imports

// ANCHOR: loader
/// Creates a loader for two epochs of shuffled batches with two rows each.
fn loader() -> Result<DataLoader<Vec<u32>>, DatasetError> {
    let sentences = sentences();

    // Plan the batches, which only needs the number of sentences. Each row
    // gets one sentence, and an empty row fills up the last batch.
    let planner = FixedPlanner::new(&sentences, 1, 2, Remainder::Pad)?
        .with_order(Order::Shuffled { seed: 42 });

    // Create the loader. Its worker threads call this function with the
    // sentences of each row to get the tokens of the row.
    let loader = DataLoader::new(sentences, planner, |_, sentences| {
        let words = sentences.into_iter().flat_map(tokenize);
        let mut tokens = words.collect::<Vec<_>>();
        tokens.resize(ROW_LENGTH, 0);
        Ok(tokens)
    })?;
    Ok(loader.with_epoch_count(2))
}
// ANCHOR_END: loader

// ANCHOR: main
/// Prints the position of a batch and its rows.
fn print(batch: &Batch<Vec<Vec<u32>>>) {
    let plan = batch.plan();
    println!("epoch {}, step {}:", plan.epoch(), plan.step());
    for (indices, tokens) in plan.rows().iter().zip(batch.value()) {
        println!("  sentence {indices:?} -> {tokens:?}");
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // Read four of the six batches. The loop of a real program would run
    // one training step for each of them.
    let mut training = loader()?;
    for batch in training.by_ref().take(4) {
        print(&batch?);
    }

    // Keep the position, as a checkpoint would, and read the rest.
    let state = training.state().clone();
    let remaining = training.collect::<Result<Vec<_>, _>>()?;

    // Create the loader again, as a restarted program would, and continue
    // from the position. It returns the same batches as before.
    println!("resume at epoch {}, step {}", state.epoch(), state.step());
    let mut resumed = loader()?;
    resumed.restore(state)?;
    let repeated = resumed.collect::<Result<Vec<_>, _>>()?;
    repeated.iter().for_each(print);
    assert_eq!(repeated, remaining);

    Ok(())
}
// ANCHOR_END: main
