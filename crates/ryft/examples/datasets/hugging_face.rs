//! Packs the math problems of a dataset on the Hugging Face Hub into batches of a fixed size.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features datasets,hugging-face --example datasets_hugging_face
//! ```
//!
//! The example downloads about 2 MB of `openai/gsm8k`. It treats every byte of a problem as a token, so that it needs
//! no tokenizer. Rows of 2048 tokens then hold about four problems each, and the output compares the padding with that
//! of batches that contain a single problem in each row.

use std::collections::BTreeMap;
use std::error::Error;

use tempfile::tempdir;

use ryft::HuggingFaceFileSystem;
use ryft::datasets::{
    BatchPlanner, DataLoader, Dataset, EpochPlan, ExampleSize, ExampleStatistics, HuggingFaceDataset,
    HuggingFaceOptions, IndexedDataset, Order, PackedPlanner, Remainder,
};

/// Number of tokens in each row of a batch.
const ROW_LENGTH: usize = 2048;

/// Number of rows in each batch.
const ROW_COUNT: usize = 16;

fn main() -> Result<(), Box<dyn Error>> {
    // A revision fixes the data, so that every run sees the same examples.
    let repository =
        HuggingFaceFileSystem::dataset("openai/gsm8k")?.with_revision("740312add88f781978c0658806c59bc2815b9866");
    let options = HuggingFaceOptions::new("main", "train");
    let problems = HuggingFaceDataset::<BTreeMap<String, String>>::open(repository, options)?;
    let key = problems.key().to_string();

    // `map` tokenizes a problem each time it is read, so the tokens of all problems never have to fit into memory.
    let documents = problems.map(|problem| Ok([&problem["question"], "\n", &problem["answer"]].concat().into_bytes()));

    // The planner needs only the lengths. A real run keeps this file next to its checkpoints to compute them once.
    let directory = tempdir()?;
    let path = directory.path().join("lengths.jsonl");
    let sizes = ExampleStatistics::load_or_compute(&path, &key, &documents, None, |document| {
        let length = document.len() as u64;
        Ok(ExampleSize::new([length], length))
    })?;

    // Both plans pad the last batch to the same number of rows.
    let token_count = sizes.iter().map(ExampleSize::cost).sum::<u64>();
    let unpacked_rows = documents.len().next_multiple_of(ROW_COUNT);
    let unpacked = 1.0 - token_count as f64 / (unpacked_rows * ROW_LENGTH) as f64;

    let planner = PackedPlanner::new(sizes, [ROW_LENGTH as u64], ROW_COUNT, Remainder::Pad)?
        .with_order(Order::Shuffled { seed: 42 });
    let plan = planner.plan(0)?;
    println!("{} problems with {} tokens fill {} batches", documents.len(), token_count, plan.step_count());
    println!("padding: {:.1}% (unpacked: {:.1}%)", 100.0 * plan.padding_fractions()[0], 100.0 * unpacked);

    // Workers combine the problems of each row while the training loop runs.
    let loader = DataLoader::new(documents, planner, |_, documents| {
        let mut tokens = documents.concat();
        tokens.resize(ROW_LENGTH, 0);
        Ok(tokens)
    })?
    .with_key(key);

    for batch in loader.take(3) {
        let batch = batch?;
        let rows = batch.value();
        assert_eq!(rows.len(), ROW_COUNT);
        assert!(rows.iter().all(|row| row.len() == ROW_LENGTH));
        println!("step {} trains on {} problems", batch.plan().step(), batch.plan().indices().count());
    }

    Ok(())
}
