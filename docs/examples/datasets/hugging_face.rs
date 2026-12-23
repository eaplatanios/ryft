// ANCHOR: imports
use std::error::Error;

use ryft::HuggingFaceFileSystem;
use ryft::datasets::{HuggingFaceDataset, HuggingFaceOptions, IndexedDataset};
use serde::Deserialize;
// ANCHOR_END: imports

// ANCHOR: main
/// The columns to read, which have the names of these fields.
#[derive(Deserialize)]
struct Problem {
    question: String,
    answer: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    // Name the repository and pin one commit of it, so that later runs and
    // other processes read the same data.
    let repository = HuggingFaceFileSystem::dataset("openai/gsm8k")?
        .with_revision("740312add88f781978c0658806c59bc2815b9866");

    // Open the split `train` of the configuration `main`. This only reads
    // the list of files and their metadata.
    let options = HuggingFaceOptions::new("main", "train");
    let problems = HuggingFaceDataset::<Problem>::open(repository, options)?;
    println!("{} problems", problems.len());

    // Reading an example downloads the block of the file that holds it.
    let problem = problems.get(0)?;
    println!("question: {}", problem.question);
    println!("answer: {}", problem.answer);

    Ok(())
}
// ANCHOR_END: main
