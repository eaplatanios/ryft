//! Imports the arrays of a Hugging Face safetensors checkpoint and keeps step checkpoints of a training run that starts
//! from them.
//!
//! Start with an empty or missing run directory and a single `model.safetensors` file. For example, download GPT-2 from
//! the Hugging Face Hub and save three steps under `runs/gpt2`.
//!
//! ```sh
//! hf download openai-community/gpt2 model.safetensors --local-dir gpt2
//! cargo run --release -p ryft-checkpoints --example hugging_face -- gpt2/model.safetensors runs/gpt2
//! ```
//!
//! The example imports every array of the file into a map from array names to host arrays. A model can describe its
//! parameters as a struct that derives [`Parameterized`](ryft_core::Parameterized) and use an
//! [`Importer`](ryft_checkpoints::Importer) to map stored names to parameters and decode packed arrays.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use ryft_checkpoints::training::{Checkpointer, CheckpointerOptions, LatestN};
use ryft_checkpoints::{
    ArraySpecification, Checkpoint, CheckpointError, Context, SafetensorsCheckpoint, SaveOptions, import_arrays,
};
use ryft_core::{Array, ArrayType};

// TODO(eaplatanios): Review this module.

/// Starts a new training run from a safetensors file and restores its latest checkpoint.
fn main() -> Result<(), Box<dyn Error>> {
    let arguments = std::env::args().collect::<Vec<_>>();
    let [_, model_path, run_directory] = arguments.as_slice() else {
        return Err("usage: hugging_face <model.safetensors> <run directory>".into());
    };
    let (model_path, run_directory) = (model_path.as_str(), run_directory.as_str());

    // The retention policy would also delete checkpoints from a previous run in this directory.
    if fs::exists(run_directory)? && fs::read_dir(run_directory)?.next().transpose()?.is_some() {
        return Err(format!("run directory `{run_directory}` must be empty").into());
    }

    // Opening the file reads only its header, which names every array and gives its data type and shape.
    let checkpoint = SafetensorsCheckpoint::open(model_path)?;
    for array in checkpoint.arrays() {
        println!("{:<48} {:<5} {:?}", array.name(), array.data_type().to_string(), array.shape());
    }

    // Each specification names a stored array and gives its expected type. `import_arrays` reads and checks one array
    // at a time. The last function keeps it on the host here, but could upload it to an accelerator instead.
    let specifications = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), ArraySpecification::new(array.name(), array.array_type())))
        .collect::<BTreeMap<_, _>>();
    let state: BTreeMap<String, Array> = import_arrays(
        specifications,
        |specification| checkpoint.read(specification.name()),
        |_path, array| Ok::<_, CheckpointError>(array),
    )?;

    // A training checkpointer keeps one checkpoint per saved step in the run directory. Its policies decide which steps
    // are saved and which checkpoints are kept, and every checkpoint is finalized atomically.
    let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2));
    let mut checkpointer = Checkpointer::new(run_directory, Context::default(), options)?;

    for step in 1..=3 {
        // A training step would update `state` here.
        let metrics = BTreeMap::from([("loss".to_string(), 1.0 / step as f64)]);
        if checkpointer.save(step, &state, &SaveOptions::new().with_metrics(metrics))? {
            println!("saved the checkpoint of step {step}");
        }
    }
    drop(state);

    // The abstract state has the same structure as the saved state, with an array type for each parameter. Passing
    // `None` for the step loads the latest checkpoint.
    let abstract_state = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), array.array_type()))
        .collect::<BTreeMap<String, ArrayType>>();
    let loaded = checkpointer.load(None, abstract_state)?;
    println!("loaded {} arrays from the latest checkpoint", loaded.len());

    for checkpoint in checkpointer.checkpoints() {
        println!("step {} at `{}` with metrics {:?}", checkpoint.step(), checkpoint.path(), checkpoint.metrics());
    }
    Ok(())
}
