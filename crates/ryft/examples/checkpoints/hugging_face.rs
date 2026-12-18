//! Imports a Hugging Face safetensors file into Ryft, saves three checkpoints, and restores the most recent one.
//! The example keeps the parameters fixed so you can inspect how the saved steps and their metrics change.
//!
//! Start with an empty or missing run directory and a single `model.safetensors` file. For example, download GPT-2
//! from the Hugging Face Hub and save three steps under `runs/gpt2`.
//!
//! ```sh
//! hf download openai-community/gpt2 model.safetensors --local-dir gpt2
//! cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_hugging_face -- \
//!   gpt2/model.safetensors runs/gpt2
//! ```
//!
//! Here the parameterized structure is a map from stored names to host arrays. A model can instead derive
//! [`Parameterized`](ryft::Parameterized) on a struct and use an [`Importer`](ryft::checkpoints::Importer) to map
//! stored names to parameters and decode packed arrays.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use ryft::checkpoints::{
    ArrayCheckpoint, ArraySpecification, CheckpointError, Checkpointer, CheckpointerOptions, Context, LatestN,
    SafetensorsCheckpoint, SaveOptions, import_arrays,
};
use ryft::{Array, ArrayType};

/// Saves the imported arrays at three steps and restores the latest checkpoint.
fn main() -> Result<(), Box<dyn Error>> {
    let arguments = std::env::args().collect::<Vec<_>>();
    let [_, model_path, run_directory] = arguments.as_slice() else {
        return Err("usage: checkpoints_hugging_face <model.safetensors> <run directory>".into());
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

    // The map key names a parameter in Ryft. Its specification names the source tensor and the type we expect to
    // read. Using the same name for both preserves the checkpoint's names, even when they contain dots.
    let specifications = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), ArraySpecification::new(array.name(), array.array_type())))
        .collect::<BTreeMap<_, _>>();

    // `import_arrays` reads and checks one tensor at a time. The last closure chooses where each validated array
    // lives. Returning it directly keeps it on the host.
    let state: BTreeMap<String, Array> = import_arrays(
        specifications,
        |specification| checkpoint.read(specification.name()),
        |_path, array| Ok::<_, CheckpointError>(array),
    )?;

    // Saving and retention are separate decisions. The default policy saves every step. Once step 3 is committed,
    // `LatestN` keeps steps 2 and 3 and removes step 1, regardless of the recorded loss.
    let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2)).with_background_deletion(true);
    let context = Context::default().with_statistics_reporter(|report| {
        println!(
            "{:?} took {:?}, including {:?} for retention",
            report.operation(),
            report.completion_time(),
            report.retention_time(),
        );
    });
    let mut checkpointer = Checkpointer::new(run_directory, context, options)?;

    for step in 1..=3 {
        // A training step would update `state` here.
        let metrics = BTreeMap::from([("loss".to_string(), 1.0 / step as f64)]);
        if checkpointer.save(step, &state, &SaveOptions::new().with_metrics(metrics))? {
            println!("saved the checkpoint of step {step}");
        }
    }

    // Release the imported weights before loading them again so we do not hold two copies in memory.
    drop(state);

    // The last save published step 3. Collect any error from removing step 1 before starting the read.
    checkpointer.wait()?;

    // Build the same map with an `ArrayType` in place of each `Array`. Passing `None` selects the latest step.
    let structure = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), array.array_type()))
        .collect::<BTreeMap<String, ArrayType>>();
    let mut response = checkpointer.load_async(None, structure)?;

    // The checkpointer caches the metrics, so we can inspect them while the worker reads the arrays.
    for checkpoint in checkpointer.checkpoints() {
        println!("step {} at `{}` with metrics {:?}", checkpoint.step(), checkpoint.path(), checkpoint.metrics());
    }

    let loaded = response.result(None)?;
    println!("loaded {} arrays from the latest checkpoint", loaded.len());

    Ok(())
}
