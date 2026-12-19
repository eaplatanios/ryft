//! Saves the layer of the `ryft-checkpoints` README next to a JSON configuration and restores both in one grouped load.
//!
//! This is the example of the `ryft-checkpoints` README with the lines of its "Saving and Loading Named Values" section
//! in place of the code between the `layer` declaration and `Ok(())`. Run it with
//! `cargo run -p ryft --no-default-features --features checkpoints --example checkpoints_named_values`.

use ryft::checkpoints::{Context, JsonHandler, OwnedCheckpointables, SaveOptions};
use ryft::{Array, ArrayType, DataType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("layer");
    let context = Context::default();
    let layer = (Array::vector(vec![2.0f32, -1.0])?, Array::scalar(0.5f32)?);
    let entries = OwnedCheckpointables::new().with("state", context.handler().clone(), layer).with(
        "config",
        JsonHandler::default(),
        serde_json::json!({"width": 2}),
    );
    context.save_checkpointables_async(&path, entries, SaveOptions::new())?.result(None)?;

    let structure = (ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::F32));
    let requests = (("state", context.handler().clone(), structure), ("config", JsonHandler::default(), ()));
    let (restored, config) = context.load_checkpointables_async(&path, requests)?.result(None)?;
    assert_eq!(config["width"], 2);
    assert_eq!(restored.1, Array::scalar(0.5f32)?);

    Ok(())
}
