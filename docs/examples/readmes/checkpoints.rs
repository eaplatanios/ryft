// ANCHOR: imports
use ryft::checkpoints::{
    CheckpointError, Context, SaveOptions, StatefulCheckpointable,
};
use ryft::{Array, Checkpointable, FileSystemPath, Parameter, Parameterized};
// ANCHOR_END: imports

// ANCHOR: state
/// A single weight, saved as an array under the model's name.
#[derive(Clone, Parameterized)]
struct Model<P: Parameter> {
    weight: P,
}

/// The momentum for that weight, saved separately from the model.
#[derive(Clone, Parameterized)]
struct Optimizer<P: Parameter> {
    momentum: P,
}

/// A loader that saves its position in the dataset.
struct Loader {
    cursor: Vec<u8>,
}

impl StatefulCheckpointable for Loader {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        directory.join("cursor").write(&self.cursor)?;

        Ok(())
    }

    fn load(
        &mut self,
        directory: &FileSystemPath,
    ) -> Result<(), CheckpointError> {
        self.cursor = directory.join("cursor").read()?;

        Ok(())
    }
}

/// A model, its optimizer, a JSON counter and one cursor per process.
#[derive(Checkpointable)]
struct TrainingState<P: Parameter> {
    #[checkpoint(name = "state")]
    model: Model<P>,

    optimizer: Optimizer<P>,

    #[checkpoint(json)]
    step: u64,

    #[checkpoint(stateful, per_process)]
    loader: Loader,
}
// ANCHOR_END: state

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a context that stores host arrays in safetensors files.
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("mixed");
    let context = Context::default();
    let state = TrainingState {
        model: Model { weight: Array::scalar(2f32)? },
        optimizer: Optimizer { momentum: Array::scalar(-0.5f32)? },
        step: 10,
        loader: Loader { cursor: vec![6] },
    };

    // Save all four entries to the same checkpoint.
    context.save_checkpointables(
        &path,
        &state.checkpointables(&context),
        &SaveOptions::new(),
    )?;

    // Supply the requested array types and a loader with an empty cursor.
    let model_types = state.model.parameter_types()?;
    let optimizer_types = state.optimizer.parameter_types()?;
    let loader = Loader { cursor: Vec::new() };
    let request = TrainingState::<Array>::checkpoint_loads(
        &context,
        model_types,
        optimizer_types,
        loader,
    );
    let restored = context.load_checkpointables(&path, request)?;
    assert_eq!(restored.step, state.step);
    assert_eq!(restored.loader.cursor, state.loader.cursor);
    assert_eq!(restored.model.weight, state.model.weight);
    assert_eq!(restored.optimizer.momentum, state.optimizer.momentum);

    // Read the named model alone through the default entry.
    let model = context.load(&path, state.model.parameter_types()?)?;
    assert_eq!(model.weight, state.model.weight);

    Ok(())
}
// ANCHOR_END: main
