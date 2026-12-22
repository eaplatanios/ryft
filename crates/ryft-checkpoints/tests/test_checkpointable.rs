//! Checks the generated save entries and typed restore requests through the public checkpoint APIs.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;
use std::{ptr, thread};

use pretty_assertions::assert_eq;

#[cfg(feature = "safetensors")]
use serde_json::json;

use ryft_checkpoints::{
    CheckpointError, Checkpointable, Checkpointables, Context, JsonHandler, LocalProcessBarrier,
    MultiprocessingOptions, SaveOptions, StatefulCheckpointable,
};

#[cfg(feature = "safetensors")]
use ryft_checkpoints::{Checkpointer, CheckpointerOptions};
#[cfg(feature = "safetensors")]
use ryft_core::{Array, ArrayType, DataType, Parameter};

#[cfg(all(feature = "xla", feature = "safetensors"))]
use ryft_checkpoints::{ParameterizedHandler, SafetensorsFormat, XlaArrayHandler};
use ryft_core::FileSystemPath;
#[cfg(all(feature = "xla", feature = "safetensors"))]
use ryft_core::{MeshAxis, MeshAxisType, Typed};
#[cfg(all(feature = "xla", feature = "safetensors"))]
use ryft_xla::{Array as XlaArray, Platform, Session};

/// A loader that keeps the dataset selected at startup and replaces only its cursor on restore.
#[derive(Debug, PartialEq)]
struct Loader {
    /// Dataset opened by the caller.
    dataset: &'static str,

    /// Saved position within the dataset.
    cursor: Vec<u8>,
}

impl StatefulCheckpointable for Loader {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        Ok(directory.join("cursor").write(&self.cursor)?)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.cursor = directory.join("cursor").read()?;
        Ok(())
    }
}

/// A training checkpoint with two different structures handled by the context.
#[cfg(feature = "safetensors")]
#[derive(Checkpointable, Debug, PartialEq)]
#[checkpoint(crate = "ryft_checkpoints")]
struct TrainingState<P: Parameter> {
    /// The model's only weight.
    model: P,

    /// A separate position for each process.
    #[checkpoint(stateful, per_process)]
    loader: Loader,

    /// The original entry name predates the Rust field name.
    #[checkpoint(json, name = "counter")]
    step: u64,

    /// The optimizer's moment estimates.
    optimizer: Vec<P>,
}

#[cfg(feature = "safetensors")]
#[test]
fn test_checkpointable_checkpointables() {
    let directory = tempfile::tempdir().unwrap();
    let mut writer = Checkpointer::new(directory.path(), Context::default(), CheckpointerOptions::new()).unwrap();
    let state = TrainingState {
        model: Array::scalar(3f32).unwrap(),
        loader: Loader { dataset: "train", cursor: vec![9] },
        step: 7,
        optimizer: vec![Array::scalar(2f32).unwrap()],
    };
    let entries = state.checkpointables(writer.context());
    assert_eq!(entries.names().collect::<Vec<_>>(), ["model", "loader", "counter", "optimizer"]);
    assert_eq!(writer.save_checkpointables(7, &entries, &SaveOptions::new()), Ok(true));

    // A caller using manual requests can restore a subset of a derived checkpoint.
    let requests = (
        ("counter", JsonHandler::default(), ()),
        ("model", writer.context().handler().clone(), ArrayType::scalar(DataType::F32)),
    );
    assert_eq!(writer.load_checkpointables(Some(7), requests), Ok((json!(7), state.model.clone())));

    let requests = TrainingState::<Array>::checkpoint_loads(
        writer.context(),
        ArrayType::scalar(DataType::F32),
        Loader { dataset: "train", cursor: vec![] },
        vec![ArrayType::scalar(DataType::F32)],
    );
    assert_eq!(writer.load_checkpointables(None, requests).unwrap(), state);
}

#[test]
fn test_checkpointable_checkpointables_local_loader() {
    /// A cursor shared with a consumer on this thread. It cannot be moved to a worker.
    struct LocalCursor<'o>(&'o Cell<u8>);

    impl StatefulCheckpointable for LocalCursor<'_> {
        fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            Ok(directory.join("position").write(&[self.0.get()])?)
        }

        fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            self.0.set(directory.join("position").read()?[0]);
            Ok(())
        }
    }

    #[derive(Checkpointable)]
    #[checkpoint(crate = "ryft_checkpoints")]
    struct State<'o> {
        #[checkpoint(stateful)]
        cursor: LocalCursor<'o>,
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("step");
    let context = Context::without_handler();
    let position = Cell::new(5);
    let state = State { cursor: LocalCursor(&position) };
    context.save_checkpointables(&path, &state.checkpointables(&context), &SaveOptions::new()).unwrap();

    position.set(7);
    let request = State::checkpoint_loads(&context, state.cursor);
    let restored = context.load_checkpointables(&path, request).unwrap();
    assert!(ptr::eq(restored.cursor.0, &position));
    assert_eq!(position.get(), 5);
}

#[cfg(feature = "safetensors")]
#[test]
fn test_checkpointable_into_checkpointables() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("step");
    let context = Context::default();
    let state = TrainingState {
        model: Array::vector(vec![1u8, 3]).unwrap(),
        loader: Loader { dataset: "original", cursor: vec![4, 2] },
        step: 12,
        optimizer: vec![Array::scalar(5i32).unwrap()],
    };
    let entries = state.into_checkpointables(&context);
    let mut save = context.save_checkpointables_async(&path, entries, SaveOptions::new()).unwrap();
    assert_eq!(save.result(None), Ok(()));

    let requests = TrainingState::<Array>::checkpoint_loads(
        &context,
        ArrayType::new_static(DataType::U8, [2]),
        Loader { dataset: "reopened", cursor: vec![] },
        vec![ArrayType::scalar(DataType::I32)],
    );
    let mut load = context.load_checkpointables_async(&path, requests).unwrap();
    assert_eq!(
        load.result(None),
        Ok(TrainingState {
            model: Array::vector(vec![1u8, 3]).unwrap(),
            loader: Loader { dataset: "reopened", cursor: vec![4, 2] },
            step: 12,
            optimizer: vec![Array::scalar(5i32).unwrap()],
        }),
    );
}

#[test]
fn test_checkpointable_checkpoint_loads() {
    /// A value whose counter cannot be represented by a JSON number backed by a 64-bit integer.
    #[derive(Checkpointable, Debug, PartialEq)]
    #[checkpoint(crate = "ryft_checkpoints")]
    struct Progress {
        /// The raw identifier has a plain storage name.
        #[checkpoint(json)]
        r#type: String,

        /// Total number of items processed.
        #[checkpoint(json)]
        count: u128,
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("progress");
    let context = Context::without_handler();
    let handler = JsonHandler::default();
    let entries = Checkpointables::new().with("count", &handler, &u128::MAX).with("type", &handler, "samples");
    context.save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

    // Decode the declared types directly from the files written by the manual API.
    assert_eq!(
        context.load_checkpointables(&path, Progress::checkpoint_loads(&context)),
        Ok(Progress { r#type: "samples".to_string(), count: u128::MAX }),
    );
}

#[cfg(all(feature = "xla", feature = "safetensors"))]
#[test]
fn test_checkpointable_checkpoint_loads_on_device() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("step");
    let state = TrainingState {
        model: Array::vector(vec![1f32, 2.]).unwrap(),
        loader: Loader { dataset: "training", cursor: vec![6] },
        step: 7,
        optimizer: vec![Array::scalar(5u8).unwrap()],
    };
    let host = Context::default();
    host.save_checkpointables(&path, &state.checkpointables(&host), &SaveOptions::new()).unwrap();

    // The restore context chooses device placement independently of the handler that saved the checkpoint.
    let session = Session::builder().platform(Platform::Cpu).build().unwrap();
    let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
    let handler = XlaArrayHandler::new(&session, mesh.clone());
    let device = Context::new(ParameterizedHandler::new(handler, Arc::new(SafetensorsFormat)));
    let request = TrainingState::<XlaArray>::checkpoint_loads(
        &device,
        state.model.r#type().into_owned(),
        Loader { dataset: "training", cursor: Vec::new() },
        vec![state.optimizer[0].r#type().into_owned()],
    );
    let restored = device.load_checkpointables(&path, request).unwrap();
    assert_eq!(restored.model.mesh(), &mesh);
    assert_eq!(restored.model.copy_to_host().unwrap(), state.model);
    assert_eq!(restored.optimizer[0].copy_to_host().unwrap(), state.optimizer[0]);
    assert_eq!(restored.step, state.step);
    assert_eq!(restored.loader, state.loader);
}

#[test]
fn test_checkpointable_checkpoint_loads_per_process() {
    /// Both processes need the primary's shared cursor and their own local cursor.
    #[derive(Checkpointable, Debug, PartialEq)]
    #[checkpoint(crate = "ryft_checkpoints")]
    struct Cursors {
        /// Position of the primary process.
        #[checkpoint(stateful)]
        shared: Loader,

        /// Position on this process.
        #[checkpoint(stateful, per_process)]
        local: Loader,
    }

    let directory = tempfile::tempdir().unwrap();
    let path = FileSystemPath::from(directory.path().join("step"));
    let barrier = Arc::new(LocalProcessBarrier::new(2));
    thread::scope(|scope| {
        for (index, position) in [(0, 4), (1, 9)] {
            let path = &path;
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_primary_process(Some(1))
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            scope.spawn(move || {
                let context = Context::without_handler().with_multiprocessing_options(processes);
                let state = Cursors {
                    shared: Loader { dataset: "shared", cursor: vec![position] },
                    local: Loader { dataset: "local", cursor: vec![position] },
                };
                context.save_checkpointables(path, &state.checkpointables(&context), &SaveOptions::new()).unwrap();

                let requests = Cursors::checkpoint_loads(
                    &context,
                    Loader { dataset: "shared", cursor: vec![] },
                    Loader { dataset: "local", cursor: vec![] },
                );
                let restored = context.load_checkpointables(path, requests).unwrap();
                assert_eq!(restored.shared, Loader { dataset: "shared", cursor: vec![9] });
                assert_eq!(restored.local, state.local);
            });
        }
    });
    assert_eq!(path.join("shared/cursor").read(), Ok(vec![9]));
    assert_eq!(path.join("local/process-0-of-2/cursor").read(), Ok(vec![4]));
    assert_eq!(path.join("local/process-1-of-2/cursor").read(), Ok(vec![9]));

    // A new single-process run must not pick up process zero's position from a two-process run.
    let context = Context::without_handler();
    let requests = Cursors::checkpoint_loads(
        &context,
        Loader { dataset: "shared", cursor: vec![] },
        Loader { dataset: "local", cursor: vec![] },
    );
    assert_eq!(
        context.load_checkpointables(&path, requests),
        Err(CheckpointError::MissingCheckpoint {
            message: format!("no state for process 0 of 1 in `{}`", path.join("local")),
        }),
    );
}

#[test]
fn test_checkpointable_checkpoint_loads_invalid_json() {
    /// A loader whose external effects cannot be rolled back after another field fails.
    struct Cursor;

    impl StatefulCheckpointable for Cursor {
        fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            Ok(directory.join("cursor").write(&[0])?)
        }

        fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            panic!("the loader for `{directory}` must not run before JSON decoding succeeds")
        }
    }

    /// Declares a stateful field before the JSON field that fails to decode.
    #[derive(Checkpointable)]
    #[checkpoint(crate = "ryft_checkpoints")]
    struct State {
        /// The caller's live cursor.
        #[checkpoint(stateful)]
        loader: Cursor,

        /// Step number read before updating the cursor.
        #[checkpoint(json)]
        step: u64,
    }

    let directory = tempfile::tempdir().unwrap();
    let path = FileSystemPath::from(directory.path().join("step"));
    let context = Context::without_handler();
    let state = State { loader: Cursor, step: 5 };
    context.save_checkpointables(&path, &state.checkpointables(&context), &SaveOptions::new()).unwrap();

    // A valid JSON string is incompatible with the requested integer type.
    path.join("step/metadata").write(br#""bad""#).unwrap();
    assert!(matches!(
        context.load_checkpointables(&path, State::checkpoint_loads(&context, Cursor)),
        Err(CheckpointError::InvalidFile { path: file, .. }) if file == path.join("step/metadata").to_string(),
    ));
}
