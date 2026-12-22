//! Train a scalar linear model with momentum and measure the cost of keeping two local copies of each snapshot.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_recovery
//! ```
//!
//! Append `-- --large` to include two 1024 × 2048 `F32` arrays (16 MiB total) in every checkpoint. Both runs reuse the
//! same arrays so the extra work measures storage and verification costs. Each restart checks all restored elements.
//!
//! Append `-- --async-replication` to overlap local replication with training on steps that skip durable storage. Use
//! `-- --async-save` to let a worker write the first copy and replicate it even when a durable save is due. Either
//! option works with `--large`. The durable-only baseline stays synchronous in all runs.
//!
//! One process saves locally every five updates and to durable storage every twenty. After update 59, losing one node
//! should cost four updates. Losing both local copies should cost nineteen. Each restart checks the batches, losses,
//! weights and momentum against uninterrupted training. The target for the first update is one second.
//!
//! Separate temporary directories simulate the two nodes and durable storage on one host. Use separate failure domains
//! for the replicas in a real job and measure the overhead on your own storage.

use std::error::Error;
use std::time::{Duration, Instant};
use std::{array, env, fs};

use tempfile::tempdir;

use ryft::checkpoints::{
    CheckpointError, Checkpointables, Checkpointer, CheckpointerOptions, Context, FixedIntervalPolicy,
    MultiTierCheckpointer, OwnedCheckpointables, SaveOptions, SaveOutcome, SnapshotOptions, StatefulCheckpointable,
    StatefulHandler,
};
use ryft::{Array, ArrayType, Concretizable, DataType, FileSystemPath, Typed};

/// Each process cycles through its own samples. The cursor identifies the next sample to read.
#[derive(Clone, Default)]
struct Loader(u8);

impl Loader {
    /// Reads two consecutive samples, wrapping at the end of the dataset.
    fn batch(&mut self) -> [f32; 2] {
        array::from_fn(|_| {
            let sample = f32::from(self.0) / 8.0 - 1.0;
            self.0 = (self.0 + 1) % 17;
            sample
        })
    }
}

impl StatefulCheckpointable for Loader {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        Ok(directory.join("cursor").write(&[self.0])?)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let path = directory.join("cursor");
        let bytes = path.read()?;
        let [position @ 0..=16] = bytes.as_slice() else {
            return Err(CheckpointError::InvalidFile { path: path.to_string(), message: "invalid cursor".to_string() });
        };
        self.0 = *position;
        Ok(())
    }
}

/// Weight and optimizer state for a model that learns to predict twice its input.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct Model {
    /// Slope of the fitted line.
    weight: f32,

    /// Gradient accumulator carried across batches.
    momentum: f32,
}

impl Model {
    /// Takes one gradient step on the next batch and records the values needed to verify a restart.
    fn update(&mut self, loader: &mut Loader) -> Update {
        let batch = loader.batch();
        let [x1, x2] = batch;
        let error = self.weight - 2.0;
        let mean_square = 0.5 * (x1 * x1 + x2 * x2);
        let loss = error * error * mean_square;
        let gradient = 2.0 * error * mean_square;
        self.momentum = 0.9 * self.momentum + gradient;
        self.weight -= 0.05 * self.momentum;
        (batch, loss, *self)
    }
}

/// The input batch, its mean squared error and the model after the update.
type Update = ([f32; 2], f32, Model);

/// Runs the same 59 updates with either checkpointer. The save policy decides which steps to keep.
fn train<R>(
    payload: &[Array],
    mut save: impl FnMut(u64, &(Array, Array, Vec<Array>), &Loader) -> Result<R, CheckpointError>,
) -> Result<Vec<Update>, Box<dyn Error>> {
    let mut model = Model::default();
    let mut loader = Loader::default();

    // Array clones share their storage. Keep the payload in place and replace only the two scalars each step.
    let mut state = (Array::scalar(model.weight)?, Array::scalar(model.momentum)?, payload.to_vec());
    let mut updates = Vec::new();
    for step in 1..=59 {
        updates.push(model.update(&mut loader));
        state.0 = Array::scalar(model.weight)?;
        state.1 = Array::scalar(model.momentum)?;
        save(step, &state, &loader)?;
    }
    Ok(updates)
}

/// Compares training throughput, removes the simulated nodes and times each restart through its first update.
fn main() -> Result<(), Box<dyn Error>> {
    let mut large = false;
    let mut async_replication = false;
    let mut async_save = false;
    for argument in env::args().skip(1) {
        match argument.as_str() {
            "--large" if !large => large = true,
            "--async-replication" if !async_replication && !async_save => async_replication = true,
            "--async-save" if !async_replication && !async_save => async_save = true,
            _ => return Err("usage: checkpoints_recovery [--large] [--async-replication | --async-save]".into()),
        }
    }

    let mut payload = Vec::new();
    if large {
        for sign in [-1.0f32, 1.0] {
            let array_type = ArrayType::new_static(DataType::F32, [1024, 2048]);
            payload.push(Array::from_fn_elements(array_type, |index| Ok(sign * index as f32))?);
        }
    }

    let root = tempdir()?;
    let context = Context::default();
    let handler = StatefulHandler::per_process(context.multiprocessing_options());
    let save = SaveOptions::new();
    let policy = FixedIntervalPolicy::new(20)?;
    let options = CheckpointerOptions::new().with_save_decision_policy(policy);

    let mut durable = Checkpointer::new(root.path().join("baseline"), context.clone(), options)?;
    let start = Instant::now();
    let expected = train(&payload, |step, state, loader| {
        let entries = Checkpointables::new().with("state", context.handler(), state).with("loader", &handler, loader);
        durable.save_checkpointables(step, &entries, &save)
    })?;

    durable.wait()?;
    let durable_time = start.elapsed();
    let baseline = expected.len() as f64 / durable_time.as_secs_f64();

    let nodes = [("node-a", root.path().join("node-a")), ("node-b", root.path().join("node-b"))];
    let open = || {
        let snapshots = SnapshotOptions::new("run", nodes.clone(), 64 << 20)
            .with_interval(5)
            .with_async_replication(async_replication)
            .with_max_to_keep(2)
            .with_timeout(Duration::from_secs(10));
        let options = CheckpointerOptions::new().with_save_decision_policy(policy);
        MultiTierCheckpointer::new(root.path().join("durable"), context.clone(), options, snapshots)
    };

    {
        let mut checkpointer = open()?;
        let start = Instant::now();
        let actual =
            train(&payload, |step, state, loader| {
                if async_save {
                    // The worker needs the cursor for this step even after training moves on to the next batch.
                    let entries = OwnedCheckpointables::new()
                        .with("state", context.handler().clone(), state.clone())
                        .with("loader", handler, loader.clone());
                    checkpointer.save_checkpointables_async(step, entries, save.clone())
                } else {
                    let entries =
                        Checkpointables::new().with("state", context.handler(), state).with("loader", &handler, loader);
                    checkpointer.save_checkpointables(step, &entries, &save)
                }
            })?;

        // Let updates 56 through 59 overlap replication, then verify that both nodes hold a copy of step 55.
        if async_replication || async_save {
            assert_eq!(checkpointer.wait_for_replication()?, Some(SaveOutcome::Local));
        }
        checkpointer.wait()?;
        let elapsed = start.elapsed();
        let rate = actual.len() as f64 / elapsed.as_secs_f64();
        assert_eq!(actual, expected);
        println!(
            "Durable only {baseline:.1} updates/s, with snapshots {rate:.1} updates/s, cost {:.1}%",
            100.0 * (1.0 - rate / baseline)
        );
        println!("Training time with durable saves only {durable_time:?}, with snapshots {elapsed:?}");
    }

    // Remove the first node for the first restart and the only remaining node for the second.
    for (failure, node, expected_step) in [("One node lost", &nodes[0].1, 55), ("Local tier lost", &nodes[1].1, 40)] {
        fs::remove_dir_all(node)?;
        let restart = Instant::now();
        let mut checkpointer = open()?;
        let checkpoint = checkpointer.recover()?.ok_or("no complete recovery point")?;

        let context = checkpointer.context();
        let scalar = ArrayType::scalar(DataType::F32);
        let mut loader = Loader::default();
        let types = payload.iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();
        let structure = (scalar.clone(), scalar, types);
        let requests = (("state", context.handler(), structure), ("loader", handler, &mut loader));
        let ((weight, momentum, arrays), ()) = context.load_checkpointables(checkpoint.path(), requests)?;

        let restored = Model { weight: weight.concretize()?, momentum: momentum.concretize()? };
        let mut model = restored;
        let first = model.update(&mut loader);
        let latency = restart.elapsed();

        assert_eq!(checkpoint.step(), expected_step);
        assert!(arrays == payload, "restored arrays differ from the saved payload");
        let completed = expected_step as usize;
        assert_eq!(restored, expected[completed - 1].2);
        let remaining = &expected[completed..];
        assert_eq!(first, remaining[0]);
        for update in &remaining[1..] {
            assert_eq!(model.update(&mut loader), *update);
        }

        println!(
            "{}, recovered step {}, replayed {} updates, first update in {:?}",
            failure,
            expected_step,
            remaining.len(),
            latency,
        );
    }

    Ok(())
}
