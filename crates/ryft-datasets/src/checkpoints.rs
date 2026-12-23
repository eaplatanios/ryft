//! Save the position of a loader in a checkpoint and restore it in place.
//!
//! A [`DataLoader`] implements [`StatefulCheckpointable`]. With the `xla` feature, so does a `PlacedDataLoader` that
//! wraps one. Pair the loader with [`StatefulHandler::Replicated`](ryft_checkpoints::StatefulHandler::Replicated),
//! because all processes of a distributed run are at the same position. A checkpoint can then be restored with another
//! number of processes.
//!
//! ```rust
//! # use ryft_checkpoints::{Context, SaveOptions, StatefulHandler};
//! # use ryft_datasets::{DataLoader, FixedPlanner, Remainder};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let examples = vec![10, 20, 30];
//! let planner = FixedPlanner::new(&examples, 1, 1, Remainder::Pad)?;
//! let mut loader = DataLoader::new(examples, planner, |_, examples| Ok(examples[0]))?;
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [10]);
//!
//! # let directory = tempfile::tempdir()?;
//! # let path = directory.path().join("checkpoint");
//! let context = Context::without_handler().with_handler(StatefulHandler::Replicated);
//! context.save(&path, &loader, &SaveOptions::new())?;
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [20]);
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [30]);
//!
//! // Continue with the batch after the save.
//! context.load(&path, &mut loader)?;
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [20]);
//! # Ok(())
//! # }
//! ```
//!
//! # Streams
//!
//! Each process of a distributed run only knows the positions of its own rows of a [`StreamLoader`]. Pair the loader,
//! or a `PlacedDataLoader` that wraps it, with [`StreamLoaderHandler`]. It writes one file per row. A process reads the
//! rows it needs when it restores the loader, even if another process wrote them.
//!
//! ```rust
//! # use ryft_checkpoints::{Context, SaveOptions};
//! # use ryft_datasets::{StreamLoader, StreamLoaderHandler};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut loader = StreamLoader::new(vec![10, 20, 30], |_| Ok([1]), [1], 1, |_, examples| Ok(examples[0]))?;
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [10]);
//!
//! # let directory = tempfile::tempdir()?;
//! # let path = directory.path().join("checkpoint");
//! let context = Context::without_handler().with_handler(StreamLoaderHandler);
//! context.save(&path, &loader, &SaveOptions::new())?;
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [20]);
//!
//! context.load(&path, &mut loader)?;
//! assert_eq!(loader.next().transpose()?.unwrap().into_value(), [20]);
//! # Ok(())
//! # }
//! ```

use ryft_checkpoints::{
    CheckpointError, CheckpointableHandler, CheckpointableLoader, CheckpointableSaver, MultiprocessingOptions,
    StatefulCheckpointable,
};
use ryft_core::FileSystemPath;

#[cfg(feature = "xla")]
use ryft_core::{Array as HostArray, Parameterized, ParameterizedFamily};
#[cfg(feature = "xla")]
use ryft_xla::Array;

use crate::{DataLoader, DataLoaderState, StreamLoader, StreamLoaderState};

#[cfg(feature = "xla")]
use crate::PlacedDataLoader;

/// Name of the file that holds the position of a [`DataLoader`].
const DATA_LOADER_FILE: &str = "data_loader.json";

/// Name of the file that holds the step of a [`StreamLoader`] with no rows.
const STREAM_LOADER_FILE: &str = "stream_loader.json";

impl DataLoaderState {
    /// Reads the position shared by all processes from a checkpoint.
    fn read(directory: &FileSystemPath) -> Result<Self, CheckpointError> {
        serde_json::from_slice(&directory.join(DATA_LOADER_FILE).read()?).map_err(CheckpointError::custom)
    }

    /// Writes the position shared by all processes to a checkpoint.
    fn write(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let bytes = serde_json::to_vec(self).map_err(CheckpointError::custom)?;
        Ok(directory.join(DATA_LOADER_FILE).write(&bytes)?)
    }
}

impl<B: 'static + Send> StatefulCheckpointable for DataLoader<B> {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.state().write(directory)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.restore(DataLoaderState::read(directory)?).map_err(CheckpointError::custom)
    }
}

#[cfg(feature = "xla")]
impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>> StatefulCheckpointable
    for PlacedDataLoader<DataLoader<B>>
where
    B::To<Array>: Send,
{
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.state().write(directory)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.restore(DataLoaderState::read(directory)?).map_err(CheckpointError::custom)
    }
}

impl StreamLoaderState {
    /// Reads the saved positions of this process. Rejects a file that does not contain exactly its own row.
    fn read_rows(&self, directory: &FileSystemPath) -> Result<Self, CheckpointError> {
        let mut state = None::<Self>;
        for row in self.rows() {
            directory.context().validate_not_canceled()?;
            let path = directory.join(format!("row-{row}.json"));
            let bytes = match path.read() {
                Ok(bytes) => bytes,
                Err(_) if !path.exists()? => {
                    return Err(CheckpointError::MissingCheckpoint {
                        message: format!("no state for row {row} of the stream loader in `{directory}`"),
                    });
                }
                Err(error) => return Err(error.into()),
            };

            let saved: Self = serde_json::from_slice(&bytes).map_err(CheckpointError::custom)?;
            if !saved.rows().eq([row]) {
                return Err(CheckpointError::InvalidFile {
                    path: path.to_string(),
                    message: format!("expected only row {row} of the stream loader"),
                });
            }

            match &mut state {
                Some(state) => state.merge(saved).map_err(CheckpointError::custom)?,
                None => state = Some(saved),
            }
        }

        if let Some(state) = state {
            return Ok(state);
        }

        // A process without rows still needs the step. Use any saved row, or the file for an empty selection.
        let entries = directory.entries()?;
        let row = entries.iter().find(|entry| entry.name().starts_with("row-") && entry.name().ends_with(".json"));
        let path = directory.join(row.map_or(STREAM_LOADER_FILE, |entry| entry.name()));
        serde_json::from_slice(&path.read()?).map_err(CheckpointError::custom)
    }

    /// Writes the positions of the `rows` assigned to this process.
    fn write_rows(
        &self,
        directory: &FileSystemPath,
        rows: impl IntoIterator<Item = usize>,
    ) -> Result<(), CheckpointError> {
        for row in rows {
            directory.context().validate_not_canceled()?;
            let state = self.select_rows([row]).map_err(CheckpointError::custom)?;
            let bytes = serde_json::to_vec(&state).map_err(CheckpointError::custom)?;
            directory.join(format!("row-{row}.json")).write(&bytes)?;
        }

        Ok(())
    }
}

/// Saves the position of a [`StreamLoader`] with one file for each row and restores it in place. With the `xla`
/// feature, it does the same for a `PlacedDataLoader` that wraps a [`StreamLoader`].
///
/// Save on every participating process after the same step. For a shared checkpoint, give each process distinct
/// [rows](StreamLoader::with_rows). A `PlacedDataLoader` handles replication automatically. The participant with the
/// lowest index that holds a row saves it. When saving to separate directories, each process saves all its local rows.
///
/// Restoring returns [`CheckpointError::MissingCheckpoint`] if no process saved a row that the loader needs.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StreamLoaderHandler;

impl CheckpointableHandler for StreamLoaderHandler {
    fn name(&self) -> String {
        "StreamLoaderHandler".to_string()
    }
}

impl<B: 'static + Send> CheckpointableSaver<StreamLoader<B>> for StreamLoaderHandler {
    fn save(
        &self,
        directory: &FileSystemPath,
        checkpointable: &StreamLoader<B>,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let state = checkpointable.state();

        // Save the step even when the selection contains no rows on any process.
        if multiprocessing.is_primary() && state.rows().next().is_none() {
            let bytes = serde_json::to_vec(state).map_err(CheckpointError::custom)?;
            directory.join(STREAM_LOADER_FILE).write(&bytes)?;
        }

        state.write_rows(directory, state.rows())
    }
}

impl<B: 'static + Send> CheckpointableLoader<&mut StreamLoader<B>> for StreamLoaderHandler {
    type Output = ();

    fn load(&self, directory: &FileSystemPath, input: &mut StreamLoader<B>) -> Result<(), CheckpointError> {
        input.restore(input.state().read_rows(directory)?).map_err(CheckpointError::custom)
    }
}

#[cfg(feature = "xla")]
impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>>
    CheckpointableSaver<PlacedDataLoader<StreamLoader<B>>> for StreamLoaderHandler
where
    B::To<Array>: Send,
{
    fn save(
        &self,
        directory: &FileSystemPath,
        checkpointable: &PlacedDataLoader<StreamLoader<B>>,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let rows = checkpointable.primary_rows(multiprocessing).map_err(CheckpointError::custom)?;
        checkpointable.state().write_rows(directory, rows)
    }
}

#[cfg(feature = "xla")]
impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>>
    CheckpointableLoader<&mut PlacedDataLoader<StreamLoader<B>>> for StreamLoaderHandler
where
    B::To<Array>: Send,
{
    type Output = ();

    fn load(
        &self,
        directory: &FileSystemPath,
        input: &mut PlacedDataLoader<StreamLoader<B>>,
    ) -> Result<(), CheckpointError> {
        input.restore(input.state().read_rows(directory)?).map_err(CheckpointError::custom)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "xla")]
    use std::sync::Arc;

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_checkpoints::{Context, SaveOptions, StatefulHandler};

    #[cfg(feature = "xla")]
    use ryft_checkpoints::XlaProcessBarrier;
    #[cfg(feature = "xla")]
    use ryft_core::{MeshAxis, MeshAxisType};
    #[cfg(feature = "xla")]
    use ryft_xla::{DistributedRuntime, Session};

    use crate::streams::tests::Shards;
    use crate::{DatasetError, FixedPlanner, Remainder};

    #[cfg(feature = "xla")]
    use crate::xla::tests::{cpu_session, mesh, stream_loader as array_stream_loader, with_two_processes};

    use super::*;

    /// Creates a stream with six shards in a reproducible shuffled order.
    fn stream_loader(row_count: usize) -> StreamLoader<Vec<usize>> {
        let shards = Shards::new((0..6).map(|shard| (10 * shard..10 * shard + 5).collect()).collect());
        StreamLoader::new(shards, |_| Ok([1]), [2], row_count, |_, examples| Ok(examples))
            .unwrap()
            .with_shuffle(3, 42)
            .unwrap()
    }

    #[test]
    fn test_data_loader_save_and_load() {
        let loader = |examples: Vec<i32>| {
            let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
            DataLoader::new(examples, planner, |_, examples| Ok(examples)).unwrap()
        };

        let directory = tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let context = Context::without_handler().with_handler(StatefulHandler::Replicated);

        let mut saved = loader(vec![1, 2, 3, 4]);
        saved.next().unwrap().unwrap();
        context.save(&path, &saved, &SaveOptions::new()).unwrap();
        saved.next().unwrap().unwrap();

        let mut restored = loader(vec![1, 2, 3, 4]);
        context.load(&path, &mut restored).unwrap();
        assert_eq!(restored.next().unwrap().unwrap().into_value(), [[3], [4]]);
        assert!(restored.next().is_none());

        // The original error remains available to the caller.
        let error = context.load(&path, &mut loader(vec![1, 2, 3])).unwrap_err();
        assert_eq!(
            error.downcast_custom::<DatasetError>(),
            Some(&DatasetError::InvalidArgument {
                message: "the saved data loader has a planner with other settings or other examples".to_string(),
            }),
        );
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_placed_data_loader_save_and_load() {
        let loader = |session: &Session| {
            let examples = (0..6).collect::<Vec<_>>();
            let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
            let loader =
                DataLoader::new(examples, planner, |_, examples: Vec<i32>| Ok(HostArray::scalar(examples[0]).unwrap()));
            let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            PlacedDataLoader::new(loader.unwrap(), session, mesh, "data").unwrap()
        };

        let directory = tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let context = Context::without_handler().with_handler(StatefulHandler::Replicated);

        // Save after the first step of a run with two processes.
        with_two_processes(|runtime| {
            let mut loader = loader(&cpu_session(1, Some(runtime)));
            loader.next().unwrap().unwrap();

            let options = MultiprocessingOptions::new(runtime.process_index(), 2)
                .unwrap()
                .with_barrier(Arc::new(XlaProcessBarrier::new(runtime.clone())));
            context
                .clone()
                .with_multiprocessing_options(options)
                .save(&path, &loader, &SaveOptions::new())
                .unwrap();
        });

        // Continue with a single process.
        let mut loader = loader(&cpu_session(2, None));
        context.load(&path, &mut loader).unwrap();
        let batches = loader.map(|batch| batch.unwrap().into_value().copy_to_host().unwrap()).collect::<Vec<_>>();
        assert_eq!(batches, [[2, 3], [4, 5]].map(|rows| HostArray::vector(rows.to_vec()).unwrap()));
    }

    #[test]
    fn test_stream_loader_handler_save() {
        let directory = tempdir().unwrap();
        let directory = FileSystemPath::from(directory.path());
        let options = MultiprocessingOptions::default();
        let mut loader = stream_loader(3).with_rows([2, 1]).unwrap();
        loader.next().unwrap().unwrap();

        assert_eq!(StreamLoaderHandler.save(&directory, &loader, &options), Ok(()));
        assert_eq!(directory.list().unwrap(), ["row-1.json", "row-2.json"]);
        for row in [1, 2] {
            let bytes = directory.join(format!("row-{row}.json")).read().unwrap();
            let state = serde_json::from_slice::<StreamLoaderState>(&bytes).unwrap();
            assert_eq!(state, loader.state().select_rows([row]).unwrap());
        }

        // A process without rows can recover the step even when no process saved row zero.
        let mut empty = stream_loader(3).with_rows([]).unwrap();
        assert_eq!(StreamLoaderHandler.load(&directory, &mut empty), Ok(()));
        assert_eq!(empty.state().step(), 1);

        // Even a checkpoint that contains no rows preserves the step.
        let directory = tempdir().unwrap();
        let directory = FileSystemPath::from(directory.path());
        assert_eq!(StreamLoaderHandler.save(&directory, &empty, &options), Ok(()));
        let mut restored = stream_loader(3).with_rows([]).unwrap();
        assert_eq!(StreamLoaderHandler.load(&directory, &mut restored), Ok(()));
        assert_eq!(restored.state(), empty.state());
    }

    #[test]
    fn test_stream_loader_handler_load() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let context = Context::without_handler().with_handler(StreamLoaderHandler);

        let mut saved = stream_loader(3);
        for _ in 0..4 {
            saved.next().unwrap().unwrap();
        }

        context.save(&path, &saved, &SaveOptions::new()).unwrap();
        let expected = saved.take(5).map(|batch| batch.unwrap().into_value()).collect::<Vec<_>>();

        let mut restored = stream_loader(3).with_rows([2, 0]).unwrap();
        context.load(&path, &mut restored).unwrap();
        assert_eq!(restored.state().step(), 4);
        let batches = restored.take(5).map(|batch| batch.unwrap().into_value()).collect::<Vec<_>>();
        let expected = expected.iter().map(|rows| [rows[2].clone(), rows[0].clone()]).collect::<Vec<_>>();
        assert_eq!(batches, expected);

        // A loader with another number of rows needs other shards for each of them.
        assert_eq!(
            context.load(&path, &mut stream_loader(2)).unwrap_err().downcast_custom::<DatasetError>(),
            Some(&DatasetError::InvalidArgument {
                message: "the saved stream loader has other settings or another number of shards".to_string(),
            }),
        );
    }

    #[test]
    fn test_stream_loader_handler_load_missing_or_misplaced_row() {
        let directory = tempdir().unwrap();
        let directory = FileSystemPath::from(directory.path());
        let mut loader = stream_loader(2).with_rows([1]).unwrap();
        assert_eq!(
            StreamLoaderHandler.load(&directory, &mut loader),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("no state for row 1 of the stream loader in `{directory}`"),
            }),
        );

        let path = directory.join("row-1.json");
        let state = stream_loader(2).state().select_rows([0]).unwrap();
        path.write(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(
            StreamLoaderHandler.load(&directory, &mut loader),
            Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: "expected only row 1 of the stream loader".to_string(),
            }),
        );
    }

    #[test]
    fn test_stream_loader_handler_load_different_steps() {
        let directory = tempdir().unwrap();
        let directory = FileSystemPath::from(directory.path());
        let options = MultiprocessingOptions::default();

        let mut first = stream_loader(2).with_rows([0]).unwrap();
        first.next().unwrap().unwrap();
        let second = stream_loader(2).with_rows([1]).unwrap();

        StreamLoaderHandler.save(&directory, &first, &options).unwrap();
        StreamLoaderHandler.save(&directory, &second, &options).unwrap();

        assert_eq!(
            StreamLoaderHandler
                .load(&directory, &mut stream_loader(2))
                .unwrap_err()
                .downcast_custom::<DatasetError>(),
            Some(&DatasetError::InvalidArgument {
                message: "the rows of the stream loader were saved at the steps 1 and 0 or with different settings"
                    .to_string(),
            }),
        );
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_stream_loader_handler_load_different_process_counts() {
        let loader = |session: &Session, data, model| {
            PlacedDataLoader::new(array_stream_loader(42), session, mesh(session, data, model), "data").unwrap()
        };

        let steps = |loader: &mut PlacedDataLoader<StreamLoader<HostArray>>, count| {
            let batches = loader.take(count).map(|batch| batch.unwrap().into_value().copy_to_host().unwrap());
            batches.collect::<Vec<_>>()
        };

        let context = Context::without_handler().with_handler(StreamLoaderHandler);
        let process_context = |runtime: &DistributedRuntime| {
            let options = MultiprocessingOptions::new(runtime.process_index(), 2)
                .unwrap()
                .with_barrier(Arc::new(XlaProcessBarrier::new(runtime.clone())));
            context.clone().with_multiprocessing_options(options)
        };

        let mut expected = loader(&cpu_session(4, None), 4, 1);
        let expected = steps(&mut expected, 12);

        for (data, model) in [(4, 1), (2, 2), (1, 4)] {
            let directory = tempdir().unwrap();
            let path = directory.path().join("checkpoint");

            // The processes hold different rows, or the same ones if only the other axis divides the devices.
            with_two_processes(|runtime| {
                let mut loader = loader(&cpu_session(2, Some(runtime)), data, model);
                for _ in 0..5 {
                    loader.next().unwrap().unwrap();
                }

                let first = 2 * runtime.process_index();
                let rows = if model < 4 {
                    vec![first, first + 1]
                } else if first == 0 {
                    vec![0, 1, 2, 3]
                } else {
                    vec![]
                };
                let options = MultiprocessingOptions::new(runtime.process_index(), 2).unwrap();
                assert_eq!(loader.primary_rows(&options).unwrap(), rows);

                // An independent checkpoint needs every replica held by this process.
                let independent = options.with_primary_process(None).unwrap();
                let local = loader.state().rows().collect::<Vec<_>>();
                assert_eq!(loader.primary_rows(&independent).unwrap(), local);

                process_context(runtime).save(&path, &loader, &SaveOptions::new()).unwrap();
            });

            // Continue with fewer processes and save again.
            let mut single = loader(&cpu_session(2, None), 2, 1);
            context.load(&path, &mut single).unwrap();
            assert_eq!(steps(&mut single, 3), expected[5..8]);

            let path = directory.path().join("other");
            context.save(&path, &single, &SaveOptions::new()).unwrap();

            // Continue with more processes.
            with_two_processes(|runtime| {
                let mut loader = loader(&cpu_session(2, Some(runtime)), data, model);
                process_context(runtime).load(&path, &mut loader).unwrap();
                assert_eq!(loader.state().step(), 8);

                for expected in &expected[8..] {
                    let batch = loader.next().unwrap().unwrap().into_value();
                    for shard in batch.addressable_shards() {
                        let rows = shard.slice()[0].clone();
                        let bytes = &expected.storage_bytes()[8 * rows.start..8 * rows.end];
                        assert_eq!(shard.copy_to_host_bytes().unwrap(), bytes);
                    }
                }
            });
        }
    }
}
