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
//! or a `PlacedDataLoader` that wraps it, with [`StreamLoaderHandler`]. It writes one file for each row, and restoring
//! reads only the files of the rows that the process needs then. The number of processes can therefore change here too.
//!
//! ```rust
//! # use ryft_checkpoints::{Context, SaveOptions};
//! # use ryft_datasets::StreamLoader;
//! # use ryft_datasets::checkpoints::StreamLoaderHandler;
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

use crate::loaders::DataLoader;
use crate::streams::{StreamLoader, StreamLoaderState};

#[cfg(feature = "xla")]
use ryft_core::{Array as HostArray, Parameterized, ParameterizedFamily};
#[cfg(feature = "xla")]
use ryft_xla::Array;

#[cfg(feature = "xla")]
use crate::xla::PlacedDataLoader;

/// Name of the file that holds the state of a [`DataLoader`].
const FILE_NAME: &str = "data_loader.json";

impl<B: 'static + Send> StatefulCheckpointable for DataLoader<B> {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let bytes = serde_json::to_vec(self.state()).map_err(CheckpointError::custom)?;
        Ok(directory.join(FILE_NAME).write(&bytes)?)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let state = serde_json::from_slice(&directory.join(FILE_NAME).read()?).map_err(CheckpointError::custom)?;
        self.restore(state).map_err(CheckpointError::custom)
    }
}

#[cfg(feature = "xla")]
impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>> StatefulCheckpointable
    for PlacedDataLoader<DataLoader<B>>
where
    B::To<Array>: Send,
{
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let bytes = serde_json::to_vec(self.state()).map_err(CheckpointError::custom)?;
        Ok(directory.join(FILE_NAME).write(&bytes)?)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let state = serde_json::from_slice(&directory.join(FILE_NAME).read()?).map_err(CheckpointError::custom)?;
        self.restore(state).map_err(CheckpointError::custom)
    }
}

/// Saves the position of a [`StreamLoader`] with one file for each row and restores it in place. With the `xla`
/// feature, it does the same for a `PlacedDataLoader` that wraps a [`StreamLoader`].
///
/// Every process saves the rows that it loads. If several processes with a `PlacedDataLoader` hold the same row, the
/// one with the lowest index saves it. All of them must save the loader after the same step. Restoring returns
/// [`CheckpointError::MissingCheckpoint`] if no process saved a row that the loader needs.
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
        let _ = multiprocessing;
        for row in checkpointable.state().rows() {
            let state = checkpointable.state().select_rows([row]).map_err(CheckpointError::custom)?;
            let bytes = serde_json::to_vec(&state).map_err(CheckpointError::custom)?;
            directory.join(format!("row-{row}.json")).write(&bytes)?;
        }

        Ok(())
    }
}

impl<B: 'static + Send> CheckpointableLoader<&mut StreamLoader<B>> for StreamLoaderHandler {
    type Output = ();

    fn load(&self, directory: &FileSystemPath, input: &mut StreamLoader<B>) -> Result<(), CheckpointError> {
        // A loader without any rows still needs the step, which every file contains.
        let mut rows = input.state().rows().collect::<Vec<_>>();
        if rows.is_empty() {
            rows.push(0);
        }

        let mut state = None::<StreamLoaderState>;
        for row in rows {
            let path = directory.join(format!("row-{row}.json"));
            if !path.exists()? {
                return Err(CheckpointError::MissingCheckpoint {
                    message: format!("no state for row {row} of the stream loader in `{directory}`"),
                });
            }

            let row_state = serde_json::from_slice(&path.read()?).map_err(CheckpointError::custom)?;
            match &mut state {
                Some(state) => state.merge(row_state).map_err(CheckpointError::custom)?,
                None => state = Some(row_state),
            }
        }

        input.restore(state.unwrap()).map_err(CheckpointError::custom)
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
        let _ = multiprocessing;
        for row in checkpointable.primary_rows().map_err(CheckpointError::custom)? {
            let state = checkpointable.state().select_rows([row]).map_err(CheckpointError::custom)?;
            let bytes = serde_json::to_vec(&state).map_err(CheckpointError::custom)?;
            directory.join(format!("row-{row}.json")).write(&bytes)?;
        }

        Ok(())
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
        // A loader without any rows still needs the step, which every file contains.
        let mut rows = input.state().rows().collect::<Vec<_>>();
        if rows.is_empty() {
            rows.push(0);
        }

        let mut state = None::<StreamLoaderState>;
        for row in rows {
            let path = directory.join(format!("row-{row}.json"));
            if !path.exists()? {
                return Err(CheckpointError::MissingCheckpoint {
                    message: format!("no state for row {row} of the stream loader in `{directory}`"),
                });
            }

            let row_state = serde_json::from_slice(&path.read()?).map_err(CheckpointError::custom)?;
            match &mut state {
                Some(state) => state.merge(row_state).map_err(CheckpointError::custom)?,
                None => state = Some(row_state),
            }
        }

        input.restore(state.unwrap()).map_err(CheckpointError::custom)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    #[cfg(feature = "xla")]
    use std::sync::Arc;

    use ryft_checkpoints::{Context, SaveOptions, StatefulHandler};

    #[cfg(feature = "xla")]
    use ryft_checkpoints::{MultiprocessingOptions, XlaProcessBarrier};
    #[cfg(feature = "xla")]
    use ryft_core::{MeshAxis, MeshAxisType};
    #[cfg(feature = "xla")]
    use ryft_xla::{DistributedRuntime, Session};

    use crate::errors::DatasetError;
    use crate::planners::{FixedPlanner, Remainder};
    use crate::streams::tests::Shards;

    #[cfg(feature = "xla")]
    use crate::datasets::Dataset;
    #[cfg(feature = "xla")]
    use crate::xla::tests::{cpu_session, with_two_processes};

    use super::*;

    #[test]
    fn test_data_loader_checkpoint() {
        let loader = |examples: Vec<i32>| {
            let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
            DataLoader::new(examples, planner, |_, examples| Ok(examples)).unwrap()
        };
        let directory = tempfile::tempdir().unwrap();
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
    fn test_placed_data_loader_checkpoint() {
        let loader = |session: &Session| {
            let examples = (0..6).collect::<Vec<_>>();
            let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
            let loader =
                DataLoader::new(examples, planner, |_, examples: Vec<i32>| Ok(HostArray::scalar(examples[0]).unwrap()));
            let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            PlacedDataLoader::new(loader.unwrap(), session, mesh, "data").unwrap()
        };
        let directory = tempfile::tempdir().unwrap();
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
    fn test_stream_loader_handler() {
        let loader = |row_count| {
            let shards = Shards((0..6).map(|shard| (10 * shard..10 * shard + 5).collect()).collect());
            StreamLoader::new(shards, |_| Ok([1]), [2], row_count, |_, examples| Ok(examples))
                .unwrap()
                .with_shuffle(3, 42)
                .unwrap()
        };
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint");
        let context = Context::without_handler().with_handler(StreamLoaderHandler);

        let mut saved = loader(3);
        saved.by_ref().take(4).for_each(|batch| drop(batch.unwrap()));
        context.save(&path, &saved, &SaveOptions::new()).unwrap();
        let expected = saved.take(5).map(|batch| batch.unwrap().into_value()).collect::<Vec<_>>();

        let mut restored = loader(3).with_rows([2, 0]).unwrap();
        context.load(&path, &mut restored).unwrap();
        assert_eq!(restored.state().step(), 4);
        let batches = restored.take(5).map(|batch| batch.unwrap().into_value()).collect::<Vec<_>>();
        let expected = expected.iter().map(|rows| [rows[2].clone(), rows[0].clone()]).collect::<Vec<_>>();
        assert_eq!(batches, expected);

        // A loader with another number of rows needs other shards for each of them.
        assert_eq!(
            context.load(&path, &mut loader(2)).unwrap_err().downcast_custom::<DatasetError>(),
            Some(&DatasetError::InvalidArgument {
                message: "the saved stream loader has other settings or another number of shards".to_string(),
            }),
        );
        let error = context.load(&path, &mut loader(4)).unwrap_err();
        assert!(matches!(
            error,
            CheckpointError::MissingCheckpoint { message }
                if message.starts_with("no state for row 3 of the stream loader in `"),
        ));
    }

    #[test]
    fn test_stream_loader_handler_with_different_steps() {
        let loader = |row| {
            let shards = Shards(vec![vec![1, 2], vec![3, 4]]);
            let loader = StreamLoader::new(shards, |_| Ok([1]), [1], 2, |_, examples| Ok(examples));
            loader.unwrap().with_rows(row).unwrap()
        };
        let directory = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(directory.path());
        let options = MultiprocessingOptions::default();
        let mut first = loader(vec![0]);
        first.next().unwrap().unwrap();
        StreamLoaderHandler.save(&directory, &first, &options).unwrap();
        StreamLoaderHandler.save(&directory, &loader(vec![1]), &options).unwrap();
        assert_eq!(
            StreamLoaderHandler
                .load(&directory, &mut loader(vec![0, 1]))
                .unwrap_err()
                .downcast_custom::<DatasetError>(),
            Some(&DatasetError::InvalidArgument {
                message: "the rows of the stream loader were saved at the steps 1 and 0 or with different settings"
                    .to_string(),
            }),
        );

        // A loader without rows continues at the same step.
        let mut empty = loader(vec![]);
        StreamLoaderHandler.load(&directory, &mut empty).unwrap();
        assert_eq!(empty.state().step(), 1);
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_stream_loader_handler_with_different_process_counts() {
        let loader = |session: &Session, data, model| {
            let shards = Shards((0..8).map(|shard| (10 * shard..10 * shard + 5).collect()).collect());
            let examples = shards.map(|example| Ok(example as i32));
            let collate = |_: &_, examples: Vec<i32>| Ok(HostArray::vector(examples).unwrap());
            let loader = StreamLoader::new(examples, |_| Ok([1]), [2], 4, collate).unwrap();
            let axes = [("data", data), ("model", model)]
                .map(|(name, size)| MeshAxis::new(name, size, MeshAxisType::Explicit).unwrap());
            let mesh = session.mesh(axes).unwrap();
            PlacedDataLoader::new(loader.with_shuffle(3, 42).unwrap(), session, mesh, "data").unwrap()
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
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("checkpoint");

            // The processes hold different rows, or the same ones if only the other axis divides the devices.
            with_two_processes(|runtime| {
                let mut loader = loader(&cpu_session(2, Some(runtime)), data, model);
                loader.by_ref().take(5).for_each(|batch| drop(batch.unwrap()));
                let first = 2 * runtime.process_index();
                let rows = if model < 4 {
                    vec![first, first + 1]
                } else if first == 0 {
                    vec![0, 1, 2, 3]
                } else {
                    vec![]
                };
                assert_eq!(loader.primary_rows().unwrap(), rows);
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
