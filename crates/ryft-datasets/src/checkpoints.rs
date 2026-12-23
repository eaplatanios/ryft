//! Save the position of a data loader in a checkpoint and restore it in place.
//!
//! A [`DataLoader`] implements [`StatefulCheckpointable`]. With the `xla` feature, `PlacedDataLoader` does too.
//! Pair the loader with [`StatefulHandler::Replicated`](ryft_checkpoints::StatefulHandler::Replicated), because all
//! processes of a distributed run are at the same position. A checkpoint can then be restored with another number of
//! processes.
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

use ryft_checkpoints::{CheckpointError, StatefulCheckpointable};
use ryft_core::FileSystemPath;

use crate::loaders::{DataLoader, DataLoaderState};

#[cfg(feature = "xla")]
use ryft_core::{Array as HostArray, Parameterized, ParameterizedFamily};
#[cfg(feature = "xla")]
use ryft_xla::Array;

#[cfg(feature = "xla")]
use crate::xla::PlacedDataLoader;

/// Name of the file that holds the state of a loader.
const FILE_NAME: &str = "data_loader.json";

impl<B: 'static + Send> StatefulCheckpointable for DataLoader<B> {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        write_state(directory, self.state())
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.restore(read_state(directory)?).map_err(CheckpointError::custom)
    }
}

#[cfg(feature = "xla")]
impl<B: 'static + Send + Parameterized<HostArray, Family: ParameterizedFamily<Array>>> StatefulCheckpointable
    for PlacedDataLoader<B>
where
    B::To<Array>: Send,
{
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        write_state(directory, self.state())
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.restore(read_state(directory)?).map_err(CheckpointError::custom)
    }
}

/// Reads the state that [`write_state`] stored in `directory`.
fn read_state(directory: &FileSystemPath) -> Result<DataLoaderState, CheckpointError> {
    serde_json::from_slice(&directory.join(FILE_NAME).read()?).map_err(CheckpointError::custom)
}

/// Stores `state` in a file in `directory`.
fn write_state(directory: &FileSystemPath, state: &DataLoaderState) -> Result<(), CheckpointError> {
    let bytes = serde_json::to_vec(state).map_err(CheckpointError::custom)?;
    Ok(directory.join(FILE_NAME).write(&bytes)?)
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
    use ryft_xla::Session;

    use crate::errors::DatasetError;
    use crate::planners::{FixedPlanner, Remainder};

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
}
