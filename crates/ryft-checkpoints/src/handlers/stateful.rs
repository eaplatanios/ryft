//! Save and restore an object that manages its own checkpoint files.
//!
//! A data loader can resume at a saved position while keeping its connections open. Implement
//! [`StatefulCheckpointable`] on the loader to choose what to save. [`StatefulHandler`] adapts the loader to Ryft's
//! [`CheckpointableSaver`] and [`CheckpointableLoader`] interfaces.
//!
//! With [`StatefulHandler::per_process`], each process gets its own directory and can write a file named `cursor` for
//! its shard of the dataset. The example runs on one process, so the cursor goes in `loader/process-0-of-1/cursor`.
//! Passing `&mut loader` to [`load_checkpointable`](crate::load_checkpointable) restores the cursor in place. If all
//! processes share one position, use [`StatefulHandler::replicated`] instead.
//!
//! ```rust
//! # use ryft_checkpoints::{
//! #     CheckpointError, CheckpointPath, Checkpointables, Context, SaveOptions, StatefulCheckpointable, StatefulHandler,
//! #     load_checkpointable,
//! # };
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! struct Loader {
//!     cursor: Vec<u8>,
//! }
//!
//! impl StatefulCheckpointable for Loader {
//!     fn save(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
//!         directory.join("cursor").write(&self.cursor)
//!     }
//!
//!     fn load(&mut self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
//!         self.cursor = directory.join("cursor").read()?;
//!         Ok(())
//!     }
//! }
//!
//! let directory = tempfile::tempdir()?;
//! let path = directory.path().join("checkpoint");
//! let context = Context::without_arrays();
//! let handler = StatefulHandler::per_process(context.multiprocessing_options());
//!
//! let mut loader = Loader { cursor: b"page-2".to_vec() };
//! context.save_checkpointables(
//!     &path,
//!     &Checkpointables::new().with("loader", &handler, &loader),
//!     &SaveOptions::new(),
//! )?;
//!
//! loader.cursor = b"page-3".to_vec();
//! load_checkpointable(&path, "loader", &handler, &mut loader)?;
//! assert_eq!(loader.cursor, b"page-2");
//! # Ok(())
//! # }
//! ```

use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::{CheckpointError, CheckpointPath, MultiprocessingOptions};

// TODO(eaplatanios): Review this module.

/// An object that writes its own state and restores it in place. Pair it with [`StatefulHandler`] in
/// [`Checkpointables`](crate::Checkpointables) to save it alongside other named values.
pub trait StatefulCheckpointable {
    /// Writes the object's state to `directory`. Publication can rename the directory, so avoid storing its path in the
    /// saved state.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the object cannot write its state.
    fn save(&self, directory: &CheckpointPath) -> Result<(), CheckpointError>;

    /// Restores the state written by [`Self::save`] in `directory` while retaining the existing object.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the object cannot read or restore its state.
    fn load(&mut self, directory: &CheckpointPath) -> Result<(), CheckpointError>;
}

/// Saves a [`StatefulCheckpointable`] and restores it in place. Choose [`Self::replicated`] for a value shared by all
/// processes or [`Self::per_process`] for a value that can differ across processes. Use the same mode on every process
/// when saving and loading. The handler propagates errors from the object and returns `()` on success.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct StatefulHandler {
    /// The process index and count for a per-process value. Loading has no context to supply them.
    process: Option<(usize, usize)>,
}

impl StatefulHandler {
    /// Stores one copy of a value that is identical on all processes, such as a synchronized step counter. Only the
    /// [primary process](MultiprocessingOptions::is_primary) writes to the named directory. Every process reads it.
    #[inline]
    pub fn replicated() -> Self {
        Self { process: None }
    }

    /// Stores each process's state separately. For example, process 1 of 2 saves and restores a data loader's cursor
    /// under `loader/process-1-of-2/`. Each process must write at least one file on object stores, where empty
    /// directories have no representation.
    ///
    /// Pass the [context's multiprocessing options](crate::Context::multiprocessing_options). Saving rejects a
    /// different process index or count. Restore with the original process count and the same assignment of data to
    /// process indices. If the directory is missing, including when the count changes, the handler returns
    /// [`CheckpointError::MissingCheckpoint`] before calling [`StatefulCheckpointable::load`].
    #[inline]
    pub fn per_process(multiprocessing: &MultiprocessingOptions) -> Self {
        Self { process: Some((multiprocessing.process_index(), multiprocessing.process_count())) }
    }
}

impl CheckpointableHandler for StatefulHandler {
    #[inline]
    fn name(&self) -> String {
        "StatefulHandler".to_string()
    }
}

impl<T: ?Sized + StatefulCheckpointable> CheckpointableSaver<T> for StatefulHandler {
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        if let Some((index, count)) = self.process {
            if *self != Self::per_process(multiprocessing) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "stateful handler for process {index} of {count} cannot save as process {} of {}",
                        multiprocessing.process_index(),
                        multiprocessing.process_count(),
                    ),
                });
            }

            let directory = process_directory(directory, index, count);
            directory.create_directory()?;
            checkpointable.save(&directory)
        } else if multiprocessing.is_primary() {
            checkpointable.save(directory)
        } else {
            Ok(())
        }
    }
}

impl<'o, T: ?Sized + StatefulCheckpointable> CheckpointableLoader<&'o mut T> for StatefulHandler {
    type Output = ();

    fn load(&self, directory: &CheckpointPath, checkpointable: &'o mut T) -> Result<(), CheckpointError> {
        let Some((index, count)) = self.process else {
            return checkpointable.load(directory);
        };

        let path = process_directory(directory, index, count);
        if !path.is_directory()? {
            return Err(CheckpointError::MissingCheckpoint {
                message: format!("no state for process {index} of {count} in `{directory}`"),
            });
        }

        checkpointable.load(&path)
    }
}

/// Include the count because the same index can refer to a different shard when the number of processes changes.
fn process_directory(directory: &CheckpointPath, index: usize, count: usize) -> CheckpointPath {
    directory.join(format!("process-{index}-of-{count}"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::{Checkpointables, Context, LocalProcessBarrier, SaveOptions, load_checkpointable};

    use super::*;

    /// Counter that stores its value as decimal text.
    #[derive(Debug, PartialEq)]
    struct Counter(u64);

    impl StatefulCheckpointable for Counter {
        fn save(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
            directory.join("counter").write(self.0.to_string().as_bytes())
        }

        fn load(&mut self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
            let bytes = directory.join("counter").read()?;
            let text = String::from_utf8_lossy(&bytes);
            self.0 = text.parse().map_err(|_| CheckpointError::InvalidFile {
                path: directory.join("counter").to_string(),
                message: format!("`{text}` is not a counter"),
            })?;
            Ok(())
        }
    }

    #[test]
    fn test_stateful_handler_replicated() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = StatefulHandler::replicated();
        let primary = MultiprocessingOptions::new(1, 2).unwrap().with_primary_process(Some(1)).unwrap();
        let secondary = MultiprocessingOptions::new(0, 2).unwrap().with_primary_process(Some(1)).unwrap();

        assert_eq!(handler.name(), "StatefulHandler");
        assert_eq!(handler.save(&directory, &Counter(7), &primary), Ok(()));

        // A secondary process must leave the primary's counter intact.
        assert_eq!(handler.save(&directory, &Counter(8), &secondary), Ok(()));
        assert_eq!(fs::read_to_string(temporary.path().join("counter")).unwrap(), "7");
    }

    #[test]
    fn test_stateful_handler_per_process() {
        let temporary = tempdir().unwrap();
        let path = CheckpointPath::from(temporary.path().join("step"));
        let barrier = Arc::new(LocalProcessBarrier::new(2));

        thread::scope(|scope| {
            for (index, position) in [(0, 7), (1, 12)] {
                let path = &path;
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                scope.spawn(move || {
                    let context = Context::without_arrays().with_multiprocessing_options(processes);
                    let handler = StatefulHandler::per_process(context.multiprocessing_options());
                    let cursor = Counter(position);
                    let entries = Checkpointables::new().with("loader", &handler, &cursor);
                    assert_eq!(context.save_checkpointables(path, &entries, &SaveOptions::new()), Ok(()));

                    let mut restored = Counter(0);
                    assert_eq!(load_checkpointable(path, "loader", &handler, &mut restored), Ok(()));
                    assert_eq!(restored, cursor);
                });
            }
        });

        assert_eq!(path.join("loader/process-0-of-2/counter").read(), Ok(b"7".to_vec()));
        assert_eq!(path.join("loader/process-1-of-2/counter").read(), Ok(b"12".to_vec()));
    }

    #[test]
    fn test_stateful_handler_save() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = StatefulHandler::per_process(&MultiprocessingOptions::new(0, 2).unwrap());

        // A handler from a different context must not overwrite a peer's state.
        assert_eq!(
            handler.save(&directory, &Counter(8), &MultiprocessingOptions::new(1, 2).unwrap()),
            Err(CheckpointError::InvalidArgument {
                message: "stateful handler for process 0 of 2 cannot save as process 1 of 2".to_string(),
            }),
        );
        assert_eq!(
            handler.save(&directory, &Counter(8), &MultiprocessingOptions::default()),
            Err(CheckpointError::InvalidArgument {
                message: "stateful handler for process 0 of 2 cannot save as process 0 of 1".to_string(),
            }),
        );
        assert_eq!(directory.list(), Ok(vec![]));

        let missing = directory.join("missing");
        assert!(matches!(
            StatefulHandler::replicated().save(&missing, &Counter(8), &MultiprocessingOptions::default()),
            Err(CheckpointError::Io { path, .. }) if path == missing.join("counter").to_string(),
        ));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_stateful_handler_save_object_store() {
        let directory = test_object_store_root().join("loader");
        let processes = MultiprocessingOptions::new(1, 2).unwrap();
        let handler = StatefulHandler::per_process(&processes);
        assert_eq!(handler.save(&directory, &Counter(12), &processes), Ok(()));

        let mut counter = Counter(0);
        assert_eq!(handler.load(&directory, &mut counter), Ok(()));
        assert_eq!(counter, Counter(12));
    }

    #[test]
    fn test_stateful_handler_load() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = StatefulHandler::replicated();
        handler.save(&directory, &Counter(7), &MultiprocessingOptions::default()).unwrap();

        let mut counter = Counter(0);
        assert_eq!(handler.load(&directory, &mut counter), Ok(()));
        assert_eq!(counter, Counter(7));

        // The caller needs the path and parse error from the counter to diagnose a corrupt file.
        fs::write(temporary.path().join("counter"), "seven").unwrap();
        assert_eq!(
            handler.load(&directory, &mut counter),
            Err(CheckpointError::InvalidFile {
                path: directory.join("counter").to_string(),
                message: "`seven` is not a counter".to_string(),
            }),
        );
    }

    #[test]
    fn test_stateful_handler_load_changed_process_count() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let processes = MultiprocessingOptions::new(0, 2).unwrap();
        StatefulHandler::per_process(&processes).save(&directory, &Counter(7), &processes).unwrap();

        // Process 0 still exists, but its partition would now include the other process's data.
        let mut counter = Counter(12);
        let handler = StatefulHandler::per_process(&MultiprocessingOptions::default());
        assert_eq!(
            handler.load(&directory, &mut counter),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("no state for process 0 of 1 in `{directory}`"),
            }),
        );
        assert_eq!(counter, Counter(12));
    }
}
