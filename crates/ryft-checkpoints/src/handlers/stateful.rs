//! Save an object's state and restore it in place.
//!
//! A data loader can resume at a saved position in a dataset while keeping its worker threads and network connections
//! alive. A replay buffer can restore its contents and the position of the next write while reusing its allocated
//! storage.
//!
//! Implement [`StatefulCheckpointable`] to choose what to save, how to write it to the directory Ryft provides and
//! how to read it back into an existing object. [`StatefulHandler`] implements [`CheckpointableSaver`] and
//! [`CheckpointableLoader`] by calling the object's [`save`](StatefulCheckpointable::save) and
//! [`load`](StatefulCheckpointable::load) functions.
//!
//! If each process reads a different shard of the dataset, use [`StatefulHandler::per_process`] so each loader saves
//! its cursor in a separate directory. A [subset of processes](MultiprocessingOptions::with_participants) saves only
//! the cursors on those processes. Include every process whose cursor you need to restore. If all processes share one
//! cursor, [`StatefulHandler::Replicated`] saves a single copy.
//!
//! The example runs on one process, so the loader writes `page-2` to `state/process-0-of-1/cursor`. After the loader
//! advances to `page-3`, passing `&mut loader` to [`Context::load`](crate::Context::load) moves it back to `page-2`.
//!
//! ```rust
//! # use ryft_checkpoints::{CheckpointError, Context, SaveOptions, StatefulCheckpointable, StatefulHandler};
//! # use ryft_core::FileSystemPath;
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! struct Loader {
//!     cursor: Vec<u8>,
//! }
//!
//! impl StatefulCheckpointable for Loader {
//!     fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
//!         directory.join("cursor").write(&self.cursor)?;
//!         Ok(())
//!     }
//!
//!     fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
//!         self.cursor = directory.join("cursor").read()?;
//!         Ok(())
//!     }
//! }
//!
//! let directory = tempfile::tempdir()?;
//! let path = directory.path().join("checkpoint");
//! let context = Context::without_handler();
//! let handler = StatefulHandler::per_process(context.multiprocessing_options());
//! let context = context.with_handler(handler);
//!
//! let mut loader = Loader { cursor: b"page-2".to_vec() };
//! context.save(&path, &loader, &SaveOptions::new())?;
//!
//! loader.cursor = b"page-3".to_vec();
//! context.load(&path, &mut loader)?;
//! assert_eq!(loader.cursor, b"page-2");
//! # Ok(())
//! # }
//! ```

use ryft_core::FileSystemPath;

use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::multiprocessing::validate_process_index;
use crate::{CheckpointError, MultiprocessingOptions};

#[cfg(feature = "xla")]
use crate::contexts::CheckpointTransferContext;

/// An object that can save its state and restore it in place. For example, a data loader can write its cursor to a
/// file and read it back without reopening its network connections. Pair the object with [`StatefulHandler`] in
/// [`Checkpointables`](crate::Checkpointables) to save it alongside other named values.
pub trait StatefulCheckpointable {
    /// Writes the object's state to `directory`. Publication can rename the directory, so avoid storing its path
    /// in the saved state.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the object cannot write its state.
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError>;

    /// Reads the state written by [`Self::save`] in `directory` and updates this object in place.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the object cannot read or restore its state.
    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError>;
}

/// Saves a [`StatefulCheckpointable`] and restores it in place. Use the same variant on every process when saving
/// and loading. The handler propagates errors from the object and returns `()` on success.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StatefulHandler {
    /// Stores one copy of a value that is identical on all processes, such as a synchronized step counter. Only the
    /// [primary process](MultiprocessingOptions::is_primary) writes to the named directory. Every process reads it.
    Replicated,

    /// Stores each process's state separately. For example, process 1 of 2 saves and restores a data loader's cursor
    /// under `loader/process-1-of-2/`. Object stores cannot represent empty directories. If a process writes no files
    /// there, the handler returns [`CheckpointError::InvalidArgument`] before publication.
    ///
    /// Saving requires the same index and count as the context. Use [`Self::per_process`] to copy both values from
    /// its settings. Loading returns [`CheckpointError::InvalidArgument`] if `process_index >= process_count`, even
    /// when the count is zero. Changing the count selects a different directory. If that directory is missing, loading
    /// returns [`CheckpointError::MissingCheckpoint`]. Both checks happen before [`StatefulCheckpointable::load`].
    PerProcess {
        /// Zero-based index of the process whose state to save or load.
        process_index: usize,

        /// Total number of processes, including this one.
        process_count: usize,
    },
}

impl StatefulHandler {
    /// Creates [`Self::PerProcess`] using the global index and count from
    /// [`Context::multiprocessing_options`](crate::Context::multiprocessing_options). Selecting a
    /// [subset](MultiprocessingOptions::with_participants) leaves both values unchanged. Restore with
    /// the same total number of processes and the same assignment of data to process indices.
    #[inline]
    pub fn per_process(multiprocessing: &MultiprocessingOptions) -> Self {
        Self::PerProcess {
            process_index: multiprocessing.process_index(),
            process_count: multiprocessing.process_count(),
        }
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
        directory: &FileSystemPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        match *self {
            Self::Replicated if multiprocessing.is_primary() => checkpointable.save(directory),
            Self::Replicated => Ok(()),
            Self::PerProcess { process_index, process_count } => {
                if *self != Self::per_process(multiprocessing) {
                    return Err(CheckpointError::InvalidArgument {
                        message: format!(
                            "stateful handler for process {} of {} cannot save as process {} of {}",
                            process_index,
                            process_count,
                            multiprocessing.process_index(),
                            multiprocessing.process_count(),
                        ),
                    });
                }

                let directory = process_directory(directory, process_index, process_count);
                directory.create_directory()?;
                checkpointable.save(&directory)?;

                // Loading uses this directory to identify the saved partition. An empty object store prefix vanishes.
                if !directory.is_directory()? {
                    return Err(CheckpointError::InvalidArgument {
                        message: format!("per-process state must write at least one file under `{directory}`"),
                    });
                }

                Ok(())
            }
        }
    }
}

impl<T: ?Sized + StatefulCheckpointable> CheckpointableLoader<&mut T> for StatefulHandler {
    type Output = ();

    fn load(&self, directory: &FileSystemPath, checkpointable: &mut T) -> Result<(), CheckpointError> {
        let path = match *self {
            Self::Replicated => directory.clone(),
            Self::PerProcess { process_index, process_count } => {
                validate_process_index(process_index, process_count)?;
                let path = process_directory(directory, process_index, process_count);
                if !path.is_directory()? {
                    return Err(CheckpointError::MissingCheckpoint {
                        message: format!("no state for process {process_index} of {process_count} in `{directory}`"),
                    });
                }
                path
            }
        };

        #[cfg(feature = "xla")]
        if let Some(broadcast) = directory.context().broadcast() {
            let mode = match *self {
                Self::Replicated => "replicated",
                Self::PerProcess { .. } if *self == Self::per_process(broadcast.processes()) => "per-process",
                Self::PerProcess { .. } => {
                    return Err(CheckpointError::InvalidArgument {
                        message: "stateful handler does not match the process restoring the checkpoint".into(),
                    });
                }
            };

            broadcast.check_request(directory, mode)?;

            // A cursor can use other handlers internally. Its files and even its read order can differ by process.
            return checkpointable.load(&path.with_context(&directory.context().with_broadcast(None)));
        }

        checkpointable.load(&path)
    }
}

/// Include the count because the same index can refer to a different shard when the number of processes changes.
fn process_directory(directory: &FileSystemPath, index: usize, count: usize) -> FileSystemPath {
    directory.join(format!("process-{index}-of-{count}"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::FileSystemError;

    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;
    use crate::{Checkpointables, Context, LocalProcessBarrier, SaveOptions, load_checkpointable};

    use super::*;

    /// Counter that stores its value as decimal text.
    #[derive(Debug, PartialEq)]
    struct Counter(u64);

    impl StatefulCheckpointable for Counter {
        fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            Ok(directory.join("counter").write(self.0.to_string().as_bytes())?)
        }

        fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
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
    fn test_stateful_handler_per_process() {
        let processes = MultiprocessingOptions::new(1, 3).unwrap();
        assert_eq!(
            StatefulHandler::per_process(&processes),
            StatefulHandler::PerProcess { process_index: 1, process_count: 3 },
        );
    }

    #[test]
    fn test_stateful_handler_save() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let handler = StatefulHandler::Replicated;
        let primary = MultiprocessingOptions::new(1, 2).unwrap().with_primary_process(Some(1)).unwrap();
        let secondary = MultiprocessingOptions::new(0, 2).unwrap().with_primary_process(Some(1)).unwrap();

        assert_eq!(handler.name(), "StatefulHandler");
        assert_eq!(handler.save(&directory, &Counter(7), &primary), Ok(()));

        // A secondary process must leave the primary's counter intact.
        assert_eq!(handler.save(&directory, &Counter(8), &secondary), Ok(()));
        assert_eq!(fs::read_to_string(temporary.path().join("counter")).unwrap(), "7");

        let missing = directory.join("missing");
        assert!(matches!(
            handler.save(&missing, &Counter(8), &primary),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. }))
                if path == missing.join("counter").to_string(),
        ));
    }

    #[test]
    fn test_stateful_handler_save_per_process() {
        let temporary = tempdir().unwrap();
        let path = FileSystemPath::from(temporary.path().join("step"));
        let barrier = Arc::new(LocalProcessBarrier::new(2));

        thread::scope(|scope| {
            for (index, position) in [(1, 7), (3, 12)] {
                let path = &path;
                let processes = MultiprocessingOptions::new(index, 4)
                    .unwrap()
                    .with_primary_process(Some(3))
                    .unwrap()
                    .with_participants([1, 3])
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                scope.spawn(move || {
                    let context = Context::without_handler().with_multiprocessing_options(processes);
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

        assert_eq!(path.join("loader/process-1-of-4/counter").read(), Ok(b"7".to_vec()));
        assert_eq!(path.join("loader/process-3-of-4/counter").read(), Ok(b"12".to_vec()));

        // Restoring with all four processes must never give an excluded process a participating loader's cursor.
        let excluded = StatefulHandler::per_process(&MultiprocessingOptions::new(0, 4).unwrap());
        let mut cursor = Counter(9);
        assert_eq!(
            load_checkpointable(&path, "loader", &excluded, &mut cursor),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("no state for process 0 of 4 in `{}`", path.join("loader")),
            }),
        );
        assert_eq!(cursor, Counter(9));
    }

    #[test]
    fn test_stateful_handler_save_mismatched_process() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let handler = StatefulHandler::PerProcess { process_index: 0, process_count: 2 };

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

    #[cfg(feature = "object-store")]
    #[test]
    fn test_stateful_handler_save_empty_process_directory() {
        struct EmptyState;

        impl StatefulCheckpointable for EmptyState {
            fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                let _ = directory;
                Ok(())
            }

            fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                let _ = directory;
                Ok(())
            }
        }

        // Publishing would leave no way to distinguish this process's state from a missing partition.
        let path = test_object_store_root().join("1");
        let context = Context::without_handler();
        let handler = StatefulHandler::per_process(context.multiprocessing_options());
        let entries = Checkpointables::new().with("loader", &handler, &EmptyState);
        assert_eq!(
            context.save_checkpointables(&path, &entries, &SaveOptions::new()),
            Err(CheckpointError::InvalidArgument {
                message: format!(
                    "per-process state must write at least one file under `{}`",
                    path.join("loader/process-0-of-1"),
                ),
            }),
        );
        assert_eq!(path.exists(), Ok(false));
    }

    #[test]
    fn test_stateful_handler_load() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let handler = StatefulHandler::Replicated;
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
    fn test_stateful_handler_load_invalid_process_index() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let mut counter = Counter(12);

        // Even a readable directory cannot make an out-of-range process index valid.
        let invalid = directory.join("process-3-of-2");
        invalid.create_directory().unwrap();
        Counter(7).save(&invalid).unwrap();
        let handler = StatefulHandler::PerProcess { process_index: 3, process_count: 2 };
        assert_eq!(
            handler.load(&directory, &mut counter),
            Err(CheckpointError::InvalidArgument {
                message: "process index 3 is not smaller than the process count 2".to_string(),
            }),
        );
        assert_eq!(counter, Counter(12));

        let handler = StatefulHandler::PerProcess { process_index: 0, process_count: 0 };
        assert_eq!(
            handler.load(&directory, &mut counter),
            Err(CheckpointError::InvalidArgument {
                message: "process index 0 is not smaller than the process count 0".to_string(),
            }),
        );
        assert_eq!(counter, Counter(12));
    }

    #[test]
    fn test_stateful_handler_load_changed_process_count() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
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
