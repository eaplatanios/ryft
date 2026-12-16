#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg"
)]

//! Checkpoints for Ryft parameter structures.
//!
//! A checkpoint stores a [`Parameterized`](ryft_core::Parameterized) structure by giving each leaf a name and writing
//! it as a host [`Array`](ryft_core::Array). By default, `ryft-core` is the only Ryft dependency. The storage format is
//! independent of the backend that computes with the values.
//!
//!   - [`contexts`] configures saving and loading ([`Context`], [`ParameterizedOptions`], [`ArrayFormat`]).
//!   - [`saving`] saves checkpoints atomically, synchronously or on a background thread ([`save()`], [`save_async`],
//!     [`save_checkpointables`], [`SaveOptions`], [`Checkpointables`]).
//!   - [`loading`] loads checkpoints and reads their metadata ([`load()`], [`load_checkpointable`], [`metadata()`],
//!     [`checkpointables_metadata`]).
//!   - [`synchronization`] waits for operations that run on background threads ([`AsyncResponse`]).
//!   - [`handlers`] saves and loads the checkpointables of a checkpoint ([`CheckpointableHandler`],
//!     [`CheckpointableSaver`], [`CheckpointableLoader`], [`StatefulCheckpointable`], [`ParameterizedHandler`],
//!     [`LeafHandler`], [`ArrayLeafHandler`], [`JsonHandler`], [`StatefulHandler`]).
//!   - [`training`] keeps the step checkpoints of a training run in one root directory, deciding when to save and which
//!     checkpoints to keep ([`training::Checkpointer`], [`training::CheckpointerOptions`],
//!     [`training::CheckpointMetadata`], [`training::RootMetadata`], and the policies of
//!     [`training::save_decision_policies`] and [`training::preservation_policies`]).
//!   - [`metadata`](mod@metadata) describes checkpoints and saved parameter structures ([`CheckpointMetadata`],
//!     [`StepMetadata`], [`ParameterizedMetadata`], [`LeafMetadata`]).
//!   - [`paths`] names step directories, finalizes checkpoint directories atomically, and deletes checkpoints
//!     ([`StepNameFormat`], [`Atomicity`], [`delete`]).
//!   - [`arrays`] describes named arrays on durable storage and reads them ([`Checkpoint`], [`ArrayDescriptor`],
//!     [`ArraySpecification`]).
//!   - [`filesystems`] abstracts the storage that checkpoints live in ([`FileSystem`], [`CheckpointPath`],
//!     [`LocalFileSystem`], and, with the `object-store` feature, `ObjectStoreFileSystem`).
//!   - [`formats`] abstracts the storage format of the arrays of one checkpointable ([`ArrayFormat`]).
//!   - `safetensors` reads and writes the safetensors file format (`SafetensorsCheckpoint`, `SafetensorsFormat`,
//!     `write_safetensors`, `stream_safetensors`). It requires the `safetensors` feature, which is enabled by default.
//!   - `zarr` stores the arrays of a checkpointable as a Zarr version 3 group (`ZarrFormat`, `ZarrCheckpoint`). It
//!     requires the `zarr` feature.
//!   - `xla` restores local shards onto XLA devices, saves arrays split across processes (`XlaLeafHandler`),
//!     and synchronizes the processes of a distributed XLA runtime that save one checkpoint together
//!     (`XlaProcessBarrier`). It requires the `xla` feature, which adds a dependency on `ryft-xla`. The platform
//!     features of `ryft-xla` (e.g., `cuda-13` and `mps`) are forwarded under the same names and enable `xla`.
//!   - [`multiprocessing`] coordinates the processes that save one checkpoint together ([`MultiprocessingOptions`],
//!     [`ProcessBarrier`]).
//!   - [`codecs`] decodes and encodes the packed block-scaled formats that released checkpoints store (i.e., `NVFP4`
//!     and `MXFP8`).
//!   - [`manifests`] pins the files and arrays of released checkpoints ([`Manifest`]).
//!   - [`importers`] defines how model code maps a checkpoint that another system wrote to its parameters
//!     ([`Importer`], [`import_arrays`]).
//!
//! # Saving and Loading
//!
//! [`save()`] writes a parameter structure of host arrays. To restore it with [`load()`], supply the same structure
//! with an [`ArrayType`](ryft_core::ArrayType) in place of each array. In this example a [`training::Checkpointer`]
//! saves three steps and keeps the latest two.
//!
//! ```rust
//! # #[cfg(feature = "safetensors")]
//! # fn main() -> Result<(), ryft_checkpoints::CheckpointError> {
//! use ryft_checkpoints::training::{Checkpointer, CheckpointerOptions, LatestN};
//! use ryft_checkpoints::{Context, SaveOptions, load, save};
//! use ryft_core::{Array, ArrayType, DataType};
//!
//! let directory = tempfile::tempdir().unwrap();
//! let context = Context::default();
//! let state = (Array::vector(vec![1.0f32, 2.0])?, vec![Array::scalar(3u8)?]);
//! let abstract_state = (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::scalar(DataType::U8)]);
//!
//! save(directory.path().join("checkpoint"), &state, &SaveOptions::new(), &context)?;
//! assert_eq!(load(directory.path().join("checkpoint"), abstract_state.clone(), &context)?, state);
//!
//! let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2));
//! let mut checkpointer = Checkpointer::new(directory.path().join("run"), context, options)?;
//! for step in 1..=3 {
//!     checkpointer.save(step, &state, &SaveOptions::new())?;
//! }
//!
//! assert_eq!(checkpointer.checkpoints().iter().map(|checkpoint| checkpoint.step()).collect::<Vec<_>>(), [2, 3]);
//! assert_eq!(checkpointer.load(None, abstract_state)?, state);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "safetensors"))]
//! # fn main() {}
//! ```
//!
//! A checkpoint is a directory of named checkpointables. [`save()`] writes the single checkpointable `state`, and
//! [`save_checkpointables`] writes any number of them, each with the [`CheckpointableSaver`] that [`Checkpointables`]
//! binds it to (e.g., a [`JsonHandler`] for a training configuration next to the parameters).
//!
//! # Storage and Atomicity
//!
//! A [`CheckpointPath`] pairs a path with the [`FileSystem`] that stores the checkpoint. Local paths (e.g., [`Path`]s,
//! [`PathBuf`]s, and strings) convert to checkpoint paths on the [`LocalFileSystem`]. With the `object-store` feature,
//! `ObjectStoreFileSystem` stores checkpoints in S3, GCS, Azure Blob Storage, or any other store supported by the
//! [`object_store`](https://docs.rs/object_store) crate.
//!
//! Readers recognize checkpoints published in either mode. On file systems with atomic renames, the writer renames a
//! completed temporary directory to its final name ([`Atomicity::Rename`]). On object stores, it writes in place and
//! creates a commit file last ([`Atomicity::CommitFile`]). [`Context::with_atomicity`] overrides the default.
//! Overwriting removes the previous checkpoint before the new one is ready (see [`save_checkpointables`]).
//!
//! The [`LocalFileSystem`] synchronizes each file before finalization. `SafetensorsFormat` writes all the arrays of a
//! checkpointable to one file. `ZarrFormat` writes metadata and chunks separately and can write several files
//! concurrently. It supports uncompressed Zarr version 3 arrays with a regular chunk grid, without OCDBT or sharded
//! chunks.
//!
//! # Restoring State and Coordinating Saves
//!
//! Pass a [`Context`] explicitly to [`save()`] and [`load()`]. Each save writes the complete structure. To restore a
//! subset of its leaves, use [`ParameterizedOptions::with_partial_load`]. Shapes must match exactly. To load another
//! named value, pass its loader to [`load_checkpointable`]. For external safetensors files, use `SafetensorsCheckpoint`
//! with the [`importers`] module.
//!
//! With `XlaLeafHandler`, each process reads only the ranges needed by the devices it addresses. The requested
//! sharding determines those ranges for both safetensors and Zarr. Host buffers hold bounded chunks, even when one
//! shard is larger than host memory, provided the device supports partial uploads into dense row-major storage.
//!
//! [`save_async`] moves the state to a background thread. Once started, the save runs to completion. Loading, deletion,
//! and saving several named values together are synchronous. Training metrics live in [`StepMetadata`], where policies
//! such as [`training::BestN`] can select a metric by name.
//!
//! Processes saving together must agree on the steps, global arrays and format options. With `XlaLeafHandler`, they
//! write disjoint ranges directly on shared file systems. On object stores they stream aligned Zarr chunks directly
//! and stage the other arrays. A failed save can leave the processes out of sync, so end the job after such a failure.
//! See [`multiprocessing`] for the coordination protocol.
//!
//! [`Path`]: std::path::Path
//! [`PathBuf`]: std::path::PathBuf

pub mod arrays;
pub mod codecs;
pub mod contexts;
pub mod errors;
pub mod filesystems;
pub mod formats;
pub mod handlers;
pub mod importers;
pub mod loading;
pub mod manifests;
pub mod metadata;
pub mod multiprocessing;
pub mod paths;
pub mod saving;
pub mod synchronization;
pub mod training;

#[cfg(feature = "safetensors")]
pub mod safetensors;

#[cfg(feature = "xla")]
pub mod xla;

#[cfg(feature = "zarr")]
pub mod zarr;

pub use arrays::{ArrayDescriptor, ArraySpecification, Checkpoint};
pub use codecs::{CodecError, Nvfp4OuterScale, Nvfp4ScaleSelection};
pub use contexts::{Context, ParameterizedOptions};
pub use errors::CheckpointError;
#[cfg(feature = "object-store")]
pub use filesystems::ObjectStoreFileSystem;
pub use filesystems::{CheckpointPath, FileReader, FileSystem, FileWriter, LocalFileSystem, SharedFileWriter};
pub use formats::{ArrayFormat, ShardWriter};
pub use handlers::{
    ArrayLeafHandler, CheckpointableHandler, CheckpointableLoader, CheckpointableSaver, JsonHandler, LeafHandler,
    ParameterizedHandler, StatefulCheckpointable, StatefulHandler,
};
pub use importers::{Importer, import_arrays};
pub use loading::{checkpointables_metadata, load, load_checkpointable, metadata};
pub use manifests::{ArrayRecord, FileRecord, Manifest};
pub use metadata::{CheckpointMetadata, LeafMetadata, ParameterizedMetadata, StepMetadata};
pub use multiprocessing::{LocalProcessBarrier, MultiprocessingOptions, ProcessBarrier};
pub use paths::{Atomicity, StepNameFormat, delete};
#[cfg(feature = "safetensors")]
pub use safetensors::{SafetensorsCheckpoint, SafetensorsFormat, stream_safetensors, write_safetensors};
pub use saving::{Checkpointables, STATE_CHECKPOINTABLE_NAME, SaveOptions, save, save_async, save_checkpointables};
pub use synchronization::AsyncResponse;
#[cfg(feature = "xla")]
pub use xla::{XlaLeafHandler, XlaProcessBarrier};
#[cfg(feature = "zarr")]
pub use zarr::{ZarrCheckpoint, ZarrFormat};

// TODO(eaplatanios): Review this module.

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    #[cfg(feature = "zarr")]
    use std::thread::{self, ThreadId};

    use super::*;

    /// Local file system that can interrupt publication and deletion, and records file access.
    #[derive(Debug, Default)]
    pub(crate) struct RecordingFileSystem {
        /// Reads of byte ranges, in issue order.
        reads: Mutex<Vec<(PathBuf, Range<u64>)>>,

        /// Whole-file writes and the threads that issued them.
        #[cfg(feature = "zarr")]
        writes: Mutex<Vec<(PathBuf, ThreadId)>>,

        /// Path suffix of a write that fails after creating the file.
        failing_write: Option<&'static str>,

        /// Path suffix of the next directory removal to interrupt after deleting its state.
        interrupted_removal: Mutex<Option<&'static str>>,
    }

    impl RecordingFileSystem {
        /// Makes writes whose paths end in `suffix` fail after the file has become visible.
        pub(crate) fn with_failing_write(mut self, suffix: &'static str) -> Self {
            self.failing_write = Some(suffix);
            self
        }

        /// Interrupts the first removal of a directory whose path ends in `suffix`.
        pub(crate) fn with_interrupted_removal(mut self, suffix: &'static str) -> Self {
            self.interrupted_removal = Mutex::new(Some(suffix));
            self
        }

        /// Returns the byte ranges read since the last call.
        #[cfg(any(feature = "zarr", all(feature = "xla", feature = "safetensors")))]
        pub(crate) fn take_reads(&self) -> Vec<(PathBuf, Range<u64>)> {
            std::mem::take(&mut *self.reads.lock().unwrap())
        }

        /// Returns the files written since the last call and the threads that wrote them.
        #[cfg(feature = "zarr")]
        pub(crate) fn take_writes(&self) -> Vec<(PathBuf, ThreadId)> {
            std::mem::take(&mut *self.writes.lock().unwrap())
        }
    }

    impl FileSystem for RecordingFileSystem {
        fn supports_atomic_rename(&self) -> bool {
            true
        }

        fn supports_shared_writes(&self) -> bool {
            true
        }

        fn exists(&self, path: &Path) -> Result<bool, CheckpointError> {
            LocalFileSystem.exists(path)
        }

        fn is_directory(&self, path: &Path) -> Result<bool, CheckpointError> {
            LocalFileSystem.is_directory(path)
        }

        fn is_symlink(&self, path: &Path) -> Result<bool, CheckpointError> {
            LocalFileSystem.is_symlink(path)
        }

        fn list(&self, path: &Path) -> Result<Vec<String>, CheckpointError> {
            LocalFileSystem.list(path)
        }

        fn create_directory(&self, path: &Path) -> Result<(), CheckpointError> {
            LocalFileSystem.create_directory(path)
        }

        fn remove(&self, path: &Path) -> Result<(), CheckpointError> {
            if self.interrupted_removal.lock().unwrap().take_if(|suffix| path.ends_with(*suffix)).is_some() {
                LocalFileSystem.remove(&path.join(STATE_CHECKPOINTABLE_NAME))?;
                return Err(CheckpointError::Io {
                    path: path.display().to_string(),
                    message: "interrupted removal".to_string(),
                });
            }
            LocalFileSystem.remove(path)
        }

        fn rename(&self, from: &Path, to: &Path) -> Result<(), CheckpointError> {
            LocalFileSystem.rename(from, to)
        }

        fn read(&self, path: &Path) -> Result<Vec<u8>, CheckpointError> {
            LocalFileSystem.read(path)
        }

        fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
            self.reads.lock().unwrap().push((path.to_path_buf(), range.clone()));
            LocalFileSystem.read_range(path, range)
        }

        fn size(&self, path: &Path) -> Result<u64, CheckpointError> {
            LocalFileSystem.size(path)
        }

        fn write(&self, path: &Path, bytes: &[u8]) -> Result<(), CheckpointError> {
            LocalFileSystem.write(path, bytes)?;
            if self.failing_write.is_some_and(|failing_write| path.ends_with(failing_write)) {
                return Err(CheckpointError::Io { path: path.display().to_string(), message: "full".to_string() });
            }
            #[cfg(feature = "zarr")]
            self.writes.lock().unwrap().push((path.to_path_buf(), thread::current().id()));
            Ok(())
        }

        fn writer(&self, path: &Path) -> Result<Box<dyn FileWriter>, CheckpointError> {
            LocalFileSystem.writer(path)
        }

        fn shared_writer(&self, path: &Path) -> Result<Box<dyn SharedFileWriter>, CheckpointError> {
            LocalFileSystem.shared_writer(path)
        }
    }
}
