#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg"
)]

//! Save and restore model parameters, data loader positions and other state on the host or on a device mesh.
//!
//! For a step-by-step introduction, read [Checkpointing][guide-checkpointing] in the [Ryft guide][guide].
//!
//! A [`Context`] pairs a handler for the `state` entry with the settings for publishing a checkpoint. [`Context::save`]
//! and [`Context::load`] use that handler. For example, choose [`JsonHandler`] to save a serializable training
//! configuration and load it as a [`serde_json::Value`]. Use [`ParameterizedHandler`] to save a model.
//!
//! To [manage a sequence of checkpoints](management), pass the context to a [`Checkpointer`]. You supply a step number
//! each time you save. The checkpointer keeps track of which steps you can restore.
//!
//! The default context stores each array by its path in a [`Parameterized`](ryft_core::Parameterized) structure.
//! To restore it, supply the same structure with an [`ArrayType`](ryft_core::ArrayType) in place of each array. Ryft
//! matches the paths to stored arrays and replaces each array type with the restored parameter. For example, you can
//! load a model saved during distributed training as a collection of host arrays on a laptop. Without the model
//! definition, [`Context::load_parameters`] gives you a map from the saved paths to those arrays.
//!
//! # Saving and Resuming a Run
//!
//! The state below pairs a vector of weights with a list of update counts, one per layer. This model has one layer.
//! Its weights have path `$.0` and its counter has path `$.1[0]`. After a round trip with `context.save` and
//! `context.load`, a [`Checkpointer`] saves three steps. We change only the counter so you can see which step
//! [`Checkpointer::load_async`] restores.
//!
//! ```rust
//! # use ryft_checkpoints::{Checkpointer, CheckpointerOptions, Context, LatestN, SaveOptions, StepMetadata};
//! # use ryft_core::{Array, ArrayType, DataType};
//! # #[cfg(feature = "safetensors")]
//! # fn main() -> Result<(), ryft_checkpoints::CheckpointError> {
//! let directory = tempfile::tempdir().unwrap();
//! let context = Context::default();
//! let mut state = (Array::vector(vec![1.0f32, 2.0])?, vec![Array::scalar(0u8)?]);
//! let structure = (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::scalar(DataType::U8)]);
//!
//! let path = directory.path().join("checkpoint");
//! context.save(&path, &state, &SaveOptions::new())?;
//! let saved = context.state_metadata(&path)?;
//! assert_eq!(context.load(&path, structure.clone())?, state);
//!
//! let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2));
//! let mut checkpointer = Checkpointer::new(directory.path().join("run"), context, options)?;
//! for step in 1u8..=3 {
//!     state.1[0] = Array::scalar(step)?;
//!     checkpointer.save(u64::from(step), &state, &SaveOptions::new())?;
//! }
//!
//! // The counter changed, but the parameter paths, shapes and data types stayed the same.
//! assert_eq!(checkpointer.state_metadata(3)?.metadata(), saved.metadata());
//! let mut response = checkpointer.load_async(None, structure)?;
//! assert_eq!(checkpointer.checkpoints().iter().map(StepMetadata::step).collect::<Vec<_>>(), [2, 3]);
//! let restored = response.result(None)?;
//! assert_eq!(restored.1[0], Array::scalar(3u8)?);
//! assert_eq!(restored, state);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "safetensors"))]
//! # fn main() {}
//! ```
//!
//! Passing `None` selects the latest saved step. While the worker reads the arrays, we can check which steps
//! [`LatestN`] kept. Passing `Some(2)` would restore the counter at 2. To keep the best steps by validation loss,
//! record the loss with [`SaveOptions::with_metrics`] and select it by name with [`BestN`].
//!
//! [`CheckpointerOptions`] lets you choose [when to save](management#choosing-when-to-save) separately from
//! [which checkpoints to keep](management#choosing-which-checkpoints-to-keep). Each saved step has its own directory
//! under `run`, named by [`StepNameFormat`]. [`StepMetadata`] describes one step, while [`RootMetadata`] applies to
//! the whole run.
//!
//! # What a Checkpoint Contains
//!
//! The call to `context.save` creates one named value, or _checkpointable_, called `state`. The example uses the
//! default [`Context`], available with the `safetensors` feature. It writes three files with the following structure:
//!
//! ```text
//! checkpoint/
//! ├── _CHECKPOINT_METADATA
//! └── state/
//!     ├── _METADATA
//!     └── parameters.safetensors
//! ```
//!
//! The weights and counter share one file. To see their paths, shapes and data types without reading the arrays,
//! call [`Context::state_metadata`]. Here the [`CheckpointableInspector`] is a [`ParameterizedHandler`]. It reads
//! [`ParameterizedMetadata`] from `state/_METADATA`, with one [`ParameterMetadata`] entry per parameter. Open
//! `parameters.safetensors` to get the [`ArrayDescriptor`] for each stored array, including its byte range.
//!
//! Use [`checkpointables_metadata`] to list the saved names and their handlers. It reads the
//! [`PersistedCheckpointMetadata`] in `_CHECKPOINT_METADATA`, which also records timestamps, metrics and custom
//! metadata. Pass a name and an inspector to [`checkpointable_metadata`] to inspect one entry. If you know it holds
//! a parameterized structure, [`parameterized_metadata`] needs only the checkpoint path and entry name. Use
//! [`Context::inspect_checkpointables`] to inspect several entries from one checkpoint record.
//!
//! Suppose you only need the weights for inference. By default, [`ParameterizedHandler`] expects a type
//! for every array, including the counter. To request the vector alone, pass [`ParameterizedOptions`] to
//! [`ParameterizedHandler::with_options`]. Set the [prefix](ParameterizedOptions::with_prefix) to `"$.0"`
//! and enable [partial loading](ParameterizedOptions::with_partial_load) to skip the counter. You can also
//! [map names](ParameterizedOptions::with_names) or
//! [convert data types](ParameterizedOptions::with_data_type_conversion).
//! Shapes must match unless you [supply a scalar](ParameterizedOptions::with_shape_adjustment) to pad or truncate
//! arrays of the same rank. An [`Importer`] can initialize missing layers or combine parameters from several sources.
//!
//! To save a training configuration alongside `state`, pair each value with a [`CheckpointableSaver`] in
//! [`Checkpointables`] and call [`Context::save_checkpointables`]. Use [`Context::handler`] for the model and
//! [`JsonHandler`] for the configuration. To restore one value, look up its name with [`checkpointables_metadata`] and
//! pass the corresponding [`CheckpointableLoader`] to [`load_checkpointable`]. Use [`Context::load_checkpointables`] to
//! read a group in one call. If every entry has its own handler, [`Context::without_handler`] lets you omit the
//! default.
//!
//! To resume reading a dataset without reopening connections, implement [`StatefulCheckpointable`] on your data loader.
//! Use [`StatefulHandler::PerProcess`] if each process reads a different shard or [`StatefulHandler::Replicated`] if
//! all processes share one cursor. Pass the handler to [`Context::new`] and restore the cursor into the existing loader
//! with `context.load(&path, &mut loader)`. See the [data loader example](handlers::stateful) and the
//! [`CheckpointableHandler`] contract in [`handlers`].
//!
//! ## Deriving a Mixed Checkpoint
//!
//! Derive [`Checkpointable`](derive@Checkpointable) to give each field a named entry. The default handler saves the
//! weights below. [`JsonHandler`] saves the step and reads it back as a `u64`. Supply one restore input for each
//! non-JSON field in declaration order. The generated request returns the complete struct.
//!
//! ```rust
//! # #[cfg(feature = "safetensors")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use ryft_checkpoints::{Checkpointable, Context, SaveOptions};
//! use ryft_core::{Array, ArrayType, DataType};
//!
//! #[derive(Checkpointable)]
//! #[checkpoint(crate = "ryft_checkpoints")]
//! struct TrainingState {
//!     weights: Array,
//!
//!     #[checkpoint(json)]
//!     step: u64,
//! }
//!
//! # let directory = tempfile::tempdir()?;
//! # let path = directory.path().join("step");
//! let context = Context::default();
//! let state = TrainingState { weights: Array::scalar(2f32)?, step: 7 };
//! context.save_checkpointables(&path, &state.checkpointables(&context), &SaveOptions::new())?;
//!
//! let request = TrainingState::checkpoint_loads(&context, ArrayType::scalar(DataType::F32));
//! let restored = context.load_checkpointables(&path, request)?;
//! assert_eq!(restored.weights, state.weights);
//! assert_eq!(restored.step, 7);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "safetensors"))]
//! # fn main() {}
//! ```
//!
//! With the `ryft` facade, import `ryft::Checkpointable` and omit the `crate` attribute. For a background save, pass
//! `state.into_checkpointables(&context)` to [`Context::save_checkpointables_async`]. A background load takes the
//! same request as a synchronous load, provided that the inputs, handlers and restored state are `Send` and `'static`.
//!
//! # When a Save Becomes Visible
//!
//! A [`FileSystemPath`](ryft_core::FileSystemPath) pairs the destination with a [`FileSystem`](ryft_core::FileSystem).
//! A [`Path`](std::path::Path), [`PathBuf`](std::path::PathBuf) or string selects
//! [`LocalFileSystem`](struct@ryft_core::LocalFileSystem). By default, it synchronizes each file before publication.
//! Use [`LocalFileSystem::with_synchronization`](ryft_core::LocalFileSystem::with_synchronization) to choose a
//! different policy. On file systems with atomic renames, Ryft writes to a temporary directory and renames it
//! when the checkpoint is complete (i.e., [`PublicationMode::Atomic`]).
//!
//! With the `object-store` feature, `ObjectStoreFileSystem` can write to S3, GCS, Azure Blob Storage and other stores
//! supported by [`object_store`](https://docs.rs/object_store). Here Ryft writes directly to the destination and
//! creates a commit file last ([`PublicationMode::CommitFile`]). Readers recognize both modes even if you override the
//! writer's default with [`Context::with_publication_mode`].
//!
//! With the `hugging-face` feature, `HuggingFaceFileSystem` reads and writes the files of a repository on the
//! [Hugging Face Hub](https://huggingface.co). By default, each save by a single process is one commit. Several
//! processes cannot save there together. The Hub keeps the files of every commit, even after you delete a checkpoint,
//! so object stores suit frequent saves better. You can also open the weights of a published model without downloading
//! the whole file.
//!
//! ```rust,no_run
//! # #[cfg(all(feature = "hugging-face", feature = "safetensors"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # use std::sync::Arc;
//! # use ryft_checkpoints::SafetensorsCheckpoint;
//! # use ryft_core::{FileSystemPath, HuggingFaceFileSystem};
//! let repository = HuggingFaceFileSystem::model("openai-community/gpt2")?;
//! let path = FileSystemPath::new(Arc::new(repository), "model.safetensors");
//! let checkpoint = SafetensorsCheckpoint::from_file_system_path(&path)?;
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "hugging-face", feature = "safetensors")))]
//! # fn main() {}
//! ```
//!
//! Use a fresh path if you need the previous checkpoint until the next save succeeds. Enabling
//! [`SaveOptions::with_overwrite`] can remove the old checkpoint before writing its replacement.
//!
//! To save one layer at a time, start a [session](Context::begin_save) and call [`CheckpointSession::save_parameters`]
//! with a different prefix for each layer. To replace or remove named entries, start with [`Context::begin_edit`].
//! Both publish all changes together when you call [`CheckpointSession::finalize`]. An in-place edit switches the
//! checkpoint record to a new generation. Readers that opened the old record keep their files until you explicitly
//! [clean up](Context::cleanup_generations) after they finish.
//!
//! # Saving and Loading in the Background
//!
//! To continue training while Ryft writes a checkpoint, pass ownership of the state to [`Context::save_async`]. To
//! start reading a checkpoint while you prepare the rest of a run, pass the loader's input to [`Context::load_async`].
//! Both return an [`AsyncResponse`]. Call [`AsyncResponse::result`] to collect the restored state or check that the
//! save succeeded. A timeout leaves the worker running. Dropping the response waits for the worker and discards its
//! result.
//!
//! For several named values, move their handlers and data into [`OwnedCheckpointables`] and call
//! [`Context::save_checkpointables_async`]. Pass a tuple of requests to [`Context::load_checkpointables_async`]
//! to read the entries from one checkpoint.
//!
//! A [`Checkpointer`] keeps the worker for [saves](Checkpointer::save_async) and
//! [deletions](Checkpointer::delete_async) so it can update the history. Call [`Checkpointer::wait`] to
//! collect the result. Background reads return their own [`AsyncResponse`]. You can request cancellation with
//! [`AsyncResponse::cancel`] or [`Checkpointer::cancel`]. Always collect the result to find out whether a save
//! published its checkpoint.
//!
//! Use [`Context::with_statistics_reporter`] to compare the time on the calling thread with the time until completion.
//! If workers compete for host memory, share a [`MemoryLimits`](ryft_core::MemoryLimits) value across them. Each save,
//! load or deletion has its own [`TransferContext`](ryft_core::TransferContext). Handlers can check for cancellation
//! through [`FileSystemPath::context`](ryft_core::FileSystemPath::context).
//!
//! With the `xla` feature, you can save a clone of the training state while the next step runs. The clone shares device
//! buffers with that step. Ryft skips buffer donation for shared arrays, so overlapping the two operations can increase
//! peak device memory usage.
//!
//! # Restoring on Different Devices
//!
//! A [`ParameterizedHandler`] pairs a [`ParameterHandler`] with an [`ArrayFormat`]. The default [`HostArrayHandler`]
//! restores host [`Array`](ryft_core::Array) values. With the `xla` feature, `XlaArrayHandler` reads the ranges needed
//! by the local devices according to the requested sharding. Even a shard larger than host memory can pass through
//! bounded buffers if the device supports partial uploads into dense row-major storage. Enabling `xla` adds `ryft-xla`
//! and `ryft-pjrt`. Use `XlaArrayHandler::with_saved_shardings` to reuse the recorded partitions on a compatible
//! logical mesh. Choose a new sharding when the axes change. Its platform features (e.g., `cuda-13` and `mps`) are
//! available under the same names and enable `xla`.
//!
//! Both parameter handlers can use the same storage formats. `SafetensorsFormat` writes one file per structure.
//! `IndexedSafetensorsFormat` groups arrays by writer and file size. With the `zarr` feature, `ZarrFormat` stores
//! a group of Zarr v3 arrays. Choose a chunk shape for each parameter to match the slices you read. Group several
//! chunks in one indexed storage shard to reduce the number of files. The `zstd` feature enables
//! `ZarrFormat::with_zstd` for independently compressed chunks.
//!
//! If several processes save one model together, give each process its role through
//! [`MultiprocessingOptions`] and use a shared [`ProcessBarrier`] such as `XlaProcessBarrier`. Select the
//! [participating processes](MultiprocessingOptions::with_participants) to cover every tile and include the primary.
//! Offer the same steps on every participant, including steps the primary might skip. The primary makes one decision
//! using preemption notices from all participants. With `XlaArrayHandler`, writers fill disjoint ranges on shared file
//! systems when the format permits it. They can also stream whole storage objects or stage tiles for assembly.
//! After losing a participant, stop the writers and restart with a fresh
//! [attempt identifier](MultiprocessingOptions::with_attempt_id). See [`multiprocessing`] for the protocol.
//!
//! # Recovering Between Durable Saves
//!
//! Use a [`MultiTierCheckpointer`] when the job can afford to write to nearby disks more often than to durable storage.
//! Each [snapshot](recovery) includes the model, optimizer and loader state for the same step. Ryft verifies the copies
//! before announcing the step. Enable [`SnapshotOptions::with_async_replication`] to resume training while Ryft copies
//! a borrowed local-only snapshot. To move staging and replication to a worker even when both tiers accept the step,
//! pass owned state to [`MultiTierCheckpointer::save_async`]. Call [`MultiTierCheckpointer::wait`] before shutdown.
//! On restart, [`MultiTierCheckpointer::recover`] checks the surviving copies and durable steps. Pass the returned
//! path to the same loaders you normally use.
//!
//! # Importing Released Weights
//!
//! Open a single safetensors file with `SafetensorsCheckpoint`, a set of shards with `IndexedSafetensorsCheckpoint`
//! or a Zarr group with `ZarrCheckpoint`. Each implements [`ArrayCheckpoint`], so you can inspect each
//! [`ArrayDescriptor`] without Ryft's checkpoint metadata. A [`Manifest`] can check the files and arrays against a
//! specific release.
//!
//! An [`Importer`] builds a parameterized structure from a checkpoint. You supply a function that turns each decoded
//! value into a parameter. For released weights, an importer can use [`ArraySpecification`] to map each parameter to
//! its checkpoint name and [`import_arrays`] to check the decoded arrays as it reads them. The [`codecs`] module
//! handles packed `NVFP4`, `MXFP8`, and `MXFP4` weights.
//!
//! # Exporting Models
//!
//! With the `safetensors` feature, use `Context::export` to write the parameters of a model with the names that other
//! libraries expect, or `Context::export_checkpoint` to convert an existing checkpoint. Both can upload the result to
//! the Hugging Face Hub as one commit. To write a standalone safetensors file, use `write_safetensors` or
//! `stream_safetensors`.
//!
//! [guide]: https://platanios.ai/ryft/
//! [guide-checkpointing]: https://platanios.ai/ryft/training/checkpointing.html

pub mod arrays;
pub mod codecs;
pub mod contexts;
pub mod errors;
pub mod formats;
pub mod handlers;
pub mod importers;
pub mod loading;
pub mod management;
pub mod manifests;
pub mod metadata;
pub mod multiprocessing;
pub mod paths;
pub mod recovery;
pub mod saving;
pub mod sessions;
pub mod statistics;
pub mod synchronization;

#[cfg(feature = "safetensors")]
pub mod exports;
#[cfg(feature = "safetensors")]
pub mod safetensors;

#[cfg(feature = "zarr")]
pub mod zarr;

#[cfg(feature = "xla")]
pub mod xla;

mod generations;
mod parts;
mod resizing;

pub use ryft_macros::Checkpointable;

pub use arrays::{ArrayCheckpoint, ArrayDescriptor, ArraySpecification};
pub use codecs::{CodecError, Nvfp4OuterScale};
pub use contexts::Context;
pub use errors::{CheckpointError, CustomCheckpointError};
pub use formats::{ArrayFormat, ShardWriter, WholeArrayWriter};
pub use handlers::{
    CheckpointableHandler, CheckpointableInspector, CheckpointableLoader, CheckpointableSaver, HostArrayHandler,
    JsonHandler, ParameterHandler, ParameterizedHandler, ParameterizedOptions, StatefulCheckpointable, StatefulHandler,
};
pub use importers::{Importer, import_arrays};
pub use loading::{
    CheckpointableInspections, CheckpointableLoads, checkpointable_metadata, checkpointables_metadata,
    load_checkpointable, parameterized_metadata,
};
pub use management::{
    AnyPreservationPolicy, AnySavePolicy, BestN, Checkpointer, CheckpointerOptions, ContinuousCheckpointingPolicy,
    CustomSteps, EveryNSeconds, EveryNSteps, EveryNStepsClosest, FixedIntervalPolicy, InitialSavePolicy,
    LatestDuration, LatestN, MetricMode, PreemptionCheckpointingPolicy, PreemptionSignal, PreservationPolicy,
    PreserveAll, RootMetadata, SaveDecisionContext, SaveDecisionPolicy, SpecificStepsPolicy, StepMetadata,
};
pub use manifests::{FileRecord, Manifest};
pub use metadata::{CheckpointMetadata, ParameterMetadata, ParameterizedMetadata, PersistedCheckpointMetadata};
pub use multiprocessing::{LocalProcessBarrier, MultiprocessingOptions, ProcessBarrier};
pub use paths::{CheckpointDirectory, PublicationMode, StepNameFormat};
pub use recovery::{MultiTierCheckpointer, SaveOutcome, SnapshotOptions};
pub use saving::{Checkpointable, Checkpointables, OwnedCheckpointables, STATE_CHECKPOINTABLE_NAME, SaveOptions};
pub use sessions::CheckpointSession;
pub use statistics::{CheckpointOperation, CheckpointOutcome, CheckpointStatistics};
pub use synchronization::{AsyncResponse, Cancellation};

#[cfg(feature = "safetensors")]
pub use exports::ExportOptions;
#[cfg(feature = "safetensors")]
pub use safetensors::{
    IndexedSafetensorsCheckpoint, IndexedSafetensorsFormat, SafetensorsCheckpoint, SafetensorsFormat,
    stream_safetensors, write_safetensors,
};

#[cfg(feature = "zarr")]
pub use zarr::{ZarrCheckpoint, ZarrFormat};

#[cfg(feature = "xla")]
pub use xla::{XlaArrayHandler, XlaProcessBarrier};

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(feature = "object-store")]
    use std::sync::Arc;

    #[cfg(feature = "zarr")]
    use std::thread::{self, ThreadId};

    #[cfg(feature = "object-store")]
    use object_store::memory::InMemory;

    use ryft_core::filesystems::read_buffer;
    use ryft_core::{
        DirectoryEntry, FileSystem, FileSystemError, FileWriter, ListingMode, LocalFileSystem, SeekableFileWriter,
        StorageLocation, TransferContext,
    };

    #[cfg(feature = "object-store")]
    use ryft_core::{FileSystemPath, ObjectStoreFileSystem};

    use super::*;

    /// Returns the path `run` under the `checkpoints` prefix of a fresh in-memory store.
    #[cfg(feature = "object-store")]
    pub(crate) fn test_object_store_root() -> FileSystemPath {
        let filesystem =
            ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("checkpoints").unwrap();
        FileSystemPath::new(Arc::new(filesystem), "run")
    }

    /// In-memory model repository shared by the checkpoint and model export tests.
    #[cfg(all(feature = "hugging-face", feature = "safetensors"))]
    pub(crate) mod hugging_face {
        use std::collections::BTreeMap;
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::{Arc, Mutex, MutexGuard};
        use std::thread::{self, JoinHandle};

        use base64::Engine;
        use base64::engine::general_purpose::STANDARD;
        use serde_json::{Value, json};

        use ryft_core::{FileSystemPath, HuggingFaceFileSystem};

        /// Contents of each file in a commit of the test repository.
        type RepositoryFiles = BTreeMap<String, Vec<u8>>;

        /// Model repository `team/model` on a local server that accepts small files in commits.
        pub(crate) struct TestRepository {
            /// Address of the HTTP server.
            address: SocketAddr,

            /// Files after each commit, starting with the empty repository.
            commits: Arc<Mutex<Vec<RepositoryFiles>>>,

            /// Thread that handles the requests until the repository is dropped.
            worker: Option<JoinHandle<()>>,
        }

        impl TestRepository {
            /// Starts a server with one empty commit.
            pub(crate) fn new() -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let address = listener.local_addr().unwrap();
                let commits = Arc::new(Mutex::new(vec![RepositoryFiles::new()]));
                let server_commits = Arc::clone(&commits);

                let worker = thread::spawn(move || {
                    for stream in listener.incoming() {
                        let mut stream = stream.unwrap();
                        let mut reader = BufReader::new(&stream);
                        let lines = reader.by_ref().lines().map_while(Result::ok);
                        let lines = lines.take_while(|line| !line.is_empty()).collect::<Vec<_>>();

                        // Dropping the repository wakes the listener with an empty connection.
                        let Some(request) = lines.first() else { break };
                        let target = request.split(' ').nth(1).unwrap();
                        let header = |name| lines.iter().find_map(|line| line.strip_prefix(name));
                        let mut body = vec![0; header("content-length: ").map_or(0, |length| length.parse().unwrap())];
                        reader.read_exact(&mut body).unwrap();

                        let path = target.split('?').next().unwrap();
                        let mut commits = server_commits.lock().unwrap();
                        let latest = commits.len() - 1;
                        let mut contents = if let Some(path) = path.strip_prefix("/team/model/resolve/") {
                            let (commit, path) = path.split_once('/').unwrap();
                            commits[commit.parse::<usize>().unwrap()][path].clone()
                        } else if let Some(commit) = path.strip_prefix("/api/models/team/model/tree/") {
                            let files = commits[commit.parse::<usize>().unwrap()].iter();
                            let files = files.map(|(path, bytes)| {
                                json!({ "type": "file", "path": path, "size": bytes.len(), "oid": "unused" })
                            });
                            json!(files.collect::<Vec<_>>()).to_string().into_bytes()
                        } else if path.ends_with("/preupload/main") {
                            let mut request = serde_json::from_slice::<Value>(&body).unwrap();
                            for file in request["files"].as_array_mut().unwrap() {
                                file["uploadMode"] = json!("regular");
                            }
                            request.to_string().into_bytes()
                        } else if path.ends_with("/commit/main") {
                            let mut files = commits[latest].clone();
                            for line in body.split(|byte| *byte == b'\n').skip(1).filter(|line| !line.is_empty()) {
                                let line = serde_json::from_slice::<Value>(line).unwrap();
                                let path = line["value"]["path"].as_str().unwrap().to_string();
                                if line["key"] == "file" {
                                    let content = line["value"]["content"].as_str().unwrap();
                                    files.insert(path, STANDARD.decode(content).unwrap());
                                } else {
                                    files.retain(|file, _| *file != path && !file.starts_with(&format!("{path}/")));
                                }
                            }
                            commits.push(files);
                            json!({ "commitOid": (latest + 1).to_string() }).to_string().into_bytes()
                        } else {
                            json!({ "sha": latest.to_string() }).to_string().into_bytes()
                        };

                        // Let the test inspect the commits as soon as it receives the response.
                        drop(commits);

                        let mut status = "200 OK";
                        if let Some((first, last)) = header("range: bytes=").and_then(|range| range.split_once('-')) {
                            contents = contents[first.parse().unwrap()..=last.parse().unwrap()].to_vec();
                            status = "206 Partial Content";
                        }

                        let size = contents.len();
                        write!(stream, "HTTP/1.1 {status}\r\nconnection: close\r\ncontent-length: {size}\r\n\r\n")
                            .unwrap();
                        stream.write_all(&contents).unwrap();
                    }
                });

                Self { address, commits, worker: Some(worker) }
            }

            /// Returns the root of the repository on its main branch.
            pub(crate) fn root(&self) -> FileSystemPath {
                let endpoint = format!("http://{}", self.address);
                let repository = HuggingFaceFileSystem::model("team/model").unwrap().with_endpoint(&endpoint).unwrap();
                FileSystemPath::new(Arc::new(repository), "")
            }

            /// Returns the files in each commit, in order.
            pub(crate) fn commits(&self) -> MutexGuard<'_, Vec<RepositoryFiles>> {
                self.commits.lock().unwrap()
            }
        }

        impl Drop for TestRepository {
            fn drop(&mut self) {
                // Close an empty connection to wake the listener. A failing test may already have lost the server.
                if let Err(error) = TcpStream::connect(self.address)
                    && !thread::panicking()
                {
                    panic!("cannot stop the test server: {error}");
                }

                let result = self.worker.take().unwrap().join();
                if !thread::panicking() {
                    result.unwrap();
                }
            }
        }
    }

    /// Records reads and simulates failures after writes and during deletion. It inherits the default rejection of
    /// conditional writes. With the `zarr` feature it also records which threads write each file.
    #[derive(Debug, Default)]
    pub(crate) struct RecordingFileSystem {
        /// Number of whole files requested, including checkpoint metadata.
        whole_read_count: AtomicUsize,

        /// Byte ranges in the order the file system received the requests.
        reads: Mutex<Vec<(PathBuf, Range<u64>)>>,

        /// Whole-file writes and the threads that issued them.
        #[cfg(feature = "zarr")]
        writes: Mutex<Vec<(PathBuf, ThreadId)>>,

        /// Path suffix of a write that fails after creating a file or directory.
        failing_write: Option<&'static str>,

        /// Path suffix whose range reads request an impossible buffer size.
        failed_allocation: Option<&'static str>,

        /// Path suffix whose range reads simulate corruption without changing the size on disk.
        corrupt_read: Option<&'static str>,

        /// Path suffix of the next directory removal to interrupt after deleting its state.
        interrupted_removal: Mutex<Option<&'static str>>,
    }

    impl RecordingFileSystem {
        /// Fails writes to paths ending in `suffix` once the file or directory is visible.
        pub(crate) fn with_failing_write(mut self, suffix: &'static str) -> Self {
            self.failing_write = Some(suffix);
            self
        }

        /// Exercises allocation failure without exhausting host memory.
        pub(crate) fn with_failed_allocation(mut self, suffix: &'static str) -> Self {
            self.failed_allocation = Some(suffix);
            self
        }

        /// Flips the first bit returned from a matching file to exercise replica verification.
        pub(crate) fn with_corrupt_read(mut self, suffix: &'static str) -> Self {
            self.corrupt_read = Some(suffix);
            self
        }

        /// Fails the first removal of a directory ending in `suffix` just after deleting its `state` subdirectory.
        pub(crate) fn with_interrupted_removal(mut self, suffix: &'static str) -> Self {
            self.interrupted_removal = Mutex::new(Some(suffix));
            self
        }

        /// Returns the number of reads of entire files since the file system was created.
        pub(crate) fn whole_read_count(&self) -> usize {
            self.whole_read_count.load(Ordering::Relaxed)
        }

        /// Drains the log of byte range requests, including the path of each file.
        pub(crate) fn take_reads(&self) -> Vec<(PathBuf, Range<u64>)> {
            std::mem::take(&mut *self.reads.lock().unwrap())
        }

        /// Drains the log of writes of entire files, including the thread that issued each write.
        #[cfg(feature = "zarr")]
        pub(crate) fn take_writes(&self) -> Vec<(PathBuf, ThreadId)> {
            std::mem::take(&mut *self.writes.lock().unwrap())
        }

        /// Reports a disk space error after the file or directory becomes visible.
        fn validate_write(&self, path: &Path) -> Result<(), FileSystemError> {
            if self.failing_write.is_some_and(|failing_write| path.ends_with(failing_write)) {
                return Err(FileSystemError::Io { path: path.display().to_string(), message: "full".to_string() });
            }
            Ok(())
        }
    }

    impl FileSystem for RecordingFileSystem {
        fn supports_atomic_renames(&self) -> bool {
            true
        }

        fn supports_shared_writes(&self) -> bool {
            true
        }

        fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
            LocalFileSystem.storage_location(path)
        }

        fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
            LocalFileSystem.exists(path)
        }

        fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
            LocalFileSystem.is_directory(path)
        }

        fn is_symlink(&self, path: &Path) -> Result<bool, FileSystemError> {
            LocalFileSystem.is_symlink(path)
        }

        fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
            LocalFileSystem.list(path, mode)
        }

        fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
            LocalFileSystem.create_directory(path)?;
            self.validate_write(path)
        }

        fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
            if self.interrupted_removal.lock().unwrap().take_if(|suffix| path.ends_with(*suffix)).is_some() {
                LocalFileSystem.remove(&path.join(STATE_CHECKPOINTABLE_NAME))?;
                return Err(FileSystemError::Io {
                    path: path.display().to_string(),
                    message: "interrupted removal".to_string(),
                });
            }
            LocalFileSystem.remove(path)
        }

        fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
            LocalFileSystem.rename(from, to)?;
            self.validate_write(to)
        }

        fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
            self.whole_read_count.fetch_add(1, Ordering::Relaxed);
            LocalFileSystem.read(path)
        }

        fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
            self.reads.lock().unwrap().push((path.to_path_buf(), range.clone()));
            if self.failed_allocation.is_some_and(|suffix| path.ends_with(suffix)) {
                return read_buffer(path.display(), usize::MAX);
            }
            let mut bytes = LocalFileSystem.read_range(path, range)?;
            if self.corrupt_read.is_some_and(|suffix| path.ends_with(suffix))
                && let Some(first) = bytes.first_mut()
            {
                *first ^= 1;
            }
            Ok(bytes)
        }

        fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
            LocalFileSystem.size(path)
        }

        fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
            LocalFileSystem.write(path, bytes, context)?;
            self.validate_write(path)?;
            #[cfg(feature = "zarr")]
            self.writes.lock().unwrap().push((path.to_path_buf(), thread::current().id()));
            Ok(())
        }

        fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
            LocalFileSystem.writer(path, context)
        }

        fn shared_writer(
            &self,
            path: &Path,
            context: &TransferContext,
        ) -> Result<Box<dyn SeekableFileWriter>, FileSystemError> {
            LocalFileSystem.shared_writer(path, context)
        }
    }
}
