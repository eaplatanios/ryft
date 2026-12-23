//! Export models so that other libraries can load them.
//!
//! [`Context::export`] writes the parameters of a model as Safetensors files with the names that `transformers` and
//! similar libraries look for. The result is not a Ryft checkpoint, so [`Context::load`] cannot read it. Open it like
//! any other [released weights](crate#importing-released-weights) instead.
//!
//! ```rust
//! # use ryft_checkpoints::{ArrayCheckpoint, Context, ExportOptions, SafetensorsCheckpoint};
//! # use ryft_core::{Array, Parameter, Parameterized};
//! # use ryft_macros::Parameterized;
//! #[derive(Clone, Parameterized)]
//! # #[ryft(crate = "ryft_core")]
//! struct Layer<P: Parameter> {
//!     kernel: P,
//!     bias: P,
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let root = tempfile::tempdir()?;
//! # let path = root.path().join("model");
//! let model = vec![Layer { kernel: Array::matrix(1, 2, vec![0.5f32, 2.])?, bias: Array::vector(vec![1f32])? }];
//! let options = ExportOptions::new()
//!     .with_names(|path| {
//!         let name = ExportOptions::default_name(path);
//!         Some(format!("model.layers.{}", name.replace("kernel", "weight")))
//!     })
//!     .with_file("config.json", r#"{"model_type": "linear"}"#);
//! Context::default().export(&path, &model, &options)?;
//!
//! let exported = SafetensorsCheckpoint::open(path.join("model.safetensors"))?;
//! assert_eq!(exported.read("model.layers.0.weight")?, model[0].kernel);
//! assert_eq!(exported.read("model.layers.0.bias")?, model[0].bias);
//! # Ok(())
//! # }
//! ```
//!
//! [`Context::export_checkpoint`] does the same with an existing checkpoint, without loading the whole model.
//!
//! # Uploading to the Hugging Face Hub
//!
//! With the `hugging-face` feature, pass a path of a `HuggingFaceFileSystem`. The export creates one commit and
//! removes the weights of an earlier export from the same directory. All other files stay, such as the model card.
//! The arrays go directly to the Hub, without a copy on the local disk:
//!
//! ```rust,no_run
//! # #[cfg(feature = "hugging-face")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # use std::sync::Arc;
//! # use ryft_checkpoints::{Context, ExportOptions};
//! # use ryft_core::{Array, FileSystemPath, HuggingFaceFileSystem, RepositoryVisibility};
//! # let model = Array::scalar(1f32)?;
//! let repository = HuggingFaceFileSystem::model("team/model")?.with_token_from_environment()?;
//! repository.create_repository(RepositoryVisibility::Private)?;
//! let path = FileSystemPath::new(Arc::new(repository), "");
//! Context::default().export(path, &model, &ExportOptions::new())?;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "hugging-face"))]
//! # fn main() {}
//! ```
//!
//! # Exporting From Several Processes
//!
//! Only the primary process of the [`MultiprocessingOptions`] writes the files, so its devices must hold all parts of
//! every parameter. The other processes return immediately. If the parts are spread over several processes, save a
//! checkpoint to storage that all of them share and let one process export that checkpoint.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::{Debug, Formatter};
use std::io::Write;
use std::sync::Arc;

use ryft_core::{Array, FileSystemPath, ParameterPath, ParameterPathSegment, Parameterized};

use crate::formats::read_array_range;
use crate::{
    ArrayCheckpoint, ArrayFormat, ArraySpecification, CheckpointError, CheckpointOperation, Context,
    IndexedSafetensorsFormat, MultiprocessingOptions, ParameterHandler, ParameterizedHandler, WholeArrayWriter,
};

/// Largest part of an array to hold in memory while copying a checkpoint.
const CHUNK_BYTE_SIZE: usize = 64 * 1024 * 1024;

/// Options for [`Context::export`] and [`Context::export_checkpoint`].
#[derive(Clone)]
pub struct ExportOptions {
    /// Returns the name of the array for each parameter, or [`None`] to leave out the parameter.
    names: Arc<dyn Fn(&ParameterPath) -> Option<String> + Send + Sync>,

    /// Target payload size of each file with weights.
    file_byte_size: u64,

    /// Contents of the additional files by their paths in the exported directory.
    files: BTreeMap<String, Vec<u8>>,
}

impl ExportOptions {
    /// Exports all parameters under their [default names](Self::default_name), in files of at most five billion bytes
    /// and without additional files.
    pub fn new() -> Self {
        Self {
            names: Arc::new(|path| Some(Self::default_name(path))),
            file_byte_size: IndexedSafetensorsFormat::new().shard_byte_size(),
            files: BTreeMap::new(),
        }
    }

    /// Sets the function that returns the name of the array for each parameter. Return the names that the other library
    /// uses for the same model. Return [`None`] to leave out a parameter, such as the state of an optimizer.
    pub fn with_names<N: 'static + Send + Sync + Fn(&ParameterPath) -> Option<String>>(mut self, names: N) -> Self {
        self.names = Arc::new(names);
        self
    }

    /// Sets the number of bytes after which the weights continue in another file. An array never spans several files,
    /// so a larger one gets a file of its own. If all arrays fit into one file, its name is `model.safetensors`.
    /// Otherwise, the files have numbers and `model.safetensors.index.json` lists the arrays in each of them.
    pub fn with_file_byte_size(mut self, file_byte_size: u64) -> Self {
        self.file_byte_size = file_byte_size;
        self
    }

    /// Adds a file with the given `contents`, such as `config.json`, the files of the tokenizer or the model card in
    /// `README.md`. The `path` is relative to the exported directory.
    pub fn with_file<N: Into<String>, C: Into<Vec<u8>>>(mut self, path: N, contents: C) -> Self {
        self.files.insert(path.into(), contents.into());
        self
    }

    /// Returns the names of all segments in `path`, separated by periods. For example, the path `$.layers[2].weight`
    /// becomes `layers.2.weight`, which matches the names that PyTorch gives to the parameters of nested modules.
    pub fn default_name(path: &ParameterPath) -> String {
        let segments = path.segments().map(|segment| match segment {
            ParameterPathSegment::Field(name) | ParameterPathSegment::Variant(name) => name.to_string(),
            ParameterPathSegment::TupleIndex(index) | ParameterPathSegment::Index(index) => index.to_string(),
            ParameterPathSegment::Key(key) => key.trim_matches('"').to_string(),
        });
        segments.collect::<Vec<_>>().join(".")
    }

    /// Writes all files to `path` and publishes them. Uses `write` for the weights.
    fn write_files(
        &self,
        path: FileSystemPath,
        write: impl FnOnce(&FileSystemPath) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        // A publication that does not rename a directory adds its files to the existing ones.
        let filesystem = path.filesystem();
        let is_atomic = filesystem.supports_publications();
        let is_merged = is_atomic && !filesystem.supports_atomic_renames();
        if !is_merged && path.exists()? {
            return Err(CheckpointError::ExistingCheckpoint { path: path.to_string() });
        }

        let publication = if is_atomic {
            Some(path.publication()?)
        } else {
            path.create_directory()?;
            None
        };
        let directory = publication.as_ref().map_or(&path, |publication| publication.directory());

        // Libraries could otherwise load the old weights, for example if they had fewer files.
        if is_merged && directory.exists()? {
            for name in directory.list()?.iter().filter(|name| IndexedSafetensorsFormat::is_exported_file(name)) {
                directory.join(name).remove()?;
            }
        }

        write(directory)?;
        for (name, contents) in &self.files {
            let file = directory.join(name);
            if let Some(parent) = file.parent()
                && parent.path() != directory.path()
            {
                parent.create_directory()?;
            }
            file.write(contents)?;
        }

        Ok(publication.map_or(Ok(()), |publication| publication.finish())?)
    }

    /// Returns the format for arrays that should get the given `names`, in the order of the arrays.
    fn format(&self, names: Vec<String>) -> Result<ExportFormat, CheckpointError> {
        if names.is_empty() {
            return Err(CheckpointError::InvalidArgument { message: "there are no parameters to export".to_string() });
        }
        let files = IndexedSafetensorsFormat::new().with_shard_byte_size(self.file_byte_size);
        Ok(ExportFormat { files, names })
    }
}

impl Default for ExportOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Debug for ExportOptions {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExportOptions")
            .field("file_byte_size", &self.file_byte_size)
            .field("files", &self.files.keys())
            .finish_non_exhaustive()
    }
}

impl<H: ParameterHandler> Context<ParameterizedHandler<H>> {
    /// Writes `parameters` to `path` in the layout that other libraries expect from a model. See the [module
    /// documentation](self) for an example. The format of the handler has no effect because the result always consists
    /// of Safetensors files.
    ///
    /// All files become visible together. Object stores cannot do this. There, each file becomes visible as soon as it
    /// is complete, and the files stay in place after a failure.
    ///
    /// # Parameters
    ///
    ///   - `path`: Directory for the files. It must not exist yet, except on the Hugging Face Hub.
    ///   - `parameters`: Parameters of the model. Pass only the model and not the rest of the training state, or leave
    ///     out the other parameters with [`ExportOptions::with_names`].
    ///   - `options`: Names of the arrays, sizes of the files and additional files.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::ExistingCheckpoint`] if the directory exists, [`CheckpointError::InvalidArgument`]
    /// if there is nothing to export and [`CheckpointError::InvalidArray`] if two parameters get the same name or
    /// Safetensors does not support a data type. Also propagates errors from the parameter handler and the file system.
    pub fn export<P: Into<FileSystemPath>, T: Parameterized<H::Parameter>>(
        &self,
        path: P,
        parameters: &T,
        options: &ExportOptions,
    ) -> Result<(), CheckpointError> {
        if !self.multiprocessing_options().is_primary() {
            return Ok(());
        }

        self.measure(CheckpointOperation::Save, None, |context| {
            let path = path.into().with_context(context);
            let multiprocessing = MultiprocessingOptions::default();
            let handler = self.handler();
            let (parameters, specifications) = handler.prepare_save(&path, parameters, &multiprocessing)?;
            let mut names = Vec::with_capacity(parameters.len());
            let (parameters, specifications) = parameters
                .into_iter()
                .zip(specifications)
                .filter(|((metadata, _), _)| {
                    let name = (options.names)(metadata.path());
                    let is_exported = name.is_some();
                    names.extend(name);
                    is_exported
                })
                .unzip::<_, _, Vec<_>, Vec<_>>();
            let format = options.format(names)?;
            let handler = handler.parameter_handler();
            options.write_files(path, |directory| {
                if handler.save_shards(directory, &format, &parameters, &multiprocessing)? {
                    return Ok(());
                }
                format.write(directory, &specifications, &mut |index| {
                    context.validate_not_canceled()?;
                    let (metadata, parameter) = &parameters[index];
                    handler.serialize(metadata.path(), parameter, context)
                })
            })
        })
    }

    /// Writes the parameters of an existing checkpoint to `path`, as [`Self::export`] does for the parameters
    /// of a model. This reads and writes at most 64 MiB of an array at once and does not need any devices.
    ///
    /// # Parameters
    ///
    ///   - `checkpoint`: Path of the checkpoint, whose format must match the handler of this context.
    ///   - `name`: Name of the entry with the parameters, which is `state` for a checkpoint from [`Context::save`].
    ///   - `path`: Directory for the files. It must not exist yet, except on the Hugging Face Hub.
    ///   - `options`: Names of the arrays, sizes of the files and additional files. If the checkpoint contains the
    ///     whole training state, use [`ExportOptions::with_names`] to leave out everything but the model.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::export`] and of [`Context::load_parameters`].
    pub fn export_checkpoint<C: Into<FileSystemPath>, P: Into<FileSystemPath>>(
        &self,
        checkpoint: C,
        name: &str,
        path: P,
        options: &ExportOptions,
    ) -> Result<(), CheckpointError> {
        if !self.multiprocessing_options().is_primary() {
            return Ok(());
        }

        self.measure(CheckpointOperation::Save, None, |context| {
            let (checkpoint, parameters) = self.open_parameters(&checkpoint.into().with_context(context), name)?;
            let (names, arrays) = parameters
                .into_iter()
                .filter_map(|(path, array)| Some(((options.names)(&path)?, array)))
                .unzip::<_, _, Vec<_>, Vec<_>>();
            let format = options.format(names)?;
            let specifications = arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();
            options.write_files(path.into().with_context(context), |directory| {
                format.write_assigned(
                    directory,
                    &specifications,
                    &vec![0; specifications.len()],
                    &MultiprocessingOptions::default(),
                    &mut |index, writer| {
                        let array = &arrays[index];
                        let bytes = 0..array.byte_count();
                        read_array_range(context, checkpoint.as_ref(), array, bytes, CHUNK_BYTE_SIZE, |_, bytes| {
                            writer
                                .write_all(bytes)
                                .map_err(|error| CheckpointError::from_stream_error(directory, error))
                        })
                    },
                )
            })
        })
    }
}

/// Writes arrays under other names with an [`IndexedSafetensorsFormat`].
struct ExportFormat {
    /// Format that writes the renamed arrays.
    files: IndexedSafetensorsFormat,

    /// Name of each array, in the order of the specifications.
    names: Vec<String>,
}

impl ExportFormat {
    /// Returns `specifications` with the names in [`Self::names`].
    fn rename(&self, specifications: &[ArraySpecification]) -> Vec<ArraySpecification> {
        let renamed = specifications.iter().zip(&self.names);
        renamed.map(|(array, name)| ArraySpecification::new(name, array.r#type().clone())).collect()
    }
}

impl ArrayFormat for ExportFormat {
    #[inline]
    fn name(&self) -> &'static str {
        self.files.name()
    }

    #[inline]
    fn open(&self, directory: &FileSystemPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
        self.files.open(directory)
    }

    #[inline]
    fn write<'o>(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        self.files.write(directory, &self.rename(specifications), produce)
    }

    #[inline]
    fn whole_array_writer(&self) -> Option<&dyn WholeArrayWriter> {
        Some(self)
    }
}

impl WholeArrayWriter for ExportFormat {
    #[inline]
    fn write_assigned(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        owners: &[usize],
        multiprocessing: &MultiprocessingOptions,
        stream: &mut dyn FnMut(usize, &mut dyn Write) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        self.files.write_assigned(directory, &self.rename(specifications), owners, multiprocessing, stream)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #[cfg(feature = "hugging-face")]
    use std::io::{BufRead, BufReader, Read};
    #[cfg(feature = "hugging-face")]
    use std::net::TcpListener;
    #[cfg(feature = "hugging-face")]
    use std::sync::Mutex;
    #[cfg(feature = "hugging-face")]
    use std::thread;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "hugging-face")]
    use base64::Engine;
    #[cfg(feature = "hugging-face")]
    use base64::engine::general_purpose::STANDARD;
    #[cfg(feature = "hugging-face")]
    use serde_json::{Value, json};

    #[cfg(feature = "hugging-face")]
    use ryft_core::HuggingFaceFileSystem;

    use crate::safetensors::{IndexedSafetensorsCheckpoint, SafetensorsCheckpoint};
    use crate::{HostArrayHandler, SaveOptions};

    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    /// Starts a server that stands in for the Hugging Face Hub. Returns the root of the empty model repository
    /// `team/model` on it, along with the names and contents of the files after each commit.
    #[cfg(feature = "hugging-face")]
    pub(crate) fn test_repository() -> (FileSystemPath, Arc<Mutex<Vec<BTreeMap<String, Vec<u8>>>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let commits = Arc::new(Mutex::new(vec![BTreeMap::<String, Vec<u8>>::new()]));
        let server_commits = Arc::clone(&commits);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(&stream);
                let lines = reader.by_ref().lines().map_while(Result::ok);
                let lines = lines.take_while(|line| !line.is_empty()).collect::<Vec<_>>();
                let Some(target) = lines.first().and_then(|line| line.split(' ').nth(1)) else { continue };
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
                    let files = files.map(|(path, bytes)| json!({ "type": "file", "path": path, "size": bytes.len() }));
                    json!(files.collect::<Vec<_>>()).to_string().into_bytes()
                } else if path.ends_with("/preupload/main") {
                    br#"{"files":[]}"#.to_vec()
                } else if path.ends_with("/commit/main") {
                    let mut files = commits[latest].clone();
                    for line in body.split(|byte| *byte == b'\n').skip(1).filter(|line| !line.is_empty()) {
                        let line = serde_json::from_slice::<Value>(line).unwrap();
                        let path = line["value"]["path"].as_str().unwrap().to_string();
                        if line["key"] == "file" {
                            files.insert(path, STANDARD.decode(line["value"]["content"].as_str().unwrap()).unwrap());
                        } else {
                            files.retain(|file, _| *file != path && !file.starts_with(&format!("{path}/")));
                        }
                    }
                    commits.push(files);
                    json!({ "commitOid": (latest + 1).to_string() }).to_string().into_bytes()
                } else {
                    json!({ "sha": latest.to_string() }).to_string().into_bytes()
                };

                let mut status = "200 OK";
                if let Some((first, last)) = header("range: bytes=").and_then(|range| range.split_once('-')) {
                    contents = contents[first.parse().unwrap()..=last.parse().unwrap()].to_vec();
                    status = "206 Partial Content";
                }
                write!(stream, "HTTP/1.1 {status}\r\nconnection: close\r\ncontent-length: {}\r\n", contents.len())
                    .unwrap();
                stream.write_all(b"\r\n").unwrap();
                stream.write_all(&contents).unwrap();
            }
        });
        let repository = HuggingFaceFileSystem::model("team/model").unwrap().with_endpoint(&endpoint).unwrap();
        (FileSystemPath::new(Arc::new(repository), ""), commits)
    }

    /// Returns two layers of a model with a kernel and a bias each, along with the state of an optimizer.
    fn test_state() -> (Vec<(Array, Array)>, Array) {
        let layer = |value| (Array::matrix(1, 2, vec![value, 2.]).unwrap(), Array::vector(vec![value]).unwrap());
        (vec![layer(0f32), layer(1f32)], Array::scalar(7f32).unwrap())
    }

    /// Returns options that export only the layers of [`test_state`] and use the names of another library.
    fn test_options() -> ExportOptions {
        ExportOptions::new().with_names(|path| {
            let name = ExportOptions::default_name(path);
            let (layer, parameter) = name.strip_prefix("0.")?.split_once('.')?;
            Some(format!("layers.{}.{}", layer, if parameter == "0" { "weight" } else { "bias" }))
        })
    }

    /// Checks that `checkpoint` contains the arrays that [`test_options`] select from [`test_state`].
    fn check_exported(checkpoint: &dyn ArrayCheckpoint) {
        let names = checkpoint.arrays().iter().map(|array| array.name()).collect::<Vec<_>>();
        assert_eq!(names, ["layers.0.weight", "layers.0.bias", "layers.1.weight", "layers.1.bias"]);
        for (index, (weight, bias)) in test_state().0.into_iter().enumerate() {
            assert_eq!(checkpoint.read(&format!("layers.{index}.weight")), Ok(weight));
            assert_eq!(checkpoint.read(&format!("layers.{index}.bias")), Ok(bias));
        }
    }

    #[test]
    fn test_export_options_default_name() {
        let path = ParameterPath::root();
        assert_eq!(ExportOptions::default_name(&path), "");
        let path = path.field("blocks").index(2).tuple_index(1).key("a.b");
        assert_eq!(ExportOptions::default_name(&path), "blocks.2.1.a.b");
    }

    #[test]
    fn test_context_export() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model");
        let context = Context::default();
        let options = test_options().with_file("config.json", "{}").with_file("tokenizer/vocabulary.json", "[]");
        assert_eq!(context.export(&path, &test_state(), &options), Ok(()));
        let directory = FileSystemPath::from(path.as_path());
        assert_eq!(directory.list().unwrap(), ["config.json", "model.safetensors", "tokenizer"]);
        assert_eq!(directory.join("tokenizer/vocabulary.json").read(), Ok(b"[]".to_vec()));
        let checkpoint = SafetensorsCheckpoint::open(path.join("model.safetensors")).unwrap();
        assert_eq!(checkpoint.metadata(), &BTreeMap::from([("format".to_string(), "pt".to_string())]));
        check_exported(&checkpoint);

        // Two arrays with 12 bytes in total fit into each file.
        let path = root.path().join("sharded");
        assert_eq!(context.export(&path, &test_state(), &test_options().with_file_byte_size(12)), Ok(()));
        let directory = FileSystemPath::from(path.as_path());
        let names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
        assert_eq!(directory.list().unwrap(), [names[0], names[1], IndexedSafetensorsFormat::INDEX_FILE_NAME]);
        let checkpoint = SafetensorsCheckpoint::open(path.join(names[1])).unwrap();
        assert_eq!(checkpoint.metadata()["format"], "pt");
        let index = path.join(IndexedSafetensorsFormat::INDEX_FILE_NAME);
        check_exported(&IndexedSafetensorsCheckpoint::open(index).unwrap());

        // The other processes leave the export to the primary one.
        let path = root.path().join("secondary");
        let context = context.with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap());
        assert_eq!(context.export(&path, &test_state(), &test_options()), Ok(()));
        assert!(!path.exists());
    }

    #[test]
    fn test_context_export_errors() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::default();
        let state = test_state();
        assert_eq!(
            context.export(root.path(), &state, &test_options()),
            Err(CheckpointError::ExistingCheckpoint { path: root.path().display().to_string() }),
        );

        let path = root.path().join("model");
        assert_eq!(
            context.export(&path, &state, &ExportOptions::new().with_names(|_| None)),
            Err(CheckpointError::InvalidArgument { message: "there are no parameters to export".to_string() }),
        );

        // A failure discards the files.
        assert_eq!(
            context.export(&path, &state, &ExportOptions::new().with_names(|_| Some("weight".to_string()))),
            Err(CheckpointError::InvalidArray {
                name: "weight".to_string(),
                message: "array name is reserved or used more than once".to_string(),
            }),
        );
        assert_eq!(FileSystemPath::from(root.path()).list(), Ok(Vec::new()));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_context_export_object_store() {
        let path = test_object_store_root().join("model");
        assert_eq!(Context::default().export(path.clone(), &test_state(), &test_options()), Ok(()));
        assert_eq!(path.list().unwrap(), ["model.safetensors"]);
        check_exported(&SafetensorsCheckpoint::from_file_system_path(&path.join("model.safetensors")).unwrap());
    }

    #[cfg(feature = "hugging-face")]
    #[test]
    fn test_context_export_hugging_face() {
        let (root, commits) = test_repository();
        root.join("README.md").write(b"# Model").unwrap();
        let context = Context::default();
        let options = test_options().with_file_byte_size(12);
        assert_eq!(context.export(root.clone(), &test_state(), &options), Ok(()));
        let index = root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME);
        check_exported(&IndexedSafetensorsCheckpoint::from_file_system_path(&index).unwrap());

        // The new weights replace the old files in the same commit.
        assert_eq!(context.export(root.clone(), &test_state(), &test_options()), Ok(()));
        assert_eq!(root.list().unwrap(), ["README.md", "model.safetensors"]);
        check_exported(&SafetensorsCheckpoint::from_file_system_path(&root.join("model.safetensors")).unwrap());
        assert_eq!(commits.lock().unwrap().iter().map(BTreeMap::len).collect::<Vec<_>>(), [0, 1, 4, 2]);
    }

    #[test]
    fn test_context_export_checkpoint() {
        let root = tempfile::tempdir().unwrap();
        let checkpoint = root.path().join("checkpoint");
        let path = root.path().join("model");
        let context = Context::new(ParameterizedHandler::new(
            HostArrayHandler,
            Arc::new(IndexedSafetensorsFormat::new().with_shard_byte_size(8)),
        ));
        context.save(&checkpoint, &test_state(), &SaveOptions::new()).unwrap();
        assert_eq!(context.export_checkpoint(&checkpoint, "state", &path, &test_options()), Ok(()));
        check_exported(&SafetensorsCheckpoint::open(path.join("model.safetensors")).unwrap());

        assert_eq!(
            context.export_checkpoint(&checkpoint, "model", root.path().join("other"), &test_options()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{}` has no checkpointable named `model`", checkpoint.display()),
            }),
        );
        assert!(!root.path().join("other").exists());
    }
}
