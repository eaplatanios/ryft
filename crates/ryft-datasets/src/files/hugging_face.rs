//! Resolve the configuration and split of a [`HuggingFaceDataset`] to files at a single commit of the Hub.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use glob::{MatchOptions, Pattern};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use ryft_core::{FileSystemError, FileSystemPath, HuggingFaceFileSystem};

use crate::files::FileOptions;
use crate::files::json::JsonLinesDataset;
use crate::files::parquet::ParquetDataset;
use crate::{Dataset, DatasetError, IndexedDataset, IndexedIterator};

/// Names that identify each split in the path of a file, in the order in which the Hub tries them.
const SPLIT_KEYWORDS: [(&str, &[&str]); 3] = [
    ("train", &["train", "training"]),
    ("validation", &["validation", "valid", "dev", "val"]),
    ("test", &["test", "testing", "eval", "evaluation"]),
];

/// Characters that can separate a keyword from the rest of a name.
const SEPARATORS: &str = "[-._ 0-9]";

/// End of the name of a file that is one of several parts of a split.
const SHARD_PATTERN: &str = "-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9]*.*";

/// Files that never contain examples, unless a pattern names them.
const IGNORED_FILES: [&str; 6] =
    ["README.md", "config.json", "dataset_info.json", "dataset_infos.json", "dummy_data.zip", "dataset_dict.json"];

/// Settings for opening a [`HuggingFaceDataset`].
#[derive(Clone, Debug)]
pub struct HuggingFaceOptions {
    /// Name of the configuration.
    configuration: String,

    /// Name of the split.
    split: String,

    /// Settings for reading the files.
    file_options: FileOptions,

    /// Whether a partial conversion is acceptable.
    allow_partial_conversion: bool,
}

impl HuggingFaceOptions {
    /// Creates options for a split of a configuration. The page of a dataset on the Hub shows the names of both.
    /// If a dataset does not define any configuration, its only one has the name `default`.
    pub fn new<C: Into<String>, S: Into<String>>(configuration: C, split: S) -> Self {
        Self {
            configuration: configuration.into(),
            split: split.into(),
            file_options: FileOptions::new(),
            allow_partial_conversion: false,
        }
    }

    /// Reads the files with the settings in `file_options`. An [index file](FileOptions::with_index_path) saves the
    /// most time for datasets with many files.
    pub fn with_file_options(mut self, file_options: FileOptions) -> Self {
        self.file_options = file_options;
        self
    }

    /// Chooses whether to accept a split of which the Hub converted only the beginning to Parquet. The default is
    /// `false`, which returns an error for such a split. This setting has no effect on files that do not need a
    /// [conversion](HuggingFaceDataset#formats).
    pub fn with_partial_conversion(mut self, allow: bool) -> Self {
        self.allow_partial_conversion = allow;
        self
    }

    /// Returns the paths of the files in `repository` that belong to the split, in the order of their examples.
    ///
    /// These paths keep reading the same commit even if a clone of the repository publishes changes. Use them for
    /// formats that [`HuggingFaceDataset`] cannot read directly. For example, with the `compression` feature, pass
    /// the paths of compressed JSON Lines files to `CompressedJsonLinesDataset::open`. Identify the data by the
    /// [commit](HuggingFaceFileSystem::commit) in [`StreamLoader::with_key`](crate::StreamLoader::with_key).
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the configuration or the split does not exist. Returns
    /// [`DatasetError::FileSystem`] if the repository cannot be accessed or if it needs a script.
    pub fn find_files(&self, repository: HuggingFaceFileSystem) -> Result<Vec<FileSystemPath>, DatasetError> {
        let repository = repository.pinned()?;
        let files = self.split_files(&repository)?;
        Ok(join_files(repository, files))
    }

    /// Returns the names of the files of this split at the given commit of `repository`.
    fn split_files(&self, repository: &HuggingFaceFileSystem) -> Result<Vec<String>, DatasetError> {
        let card = repository.card()?.unwrap_or_default();
        find_files(repository.name(), &repository.files()?, card, &self.configuration, &self.split)
    }
}

/// Examples of type `T` in one split of a dataset on the [Hugging Face Hub](https://huggingface.co/datasets).
///
/// The [file system](HuggingFaceFileSystem) determines the repository, the revision and the access token. After
/// [indexing the files](crate::files#reusing-the-index), the dataset downloads only the [blocks](crate::files#blocks)
/// that contain the requested examples.
///
/// ```rust,no_run
/// # use serde::Deserialize;
/// # use ryft_core::HuggingFaceFileSystem;
/// # use ryft_datasets::{HuggingFaceDataset, HuggingFaceOptions, IndexedDataset};
///
/// #[derive(Deserialize)]
/// struct Problem {
///     question: String,
///     answer: String,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let repository = HuggingFaceFileSystem::dataset("openai/gsm8k")?
///     .with_revision("740312add88f781978c0658806c59bc2815b9866");
/// let options = HuggingFaceOptions::new("main", "train");
/// let problems = HuggingFaceDataset::<Problem>::open(repository, options)?;
/// assert_eq!(problems.len(), 7473);
/// # Ok(())
/// # }
/// ```
///
/// # Configurations and Splits
///
/// The `configs` entry of the dataset card assigns files to the configurations and splits.
/// Without such an entry, the names of the files determine the split according to the
/// [rules of the Hub](https://huggingface.co/docs/hub/datasets-file-names-and-splits). For example, `data/dev.jsonl`
/// belongs to the split `validation`. A split contains its files in the order of the patterns that match them, and
/// then in the order of their paths.
///
/// Datasets that need a Python script to locate their files are not supported.
///
/// # Formats
///
/// The dataset reads a split directly if every file is Parquet or every file is uncompressed
/// JSON Lines with the extension `jsonl` or `ndjson`. For other formats it reads the
/// [Parquet files](https://huggingface.co/docs/dataset-viewer/parquet) that the Hub created from them. The Hub only
/// converts the latest commit of the `main` branch and can stop before the end of a large split. Use
/// [`HuggingFaceOptions::with_partial_conversion`] to accept an incomplete split. [`HuggingFaceOptions::find_files`]
/// provides the original files, such as compressed JSON Lines files.
///
/// Images and audio are structs that contain the encoded bytes. This dataset does not decode them.
///
/// # Resuming on the Same Data
///
/// The `main` branch of a repository can change between two runs. Pass [`Self::key`] to
/// [`DataLoader::with_key`](crate::DataLoader::with_key), so that a run cannot resume with other data. To keep using
/// the same data, pass the hash of its commit to [`HuggingFaceFileSystem::with_revision`].
pub struct HuggingFaceDataset<T> {
    /// Examples in the files of the split.
    examples: Examples<T>,

    /// Version of the examples.
    key: String,
}

impl<T: DeserializeOwned> HuggingFaceDataset<T> {
    /// Opens the split of the dataset in `repository` that `options` name.
    ///
    /// This lists the files at the current commit and finds the blocks of the split like [`ParquetDataset::open`] or
    /// [`JsonLinesDataset::open`]. Reading examples continues to use this commit even if a clone of the file system
    /// publishes changes to the repository.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the configuration or the split does not exist, or if the Hub
    /// converted only the beginning of the split and the options do not accept that. Returns
    /// [`DatasetError::FileSystem`] if a file cannot be read or if the repository needs a script.
    pub fn open(repository: HuggingFaceFileSystem, options: HuggingFaceOptions) -> Result<Self, DatasetError> {
        let repository = repository.pinned()?;
        let files = options.split_files(&repository)?;
        let HuggingFaceOptions { configuration, split, mut file_options, allow_partial_conversion } = options;
        let name = format!("{}/{}/{}", repository.name(), configuration, split);

        let has_extension = |extensions: &[&str]| {
            files.iter().all(|file| {
                let extension = Path::new(file).extension().and_then(|extension| extension.to_str());
                extension.is_some_and(|extension| extensions.iter().any(|other| other.eq_ignore_ascii_case(extension)))
            })
        };

        let open_json_lines = has_extension(&["jsonl", "ndjson"]);
        let (repository, files) = if open_json_lines || has_extension(&["parquet"]) {
            (repository, files)
        } else {
            let conversion = repository.parquet_conversion()?;
            let files = conversion.files()?;
            let files =
                find_converted_files(conversion.name(), files, &configuration, &split, allow_partial_conversion)?;
            (conversion, files)
        };

        let mut digest = Sha256::new();
        for file in &files {
            digest.update(repository.blob_id(file)?);
        }
        let key = format!("{}@{}", name, hex::encode(digest.finalize()));
        let paths = join_files(repository, files);

        file_options.key = Some(key.clone());
        let examples = if open_json_lines {
            Examples::JsonLines(JsonLinesDataset::open(paths, file_options)?)
        } else {
            Examples::Parquet(ParquetDataset::open(paths, file_options)?)
        };

        Ok(Self { examples, key })
    }

    /// Returns a string that identifies the examples of this dataset. It contains the names of the repository, the
    /// configuration and the split, and a hash of the contents of the files that the dataset reads. The key therefore
    /// stays the same if a commit only changes other files.
    ///
    /// This allows you to store [statistics](crate::ExampleStatistics) for this key in the same branch as the examples.
    /// Use a hidden directory such as `.statistics`, because the patterns of a split can match files in other ones. If
    /// the dataset needs a [conversion](Self#formats), use another branch or repository. Otherwise, the dataset cannot
    /// be opened after the new commit until the Hub has converted it.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Returns the number of examples in each [block](crate::files#blocks).
    pub fn block_lengths(&self) -> Arc<[usize]> {
        match &self.examples {
            Examples::JsonLines(examples) => examples.block_lengths(),
            Examples::Parquet(examples) => examples.block_lengths(),
        }
    }
}

impl<T: Send + DeserializeOwned> Dataset for HuggingFaceDataset<T> {
    type Example = T;
    type Position = usize;
    type Iterator<'o>
        = IndexedIterator<'o, Self>
    where
        Self: 'o;

    fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
        IndexedIterator::new(self, shard, position)
    }
}

impl<T: Send + DeserializeOwned> IndexedDataset for HuggingFaceDataset<T> {
    fn len(&self) -> usize {
        match &self.examples {
            Examples::JsonLines(examples) => examples.len(),
            Examples::Parquet(examples) => examples.len(),
        }
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        match &self.examples {
            Examples::JsonLines(examples) => examples.get(index),
            Examples::Parquet(examples) => examples.get(index),
        }
    }
}

/// Examples of a [`HuggingFaceDataset`] in one of the formats that it can read.
enum Examples<T> {
    /// Examples in JSON Lines files.
    JsonLines(JsonLinesDataset<T>),

    /// Examples in Parquet files.
    Parquet(ParquetDataset<T>),
}

/// Metadata in a dataset card.
#[derive(Default, Deserialize)]
struct Card {
    /// Configurations of the dataset. If there are none, the names of the files determine the splits.
    configs: Option<Vec<Configuration>>,
}

/// Configuration in a [`Card`].
#[derive(Deserialize)]
struct Configuration {
    /// Name of the configuration.
    config_name: String,

    /// Directory that contains the files, if it is not the root of the repository.
    data_dir: Option<String>,

    /// Files of each split. If this is missing, the names of the files determine the splits.
    data_files: Option<SplitPatterns>,
}

/// Patterns that match the files of a [`Configuration`].
#[derive(Deserialize)]
#[serde(untagged)]
enum SplitPatterns {
    /// Patterns for each split.
    Splits(Vec<SplitPattern>),

    /// Patterns for the split `train`, which is the only one.
    Train(Patterns),
}

/// Patterns that match the files of one split.
#[derive(Deserialize)]
struct SplitPattern {
    /// Name of the split.
    split: String,

    /// Patterns that match the files of the split.
    path: Patterns,
}

/// One pattern or several of them.
#[derive(Deserialize)]
#[serde(untagged)]
enum Patterns {
    /// Single pattern.
    One(String),

    /// Patterns in the order of their files.
    Many(Vec<String>),
}

impl From<Patterns> for Vec<String> {
    fn from(patterns: Patterns) -> Self {
        match patterns {
            Patterns::One(pattern) => vec![pattern],
            Patterns::Many(patterns) => patterns,
        }
    }
}

/// Returns the paths of the files that belong to a split of the repository `name`. `files` are the paths of all files.
fn find_files(
    name: &str,
    files: &[String],
    card: Card,
    configuration: &str,
    split: &str,
) -> Result<Vec<String>, DatasetError> {
    let mut configurations = card.configs.unwrap_or_default();

    if configurations.is_empty() {
        let config_name = "default".to_string();
        configurations.push(Configuration { config_name, data_dir: None, data_files: None });
    }

    let Some(index) = configurations.iter().position(|other| other.config_name == configuration) else {
        let names = configurations.iter().map(|other| other.config_name.as_str());
        return Err(unknown_name_error(name, "configuration", configuration, names));
    };

    // Patterns for a different configuration cannot replace the script for this one.
    let Configuration { data_dir, data_files, .. } = configurations.swap_remove(index);
    let script = format!("{}.py", name.rsplit('/').next().unwrap());
    if data_files.is_none() && files.contains(&script) {
        let message = format!("the dataset needs the Python script `{script}`, which Ryft cannot run");
        return Err(FileSystemError::Unsupported { path: name.to_string(), message }.into());
    }

    // The patterns are relative to the directory of the configuration.
    let directory = data_dir.unwrap_or_default();
    let directory = directory.trim_start_matches("./").trim_matches('/');
    let prefix = if matches!(directory, "" | ".") { String::new() } else { format!("{directory}/") };
    let files = files.iter().filter_map(|file| file.strip_prefix(&prefix)).collect::<Vec<_>>();

    let mut splits = match data_files {
        Some(SplitPatterns::Splits(splits)) => {
            splits.into_iter().map(|SplitPattern { split, path }| (split, path.into())).collect()
        }
        Some(SplitPatterns::Train(patterns)) => vec![("train".to_string(), patterns.into())],
        None => default_splits(&files)?,
    };

    let Some(index) = splits.iter().position(|(other, _)| other == split) else {
        let names = splits.iter().map(|(other, _)| other.as_str());
        return Err(unknown_name_error(&format!("{name}/{configuration}"), "split", split, names));
    };

    // Several patterns can match the same file. Files without an extension, such as a license, have no known format.
    let mut paths = Vec::new();
    let mut unique_files = HashSet::new();
    for pattern in splits.swap_remove(index).1 {
        for file in matching_files(&pattern, &files)? {
            if Path::new(file).extension().is_some() && unique_files.insert(file) {
                paths.push(format!("{prefix}{file}"));
            }
        }
    }

    if paths.is_empty() {
        let message = format!("no file belongs to the split `{split}` of the configuration `{configuration}`");
        return Err(FileSystemError::InvalidFile { path: name.to_string(), message }.into());
    }

    Ok(paths)
}

/// Returns the paths of the given `files` on the file system of `repository`.
fn join_files(repository: HuggingFaceFileSystem, files: Vec<String>) -> Vec<FileSystemPath> {
    let root = FileSystemPath::new(Arc::new(repository), "");
    files.iter().map(|file| root.join(file)).collect()
}

/// Returns the paths of the Parquet files that the Hub created for a split. `files` are the paths of all files in the
/// conversion of the repository `name`.
fn find_converted_files(
    name: &str,
    mut files: Vec<String>,
    configuration: &str,
    split: &str,
    allow_partial_conversion: bool,
) -> Result<Vec<String>, DatasetError> {
    let complete = format!("{configuration}/{split}/");
    let partial = format!("{configuration}/partial-{split}/");
    let is_partial = !files.iter().any(|file| file.starts_with(&complete) && file.ends_with(".parquet"));
    let directory = if is_partial { partial } else { complete };
    files.retain(|file| file.starts_with(&directory) && file.ends_with(".parquet"));

    if files.is_empty() {
        let message = format!("the Hub did not convert the split `{split}` of `{configuration}` to Parquet");
        return Err(FileSystemError::Unsupported { path: name.to_string(), message }.into());
    }
    if is_partial && !allow_partial_conversion {
        return Err(DatasetError::InvalidArgument {
            message: format!(
                "the Hub converted only the beginning of the split `{split}` of `{name}/{configuration}` to Parquet. \
                 Use `HuggingFaceOptions::with_partial_conversion` to accept this",
            ),
        });
    }

    Ok(files)
}

/// Determines the splits from the names of `files` and returns the patterns for each of them.
fn default_splits(files: &[&str]) -> Result<Vec<(String, Vec<String>)>, DatasetError> {
    // Names such as `data/train-00000-of-00004.parquet` can contain any split.
    let shards = matching_files(&format!("data/*{SHARD_PATTERN}"), files)?;
    let splits = shards.into_iter().filter_map(|file| {
        let (name, _) = file.strip_prefix("data/")?.rsplit_once("-of-")?;
        name.rsplit_once('-').map(|(split, _)| split.to_string())
    });
    let splits = splits.collect::<BTreeSet<_>>();
    if !splits.is_empty() {
        let splits = splits.into_iter().map(|split| {
            let pattern = format!("data/{}{}", Pattern::escape(&split), SHARD_PATTERN);
            (split, vec![pattern])
        });
        return Ok(splits.collect());
    }

    // Otherwise, search for keywords in the names of the directories and then in those of the files.
    for is_directory in [true, false] {
        let mut splits = Vec::new();
        for (split, keywords) in SPLIT_KEYWORDS {
            let patterns = keywords.iter().flat_map(|keyword| {
                let names = [keyword.to_string(), format!("*{SEPARATORS}{keyword}")];
                names.into_iter().flat_map(|name| match is_directory {
                    true => vec![format!("**/{name}/**"), format!("**/{name}{SEPARATORS}*/**")],
                    false => vec![format!("**/{name}{SEPARATORS}*")],
                })
            });
            let patterns = patterns.collect::<Vec<_>>();
            for pattern in &patterns {
                if !matching_files(pattern, files)?.is_empty() {
                    splits.push((split.to_string(), patterns));
                    break;
                }
            }
        }

        if !splits.is_empty() {
            return Ok(splits);
        }
    }

    Ok(vec![("train".to_string(), vec!["**".to_string()])])
}

/// Returns the elements of `files` that match `pattern`. Leaves out hidden files and the [`IGNORED_FILES`], unless the
/// pattern names them.
fn matching_files<'o>(pattern: &str, files: &[&'o str]) -> Result<Vec<&'o str>, DatasetError> {
    let pattern = pattern.trim_start_matches("./");
    let matcher = Pattern::new(pattern).map_err(|error| FileSystemError::InvalidFile {
        path: "README.md".to_string(),
        message: format!("the pattern `{pattern}` is not valid: {error}"),
    })?;

    // Names of hidden files start with a dot, and names of hidden directories can also start with two underscores.
    let hidden_name_count = |path: &str| {
        let names = path.split_inclusive('/');
        names
            .filter(|name| name.starts_with('.') || (name.starts_with("__") && name.ends_with('/')))
            .count()
    };

    let is_ignored = |file: &str| {
        IGNORED_FILES
            .iter()
            .any(|name| Path::new(file).ends_with(name) && !Path::new(pattern).ends_with(name))
    };

    let options = MatchOptions { require_literal_separator: true, ..MatchOptions::new() };
    let hidden = hidden_name_count(pattern);
    Ok(files
        .iter()
        .copied()
        .filter(|file| matcher.matches_with(file, options) && hidden_name_count(file) == hidden && !is_ignored(file))
        .collect())
}

/// Returns the text of a dataset card after changing its metadata, so that the `configuration` consists of the given
/// splits. Each split has a name and a pattern that matches its files. `metadata` is the current metadata in `card`.
pub(super) fn update_card(
    card: &str,
    mut metadata: Map<String, Value>,
    configuration: &str,
    splits: Vec<(&str, String)>,
) -> Result<String, DatasetError> {
    let error = |message: &str| FileSystemError::InvalidFile {
        path: "README.md".to_string(),
        message: format!("cannot change the metadata: {message}"),
    };

    // Other settings of the configuration remain, but its patterns are relative to the root of the repository.
    let has_configurations = metadata.contains_key("configs");
    let mut configurations = match metadata.remove("configs") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(configurations)) => configurations,
        Some(_) => return Err(error("`configs` is not a list").into()),
    };

    let index = configurations.iter().position(|other| other["config_name"] == configuration).unwrap_or_else(|| {
        configurations.push(json!({ "config_name": configuration }));
        configurations.len() - 1
    });

    let files = splits.iter().map(|(split, pattern)| json!({ "path": pattern, "split": split })).collect::<Vec<_>>();
    let entry = configurations[index].as_object_mut().unwrap();
    entry.remove("data_dir");
    entry.insert("data_files".to_string(), files.into());

    // This entry has the sizes and columns of the old files. Loading the dataset in Python would check them.
    let has_info = metadata.contains_key("dataset_info");
    let is_outdated = |info: &Value| info["config_name"].as_str().unwrap_or("default") == configuration;
    let info = match metadata.remove("dataset_info") {
        Some(Value::Array(mut infos)) => {
            infos.retain(|info| !is_outdated(info));
            (!infos.is_empty()).then_some(Value::Array(infos))
        }
        info => info.filter(|info| !is_outdated(info)),
    };

    // The metadata is between the first two lines that consist of three dashes.
    let mut lines = card.split_inclusive('\n').collect::<Vec<_>>();
    if lines.first().is_none_or(|line| line.trim_end() != "---") {
        lines.splice(0..0, ["---\n", "---\n"]);
    }
    let end = lines
        .iter()
        .skip(1)
        .position(|line| line.trim_end() == "---")
        .ok_or_else(|| error("it has no end"))?;
    let mut entries = lines[1..=end].iter().map(|line| line.to_string()).collect::<Vec<_>>();
    let text = lines[end + 1..].concat();

    // The Hub parsed the metadata. If we cannot locate an entry in the text, replacing it might lose other
    // configurations or leave two versions of the entry.
    let changed =
        [("configs", has_configurations, Some(Value::Array(configurations))), ("dataset_info", has_info, info)];
    for (key, existed, value) in changed {
        let mut matches = entries.iter().enumerate().filter_map(|(index, line)| {
            let (name, _) = line.split_once(':')?;
            (name.trim_end().trim_matches(['"', '\'']) == key).then_some(index)
        });
        let start = matches.next();
        if start.is_some() != existed || matches.next().is_some() {
            return Err(error(&format!("cannot identify the `{key}` entry")).into());
        }

        // An unindented list still belongs to its key. Preserve comments before the next entry.
        let start = start.unwrap_or(entries.len());
        let mut end = start;
        for (index, line) in entries.iter().enumerate().skip(start) {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            if index > start && !line.starts_with([' ', '\t']) && !line.starts_with("- ") && line.trim_end() != "-" {
                break;
            }
            end = index + 1;
        }

        let mut rendered = Vec::new();
        if let Some(value) = value {
            render_yaml(key, &value, 0, &mut rendered);
        }
        entries.splice(start..end, rendered);
    }

    Ok(format!("---\n{}{text}", entries.concat()))
}

/// Appends the YAML lines for the entry `key` of a mapping to `lines`, indented by `indentation` spaces.
fn render_yaml(key: &str, value: &Value, indentation: usize, lines: &mut Vec<String>) {
    let spaces = " ".repeat(indentation);
    let key = render_yaml_scalar(&key.into());
    match value {
        Value::Object(entries) if !entries.is_empty() => {
            lines.push(format!("{spaces}{key}:\n"));
            entries.iter().for_each(|(key, value)| render_yaml(key, value, indentation + 2, lines));
        }
        Value::Array(elements) if !elements.is_empty() => {
            lines.push(format!("{spaces}{key}:\n"));
            for element in elements {
                // The first entry of a mapping is on the same line as the dash.
                let start = lines.len();
                match element {
                    Value::Object(entries) if !entries.is_empty() => {
                        entries.iter().for_each(|(key, value)| render_yaml(key, value, indentation + 2, lines));
                        lines[start].replace_range(indentation..indentation + 2, "- ");
                    }
                    element => lines.push(format!("{spaces}- {}\n", render_yaml_scalar(element))),
                }
            }
        }
        value => lines.push(format!("{spaces}{key}: {}\n", render_yaml_scalar(value))),
    }
}

/// Returns `value` on one line of YAML. Everything that JSON allows is also valid in YAML, so this only leaves out the
/// quotation marks of strings that do not need them.
fn render_yaml_scalar(value: &Value) -> String {
    // YAML 1.1 reads these words as other types.
    const RESERVED_WORDS: [&str; 9] = ["true", "false", "yes", "no", "on", "off", "null", "y", "n"];

    match value {
        Value::String(text)
            if text.starts_with(|character: char| character.is_ascii_alphabetic())
                && text.chars().all(|character| character.is_ascii_alphanumeric() || "_-./*".contains(character))
                && !RESERVED_WORDS.iter().any(|word| word.eq_ignore_ascii_case(text)) =>
        {
            text.clone()
        }
        value => value.to_string(),
    }
}

/// Returns the error for a configuration or split that does not exist in `parent`.
fn unknown_name_error<'o>(
    parent: &str,
    kind: &str,
    name: &str,
    available: impl Iterator<Item = &'o str>,
) -> DatasetError {
    let available = available.map(|name| format!("`{name}`")).collect::<Vec<_>>().join(", ");
    DatasetError::InvalidArgument {
        message: format!("`{parent}` has no {kind} with the name `{name}`. The available ones are {available}"),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::Mutex;
    use std::thread::{self, JoinHandle};

    use arrow_array::{ArrayRef, RecordBatch, StringArray};
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use indoc::indoc;
    use parquet::arrow::ArrowWriter;
    use pretty_assertions::assert_eq;

    use crate::ExampleStatistics;
    use crate::files::tests::collect;

    use super::*;

    /// Text of one example in the test repository.
    #[derive(Debug, PartialEq, Deserialize)]
    struct Example {
        text: String,
    }

    /// Server that stands in for the Hub for the duration of a test.
    pub(crate) struct TestServer {
        /// Address of the listener.
        address: SocketAddr,

        /// Paths of all requests so far.
        requests: Arc<Mutex<Vec<String>>>,

        /// Thread that handles the requests.
        worker: Option<JoinHandle<()>>,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            // Wake the listener with an empty connection, even when the test failed before making a request.
            drop(TcpStream::connect(self.address));
            let result = self.worker.take().unwrap().join();
            if !thread::panicking() {
                result.unwrap();
            }
        }
    }

    /// Returns the example with the given `text`.
    fn example(text: &str) -> Example {
        Example { text: text.to_string() }
    }

    /// Returns the contents of a Parquet file with one example for each of `texts`.
    fn parquet_file(texts: &[&str]) -> Vec<u8> {
        let texts = Arc::new(StringArray::from(texts.to_vec())) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("text", texts)]).unwrap();
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.into_inner().unwrap()
    }

    /// Returns the entry for a file in a listing by the Hub. The hash is not the one that Git computes.
    fn listing_entry(path: &str, contents: &[u8]) -> Value {
        let blob_id = hex::encode(Sha256::digest(contents));
        json!({ "type": "file", "path": path, "size": contents.len(), "oid": blob_id })
    }

    /// Returns the key of a dataset with the given `name` that reads files with the given `contents`.
    fn key(name: &str, contents: &[&[u8]]) -> String {
        let blob_ids = contents.iter().map(|contents| hex::encode(Sha256::digest(contents))).collect::<String>();
        format!("{name}@{}", hex::encode(Sha256::digest(blob_ids)))
    }

    /// Returns a file system for the dataset `team/data` and the server that hosts it. The commit `original` has
    /// the given `card` and `files`. The commit `converted` has the files that the Hub converted to Parquet.
    pub(crate) fn start_repository(
        card: Value,
        files: Vec<(&str, Vec<u8>)>,
        converted: Vec<(&str, Vec<u8>)>,
    ) -> (HuggingFaceFileSystem, TestServer) {
        let mut responses = HashMap::new();
        responses.insert("/parquet".to_string(), b"{}".to_vec());
        for (revision, commit, card, files) in
            [("main", "original", card, files), ("refs%2Fconvert%2Fparquet", "converted", Value::Null, converted)]
        {
            let commit_info = json!({ "sha": commit, "cardData": card }).to_string().into_bytes();
            responses.insert(format!("/api/datasets/team/data/revision/{revision}"), commit_info);

            let entries = files.iter().map(|(path, bytes)| listing_entry(path, bytes));
            let listing = json!(entries.collect::<Vec<_>>()).to_string().into_bytes();
            responses.insert(format!("/api/datasets/team/data/tree/{commit}"), listing);
            for (path, bytes) in files {
                responses.insert(format!("/datasets/team/data/resolve/{commit}/{path}"), bytes);
            }
        }

        // Another commit adds or replaces files of the original one.
        let commit = |responses: &mut HashMap<String, Vec<u8>>, body: &[u8]| {
            let listing = "/api/datasets/team/data/tree/original";
            let mut entries = serde_json::from_slice::<Vec<Value>>(&responses[listing]).unwrap();
            for line in body.split(|byte| *byte == b'\n').skip(1).filter(|line| !line.is_empty()) {
                let line = serde_json::from_slice::<Value>(line).unwrap();
                let path = line["value"]["path"].as_str().unwrap();
                entries.retain(|entry| entry["path"] != path);
                if line["key"] == "file" {
                    let contents = STANDARD.decode(line["value"]["content"].as_str().unwrap()).unwrap();
                    entries.push(listing_entry(path, &contents));
                    responses.insert(format!("/datasets/team/data/resolve/published/{path}"), contents);
                }
            }
            for path in entries.iter().map(|entry| entry["path"].as_str().unwrap()) {
                if let Some(contents) = responses.get(&format!("/datasets/team/data/resolve/original/{path}")).cloned()
                {
                    responses.entry(format!("/datasets/team/data/resolve/published/{path}")).or_insert(contents);
                }
            }
            for (path, value) in [("revision", json!({ "sha": "published" })), ("tree", json!(entries))] {
                responses.insert(format!("/api/datasets/team/data/{path}/published"), value.to_string().into_bytes());
            }
            br#"{"commitOid":"published"}"#.to_vec()
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        let worker = thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(&stream);
                let lines = reader.by_ref().lines().map_while(Result::ok);
                let lines = lines.take_while(|line| !line.is_empty()).collect::<Vec<_>>();
                let Some(target) = lines.first().and_then(|line| line.split(' ').nth(1)) else { break };
                let path = target.split('?').next().unwrap();
                log.lock().unwrap().push(path.to_string());

                let length = lines.iter().find_map(|line| line.strip_prefix("content-length: "));
                let mut body = vec![0; length.map_or(0, |length| length.parse().unwrap())];
                reader.read_exact(&mut body).unwrap();
                if path.ends_with("/preupload/main") {
                    let mut request = serde_json::from_slice::<Value>(&body).unwrap();
                    for file in request["files"].as_array_mut().unwrap() {
                        file["uploadMode"] = json!("regular");
                    }
                    responses.insert(path.to_string(), request.to_string().into_bytes());
                } else if path.ends_with("/commit/main") {
                    let response = commit(&mut responses, &body);
                    responses.insert(path.to_string(), response);
                }

                let mut body = responses[path].as_slice();
                let mut status = "200 OK";
                if let Some(range) = lines.iter().find_map(|line| line.strip_prefix("range: bytes=")) {
                    let (first, last) = range.split_once('-').unwrap();
                    body = &body[first.parse().unwrap()..=last.parse().unwrap()];
                    status = "206 Partial Content";
                }

                write!(stream, "HTTP/1.1 {status}\r\nconnection: close\r\ncontent-length: {}\r\n", body.len()).unwrap();
                write!(stream, "x-revision: original\r\n\r\n").unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let repository = HuggingFaceFileSystem::dataset("team/data").unwrap().with_endpoint(&endpoint).unwrap();
        (repository, TestServer { address, requests, worker: Some(worker) })
    }

    /// Calls [`find_files`] for the dataset `team/data` with the given `card` and `files`.
    fn find(card: &Value, files: &[&str], configuration: &str, split: &str) -> Result<Vec<String>, DatasetError> {
        let files = files.iter().map(|file| file.to_string()).collect::<Vec<_>>();
        find_files("team/data", &files, Card::deserialize(card).unwrap(), configuration, split)
    }

    #[test]
    fn test_hugging_face_options_find_files() {
        let files = vec![
            ("test.jsonl.gz", b"1".to_vec()),
            ("train/0.jsonl.gz", b"2".to_vec()),
            ("train/1.jsonl.gz", b"3".to_vec()),
        ];
        let (repository, server) = start_repository(Value::Null, files, Vec::new());
        let paths = HuggingFaceOptions::new("default", "train").find_files(repository.clone()).unwrap();
        assert_eq!(
            paths.iter().map(FileSystemPath::path).collect::<Vec<_>>(),
            ["train/0.jsonl.gz", "train/1.jsonl.gz"],
        );
        assert_eq!(paths[1].read(), Ok(b"3".to_vec()));
        assert!(!server.requests.lock().unwrap().contains(&"/parquet".to_string()));

        assert_eq!(
            HuggingFaceOptions::new("other", "train").find_files(repository).err(),
            Some(DatasetError::InvalidArgument {
                message: "`team/data` has no configuration with the name `other`. The available ones are `default`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_hugging_face_dataset_open() {
        let files = vec![("train.jsonl", b"1\n2\n".to_vec())];
        let (repository, _server) = start_repository(Value::Null, files, Vec::new());
        let options = HuggingFaceOptions::new("default", "train");
        let paths = options.find_files(repository.clone()).unwrap();
        let dataset = HuggingFaceDataset::<u32>::open(repository.clone(), options).unwrap();

        // Overwrite the file before the dataset loads a block. The index and its data still belong to one commit.
        let path = FileSystemPath::new(Arc::new(repository), "train.jsonl");
        path.write(b"3\n4\n").unwrap();
        assert_eq!(path.read(), Ok(b"3\n4\n".to_vec()));
        assert_eq!(paths[0].read(), Ok(b"1\n2\n".to_vec()));
        assert_eq!(collect(&dataset), [1, 2]);
        assert_eq!(dataset.key(), key("team/data/default/train", &[b"1\n2\n"]));
    }

    #[test]
    fn test_hugging_face_dataset_key() {
        let files = vec![("0.jsonl", b"1\n".to_vec()), ("1.jsonl", b"2\n".to_vec())];
        let (repository, _server) = start_repository(Value::Null, files, Vec::new());
        let open = || {
            let options = HuggingFaceOptions::new("default", "train");
            HuggingFaceDataset::<u32>::open(repository.clone(), options).unwrap()
        };
        let dataset = open();
        assert_eq!(dataset.key(), key("team/data/default/train", &[b"1\n", b"2\n"]));

        // Statistics can be in the same branch as the examples. The split contains all files that are not hidden, so a
        // new file in a hidden directory does not change the key.
        let commit = repository.commit().unwrap();
        let path = FileSystemPath::new(Arc::new(repository.clone()), ".statistics/lengths.jsonl");
        let compute = |value: u32| Ok(value + 1);
        let statistics = ExampleStatistics::load_or_compute(&path, dataset.key(), &dataset, None, compute).unwrap();
        assert_eq!(*statistics, [2, 3]);
        assert_ne!(repository.commit(), Ok(commit));
        assert_eq!(open().key(), dataset.key());
        let load = |_| -> Result<u32, DatasetError> { unreachable!() };
        let statistics = ExampleStatistics::load_or_compute(&path, open().key(), &open(), None, load).unwrap();
        assert_eq!(*statistics, [2, 3]);
    }

    #[test]
    fn test_hugging_face_dataset_open_json_lines() {
        let card = json!({ "configs": [{ "config_name": "main", "data_files": "*.JSONL" }] });
        let lines = b"{\"text\": \"a\"}\n{\"text\": \"b\"}\n".to_vec();
        let last_line = b"{\"text\": \"c\"}";
        let files = vec![("0.JSONL", lines.clone()), ("1.JSONL", last_line.to_vec())];
        let (repository, server) = start_repository(card, files, Vec::new());
        let directory = tempfile::tempdir().unwrap();
        let index_path = directory.path().join("index.json");
        let file_options = FileOptions::new().with_index_path(index_path.as_path()).with_block_size(0);
        let options = HuggingFaceOptions::new("main", "train").with_file_options(file_options);
        let dataset = HuggingFaceDataset::<Example>::open(repository.clone(), options.clone()).unwrap();
        assert_eq!(collect(&dataset), ["a", "b", "c"].map(example));
        assert_eq!(dataset.key(), key("team/data/main/train", &[&lines, last_line]));
        assert_eq!(*dataset.block_lengths(), [1, 1, 1]);

        // The index file replaces the search for lines.
        server.requests.lock().unwrap().clear();
        let dataset = HuggingFaceDataset::<Example>::open(repository, options.clone()).unwrap();
        assert_eq!(dataset.len(), 3);
        assert_eq!(*server.requests.lock().unwrap(), Vec::<String>::new());

        // It does not apply to another commit, even if the files have the same names and sizes.
        let (repository, server) = start_repository(
            Value::Null,
            Vec::new(),
            vec![("0.JSONL", vec![b'\n'; 28]), ("1.JSONL", b"{\"text\": \"d\"}".to_vec())],
        );
        let repository = repository.with_revision("refs/convert/parquet");
        let options = HuggingFaceOptions { configuration: "default".to_string(), ..options };
        let dataset = HuggingFaceDataset::<Example>::open(repository, options).unwrap();
        assert_eq!(collect(&dataset), [example("d")]);
        assert!(server.requests.lock().unwrap().iter().any(|path| path.ends_with("/0.JSONL")));
    }

    #[test]
    fn test_hugging_face_dataset_open_parquet() {
        let files = vec![
            ("LICENSE", b"license".to_vec()),
            ("train-1.parquet", parquet_file(&["b", "c"])),
            ("train.parquet", parquet_file(&["d"])),
            ("train_0.parquet", parquet_file(&["e"])),
        ];
        let (repository, server) = start_repository(Value::Null, files, Vec::new());
        let options = HuggingFaceOptions::new("default", "train");
        let dataset = HuggingFaceDataset::<Example>::open(repository, options).unwrap();
        assert_eq!(collect(&dataset), ["b", "c", "d", "e"].map(example));
        assert!(!server.requests.lock().unwrap().contains(&"/parquet".to_string()));
    }

    #[test]
    fn test_hugging_face_dataset_open_conversion() {
        let files = vec![("dev.csv", b"text\nb".to_vec()), ("test.csv", b"text\nc".to_vec())];
        let converted = vec![
            ("default/partial-test/0000.parquet", parquet_file(&["c"])),
            // The complete conversion takes precedence, and files beside the Parquet shards do not contain examples.
            ("default/partial-validation/0000.parquet", parquet_file(&["other"])),
            ("default/validation/README.md", Vec::new()),
            ("default/validation/0000.parquet", parquet_file(&["a"])),
            ("default/validation/0001.parquet", parquet_file(&["b"])),
        ];
        let (repository, _server) = start_repository(json!({ "license": "mit" }), files, converted);
        let options = HuggingFaceOptions::new("default", "validation");
        let dataset = HuggingFaceDataset::<Example>::open(repository.clone(), options).unwrap();
        assert_eq!(collect(&dataset), ["a", "b"].map(example));
        assert_eq!(dataset.key(), key("team/data/default/validation", &[&parquet_file(&["a"]), &parquet_file(&["b"])]));

        // A partial conversion has to be accepted explicitly.
        let options = HuggingFaceOptions::new("default", "test");
        let message = "the Hub converted only the beginning of the split `test` of `team/data/default` to Parquet. \
                       Use `HuggingFaceOptions::with_partial_conversion` to accept this";
        assert_eq!(
            HuggingFaceDataset::<Example>::open(repository.clone(), options.clone()).err(),
            Some(DatasetError::InvalidArgument { message: message.to_string() }),
        );

        let options = options.with_partial_conversion(true);
        let dataset = HuggingFaceDataset::<Example>::open(repository, options).unwrap();
        assert_eq!(collect(&dataset), [example("c")]);
    }

    #[test]
    #[ignore = "reads public repositories on the Hugging Face Hub"]
    fn test_hugging_face_dataset_open_public_repositories() {
        /// A math problem from the dataset of school questions.
        #[derive(Deserialize)]
        struct Problem {
            question: String,
            answer: String,
        }

        /// A prompt from the CSV dataset.
        #[derive(Deserialize)]
        struct Prompt {
            act: String,
        }

        let repository = HuggingFaceFileSystem::dataset("openai/gsm8k").unwrap();
        let repository = repository.with_revision("740312add88f781978c0658806c59bc2815b9866");
        let options = HuggingFaceOptions::new("main", "test");
        let problems = HuggingFaceDataset::<Problem>::open(repository, options).unwrap();
        assert_eq!(problems.len(), 1319);

        let problem = problems.get(1318).unwrap();
        assert!(!problem.question.is_empty() && problem.answer.contains("#### "));

        // This repository contains a CSV file.
        let repository = HuggingFaceFileSystem::dataset("fka/prompts.chat").unwrap();
        let options = HuggingFaceOptions::new("default", "train");
        let prompts = HuggingFaceDataset::<Prompt>::open(repository, options).unwrap();
        assert!(!prompts.get(0).unwrap().act.is_empty());
    }

    #[test]
    fn test_find_files_configurations() {
        let card = json!({
            "configs": [
                { "config_name": "splits", "data_files": [
                    { "split": "train", "path": ["b/*.csv", "a/*.csv", "**/0.csv"] },
                    { "split": "test.x", "path": "./a/1.csv" },
                    { "split": "missing", "path": "c/*" },
                    { "split": "invalid", "path": "a**" },
                ] },
                { "config_name": "patterns", "data_files": ["a/1.csv", "b/0.csv"], "default": true },
                { "config_name": "names", "data_dir": "./b/" },
            ],
        });
        let files = ["README.md", "a/0.csv", "a/1.csv", "b/0.csv", "b/test.csv", "b/x/0.csv"];
        assert_eq!(
            find(&card, &files, "splits", "train").unwrap(),
            ["b/0.csv", "b/test.csv", "a/0.csv", "a/1.csv", "b/x/0.csv"],
        );
        assert_eq!(find(&card, &files, "splits", "test.x").unwrap(), ["a/1.csv"]);
        assert_eq!(find(&card, &files, "patterns", "train").unwrap(), ["a/1.csv", "b/0.csv"]);
        assert_eq!(find(&card, &files, "names", "test").unwrap(), ["b/test.csv"]);

        // Distinguish a bad pattern from one without any matching files.
        assert_eq!(
            find(&card, &files, "splits", "missing"),
            Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: "team/data".to_string(),
                message: "no file belongs to the split `missing` of the configuration `splits`".to_string(),
            })),
        );
        assert_eq!(
            find(&card, &files, "splits", "invalid"),
            Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: "README.md".to_string(),
                message: "the pattern `a**` is not valid: Pattern syntax error near position 0: recursive wildcards \
                          must form a single path component"
                    .to_string(),
            })),
        );

        // List the available configurations and splits for unknown names.
        assert_eq!(
            find(&card, &files, "other", "train"),
            Err(DatasetError::InvalidArgument {
                message: "`team/data` has no configuration with the name `other`. The available ones are `splits`, \
                          `patterns`, `names`"
                    .to_string(),
            }),
        );
        assert_eq!(
            find(&card, &files, "patterns", "test"),
            Err(DatasetError::InvalidArgument {
                message: "`team/data/patterns` has no split with the name `test`. The available ones are `train`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_find_files_default_splits() {
        let card = json!({});

        // Shards can belong to any split, and the presence of one disables the other rules.
        let files = ["data/my_split-00000-of-00002.csv", "data/my_split-00001-of-00002-ab.csv", "train.csv"];
        assert_eq!(find(&card, &files, "default", "my_split").unwrap(), files[..2]);
        assert_eq!(
            find(&card, &files, "default", "train"),
            Err(DatasetError::InvalidArgument {
                message: "`team/data/default` has no split with the name `train`. The available ones are `my_split`"
                    .to_string(),
            }),
        );

        // The names of directories take precedence over those of files.
        let files = ["my-eval.1/x/0.csv", "train/0.csv", "train/training/1.csv", "training/1.csv", "validation.csv"];
        assert_eq!(find(&card, &files, "default", "test").unwrap(), ["my-eval.1/x/0.csv"]);
        assert_eq!(
            find(&card, &files, "default", "train").unwrap(),
            ["train/0.csv", "train/training/1.csv", "training/1.csv"],
        );
        assert_eq!(
            find(&card, &files, "default", "validation"),
            Err(DatasetError::InvalidArgument {
                message:
                    "`team/data/default` has no split with the name `validation`. The available ones are `train`, \
                          `test`"
                        .to_string(),
            }),
        );

        // File keywords match only between separators.
        let files = ["dev.csv", "my_test_file.csv", "testing-0.csv", "trainer.csv", "x/valid.csv"];
        assert_eq!(find(&card, &files, "default", "test").unwrap(), ["my_test_file.csv", "testing-0.csv"]);
        assert_eq!(find(&card, &files, "default", "validation").unwrap(), ["x/valid.csv", "dev.csv"]);
        assert_eq!(
            find(&card, &files, "default", "train"),
            Err(DatasetError::InvalidArgument {
                message:
                    "`team/data/default` has no split with the name `train`. The available ones are `validation`, \
                          `test`"
                        .to_string(),
            }),
        );

        // Without any keyword, all files belong to one split.
        let files =
            [".hidden.csv", "LICENSE", "README.md", "__cache__/0.csv", "a.csv", "config.json", "x/.y/b.csv", "x/b.csv"];
        assert_eq!(find(&card, &files, "default", "train").unwrap(), ["a.csv", "x/b.csv"]);
    }

    #[test]
    fn test_find_files_script() {
        let files = ["data.py", "train.jsonl"];
        let card = json!({
            "configs": [
                { "config_name": "default" },
                { "config_name": "explicit", "data_dir": ".", "data_files": "*.jsonl" },
            ],
        });
        for card in [&json!({}), &card] {
            assert_eq!(
                find(card, &files, "default", "train"),
                Err(DatasetError::FileSystem(FileSystemError::Unsupported {
                    path: "team/data".to_string(),
                    message: "the dataset needs the Python script `data.py`, which Ryft cannot run".to_string(),
                })),
            );
        }

        // A configuration that names its files makes the script unnecessary for that configuration alone.
        assert_eq!(find(&card, &files, "explicit", "train").unwrap(), ["train.jsonl"]);
    }

    #[test]
    fn test_matching_files() {
        let files = [".a/b", "__a/b", "__b", "a/.b", "a/b", "a/config.json"];
        assert_eq!(matching_files("**", &files).unwrap(), ["__b", "a/b"]);
        assert_eq!(matching_files("*/b", &files).unwrap(), ["a/b"]);
        assert_eq!(matching_files(".*/b", &files).unwrap(), [".a/b"]);
        assert_eq!(matching_files("__*/*", &files).unwrap(), ["__a/b"]);
        assert_eq!(matching_files("a/.*", &files).unwrap(), ["a/.b"]);
        assert_eq!(matching_files("*/config.json", &files).unwrap(), ["a/config.json"]);
    }

    #[test]
    fn test_update_card() {
        let card = indoc! {"
            ---
            # Keep this comment.
            'configs':
              - config_name: main
                data_dir: old
                default: true

              - config_name: 'on'
                data_files: ['*.csv', \"a b\"]
            dataset_info:
            - config_name: main
              features: []
            # Keep this comment as well.
            tags: [a, b]
            ---
            ---
            # Title
        "};
        let metadata = json!({
            "configs": [
                { "config_name": "main", "data_dir": "old", "default": true },
                { "config_name": "on", "data_files": ["*.csv", "a b"], "features": {} },
            ],
            "dataset_info": [{ "config_name": "main", "features": [] }],
            "tags": ["a", "b"],
        });
        let Value::Object(metadata) = metadata else { unreachable!() };
        let splits = vec![("train", "main/train-*.parquet".to_string())];
        assert_eq!(
            update_card(card, metadata.clone(), "main", splits.clone()).unwrap(),
            indoc! {r#"
                ---
                # Keep this comment.
                configs:
                - config_name: main
                  data_files:
                  - path: main/train-*.parquet
                    split: train
                  default: true
                - config_name: "on"
                  data_files:
                  - "*.csv"
                  - "a b"
                  features: {}
                # Keep this comment as well.
                tags: [a, b]
                ---
                ---
                # Title
            "#},
        );

        // The first configuration of a repository without a card.
        assert_eq!(
            update_card("", Map::new(), "main", splits.clone()).unwrap(),
            indoc! {"
                ---
                configs:
                - config_name: main
                  data_files:
                  - path: main/train-*.parquet
                    split: train
                ---
            "},
        );

        let error = |message: &str| {
            Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: "README.md".to_string(),
                message: format!("cannot change the metadata: {message}"),
            }))
        };
        assert_eq!(update_card(card, Map::new(), "main", splits.clone()), error("cannot identify the `configs` entry"));
        assert_eq!(update_card("---\n", metadata, "main", splits.clone()), error("it has no end"));
        let metadata = Map::from_iter([("configs".to_string(), json!("main"))]);
        assert_eq!(update_card(card, metadata, "main", splits), error("`configs` is not a list"));
    }
}
