use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use glob::{MatchOptions, Pattern};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use ryft_core::{FileSystemError, FileSystemPath, HuggingFaceFileSystem};

use crate::datasets::{Dataset, IndexedDataset, IndexedIterator};
use crate::errors::DatasetError;
use crate::files::{FileOptions, JsonLinesDataset, ParquetDataset};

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
    /// [`HuggingFaceDataset`] does this itself. Use this function to read the original files of a split
    /// in a format that it does not support. For example, pass the paths of compressed JSON Lines files to
    /// `CompressedJsonLinesDataset::open`, which needs the `compression` feature. Then identify the data by the
    /// [commit](HuggingFaceFileSystem::commit) of the repository in
    /// [`StreamLoader::with_key`](crate::StreamLoader::with_key).
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the configuration or the split does not exist. Returns
    /// [`DatasetError::FileSystem`] if the repository cannot be accessed or if it needs a script.
    pub fn find_files(&self, repository: HuggingFaceFileSystem) -> Result<Vec<FileSystemPath>, DatasetError> {
        let card = repository.card()?.unwrap_or_default();
        let files = find_files(repository.name(), &repository.files()?, card, &self.configuration, &self.split)?;
        Ok(join_files(repository, files))
    }
}

/// Examples of type `T` in one split of a dataset on the [Hugging Face Hub](https://huggingface.co/datasets).
///
/// The [file system](HuggingFaceFileSystem) determines the repository, the revision and the access token. The dataset
/// reads the files on demand and only downloads the [blocks](crate::files#blocks) that contain the requested examples.
///
/// ```rust,no_run
/// # use serde::Deserialize;
/// # use ryft_datasets::{DataLoader, FixedPlanner, HuggingFaceDataset, HuggingFaceOptions, IndexedDataset, Order};
/// # use ryft_datasets::Remainder;
/// # use ryft_core::HuggingFaceFileSystem;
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
/// belongs to the split `validation`. A split contains its files in the order of the patterns that match them, and then
/// in the order of their paths.
///
/// Datasets that need a Python script to locate their files are not supported.
///
/// # Formats
///
/// If a split consists of Parquet files or of uncompressed JSON Lines files, the dataset reads them directly.
/// The latter must have the extension `jsonl` or `ndjson`. For all other splits, it reads the
/// [Parquet files](https://huggingface.co/docs/dataset-viewer/parquet) that the Hub created from them. The Hub only
/// does this for the latest commit of the `main` branch, and only for the beginning of a large split. Refer to
/// [`HuggingFaceOptions::with_partial_conversion`] for the latter case. [`HuggingFaceOptions::find_files`] provides the
/// original files, such as compressed JSON Lines files.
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
    /// This lists the files in the repository and then finds the blocks of the split like [`ParquetDataset::open`]
    /// or [`JsonLinesDataset::open`].
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the configuration or the split does not exist, or if the Hub
    /// converted only the beginning of the split and the options do not accept that. Returns
    /// [`DatasetError::FileSystem`] if a file cannot be read or if the repository needs a script.
    pub fn open(repository: HuggingFaceFileSystem, options: HuggingFaceOptions) -> Result<Self, DatasetError> {
        let mut paths = options.find_files(repository.clone())?;
        let HuggingFaceOptions { configuration, split, mut file_options, allow_partial_conversion } = options;
        let mut key = format!("{}@{}/{configuration}/{split}", repository.name(), repository.commit()?);
        let has_extension = |extensions: &[&str]| {
            paths.iter().all(|path| {
                let extension = path.path().extension().and_then(|extension| extension.to_str());
                extension.is_some_and(|extension| extensions.iter().any(|other| other.eq_ignore_ascii_case(extension)))
            })
        };

        let open_json_lines = has_extension(&["jsonl", "ndjson"]);
        if !open_json_lines && !has_extension(&["parquet"]) {
            let conversion = repository.parquet_conversion()?;
            let files = conversion.files()?;
            let files =
                find_converted_files(conversion.name(), files, &configuration, &split, allow_partial_conversion)?;
            key.push_str(&format!("/parquet@{}", conversion.commit()?));
            paths = join_files(conversion, files);
        }

        file_options.key = Some(key.clone());
        let examples = if open_json_lines {
            Examples::JsonLines(JsonLinesDataset::open(paths, file_options)?)
        } else {
            Examples::Parquet(ParquetDataset::open(paths, file_options)?)
        };

        Ok(Self { examples, key })
    }

    /// Returns a string that identifies the examples of this dataset. It contains the names of the repository,
    /// the configuration and the split, and the hash of each commit that the dataset reads.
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

    // The naming rules do not apply to a dataset with a script, because only the script knows its files.
    let script = format!("{}.py", name.rsplit('/').next().unwrap_or(name));
    if files.contains(&script) && configurations.iter().all(|configuration| configuration.data_files.is_none()) {
        let message = format!("the dataset needs the Python script `{script}`, which Ryft cannot run");
        return Err(FileSystemError::Unsupported { path: name.to_string(), message }.into());
    }

    if configurations.is_empty() {
        let config_name = "default".to_string();
        configurations.push(Configuration { config_name, data_dir: None, data_files: None });
    }

    let Some(index) = configurations.iter().position(|other| other.config_name == configuration) else {
        let names = configurations.iter().map(|other| other.config_name.as_str());
        return Err(unknown_name_error(name, "configuration", configuration, names));
    };

    // The patterns are relative to the directory of the configuration.
    let Configuration { data_dir, data_files, .. } = configurations.swap_remove(index);
    let directory = data_dir.unwrap_or_default();
    let directory = directory.trim_start_matches("./").trim_matches('/');
    let prefix = if directory.is_empty() { String::new() } else { format!("{directory}/") };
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
    files: Vec<String>,
    configuration: &str,
    split: &str,
    allow_partial_conversion: bool,
) -> Result<Vec<String>, DatasetError> {
    let complete = format!("{configuration}/{split}/");
    let partial = format!("{configuration}/partial-{split}/");
    let is_partial = files.iter().any(|file| file.starts_with(&partial));
    if is_partial && !allow_partial_conversion {
        return Err(DatasetError::InvalidArgument {
            message: format!(
                "the Hub converted only the beginning of the split `{split}` of `{name}/{configuration}` to Parquet. \
                 Use `HuggingFaceOptions::with_partial_conversion` to accept this",
            ),
        });
    }

    let directory = if is_partial { partial } else { complete };
    let files = files.into_iter().filter(|file| file.starts_with(&directory)).collect::<Vec<_>>();
    if files.is_empty() {
        let message = format!("the Hub did not convert the split `{split}` of `{configuration}` to Parquet");
        return Err(FileSystemError::Unsupported { path: name.to_string(), message }.into());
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
        let pattern = |split: &str| format!("data/{}{}", Pattern::escape(split), SHARD_PATTERN);
        return Ok(splits.into_iter().map(|split| (split.clone(), vec![pattern(&split)])).collect());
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

/// Returns the elements of `files` that match `pattern`. Leaves out hidden files and the [`IGNORED_FILES`],
/// unless the pattern names them.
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
        let mut names = IGNORED_FILES.iter();
        names.any(|name| Path::new(file).ends_with(name) && !Path::new(pattern).ends_with(name))
    };

    let options = MatchOptions { require_literal_separator: true, ..MatchOptions::new() };

    Ok(files
        .iter()
        .copied()
        .filter(|file| {
            matcher.matches_with(file, options)
                && hidden_name_count(file) == hidden_name_count(pattern)
                && !is_ignored(file)
        })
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

    if let Some(entry) = configurations[index].as_object_mut() {
        entry.remove("data_dir");
        entry.insert("data_files".to_string(), files.into());
    }

    // This entry has the sizes and columns of the old files. Loading the dataset in Python would check them.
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

    let mut changed = vec![("configs", Some(Value::Array(configurations)))];
    if entries.iter().any(|line| line.starts_with("dataset_info:")) {
        changed.push(("dataset_info", info));
    }
    for (key, value) in changed {
        // An entry ends before the next line that is not indented. The elements of a list do not need an indentation.
        let is_part = |line: &&String| line.trim().is_empty() || line.starts_with([' ', '\t', '-', '#']);
        let start = entries.iter().position(|line| line.strip_prefix(key).is_some_and(|rest| rest.starts_with(':')));
        let start = start.unwrap_or(entries.len());
        let length = entries[start..].iter().skip(1).take_while(is_part).count() + 1;
        let mut rendered = Vec::new();
        if let Some(value) = value {
            render_yaml(key, &value, 0, &mut rendered);
        }
        entries.splice(start..(start + length).min(entries.len()), rendered);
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
fn unknown_name_error<'n>(
    parent: &str,
    kind: &str,
    name: &str,
    available: impl Iterator<Item = &'n str>,
) -> DatasetError {
    let available = available.map(|name| format!("`{name}`")).collect::<Vec<_>>().join(", ");
    DatasetError::InvalidArgument {
        message: format!("`{parent}` has no {kind} with the name `{name}`. The available ones are {available}"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    use arrow_array::{ArrayRef, RecordBatch, StringArray};
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use indoc::indoc;
    use parquet::arrow::ArrowWriter;
    use pretty_assertions::assert_eq;
    use serde::Serialize;

    use crate::files::ParquetWriter;
    use crate::files::tests::collect;

    use super::*;

    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    struct Example {
        text: String,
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

    /// Starts a server that stands in for the Hub and returns a file system for the dataset `team/data` on it, along
    /// with the paths of all requests. The commit `original` of the dataset has the given `card` and `files`. The Hub
    /// converted it to the `converted` files, which the commit `converted` contains.
    fn test_repository(
        card: Value,
        files: Vec<(&str, Vec<u8>)>,
        converted: Vec<(&str, Vec<u8>)>,
    ) -> (HuggingFaceFileSystem, Arc<Mutex<Vec<String>>>) {
        let mut responses = HashMap::new();
        responses.insert("/parquet".to_string(), b"{}".to_vec());
        responses.insert("/api/datasets/team/data/preupload/main".to_string(), br#"{"files":[]}"#.to_vec());
        for (revision, commit, card, files) in
            [("main", "original", card, files), ("refs%2Fconvert%2Fparquet", "converted", Value::Null, converted)]
        {
            let commit_info = json!({ "sha": commit, "cardData": card }).to_string().into_bytes();
            responses.insert(format!("/api/datasets/team/data/revision/{revision}"), commit_info);
            let entries =
                files.iter().map(|(path, bytes)| json!({ "type": "file", "path": path, "size": bytes.len() }));
            let listing = json!(entries.collect::<Vec<_>>()).to_string().into_bytes();
            responses.insert(format!("/api/datasets/team/data/tree/{commit}"), listing);
            for (path, bytes) in files {
                responses.insert(format!("/datasets/team/data/resolve/{commit}/{path}"), bytes);
            }
        }

        // Another commit replaces the files of the original one.
        let commit = |responses: &mut HashMap<String, Vec<u8>>, body: &[u8]| {
            let listing = "/api/datasets/team/data/tree/original";
            let mut entries = serde_json::from_slice::<Vec<Value>>(&responses[listing]).unwrap();
            for line in body.split(|byte| *byte == b'\n').skip(1).filter(|line| !line.is_empty()) {
                let line = serde_json::from_slice::<Value>(line).unwrap();
                let path = line["value"]["path"].as_str().unwrap();
                entries.retain(|entry| entry["path"] != path);
                if line["key"] == "file" {
                    let contents = STANDARD.decode(line["value"]["content"].as_str().unwrap()).unwrap();
                    entries.push(json!({ "type": "file", "path": path, "size": contents.len() }));
                    responses.insert(format!("/datasets/team/data/resolve/published/{path}"), contents);
                }
            }
            for (path, value) in [("revision", json!({ "sha": "published" })), ("tree", json!(entries))] {
                responses.insert(format!("/api/datasets/team/data/{path}/published"), value.to_string().into_bytes());
            }
            br#"{"commitOid":"published"}"#.to_vec()
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(&stream);
                let lines = reader.by_ref().lines().map_while(Result::ok);
                let lines = lines.take_while(|line| !line.is_empty()).collect::<Vec<_>>();
                let Some(target) = lines.first().and_then(|line| line.split(' ').nth(1)) else { continue };
                let path = target.split('?').next().unwrap();
                log.lock().unwrap().push(path.to_string());
                let length = lines.iter().find_map(|line| line.strip_prefix("content-length: "));
                let mut body = vec![0; length.map_or(0, |length| length.parse().unwrap())];
                reader.read_exact(&mut body).unwrap();
                if path.ends_with("/commit/main") {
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
        (HuggingFaceFileSystem::dataset("team/data").unwrap().with_endpoint(&endpoint).unwrap(), requests)
    }

    /// Calls [`find_files`] for the dataset `team/data` with the given `card` and `files`.
    fn find(card: Value, files: &[&str], configuration: &str, split: &str) -> Result<Vec<String>, String> {
        let files = files.iter().map(|file| file.to_string()).collect::<Vec<_>>();
        find_files("team/data", &files, Card::deserialize(card).unwrap(), configuration, split)
            .map_err(|error| error.to_string())
    }

    #[test]
    fn test_hugging_face_options_find_files() {
        let files = vec![
            ("test.jsonl.gz", b"1".to_vec()),
            ("train/0.jsonl.gz", b"2".to_vec()),
            ("train/1.jsonl.gz", b"3".to_vec()),
        ];
        let (repository, requests) = test_repository(Value::Null, files, Vec::new());
        let paths = HuggingFaceOptions::new("default", "train").find_files(repository.clone()).unwrap();
        assert_eq!(
            paths.iter().map(FileSystemPath::path).collect::<Vec<_>>(),
            ["train/0.jsonl.gz", "train/1.jsonl.gz"]
        );
        assert_eq!(paths[1].read(), Ok(b"3".to_vec()));
        assert!(!requests.lock().unwrap().contains(&"/parquet".to_string()));

        assert_eq!(
            HuggingFaceOptions::new("other", "train").find_files(repository).err(),
            Some(DatasetError::InvalidArgument {
                message: "`team/data` has no configuration with the name `other`. The available ones are `default`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_hugging_face_dataset_open_json_lines() {
        let card = json!({ "configs": [{ "config_name": "main", "data_files": "*.JSONL" }] });
        let lines = b"{\"text\": \"a\"}\n{\"text\": \"b\"}\n".to_vec();
        let files = vec![("0.JSONL", lines), ("1.JSONL", b"{\"text\": \"c\"}".to_vec())];
        let (repository, requests) = test_repository(card, files, Vec::new());
        let directory = tempfile::tempdir().unwrap();
        let index_path = directory.path().join("index.json");
        let file_options = FileOptions::new().with_index_path(index_path.as_path()).with_block_size(0);
        let options = HuggingFaceOptions::new("main", "train").with_file_options(file_options);
        let dataset = HuggingFaceDataset::<Example>::open(repository.clone(), options.clone()).unwrap();
        assert_eq!(collect(&dataset), ["a", "b", "c"].map(example));
        assert_eq!(dataset.key(), "team/data@original/main/train");
        assert_eq!(*dataset.block_lengths(), [1, 1, 1]);

        // The index file replaces the search for lines.
        requests.lock().unwrap().clear();
        let dataset = HuggingFaceDataset::<Example>::open(repository, options.clone()).unwrap();
        assert_eq!(dataset.len(), 3);
        assert_eq!(*requests.lock().unwrap(), Vec::<String>::new());

        // It does not apply to another commit, even if the files have the same names and sizes.
        let (repository, requests) = test_repository(
            Value::Null,
            Vec::new(),
            vec![("0.JSONL", vec![b'\n'; 28]), ("1.JSONL", b"{\"text\": \"d\"}".to_vec())],
        );
        let repository = repository.with_revision("refs/convert/parquet");
        let options = HuggingFaceOptions { configuration: "default".to_string(), ..options };
        let dataset = HuggingFaceDataset::<Example>::open(repository, options).unwrap();
        assert_eq!(collect(&dataset), [example("d")]);
        assert!(requests.lock().unwrap().iter().any(|path| path.ends_with("/0.JSONL")));
    }

    #[test]
    fn test_hugging_face_dataset_open_parquet() {
        let files = vec![
            ("LICENSE", b"license".to_vec()),
            ("train-1.parquet", parquet_file(&["b", "c"])),
            ("train.parquet", parquet_file(&["d"])),
            ("train_0.parquet", parquet_file(&["e"])),
        ];
        let (repository, requests) = test_repository(Value::Null, files, Vec::new());
        let options = HuggingFaceOptions::new("default", "train");
        let dataset = HuggingFaceDataset::<Example>::open(repository, options).unwrap();
        assert_eq!(collect(&dataset), ["b", "c", "d", "e"].map(example));
        assert!(!requests.lock().unwrap().contains(&"/parquet".to_string()));
    }

    #[test]
    fn test_hugging_face_dataset_open_conversion() {
        let files = vec![("dev.csv", b"text\nb".to_vec()), ("test.csv", b"text\nc".to_vec())];
        let converted = vec![
            ("default/partial-test/0000.parquet", parquet_file(&["c"])),
            ("default/validation/0000.parquet", parquet_file(&["a"])),
            ("default/validation/0001.parquet", parquet_file(&["b"])),
        ];
        let (repository, _) = test_repository(json!({ "license": "mit" }), files, converted);
        let options = HuggingFaceOptions::new("default", "validation");
        let dataset = HuggingFaceDataset::<Example>::open(repository.clone(), options).unwrap();
        assert_eq!(collect(&dataset), ["a", "b"].map(example));
        assert_eq!(dataset.key(), "team/data@original/default/validation/parquet@converted");

        // A partial conversion has to be accepted explicitly.
        let options = HuggingFaceOptions::new("default", "test");
        let error = HuggingFaceDataset::<Example>::open(repository.clone(), options.clone()).map(drop).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid dataset argument: the Hub converted only the beginning of the split `test` of \
             `team/data/default` to Parquet. Use `HuggingFaceOptions::with_partial_conversion` to accept this",
        );
        let options = options.with_partial_conversion(true);
        let dataset = HuggingFaceDataset::<Example>::open(repository, options).unwrap();
        assert_eq!(collect(&dataset), [example("c")]);
    }

    #[test]
    fn test_parquet_writer_for_repository() {
        let card = b"---\nlicense: mit\n---\n# Numbers\n".to_vec();
        let files = vec![("README.md", card), ("data/old.parquet", Vec::new()), ("other/file", Vec::new())];
        let (repository, _) = test_repository(json!({ "license": "mit" }), files, Vec::new());
        let (train, test) = (["a", "b"].map(example).to_vec(), vec![example("c")]);
        let writer = ParquetWriter::for_repository(repository.clone(), "default").unwrap();
        writer.write("train", &train).unwrap().write("test", &test).unwrap().finish().unwrap();
        assert_eq!(repository.commit(), Ok("published".to_string()));
        assert_eq!(
            repository.files().unwrap(),
            ["README.md", "data/test-00000.parquet", "data/train-00000.parquet", "other/file"],
        );
        let path = FileSystemPath::new(Arc::new(repository.clone()), "README.md");
        assert_eq!(
            String::from_utf8(path.read().unwrap()).unwrap(),
            indoc! {"
                ---
                license: mit
                configs:
                - config_name: default
                  data_files:
                  - path: data/train-*.parquet
                    split: train
                  - path: data/test-*.parquet
                    split: test
                ---
                # Numbers
            "},
        );
        for (split, examples) in [("train", train), ("test", test)] {
            let options = HuggingFaceOptions::new("default", split);
            let dataset = HuggingFaceDataset::<Example>::open(repository.clone(), options).unwrap();
            assert_eq!(collect(&dataset), examples);
        }

        for name in ["", "data", "..", "a/b"] {
            let message = format!("`{name}` is not a valid name for a configuration");
            let error = DatasetError::InvalidArgument { message };
            assert_eq!(ParquetWriter::for_repository(repository.clone(), name).err(), Some(error));
        }
    }

    #[test]
    #[ignore = "reads public repositories on the Hugging Face Hub"]
    fn test_hugging_face_dataset_open_public_repositories() {
        #[derive(Deserialize)]
        struct Problem {
            question: String,
            answer: String,
        }

        let repository = HuggingFaceFileSystem::dataset("openai/gsm8k").unwrap();
        let repository = repository.with_revision("740312add88f781978c0658806c59bc2815b9866");
        let options = HuggingFaceOptions::new("main", "test");
        let problems = HuggingFaceDataset::<Problem>::open(repository, options).unwrap();
        assert_eq!(problems.len(), 1319);
        let problem = problems.get(1318).unwrap();
        assert!(!problem.question.is_empty() && problem.answer.contains("#### "));

        #[derive(Deserialize)]
        struct Prompt {
            act: String,
        }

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
        let find = |configuration, split| find(card.clone(), &files, configuration, split);
        assert_eq!(find("splits", "train").unwrap(), ["b/0.csv", "b/test.csv", "a/0.csv", "a/1.csv", "b/x/0.csv"],);
        assert_eq!(find("splits", "test.x").unwrap(), ["a/1.csv"]);
        assert_eq!(find("patterns", "train").unwrap(), ["a/1.csv", "b/0.csv"]);
        assert_eq!(find("names", "test").unwrap(), ["b/test.csv"]);
        assert_eq!(
            find("splits", "missing").unwrap_err(),
            "invalid file or directory `team/data`: no file belongs to the split `missing` of the configuration \
             `splits`",
        );
        assert_eq!(
            find("splits", "invalid").unwrap_err(),
            "invalid file or directory `README.md`: the pattern `a**` is not valid: Pattern syntax error near \
             position 0: recursive wildcards must form a single path component",
        );
        assert_eq!(
            find("other", "train").unwrap_err(),
            "invalid dataset argument: `team/data` has no configuration with the name `other`. The available ones \
             are `splits`, `patterns`, `names`",
        );
        assert_eq!(
            find("patterns", "test").unwrap_err(),
            "invalid dataset argument: `team/data/patterns` has no split with the name `test`. The available ones \
             are `train`",
        );
    }

    #[test]
    fn test_find_files_default_splits() {
        let find = |files: &[&str], split| find(json!({}), files, "default", split);

        // Shards can belong to any split, and the presence of one disables the other rules.
        let files = ["data/my_split-00000-of-00002.csv", "data/my_split-00001-of-00002-ab.csv", "train.csv"];
        assert_eq!(find(&files, "my_split").unwrap(), files[..2]);
        assert_eq!(
            find(&files, "train").unwrap_err(),
            "invalid dataset argument: `team/data/default` has no split with the name `train`. The available ones \
             are `my_split`",
        );

        // The names of directories take precedence over those of files.
        let files = ["my-eval.1/x/0.csv", "train/0.csv", "train/training/1.csv", "training/1.csv", "validation.csv"];
        assert_eq!(find(&files, "test").unwrap(), ["my-eval.1/x/0.csv"]);
        assert_eq!(find(&files, "train").unwrap(), ["train/0.csv", "train/training/1.csv", "training/1.csv"]);
        assert!(find(&files, "validation").is_err());

        let files = ["dev.csv", "my_test_file.csv", "testing-0.csv", "trainer.csv", "x/valid.csv"];
        assert_eq!(find(&files, "test").unwrap(), ["my_test_file.csv", "testing-0.csv"]);
        assert_eq!(find(&files, "validation").unwrap(), ["x/valid.csv", "dev.csv"]);
        assert!(find(&files, "train").is_err());

        // Without any keyword, all files belong to one split.
        let files =
            [".hidden.csv", "LICENSE", "README.md", "__cache__/0.csv", "a.csv", "config.json", "x/.y/b.csv", "x/b.csv"];
        assert_eq!(find(&files, "train").unwrap(), ["a.csv", "x/b.csv"]);
    }

    #[test]
    fn test_find_files_script() {
        let files = ["data.py", "train.jsonl"];
        for card in [json!({}), json!({ "configs": [{ "config_name": "default" }] })] {
            assert_eq!(
                find(card, &files, "default", "train").unwrap_err(),
                "unsupported file system operation at `team/data`: the dataset needs the Python script `data.py`, \
                 which Ryft cannot run",
            );
        }

        // A card that names the files makes the script unnecessary.
        let card = json!({ "configs": [{ "config_name": "default", "data_files": "*.jsonl" }] });
        assert_eq!(find(card, &files, "default", "train").unwrap(), ["train.jsonl"]);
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
            configs:
              - config_name: main
                data_dir: old
                default: true

              - config_name: 'on'
                data_files: ['*.csv', \"a b\"]
            dataset_info:
            - config_name: main
              features: []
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
        let splits = || vec![("train", "main/train-*.parquet".to_string())];
        assert_eq!(
            update_card(card, metadata.clone(), "main", splits()).unwrap(),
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
                tags: [a, b]
                ---
                ---
                # Title
            "#},
        );

        // The first configuration of a repository without a card.
        assert_eq!(
            update_card("", Map::new(), "main", splits()).unwrap(),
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
        assert_eq!(update_card("---\n", metadata, "main", splits()), error("it has no end"));
        let metadata = Map::from_iter([("configs".to_string(), json!("main"))]);
        assert_eq!(update_card(card, metadata, "main", splits()), error("`configs` is not a list"));
    }
}
