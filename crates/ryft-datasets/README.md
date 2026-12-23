<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-datasets-wordmark.svg"
    alt="ryft-datasets" width="525">
</p>

---

<p align="center">
  Datasets for Training Models in Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-datasets"><img
    src="https://img.shields.io/crates/v/ryft-datasets.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-datasets"><img
    src="https://docs.rs/ryft-datasets/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-datasets` reads, transforms, shuffles, and batches training examples of any type and computes statistics of them.
A `Dataset` can be read in sequence and continue from a saved position, even if it never ends. An `IndexedDataset` also
has a known length and can load the example at any index. Vectors and slices are datasets. So are JSON Lines, Parquet,
and Arrow files, and you can implement the traits for your own data.

## Example

This example splits four documents into words and keeps the documents with at most three words. It saves the word counts
in a file, so that a later run can load them instead of computing them again.

Run `cargo add ryft-datasets tempfile` in a Cargo project, put the following code in `src/main.rs` and run `cargo run`.

```rust
use ryft_datasets::{Dataset, DatasetIterator, ExampleStatistics, IndexedDataset};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let documents = vec!["a short one", "a document with many words", "short", "two words"];
    let examples = documents.map(|document| Ok(document.split(' ').collect::<Vec<_>>()));

    let directory = tempfile::tempdir()?;
    let path = directory.path().join("lengths.jsonl");
    let lengths = ExampleStatistics::load_or_compute(&path, "words", &examples, None, |words| Ok(words.len()))?;
    assert_eq!(*lengths, [3, 5, 1, 2]);

    let indices = (0..examples.len()).filter(|index| lengths[*index] <= 3);
    let examples = examples.select(indices)?;
    assert_eq!(examples.len(), 3);

    let mut iterator = examples.iterate(0, None)?;
    assert_eq!(iterator.next().transpose()?, Some(vec!["a", "short", "one"]));

    let position = iterator.position();
    let remaining = examples.iterate(0, Some(position))?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(remaining, [vec!["short"], vec!["two", "words"]]);

    Ok(())
}
```

`documents.map` returns a dataset that splits a document each time it is read. `ExampleStatistics::load_or_compute`
reads all four documents on worker threads and writes `[3, 5, 1, 2]` to the file. The second document has five words, so
`select` keeps the indices `0`, `2` and `3`. The first argument of `iterate` chooses a shard, and a dataset with random
access usually has just one. After the first example, the position is `1`. A new iterator that starts there returns the
other two documents.

Change the limit from `3` to `2` and the first document disappears as well. The program then stops at the assertion that
three documents remain.

## Combining Datasets

These functions return a new dataset and compute its examples when they are read.

| Function | Result |
|---|---|
| `map` | Applies a function to each example |
| `shuffle` | Shuffles the examples within windows of a given size |
| `select` | Keeps the examples at the given indices, in the given order |
| `expand` | Turns each example into a given number of outputs |
| `concatenate` | Appends another dataset with the same type of examples |

`map` and `shuffle` work for every `Dataset` and the other three require an `IndexedDataset`. Each function consumes the
dataset. Call it on a reference or an `Arc` to keep using the original, as in `(&examples).select(indices)`.

A function that fails returns a `DatasetError`. Wrap your own error type with `DatasetError::custom`. The error takes
the place of the example, so no failure is skipped silently.

## Reading Files

A `JsonLinesDataset` provides random access to files with one JSON value per line. It decodes each line into a type of
your choice. The following example also needs `serde` with its `derive` feature:

```rust
use serde::Deserialize;

use ryft_datasets::{Dataset, FileOptions, IndexedDataset, JsonLinesDataset};

#[derive(Debug, PartialEq, Deserialize)]
struct Problem {
    question: String,
    answer: Option<i64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("problems.jsonl");
    std::fs::write(&path, "{\"question\": \"6 * 7?\", \"answer\": 42}\n{\"question\": \"1 / 0?\"}\n")?;

    let problems = JsonLinesDataset::<Problem>::open([&path], FileOptions::new())?;
    assert_eq!(problems.len(), 2);
    assert_eq!(problems.get(1)?, Problem { question: "1 / 0?".to_string(), answer: None });

    let prompts = problems.map(|problem| Ok(format!("Question: {}", problem.question)));
    assert_eq!(prompts.get(0)?, "Question: 6 * 7?");

    Ok(())
}
```

If you change the type of `answer` to `i64`, reading the second example fails. The error names the file and the line.

The `parquet` feature adds two more datasets, which work the same way. `ParquetDataset` reads Parquet files, and
`ArrowDataset` reads a directory that `save_to_disk` of the Hugging Face `datasets` library wrote. Both match the
columns with the fields of your type, and `ParquetDataset` does not read the other columns at all.

To read remote files, pass paths of an `ObjectStoreFileSystem` from `ryft-core`. This needs the `object-store` feature
and, for a cloud backend, the `aws`, `gcp`, or `azure` feature of the `object_store` crate.

Datasets read files in blocks of about 256 KiB or more, so shuffling all examples of a remote dataset is slow. Pass the
`block_lengths` of the dataset to `Order::BlockShuffled` instead, which reads each block only once per epoch if the
blocks of a window fit into the cache. With `FileOptions::with_index_path`, later runs do not have to search the files
for these blocks again.

Compressed JSON Lines files provide no random access. The `compression` feature adds a `CompressedJsonLinesDataset` for
them, which you can use for [streaming](#streaming).

## Writing Files

With the `parquet` feature, a `ParquetWriter` writes the splits of any dataset as Parquet files:

```rust
use serde::{Deserialize, Serialize};

use ryft_datasets::{FileOptions, IndexedDataset, ParquetDataset, ParquetWriter};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Problem {
    question: String,
    answer: i64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("problems");
    let problems = [("6 * 7?", 42), ("1 + 1?", 2), ("2 - 5?", -3)];
    let problems = problems.map(|(question, answer)| Problem { question: question.to_string(), answer });
    ParquetWriter::new(path.as_path())?
        .write("train", &problems[..2].to_vec())?
        .write("test", &problems[2..].to_vec())?
        .finish()?;

    let test = ParquetDataset::<Problem>::open([path.join("test-00000.parquet")], FileOptions::new())?;
    assert_eq!(test.get(0)?, problems[2]);

    Ok(())
}
```

The files become visible together when you call `finish`. A split continues in another file after about 500 MiB, which
you can change with `with_file_size`. To write a dataset to the Hugging Face Hub, refer to the next section.

## Hugging Face Hub

The `hugging-face` feature opens a dataset on the [Hugging Face Hub](https://huggingface.co/datasets) by its name.
The following example also needs `ryft-core` with the same feature, `serde`, and a network connection:

```rust
use serde::Deserialize;

use ryft_core::HuggingFaceFileSystem;
use ryft_datasets::{DataLoader, FixedPlanner, HuggingFaceDataset, HuggingFaceOptions, IndexedDataset, Remainder};

#[derive(Deserialize)]
struct Problem {
    question: String,
    answer: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repository =
        HuggingFaceFileSystem::dataset("openai/gsm8k")?.with_revision("740312add88f781978c0658806c59bc2815b9866");
    let problems = HuggingFaceDataset::<Problem>::open(repository, HuggingFaceOptions::new("main", "train"))?;
    assert_eq!(problems.len(), 7473);

    let key = problems.key().to_string();
    let planner = FixedPlanner::new(&problems, 1, 8, Remainder::Drop)?;
    let mut loader = DataLoader::new(problems, planner, |_, problems| {
        Ok(problems.iter().map(|problem| problem.question.len() + problem.answer.len()).sum::<usize>())
    })?
    .with_key(key);
    let batch = loader.next().transpose()?.ok_or("there are no batches")?;
    assert_eq!(batch.value().len(), 8);

    Ok(())
}
```

`HuggingFaceOptions::new` takes the names of a configuration and a split, which the page of the dataset shows. Opening
the dataset lists its files, and reading an example only downloads the block that contains it. Without a revision, the
file system reads the latest commit. The key contains the commit, so a loader with this key cannot resume with other
data.

The dataset reads Parquet and uncompressed JSON Lines files directly. For other formats, it reads the Parquet files that
the Hub creates automatically. The Hub converts only the beginning of a large split, which you have to accept with
`with_partial_conversion`. Datasets that need a Python script are not supported. To stream compressed JSON Lines files
instead of their conversion, pass the result of `HuggingFaceOptions::find_files` to `CompressedJsonLinesDataset::open`.

Private and gated datasets need an access token. Call `with_token_from_environment` on the file system to read it from
`HF_TOKEN`, or pass it to `with_token`. The Hub also allows more requests with a token, which helps with datasets that
have thousands of files.

To upload a dataset, use `ParquetWriter::for_repository(repository, "default")` in place of `ParquetWriter::new`.
The second argument is the name of the configuration. `finish` creates one commit that replaces the files of this
configuration and updates its entry in the metadata of the dataset card. The rest of the card and all other files
stay the same. The repository must exist, which you can ensure with `HuggingFaceFileSystem::create_repository`.

## Shuffling

An `Order` decides the sequence in which each epoch (i.e., iteration over the whole dataset) visits its examples.
The following example shuffles six examples for two epochs and then continues from the middle of the second one:

```rust
use ryft_datasets::Order;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let examples = vec!["a", "b", "c", "d", "e", "f"];
    let order = Order::Shuffled { seed: 42 };

    let first = order.epoch(0, examples.len())?;
    assert_eq!(first.iter().map(|index| examples[index]).collect::<String>(), "fabecd");

    let second = order.epoch(1, examples.len())?;
    assert_eq!(second.iter().map(|index| examples[index]).collect::<String>(), "cefbda");

    let remaining = (3..second.len()).filter_map(|position| second.get(position));
    assert_eq!(remaining.map(|index| examples[index]).collect::<String>(), "bda");

    Ok(())
}
```

The epoch enters the computation next to the seed, so each epoch has its own order. `get` computes the index for one
position directly. Continuing from position `3` therefore does not go through the first three positions again, and a
large dataset needs no list of shuffled indices.

`Order::Sequential` keeps the order of the dataset. `Order::BlockShuffled` shuffles blocks of consecutive examples and
then mixes the examples of a few blocks at a time. Use it when loading one example means loading its whole block, as
with compressed or remote files.

## Mixing

`Order::Mixed` draws examples from several datasets in fixed proportions. The following example takes three math
problems for every code problem, although there are more of the latter:

```rust
use std::sync::Arc;

use ryft_datasets::{IndexedDataset, MixtureComponent, Order};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let math = vec!["m1", "m2"];
    let code = vec!["c1", "c2", "c3", "c4", "c5"];
    let components = Arc::new([
        MixtureComponent::new(&math, 3, Order::Shuffled { seed: 1 }),
        MixtureComponent::new(&code, 1, Order::Shuffled { seed: 2 }),
    ]);
    let order = Order::Mixed { components, epoch_length: 8 };

    let examples = math.concatenate(code);
    let epoch = order.epoch(0, examples.len())?;
    let visited = epoch.iter().map(|index| examples.get(index)).collect::<Result<Vec<_>, _>>()?;
    assert_eq!(visited, ["c4", "m2", "m1", "m1", "c2", "m2", "m1", "m2"]);

    Ok(())
}
```

Each block of four positions, which is the sum of the weights, contains exactly three math problems and one code
problem. After the third position, both math problems have appeared. Their order then starts another pass with a new
permutation, while the code problems are still in their first one. Such an epoch has no natural end, so you choose its
length. The next epoch continues every pass where this one stopped.

Change the weight of `math` from `3` to `1` and the two datasets alternate. Pass the order to `with_order` of a planner
to train on the mixture. The components must be in the same order as the concatenated datasets.

## Planning Batches

Batches of a fixed shape waste space when the examples differ in length. A `PackedPlanner` places several examples in
each row of a batch and only needs their sizes to do so. The following example packs six examples with a total of 18
tokens into three rows with space for eight tokens each:

```rust
use ryft_datasets::{BatchPlanner, EpochPlan, ExampleSize, ExampleStatistics, PackedPlanner, Remainder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let token_counts = [5, 4, 3, 3, 2, 1];
    let sizes = ExampleStatistics::new(token_counts.map(|count| ExampleSize::new([count], count)));

    let planner = PackedPlanner::new(sizes, [8], 3, Remainder::Pad)?;
    let plan = planner.plan(0)?;
    assert_eq!(plan.step_count(), 1);
    assert_eq!(plan.padding_fractions(), [0.25]);

    let batch = plan.batch(0).ok_or("the epoch has no batches")?;
    assert_eq!(batch.rows(), [vec![0, 2], vec![4], vec![1, 3, 5]]);

    Ok(())
}
```

The first row holds the examples `0` and `2` with five and three tokens, which fill it completely. So do the four, three
and one tokens of the last row. The six empty places in the middle row are a quarter of the batch. Lower the capacity
from `8` to `6` and the same examples fill all three rows without any padding.

The first argument of `ExampleSize::new` lists how much an example uses of each capacity. A second capacity can limit
the number of targets, for example. The other argument is the cost of the example, which is its number of tokens here.
The planner groups rows of similar cost into the same step, because devices wait for the one with the most work.

`FixedPlanner` places the same number of examples in every row instead, and `RecordedPlanner` repeats the batches of an
earlier run. Call `with_order` on the first two planners to shuffle the examples. Pass `Remainder::Drop` to leave out
the examples that do not fill the last batch, or `Remainder::Pad` to keep them in a batch with empty rows.

## Loading Batches

A `DataLoader` loads the examples of the planned batches on worker threads. You pass it a function that combines the
examples of one row. The following example pads each row to four tokens and continues a run after its first step:

```rust
use ryft_datasets::{DataLoader, DatasetError, FixedPlanner, Remainder};

fn loader() -> Result<DataLoader<Vec<u32>>, DatasetError> {
    let examples = vec![vec![1, 2], vec![3], vec![4, 5, 6], vec![7], vec![8, 9]];
    let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad)?;
    DataLoader::new(examples, planner, |_, examples| {
        let mut tokens = examples.concat();
        tokens.resize(4, 0);
        Ok(tokens)
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut training = loader()?;
    let batch = training.next().transpose()?.ok_or("there are no batches")?;
    assert_eq!(batch.value(), &[[1, 2, 0, 0], [3, 0, 0, 0]]);

    let mut resumed = loader()?;
    resumed.restore(training.state().clone())?;
    let batches = resumed.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(batches[0].value(), &[[4, 5, 6, 0], [7, 0, 0, 0]]);
    assert_eq!(batches[1].value(), &[[8, 9, 0, 0], [0, 0, 0, 0]]);

    Ok(())
}
```

Five examples do not fill three batches of two rows. `Remainder::Pad` therefore adds a row without examples, for which
the function returns only padding. Replace it with `Remainder::Drop` and the last batch disappears.

The state describes the last batch that you received, even if the loader is already working on later ones. You can
serialize it, and the `checkpoints` feature lets `ryft-checkpoints` save it with the rest of the training state.
Restoring fails if the planner has changed. Call `with_key` with the version of your data to detect other changes.

The loader stops after one epoch unless you call `with_epoch_count`. By default, it works on two batches ahead of the
current one and uses a thread for each processor. `wait_time` returns the time that your loop has spent waiting for
batches. If it keeps growing, try `with_worker_count` or `with_prefetch_count`.

## Streaming

A `StreamLoader` builds batches from any `Dataset`, such as compressed files or a generator that never ends. Each
row reads its own shards of the dataset, and a compressed file is one shard. The following example also needs the
`compression` feature and `flate2`. It reads two files into batches with two rows, which have space for four words each:

```rust
use std::fs::File;
use std::io::Write;

use flate2::Compression;
use flate2::write::GzEncoder;

use ryft_datasets::{CompressedJsonLinesDataset, DatasetError, StreamLoader};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let paths = ["0.jsonl.gz", "1.jsonl.gz"].map(|name| directory.path().join(name));
    let lines = ["\"a b c\"\n\"d e\"\n\"f\"\n", "\"g h\"\n\"i j\"\n\"k l m n\"\n"];
    for (path, lines) in paths.iter().zip(lines) {
        let mut encoder = GzEncoder::new(File::create(path)?, Compression::default());
        encoder.write_all(lines.as_bytes())?;
        encoder.finish()?;
    }

    let loader = || {
        let documents = CompressedJsonLinesDataset::<String>::open(&paths)?;
        let measure = |document: &String| Ok([document.split(' ').count() as u64]);
        StreamLoader::new(documents, measure, [4], 2, |_, documents| Ok::<_, DatasetError>(documents.join(" ")))
    };

    let mut training = loader()?;
    let batch = training.next().transpose()?.ok_or("there are no batches")?;
    assert_eq!(batch.value(), &["a b c", "g h i j"]);

    let mut resumed = loader()?;
    resumed.restore(training.state().clone())?;
    let batch = resumed.next().transpose()?.ok_or("there are no batches")?;
    assert_eq!(batch.value(), &["d e f", "k l m n"]);
    let batch = resumed.next().transpose()?.ok_or("there are no batches")?;
    assert_eq!(batch.value(), &["a b c", "g h i j"]);

    Ok(())
}
```

`measure` returns how much an example uses of each capacity of a row. A row takes examples in order until it is full or
the next one does not fit. The document `d e` does not fit into the first row of the first batch, so the next batch
starts with it. Raise the capacity from `4` to `5` and `a b c d e` becomes the first row.

After the last document of its files, a row starts with the first one again. The loader never ends, so your training
loop decides how many steps to run. Call `with_shuffle` to visit the shards of a row in a new order each time and to
shuffle their examples within windows. The dataset needs at least one shard per row.

If the examples have random access, prefer a `DataLoader`. It shuffles all of them, needs less padding, and can visit
each one exactly once, which matters for evaluation.

The state contains the position of every row. Restoring decompresses the current file of each row up to that position.
Each process of a distributed run only knows its own rows. To save all of them with `ryft-checkpoints`, use the
`StreamLoaderHandler` of the `checkpoints` feature. The run can then continue with another number of processes.

## Placing Batches on Devices

Enable the `xla` feature to receive each batch as global arrays on the devices of a mesh. The following example also
needs the `ryft` crate. It splits the four rows of a batch between two simulated CPU devices:

```rust
use ryft::pjrt::{ClientOptions, CpuClientOptions};
use ryft::xla::{Platform, Session};
use ryft::{Array, MeshAxis, MeshAxisType};
use ryft_datasets::{DataLoader, DatasetError, FixedPlanner, PlacedDataLoader, Remainder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
    let session = Session::builder().platform(Platform::Cpu).client_options(ClientOptions::CPU(options)).build()?;
    let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Auto)?])?;

    let examples = vec![1f32, 2.0, 3.0, 4.0];
    let planner = FixedPlanner::new(&examples, 1, 4, Remainder::Pad)?;
    let loader = DataLoader::new(examples, planner, |_, examples| {
        let inputs = Array::vector(vec![examples[0], -examples[0]]).map_err(DatasetError::custom)?;
        let target = Array::scalar(2.0 * examples[0]).map_err(DatasetError::custom)?;
        Ok((inputs, target))
    })?;

    let mut loader = PlacedDataLoader::new(loader, &session, mesh, "data")?;
    let batch = loader.next().transpose()?.ok_or("there are no batches")?;
    let (inputs, targets) = batch.into_value();
    assert_eq!(inputs.copy_to_host()?, Array::matrix(4, 2, vec![1f32, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0])?);
    assert_eq!(targets.copy_to_host()?, Array::vector(vec![2f32, 4.0, 6.0, 8.0])?);

    Ok(())
}
```

The function returns the host arrays of one row. They can form any `Parameterized` structure, such as the pair above,
and each batch has the same structure. The rows become the leading dimension of its arrays. A thread uploads the next
batch while your training step runs. A `PlacedDataLoader` also accepts a `StreamLoader`.

In a distributed run, create the same loader on every process. Each of them loads only the rows of its own devices.
Before the first batch, the processes compare their planners and positions through the distributed runtime of the
session, and all of them return an error if there is a difference. The state does not depend on the number of processes,
so a run can continue with more or fewer of them.

## Reusing Statistics

The file belongs to the key and to the number of examples that you pass to `ExampleStatistics::load_or_compute`. The key
in the example is `"words"`. If either one changes, the next call computes every statistic again and replaces the file.
The function cannot tell when the contents of the examples change. Include everything that affects the results in the
key, such as the version of the data and the name of a tokenizer.

The statistics follow the order of the dataset that they were computed from, so they do not line up with the result of
`select`. Pass the statistics of the selected examples to `ExampleStatistics::new` to get a value that does.

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
