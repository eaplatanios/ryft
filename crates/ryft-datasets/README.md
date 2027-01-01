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

`ryft-datasets` reads, transforms, shuffles and batches training examples of any type. It can also compute and save
statistics for each example. You can read a `Dataset` in sequence and continue from a saved position, even if it never
ends. An `IndexedDataset` also has a known length and can load the example at any index. Vectors, slices, JSON Lines
files, Parquet files and Arrow datasets support random access. You can implement the traits for your own data.

The `datasets` feature of `ryft` exposes this crate as `ryft::datasets` and includes support for Parquet, Arrow and
compressed files. To choose the `parquet` and `compression` features independently, depend on `ryft-datasets` directly.

## Example

This example splits four documents into words and keeps the documents with at most three words. It saves the word counts
in a temporary file. Use a persistent path to reuse the counts across runs.

You can skip XLA for this example. In a Cargo project, run `cargo add ryft --no-default-features --features datasets`
and `cargo add tempfile`. Put the following code in `src/main.rs` and run `cargo run`.

```rust
use std::error::Error;

use tempfile::tempdir;

use ryft::datasets::{Dataset, DatasetIterator, ExampleStatistics, IndexedDataset};

fn main() -> Result<(), Box<dyn Error>> {
    let documents = vec!["a short one", "a document with many words", "short", "two words"];
    let examples = documents.map(|document| Ok(document.split(' ').collect::<Vec<_>>()));

    let directory = tempdir()?;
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
reads all four documents and saves the counts `[3, 5, 1, 2]` in the file. The second document has five words, so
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

A function that fails returns a `DatasetError`. Wrap your own errors with `DatasetError::custom`. An iterator returns
the error in place of the failed example.

## Reading Files

A `JsonLinesDataset` provides random access to files with one JSON value per line. It decodes each line into a type of
your choice. To run the example, add `serde` with its `derive` feature and `tempfile`.

```rust
use std::error::Error;
use std::fs;

use serde::Deserialize;
use tempfile::tempdir;

use ryft::datasets::{Dataset, FileOptions, IndexedDataset, JsonLinesDataset};

#[derive(Debug, PartialEq, Deserialize)]
struct Problem {
    question: String,
    answer: Option<i64>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let path = directory.path().join("problems.jsonl");
    fs::write(&path, "{\"question\": \"6 * 7?\", \"answer\": 42}\n{\"question\": \"1 / 0?\"}\n")?;

    let problems = JsonLinesDataset::<Problem>::open([&path], FileOptions::new())?;
    assert_eq!(problems.len(), 2);
    assert_eq!(problems.get(1)?, Problem { question: "1 / 0?".to_string(), answer: None });

    let prompts = problems.map(|problem| Ok(format!("Question: {}", problem.question)));
    assert_eq!(prompts.get(0)?, "Question: 6 * 7?");

    Ok(())
}
```

If you change the type of `answer` to `i64`, reading the second example fails. The error names the file and the line.

Two other datasets work the same way. `ParquetDataset` reads Parquet files, and `ArrowDataset` reads a directory that
`save_to_disk` of the Hugging Face `datasets` library wrote. Both match the columns with the fields of your type, and
`ParquetDataset` does not read the other columns at all.

To read remote files, enable the `object-store` feature of `ryft` and pass paths from a `ryft::ObjectStoreFileSystem`.
For a cloud backend, also enable the `aws`, `gcp` or `azure` feature of the `object_store` crate.

By default, datasets read files in blocks of about 256 KiB or more. Shuffling all examples of a remote dataset can
download the same block many times. Pass the `block_lengths` of the dataset to `Order::BlockShuffled` to keep reads
within a window of blocks that fits in the cache. With `FileOptions::with_index_path`, later runs can reuse the index.
Delete it if the contents of a file change without a change in size.

Compressed JSON Lines files provide no random access. Use `CompressedJsonLinesDataset` for [streaming](#streaming).

## Writing Files

A `ParquetWriter` writes each split of a dataset as one or more Parquet files. The example also needs `serde` with its
`derive` feature and `tempfile`.

```rust
use std::error::Error;

use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use ryft::datasets::{FileOptions, IndexedDataset, ParquetDataset, ParquetWriter};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Problem {
    question: String,
    answer: i64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let path = directory.path().join("problems");
    let problems = [("6 * 7?", 42), ("1 + 1?", 2), ("2 - 5?", -3)];
    let problems = problems.map(|(question, answer)| Problem { question: question.to_string(), answer });

    ParquetWriter::new(path.as_path())?
        .write("train", &problems[..2])?
        .write("test", &problems[2..])?
        .finish()?;

    let test = ParquetDataset::<Problem>::open([path.join("test-00000.parquet")], FileOptions::new())?;
    assert_eq!(test.get(0)?, problems[2]);

    Ok(())
}
```

On a local disk, `finish` makes the files visible together. On an object store, each file becomes visible as soon as it
is complete and stays there if a later write fails. A split continues in another file after about 500 MiB. Change that
limit with `with_file_size`.

## Hugging Face Hub

To open a dataset on the [Hugging Face Hub](https://huggingface.co/datasets) by name, enable both `datasets` and
`hugging-face` on `ryft`. This example also needs `serde` with its `derive` feature and a network connection.

```rust
use std::error::Error;

use serde::Deserialize;

use ryft::HuggingFaceFileSystem;
use ryft::datasets::{DataLoader, FixedPlanner, HuggingFaceDataset, HuggingFaceOptions, IndexedDataset, Remainder};

#[derive(Deserialize)]
struct Problem {
    question: String,
    answer: String,
}

fn main() -> Result<(), Box<dyn Error>> {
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

`HuggingFaceOptions::new` takes the names of a configuration and a split, both listed on the dataset page. Opening this
Parquet dataset reads file metadata. Reading an example downloads the block that contains it. Without a revision, the
file system reads the latest commit on `main`. The key identifies the repository, configuration, split and contents of
the files that the split reads. A commit that only updates the dataset card leaves the key unchanged. If the examples
change, the loader rejects the saved position.

The dataset reads Parquet and uncompressed JSON Lines files directly. For other formats, it needs a Parquet conversion
on the Hub that matches the requested commit. If the Hub converted only the beginning of a split, you must opt in with
`with_partial_conversion(true)`. Datasets that need a Python script are unsupported. To stream compressed JSON Lines
files directly, pass the result of `HuggingFaceOptions::find_files` to `CompressedJsonLinesDataset::open`.

Private and gated datasets need an access token. Call `with_token_from_environment` on the file system to read it from
`HF_TOKEN`, or pass it to `with_token`. The Hub also allows more requests with a token, which helps with datasets that
have thousands of files.

To upload a dataset, open a repository you can write to. Use a branch such as `main` for the revision. The pinned commit
above is read-only. Use `HuggingFaceFileSystem::create_repository` to create the repository if needed.

`ParquetWriter::for_repository(repository, "default")` writes the configuration named `default` to the `data` directory.
Other configurations use their own names as directory names. **The commit replaces the entire directory**, including any
unrelated files in it. Calling `finish` publishes the new files and updates the metadata of the dataset card in the same
commit.

## Shuffling

An `Order` decides which examples to visit in each epoch and in what sequence. Here two epochs each shuffle all six
examples. A reader can continue from the middle of the second epoch.

```rust
use std::error::Error;

use ryft::datasets::Order;

fn main() -> Result<(), Box<dyn Error>> {
    let examples = ["a", "b", "c", "d", "e", "f"];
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
with remote files or files compressed in blocks.

## Mixing

`Order::Mixed` draws examples from several datasets in fixed proportions. Here each group of four examples contains
three math problems and one code problem, even though the code dataset is larger.

```rust
use std::error::Error;
use std::sync::Arc;

use ryft::datasets::{IndexedDataset, MixtureComponent, Order};

fn main() -> Result<(), Box<dyn Error>> {
    let math = vec!["m1", "m2"];
    let code = vec!["c1", "c2", "c3", "c4", "c5"];
    let components = Arc::new([
        MixtureComponent::new(&math, 3, Order::Shuffled { seed: 1 }),
        MixtureComponent::new(&code, 1, Order::Shuffled { seed: 2 }),
    ]);
    let order = Order::Mixed { components, epoch_length: 8 };

    let examples = math.concatenate(code)?;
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

Batches of a fixed shape waste space when the examples differ in length. A `PackedPlanner` uses their sizes to fit
several examples into each row. Here six examples with a total of 18 tokens fit into three rows of eight tokens each.

```rust
use std::error::Error;

use ryft::datasets::{BatchPlanner, EpochPlan, ExampleSize, ExampleStatistics, PackedPlanner, Remainder};

fn main() -> Result<(), Box<dyn Error>> {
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

Examples `0` and `2` fill the first row with five and three tokens. The last row holds three examples with four, three
and one token each. The six empty places in the middle row are a quarter of the batch. Lower the capacity from `8` to
`6` and the same examples fill all three rows without any padding.

The first argument of `ExampleSize::new` lists how much an example uses of each capacity. A second capacity can limit
the number of targets, for example. The other argument is the cost of the example, which is its number of tokens here.
The planner groups rows of similar cost into the same step, because devices wait for the one with the most work.

`FixedPlanner` places the same number of examples in every full row. Both `FixedPlanner` and `PackedPlanner` accept
`with_order` to shuffle the examples. Pass `Remainder::Drop` to leave out examples that do not fill a batch, or
`Remainder::Pad` to keep them and allow empty rows. To repeat the batches of an earlier run, use `RecordedPlanner`.

## Bucketing Batches

Your training step is compiled again for each new shape of a batch. One shape for all batches compiles only once, but
short batches then carry padding up to the longest one. Call `bucket` on a planner to select one of a few shapes for
each batch. In the following example, a batch has space for either four or eight tokens per row:

```rust
use std::error::Error;

use ryft::datasets::{BatchPlanner, DataLoader, ExampleSize, ExampleStatistics, FixedPlanner, Remainder};

fn main() -> Result<(), Box<dyn Error>> {
    let examples = vec![vec![1, 2, 3], vec![4], vec![5, 6, 7, 8, 9], vec![10, 11]];
    let sizes = examples.iter().map(|tokens| ExampleSize::new([tokens.len() as u64], 1)).collect::<Vec<_>>();

    let planner =
        FixedPlanner::new(&examples, 1, 2, Remainder::Drop)?.bucket(ExampleStatistics::new(sizes), [[4], [8]])?;
    let loader = DataLoader::new(examples, planner, |context, examples| {
        let mut tokens = examples.concat();
        tokens.resize(context.plan().capacities()[0] as usize, 0);
        Ok(tokens)
    })?;

    let batches = loader.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(batches[0].value(), &[[1, 2, 3, 0], [4, 0, 0, 0]]);
    assert_eq!(batches[1].value(), &[[5, 6, 7, 8, 9, 0, 0, 0], [10, 11, 0, 0, 0, 0, 0, 0]]);

    Ok(())
}
```

The second row of the last batch has only two tokens. It still receives eight places, because all rows of a batch need
the same shape. The function reads that shape from the plan of the whole batch. In a distributed run, all processes
compute the same plan and therefore agree on the shape. Remove the bucket `[4]` and both batches have eight places per
row.

Every planner has this method. To pack the examples as well, call it on a `PackedPlanner` and use its capacities as the
last bucket. Before you train, compare the `padding_fractions` of the plans for different buckets.

## Loading Batches

A `DataLoader` loads the examples of the planned batches on worker threads. You pass it a function that combines the
examples of one row. Here the function pads each row to four tokens, even when the row is empty.

```rust
use std::error::Error;

use ryft::datasets::{DataLoader, DatasetError, FixedPlanner, Remainder};

fn loader() -> Result<DataLoader<Vec<u32>>, DatasetError> {
    let examples = vec![vec![1, 2], vec![3], vec![4, 5, 6], vec![7], vec![8, 9]];
    let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad)?;
    DataLoader::new(examples, planner, |_, examples| {
        let mut tokens = examples.concat();
        tokens.resize(4, 0);
        Ok(tokens)
    })
}

fn main() -> Result<(), Box<dyn Error>> {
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

The state names the next batch after the last one you received, even if the loader has prepared later batches. Enable
the `checkpoints` feature of `ryft` to save this position with the weights, as the [training example][training] shows.
Restoring fails if the planner has changed. Pass the version of your data to `with_key` to detect other changes.

The loader stops after one epoch unless you call `with_epoch_count`. By default, it works on two batches ahead of the
current one and uses a thread for each processor. `wait_time` returns the time that your loop has spent waiting for
batches. If waiting accounts for a large fraction of the run, try `with_worker_count` or `with_prefetch_count`.

## Streaming

A `StreamLoader` builds batches from any `Dataset`, such as compressed files or a generator that never ends. Each row
reads its own shards of the dataset, and a compressed file is one shard. This example reads two files into batches of
two rows with room for four words each. It also needs `flate2` and `tempfile`.

```rust
use std::error::Error;
use std::fs::File;
use std::io::Write;

use flate2::Compression;
use flate2::write::GzEncoder;
use tempfile::tempdir;

use ryft::datasets::{CompressedJsonLinesDataset, StreamLoader};

fn main() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let paths = ["0.jsonl.gz", "1.jsonl.gz"].map(|name| directory.path().join(name));
    let lines = ["\"a b c\"\n\"d e\"\n\"f\"\n", "\"g h\"\n\"i j\"\n\"k l m n\"\n"];
    for (path, lines) in paths.iter().zip(lines) {
        let mut encoder = GzEncoder::new(File::create(path)?, Compression::default());
        encoder.write_all(lines.as_bytes())?;
        encoder.finish()?;
    }

    let loader = || {
        let documents = CompressedJsonLinesDataset::<String>::open(&paths)?;
        StreamLoader::new(
            documents,
            |document| Ok([document.split_whitespace().count() as u64]),
            [4],
            2,
            |_, documents| Ok(documents.join(" ")),
        )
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

The first function counts the words of a document. A row takes documents in order until the next one does not fit. The
document `d e` does not fit in the first row of the first batch, so the next batch starts with it. Raise the capacity
from `4` to `5` and `a b c d e` becomes the first row.

Every document must consume some capacity so that even an infinite stream fills a row. To allow empty documents, return
`[word_count, 1]` and set the capacities to `[4, 8]` to limit each row to four words and eight documents.

After the last document of its files, a row starts with the first one again. The loader never ends, so your training
loop decides how many steps to run. Call `with_shuffle` to visit the shards of a row in a new order each time and to
shuffle their examples within windows. The dataset needs at least one shard per row.

The rows start new passes independently. If the files differ in size, examples in shorter files can appear more often.
For evaluation, use a `DataLoader` with random access to visit each example exactly once.

The state contains the position of every row. Restoring decompresses the current file of each row up to that position.
Each process of a distributed run only knows its own rows. To save all the positions, enable the `checkpoints` feature
of `ryft` and use `ryft::datasets::StreamLoaderHandler`. The run can then continue with another number of processes.

## Placing Batches on Devices

Enable both `datasets` and `xla` on `ryft` to receive each batch as global arrays on the devices of a mesh. This example
splits the four rows of a batch between two simulated CPU devices.

```rust
use std::error::Error;

use ryft::datasets::{DataLoader, DatasetError, FixedPlanner, PlacedDataLoader, Remainder};
use ryft::pjrt::{ClientOptions, CpuClientOptions};
use ryft::xla::{Platform, Session};
use ryft::{Array, MeshAxis, MeshAxisType};

fn main() -> Result<(), Box<dyn Error>> {
    let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
    let session = Session::builder().platform(Platform::Cpu).client_options(ClientOptions::CPU(options)).build()?;
    let mesh = session.mesh([MeshAxis::new("data", 2, MeshAxisType::Auto)?])?;

    let examples = vec![1f32, 2.0, 3.0, 4.0];
    let planner = FixedPlanner::new(&examples, 1, 4, Remainder::Drop)?;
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

With one example per row and `Remainder::Drop`, the function can always read `examples[0]`. It returns a pair of host
arrays. The loader accepts any parameterized structure of host arrays with matching paths, shapes and data types across
rows. The rows become the leading dimension of each array. A thread uploads the next batch while your training step
runs. A `PlacedDataLoader` also accepts a `StreamLoader`. With [buckets](#bucketing-batches), the shapes can differ
between batches, and each bucket has its own.

In a distributed run, create the same loader on every process. Each process loads only the rows of its own devices.
Before the first batch, the distributed runtime compares the settings and the next step across processes. For streams,
the positions within each row are local to the processes that load it.

## Reusing Statistics

The file belongs to the key and to the number of examples that you pass to `ExampleStatistics::load_or_compute`. The key
in the example is `"words"`. If either one changes, the next call computes every statistic again and replaces the file.
The function cannot tell when the contents of the examples change. Include everything that affects the results in the
key, such as the version of the data and the name of a tokenizer.

The statistics follow the order of the dataset that they were computed from, so they do not line up with the result of
`select`. Pass the statistics of the selected examples to `ExampleStatistics::new` in their new order.

The [Hugging Face example][hugging-face] uses these statistics to pack math problems into batches and compares the
amount of padding with one problem per row.

[training]: https://docs.rs/crate/ryft/latest/source/examples/datasets/training.rs
[hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/datasets/hugging_face.rs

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
