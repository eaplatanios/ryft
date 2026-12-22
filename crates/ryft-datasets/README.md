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
has a known length and can load the example at any index. Vectors and slices are datasets, and you can implement the
traits for your own data.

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
    let lengths = ExampleStatistics::load_or_compute(&path, "words", &examples, |words| Ok(words.len()))?;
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
| `select` | Keeps the examples at the given indices, in the given order |
| `expand` | Turns each example into a given number of outputs |
| `concatenate` | Appends another dataset with the same type of examples |

`map` works for every `Dataset` and the other three require an `IndexedDataset`. Each function consumes the dataset.
Call it on a reference or an `Arc` to keep using the original, as in `(&examples).select(indices)`.

A function that fails returns a `DatasetError`. Wrap your own error type with `DatasetError::custom`. The error takes
the place of the example, so no failure is skipped silently.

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
