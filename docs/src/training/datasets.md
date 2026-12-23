# Datasets

If your sentences have between one and five words, what does a batch of them look like? Its rows must have the same
length, so most of them need padding. This chapter builds such batches with the `datasets` feature of `ryft`. You will
shuffle five sentences, load them on worker threads and continue a stopped run in the middle of an epoch. Then you will
pack several sentences into one row, which removes much of the padding.

A _dataset_ is a source of examples of any Rust type. A _planner_ decides which examples form each batch, and a _data
loader_ loads the planned batches ahead of your training step. All three work without a device.

## Example

The dataset is a vector of sentences. Each word becomes one token, whose value is the number of letters. A row has space
for six tokens and a batch has two rows. The only dependency is `ryft`, and the program runs without XLA.

```toml
{{#include ../../generated/datasets-loading.toml}}
```

```rust
{{#include ../../examples/datasets/loading.rs:imports}}

{{#include ../../examples/datasets/sentences.rs:sentences}}

{{#include ../../examples/datasets/loading.rs:loader}}

{{#include ../../examples/datasets/loading.rs:main}}
```

### What You Should See

`cargo run` prints two epochs of three steps each. The index of a sentence is its position in the vector, starting at
zero.

```text
{{#include ../../examples/datasets/loading_output.txt}}
```

Every epoch visits each sentence once, in another order. Five sentences do not fill three batches of two rows, so the
last batch has a row that consists of padding.

## How Loading Works

```text
FixedPlanner ──► rows of each step ──► worker threads ──► batches in order ──► loop
                                       load, combine
```

### One Row at a Time

[`FixedPlanner::new`](../api/ryft_datasets/planners/struct.FixedPlanner.html#method.new) takes the number of examples
per row and the number of rows. It only reads the length of the dataset. The planner knows all batches of an epoch
before any sentence is loaded.

[`DataLoader::new`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.new) takes the dataset, the planner and
a function that combines the examples of one row. Worker threads call this function for several rows at the same time,
but the batches always arrive in the order of the plan. The function receives an empty vector for the empty row and
returns only zeros for it. A real training step has to ignore the padding in its loss, as [Handling a Short
Mini-Batch](complete-training-loop.md#handling-a-short-mini-batch) shows.

Change `Remainder::Pad` to `Remainder::Drop` and each epoch has two steps. The loader then leaves out the last sentence
of the shuffled order, which is sentence 2 in the first epoch and sentence 3 in the second. Use `Pad` for evaluation,
where every example should count once.

If the function returns an error, or if it panics, the loader returns an error in place of the batch. It names the
epoch, the step and the row. The loader does not skip examples silently.

### Shuffling Without a List

[`Order::Shuffled`](../api/ryft_datasets/orders/enum.Order.html) computes the example at any position from the seed,
the epoch and that position. It stores no list of indices, so it also suits datasets with billions of examples. The
same seed gives the same batches on every machine and with any number of worker threads. Change the seed to get other
batches.

Shuffling all examples is slow if they come from remote or compressed files, because each one can lie in another part of
a file. `Order::BlockShuffled` shuffles blocks of consecutive examples and then mixes the examples of a few blocks at a
time. `Order::Mixed` draws from several datasets in fixed proportions.

### Continuing a Run

[`DataLoader::state`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.state) describes the position after the
last batch that your loop received. The workers may already have loaded the following batches, but the state does not
count them. After four batches, it names step 1 of epoch 1. The new loader starts there directly and does not load the
first four batches again.

Try changing the seed of the second loader to `43`. You can add a parameter to `loader` for this. Now
[`restore`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.restore) fails, because the position belongs to
other batches. The loader cannot notice that the text of a sentence has changed. Pass the version of your data to
`with_key` to detect this as well.

A checkpoint can hold the position next to the model and the state of the optimizer. [A Complete Training
Loop](complete-training-loop.md#saving-the-state) saves all of them together and repeats an update after a restart.

### Finding Out What Limits a Run

By default, the loader uses one thread per processor and works on two batches ahead of the current one. If your loop
often waits for data, the devices are idle during that time.
[`DataLoader::wait_time`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.wait_time) returns the time that
the loop has spent waiting so far. Compare it with the time of the whole run. If it is a large part, raise
`with_prefetch_count` when single batches take much longer than others. Otherwise, make the function that combines the
examples faster.

## Packing Sentences Into Rows

In the first epoch above, 15 of the 36 tokens belong to sentences. The other 21 tokens, or 58%, are padding. The
sentences with four and two words would fit into one row together, as would those with five words and one word.

A [`PackedPlanner`](../api/ryft_datasets/planners/struct.PackedPlanner.html) finds such combinations. It needs the size
of every example, which you can compute once and keep. Replace the program with the following one. The dependencies and
the first two functions stay the same.

```rust
{{#include ../../examples/datasets/packing.rs:imports}}

{{#include ../../examples/datasets/sentences.rs:sentences}}

{{#include ../../examples/datasets/packing.rs:main}}
```

An epoch now takes two steps instead of three.

```text
{{#include ../../examples/datasets/packing_output.txt}}
```

The rows of step 1 have no padding at all. The remaining padding comes from the sentence with three words and from the
empty row, because five sentences are too few to fill the last batch. With a large dataset, one incomplete batch at the
end of an epoch hardly matters.

A model must not mix two sentences that share a row. The program therefore returns the _segments_ next to the tokens.
An attention layer can compare the segments of two positions and only let a position see its own sentence. The value 0
marks the padding.

[`ExampleSize::new`](../api/ryft_datasets/planners/struct.ExampleSize.html#method.new) takes the space that an example
needs and its cost. The planner puts rows with similar costs into the same step, because devices that work together wait
for the slowest one. A size can also list several kinds of space, such as the number of tokens and the number of
targets. Counting the tokens of a large dataset takes time. Use
[`ExampleStatistics::load_or_compute`](../api/ryft_datasets/statistics/struct.ExampleStatistics.html#method.load_or_compute)
to do it in parallel and to keep the result in a file.

## Reading From the Hugging Face Hub

With the `hugging-face` feature, a
[`HuggingFaceDataset`](../api/ryft_datasets/files/hugging_face/struct.HuggingFaceDataset.html) opens one split of a
dataset on the [Hugging Face Hub](https://huggingface.co/datasets). It decodes each row of the split into your own type.
The program also needs `serde` and a network connection.

```toml
{{#include ../../generated/datasets-hugging-face.toml}}
```

```rust
{{#include ../../examples/datasets/hugging_face.rs:imports}}

{{#include ../../examples/datasets/hugging_face.rs:main}}
```

The program reports 7,473 problems and prints the first one. The checks behind this guide compile this program but do
not run it, because it depends on a remote service.

The result is a dataset with random access like the vector above, so you can pass it to a planner and a loader. Its
`key` names the repository and the commit. Pass it to `with_key` of the loader, and a run cannot continue with other
data by accident. Private datasets need an access token, which `with_token_from_environment` reads from `HF_TOKEN`.

## Other Sources

You can use any of the following types in place of the vector. Apart from the Hub, these were not run for this chapter.

- **Files.** [`JsonLinesDataset`](../api/ryft_datasets/files/json/struct.JsonLinesDataset.html),
  [`ParquetDataset`](../api/ryft_datasets/files/parquet/struct.ParquetDataset.html) and
  [`ArrowDataset`](../api/ryft_datasets/files/arrow/struct.ArrowDataset.html) read files on the local disk or in an
  object store. They load only the parts of a file that hold the requested examples and keep recent parts in memory.
- **Streams.** Compressed JSON Lines files and generators have no random access. A
  [`StreamLoader`](../api/ryft_datasets/streams/struct.StreamLoader.html) builds batches from them and shuffles within
  a window of examples.
- **Your own type.** Implement [`IndexedDataset`](../api/ryft_datasets/datasets/trait.IndexedDataset.html) for a
  source with random access, or only [`Dataset`](../api/ryft_datasets/datasets/trait.Dataset.html) for one without it.
- **Transformed datasets.** The functions `map`, `select`, `expand` and `concatenate` turn a dataset into another one.
  They compute an example when it is read.

To store a dataset, use a [`ParquetWriter`](../api/ryft_datasets/files/writer/struct.ParquetWriter.html). It writes a
local directory, a directory in an object store or a repository on the Hub.

## Further Examples

- [A Complete Training Loop](complete-training-loop.md) places the batches of a loader on a device and trains a compiled
  model with them.
- The [`ryft-datasets` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-datasets/README.md) has a
  program for each kind of file, for mixtures, for streams and for several devices.
- The [training example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/datasets/training.rs) fits a
  line with built-in arrays and saves the position of the loader in a checkpoint.
