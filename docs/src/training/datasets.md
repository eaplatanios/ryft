# Datasets

Five sentences contain 15 words, but a batch with room for six words per row leaves more than half its space empty if
each sentence gets its own row. With the `datasets` feature of `ryft`, you will shuffle the sentences, load them on
worker threads and resume a run in the middle of an epoch. Then you will pack several sentences into one row and cut the
padding from 58% to 37.5%.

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

[`DataLoader::new`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.new) takes the dataset, the planner and a
function that combines the examples of one row. Worker threads call this function for several rows at the same time, but
the batches always arrive in the order of the plan. The function receives an empty vector for the empty row and returns
only zeros for it. A real training step has to ignore the padding in its loss, as
[Handling a Short Mini-Batch](complete-training-loop.md#handling-a-short-mini-batch) shows.

Change `Remainder::Pad` to `Remainder::Drop` and each epoch has two steps. The loader then leaves out the last sentence
of the shuffled order, which is sentence 2 in the first epoch and sentence 3 in the second. The program now takes all
four batches before saving the position, so the resumed run has no batches left. Use `Pad` for evaluation, where every
example should count once.

If the function returns an error, or if it panics, the loader returns an error in place of the batch. It names the
epoch, the step and the row. The loader does not skip examples silently.

### Shuffling Without a List

[`Order::Shuffled`](../api/ryft_datasets/orders/enum.Order.html) computes the example at any position from the seed, the
epoch and that position. It stores no list of indices, so it also suits datasets with billions of examples. The same
seed gives the same batches on every machine and with any number of worker threads. Change the seed to get other
batches.

Shuffling all examples of a remote dataset can download the same block many times. `Order::BlockShuffled` shuffles
blocks of consecutive examples and then mixes the examples of a few blocks at a time. `Order::Mixed` draws from several
datasets in fixed proportions.

### Continuing a Run

[`DataLoader::state`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.state) describes the position after the
last batch that your loop received. The workers may already have loaded the following batches, but the state does not
count them. After four batches, it names step 1 of epoch 1. The new loader starts there directly and does not load the
first four batches again.

Try changing the seed of the second loader to `43`. You can add a parameter to `loader` for this. Now
[`restore`](../api/ryft_datasets/loaders/struct.DataLoader.html#method.restore) fails, because the position belongs to
other batches. The loader cannot notice that the text of a sentence has changed. Pass the version of your data to
`with_key` to detect this as well.

A checkpoint can hold the position next to the model and the state of the optimizer.
[A Complete Training Loop](complete-training-loop.md#saving-the-state) saves all of them together
and repeats an update after a restart.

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

Both rows of step 1 are full. In step 0, the three words of `a cat sat` leave three places empty, and the other row
leaves six. These nine places out of 24 account for the 37.5% padding.

A model must not mix two sentences that share a row. The program therefore returns the _segments_ next to the tokens.
An attention layer can compare the segments of two positions and only let a position see its own sentence. The value 0
marks the padding.

[`ExampleSize::new`](../api/ryft_datasets/planners/struct.ExampleSize.html#method.new) takes the space that an example
needs and its cost. The planner puts rows with similar costs into the same step, because devices that work together wait
for the slowest one. A size can also list several kinds of space, such as the number of tokens and the number of
targets. Counting the tokens of a large dataset takes time. Use [`ExampleStatistics::load_or_compute`][statistics]
to do it in parallel and keep the results in a file.

All batches above have rows of six places. If some batches are much shorter than others, call
[`bucket`](../api/ryft_datasets/planners/trait.BatchPlanner.html#method.bucket) on the planner. It selects one of a
few row lengths for each batch, and a training step is compiled once for each length. The function that combines the
examples then reads the length from
[`RowContext::plan`](../api/ryft_datasets/loaders/struct.RowContext.html#method.plan).

## Reading From the Hugging Face Hub

With the `datasets` and `hugging-face` features of `ryft`, a
[`HuggingFaceDataset`](../api/ryft_datasets/files/hugging_face/struct.HuggingFaceDataset.html) opens one split of a
dataset on the [Hugging Face Hub](https://huggingface.co/datasets). It decodes each row of the split into your own type.
The program also needs `serde` with its `derive` feature and a network connection.

```toml
{{#include ../../generated/datasets-hugging-face.toml}}
```

```rust
{{#include ../../examples/datasets/hugging_face.rs:imports}}

{{#include ../../examples/datasets/hugging_face.rs:main}}
```

The program reports 7,473 problems and prints the first one. The checks behind this guide compile this program but do
not run it, because it depends on a remote service.

The result supports random access like the vector above, so you can pass it to a planner and a loader. Private datasets
need an access token, which `with_token_from_environment` reads from `HF_TOKEN`.

Pass `problems.key()` to `DataLoader::with_key` to detect changes when you resume a run. The key identifies the
repository, configuration, split and contents of the files that the split reads. Changing another split leaves the key
unchanged. A saved loader position that used the earlier commit-based key cannot be restored with the new key.

You can include the key in the one you pass to [`ExampleStatistics::load_or_compute`][statistics]. For example, store
token counts in a hidden directory such as `.statistics` on the same branch, so that the split's file patterns skip
them. Include the tokenizer version in the key as well. If the dataset needs a Parquet conversion on the Hub, save
the statistics on another branch or in another repository. Otherwise, the new commit needs another conversion before
you can open the dataset again.

## Other Sources

The same loaders work with other sources. The examples in this chapter use only a vector and the Hub.

- **Files.** [`JsonLinesDataset`](../api/ryft_datasets/files/json/struct.JsonLinesDataset.html),
  [`ParquetDataset`](../api/ryft_datasets/files/parquet/struct.ParquetDataset.html) and
  [`ArrowDataset`](../api/ryft_datasets/files/arrow/struct.ArrowDataset.html) read files on the local disk or in an
  object store. Enable `object-store` for remote storage. Opening a JSON Lines file reads it once to find the blocks.
  Reading an example then loads its block, and a cache keeps recently used blocks in memory.
- **Streams.** Compressed JSON Lines files and generators have no random access. A
  [`StreamLoader`](../api/ryft_datasets/streams/struct.StreamLoader.html) builds batches from them. Call `with_shuffle`
  to shuffle within a window of examples.
- **Your own type.** Implement [`IndexedDataset`](../api/ryft_datasets/datasets/trait.IndexedDataset.html) for a source
  with random access, or only [`Dataset`](../api/ryft_datasets/datasets/trait.Dataset.html) for one without it.
- **Transformed datasets.** Use `map` to transform each example as it is read. With random access, you can also `select`
  specific examples, `expand` each one into several or `concatenate` datasets.

To store a dataset, use a [`ParquetWriter`](../api/ryft_datasets/files/writer/struct.ParquetWriter.html). A local
directory or a commit on the Hub makes all the files visible together. In an object store, each completed file becomes
visible immediately, even if a later write fails.

## Further Examples

- [Tokenizing Text and Conversations](sequences.md) shows how to turn text into token identifiers and keep the
  supervision mask aligned with the tokens when you pack examples into rows.
- [A Complete Training Loop](complete-training-loop.md) places the batches of a loader on a device and trains a compiled
  model with them.
- The [`ryft-datasets` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-datasets/README.md) shows how
  to read JSON Lines files, write Parquet files, mix datasets, stream examples and place batches on several devices.
- The [training example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/datasets/training.rs) fits a
  line with built-in arrays and saves the position of the loader in a checkpoint.

[statistics]: ../api/ryft_datasets/statistics/struct.ExampleStatistics.html#method.load_or_compute
