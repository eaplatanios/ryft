<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models-wordmark.svg"
    alt="ryft-models" width="469">
</p>

---

<p align="center">
  Neural Networks, Tokenizers, and Checkpoint Importers
</p>

---

> [!WARNING]
> Ryft is under active development. APIs and module or crate boundaries may change.

Use the same decoder for training, scoring and incremental generation. Start with a small random model to
[score a document](#scoring-a-document-with-gemma-4) or [advance a batch](#decoding-a-batch-with-inkling-2).
For pretrained weights, [open a release](#using-a-released-model) and choose where to place its arrays.

| Family | Configurations | Inputs |
| --- | --- | --- |
| [Inkling 2][inkling] | Mini and Small | Text and images |
| [Gemma 4][gemma] | 31B and 26B-A4B | Text, images and video frames |
| [Gemma 4][gemma] | E2B, E4B and 12B Unified | Text, images, video frames and audio |

The examples use [`ryft-core`][ryft-core] host arrays. They require no checkpoint or accelerator. Add the two
dependencies with `cargo add ryft-core ryft-models --no-default-features`. Put either example in `src/main.rs` and run
`cargo run`. `ryft-models` always depends on [`ryft-checkpoints`][ryft-checkpoints], and its default `safetensors`
feature only turns on the Safetensors support in that crate. To open Safetensors files, keep the default features and
add `ryft-checkpoints` to your own dependencies so that you can name types such as `IndexedSafetensorsCheckpoint`.
`ryft-models` also depends on `ryft-macros` directly. It applies the `ryft-macros` derives with `ryft_core` paths, so it
does not depend on the `ryft` facade.

## Scoring a Document with Gemma 4

A renderer marks the tokens the model should learn to produce. The decoder predicts each one from the preceding
position. In this example, token 7 predicts token 5, so position 1 gets the only nonzero weight.

```rust
use ryft_core::Array;
use ryft_models::{
    DecoderInputs, Gemma4Cache, Gemma4Configuration, Gemma4Decoder, Gemma4Variant, RenderedConversation,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
    let weights = Gemma4Decoder::random(&configuration, 7)?;
    let model = configuration.bind(&weights)?;
    let document = RenderedConversation::new(vec![2, 7, 5], vec![false, false, true], vec![])?;
    let (inputs, targets) = DecoderInputs::pack(&[document], 3)?;
    assert_eq!(targets.weights().elements::<f32>()?, vec![0.0, 1.0, 0.0]);
    let loss = model.loss(&inputs, &targets)?;
    assert!(loss.elements::<f32>()?[0].is_finite());

    let cache = Gemma4Cache::zeros(&configuration, 1, 8)?;
    let rows = Array::vector(vec![2i32])?;
    let (states, next) = model.extend(&inputs, &cache, &rows)?;
    let logits = model.project(&states)?;
    assert_eq!(logits.elements::<f32>()?.len(), configuration.vocabulary_size());
    assert_eq!(next.lengths().elements::<i32>()?, vec![3]);
    Ok(())
}
```

The cache now holds three tokens and `logits` has one vocabulary row for the prediction after token 5. An empty
row selection updates the cache without a prediction. Call `model.score(&states, &labels, tile_size)` to compute
log probabilities directly, projecting at most `tile_size` classes at once. Repeated row indices are allowed.

Pass the parameters into `ryft_core::differentiate_at` and bind them inside the differentiated function for
training. Use the configuration type's `is_trainable_parameter` predicate to exclude fixed parameters from
optimizer updates, including weight decay. For unequal microbatches, add both scalars returned by
`scoring::loss_totals` across batches before dividing. Skip the optimizer update if the combined
weight is zero. Rebuild cached histories after changing weights.

## Decoding a Batch with Inkling 2

Two documents share a batch, but only the first has a new token. Give the [decoder][decoder] one token per row and a
Boolean mask that says which rows are active.

```rust
use ryft_core::Array;
use ryft_models::{Inkling2Cache, Inkling2Configuration, Inkling2Decoder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let configuration = Inkling2Configuration::reduced();
    assert_eq!(configuration.layer_schedule().len(), 48);
    let decoder = Inkling2Decoder::random(&configuration, 7)?;
    let model = configuration.bind(&decoder)?;
    let cache = Inkling2Cache::zeros(&configuration, 2, 8)?;

    let tokens = Array::matrix(2, 1, vec![11i32, 42])?;
    let active = Array::matrix(2, 1, vec![true, false])?;
    let rows = Array::vector(vec![0i32])?;
    let (states, next) = model.extend(&tokens, &active, &cache, &rows)?;
    let logits = model.project(&states)?;
    assert_eq!(logits.elements::<f32>()?.len(), configuration.usable_vocabulary_size());
    println!("{:?}", next.lengths().elements::<i32>()?);

    // Pick the most likely next token of the first row.
    let scores = logits.elements::<f32>()?;
    let prediction = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap_or_default();
    println!("{prediction}");
    Ok(())
}
```

This prints `[1, 0]` and then `306`. Token 11 enters the first history, while the second row stays idle. Pass
`next` to the following call. Each row accepts the active prefix that fits in the cache. Local attention
retains a window, global attention retains the prefix, and each visit to a layer keeps its own convolution
history. See the [Inkling 2 experiments][experiments] for examples of keeping the cache on the device between steps.

### From Token 11 to a Prediction

`Inkling2Configuration::reduced()` keeps the layer layout of Inkling 2 Mini with small widths, and
`Inkling2Decoder::random(&configuration, 7)` fills every weight from a stream seeded with 7. The decoder looks up row 11
of its embedding matrix and normalizes it into a state of 128 values. It then applies its 24 physical layers in the
order of `configuration.layer_schedule()`, which lists 48 visits.

| Visits   | Physical layers | Application                           |
|----------|-----------------|---------------------------------------|
| 0 to 5   | 0 to 5          | Once, before the loop                 |
| 6 to 17  | 6 to 17         | First pass of the loop                |
| 18 to 29 | 6 to 17         | Second pass, reusing the same weights |
| 30 to 41 | 6 to 17         | Third pass, reusing the same weights  |
| 42 to 47 | 18 to 23        | Once, after the loop                  |

Layers 5, 11, 17 and 23 attend over the whole prefix. The others attend over a window of 8 positions. The cache holds
one entry per visit, so the three visits to layer 6 keep three key, value and convolution histories while they share one
set of weights. Each pass after the first also reads the block states that the previous pass produced.

`extend` returns the final normalized state of each requested row. Here `rows` selects the first row, so `states` has
shape `[1, 128]`. `project` multiplies it by the first 500 rows of the 512-row unembedding matrix and caps the logits
softly at 30. The program prints the index of the largest of the 500 logits. Change the seed to 8 and it prints `12`.

The weights are random, so the prediction carries no meaning. The reduced configuration exercises the layer layout,
cache and shapes of the release on a CPU without a checkpoint. For pretrained predictions, import the release as [Using
a Released Model](#using-a-released-model) describes.

## Using a Released Model

1. Read `config.json` with `Gemma4Configuration::from_json` or `Inkling2Configuration::from_json`. For Inkling,
   also pass the contents of `hf_quant_config.json` to `with_quantization_manifest`. Mini uses `NVFP4` for its first
   20 layers and Small for its first 40. The remaining layers use `MXFP8`. The alternate Small release uses `MXFP8`
   throughout.
2. Open `model.safetensors.index.json` with `IndexedSafetensorsCheckpoint::open` or a single unindexed file with
   `SafetensorsCheckpoint::open`. Choose `Gemma4Importer` or `Inkling2Importer`. Call `validate` to check the decoder
   metadata. To verify the pinned Inkling digests, set `release` to the directory containing the downloaded files
   and run the [import example][import] from the repository root. It reads the weights in slices and prints a JSON
   report. The optional `--skip-digest` flag omits hashing the shards.

   ```sh
   cargo run --release -p ryft --no-default-features --features checkpoints --example models_inkling_2_import -- \
     "$release"
   ```

3. Use `Importer::import` for floating-point master parameters. The placement function can upload each array and
   release its host storage before reading the next one. Use `import_slices` for arrays that exceed host memory.
   For Inkling inference, `import_quantized` and `import_quantized_slices` retain the packed weights and scales.
   Bind these with `decoder.bind(&configuration, QuantizedExpertProjector::new(configuration.compute_type()))`.
   For mixed precision training use `BlockScaledExpertProjector` with floating-point masters.
4. Load the release's `tokenizer.json` with `HuggingFaceTokenizer::from_file`. Use `encode_prompt` for raw text
   or a family [renderer][renderer] for chat. Use `Gemma4Renderer` with instruction-tuned weights. Save the actual
   sampled IDs for scoring, as parsing a tool call can discard details of its original spelling.

For images, video frames and audio, supply decoded pixels or samples to the family processor and use its token
count when constructing the conversation. Encode the media and insert its features in the rendered spans.
`Gemma4Media::pack` prepares the padding identifiers and visual groups for Gemma. Keep mutually visible patches
in a single prefill chunk. For Inkling, use `sequences::insert_features` with normalized token embeddings.
Pass the result to `model.hidden_states_with_taps(&inputs, Some(&embeddings), taps)` for scoring or drafting.
Pass `&[]` for `taps` when you need only the final states. For cached text decoding, use
`model.extend_with_taps(&tokens, &active, &cache, configuration.drafter_taps())`. Accumulate the active states
of each tap in order to reuse the prefix for drafting. The released drafters require 48 target visits.

Load a matched Inkling drafter or Gemma IT assistant from its separate checkpoint. The caller owns sampling,
acceptance and recovery after a rejected draft. Gemma import currently targets floating-point Safetensors.
GGUF and quantized Gemma containers need their own conversion.

Both text decoders evaluate short inputs directly. Longer inputs use a loop over blocks of 128 queries.
Local text attention reads a bounded window. Global attention and visual groups use one softmax over
all keys when the `F32` scores for a block fit in the budget or there are at most 1,024 keys. The estimate counts
all batch rows and query heads. A single query can therefore read a longer cache directly than a full
query block. Masks, probabilities, cache layout conversions and gradients can require additional memory.

Larger reads use two passes over blocks of 1,024 keys. The first computes a normalizer over all visible
keys, including later patches in the same visual group. The second applies it before rounding Gemma
probabilities and multiplying by values. Inkling includes its learned sink once per query. For packed
inputs, both passes skip key blocks that precede the current documents in every batch row.

Both configurations default to 128 MiB per score matrix. Use `configuration.with_attention_score_budget(bytes)`
before binding the decoder to tune this trade-off. For packed training or long caches on CPU, start with
`with_attention_score_budget(0)` to skip unreachable blocks and avoid copying a whole cache for one query.
On a GPU, reading more keys at once can reduce the cost of launching kernels.

During training, the backward pass recomputes scores and masks for query blocks and short chunks that
read more than 1,024 keys. This trades execution time for fewer saved activations. For long packed
sequences, prefer lengths divisible by 1,024 to avoid padded copies of queries, keys and values. Global
attention still takes quadratic work. Cache extension uses contiguous arrays and bounded local histories.
A partial final key block reads overlapping cache slots and masks the duplicates.

When writing generic decoder code, use `V: DecoderOperations` and `V::Type: ArrayMemberType` to include
the loop and differentiation operations.

Gemma image resizing caches at most one output image's worth of horizontally filtered rows, even for very
tall inputs.

[decoder]: https://docs.rs/crate/ryft-models/latest/source/src/inkling/decoder/mod.rs
[experiments]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md#profiling-a-resident-inkling-2-step
[gemma]: https://huggingface.co/collections/google/gemma-4
[import]: https://docs.rs/crate/ryft/latest/source/examples/models/inkling_2_import.rs
[inkling]: https://huggingface.co/thinkingmachines/Inkling-2-Mini
[renderer]: https://docs.rs/crate/ryft-models/latest/source/src/renderers/mod.rs
[ryft-checkpoints]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md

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
