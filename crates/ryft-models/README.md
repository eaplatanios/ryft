<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models-wordmark.svg"
    alt="ryft-models" width="469">
</p>

---

<p align="center">
  Neural Networks and Checkpoint Importers
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-models"><img
    src="https://img.shields.io/crates/v/ryft-models.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-models"><img
    src="https://docs.rs/ryft-models/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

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
| [Muse Glimmer 1.5][muse] | 30B | Text |
| [Mistral 5][mistral] | Nano | Text |

The examples use [`ryft-core`][ryft-core] host arrays. They require no checkpoint or accelerator. Add the two
dependencies with `cargo add ryft-core ryft-models --no-default-features`. The first example also names
`RenderedConversation`, so run `cargo add ryft-sequences` for it. Put either example in `src/main.rs` and run
`cargo run`. `ryft-models` always depends on [`ryft-checkpoints`][ryft-checkpoints], and its default `safetensors`
feature only turns on the Safetensors support in that crate. To open Safetensors files, keep the default features and
add `ryft-checkpoints` to your own dependencies so that you can name types such as `IndexedSafetensorsCheckpoint`.

## Scoring a Document with Gemma 4

A renderer marks the tokens the model should learn to produce. The decoder predicts each one from the preceding
position. In this example, token 7 predicts token 5, so position 1 gets the only non-zero weight.

```rust
use ryft_core::Array;
use ryft_models::{DecoderInputs, Gemma4Cache, Gemma4Configuration, Gemma4Decoder, Gemma4Variant};
use ryft_sequences::RenderedConversation;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let configuration = Gemma4Configuration::reduced(Gemma4Variant::Dense31B);
    let weights = Gemma4Decoder::random(&configuration, 7)?;
    let model = configuration.bind(&weights)?;
    let document = RenderedConversation::new(vec![2, 7, 5], vec![false, false, true])?;
    let (inputs, targets) = DecoderInputs::pack(&[document], 3)?;
    assert_eq!(targets.weights().elements::<f32>()?, vec![0.0, 1.0, 0.0]);
    let loss = model.loss(&inputs, &targets)?;
    assert!(loss.elements::<f32>()?[0].is_finite());

    let cache = Gemma4Cache::zeros(&configuration, 1, 8)?;
    let rows = Array::vector(vec![2i32])?;
    let (states, next) = model.extend(&inputs, &cache, &rows, None, None)?;
    let logits = model.project(&states)?;
    assert_eq!(logits.elements::<f32>()?.len(), configuration.vocabulary_size());
    assert_eq!(next.lengths().elements::<i32>()?, vec![3]);
    Ok(())
}
```

The cache now holds three tokens and `logits` has one vocabulary row for the prediction after token 5. An empty
row selection updates the cache without a prediction. Call `model.score(&states, &labels, tile_size)` to compute
log probabilities directly, projecting at most `tile_size` classes at once. Repeated row indices are allowed.

Pass the parameters into `ryft_core::differentiate_at` and bind them inside the differentiated function for training.
The Gemma, Inkling and Mistral configurations have an `is_trainable_parameter` predicate. Use it to exclude fixed
parameters from optimizer updates, including weight decay. Every Muse parameter is trainable. For unequal microbatches,
add both scalars returned by `scoring::loss_totals` across batches before dividing. Skip the optimizer update if the
combined weight is zero. Rebuild cached histories after changing weights.

For mixed precision training of the 31B decoder, create `let training = configuration.nvfp4_training(2..52)?;`
before differentiating and use `training.bind(&weights, state)?` inside the differentiated function. This example
keeps the first two and last eight layers in `bf16`. In the other layers, the gate, up and down projections use
`NVFP4` for both the forward pass and the two gradient products. Attention, normalization and the tied embedding
retain their usual precision. Pass a fresh `ryft_core::RandomState` for each step and replica as a capture
alongside the inputs and targets. Reuse that state when recomputing the same step. The activation scale depends on
all valid tokens in the batch. Use the ordinary binding for causal evaluation and cached decoding.

On a Blackwell GPU, [the CUDA quantizer][nvfp4] fuses block scaling,
rounding and packing. Given the trusted PTX image, call
`let training = training.with_quantizer(ryft::cuda::xla::Nvfp4Quantizer::new(ptx))?;` before binding.
Use the same numerical and compilation settings for repeated training runs. A fixed key reproduces the rounding
samples, while the order of floating-point reductions also affects the gradients.

## Decoding a Batch with Inkling 2

Two documents share a batch, but only the first has a new token. Give the [decoder][decoder] one position per row. Each
valid position continues its row's document at the length that the cache holds, and the second row is padding.

```rust
use ryft_core::Array;
use ryft_models::{DecoderInputs, Inkling2Cache, Inkling2Configuration, Inkling2Decoder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let configuration = Inkling2Configuration::reduced();
    assert_eq!(configuration.layer_schedule().len(), 48);
    let decoder = Inkling2Decoder::random(&configuration, 7)?;
    let model = configuration.bind(&decoder)?;
    let cache = Inkling2Cache::zeros(&configuration, 2, 8)?;

    let inputs = DecoderInputs::new(
        Array::matrix(2, 1, vec![11i32, 42])?,
        Array::matrix(2, 1, vec![0i32, 0])?,
        Array::matrix(2, 1, vec![0i32, 0])?,
        Array::matrix(2, 1, vec![true, false])?,
    );
    let rows = Array::vector(vec![0i32])?;
    let (states, next) = model.extend(&inputs, &cache, &rows, None)?;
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
`next` to the following call. The valid positions of each row must form a prefix that starts at its cached length and
fits in the cache. Local attention retains a window, global attention retains the prefix, and each visit to a layer
keeps its own convolution history. See the [Inkling 2 experiments][experiments] for examples of keeping the cache on the
device between steps with `decode_step`.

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

1. Read the release configuration with the `from_json` constructor of `Gemma4Configuration`, `Inkling2Configuration`,
   `MuseGlimmer1_5Configuration` or `Mistral5Configuration`. For Inkling, also pass the contents of
   `hf_quant_config.json` to `with_quantization_manifest`. Mini uses `NVFP4` for its first 20 layers and Small for its
   first 40. The remaining layers use `MXFP8`. The alternate Small release uses `MXFP8` throughout.
2. Open `model.safetensors.index.json` with `IndexedSafetensorsCheckpoint::open` or a single unindexed file with
   `SafetensorsCheckpoint::open`. Choose the importer of the family, such as `Gemma4Importer` or `Mistral5Importer`.
   Call `validate` to check the decoder metadata. To verify the pinned Inkling digests, set `release` to the directory
   containing the downloaded files and run the [import example][import] from the repository root. It reads the weights
   in slices and prints a JSON report. The optional `--skip-digest` flag omits hashing the shards.

   ```sh
   cargo run --release -p ryft --no-default-features --features checkpoints --example models_inkling_2_import -- \
     "$release"
   ```

3. Use `Importer::import` for floating-point master parameters. The placement function can upload each array and
   release its host storage before reading the next one. Use `import_slices` for arrays that exceed host memory.
   For Inkling inference, an importer built `with_quantized(true)` retains the packed weights and scales.
   Bind these with `decoder.bind(&configuration, QuantizedExpertProjector::new(configuration.compute_type()))`.
   Train with `BlockScaledExpertProjector` and floating-point masters. `BlockScaledProjections::new` uses stochastic
   `MXFP8` backward contractions. To keep the same quantized forward inputs and compute deterministic gradients, use
   `BlockScaledProjections::with_backward_precision(BlockScaledBackwardPrecision::Bf16)` and pass `None` for the
   projector's random state.

   For four-over-six `NVFP4` quantization of both activations and weights in grouped projections, bind
   `Nvfp4ExpertProjector::<C>::new(nvfp4_layer_count, configuration.compute_type())?` for your backend domain `C`. This
   keeps shared-input projections and layers from `nvfp4_layer_count` onwards in `bf16`. The grouped `NVFP4` backward
   pass reconstructs the saved inputs and accumulates both `bf16` gradient products in `f32`.

   For Mosaic GPU, enable `mosaic` on `ryft-models` or both `models` and `mosaic` on `ryft`. The
   [grouped projection example][grouped] selects `MosaicNvfp4ExpertKernel` with `with_grouped_kernel`. It supports
   64 or 128 input channels, 128 output channels and 128 or 256 tokens. This includes the down projection in the
   reduced Inkling 2 model. Other shapes, including the wider Mini and Small projections, use the portable projection.
4. Enable the `sequences` feature of `ryft` and use [`ryft::sequences::tokenizers`][tokenizers] to load the release's
   `tokenizer.json` with `HuggingFaceTokenizer::from_file` (Gemma, Inkling and Muse) or the Mistral `tekken.json` with
   `TekkenTokenizer::from_file`. For a plain prompt, import `SpecialTokenEncoding` and `Tokenizer` from that module and
   call `tokenizer.encode(text, SpecialTokenEncoding::Literal)`. If the model expects a start token, insert it first
   (e.g., the one that `HuggingFaceTokenizer::start_token` returns). For chat, use a renderer from
   [`ryft::sequences::renderers`][renderers], such as `Gemma4Renderer` for instruction-tuned Gemma weights, which takes
   the `Gemma4Template` that a `Gemma4Variant` converts into. Keep the tokens of each sampled response with
   `Message::with_sampled_tokens`, as parsing a tool call can discard details of its original spelling. The renderer
   then puts those tokens into later prompts and training examples unchanged.

Images, video frames and audio enter as decoded pixels or samples. For Gemma, convert them with `Gemma4Image::from_rgb`
or `Gemma4Audio::from_samples` and use `token_count()` for the content part of the conversation. Encode them with
`Gemma4VisionEncoder::encode` or `Gemma4AudioEncoder::encode`. `Gemma4Media::pack` prepares the padding identifiers and
visual groups, and `Gemma4Media::insert` places the features in the rendered spans. Keep mutually visible patches in a
single prefill chunk. For Inkling, convert pixels with `Inkling2Image::from_pixels` and use `sequences::insert_features`
with normalized token embeddings. Pass the result as the `embeddings` of `model.hidden_states` for scoring or of
`model.extend` for cached decoding. For drafting, call `model.hidden_states_with_taps` or `model.extend_with_taps` with
`configuration.drafter_taps()`. Accumulate the valid states of each tap in order to reuse the prefix for drafting. The
released drafters require 48 target visits.

Load a matched Inkling drafter or Gemma IT assistant from its separate checkpoint. The caller owns sampling, acceptance
and recovery after a rejected draft. Gemma import currently targets floating-point Safetensors. GGUF and quantized
Gemma containers need their own conversion. Muse Glimmer 1.5 and Mistral 5 currently cover the text decoder only. Their
importers skip the vision arrays of a release, and the Mistral importer converts the packed `MXFP4` experts to
floating-point parameters.

The Gemma, Inkling and Muse decoders evaluate short inputs directly and longer ones in blocks of 128 queries. A read of
more than 1,024 keys whose `F32` scores exceed the [attention score budget][budget] runs in two passes over blocks of
keys, which bounds memory at the cost of time. The default budget is 128 MiB per score matrix. Use
`configuration.with_attention_score_budget(bytes)` before binding the decoder to tune this trade-off. For packed
training or long caches on a CPU, start with `with_attention_score_budget(0)`. On a GPU, reading more keys at once can
reduce the cost of launching kernels. Mistral 5 has no budget, since each of its attention queries reads at most 2,048
selected keys.

When writing generic decoder code, use `V: DecoderOperations` and `V::Type: ArrayMemberType` to include the loop and
differentiation operations. For Mistral 5, use `V: Mistral5Operations`, which adds its recurrent and sparse attention
loops.

[budget]:
  https://docs.rs/ryft-models/latest/ryft_models/struct.Gemma4Configuration.html#method.with_attention_score_budget
[decoder]: https://docs.rs/crate/ryft-models/latest/source/src/inkling/decoder/mod.rs
[experiments]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md#profiling-a-resident-inkling-2-step
[gemma]: https://huggingface.co/collections/google/gemma-4
[grouped]: https://docs.rs/crate/ryft/latest/source/examples/kernels/grouped.rs
[import]: https://docs.rs/crate/ryft/latest/source/examples/models/inkling_2_import.rs
[inkling]: https://huggingface.co/thinkingmachines/Inkling-2-Mini
[mistral]: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
[muse]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
[nvfp4]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#fused-nvfp4-quantization
[renderers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md#rendering-a-conversation
[ryft-checkpoints]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[tokenizers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md#encoding-and-decoding-text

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
