# Models

Which token would a decoder choose after `[11, 42, 7, 99]`? This chapter uses `ryft-models` to run a reduced Inkling 2
decoder and follow those four tokens through 48 layer visits to a prediction. The weights are random, so you can check
how the decoder works without downloading a checkpoint. The final sections explain how to use the tokenizer and importer
for a released model.

It assumes you know what a parameterized structure and its _leaves_ (the arrays that it holds) are, as the [XOR
tutorial](xor.md) shows for a two-layer model. Every leaf has a _path_ such as `$.hidden.weights`, which names the
fields on the way from the whole structure to the leaf.

## Example

The program describes the decoder and computes a score, or _logit_, for each possible next token at each position. Both
backends start with the same parameters. Run on the CPU to check a specific prediction. Pick a backend below. Each
choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The dependencies are `ryft-core` and `ryft-models`, as in the [`ryft-models`
README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md). The program needs no checkpoint, no
download and no accelerator.

```toml
{{#include ../../generated/models-inkling-reference.toml}}
```

```rust
{{#include ../../examples/models/reference.rs:imports}}

{{#include ../../examples/models/inkling.rs:shared}}

{{#include ../../examples/models/reference.rs:main}}
```

### XLA

The dependencies are `ryft` with the `xla` feature and `ryft-models`. The first build downloads a native library of
about 160 MB unless a copy is already cached. The program places the parameters and the inputs on a device and copies
the logits back, and every operation runs on the device as the decoder reaches it.

```toml
{{#include ../../generated/models-inkling-xla.toml}}
```

```rust
{{#include ../../examples/models/xla.rs:imports}}

{{#include ../../examples/models/inkling.rs:shared}}

{{#include ../../examples/models/xla.rs:main}}
```

</div>

### What You Should See

On the reference backend and XLA CPU, `cargo run` produced the following lines.

```text
{{#include ../../examples/models/output.txt}}
```

The fixed seed reproduces the starting weights. Logits can still vary. On the CPU the two programs differed in the
fourth decimal place in the runs that produced this output. Both require every logit to be finite. On the CPU they also
require the predicted token to be 274 and the first four logits at the last position to be within `0.001` of the values
from those runs.

On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, the XLA program predicted token 368 in every
`F32` run and token 406 in `BF16`. Its logits also changed between runs in the third decimal, for example 2.739 and
2.732 for the predicted token. The cause has not been determined, so the program compares the prediction only on the
CPU.

## How the Reduced Decoder Works

### Layers and Repeated Visits

[`Inkling2Configuration::reduced`][reduced] keeps the layer layout of the Inkling 2 Mini release and shrinks its widths.
Both have 24 physical layers, in blocks of six whose last layer can attend to the whole document prefix while the others
use a local window. The reduced decoder has a residual width of 128 instead of 2304, 16 experts per layer instead of
128, and a vocabulary of 500 usable tokens instead of 200,058.

Layers 6 to 17 form a loop that the decoder applies three times with the same parameters.
[`layer_schedule`](../api/ryft_models/inkling/configuration/struct.Inkling2Configuration.html#method.layer_schedule)
lists the physical layer of every _visit_. A visit is one application of a layer.

```text
visits   0 …  5   6 … 17   18 … 29   30 … 41   42 … 47
layers   0 …  5   6 … 17    6 … 17    6 … 17   18 … 23
```

That makes 6 + 3 × 12 + 6 = 48 visits, and layer 6 runs at visits 6, 18 and 30. At visits 18 and 30 the decoder starts
again from the state before layer 6. Gates in the loop layers let it read messages from the previous pass. Each pass can
therefore produce a different result with the same weights. Reverse mode adds the contributions of all three visits to
the gradient of each shared leaf, such as `$.layers[6].experts.gate_up`.

### Parameter Paths

[`Inkling2Decoder::random`](../api/ryft_models/inkling/decoder/struct.Inkling2Decoder.html#method.random) fills every
leaf from its own pseudo-random stream, seeded by `seed` and the name of the release array of that leaf, so the same
seed always gives the same model. These values are for tests and experiments. They are not how Inkling 2 is initialized
for training.

The decoder has 694 leaves, the same number as the decoder arrays of the Mini release, because the layout is the same.
Their paths mirror the Rust structure. For instance, `$.layers[6].experts.gate_up` is the `gate_up` field of the experts
of the seventh physical layer. A training loop selects leaves by path. [`is_trainable_parameter`][trainable] returns
`false` for the 24 router biases, one per layer. A router bias changes which experts receive a token. To keep these
biases fixed even under weight decay, pass `|path| !Inkling2Configuration::is_trainable_parameter(path)` as the freeze
mask to [`Partition::selective`](optimizers.md#train-only-some-leaves). The negation matters because the mask selects
the leaves to freeze.

[`Inkling2Decoder::specification`](../api/ryft_models/inkling/decoder/struct.Inkling2Decoder.html#method.specification)
returns the same structure with a description of the release array in place of each leaf. That is the boundary between
Ryft's names and the release's names. The output shows that `$.layers[6].experts.gate_up` is read from
`model.llm.layers.6.mlp.experts.w13_weight`, and the importer uses the same pairs.

### From Token IDs to a Prediction

The decoder receives four arrays of shape `[1, 4]` holding token IDs, positions, document IDs and a mask distinguishing
tokens from padding. Each row holds a sequence. You can pack several documents into one row and use the document IDs to
keep the attention of each token within its own document. Here all four tokens belong to document 0.

[`logits_with_diagnostics`](../api/ryft_models/inkling/decoder/struct.Inkling2Model.html#method.logits_with_diagnostics)
returns logits of shape `[1, 4, 500]`. The reduced decoder allocates 512 vocabulary rows, of which 500 are usable.
Position $i$, counting from 0, scores every usable token as a continuation of the first $i + 1$ tokens. The final 500
scores follow token 99. On the CPU, token 274 has the largest score, 2.935.

### Comparing Two Runs

Try changing `DataType::F32` to `DataType::BF16` in both CPU programs. This restores the default compute type for the
projections and the residual stream. Look at the two types just before the prediction. The 48 states now have type
`bf16[1, 4, 128]`, while the logits stay `f32[1, 4, 500]`.

In our runs the reference backend predicted token 21 with a logit of 2.613 and XLA CPU predicted token 160 with a logit
of 2.539. Both failed the check for token 274. The cause of the disagreement is unknown. Restore `DataType::F32` to
repeat the checked example.

To locate a disagreement, compare `diagnostics.states()` in visit order. Each entry holds the running state of shape
`[1, 4, 128]` after that visit. At the first visit where the states differ appreciably, compare the same entry of
`diagnostics.routing_weights()`. It has four rows, one per token, and 16 columns, one per expert. A zero weight means
the expert contributes nothing to that token. A change in which columns are nonzero tells you that the two runs sent the
token to different experts. Use `configuration.layer_schedule()[visit]` to find the physical layer.

## Tokenization

The reduced decoder has no tokenizer. Its token IDs are indices into its own vocabulary of 500 rows, and the program
chooses them by hand. A released model comes with a `tokenizer.json` file, and
[`HuggingFaceTokenizer`](../api/ryft_models/tokenizers/hugging_face/struct.HuggingFaceTokenizer.html) reads it to turn
text into the IDs of the release's vocabulary, with `encode_prompt` for a plain prompt. For a conversation,
[`Inkling2Renderer`](../api/ryft_models/renderers/inkling_2/struct.Inkling2Renderer.html) inserts the control tokens of
the chat format and asks the tokenizer to encode the text between them. IDs from the release tokenizer index the 200,058
usable rows of the release and mean nothing to the reduced decoder. This guide does not run the release tokenizer,
because it needs the downloaded file.

## Importing a Release

The released weights are a separate, opt-in run. Nothing in this chapter's programs reads them, and no ordinary check of
the guide downloads them. The Mini release lives in the Hugging Face repository
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Its weights are a single
Safetensors file of 19,526,019,168 bytes, and its tokenizer file has 26,178,678 bytes.
[`inkling_2_mini_manifest`](../api/ryft_models/inkling/importer/fn.inkling_2_mini_manifest.html) pins nine files from
revision `ed40e7da625f594fc9c4990f5f66be24873c22d7` by size and SHA-256 digest.

[`Inkling2Importer`](../api/ryft_models/inkling/importer/struct.Inkling2Importer.html) reads the 694 decoder arrays and
128 auxiliary arrays for the packed projections. It skips the 422 vision encoder arrays. The release stores the expert
projections in the block-scaled `NVFP4` format for the first 20 layers and `MXFP8` for the last four. `Importer::import`
decodes them, one expert at a time, into `F32` master parameters for training, while
[`import_quantized`](../api/ryft_models/inkling/importer/struct.Inkling2Importer.html#method.import_quantized) keeps the
packed weights and scales for inference. Both convert the other parameters to `F32`. If a full decoded projection is too
large to keep in memory, use
[`import_slices`](../api/ryft_models/inkling/importer/struct.Inkling2Importer.html#method.import_slices) to process
individual experts or blocks of rows.

To check a downloaded release, run the import example from a checkout of the Ryft repository, with `release` set to the
directory that holds `config.json`, `hf_quant_config.json`, `model.safetensors.index.json` and the weights.

```sh
cargo run --release -p ryft --no-default-features --features checkpoints \
  --example models_inkling_2_import -- "$release"
```

The example verifies the pinned sizes and digests of those four files, checks that the decoder arrays match the release,
decodes the master parameters in slices and prints a JSON report. It leaves the tokenizer unchecked. `--skip-digest`
skips hashing the large weights file. This guide has not run the example because it needs the download.

## Further Examples

- The [`ryft-models` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md) decodes a batch
  token by token with a cache and scores a document with a reduced Gemma 4 decoder. Its section on using a released
  model lists every step from `config.json` to the tokenizer.
- The [import example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/inkling_2_import.rs)
  shows how to read a release in slices that fit in host memory.
- [A Complete Training Loop](complete-training-loop.md) compiles, checkpoints and resumes a training step, which is the
  pattern that a decoder needs at scale.

[reduced]: ../api/ryft_models/inkling/configuration/struct.Inkling2Configuration.html#method.reduced
[trainable]: ../api/ryft_models/inkling/configuration/struct.Inkling2Configuration.html#method.is_trainable_parameter
