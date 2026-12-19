# Models

`ryft-models` implements the decoders of released language models, together with their tokenizers and importers for
their checkpoints. This chapter runs a reduced Inkling 2 decoder with a fixed seed on a four-token document and follows
the tokens through its layers to a prediction. It then separates what that small model shows from what using the
released weights involves.

It assumes you know what a parameterized structure and its _leaves_ (the arrays that it holds) are, as the
[XOR tutorial](xor.md) shows for a two-layer model. Every leaf has a _path_ such as `$.hidden.weights`, which names the
fields on the way from the whole structure to the leaf.

## Example

The program describes the decoder, computes the logits of every position and checks the prediction that follows the last
token. The configuration, the parameters and the checks are the same on both backends. Pick the backend you want to run.
Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The dependencies are `ryft-core` and `ryft-models`, as in the
[`ryft-models` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md). The program needs no
checkpoint, no download and no accelerator.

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

`cargo run` prints the same lines on both backends.

```text
{{#include ../../examples/models/output.txt}}
```

The two backends round differently, and their logits on the CPU differed in the fourth decimal on the runs that produced
this output. The program prints three decimals and requires every logit to be finite. On the CPU, it also requires the
predicted token to be 274 and each checked logit to be within `0.001` of the value from those runs.

On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, the XLA program predicted token 368 in every
`F32` run and token 406 in `BF16`, against 274 on the CPU plugin. Its logits also changed between runs in the third
decimal, for example 2.739 and 2.732 for the predicted token. The lines before the logits were the same as above. The
cause has not been determined, so the program compares the prediction only on the CPU.

## How the Reduced Decoder Works

### Layers and Repeated Visits

[`Inkling2Configuration::reduced`](../api/ryft_models/inkling/configuration/struct.Inkling2Configuration.html#method.reduced)
keeps the layer layout of the Inkling 2 Mini release and shrinks its widths. Both have 24 physical layers, in blocks of
six whose last layer attends to the whole document while the others attend to a local window. The reduced decoder has a
residual width of 128 instead of 2304, 16 experts per layer instead of 128, and a vocabulary of 500 usable tokens
instead of 200,058.

Layers 6 to 17 form a loop that the decoder applies three times with the same parameters.
[`layer_schedule`](../api/ryft_models/inkling/configuration/struct.Inkling2Configuration.html#method.layer_schedule)
lists the physical layer of every _visit_ (one application of a layer):

```text
visits   0 …  5   6 … 17   18 … 29   30 … 41   42 … 47
layers   0 …  5   6 … 17    6 … 17    6 … 17   18 … 23
```

That makes 6 + 3 × 12 + 6 = 48 visits, and layer 6 runs at visits 6, 18 and 30. Every pass after the first also reads
the states that the previous pass produced, through gates that only the loop layers have. A weight of a loop layer, such
as `$.layers[6].experts.gate_up`, takes part in three visits, so its gradient is the sum over all three, which reverse
mode produces without special handling because the same leaf is used every time.

### Parameter Paths

[`Inkling2Decoder::random`](../api/ryft_models/inkling/decoder/struct.Inkling2Decoder.html#method.random) fills every
leaf from its own pseudo-random stream, seeded by `seed` and the name of the release array of that leaf, so the same
seed always gives the same model. These values are for tests and experiments. They are not how Inkling 2 is initialized
for training.

The decoder has 694 leaves, the same number as the decoder arrays of the Mini release, because the layout is the same.
Their paths mirror the Rust structure: `$.layers[6].experts.gate_up` is the `gate_up` field of the experts of the
seventh physical layer. A training loop selects leaves by path.
[`is_trainable_parameter`](../api/ryft_models/inkling/configuration/struct.Inkling2Configuration.html#method.is_trainable_parameter)
returns `false` for the 24 router biases, one per layer. A router bias only changes which experts a token is sent to,
and it stays fixed during training, including under weight decay. [Train Only Some
Leaves](optimizers.md#train-only-some-leaves) shows how to keep such leaves out of the update.

[`Inkling2Decoder::specification`](../api/ryft_models/inkling/decoder/struct.Inkling2Decoder.html#method.specification)
returns the same structure with a description of the release array in place of each leaf. That is the boundary between
Ryft's names and the release's names. The output shows that `$.layers[6].experts.gate_up` is read from
`model.llm.layers.6.mlp.experts.w13_weight`, and the importer uses the same pairs.

### From Token IDs to a Prediction

A document reaches the decoder as four arrays of shape `[1, 4]`, one row per document and one column per position: the
token IDs, their positions, the document that each position belongs to, and whether it holds a token or padding.
[`logits_with_diagnostics`](../api/ryft_models/inkling/decoder/struct.Inkling2Model.html#method.logits_with_diagnostics)
returns the logits and the running state after each of the 48 visits, each of shape `[1, 4, 128]`. The logits have shape
`[1, 4, 500]`. Row $i$, counting from 0, scores every token of the vocabulary as the continuation of the first $i + 1$
tokens, and the last row, which follows token 99, gives token 274 the highest logit, 2.935.

The configuration computes in `F32` because of a current limitation. The release, and `reduced` without the call to
`with_compute_type`, compute the projections and keep the residual stream in `BF16`, and in `BF16` the two backends
currently disagree on this model. Remove that call and run both programs again: the reference program predicts token 21
with a logit of 2.613 and the XLA program predicts token 160 with a logit of 2.539, and both fail their assertions. The
cause has not been determined. Until it is, compare the two backends in `F32`.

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
[`inkling_2_mini_manifest`](../api/ryft_models/inkling/importer/fn.inkling_2_mini_manifest.html) pins every file of
revision `ed40e7da625f594fc9c4990f5f66be24873c22d7` by size and SHA-256 digest.

[`Inkling2Importer`](../api/ryft_models/inkling/importer/struct.Inkling2Importer.html) reads the decoder and leaves the
vision encoder unread. The release stores the expert projections in the block-scaled `NVFP4` format for the first 20
layers and `MXFP8` for the last four. `Importer::import` decodes them, one expert at a time, into `F32` master
parameters for training, while
[`import_quantized`](../api/ryft_models/inkling/importer/struct.Inkling2Importer.html#method.import_quantized) keeps the
packed weights and scales for inference. Both convert the other parameters to `F32`.

To check a downloaded release, run the import example from a checkout of the Ryft repository, with `release` set to the
directory that holds `config.json`, `hf_quant_config.json`, `model.safetensors.index.json` and the weights:

```sh
cargo run --release -p ryft --no-default-features --features checkpoints \
  --example models_inkling_2_import -- "$release"
```

The example verifies the pinned sizes and digests, checks that the decoder arrays match the release, decodes the master
parameters one expert or block of rows at a time and prints a JSON report. `--skip-digest` skips hashing the large file.
This guide has not run the example, because it needs the download.

## Further Examples

- The [`ryft-models` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md) decodes a batch
  token by token with a cache and scores a document with a reduced Gemma 4 decoder. Its section on using a released
  model lists every step from `config.json` to the tokenizer.
- The [import example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/inkling_2_import.rs)
  shows how to read a release in slices that fit in host memory.
- [A Complete Training Loop](complete-training-loop.md) compiles, checkpoints and resumes a training step, which is the
  pattern that a decoder needs at scale.
