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

`ryft-models` lets you [decode a batch of documents](#decoding-a-batch-with-inkling-2) with Inkling 2. You can start
with random weights or [import a released model](#using-a-released-model). The crate also provides a tokenizer and a
conversation renderer to turn messages into the tokens the decoder expects.

The models run on any backend whose values support the required [`ryft-core`][ryft-core] array operations. The crate
also uses [`ryft-checkpoints`][ryft-checkpoints] for weights and `ryft-macros` for derives. It has no dependency on XLA,
PJRT or an accelerator.

## Decoding a Batch with Inkling 2

Two documents share a batch, but only the first has a new token. How can the [decoder][decoder] advance one document
without changing the other's history? Give it one token per row and a Boolean mask that says which rows are active.

This example uses the reduced Inkling 2 configuration and randomly initialized weights, so you can check the cache
update without downloading a checkpoint. In a Cargo project, add [`ryft`][ryft] and `ryft-models` with
`cargo add ryft ryft-models --no-default-features` to use the CPU without XLA or safetensors. Put the following in
`src/main.rs` and run `cargo run`.

```rust
use ryft::Array;
use ryft_models::{FloatingExpertProjector, Inkling2Cache, Inkling2Configuration, Inkling2Decoder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let configuration = Inkling2Configuration::reduced();
    let decoder = Inkling2Decoder::random(&configuration, 7)?;
    let projector = FloatingExpertProjector::new(configuration.compute_type());
    let cache = Inkling2Cache::zeros(&configuration, 2, 8)?;

    let tokens = Array::matrix(2, 1, vec![11i32, 42])?;
    let active = Array::matrix(2, 1, vec![true, false])?;
    let (_, next) = decoder.decode_step(&configuration, &projector, &tokens, &active, &cache)?;
    assert_eq!(next.lengths().elements::<i32>()?, vec![1, 0]);
    Ok(())
}
```

`Inkling2Cache::zeros` gives each of the two documents room for eight tokens. The first row accepts token 11. The second
row ignores token 42 because its mask entry is `false`. To advance both documents on the first step, set both entries to
`true` and change the expected lengths to `[1, 1]`.

`decode_step` returns the updated cache along with a score for each possible next token. These scores are the logits.
Pass `next` into the following step to reuse each document's attention and convolution history. An inactive row or a row
that has reached capacity keeps its history and returns zero logits. Compare the lengths before and after a call to see
which rows advanced.

## Using a Released Model

The [Inkling 2 importer][importer] can load the same checkpoint for inference or training. Use
`Inkling2Configuration::inkling_2_mini()` for the Mini release. If you read `config.json` yourself, set the number of
leading `NVFP4` layers with `with_nvfp4_layer_count`. The quantization manifest records that count. Mini uses `NVFP4`
for its first 20 layers and `MXFP8` for the last four.

For inference, keep the expert weights and their scales together. The following excerpt assumes you have opened the
release as a `SafetensorsCheckpoint` named `checkpoint` and prepared `tokens` and `active` as in the batch example.
Enable the default `safetensors` feature of `ryft-models`.

```rust
use ryft_models::{Inkling2Cache, Inkling2Configuration, Inkling2Importer, QuantizedExpertProjector};

let configuration = Inkling2Configuration::inkling_2_mini();
let importer = Inkling2Importer::new(configuration.clone());
let decoder = importer.import_quantized(&checkpoint, |_, array| Ok(array))?;
let projector = QuantizedExpertProjector::new(configuration.compute_type());
let cache = Inkling2Cache::zeros(&configuration, 2, 8)?;
let (logits, next) = decoder.decode_step(&configuration, &projector, &tokens, &active, &cache)?;
assert_eq!(next.lengths().elements::<i32>()?, vec![1, 0]);
```

The closure keeps all parameters on the host. For a compiled decoder, upload each array in the closure so you can
release its host storage before reading the next one. Each `NVFP4` byte holds two weights. When decoding one token, the
projector selects the experts and their scales before splitting the bytes. It quantizes the activations on each call and
reuses the stored weight codes. The backend determines whether the product runs in a native block-scaled kernel.

For training, use `Importer::import` from [`ryft-checkpoints`][ryft-checkpoints]. It decodes the expert weights into
`f32` parameters that an optimizer can update. Use `FloatingExpertProjector` for ordinary floating-point products or
`BlockScaledExpertProjector` to quantize both inputs on each call and differentiate the result.

For a conversation, the [renderer][renderer] uses the [tokenizer][tokenizer] to encode each message and adds the role
and content markers the model expects. The resulting token identifiers take the place of 11 and 42 in the example. See
the [Inkling 2 experiments][experiments] for examples of keeping the cache on the device between steps.

[decoder]: https://docs.rs/crate/ryft-models/latest/source/src/inkling2/decoder.rs
[experiments]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md#profiling-a-resident-inkling-2-step
[importer]: https://docs.rs/crate/ryft-models/latest/source/src/inkling2/importer.rs
[renderer]: https://docs.rs/crate/ryft-models/latest/source/src/renderers/inkling2.rs
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-checkpoints]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[tokenizer]: https://docs.rs/crate/ryft-models/latest/source/src/tokenizers/hugging_face.rs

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
