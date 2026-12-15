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
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

`ryft-models` hosts model definitions written over the backend-independent array capabilities of
[`ryft-core`][ryft-core], together with the components that surround a model, namely importers of released
checkpoints, tokenizers, and conversation renderers.

This crate depends on `ryft-core` and [`ryft-checkpoints`][ryft-checkpoints] only among the Ryft crates. It has no
XLA, PJRT, or accelerator dependency, so its models run on any backend whose values implement the array capabilities
of `ryft-core`.

## Decoding a Batch with Inkling 2

Two documents share a batch, but only the first has a new token. The [decoder][decoder] uses an activity mask to
advance each document independently. This example uses the reduced Inkling 2 configuration and randomly initialized
weights, so you can check the cache update without downloading a checkpoint. Add [`ryft`][ryft] and `ryft-models`
with `default-features = false` on both to run it on the CPU without XLA or safetensors.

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

Each row has room for eight tokens. Set both entries of `active` to `true` and the lengths become `[1, 1]`.
To continue decoding, pass `next` into the following step so the decoder can reuse each row's attention history.

## Using a Released Model

The [Inkling 2 importer][importer] maps checkpoint arrays to decoder parameters. The [tokenizer][tokenizer]
converts text to token identifiers, and the [conversation renderer][renderer] arranges the tokens for each turn.
See the [Inkling 2 experiments][experiments] for examples of decoding with a resident cache.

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
