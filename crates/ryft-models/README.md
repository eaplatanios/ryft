<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-models-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-models-wordmark.svg"
      alt="ryft-models" width="469">
  </picture>
</h1>

<p align="center">
  Work-in-progress model definitions and importers
</p>

> [!WARNING]
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

`ryft-models` hosts model definitions written over the backend-independent array capabilities of
[`ryft-core`][ryft-core], together with the components that surround a model, namely importers of released
checkpoints, tokenizers, and conversation renderers.

This crate depends on `ryft-core` and [`ryft-checkpoints`][ryft-checkpoints] only among the Ryft crates. It has no
XLA, PJRT, or accelerator dependency, so its models run on any backend whose values implement the array capabilities
of `ryft-core`.

[ryft-checkpoints]: https://crates.io/crates/ryft-checkpoints
[ryft-core]: https://crates.io/crates/ryft-core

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
