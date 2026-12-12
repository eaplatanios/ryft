<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-core-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-core-wordmark.svg"
      alt="ryft-core" width="388">
  </picture>
</h1>

<p align="center">
  Work-in-progress core APIs
</p>

> [!WARNING]
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

`ryft-core` is intended to host Ryft's core abstractions for tracing, automatic differentiation, and Just-In-Time (JIT)
compilation. Today, the most complete and usable part of this crate is the
[`Parameterized`](https://docs.rs/ryft-core/latest/ryft_core/parameters/trait.Parameterized.html) API.

## Coming Soon

`ryft-core` is expected to grow into the main home for higher-level tracing, automatic differentiation,
and Just-In-Time (JIT) compilation APIs. Those pieces are still being actively developed and are not yet ready
to take a dependency on.

#### License

<sup>
Licensed under either <a href="../../LICENSE-APACHE">Apache License, Version 2.0</a>
or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
