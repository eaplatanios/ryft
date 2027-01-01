# API Reference

The API reference is the rustdoc of Ryft's crates. It states the contract of every public item, and the guide shows
how the items work together. Which reference describes the code that you build depends on how your `Cargo.toml` names
Ryft.

| Your project depends on                   | Read                                                                     |
|-------------------------------------------|--------------------------------------------------------------------------|
| The Git revision that this guide displays | [The reference on this site](../api/index.html)                          |
| Another Git revision                      | [A reference that you build from that revision](#the-complete-reference) |
| A version from crates.io                  | [The docs.rs page of that version](#released-packages)                   |

## The Reference on This Site

The last line of the [Introduction](../index.md) names the commit that this guide documents. Each generated dependency
entry for a Ryft crate pins that commit, as [Installation](../getting-started/installation.md) explains, and the
[reference on this site](../api/index.html) is built from it. Its entry page repeats the commit, so compare the two when
you arrive from a bookmark or a search engine.

Start with the crate your program imports. If you use `ryft::xla::Session`, the page of `ryft` lists
`pub use ryft_xla as xla` among its re-exports. Follow that link to find
[`ryft_xla::sessions::Session`](../api/ryft_xla/sessions/struct.Session.html). Similarly, [Training a Network on
XOR](../training/xor.md) imports `ryft::optimizers::Adam`. Follow the `optimizers` re-export to find
[`Adam`](../api/ryft_optimizers/optimizers/adam/struct.Adam.html). The rustdoc search field covers all the crates
documented on the site.

## Coverage and Features

The entry page of the reference lists each documented crate with the Cargo features that were enabled when its pages
were built. Read that list before you conclude that an item does not exist.

- An item behind a feature that the list does not name has no page. The pages do not mark which feature an item
  needs, so the list and the `[features]` table of the crate are the places to look.
- The list follows the profile in [`docs/api.toml`](https://github.com/eaplatanios/ryft/blob/main/docs/api.toml),
  which adds features to the defaults of each crate. The profile includes the features that select an accelerator
  plugin, such as `cuda-13` or `metal`, so the items behind them have pages.
- Some features change which inputs a method accepts. For example, enabling `s3` lets
  [`FileSystemPath::parse`](../api/ryft/struct.FileSystemPath.html#method.parse) open `s3://` URLs. The reference
  documents this on the method itself, even though the reference build leaves `s3` off.
- For the `ryft::sequences` types in [Tokenizing Text and Conversations](../training/sequences.md), open
  [`ryft_sequences`](../api/ryft_sequences/index.html) directly. The reference enables `parallel` on that crate and
  leaves the `sequences` feature off the `ryft` index to keep the site within its size limit.
- `ryft-mlir` has no pages on this site, because they are the largest part of the reference and the site would exceed
  the size that GitHub Pages serves. The pages of the other crates still show the items that use it, and a link from
  one of them to a `ryft_mlir` item leads nowhere. The entry page links to the source of `ryft-mlir` at the documented
  commit.
- `ryft-models` has no pages on this site either. It is not ready for release, and this guide does not cover it yet.
  The pages of `ryft` therefore leave out its `models` feature.

## The Complete Reference

The complete reference documents every public library of Ryft, `ryft-mlir` included, in one rustdoc tree with one search
index. It uses the same feature profile as the site, so you still need to check which features were enabled. The entry
page of the reference on the published site links to an archive for the documented commit, named
`ryft-api-reference-<commit>.tar.gz`, with a checksum file beside it. Download both into an empty directory. In that
directory, run the following commands to unpack the archive only if the checksum matches.

```sh
shasum -a 256 -c ryft-api-reference-*.tar.gz.sha256 &&
    tar -xzf ryft-api-reference-*.tar.gz
```

On Linux, `sha256sum --check` reads the same checksum file. The archive unpacks into a directory of the same name.
Open its `index.html` in a browser. Its `manifest.json` records the commit, the Rust toolchain and the features of
each crate. The archive of the commit that this page was first checked with held about 145 MB, and about 1.5 GB after
unpacking.

To build the complete reference yourself, for the displayed commit or any other, check out that commit of the
[repository](https://github.com/eaplatanios/ryft) and run the following command in it. The command prints the
directory that holds the pages. It neither downloads nor builds XLA, so it needs no native archive and no accelerator.

```sh
cargo run --locked -p ryft-docs -- check api --artifact complete --skip-packages
```

## Released Packages

<!-- edition: development -->
A project that depends on a version from crates.io builds the code of that release, which can differ from the commit
that this guide documents. Read the docs.rs page of that exact version, at `https://docs.rs/<crate>/<version>`, where
`<crate>` is the package name such as `ryft` or `ryft-kernels`. The `latest` page of docs.rs follows the newest
release and not your lockfile, so prefer the address with the version.
<!-- /edition -->
<!-- edition: release -->
This book documents the release that the last line of the [Introduction](../index.md) names, and each link to an API
item leads to the docs.rs page of that exact version. The [entry page of the reference](../api/index.html) lists the
docs.rs page of every crate and offers the complete reference of the release as a download. A project that depends on
another version builds other code, so read the docs.rs page of that version, at `https://docs.rs/<crate>/<version>`,
where `<crate>` is the package name such as `ryft` or `ryft-kernels`. The `latest` page of docs.rs follows the newest
release and not your lockfile, so prefer the address with the version.
<!-- /edition -->

docs.rs documents each crate on its own. The [docs.rs metadata](https://docs.rs/about/metadata) of each Ryft crate asks
for the features that the references of this guide enable for that crate, so an item behind one of those features
appears with a label that names the feature. An item behind any other feature does not appear. The checks behind this
guide do not read the pages that docs.rs publishes.
