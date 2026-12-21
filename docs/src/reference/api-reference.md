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
[`ryft_xla::sessions::Session`](../api/ryft_xla/sessions/struct.Session.html). If you import a crate directly, as
[Training a Network on XOR](../training/xor.md) does with `ryft_optimizers`, go straight to that crate. The rustdoc
search field covers all the crates documented on the site.

## Coverage and Features

The entry page of the reference lists each documented crate with the Cargo features that were enabled when its pages
were built. Read that list before you conclude that an item does not exist.

- An item behind a feature that the list does not name has no page. The pages do not mark which feature an item
  needs, so the list and the `[features]` table of the crate are the places to look.
- The list follows the profile in [`docs/api.toml`](https://github.com/eaplatanios/ryft/blob/main/docs/api.toml),
  which adds features to the defaults of each crate. The profile enables none of the features that select an
  accelerator plugin, such as `cuda-13` or `metal`.
- `ryft-mlir` has no pages on this site, because they are the largest part of the reference and the site would exceed
  the size that GitHub Pages serves. The pages of the other crates still show the items that use it, and a link from
  one of them to a `ryft_mlir` item leads nowhere. The entry page links to the source of `ryft-mlir` at the documented
  commit.
- `ryft-models`, `ryft-tokenizers` and `ryft-renderers` have no pages on this site either. They are not ready for
  release, and this guide does not cover them yet.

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

A project that depends on a version from crates.io builds the code of that release, which can differ from the commit
that this guide documents. Read the docs.rs page of that exact version, at `https://docs.rs/<crate>/<version>`, where
`<crate>` is the package name such as `ryft` or `ryft-kernels`. The `latest` page of docs.rs follows the newest
release and not your lockfile, so prefer the address with the version.

The checks behind this guide build and verify the reference on this site and the complete reference. They do not
build or read the docs.rs pages. docs.rs documents each crate on its own, with the default features of that crate
unless the package asks for others in its [docs.rs metadata](https://docs.rs/about/metadata), and the crates of Ryft
ask for none.
