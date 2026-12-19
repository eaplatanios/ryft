# Contributing to `ryft`

This guide covers the toolchains, building and testing the workspace, and adding runnable examples. See
[`AGENTS.md`](AGENTS.md) for the repository's code, documentation, and testing conventions.

## Prerequisites

- **Rust:** the toolchain pinned by [`rust-toolchain.toml`](rust-toolchain.toml). `rustup` will pick
  this up automatically.
- **Platform / accelerator toolchains:** these are only required if you are building the corresponding
  backend. See the per-crate READMEs for details:
  - [`crates/ryft-xla-sys/README.md`](crates/ryft-xla-sys/README.md) — XLA artifacts and supported platforms.
  - [`crates/ryft-pjrt/README.md`](crates/ryft-pjrt/README.md) — PJRT bindings.
  - [`crates/ryft-cuda/README.md`](crates/ryft-cuda/README.md) — CUDA bindings and launch runtime.
  - [`crates/ryft-mlir/README.md`](crates/ryft-mlir/README.md) — MLIR bindings.

## Building, Testing, and Formatting

Run these commands from the workspace root. See the [verification guidelines](AGENTS.md#verification) for help
choosing which checks to run.

```sh
cargo build                  # build all crates
cargo build -p <crate>       # build one crate
cargo check                  # type-check all crates
cargo test                   # run all tests
cargo test -p <crate>        # run one crate's tests
cargo fmt                    # format all crates
```

Prefer scoping to a single crate (`-p <crate>`) while iterating to reduce build time and avoid
cross-crate churn.

## Adding a Runnable Example

Group examples by topic under [`crates/ryft/examples/`](crates/ryft/examples/). Name the Cargo target `<topic>_<name>`
so related examples appear together in Cargo's list. For example, `kernels/rules.rs` becomes `kernels_rules` and
`kernels/paged_decode/main.rs` becomes `kernels_paged_decode`.

1. Use `<topic>/<name>.rs` for a single file or `<topic>/<name>/main.rs` for a multi-file example. Start with a
   brief `//!` comment explaining what the example does and how to run it. Import Ryft APIs through `ryft` where the
   facade exposes them and use the development dependencies of the `ryft` package (e.g., `ryft_models`, `serde_json`
   and `tempfile`) for the rest. [Explain the key concepts in the code](.agents/documentation-guidelines.md).
2. Add an `[[example]]` entry in [`crates/ryft/Cargo.toml`](crates/ryft/Cargo.toml) with the target `name`, source
   `path` and any `required-features`. Verify the documented command with the required features and inputs. For
   example, the [Hugging Face example](crates/ryft/examples/checkpoints/hugging_face.rs) runs with just `checkpoints`.

   ```sh
   cargo run -p ryft --no-default-features --features checkpoints --example checkpoints_hugging_face -- \
     model.safetensors runs/model
   ```

3. Check the example's documentation and confirm that Cargo includes the source in the package. The following
   commands check all current examples without running them or requiring a GPU.

   ```sh
   RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links" \
     cargo doc -p ryft --no-deps --examples --features checkpoints,cutile,zarr
   cargo package -p ryft --list --allow-dirty
   ```

4. Link to the packaged source in [Further Examples](README.md#further-examples) and describe what the reader can
   learn by running it.

## Documentation

The guide lives under [`docs/`](docs/). Its chapters are in [`docs/src`](docs/src), the complete programs they include
are in [`docs/examples`](docs/examples) and [`docs/examples/cases.toml`](docs/examples/cases.toml) is the case
inventory. Every program that a reader can copy from a chapter or a package README is registered in that inventory with
a check, so add an entry when you add such a program. Run these commands from the workspace root.

```sh
cargo run --locked -p ryft-docs -- check host     # check the examples that need no native library
cargo run --locked -p ryft-docs -- check xla-cpu  # check the examples that need XLA on the CPU
cargo run --locked -p ryft-docs -- check api      # check the API reference
cargo run --locked -p ryft-docs -- build          # build the guide
cargo run --locked -p ryft-docs -- serve          # preview the guide locally
```

See [`crates/ryft-docs/README.md`](crates/ryft-docs/README.md) for the details.

## Conventions

[`AGENTS.md`](AGENTS.md) is the authoritative source for code style, documentation style, error
handling, ownership and lifetimes, FFI patterns, testing guidelines, and crate-specific conventions.
Please read it before opening a non-trivial PR.

## Licensing

`ryft` is dual-licensed under [Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this
repository, as defined in the Apache 2.0 license, will be dual-licensed as above without any
additional terms or conditions.
