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

## Pull Request Checks

Two workflows run in parallel on every pull request and push to `main`. Both use standard GitHub-hosted CPU runners.
You can also run either workflow from the Actions tab.

- **CI passed** summarizes [CI](.github/workflows/ci.yaml). It checks formatting, tests the workspace in groups on
  Linux and checks conditional writes, publication and process exit on Windows. When you add a workspace member, add it
  to a test group in `ci.yaml`. The coverage check lists missing and unknown packages.
- **Docs passed** summarizes [the documentation checks](#writing-and-previewing). They include both example groups,
  the guide, the API reference and the contents of each publishable crate. Each package must carry the original README,
  licenses and notice. Publication runs separately on `main`.

To reproduce a Linux job, run `cargo test --locked` with one `-p <crate>` per package in the group. Use the same group
to enable the same features. For example, `ryft-checkpoints` runs once with its defaults and again with XLA through
`ryft`. The Backends job sets `RUST_TEST_THREADS=1` so long XLA compilations do not block other tests that have time
limits. The facade job runs `cargo test --locked --tests`, `cargo test --locked --doc` and
`cargo check --locked --examples` with its package selection to avoid linking XLA into every example. Check formatting
with `cargo fmt --all -- --check`.

Jobs that use XLA need the published Linux x86_64 CPU archive for the commit in
[`MODULE.bazel`](crates/ryft-xla-sys/MODULE.bazel). If the archive is missing or fails verification, CI stops before a
source build. See [building and publishing native archives](crates/ryft-xla-sys/README.md#build-and-publish). Native
releases and [GPU probes](crates/experimental/README.md#gpu-integration-tests) run only by manual dispatch and can use
paid runners.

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

See [`crates/ryft-docs/README.md`](crates/ryft-docs/README.md) for the details of each command, for how to add an
example and a chapter, and for the options named below.

### Writing and Previewing

A chapter that is planned and not written yet holds only its title and a placeholder line, and
[`docs/src/SUMMARY.md`](docs/src/SUMMARY.md) already lists it. Write a chapter by replacing that line. `serve` shows
every chapter, placeholders included, at `http://127.0.0.1:3000/ryft/`. Add `--api` to include the API reference, and
`--publish --allow-dirty` to see the site as `main` would publish your working tree, which leaves out the placeholders
and the chapters that [`docs/publication.toml`](docs/publication.toml) withholds.

### What a Pull Request Gets

The workflow [`docs.yaml`](.github/workflows/docs.yaml) runs the four commands above on GitHub-hosted runners with
read-only permissions. It builds the site with `build --publish`, so a link from your chapter to a chapter that is not
published yet fails there and is named in the log. The run offers the artifact `guide-preview` for seven days. It holds
the guide without the pages of the API reference. Unpack it, run `python3 -m http.server` in the unpacked directory
and open `http://localhost:8000/ryft/`.

### What `main` Publishes

Nothing, until the owner turns deployment on. Once it is on, a push to `main` whose checks all pass also runs the
recipes of the guide from the public repository (`check install`), attaches the complete API reference of the commit
to the `documentation` prerelease, deploys the checked site to <https://platanios.ai/ryft/> and then reads
the public site back. The site names the commit that it documents on its entry page. A run whose commit is no longer
the head of `main` when its deploy job starts fails there instead of replacing a newer site.

To turn deployment on, the owner does two things in the repository settings.

1. Under "Pages", set the source of "Build and deployment" to "GitHub Actions". GitHub then creates the `github-pages`
   environment. Check that it accepts deployments from `main`.
2. Under "Secrets and variables", "Actions", "Variables", add the repository variable `DOCS_DEPLOY` with the value
   `true`. Any other value, or deleting the variable, turns deployment off again.

### Rolling Back

A failed check or build ends the run before the deploy job, so the last good site stays live. To return to an earlier
site, open the last good run of "Check and Publish Documentation" on `main` and run its "Deploy the Site" job again. It
publishes the site that the run built, although `main` has moved on, and it warns about that. This works for 30 days
after the run, which is how long the run keeps its site. The complete API reference of every published commit stays
attached to the `documentation` prerelease.

## Conventions

[`AGENTS.md`](AGENTS.md) is the authoritative source for code style, documentation style, error
handling, ownership and lifetimes, FFI patterns, testing guidelines, and crate-specific conventions.
Please read it before opening a non-trivial PR.

## Licensing

`ryft` is dual-licensed under [Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this
repository, as defined in the Apache 2.0 license, will be dual-licensed as above without any
additional terms or conditions.
