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
`ryft`. CI runs `ryft-xla` on one runner and `ryft-mosaic` and `ryft-triton` together on another. Both jobs set
`CARGO_BUILD_JOBS=1` to limit peak memory and `RUST_TEST_THREADS=1` so long compilations do not block tests that have
time limits.

These two jobs and Facade run `cargo test --locked --tests`, `cargo test --locked --doc` and
`cargo check --locked --examples` with their package selections to avoid linking XLA into every example.
For XLA, add `--features ryft-xla-sys/triton` to match the native features enabled by `ryft-triton`. For Facade, add
`--features ryft/checkpoints,ryft/datasets,ryft/hugging-face,ryft/optimizers,ryft/sequences` to these three commands,
because `ryft` enables only `xla` by default. Check formatting with `cargo fmt --all -- --check`.

Jobs that use XLA need the published Linux x86_64 CPU archive for the commit in
[`MODULE.bazel`](crates/ryft-xla-sys/MODULE.bazel). If the archive is missing or fails verification, CI stops before a
source build. See [building and publishing native archives](crates/ryft-xla-sys/README.md#build-and-publish). Native
releases and [GPU probes](.github/workflows/gpu_probes.yaml) run only by manual dispatch and can use paid runners.

## Adding a Runnable Example

Group examples by topic under [`crates/ryft/examples/`](crates/ryft/examples/). Name the Cargo target `<topic>_<name>`
so related examples appear together in Cargo's list. For example, `kernels/rules.rs` becomes `kernels_rules` and
`kernels/paged_decode/main.rs` becomes `kernels_paged_decode`.

1. Use `<topic>/<name>.rs` for a single file or `<topic>/<name>/main.rs` for a multi-file example. Start with a
   brief `//!` comment explaining what the example does and how to run it. Import Ryft APIs through `ryft` where the
   facade exposes them and use the development dependencies of the `ryft` package (`serde_json` and `tempfile`) for the
   rest. [Explain the key concepts in the code](.agents/documentation-guidelines.md).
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
     cargo doc -p ryft --no-deps --examples --features cutile,datasets,hugging-face,mosaic,optimizers,zstd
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

### External Links

The workflow [`links.yaml`](.github/workflows/links.yaml) requests every external link of the guide, the READMEs and
the other Markdown files for readers once a week, and it fails when one of them is broken. It does not run on pull
requests, because other sites change independently of this repository. It leaves out the links in rustdoc comments.
Run the same check from the workspace root:

```sh
bash .github/scripts/check_external_links.sh
```

Name files after the command to check only those. A link to a file that only your branch has fails until the branch is
on `main`.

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

## Releases and Versions

A reader must always be able to tell which code a command from the guide installs. The site therefore carries two kinds
of guide, and nothing is released yet, so today it carries only the first.

- **The development guide** at <https://platanios.ai/ryft/> follows `main`. Its entry page and `revision.json` name the
  commit that it documents, its dependency entries pin that commit of the repository with `git` and `rev`, and its API
  links lead to the API reference on the same site.
- **A released guide** at `/ryft/v<version>/` documents one release. Its entry page names the version, the tag and the
  commit, its dependency entries name the released package versions on crates.io, its API links lead to the docs.rs
  pages of exactly those versions, and its API index offers the complete reference archive of the release. It is built
  once from its tag and never changes afterwards.

When the site retains a released guide, a version list in the menu bar of every page leads to the same chapter in
another version, or to `versions.html` when that version does not have the chapter. The entry page of the development
guide links to `versions.html` for readers without JavaScript. [`docs/versions.toml`](docs/versions.toml) decides which
released guides the site retains.

### Cutting a Release

The release tag is `v<version>`, where `<version>` is the version of the `ryft` package. `ryft-docs build --release`
refuses any other tag. The workflow [Release](.github/workflows/release.yaml) checks, builds and publishes a release.
It never creates a tag, a branch or a commit. The owner makes the release commit and every tag.

Each package has its own version. A package that has never been published starts at `0.0.1`. A release raises the
patch version of each package that crates.io already has, and the requirements between the packages in
[`Cargo.toml`](Cargo.toml) name those versions. The released guide names each package with its own version, so its
label and tag follow the `ryft` package while a docs.rs link to another package can carry a different number.

Every other released package gets a tag of its own, `<package>-v<version>` (e.g., `ryft-core-v0.0.4`), which is the
name that `cargo release` gives by default. Every package declares the same minimum Rust version, `rust-version` in
the root [`Cargo.toml`](Cargo.toml), which is the minor version of the pinned toolchain in
[`rust-toolchain.toml`](rust-toolchain.toml). No older toolchain is tested, so raise it together with that file.

The packages are published with crates.io Trusted Publishing. crates.io exchanges the identity of the publishing run
for a token that lasts for one job, so the repository stores no credential. `preflight` reports which packages
crates.io does not have at all, and the publishing job picks its credentials from that:

- **Every package of the release exists on crates.io.** The job publishes with Trusted Publishing and reads no secret.
- **The release adds a package.** Trusted Publishing cannot create a package, so the job publishes every package of
  that run with the `CARGO_REGISTRY_TOKEN` secret instead, and fails before publishing anything when the secret is
  missing.

**One-time setup** (repository settings, done by the owner):

- Create the environment `crates-io` under Settings, Environments, with the owner as a required reviewer and a
  deployment rule that admits only tags matching `v*`.
- For each published package, open its Settings on crates.io, then Trusted Publishing, and add a GitHub publisher with
  the repository owner and name, the workflow filename `release.yaml` and the environment `crates-io`. A package
  without that entry cannot be published by a release that uses Trusted Publishing.

**Before a release that adds a package:**

- Create a crates.io API token with the `publish-new` and `publish-update` scopes, limited to the crate patterns
  `ryft` and `ryft-*`, with a short expiry.
- Add the token to the `crates-io` environment as the secret `CARGO_REGISTRY_TOKEN`, not as a repository secret. Only
  the publishing step of `publish-crates` reads it.
- Give the package its entry in [`docs/api.toml`](docs/api.toml), its docs.rs metadata and its `CHANGELOG.md` like
  the other packages. The release workflow reads the packages from `cargo metadata` and lists none by name.
- After the release, add the Trusted Publishing entry to the new package, revoke the token and delete the secret.

**Irreversible steps.** A version published to crates.io can never be changed, deleted or published again, only
yanked (see [Yanking a Release](#yanking-a-release)). A pushed tag that a published version or release names must never
move. The assets of a `v<version>` release must never be replaced, and the workflow never replaces them. Everything
before the approval of the `crates-io` environment can be repeated freely.

1. Prepare the release commit on `main` with the package versions of the release. Chapter text that differs between
   the guides goes into `<!-- edition: development -->` and `<!-- edition: release -->` blocks, which
   [`crates/ryft-docs/README.md`](crates/ryft-docs/README.md#build-a-release-book) describes. The commit must contain
   the release workflow that will publish it, because a publishing run uses the workflow of the tag. Check the
   [external links](#external-links) with `gh workflow run links.yaml --ref main`, and fix what it reports first.
2. Run a dry run from `main`, with `publish` left off:

   ```sh
   gh workflow run release.yaml --ref main -f tag=v<version>
   ```

   Its `preflight` job checks that the commit is on `main` and passed both pull request workflows, that the tag names
   the version of `ryft`, that the requirements between the packages agree, which versions crates.io already has, that
   each package to publish has its tag at the released commit and that the native archives download without a token.
   Its `stage` job packages every crate, documents each one alone as docs.rs would, compares the versions that crates.io
   already has byte for byte, builds the release guide, runs the guide's `host` recipes against a staged registry and
   uploads `staged-release-<tag>` with the digests in its outputs. Before the tag exists, the run checks the head of
   `main` and builds the guide as a preview. The same checks run locally with `check api --docs-rs --release-preview`,
   `build --release-preview --docs-rs-dir <work>/api/docs-rs/doc` and
   `check install host --registry <work>/api/docs-rs/registry`.
3. Tag the release commit and push the tags: `v<version>` for `ryft`, and `<package>-v<version>` for every other
   package whose version crates.io does not have yet, all at the same commit. Repeat the dry run once the tags exist,
   which then checks the tagged commit as the release.
4. Start the publishing run from the tag itself. The `crates-io` environment admits only runs started from a `v*` tag,
   and `preflight` rejects a publishing run that started from any other ref or for a tag that does not exist:

   ```sh
   gh workflow run release.yaml --ref v<version> -f tag=v<version> -f publish=true
   ```

   After `preflight` and `stage` pass again, `publish-crates` waits for the owner's approval of the environment. It
   checks out the tag, checks the package tags again, packages the versions that crates.io does not have and requires
   each archive to match the one that `stage` checked, and then publishes them with `cargo publish --no-verify` in
   dependency order, with Trusted Publishing or with the token as described above. A re-run publishes only the
   versions that are still missing and keeps the credentials of the first attempt. crates.io allows only a few new
   crates in a short time, so the job waits and retries when it answers 429. `release-assets` then creates the
   `v<version>` release, attaches `ryft-guide-v<version>.tar.gz` and `ryft-api-reference-v<version>.tar.gz` with their
   `.sha256` files, and downloads them again without a token to compare their digests.
5. Wait for `verify-registry`. It waits until the sparse index of crates.io serves every released version, runs the
   guide's `host` recipes in fresh projects that resolve the released versions from crates.io, and waits up to three
   hours for docs.rs to build every released version. When docs.rs takes longer or the job fails for another reason
   after the crates are out, check the release again later without publishing anything, from any ref:

   ```sh
   gh workflow run release.yaml --ref main -f tag=v<version> -f verify-only=true
   ```

6. Once `verify-registry` passes, its job summary shows the `docs/versions.toml` entry of the release. Open a pull
   request that adds it to the top of `docs/versions.toml`. [`docs.yaml`](.github/workflows/docs.yaml) downloads the
   bundle from the release, and the build fails when its digest differs or when it was built as a preview. Once the
   pull request is on `main`, the next deployment carries the released guide. A released guide is deployed only after
   docs.rs has built its packages, because its API links lead there.

### What Must Never Happen

- **Publishing from a laptop.** Crates and release assets come only from the release workflow, and only the owner
  creates and pushes release tags. [`release.toml`](release.toml) sets `publish = false` and `push = false`, so a local
  `cargo release` neither publishes nor pushes.
- **Moving or deleting a release tag.** Each published version names the commit of its tag, and a publishing run
  checks the tags before it publishes anything.
- **Deleting a `ryft-xla-sys-<XLA commit>-<build>` release or its assets.** Every published version of `ryft-xla-sys`
  downloads its native archives from the release of its native build. The first build for a commit can lack the number.
  Without the archives, each build from crates.io falls back to building XLA from source.
- **Deleting or replacing the assets of a `v<version>` release.** Every deployment downloads the retained guides from
  them, and `docs/versions.toml` pins their digests. Readers of a retired guide and of the complete reference also
  download them from there.
- **Pairing new guide text with an older revision.** A released guide is built from its own tag only. Do not rebuild it
  from later chapters or edit a bundle by hand. A correction reaches readers in the development guide and in the next
  release.
- **Linking a released guide to docs.rs `latest`.** `latest` follows the newest release, not the one that the guide
  documents. The release build rejects a docs.rs link to a Ryft package that does not name the released version.

### Retaining Released Guides

The site budget `budget-bytes` in [`docs/api.toml`](docs/api.toml) covers the development guide, its API reference and
every retained released guide together. No other limit applies to how many released guides the site keeps. A released
guide takes about 13 MB on the site. When the site no longer fits, the build fails and names the oldest retained
version. Retire that version by removing its entry from `docs/versions.toml`. The guide stays downloadable as
`ryft-guide-v<version>.tar.gz` from its release, with a `manifest.json` that names its version, commit and package
versions, and the complete reference stays on that release too.

### Yanking a Release

A published version cannot be changed or reused. `cargo yank` stops new lockfiles from selecting it, while existing
lockfiles keep it, and crates.io and docs.rs keep its files and pages. Yanking changes neither the released guide nor
the release assets. To stop offering the guide of a yanked version, remove its entry from `docs/versions.toml`.

### Rolling Back With Versions

Each run of `docs.yaml` uploads the whole site, released guides included, so running the deploy job of an earlier run
again restores the guides that it carried as well, within the 30 days described under
[Rolling Back](#rolling-back). Otherwise revert the change on `main`, such as a chapter or an entry of
`docs/versions.toml`, and let the next run deploy. That rebuild repeats the earlier site, because each released guide
comes from a release asset with a pinned digest. A rollback of the site never changes what crates.io serves.

## Conventions

[`AGENTS.md`](AGENTS.md) is the authoritative source for code style, documentation style, error
handling, ownership and lifetimes, FFI patterns, testing guidelines, and crate-specific conventions.
Please read it before opening a non-trivial PR.

## Licensing

`ryft` is dual-licensed under [Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this
repository, as defined in the Apache 2.0 license, will be dual-licensed as above without any
additional terms or conditions.
