**Ryft Docs**

---

*Check, Build, and Preview the Ryft Guide*

---

`ryft-docs` builds the [guide](../../docs/src/index.md), checks the examples registered in
[`cases.toml`](../../docs/examples/cases.toml) and previews the site under its deployment prefix, `/ryft/`. Run an
example check to test the Rust program. Run a book build to check that readers see the same source, dependency entries
and expected output. The inventory also covers package README blocks and Cargo examples.

Run every command from the repository root as `cargo run --locked -p ryft-docs -- <command>`. The tool depends on no
Ryft crate and no native library, so building it takes a few seconds. It always checks the checkout it was built from.

| Command | What it does |
|---|---|
| `check host` | Validates the inventory and runs the examples that need no native code. |
| `check xla-cpu` | Runs the examples that enable `xla` on the CPU. |
| `check api` | Builds and checks both API references, archives the full one and checks the package archives. |
| `check install <group>` | Runs the guide's recipes of `host` or `xla-cpu` with the displayed dependency entries. |
| `build` | Builds the book and checks what it delivers. `--publish` and `--release` select the site to deploy. |
| `serve` | Builds the book and previews it under `/ryft/`. |
| `sync` | Rewrites the static README copies from the assembled programs. |
| `assemble` | Writes the consumer projects without building them, for local iteration. |
| `tools` | Prints the install command of the pinned mdBook tools and checks their versions. |

`sync` is the only command that changes tracked files. Every other command only reads the repository.

## Install the Pinned Tools

The tool pins mdBook 0.5.4 and mdbook-katex 0.10.0 and refuses other versions. Install them into `docs/target/tools`,
which Git already ignores. This leaves any `mdbook` in `~/.cargo/bin` untouched.

```sh
cargo install --locked --root docs/target/tools mdbook@0.5.4 mdbook-katex@0.10.0
```

`cargo run --locked -p ryft-docs -- tools` confirms the versions. Set `RYFT_DOCS_TOOLS` or pass `--tools` to use another
install root.

## Choose a Work Directory

Staged sources, consumer projects, their Cargo target directories and the built site go to a work directory outside
the repository, so that no build shares the workspace `target`. The default is `ryft-docs` under the system temporary
directory. Set `RYFT_DOCS_WORK_DIR` or pass `--work-dir` to choose another. The tool rejects a path inside the
repository before it creates anything. The host target directory grows to about 4 GB and the XLA one to about 11 GB.
Delete the work directory when you are done.

## Check the Examples Without Native Code

```sh
cargo run --locked -p ryft-docs -- check host
```

The inventory checks cover region markers, includes, ownership of README blocks and agreement between static copies and
their sources. For each selected consumer, the tool assembles a fresh Cargo project with an empty `[workspace]` and only
the advertised dependencies. Workspace dependencies point to this checkout by path. Use
[`check install`](#check-the-install-path) to test the displayed Git entries.

The tool checks formatting, resolves a lockfile and uses `cargo tree` to check that a host project avoids the native XLA
stack. It builds with `--locked`. A `run` case must finish successfully and match any registered output. The [case
description](#describe-a-case) covers type checks, expected failures and excerpts. Registered Cargo examples build in
the workspace with the target's required features. The group ends with its package doctests.

CI runs three parts of each group in parallel. To reproduce one job, add `--partition base` for consumer
projects with the `reference` or `xla` dependency set, `--partition extended` for the other consumer projects or
`--partition workspace` for Cargo examples and package doctests. The [install check](#check-the-install-path) accepts
`base` and `extended`. Omit `--partition` to run the whole group or to select cases by name.

To check an individual program, pass `--case <id>`. Repeat the option to check several. All requested cases must belong
to the selected group. Explicit selection skips doctests. The summary and JSON report count selected cases, runs, type
checks, expected failures and skips separately from doctests. Add `--reject-pending` to fail on any pending inventory
entry, including one outside the selected group.

Each external command has a 600-second limit, adjustable with `--timeout`. The deadline includes collecting output and
applies separately to setup commands such as `cargo metadata`, formatting checks and the build itself. On timeout the
tool stops the Unix process group or Windows job and allows a short wait to reap the child. On Unix, Ctrl-C also stops
the active group. A descendant that leaves the group can outlive the check.

### Check Examples With Extra Requirements

An `environment-required` case normally gets a type check. With `type-check = false` the tool skips the build entirely.
Both outcomes are reported as untested at runtime. To run a program on a machine with its listed prerequisites, name the
case explicitly. For example, on a Linux host with the CUDA 13 PJRT plugin and a supported NVIDIA GPU, run

```sh
cargo run --locked -p ryft-docs -- check xla-cpu --case memory-cuda --run-environment-required
```

The tool prints standard output and standard error separately and checks the exit status. Look on standard error for
timings such as the submission and completion times of `kernels-bundle`. A library still gets only a type check. Cases
marked `manual = true` need additional setup and reject this option. For example,
[the cuTile restore program](../../docs/src/kernels/cuda.md#loading-and-running-a-precompiled-kernel) reads two files
from the compilation step. Run it in the same directory as that step. The tool creates a fresh directory per consumer.

Five Cargo examples also require a manual launch. Use the commands in their source files.

- [Hugging Face import](../ryft/examples/checkpoints/hugging_face.rs) takes a Safetensors file and an empty or missing
  run directory. A new directory keeps retention from deleting previous checkpoints.
- [Multi-tier checkpointing](../ryft/examples/checkpoints/multi_tier.rs) uses `experiment-7` under `/mnt/node-a`,
  `/mnt/node-b` and `/mnt/durable`. Start with fresh directories on all three mounts. Retention can delete older saves.
  [The recovery example](../ryft/examples/checkpoints/recovery.rs) simulates the mounts in temporary directories.
- [Inkling 2 import](../ryft/examples/models/inkling_2_import.rs) takes the release directory containing the index,
  configuration files and all indexed shards.
- [cuTile](../ryft/examples/kernels/cutile.rs) and the [tile size search](../ryft/examples/kernels/tile_sizes.rs) need
  `--features cutile,cuda-13` to run on the GPU. Set `RYFT_CUTILE_TILEIRAS` to the path of `tileiras` from CUDA 13.3 or
  newer.

## Check the XLA Examples on the CPU

```sh
cargo run --locked -p ryft-docs -- check xla-cpu
```

This runs the cases and doctest profiles of the `xla-cpu` group, which enable the `xla` feature. The first build
downloads the native archive of about 160 MB into the user cache unless it is already there, then compiles and links for
about a minute and a half. Any value of `DOCS_RS`, including `0`, selects the documentation mode of the native build
script, so the tool removes the variable from the environment of the builds it starts.

## Check the Book

```sh
cargo run --locked -p ryft-docs -- build
```

This stages a copy of `docs/`, generates the dependency entries pinned to the revision of `HEAD`, builds the book into a
clean destination and reads the HTML back. It compares each `shown-in` program and its dependency entries with the
inventory. For `excerpted-in` it checks the excerpt. It also compares the registered output and checks that other Rust
blocks occur in non-pending programs. This checks the delivered text even for programs that need another platform. The
build does not run those programs or apply edits described in prose.

The build rejects a missing backend tab group, unresolved local links and fragments, and repository `blob`, `tree` or
`edit` links that name missing paths. mdBook alone can render a missing region as an empty block and still succeed. Any
mdBook warning other than the known mdbook-katex version notice fails the build.

The build also checks the rendered site as a whole. No page may give one `id` to two elements, because a link reaches
only the first of them. The `404.html` page must carry a `base` of `/ryft/`, since Pages serves it at any depth. The
search index must list every chapter of the book. The staged entry page ends with a line that names the commit of
`HEAD` and says so when the working tree differed from it, and `revision.json` at the root of the site states the same
for programs, with the path that the book is deployed at as `site_root`. `chapters.json` beside it lists the page of
each chapter. The build fails if the rendered entry page does not link to that commit.

Add `--api` to put the Pages API reference under `api/`, which lets the check resolve the guide's API links against the
pages that are published. The build takes the Pages artifact that `check api` left in the same work directory when its
manifest records no problem and the commit, toolchain, target, packages and features that the sources have now, and
when the uncommitted changes outside the guide's own files are the ones it was built with. Otherwise it builds and
checks the artifact as `check api` does, says why, and fails if the artifact has a problem. A change to a chapter, an
example or the theme therefore keeps the artifact, and a change to a crate or to `docs/api.toml` rebuilds it, which
takes about a minute. The build writes `api/index.html`, the entry page of the reference, which lists each crate with
its enabled features, names the commit, and explains with the `reason` of `docs/api.toml` why a package has no pages.
The whole site must then stay within `budget-bytes` of `docs/api.toml`. The reference adds about 800 MB to the site.
Without `--api` the API links are listed as unverified.

`--report <path>` writes measurements as JSON. The book report includes site size. The example and installation reports
include `counts` for the selected cases and `commands` with timings and peak memory samples.

## Check the API Reference

```sh
cargo run --locked -p ryft-docs -- check api
```

The API reference is built from the reviewed feature profile in `docs/api.toml`. The profile lists every public library,
which is each publishable package with a library or procedural macro target except this tool, with the features added to
its defaults and the pages that only those features produce. It also holds the size budget, the denied rustdoc lints,
the known warnings and the known broken links. The check first compares the profile with `cargo metadata`. It fails if a
public library is missing from the profile or a listed package is no longer one, if a listed feature does not exist, or
if a profile package would enable `generate-bindings` or `bindgen`, directly or through a workspace dependency.

The check also fails unless each listed package's manifest names `https://docs.rs/<package>` as its `documentation` and
the guide as its `homepage`, and its `package.metadata.docs.rs` lists exactly the profile's features, sets neither
`all-features` nor `no-default-features` and passes `--cfg docsrs` to rustdoc. That flag turns on the
`#![cfg_attr(docsrs, feature(doc_cfg))]` of each documented crate, which labels feature-gated items with the features
that they need. It needs a nightly rustdoc, so the builds of this check, which use the pinned stable toolchain, never
pass it.

It then builds two artifacts, each with one `cargo doc --locked --lib --no-deps` invocation that names every package
with `-p` and every feature with its package, so that rustdoc writes one search and implementor index. The Pages
artifact documents the packages marked `pages = true` and leaves out the standalone `ryft-mlir` target, whose features
still reach the other crates. The complete artifact documents every public library and is offered as a download. Both
builds set `DOCS_RS=1`, which selects the documentation mode of the native build script, so nothing is downloaded,
linked or built with Bazel. They use the pinned toolchain and their own target directories under `api/` in the work
directory. Cargo's build cache stays there between runs, and the documentation output is removed before every build. A
build takes about a minute from a cold target directory and under half a minute after that. Its target directory grows
to about 3 GB, and the complete documentation alone is about 1.5 GB.

Rustdoc links to the items of another crate only if the documentation of that crate has started when it renders.
Otherwise it writes the item path as the link target. Cargo documents every crate as soon as its dependencies have been
checked, so when they are already compiled the links between the documented crates would depend on timing. The tool
therefore names itself as Cargo's rustdoc, and before running rustdoc for a crate it waits until the documentation of
each documented dependency has started. If a dependency has not started within two minutes in total, the wrapper fails
and names the crate and the dependency that it waited for. A waiting wrapper holds one of Cargo's job slots, so the tool
runs Cargo with at least one job per documented crate.

Rustdoc also copies the methods of the blanket `Itertools` implementation onto the facade's iterator pages. With
`--no-deps`, the trait page is absent. The tool links method references in those descriptions to the matching method
on the same page when it belongs to that implementation. The page of every type also contains the blanket
implementations of `tracing`, which the HTTP client of `ryft-core` depends on. The tool links their
references to docs.rs. Unresolved references still go through the broken link check.

Each artifact must document exactly the expected crates, list them in its search index and contain the gated pages and
texts that the profile names. Any warning fails the check unless `known-warnings` lists it by package, file, lint and
message, and a listed warning that no longer appears fails as well, so the list only shrinks. The listed warnings come
from upstream comments in the generated `ryft-xla-sys` bindings, which are corrected through the generator and never by
hand. A link whose target is an item path, which rustdoc writes when it cannot locate the documentation of the item's
crate, fails the check unless `known-broken-links` lists it by `artifact`, `page` and `href` with a `reason`. A listed
link that no longer appears in its artifacts fails as well. A `manifest.json` beside each target directory records the
commit, a fingerprint of the uncommitted changes to the documented sources if there were any, the toolchain, the
target, the profile and resolved features of each package, the crates, the size, the warnings and the problems that
the checks found. `build --api` reads it to decide whether the artifact still documents the sources.

A complete artifact that passed is packaged for download under `api/archive` in the work directory. The archive is a
gzip-compressed tar file that the system `tar` writes, named `ryft-api-reference-<commit>.tar.gz`, or
`ryft-api-reference-<commit>-dirty.tar.gz` when the documented sources had uncommitted changes. It unpacks into one
directory of the same name, which holds the rustdoc output, an `index.html` like the entry page of the site, and the
`manifest.json`. Beside it, `<archive>.sha256` holds the SHA-256 digest and the file name in the form that
`sha256sum --check` and `shasum -a 256 -c` read. The tool computes the digest with whichever of the two programs the
system has. The check fails if the archive does not stay under 2 GiB, the most that GitHub accepts for one release
asset. The archive of a recent commit holds about 145 MB.

The size of an artifact is the sum of its file sizes. The Pages artifact and the book together must stay within the
budget of the profile, which leaves room under the 1 GB limit of GitHub Pages. The book is measured when a site that
`build` produced is in the same work directory, and is otherwise reported as not measured. A build that exceeds the
budget fails. To save space, the Pages build omits optional quotes around simple CSS class names on rustdoc links,
syntax highlighting spans and headings. The downloadable archive keeps rustdoc's quoting. Never delete a crate or
trim an index to fit.

Finally the check runs `cargo package --locked --no-verify` for every publishable package together, so that Cargo
resolves their unpublished workspace dependencies, and adds `--allow-dirty` when the working tree differs from `HEAD`.
Each archive must hold its normalized `Cargo.toml`, a `README.md` that equals its source, which for the facade is the
root `README.md`, and `LICENSE-APACHE`, `LICENSE-MIT` and `NOTICE` files that equal the repository originals.

Add `--docs-rs` to also document each packaged library alone, as docs.rs builds it. The sibling packages at the
workspace versions are not on crates.io before a release, so the check stages a registry of its own as a Cargo directory
source under `api/docs-rs` in the work directory. `cargo vendor --locked` copies every locked third-party dependency
into it, fetching those that Cargo has not cached yet, and each package archive is unpacked beside them with its SHA-256
digest, which is the checksum that the lockfiles of the other archives record. Each library is then unpacked once more
and documented from there with `cargo doc --lib --no-deps --offline --locked`, the `nightly` toolchain, `DOCS_RS=1` and
the features and rustdoc arguments of its packaged `package.metadata.docs.rs`. The build must succeed and write the
crate's page, and each gated page of the package's profile entry must exist and carry the label that names its feature.
The output of each build is kept as `api/docs-rs/doc/<package>`, which
[`build --release --docs-rs-dir`](#build-a-release-book) resolves docs.rs links against, and the registry stays for
[`check install --registry`](#check-the-install-path). The builds take about three minutes from a cold target
directory. The registry holds about 600 MB and the shared target directory grows to about 1.3 GB. The builds use the
host target and the installed nightly toolchain, which can differ from the target and toolchain that docs.rs uses, so a
pass here does not prove a pass on docs.rs. The workflow does not pass `--docs-rs`, because it would need a nightly
toolchain.

Pass `--artifact pages` or `--artifact complete` to build one artifact, and `--skip-packages` to skip the package check,
which `--docs-rs` needs. With `--release` or `--release-preview`, the complete reference archive is named after the
release tag, `ryft-api-reference-v<version>.tar.gz`, which is the name that the entry page of a release book links to.
`--report <path>` writes the timings, peak memory, manifests, book size, package results and docs.rs results as JSON.

## Build the Site to Publish

```sh
cargo run --locked -p ryft-docs -- check api
cargo run --locked -p ryft-docs -- build --publish
```

`build --publish` produces the site that the workflow deploys from `main`. It implies `--api`, so running `check api`
first in the same work directory makes it publish exactly the pages that were checked. It differs from an ordinary
build in three ways.

- It leaves out every chapter that is still a placeholder and every chapter that `docs/publication.toml` withholds, by
  removing their lines from the staged copy of `SUMMARY.md`. A part that loses all of its chapters loses its title. The
  tracked `SUMMARY.md` is never changed. The pages, the sidebar and the search index of the site then hold only
  published chapters, and the build checks that.
- It fails when a published page links to a chapter that is left out, and names every such link with the reason that
  its target is left out. Write the target, remove the link, or withhold the linking chapter as well. It also fails when
  a published chapter is nested under one that is left out.
- It fails when the working tree differs from `HEAD`, including a file that Git neither tracks nor ignores, because the
  site names the commit that it documents. Pass `--allow-dirty` to preview the publication build of uncommitted work.
  The entry page then says that the tree had uncommitted changes. The workflow never passes it.

The entry page of the reference in a publication build also links to the complete reference archive of the same commit
and to its checksum, at the address where the workflow attaches them to the `documentation` prerelease. That link
works once the workflow has published the commit.

`docs/publication.toml` holds one `[[withheld]]` record per chapter that is written and must not be published yet, with
the `chapter` as `SUMMARY.md` lists it and a `reason`. Every build validates the file, so a record that names a missing
chapter, a placeholder or the entry page, or that gives no reason, fails at once.

## Build a Release Book

```sh
cargo run --locked -p ryft-docs -- check api --docs-rs --release
cargo run --locked -p ryft-docs -- build --release --docs-rs-dir <work>/api/docs-rs/doc
```

`build --release` builds the book of the release named by the facade's version. It requires `HEAD` to be exactly the
tag `v<version>` and the working tree to match it. `--release-preview` skips both checks, for local work and dry runs,
and the entry page then says that the tag may not exist yet. Neither combines with `--api` or `--publish`. The release
book differs from the development book in these ways.

- It publishes the chapters of a publication build, deployed at `/ryft/v<version>/`, with no link that edits a chapter
  on `main`. It is staged and built under `release/` in the work directory, so the development site stays in place.
- Its dependency entries name the workspace version of each Ryft package (`version = "<version>"`) instead of `git`
  and `rev`, and the build fails if any code block still pins Ryft to a Git revision.
- Each relative link to a crate page of the reference, `(../)*api/<crate>/<path>#<fragment>` with one `../` per
  directory level of the chapter, becomes `https://docs.rs/<package>/<version>/<crate>/<path>#<fragment>`. Cargo
  metadata maps the crate directory to its package. Any other link into `api/` fails, because `api/` of a release book
  holds only an entry page. That page lists the docs.rs page of every public library and links to the complete
  reference archive, `ryft-api-reference-v<version>.tar.gz`, among the assets of the release.
- Every docs.rs link to a Ryft package must name its released version. With `--docs-rs-dir`, each such link and its
  fragment must also resolve in the per-package output that `check api --docs-rs` keeps under `api/docs-rs/doc`.
- The entry page names the version, the tag and the commit, and `revision.json` adds `version` and `tag`.

The checked book is copied to `release/v<version>/` in the work directory, with its `chapters.json` and a
`manifest.json` that records the version, tag, commit, toolchain, the version of each package and the chapter pages.
The directory is packaged as `release/ryft-guide-v<version>.tar.gz`, which unpacks into `v<version>/`, with the
SHA-256 checksum file beside it.

A chapter can hold prose for one edition only between marker lines. The development book drops the release block, the
release book drops the development block, and both drop the markers. An unknown edition, a nested or unclosed block and
a misspelled marker fail the build.

```markdown
<!-- edition: development -->
The entries above name the Ryft repository and a full commit with `git` and `rev`.
<!-- /edition -->
<!-- edition: release -->
The entries above name the version of each Ryft crate that this book documents.
<!-- /edition -->
```

## Insert the Released Books

```sh
cargo run --locked -p ryft-docs -- build --publish --versions docs/versions.toml --bundles-dir <bundles>
```

Every deployment replaces the whole site, so the development site carries the released books again each time.
`docs/versions.toml` lists each retained version, newest first, with the SHA-256 digest of its
`ryft-guide-v<version>.tar.gz`. `--versions` reads that list and `--bundles-dir` names the directory that holds the
bundles, which the workflow downloads from the `v<version>` releases. Neither combines with `--release`. The build then
does the following after the checks of the development book and before the size check.

- It verifies each bundle against its digest and extracts it to `v<version>/`. The bundle may hold only files and
  directories under `v<version>/`, and its `manifest.json` must name that version. `--publish` rejects a bundle that
  was built with `--release-preview` or from a working tree with changes, and an ordinary build only reports it.
- It writes `versions.json` with `"schema": 1`, the development book (its path, commit and chapter pages) and each
  released book (its version, path, tag, commit, chapter pages, package versions and complete reference archive), and
  `versions.html`, which lists the same books for readers without JavaScript. Each row of `versions.html` has the
  anchor `development` or the tag.
- When the list retains a version, the entry page links to `versions.html`.
- The link check skips the inserted books, which their own builds checked, but resolves `versions.html` and every
  link into the books, and every path and chapter page that `versions.json` names must exist.
- With `--api` or `--publish`, the size check covers the whole site, and its failure names the oldest retained version,
  whose entry to remove.

With an empty list the build writes `versions.json` and `versions.html` and changes nothing else. `theme/guide.js`
reads `revision.json` of its own book and `versions.json` at the root of the development book, one level above a
released book. It adds a version list to the menu bar only when the manifest lists a released book. Each entry leads to
the open chapter when that version has it and to the version's row of `versions.html` otherwise.

To preview it locally, build a release book with `--release-preview`, write a scratch list with the digest from its
`.sha256` file and pass that list with `--bundles-dir <work>/release` to `serve --api`. Never commit an entry for a
preview.

## Check the Install Path

```sh
cargo run --locked -p ryft-docs -- check install host
cargo run --locked -p ryft-docs -- check install xla-cpu
```

`check host` and `check xla-cpu` point each consumer project at this checkout by path. `check install <group>` writes
the same projects with exactly the dependency entries that the guide displays, which name the public repository at the
commit of `HEAD`, and adds nothing that would override them. It covers every `run` case of the group that a published
chapter shows with its dependency entries. For each case it resolves a lockfile, runs `cargo run --locked` and compares
the output with the expected text, in the directory `install` and the target directory `target/install-<group>` of the
work directory. A pass means that a reader who pastes a recipe today gets the result that the chapter shows.

To install just one recipe, add `--case <id>`. Every requested case must belong to the group and qualify for
installation. The tool rejects the whole selection before installing anything if even one case fails these checks.

Cargo fetches the commit from GitHub, so the commit must be pushed, and the `xla-cpu` group also downloads the native
archive. The working tree must match `HEAD` unless `--allow-dirty` is given, because the programs come from the working
tree and the crates from the commit. The workflow runs both groups on `main` before it deploys.

```sh
cargo run --locked -p ryft-docs -- check install host --registry <work>/api/docs-rs/registry
```

With `--registry`, the projects get the dependency entries of the [release book](#build-a-release-book), which name the
workspace versions, and a `.cargo/config.toml` that replaces crates.io with the registry that `check api --docs-rs`
staged. The registry must hold every publishable package at its workspace version. `cargo tree` must then show each
Ryft package at that version and from the registry, not from a path or a Git repository. The builds use the target
directory `target/install-registry-<group>`. The registry holds the package archives of the working tree, so the state
of the tree is not checked. This is the check of a release before its packages are published.

```sh
cargo run --locked -p ryft-docs -- check install host --release
```

With `--release` and no `--registry`, the projects get the same entries and resolve them from crates.io itself, each
with a fresh lockfile, as a reader's new project would. `HEAD` must be the release tag with a clean working tree, and
`cargo tree` must show each Ryft package at its released version and from crates.io. The builds use the target
directory `target/install-crates-io-<group>`. This is the check of a published release, which the `verify-registry` job
of the release workflow runs. `--release-preview` skips the check of the tag, and with `--allow-dirty` the working tree
may differ from `HEAD`.

## Preview the Site

```sh
cargo run --locked -p ryft-docs -- serve --api
```

This runs `build` and then serves the site at `http://127.0.0.1:3000/ryft/`, the same prefix as the deployed site,
including its 404 page. `--port` changes the port and `--no-build` serves the last build again. Add
`--publish --allow-dirty` to preview the site as `main` would publish your working tree. Plain `mdbook serve docs` does
not work, because the dependency entries are generated and it serves from `/`.

## Add or Change an Example

1. Put the source under `docs/examples/<example>/` and mark each part with `// ANCHOR: name` and `// ANCHOR_END: name`.
   A program is assembled from regions, so shared code such as a model lives in one file. Format it to 80 columns with
   the command below, and wrap comments and long string literals by hand, because rustfmt leaves those alone. Open each
   step of a program with a short comment that says what the step does, separate steps with a blank line and leave one
   before the final `Ok(())`.
2. Add a case to `docs/examples/cases.toml`, as [Describe a Case](#describe-a-case) explains.
3. In the chapter, show the dependency entries with `{{#include ../../generated/<case id>.toml}}` and the program with
   one `{{#include}}` per region, in the order the case lists them, separated by blank lines. Adjacent `imports` regions
   take no blank line between them. A chapter may use only `{{#include path}}` and `{{#include path:region}}`. A line
   range or any other mdBook directive fails the check. To show a part of a program in a section, mark a region inside
   the function and include it on a line of its own. The staged book renders such a region from the first column,
   without the leading spaces that all of its lines share, and keeps the indentation inside it. A region that already
   starts at the first column is left to mdBook unchanged.
4. Run `check host` or `check xla-cpu` for the case, then `build`.

Every region must be used by a case or chapter. Use a `text` block for a diagram or transcript. For a small edit, name
the exact change, the expected result and how to get back to a passing program. When a follow-up example changes both
the imports and the body, include the complete variant from its registered regions with its own dependency entries. Use
a `<details>` block for a long variant. Mark it `shown-in` so the build checks the complete program.
[Debugging](../../docs/src/xla/debugging.md#inspecting-programs) shows this pattern.

The book's column shows 86 columns of code, so guide programs use the workspace rustfmt settings at a width of 80.

```sh
rustfmt --edition 2024 --config-path rustfmt.toml --config max_width=80,chain_width=80 docs/examples/<example>/*.rs
```

The `check host` and `check xla-cpu` commands fail a guide program that is formatted differently or has a line past 80
columns. A program that lives in a README follows the workspace settings at 120 columns instead. The `build` command
fails any other code block with a line past 86 columns. Program output is exempt and is reported.

## Describe a Case

Each `[[cases]]` record describes a program or excerpt, where readers see it and how to check it.

- `id`: a unique name. It also names the consumer package and the generated dependency entries. It starts with a
  lowercase ASCII letter, holds only lowercase ASCII letters, digits and `-`, and is not the name of a package in a
  dependency set.
- `sources`: regions under `docs/examples`, written as `path:region` and concatenated in order with a blank line between
  them. Adjacent regions named `imports` are joined without one, so that they form one import group.
- `markdown`: instead of `sources`, one fenced `rust` block of a Markdown file, as in
  `markdown = { path = "crates/ryft-kernels/README.md", heading = "Example", index = 1 }`. The `index` counts the Rust
  blocks under that heading from 1, including those of its subsections. A missing heading, a heading that occurs twice
  or a missing block fails.
- `dependencies`: the name of a `[dependency-sets.<name>]` table. The guide displays the same entries with a pinned
  revision. A workspace package takes `default-features` and `features`. A package from crates.io, such as `tempfile`,
  also takes a `version` requirement.
- `group`: `host` for cases that must not pull in the native XLA stack, or `xla-cpu`.
- `backend`, `owner`: the backend the case uses (`reference` or `xla`) and the package (or `guide`) that owns it. Both
  are optional.
- `expected-output`: a file under `docs/examples` that holds the text a `run` case must print exactly. The chapter shows
  the same file.
- `expected-output-text`: instead of `expected-output`, the exact output that a README states in its prose or in a
  `text` block, written inline.
- `library = true`: the program is a library without `main`, assembled as `src/lib.rs`. It applies to `check-only` and
  `environment-required` cases. The generated manifest allows the `dead_code` lint for a library, because the reader
  calls its private functions from their own code. Any other diagnostic in the program fails the case.
- `rustfmt-exemption`: why a README program differs from rustfmt at 120 columns. The check skips rustfmt for that case
  and fails once the program is formatted, so that the exemption does not outlive the defect. Line widths are still
  checked.
- `shown-in`: chapters that `docs/src/SUMMARY.md` lists and that must show the complete program and its dependency
  entries.
- `excerpted-in`: chapters that `docs/src/SUMMARY.md` lists and that show only an excerpt, along with the expected
  output. The excerpt is the last source region or, for a `markdown` or `example` case, the whole program.
- `copies`: static README copies of the assembled program, each written like `markdown`. `check host` compares them with
  the assembled text, allowing different line endings and a final newline. `sync` rewrites the copies that differ and
  leaves the rest of each README as it is.
- `example`: the `[[example]]` target of `ryft` that this case covers. Such a case takes no `sources` or `markdown` and
  checks the target itself. It takes a `group` and no `dependencies`, and its program for an excerpt is the file that
  the target's `path` names. The check runs `cargo check` (or `cargo run` for a `run` case) with
  `--locked -p ryft --no-default-features --example <target>` and the target's `required-features`, in a target
  directory under the work directory that the doctests of the same group share. A `host` target must have no native
  package in its graph, including its development dependencies.

A chapter, README or Cargo example must show the case. A supporting case can also supply the program for an `excerpt`
through `of`, or the working counterpart to an `expected-failure` through `passes-with`. The `check` key selects the
verification to perform.

| `check` | Extra keys | What passes |
|---|---|---|
| `run` | | The program exited successfully and matched any registered output. |
| `check-only` | | The exact program type-checked in the advertised configuration. |
| `expected-failure` | `expected-error`, `passes-with` | The program failed with `expected-error`. |
| `environment-required` | `environment`, optional `type-check` and `manual` | By default, the program type-checked. |
| `excerpt` | `of` | The excerpt matches the assembled program named by `of`. |
| `pending` | `reason` | Nothing yet. The case is counted, and `--reject-pending` fails on it. |

An `expected-failure` case passes when every compiler error, or the program's error output if it compiled, contains
`expected-error`, and `passes-with` must name a valid neighboring `run` or `check-only` case. The case fails its check
when an unrelated error, such as a missing import, appears beside the expected one. See [Check Examples With Extra
Requirements](#check-examples-with-extra-requirements) for `environment-required` cases.

An `excerpt` may omit indentation shared by all its lines in the complete program. It can start with the `use`
statements it needs even if the program groups those imports differently. The checker verifies each imported path. Since
rustfmt may wrap a statement differently inside a function, the checker also accepts a fragment whose tokens occur in
the program in the same order, whatever their layout. An `excerpt` or `pending` case needs no `dependencies` or `group`.
None of the extra keys that hold text may be empty.

The inventory takes three other tables. A `[[readmes]]` entry such as `path = "crates/ryft-kernels/README.md"` requires
that exactly one case claims each fenced `rust` block of that README, through `markdown` or `copies`. A `[[doctests]]`
entry with `package`, `features`, optionally `default-features = false`, and `group` makes that group's check run
`cargo test --doc` for the package in the target directory that the group's example targets share, apart from the
consumer projects. The `package` must be a workspace package. A top-level `require-example-targets = true` requires a
case with `example = "<target>"` for every `[[example]]` target of `ryft`, as `cargo metadata` lists them.

## Write Planned Chapters

`docs/src/SUMMARY.md` lists every planned chapter, so the sidebar of a preview shows the whole structure. A chapter that
is not written yet holds its title and the line `TODO(eaplatanios): Write this.` and nothing else. Replace that line
when you write the chapter. The `build` command reports how many placeholders remain.

A placeholder is never published. `build --publish` leaves it out of the site, as
[Build the Site to Publish](#build-the-site-to-publish) describes, so `SUMMARY.md` needs no edit before a deployment. A
link from a written chapter to a placeholder passes an ordinary build and fails the publication build, which names the
link. Pass `--reject-placeholders` to any build to fail while a placeholder remains, for a book that must be complete,
such as the book of a release.

## Offer Both Backends

Write one section per backend under the headings `Reference` and `XLA`, and wrap the pair as follows. Leave a blank line
after the opening tag and before the closing one, so that the headings are read as Markdown.

```html
<div class="tabs" data-tabs-key="backend">

### Reference

...

### XLA

...

</div>
```

`theme/guide.js` turns the group into tabs with keyboard support. A reader's choice applies to every group with the same
key and is remembered across pages. A link to `#xla`, or to anything inside a panel, opens that panel. Without
JavaScript and in print the two sections follow each other, so write each one to stand on its own. Each backend tab
shows a short note on hover and on keyboard focus that says what the backend is and what to expect from it. The notes
live in `TAB_NOTES` in `theme/guide.js`, so every page shows the same text. The sidebar's list of the page's headings
leaves the tab headings out, because a tab is a choice on the page and not a part of the chapter outline. The `build`
command requires the group and both anchors on any page that shows both backends.

## Change the Theme

`docs/theme/guide.css` and `docs/theme/guide.js` control the tabs, sidebar navigation, example controls, Rust
highlighting and the version list of the menu bar ([Insert the Released Books](#insert-the-released-books)). The
column keeps mdBook's width. The KaTeX stylesheet and fonts live in `docs/theme`. The logos stay in `assets/logos`. The
build step copies the mark as the favicon and the logo for the entry page and the sidebar.

Check a complete program and an excerpt in the preview. The toolbar labels Rust blocks with both a top-level `use` and a
`fn main(` line as `src/main.rs`. A replacement for just `main` is a Rust excerpt. On a narrow screen, check that **Wrap
lines** appears for wide blocks and that **Copy** still copies the original lines. Keep the controls outside the `code`
element because mdBook copies its text.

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
