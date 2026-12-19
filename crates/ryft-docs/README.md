**Ryft Docs**

---

<p align="center">
  Checks, Builds, and Previews the Ryft Guide
</p>

---

`ryft-docs` builds the guide under `docs/` and checks that every program it shows is the program that was tested. It
also checks the Rust blocks of the package READMEs that `docs/examples/cases.toml` registers. Use it before changing a
chapter, an example or a registered README, and to preview the book under the `/ryft/` prefix it is deployed at.

Run every command from the repository root as `cargo run --locked -p ryft-docs -- <command>`. The tool depends on no
Ryft crate and no native library, so building it takes a few seconds. It always checks the checkout it was built from.

| Command | What it does |
|---|---|
| `check host` | Validates the inventory and runs the examples that need no native code. |
| `check xla-cpu` | Runs the examples that enable `xla` on the CPU. |
| `check api` | Builds and checks the API reference. It is not implemented yet and fails. |
| `build` | Builds the book and checks what it delivers. |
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

`cargo run --locked -p ryft-docs -- tools` confirms the versions. Set `RYFT_DOCS_TOOLS` or pass `--tools` to use
another install root.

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

This validates `docs/examples/cases.toml`, every region marker and every include fragment in the chapters. It checks
that a case claims every Rust block of every README listed under `[[readmes]]`, and that every static README copy
equals its assembled program. It then assembles each `host` case into a fresh Cargo project with an empty
`[workspace]` and only the advertised dependencies, pointed at this checkout by path. For each case it checks the
formatting, resolves a lockfile, confirms with `cargo tree` that the native XLA stack is absent, builds with
`--locked`, runs the program and compares its output with the expected text. Finally it runs the `host` doctest
profiles. A pass means a reader who copies the program and the dependency entries gets the result the chapter shows.
It needs no GPU and downloads nothing beyond crates.

Pass `--case <id>` to check one case, and repeat it for several. Selecting a case skips the doctests. Each Cargo
command has a 600-second limit, which `--timeout` changes. The tool prints how many cases are pending. Pass
`--reject-pending` to fail on them, as a release check does.

## Check the XLA Examples on the CPU

```sh
cargo run --locked -p ryft-docs -- check xla-cpu
```

This runs the cases and doctest profiles of the `xla-cpu` group, which enable the `xla` feature. The first build
downloads the native archive of about 160 MB into the user cache unless it is already there, then compiles and links
for about a minute and a half. Any value of `DOCS_RS`, including `0`, selects the documentation mode of the native
build script, so the tool removes the variable from the environment of the builds it starts.

## Check the Book

```sh
cargo run --locked -p ryft-docs -- build
```

This stages a copy of `docs/`, generates the dependency entries pinned to the revision of `HEAD`, builds the book into
a clean destination and reads the HTML back. It fails if a chapter's complete program, dependency entries or expected
output differ from the case that was tested, if a Rust block matches no checked program, if a page that offers both
backends lacks its tab group, or if a local link, a fragment or a repository `blob`, `tree` or `edit` link does not
resolve. mdBook itself renders a missing region as an empty block and still succeeds, so run this check and not
`mdbook build` alone. Any mdBook warning other than the known mdbook-katex version notice fails the build.

Add `--api` to build rustdoc for the host-only crates under `api/`, which lets the check resolve the API links. That
step takes under a minute from a cold target directory and adds about 600 MB to the site. Without it the API links
are listed as unverified.

`--report <file>` writes the timings, peak memory and site size of `build`, `check host` or `check xla-cpu` as JSON.

## Preview the Site

```sh
cargo run --locked -p ryft-docs -- serve --api
```

This runs `build` and then serves the site at `http://127.0.0.1:3000/ryft/`, the same prefix as the deployed site,
including its 404 page. `--port` changes the port and `--no-build` serves the last build again. Plain `mdbook serve
docs` does not work, because the dependency entries are generated and it serves from `/`.

## Add or Change an Example

1. Put the source under `docs/examples/<example>/` and mark each part with `// ANCHOR: name` and
   `// ANCHOR_END: name`. A program is assembled from regions, so shared code such as a model lives in one file.
   Format it to 80 columns with the command below, and wrap comments and long string literals by hand, because
   rustfmt leaves those alone. Open each step of a program with a short comment that says what the step does,
   separate steps with a blank line and leave one before the final `Ok(())`.
2. Add a case to `docs/examples/cases.toml`, as [Describe a Case](#describe-a-case) explains.
3. In the chapter, show the dependency entries with `{{#include ../../generated/<case id>.toml}}` and the program
   with one `{{#include}}` per region, in the order the case lists them, separated by blank lines. Adjacent
   `imports` regions take no blank line between them.
4. Run `check host` or `check xla-cpu` for the case, then `build`.

Every region must be used by a case or a chapter, and every Rust block in a chapter must come from a checked program.
Use a `text` block for a diagram or a transcript.

The book's column shows 86 columns of code, so guide programs use the workspace rustfmt settings at a width of 80.

```sh
rustfmt --edition 2024 --config-path rustfmt.toml --config max_width=80,chain_width=80 docs/examples/<example>/*.rs
```

The `check host` and `check xla-cpu` commands fail a guide program that is formatted differently or has a line past
80 columns. A program that lives in a README follows the workspace settings at 120 columns instead. The `build`
command fails any other code block with a line past 86 columns. Program output is exempt and is reported.

## Describe a Case

Each `[[cases]]` record is one executable variant. These keys describe where its program comes from and how it is
shown.

- `id`: a unique name. It also names the consumer package and the generated dependency entries.
- `sources`: regions under `docs/examples`, written as `path:region` and concatenated in order with a blank line
  between them. Adjacent regions named `imports` are joined without one, so that they form one import group.
- `markdown`: instead of `sources`, one fenced `rust` block of a Markdown file, as in
  `markdown = { path = "crates/ryft-kernels/README.md", heading = "Example", index = 1 }`. The `index` counts the
  Rust blocks under that heading from 1, including those of its subsections. A missing heading, a heading that occurs
  twice or a missing block fails.
- `dependencies`: the name of a `[dependency-sets.<name>]` table. The guide displays the same entries with a pinned
  revision.
- `group`: `host` for cases that must not pull in the native XLA stack, or `xla-cpu`.
- `backend`, `owner`: the backend the case uses and the package (or `guide`) that owns it. Both are optional.
- `expected-output`: text that a `run` case must print exactly, also shown in the chapter.
- `shown-in`: chapters under `docs/src` that must show the complete program and its dependency entries.
- `excerpted-in`: chapters that show only the last source region as an excerpt, along with the expected output.
- `copies`: static README copies of the assembled program, each written like `markdown`. `check host` compares them
  with the assembled text, allowing different line endings and a final newline. `sync` rewrites the copies that
  differ and leaves the rest of each README as it is.
- `example`: the `[[example]]` target of `ryft` that this case covers.

Something must show every case: a chapter, a README through `markdown` or `copies`, an example target, or an
`expected-failure` case that names it in `passes-with`. The `check` key says what the check establishes.

| `check` | Extra keys | What passes |
|---|---|---|
| `run` | | The program ran, completed and passed its assertions, and printed its expected output. |
| `check-only` | | The exact program type-checked in the advertised configuration. |
| `expected-failure` | `expected-error`, `passes-with` | The program failed, and every compiler error, or the program's error output if it compiled, contains `expected-error`. `passes-with` names a valid neighboring `run` or `check-only` case. |
| `environment-required` | `environment`, optionally `type-check = false` | The program type-checked. It is reported as untested with the `environment` it needs, never as passed. |
| `excerpt` | `of` | The text occurs as whole lines in the assembled program of the case `of`. |
| `pending` | `reason` | Nothing yet. The case is counted, and `--reject-pending` fails on it. |

An `expected-failure` case fails its check when an unrelated error, such as a missing import, appears beside the
expected one. An `excerpt` or `pending` case needs no `dependencies` or `group`.

The inventory takes three other tables. A `[[readmes]]` entry such as `path = "crates/ryft-kernels/README.md"`
requires that exactly one case claims each fenced `rust` block of that README, through `markdown` or `copies`. A
`[[doctests]]` entry with `package`, `features`, optionally `default-features = false`, and `group` makes that group's
check run `cargo test --doc` for the package in its own target directory. A top-level
`require-example-targets = true` requires a case with `example = "<target>"` for every `[[example]]` target of
`ryft`, as `cargo metadata` lists them.

## Planned Chapters

`SUMMARY.md` lists every chapter of the plan's guide map, so the sidebar shows the whole structure. A chapter that is
not written yet holds its title and the line `TODO(eaplatanios): Write this.` and nothing else. Replace that line when
you write the chapter. The `build` command reports how many placeholders remain. Pass `--reject-placeholders` when
building a site to publish, and remove the unwritten chapters from `SUMMARY.md` for that build.

## Offer Both Backends

Write one section per backend under the headings `Reference` and `XLA`, and wrap the pair as follows. Leave a blank
line after the opening tag and before the closing one, so that the headings are read as Markdown.

```html
<div class="tabs" data-tabs-key="backend">

### Reference

...

### XLA

...

</div>
```

`theme/guide.js` turns the group into tabs with keyboard support. A reader's choice applies to every group with the
same key and is remembered across pages. A link to `#xla`, or to anything inside a panel, opens that panel. Without
JavaScript and in print the two sections simply follow each other, so write each one to stand on its own. Each
backend tab shows a short note on hover and on keyboard focus that says what the backend is and what to expect from
it. The notes live in `TAB_NOTES` in `theme/guide.js`, so every page shows the same text. The sidebar's list of the
page's headings leaves the tab headings out, because a tab is a choice on the page and not a part of the chapter
outline. The `build` command requires the group and both anchors on any page that shows both backends.

## Theme Files

`docs/theme` holds `guide.css` and `guide.js`, which set the tabs, the Rust highlighting that mdBook's bundled
highlighter leaves out and the sidebar logo, and the KaTeX stylesheet and fonts. The column keeps mdBook's width. The
logos stay in `assets/logos`. The build step copies the mark as the favicon and the logo for the entry page and the
sidebar.
