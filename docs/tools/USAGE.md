# Checking and Previewing the Guide

`check.py` builds the guide under `docs/` and checks that every program it shows is the program that was tested. Use
it before changing a chapter or an example, and to preview the book under the `/ryft/` prefix it is deployed at. It
is the Stage 0 prototype of the `ryft-docs` tool in [`plan-documentation.md`](../../plan-documentation.md).

Run every command from the repository root. The script needs Python 3.11 or newer and uses only the standard library.

## Install the Pinned Tools

The script pins mdBook 0.5.4 and mdbook-katex 0.10.0 and refuses other versions. Install them into
`docs/target/tools`, which Git already ignores. This leaves any `mdbook` in `~/.cargo/bin` untouched.

```sh
cargo install --locked --root docs/target/tools mdbook@0.5.4 mdbook-katex@0.10.0
```

`python3 docs/tools/check.py tools` confirms the versions. Set `RYFT_DOCS_TOOLS` or pass `--tools` to use another
install root.

## Choose a Work Directory

Staged sources, consumer projects, their Cargo target directories and the built site go to a work directory outside
the repository, so that no build shares the workspace `target`. The default is `ryft-docs` under the system temporary
directory. Set `RYFT_DOCS_WORK_DIR` or pass `--work-dir` to choose another. The script rejects a path inside the
repository. The host target directory grows to about 4 GB and the XLA one to about 11 GB. Delete the work directory
when you are done.

## Check the Examples Without Native Code

```sh
python3 docs/tools/check.py host
```

This validates `docs/examples/cases.toml`, every region marker and every include fragment in the chapters. It then
assembles each reference case into a fresh Cargo project with an empty `[workspace]` and only the advertised
dependencies, pointed at this checkout by path. For each case it checks the formatting, confirms with `cargo tree`
that the native XLA stack is absent, runs the program and compares its output with the expected text. A pass means
a reader who copies the program and the dependency entries gets the result the chapter shows. It needs no GPU and
downloads nothing beyond crates.

Pass `--case <id>` to run one case. Each Cargo command has a 600-second limit, which `--timeout` changes.

## Check the XLA Examples on the CPU

```sh
python3 docs/tools/check.py xla-cpu
```

This runs the cases that enable the `xla` feature. The first build downloads the native archive of about 160 MB into
the user cache unless it is already there, then compiles and links for about a minute and a half. Unset `DOCS_RS`
first. Any value, including `0`, selects the documentation mode of the native build script. The script removes the
variable from the environment of the builds it starts.

## Check the Book

```sh
python3 docs/tools/check.py book
```

This stages a copy of `docs/`, generates the dependency entries for the current revision, builds the book into a
clean destination and reads the HTML back. It fails if a chapter's complete program, dependency entries or expected
output differ from the case that was tested, if a Rust block matches no tested program, or if a local link or
fragment does not resolve. mdBook itself renders a missing region as an empty block and still succeeds, so run this
check and not `mdbook build` alone.

Add `--api` to build rustdoc for the host-only crates under `api/`, which lets the check resolve the API links. That
step takes under a minute from a cold target directory and adds about 600 MB to the site. Without it the API links
are listed as unverified.

`--report <file>` writes the timings, peak memory and site size of any command as JSON.

## Preview the Site

```sh
python3 docs/tools/check.py serve --api
```

This runs the book check and then serves the site at `http://127.0.0.1:3000/ryft/`, the same prefix as the deployed
site, including its 404 page. `--port` changes the port and `--no-build` serves the last build again. Plain
`mdbook serve docs` does not work, because the dependency entries are generated and it serves from `/`.

## Add or Change an Example

1. Put the source under `docs/examples/<example>/` and mark each part with `// ANCHOR: name` and
   `// ANCHOR_END: name`. A program is assembled from regions, so shared code such as a model lives in one file.
   Format it to 80 columns with the command below, and wrap comments and long string literals by hand, because
   rustfmt leaves those alone. Open each step of a program with a short comment that says what the step does,
   separate steps with a blank line and leave one before the final `Ok(())`.
2. Add a case to `docs/examples/cases.toml`. The comment at the top of that file describes the keys.
3. In the chapter, show the dependency entries with `{{#include ../../generated/<case id>.toml}}` and the program
   with one `{{#include}}` per region, in the order the case lists them, separated by blank lines. Adjacent
   `imports` regions take no blank line between them.
4. Run `host` or `xla-cpu` for the case, then `book`.

Every region must be used by a case or a chapter, and every Rust block in a chapter must come from a tested program.
Use a `text` block for a diagram or a transcript.

The book's column shows 86 columns of code, so guide programs use the workspace rustfmt settings at a width of 80.

```sh
rustfmt --edition 2024 --config-path rustfmt.toml --config max_width=80,chain_width=80 docs/examples/<example>/*.rs
```

The `host` and `xla-cpu` checks fail a program that is formatted differently or has a line past 80 columns. The
`book` check fails any other code block with a line past 86 columns. Program output is exempt and is reported.

## Planned Chapters

`SUMMARY.md` lists every chapter of the plan's guide map, so the sidebar shows the whole structure. A chapter that is
not written yet holds its title and the line `TODO(eaplatanios): Write this.` and nothing else. Replace that line
when you write the chapter. The `book` check reports how many placeholders remain. Pass `--reject-placeholders` when
building a site to publish, and remove the unwritten chapters from `SUMMARY.md` for that build.

## Offer Both Backends

Write one section per backend under the headings `Reference` and `XLA`, and wrap the pair as follows. Leave a
blank line after the opening tag and before the closing one, so that the headings are read as Markdown.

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
it. The notes live in `TAB_NOTES` in `theme/guide.js`, so every page shows the same text. The
sidebar's list of the page's headings leaves the tab headings out, because a tab is a choice on the page and not a
part of the chapter outline. The `book` check requires the group and both anchors on any page that shows both
backends.

## Theme Files

`docs/theme` holds `guide.css` and `guide.js`, which set the tabs, the Rust highlighting that mdBook's bundled
highlighter leaves out and the sidebar logo, and the KaTeX stylesheet and fonts. The column keeps mdBook's width. The
logos stay in `assets/logos`. The build step copies the mark as the favicon and the logo for the entry page and the
sidebar.
