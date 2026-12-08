# Ryft Documentation: Website, Guides, and READMEs

**Status:** proposed plan; nothing in it is implemented yet

**Date:** 2026-12-07

**Scope:** a documentation website with guides in the spirit of the [JAX documentation](https://docs.jax.dev), a
simple training loop on the entry page and in the main README, a rewrite of every crate README, and the tooling that
keeps all of it compiled and current.

## 1. Summary

1. **Use mdBook for the site.** It is what the Rust ecosystem uses for guide sites (Burn, Candle, PyO3, Leptos, the
   Rust and Cargo books), it needs only a Rust toolchain, and it is the only option whose snippet include mechanism
   lets every code block on the site come from a file that Cargo compiles and tests. Section 4 compares it with the
   alternatives.
2. **Keep every code block compiled.** A new unpublished `ryft-docs` crate holds the code for each guide as ordinary
   functions with unit tests. Pages include those functions by named region. README code blocks are doctested by the
   crate that owns the README. A page cannot show code that does not compile against `main`.
3. **Show two backends with synchronized tabs.** Each example has a "Built-in arrays" tab that uses `ryft::Array`
   and an "XLA" tab that uses a `ryft::xla::Session`. The XLA code is the same for CPU and CUDA, because
   `Session::new()` picks a CUDA GPU when the `cuda-13` feature is enabled and one is present. That lets CPU CI run
   the exact code that the CUDA reader copies.
4. **Organize the guides by task, in JAX's order of depth.** The outline in section 7 keeps every guide from the
   proposed list and adds the ones the list is missing, most importantly compilation, sharding, control flow,
   optimizers, installation, and a page for readers who come from JAX.
5. **Fix what is stale before adding more.** The main README and the `ryft-core` README still say that `ryft-core`
   is not usable, `CONTRIBUTING.md` describes a documentation site that was deleted in July, and several READMEs
   contradict the code. Section 2 lists these.
6. **The entry page example already works.** A 60-line program that defines a small model, takes gradients, and
   trains with Adam was compiled and run against the current tree while writing this plan (section 8).

## 2. Where Things Stand Today

These findings come from a survey of the repository on 2026-12-07.

### 2.1 What exists

- **Rustdoc is strong.** Most modules of `ryft-core`, `ryft-xla`, `ryft-kernels`, `ryft-optimizers`, and
  `ryft-checkpoints` have long explanatory module documentation with runnable examples (e.g., `differentiation`,
  `rematerialization`, `composites`, `control_flow`, `collectives`, `sharding`, `sessions`, and `compilation`). This
  is the raw material for most guides. The guides need to select, order, and simplify it rather than invent it.
- **Four runnable examples** live in `crates/ryft/examples`. They are `mlp.rs` (409 lines, trains on four backends
  and checks parity), `transformer_benchmark.rs` (1,052 lines), `stable_hlo_matmul.rs`, and `cutile_kernel.rs`.
  `ryft-checkpoints` and `ryft-models` have one example each.
- **A Mermaid attribute macro** (i.e., `ryft_macros::mermaid`) exists for rustdoc diagrams, although the
  documentation guidelines prefer box-drawing diagrams.

### 2.2 What is missing

- There is no `docs/` directory, no `book.toml`, and no documentation workflow.
- No CI job runs `cargo test`, `cargo doc`, or doctests on pushes or pull requests. The two existing workflows are
  manual (i.e., native artifact builds and GPU probes).
- No `Cargo.toml` has a `[package.metadata.docs.rs]` section. Only `ryft-kernels` sets `documentation`, and it
  inherits the workspace value that points at the `ryft` facade.
- `ryft-core/src/lib.rs` and `ryft-macros/src/lib.rs` have no crate-level documentation, so the docs.rs front page of
  the most important crate is a long list of re-exports with no explanation.
- README code blocks are not compiled anywhere. The `ryft-pjrt` README examples use `?` in a `main` without a return
  type, so they would not compile as written.

### 2.3 What is stale or wrong

| Location                                             | Problem                                                                                          |
|------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| `README.md` and `crates/ryft-core/README.md`         | Say `ryft-core` is early, "should not be dependent upon", and that only `Parameterized` is usable. |
| `README.md` (two notes around the example)           | Promise that `ryft::core` "will make" this ergonomic "in the next few weeks or months".          |
| `README.md` crate list                               | Implies `ryft` re-exports `ryft-checkpoints`, `ryft-models`, and `ryft-optimizers`. It does not.  |
| `README.md` crate list                               | Omits `ryft-mosaic`, `ryft-triton`, and `ryft-rocm`.                                             |
| `README.md` feature flags                            | Says `xla` brings in `ryft-xla-sys`. The feature is `["ryft-mlir", "ryft-pjrt", "ryft-xla"]`. `cutile` is not mentioned. |
| `crates/ryft-xla/README.md`                          | "Coming Soon" section, although the crate has sessions, compilation, export, kernels, and more.  |
| `crates/ryft-macros/README.md`                       | Says the crate has three derive macros. It also has `#[capability]`, `#[kernel]`, and `#[mermaid]`. |
| `crates/ryft-mosaic/README.md`, `crates/experimental/README.md` | Link to `plan-pallas.md`, which does not exist.                                       |
| `crates/ryft-kernels/README.md`                      | Says XLA values do not implement `KernelCall`, but `ryft_xla::Array` does. Needs checking.        |
| `crates/ryft/examples/stable_hlo_matmul.rs`          | Header comment still says "once `ryft-core` lands its higher-level frontend".                     |
| `CONTRIBUTING.md` lines 18 to 21 and 39 to 112       | Describe an Astro and mdBook site under `docs/`, `docs.yaml`, and an `.mdx` workflow. None exist. |

### 2.4 The earlier documentation site

Commit `6214ff7bc` (2026-05-17) added a site with two parts, which were an Astro, Tailwind, and Solid.js landing
site and an mdBook called "The Ryft Book" with 12 short placeholder chapters, deployed to GitHub Pages at `ryft.dev`.
Commits `b6e44f0d7` and `326bdeefe` removed it in July. Two lessons carry over. First, the two-toolchain setup (Node
and mdBook) was a lot of machinery for very little content. Second, the chapters had no tested code, so nothing tied
them to the API while the API was changing quickly. This plan uses one toolchain and makes tested code the first
thing that exists for every page. The old files stay recoverable with `git show 6214ff7bc:docs/...` if any asset
(e.g., the logo or favicon) is worth reusing.

### 2.5 Facts about Ryft that shape the documentation

- **Transforms are builders and plain functions.** Differentiation is
  `differentiate_at(x).value_and_gradient(f)`, and batching is `batch(f, x, input_axes, output_axes, axis)`. There
  are no `grad`, `vmap`, or `jit` decorators, so the JAX mapping page matters.
- **Operations return `Result`.** The `std::ops` operators exist as sugar, but they panic on arrays and poison
  tracers. Guides have to teach `?` early and consistently.
- **Compilation needs XLA.** `ryft-core` has no real compilation backend. `jit`, `compile`, and `stage` run through
  `ryft::xla` and a `Session`. The built-in `Array` backend executes eagerly, traces, and interprets programs. Its
  own documentation says it favors transparency over speed, and the guides should say the same.
- **Some features need array IR values.** References, first-class dimensions, and dynamic shapes exist only for
  `ArrayIrValue` (or `ryft::xla::Value`), not for plain `Array`. The guides need one clear page on this.
- **Backend-independent code is easy until it differentiates.** A function bound by `A: ArrayOperations` runs
  everywhere. A function that is generic over the backend and also calls `differentiate_at` needs a long `where`
  clause today (i.e., the 30-line `TrainingDomain` helper in `mlp.rs`). Guides should use concrete backends in each
  tab and share only the model code.
- **Maturity differs by platform and kernel compiler.** cuTile and Triton work on CUDA, Mosaic GPU is experimental,
  the ROCm launcher has never run on hardware, Mosaic TPU has only MLIR dialect bindings, and Metal and MPS lack
  Shardy and ordered effects. The site needs one honest support matrix that every guide links to.

## 3. Goals and Non-Goals

**Goals**

- A reader who knows Rust and has seen NumPy, PyTorch, or JAX can install Ryft, train a small model, and understand
  the core ideas in under an hour.
- Each core feature has a guide that starts from a complete working example.
- Every example compiles and runs in CI. An API change that breaks a guide fails a check in the same pull request.
- Each crate README states what the crate does, shows one working example, explains where the crate sits in Ryft,
  and links to the guides and to the API reference.
- The language is plain. A guide uses the names that the field already uses and introduces a Ryft term only when
  Ryft has a concept that needs one.

**Non-goals**

- Replacing rustdoc. The API reference stays in rustdoc, and guides link into it.
- A marketing site. The entry page is the first page of the book.
- Versioned documentation before the first release that users are expected to depend on. The site documents `main`.
- Notebooks or executed outputs in the page build. Outputs come from tests (section 5.4).

## 4. Tooling

### 4.1 What Rust projects do

There are three standard layers, and most projects use all three.

1. **docs.rs for the API reference.** It builds rustdoc for every published crate version with no setup. It cannot
   host multi-page narrative sites, its builds have no network access, and it renders one crate at a time.
2. **A guide site for narrative documentation.** mdBook is the default choice. Burn, Candle, PyO3, Leptos, Rust for
   Linux, and the official Rust books use it. A few projects use other generators, namely Zola (Bevy), MkDocs
   Material (uv, Ruff, Polars), Sphinx (DataFusion and JAX itself), Astro Starlight (Tauri), and custom sites (Tokio,
   Dioxus, Typst).
3. **READMEs and examples as the first contact.** These are shown on GitHub and crates.io, and they are usually kept
   honest by doctesting the README from `lib.rs`.

A fourth pattern puts guides inside rustdoc as documentation-only modules (e.g., the `_tutorial` modules of `clap`
and `winnow`). It gives versioning and doctests for free, but it has no entry page, no tabs, and no navigation across
15 crates, so it suits single-crate topics and not a whole site.

### 4.2 Options compared

|                              | mdBook 0.5               | Astro Starlight        | Docusaurus             | MkDocs Material        | Sphinx + MyST          |
|------------------------------|--------------------------|------------------------|------------------------|------------------------|------------------------|
| Familiar to Rust users       | Yes, the default         | Somewhat               | No                     | Somewhat               | No (it is what JAX uses) |
| Toolchain                    | `cargo install`          | Node                   | Node and React         | Python                 | Python                 |
| Include code by named region | Built in                 | Manual                 | Plugin                 | Built in               | Built in               |
| Tabs                         | `mdbook-tabs`            | Built in               | Built in               | Built in               | `sphinx-design`        |
| Math                         | `mdbook-katex`           | Plugin                 | Plugin                 | Built in               | Built in               |
| Search                       | Built in                 | Built in               | Algolia or plugin      | Built in               | Built in               |
| Callouts (`> [!NOTE]`)       | Built in since 0.5       | Built in               | Built in               | Built in               | Built in               |
| Versioned docs               | Manual (one build per tag) | Plugin, stale        | Built in, best         | `mike`                 | Read the Docs          |
| Custom entry page            | HTML and CSS in a page   | Strong                 | Strong                 | Good                   | Good                   |
| Risk                         | Low                      | Low                    | Low                    | In maintenance mode since November 2025, successor is beta | Low |

Verified versions at the time of writing are mdBook 0.5.4 (July 2026), `mdbook-tabs` 1.0.6, `mdbook-katex` 0.10.0,
`mdbook-mermaid` 0.17.1, and `mdbook-linkcheck2` 0.13.0, all of which support mdBook 0.5. `mdbook-admonish` does not
support 0.5 and is not needed, because GitHub-style callouts are now built in.

### 4.3 Recommendation

Use **mdBook 0.5 as a single site**, with `mdbook-tabs`, `mdbook-katex`, and `mdbook-linkcheck2`.

- The deciding property is `{{#include file.rs:region}}`. With it, the code on a page is a region of a Rust file in
  the workspace, so Cargo compiles it, unit tests run it, and rustfmt formats it. No other option gives this without
  a custom extraction step.
- JAX's site is a book with a sidebar, grouped sections, callouts, and tabs. mdBook produces the same reading
  experience. What JAX's Sphinx setup adds is executed notebooks, which do not apply to Rust.
- One toolchain keeps the maintenance cost low, which is what the earlier site got wrong.
- Never use `mdbook test`. It passes only a library search path to rustdoc, so it cannot handle features, build
  scripts, or the native XLA libraries. Testing goes through Cargo instead (section 5.2).

The two things mdBook does less well are a designed entry page and built-in versioning. The entry page can be built
with a small amount of HTML and CSS inside `index.md` (i.e., a title block, three feature cards, and the tabbed
example). Versioning is deferred (section 5.8). If a designed marketing page becomes important later, a static page
can be added in front of the book without changing anything else in this plan.

## 5. Site Architecture

### 5.1 Repository layout

```text
docs/
├── book.toml                  mdBook configuration
├── src/
│   ├── SUMMARY.md             sidebar (section 7)
│   ├── index.md               entry page
│   └── <section>/<page>.md    guides
└── theme/                     small CSS and HTML overrides (entry page cards, tab styling)

crates/ryft-docs/              unpublished crate that owns all guide code
├── Cargo.toml                 depends on every Ryft crate, forwards the `xla` and platform features
└── src/
    ├── lib.rs                 module tree, README synchronization tests
    └── guides/<section>/<page>.rs       code for one page on the built-in backend, with unit tests
        guides/<section>/<page>_xla.rs   the same examples on XLA, behind the `xla` feature
```

Key `book.toml` settings are `site-url = "/"`, `edit-url-template` pointing at `docs/src`, the Rust playground
"run" button turned off (the playground cannot build Ryft), and `[rust] edition = "2024"`.

### 5.2 Tested code

Three mechanisms cover every code block that a reader can see.

1. **Guide code lives in `ryft-docs`.** Each example is a complete top-level function between
   `// ANCHOR: name` and `// ANCHOR_END: name` comments. Pages include it with
   `{{#include ../../../crates/ryft-docs/src/guides/...rs:name}}`. A unit test in the same file calls the function
   and asserts on its result. Using one library crate (rather than one example binary per page) means one test binary
   and one link step, which matters because binaries that link `ryft-core` and the XLA archive are large.
2. **README code is doctested by its own crate.** Each crate adds
   `#[cfg(doctest)] #[doc = include_str!("../README.md")] struct ReadmeDoctests;` to its `lib.rs`. README blocks
   must be complete programs without hidden `#` lines, because GitHub and crates.io show those lines.
3. **Inline blocks in pages are doctested too.** `ryft-docs` includes every page under `#[cfg(doctest)]`, as PyO3
   does for its guide, so a short inline block that is not worth a region still compiles. The workspace uses edition
   2024, which merges doctests into one binary, so this stays cheap.

Rules that keep this honest:

- `rust,ignore` is not allowed on the site or in READMEs. `rust,no_run` is allowed for code that needs a GPU, a
  download, or a multi-process launch, and it still compiles. `compile_fail` is allowed where the point is that
  something is rejected.
- A test asserts that the example in the main README and the example on the entry page are the same text as the
  compiled source file, so the two cannot drift apart.
- Guide code follows the workspace Rust conventions and is formatted by `rustfmt`. Imports that matter for
  understanding are part of the shown region.

### 5.3 Backend tabs

Every example that can run on both backends is shown in two tabs, synchronized across the page and remembered
between pages (i.e., the `global` option of `mdbook-tabs`).

- **"Built-in arrays"** uses `ryft::Array`. It needs no native libraries and is the default tab.
- **"XLA"** uses a `ryft::xla::Session`. The code starts from `Session::new()`, which selects a CUDA GPU when a CUDA
  feature is enabled and a GPU is present, and the CPU otherwise. A sitewide note at the top of the tab group states
  this and shows the `Cargo.toml` line for `cuda-13`.

This design means the code in the XLA tab is identical for CPU and CUDA, so CPU CI runs exactly what the page shows,
and a GPU machine runs the same tests with `--features cuda-13`. Pages where CUDA code really differs (e.g., memory
allocator options, profile-guided optimization, and kernels) show the CUDA-specific code directly and mark it
`no_run` in CPU CI.

To keep the tabs small, model and loss code is written once over `A: ArrayOperations` and shown above the tabs. The
tabs contain only what differs, which is creating arrays, choosing the context, and reading results back.

Pages that apply to one backend have no tabs. Compilation, sessions, export, and the XLA pages are XLA-only. Program
rendering and interpretation examples use the built-in backend.

### 5.4 Output and rendered programs

JAX pages show the output of each cell. Ryft pages should too, without a page build that executes code.

- Each test asserts on the printed value or rendered program with a string literal. The page includes that literal as
  a `text` block by region, so the output on the page is the string that the test checked.
- Rendered programs (e.g., the result of `trace` or the residuals of a rematerialized function) follow the existing
  snapshot wrapping style of the repository.

### 5.5 Math, diagrams, and callouts

- **Math:** `mdbook-katex`, which renders at build time and has none of the delimiter problems of the built-in
  MathJax support.
- **Diagrams:** box-drawing diagrams in `text` blocks, as the documentation guidelines already require for rustdoc.
  They can be copied between rustdoc and guides unchanged. `mdbook-mermaid` is added only if a guide needs a graph
  that is too dense for that format.
- **Callouts:** the built-in `> [!NOTE]`, `> [!TIP]`, and `> [!WARNING]` syntax, which also renders on GitHub. A
  collapsed "In JAX" callout gives the JAX equivalent where it helps a reader map what they know.

### 5.6 API reference and docs.rs

- The site publishes `cargo doc --workspace --no-deps` for `main` under `/api/`. Guides link to it with relative
  links, and a link checker (i.e., `lychee` over the assembled output) verifies that every linked item exists. A
  renamed or removed API then breaks the documentation build, which is the second guard against staleness.
- Released versions are on docs.rs. Every published crate gets a `[package.metadata.docs.rs]` section that selects
  its features and enables `--cfg docsrs`, so feature-gated items are labeled. `ryft-xla-sys` already skips native
  linking when `DOCS_RS` is set. Each crate's docs.rs build must be checked once without network access.
- Every published crate sets `documentation` to its own docs.rs page and `homepage` to the site.
- `ryft-core` and `ryft-macros` get crate-level documentation (section 10).

### 5.7 Hosting and CI

- **Hosting:** GitHub Pages with the `ryft.dev` domain, as the earlier site used. It needs no new service or
  account. Pull request previews are the one thing it lacks, and the build artifact can be downloaded instead.
- **`docs.yaml` workflow, on pull requests and pushes to `main` that touch `docs/`, `crates/`, or any README:**
  1. Build the book and fail on warnings.
  2. Run `cargo test -p ryft-docs` on the built-in backend.
  3. Run `cargo test -p ryft-docs --features xla` on the XLA CPU plugin.
  4. Run the README doctests of every crate that has a README example.
  5. Build `cargo doc` for the workspace with warnings denied, assemble it under `/api/`, and run the link checker.
  6. On `main` only, deploy to GitHub Pages.
- **GPU verification:** the same tests with `--features cuda-13` are run by hand on a GPU machine before a release
  and after changes to XLA pages. An optional manually dispatched workflow can do this on a GPU runner. Starting
  such a runner creates cloud resources, so it stays manual and needs an explicit go-ahead each time.

Steps 2 to 4 are the first general `cargo test` job in this repository's CI. They are limited to documentation code
on purpose. A full workspace test job is a separate decision.

### 5.8 Versioning

The site documents `main` and says so in its header. Until a release is cut that contains the documented APIs, the
installation page shows a git dependency, because the versions on crates.io (i.e., 0.0.3 and 0.0.1) predate most of
them. At the first release that users should depend on, each tag is built into `/v<version>/` with a small version
selector. Nothing else in the plan changes at that point.

## 6. Writing Guidelines

These rules apply to guide pages and READMEs. They extend `.agents/documentation-guidelines.md`, which gains a short
"Guide pages" section so the rules have one home (phase 1).

**Language**

- Write for a Rust user who has used NumPy, PyTorch, or JAX. Assume no compiler background.
- Prefer the established word. Say array, shape, data type, gradient, batch, compile, device, and optimizer. Say
  "function" for methods too.
- Introduce a Ryft term only when Ryft has the concept, define it in one sentence on first use, and add it to the
  glossary. The terms that need this are backend, context, parameter structure and leaf, tracer, program, transform,
  sharding and mesh, reference, array IR value, composite, rematerialization, and kernel.
- Keep internal trait names out of beginner guides. `Domain`, `OperationProvider`, `PartialEvaluationContext`, and
  similar names belong in the "Extending Ryft" section. A beginner guide says "backend" and "context".
- Follow the repository vocabulary. Say "array" and not "tensor", "input" and not "operand", "shape", "extent", and
  "dimension" and not "geometry", "batch item" and not "lane". The four compilation steps (i.e., stage, lower,
  compile, and call) are "phases", and "trace" means running a function on tracers. "Composite" means a function
  with custom rules. Write "forward mode" and "reverse mode" without hyphens, and use American spelling.
- Compare with JAX where the comparison helps the reader, in the JAX page and in short "In JAX" callouts. Otherwise
  state what Ryft does directly.

**Page structure**

1. One paragraph that says what the page covers and what the reader should already know.
2. A complete working example, in tabs where both backends apply, with its output.
3. Explanation in small steps, each with a short example.
4. A "Limits" section that states what is not supported, with the error the reader will see.
5. "Next" links to related guides and to the API reference.

**Code**

- Every example is a complete function that returns `Result` and uses `?`. Guides do not use `unwrap`.
- Keep an example under about 30 lines. Split longer ones.
- Use the same small set of running examples across guides (i.e., a scalar function, a linear model, and the small
  multilayer perceptron from the entry page), so readers do not relearn the setup on each page.

## 7. Guide Outline

The outline keeps every guide from the proposed list. Additions are marked **(added)**, and changes are explained
below the tables. Priority P0 is the launch set, P1 follows it, and P2 is advanced material.

The "Tabs" column says which backends the examples run on. "Both" means built-in arrays and XLA.

### Getting Started

| Page                          | Covers                                                                                           | Tabs | Priority |
|-------------------------------|--------------------------------------------------------------------------------------------------|------|----------|
| Introduction (entry page)     | What Ryft is, three feature cards, the training loop, and where to go next (section 8).          | Both | P0       |
| Installation **(added)**      | Dependencies, feature flags, supported platforms, native artifacts and their environment variables, CUDA runtime libraries. Source material is the `ryft-xla-sys` README. | None | P0 |
| Quickstart **(added)**        | One page in the style of "How to think in JAX". Arrays, operations and `?`, gradients, batching, compilation, random numbers, and printing. | Both | P0 |
| Ryft for JAX Users **(added)** | A table from JAX names to Ryft names (e.g., `grad`, `vmap`, `jit`, pytrees, `jax.checkpoint`, `custom_jvp`, `shard_map`, `jax.export`, Optax, Orbax, and Pallas), then the main differences, which are explicit errors, explicit contexts, no implicit scalar broadcasting, and static types. | None | P0 |

### Core Concepts

| Page                                   | Covers                                                                                  | Tabs     | Priority |
|----------------------------------------|-----------------------------------------------------------------------------------------|----------|----------|
| Backends and Contexts                  | What a value, a type, a backend, and a context are. Eager execution, tracing, and when a context has to be passed explicitly (`in_context`). Which backend to use for what. | Both | P0 |
| Writing Backend-Independent Code       | The `A: ArrayOperations` bound, what it includes, and what to do when a function also differentiates. | Both | P0 |
| Parameter Structures **(added)**       | `Parameterized` and its derive, leaves and paths, mapping and filtering, `Parameterwise` arithmetic. The equivalent of JAX pytrees. | Built-in | P0 |
| Transforms and Programs **(added)**    | How transforms work by running a function on tracers. `trace`, reading a rendered program, `interpret`, and how transforms compose. | Built-in | P0 |
| Errors **(added)**                     | `Result` everywhere, operator sugar and when it panics, poisoned tracers, the error types. | Built-in | P1 |
| Arrays and Array IR Values **(added)** | When plain arrays are enough and when `ArrayIrValue` or `ryft::xla::Value` is needed (i.e., references, dimensions, and dynamic shapes). | Both | P1 |

### Arrays, Buffers, and Data Transfers

| Page                              | Covers                                                                                        | Tabs | Priority |
|-----------------------------------|-----------------------------------------------------------------------------------------------|------|----------|
| Creating Arrays                   | Constructors, data types (including the low precision floats), shapes, `ArrayType`, type promotion, reading values back. | Both | P0 |
| Indexing and Manipulation         | The `index!` macro, slicing, reshaping, broadcasting, concatenation, gather and scatter.       | Both | P1 |
| Buffers and Data Transfers        | Host to device and back (`from_host_buffer`, `place`, `copy_to_host`), host and device memory, committed and uncommitted placement, readiness and `synchronize`, donation, live array statistics. | XLA | P0 |

### Operations

| Page                                 | Covers                                                                                     | Tabs     | Priority |
|--------------------------------------|--------------------------------------------------------------------------------------------|----------|----------|
| Built-In Operations                  | A categorized table of the operation families with one example each, and a column for what each backend supports. | Both | P0 |
| Control Flow **(added)**             | `condition`, `select`, `while`, and `scan`, and how each behaves under differentiation and batching. | Both | P1 |
| Random Numbers **(added)**           | Explicit random state, splitting, sampling, dropout.                                       | Both | P1 |
| Dot Products and Einsum **(added)**  | `dot` and its dimension numbers, `einsum`, attention, precision options.                    | Both | P2       |
| Low Precision Arithmetic **(added)** | Narrow float types, block-scaled quantization, `reduce_precision`, accuracy modes.          | Both | P2       |
| Adding a New Operation               | Defining an operation, its type rule, and its interpretation, with the helper macros and `#[derive(Operation)]`. Based on the `add-or-review-core-operation` skill. | Built-in | P2 |
| Customizing Operation Transforms     | Forward mode, transposition, batching, and partial evaluation rules for an operation. Points to Custom Derivatives for the lighter path. | Built-in | P2 |

### Differentiation

| Page                                         | Covers                                                                              | Tabs     | Priority |
|----------------------------------------------|-------------------------------------------------------------------------------------|----------|----------|
| Introduction to Differentiation              | `differentiate_at`, `gradient`, `value_and_gradient`, captures, auxiliary outputs, `jvp`, `vjp`, `linearize`, `stop_gradient`, checking with finite differences. | Both | P0 |
| Jacobians and Hessians                       | `jacobian_forward`, `jacobian_reverse`, `hessian`, reading blocks by parameter path, when to prefer each mode. | Both | P0 |
| Nested Differentiation and Other Transforms  | Higher derivatives, per-example gradients with `batch`, differentiating compiled functions. | Both | P1 |
| Custom Derivatives                           | `composite(f).with_jvp(...)` and `.with_vjp(...)`, symbolic zeros, the examples from the JAX page (numerical stability, gradient clipping, fixed points). Links to Customizing Operation Transforms. | Both | P1 |
| Rematerialization                            | `rematerialize`, each built-in policy, named tags, `saved_residuals`, offloading to host memory, and writing a custom policy. | Both | P1 |
| Differentiation and Sharding                 | How gradients of sharded values are sharded, where communication comes from, unreduced values, and `shard_map`. Mirrors the JAX page. | XLA | P2 |

### Batching

| Page                              | Covers                                                                                        | Tabs | Priority |
|-----------------------------------|-----------------------------------------------------------------------------------------------|------|----------|
| Introduction to Batching          | `batch`, `BatchAxis` for inputs and outputs, replicated inputs, named batch axes, per-example gradients. | Both | P0 |
| Batching Rules and Limits **(added)** | Control flow under batching, batching policies, what is rejected and why.                 | Both | P2       |

### Compilation **(added section)**

| Page                               | Covers                                                                                       | Tabs | Priority |
|------------------------------------|----------------------------------------------------------------------------------------------|------|----------|
| Just-In-Time Compilation           | `ryft::xla::jit`, static and traced arguments, when a function is recompiled, dispatch statistics and the miss reporter, donation. | XLA | P0 |
| Staging and Ahead-of-Time Compilation | The four phases (i.e., stage, lower, compile, and call), `stage` and `compile`, transforming compiled functions. | XLA | P1 |
| Dynamic Shapes and Padding         | Dimension variables and bounds, input-extent bucketing, padding. This is where variable-length data is covered. | XLA | P1 |
| Compilation Cache                  | The in-memory cache, the disk cache and its environment variables, sharing compiled artifacts between processes. | XLA | P1 |
| Exporting Functions                | `export_staged_function`, serialization, loading, and limits.                                 | XLA | P2       |

### References

| Page                         | Covers                                                                                             | Tabs | Priority |
|------------------------------|----------------------------------------------------------------------------------------------------|------|----------|
| Introduction to References   | Creating, reading, writing, updating, and freezing references. Views. Why they need array IR values. | Both | P1 |
| Transforms and References    | Gradients with respect to reference contents, references in `scan` and `shard_map`, how references become ordinary inputs and outputs before compilation. | Both | P2 |

### Sharding and Parallelism **(added section)**

| Page                             | Covers                                                                                         | Tabs | Priority |
|----------------------------------|------------------------------------------------------------------------------------------------|------|----------|
| Meshes and Sharded Arrays        | Device meshes, axis types, shardings, `place`, `reshard`, `constrain_sharding`, viewing a sharding. | XLA | P1 |
| Manual Parallelism with `shard_map` | `shard_map`, the collective operations, named axes.                                         | XLA | P2       |
| Multiple Processes               | The distributed runtime, session setup, and limits.                                            | XLA | P2       |

### Training **(added section)**

| Page                         | Covers                                                                                             | Tabs | Priority |
|------------------------------|----------------------------------------------------------------------------------------------------|------|----------|
| Optimizers                   | `ryft-optimizers`. The `initialize`, `update`, and `apply_updates` cycle, schedules, chaining, masking, gradient accumulation. | Both | P0 |
| Checkpointing                | `ryft-checkpoints`. `save` and `load`, the training `Checkpointer` and its policies, formats, object storage, importing released weights. | Both | P0 |
| A Complete Training Loop     | The entry page example grown into a realistic loop with a compiled step, donation, checkpoints, and resuming. | XLA | P1 |
| Models                       | `ryft-models`. How models are written as plain parameter structures, layers as functions, tokenizers, and the Inkling 2 importer. | Both | P2 |

### Kernels

| Page                            | Covers                                                                                          | Tabs     | Priority |
|---------------------------------|-------------------------------------------------------------------------------------------------|----------|----------|
| The Kernel Language             | `#[kernel]`, inputs and outputs, grids, block mappings, masking at boundaries, running a kernel on the host, verification. | Built-in | P1 |
| Using Kernels in Programs **(added)** | Staging a kernel into an XLA program, choosing a compiler, derivative rules for kernels.  | XLA      | P2       |
| CUDA                            | The cuTile compiler, its toolchain, and launching precompiled CUDA artifacts with `ryft-cuda`.   | XLA      | P2       |
| Triton                          | The Triton compiler, the supported subset, and targets.                                          | XLA      | P2       |
| Mosaic GPU                      | The Mosaic GPU compiler, targets, and its experimental status.                                   | XLA      | P2       |
| Tuning and Ahead-of-Time Bundles **(added)** | Schedule tuning and compiling kernels ahead of time.                                | XLA      | P2       |

### XLA Backend

| Page                               | Covers                                                                                       | Tabs | Priority |
|------------------------------------|----------------------------------------------------------------------------------------------|------|----------|
| Sessions and Platforms             | `Session::new`, the builder, choosing a platform, devices, default device and mesh.           | XLA  | P0       |
| Eager Execution **(added)**        | How operations run one at a time, the eager dispatch cache, and when to compile instead.      | XLA  | P1       |
| Configuration Flags                | `XLA_FLAGS`, per-function and per-session compilation option overrides, and how flags affect caching. Mirrors the JAX page. | XLA | P1 |
| GPU Memory **(added)**             | Allocators, preallocation, memory statistics.                                                 | XLA  | P1       |
| Profile-Guided Optimization        | Enabling it for a session or a function, the phases, statistics, saving and loading profiles, platform limits. | XLA | P2 |
| Debugging **(added)**              | `print` and print sinks, assertions, effect ordering, inspecting StableHLO and optimized programs. | XLA | P1 |

### Extending Ryft **(added section)**

| Page                               | Covers                                                                                       | Tabs     | Priority |
|------------------------------------|----------------------------------------------------------------------------------------------|----------|----------|
| Custom Calls and Native Code       | Calling native functions from a program and registering handlers.                             | XLA      | P2       |
| Lowering Rules and Runtime Extensions | Replacing how an operation or a named composite is lowered, and adding runtime providers.  | XLA      | P2       |
| Writing a Backend                  | Implementing the value, context, and operation traits for a new backend.                      | Built-in | P2       |

### Reference **(added section)**

| Page                        | Covers                                                                                              | Priority |
|-----------------------------|-----------------------------------------------------------------------------------------------------|----------|
| Platform Support            | One matrix of platforms and features (i.e., eager, compilation, sharding, effects, profile-guided optimization, and each kernel compiler), with how each cell was verified. | P0 |
| Glossary                    | Every Ryft term from section 6 with a one-sentence definition and a link.                            | P0       |
| Sharp Edges                 | The surprises worth knowing early, in the spirit of JAX's "sharp bits".                              | P1       |
| Crates                      | What each crate is for and how they depend on each other, with links to their READMEs and API docs.  | P0       |
| Low-Level Bindings          | Using `ryft-mlir` and `ryft-pjrt` directly. The current README matrix multiplication example moves here. | P2   |
| API Reference               | Links to `/api/` and docs.rs.                                                                        | P0       |

### Changes to the proposed list

- **Ragged Arrays** stays removed. Variable-length data is covered by "Dynamic Shapes and Padding".
- **Mosaic TPU** does not get a page, because Ryft has only the MLIR dialect bindings for it. It appears as "not
  supported" in the Platform Support matrix. **ROCm** is treated the same way, with a note that the launcher exists
  and has not been run on hardware.
- **"Built-Ins / Core / XLA Backend"** becomes one "Built-In Operations" page with a support column per backend,
  which is easier to scan than separate pages.
- **Checkpointing** moves under a new "Training" section next to optimizers, because readers look for them together.
- **Compilation** and **Sharding and Parallelism** are new sections. They are two of Ryft's main features and had
  no place in the list. JAX gives each several pages.
- Totals are 63 pages, of which 22 are P0, 20 are P1, and 21 are P2.

## 8. Entry Page and Main README Example

### 8.1 The example

The program below defines a two-layer perceptron, computes a mean squared error, takes gradients, and trains with
Adam on the XOR problem. It was compiled and run against the current tree on 2026-12-07 in a throwaway crate that
depended on `ryft-core`, `ryft-macros`, and `ryft-optimizers` directly. That version imported from `ryft_core` and
needed `#[ryft(crate = "ryft_core")]` on the derives. The version below uses the `ryft` facade, which needs neither.

```rust
use ryft::*;
use ryft_optimizers::{Adam, Optimizer, UpdateArguments, apply_updates};

#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

#[derive(Clone, Parameterized)]
struct Mlp<P: Parameter> {
    hidden: Linear<P>,
    output: Linear<P>,
}

impl<A: ArrayOperations> Linear<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        Ok(inputs.dot(&self.weights, &DotDimensionNumbers::matmul())? + self.bias.clone())
    }
}

impl<A: ArrayOperations> Mlp<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        self.output.forward(&self.hidden.forward(inputs)?.tanh()?)
    }
}

/// Mean squared error of the model predictions.
fn loss<A: ArrayOperations>(model: &Mlp<A>, inputs: &A, targets: &A) -> Result<A, ProgramError> {
    let errors = model.forward(inputs)? - targets.clone();
    (errors.clone() * errors).reduce(&[0, 1], ReductionKind::Mean)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The XOR problem, with four examples of two features each.
    let inputs = Array::matrix(4, 2, vec![-1.0f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])?;
    let targets = Array::matrix(4, 1, vec![-1.0f32, 1.0, 1.0, -1.0])?;

    let mut model = Mlp {
        hidden: Linear {
            weights: Array::matrix(2, 4, vec![0.5f32, -0.4, 0.3, 0.2, -0.3, 0.6, 0.2, -0.5])?,
            bias: Array::vector(vec![0.0f32; 4])?,
        },
        output: Linear {
            weights: Array::matrix(4, 1, vec![0.4f32, -0.5, 0.3, 0.2])?,
            bias: Array::vector(vec![0.0f32])?,
        },
    };

    let optimizer = Adam::new(0.05);
    let mut state = optimizer.initialize(&model)?;
    for step in 0..200 {
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| loss(&model, &inputs, &targets))?;
        let (updates, next_state) = optimizer.update(gradients, state, &model, &UpdateArguments::new())?;
        model = apply_updates(model, updates)?;
        state = next_state;
        if step % 50 == 0 {
            println!("step {step:>3}: loss = {:.6}", loss.to_f64s()[0]);
        }
    }
    println!("predictions = {:?}", model.forward(&inputs)?.to_f64s());
    Ok(())
}
```

Observed output of the verified version, which also printed the last step (step 199, with a loss of 0.000000):

```text
step   0: loss = 1.319591
step  50: loss = 0.076696
step 100: loss = 0.000058
step 150: loss = 0.000000
predictions = [-0.9999964237213135, 0.9998301863670349, 0.9999622702598572, -0.9997822046279907]
```

The model and loss are written once and work on every backend. Only `main` differs between the tabs.

### 8.2 The XLA tab

The XLA version of `main` should differ in four places. It creates a session, moves the model and data to the
device, passes the session as the context of the differentiation, and copies the loss back to the host to print it.
The sketch below has **not** been compiled. It is assembled from `mlp.rs`, the `PlaceInput` documentation, and
`Array::copy_to_host`, and phase 0 verifies or corrects it.

```rust,ignore
let session = Session::new()?;                          // A CUDA GPU if `cuda-13` is enabled and one is present.
let context = ProjectedContext::new(session.clone());
let (mut model, inputs, targets) = session.place(
    (model.map_parameters(PlaceInput::from)?, PlaceInput::from(inputs), PlaceInput::from(targets)),
    PlacementOptions::default(),
)?;
// ...
let (loss, gradients) = differentiate_at(model.clone())
    .in_context(&context)
    .with_captures((inputs.clone(), targets.clone()))
    .value_and_gradient(|model, (inputs, targets)| loss(&model, &inputs, &targets))?;
// ...
println!("step {step:>3}: loss = {:.6}", loss.copy_to_host()?.to_f64s()[0]);
```

Open points for phase 0 are whether `place` accepts this mixed structure as written, whether `ryft-optimizers` runs
eagerly on XLA arrays without changes, and whether a third "XLA, compiled" variant that wraps the step in `jit`
belongs on the entry page or only in the Quickstart. The recommendation is to keep the entry page eager and show the
compiled step in the Quickstart, because the compiled version adds type annotations that distract from the loop.

### 8.3 Entry page layout

1. Title and one sentence that says what Ryft is.
2. Three cards, which are "Arrays and operations on any backend", "Transforms: differentiation, batching, and
   compilation", and "Runs on CPUs, GPUs, and other accelerators through XLA".
3. The example above in tabs, with its output.
4. Three links, to Installation, the Quickstart, and Ryft for JAX Users.
5. A list of the guide sections with one line each.
6. The crates that build on the core (i.e., optimizers, checkpoints, models, and kernels).

### 8.4 Main README layout

1. Title, one-paragraph description, and badges for crates.io, docs.rs, and the guide.
2. An accurate status note that says the APIs still change and no longer says the core is unusable.
3. The built-in arrays version of the example, then a short "Run it on a GPU" block with the `Cargo.toml` feature
   line and the four changed lines, and a link to the Quickstart.
4. A feature list with links to the guides.
5. A crate map, as a box-drawing diagram of the layers followed by a table with one line per crate.
6. Installation in brief, with a link to the Installation page.
7. Why "Ryft", license, and acknowledgements, unchanged.

The low-level StableHLO example leaves the main README. It stays as `examples/stable_hlo_matmul.rs` and is shown in
the `ryft-mlir` and `ryft-pjrt` READMEs and on the Low-Level Bindings page.

## 9. Crate READMEs

### 9.1 Template

Every crate README follows the same order, so readers know where to look.

1. **Title and one sentence.** What the crate is.
2. **Status note**, only where the crate is experimental or unverified on some platform.
3. **What it provides.** Three to six bullets.
4. **Example.** One complete program that is doctested (section 5.2), with `no_run` when it needs a GPU or a
   download.
5. **How it fits in Ryft.** Two or three sentences that name the crates below and above it, and whether `ryft`
   re-exports it.
6. **Feature flags**, where the crate has any.
7. **Learn more.** Links to the relevant guides and to the crate's API reference.
8. **License.**

Long reference material that some READMEs hold today (e.g., the native archive contract in `ryft-xla-sys` and the
verification notes in `ryft-cuda` and `ryft-triton`) stays, below the template sections.

### 9.2 Per crate

| Crate              | Example to show                                                        | Guides to link                                  | Work needed |
|--------------------|------------------------------------------------------------------------|-------------------------------------------------|-------------|
| `ryft` (main README) | The training loop.                                                   | Quickstart, Installation, all sections          | Rewrite (section 8.4). |
| `ryft-core`        | A gradient and a batched function on built-in arrays, and a parameter structure. | Core Concepts, Differentiation, Batching | Rewrite. The current text is stale. |
| `ryft-macros`      | `#[derive(Parameterized)]` and one more macro.                         | Parameter Structures, Adding a New Operation, The Kernel Language | Add the three missing macros, the "fits in" section, and links. |
| `ryft-xla`         | A session, a compiled function, and reading the result back.           | Sessions and Platforms, Compilation, XLA Backend | Rewrite. Remove "Coming Soon". |
| `ryft-kernels`     | The existing vector addition kernel.                                   | Kernels                                         | Check the `KernelCall` statement. Add links. |
| `ryft-optimizers`  | The existing AdamW example, made a complete program.                   | Optimizers, A Complete Training Loop            | Add `main`, the "fits in" section, and links. |
| `ryft-checkpoints` | The short save and load example from `lib.rs`, with the download example marked `no_run`. | Checkpointing                | Reorder to the template. Add links. |
| `ryft-models`      | Building a small random Inkling 2 decoder and computing logits.        | Models                                          | Add an example and links. |
| `ryft-cuda`        | The existing artifact example.                                         | CUDA                                            | Add the summary, the "fits in" section, and links. |
| `ryft-triton`      | The existing compile example, compiled rather than ignored.            | Triton                                          | Reorder to the template. Fix the title. |
| `ryft-mosaic`      | Compiling a verified kernel to a Mosaic GPU module.                    | Mosaic GPU                                      | Add headings and an example. Fix the dead link. |
| `ryft-rocm`        | Constructing an artifact (compile only).                               | Platform Support                                | Add the summary, a status note, and an example. |
| `ryft-mlir`        | The existing parse and verify example.                                 | Low-Level Bindings                              | Review the roadmap list. Add links. |
| `ryft-pjrt`        | The existing examples, fixed so that they compile.                     | Low-Level Bindings, Sessions and Platforms      | Fix the examples. Review the roadmap list. |
| `ryft-xla-sys`     | None (it is a `-sys` crate). A `Cargo.toml` and environment example instead. | Installation                              | Add the summary and links. |
| `ryft-experiments` | The command that runs the training binary.                             | A Complete Training Loop                        | Add run commands and links. |
| `experimental`     | None. It is test-only and unpublished.                                 | None                                            | Fix the dead link. Otherwise leave. |

The `python/README.md` file documents the JAX parity tools and is out of scope, apart from a link from the
contributor documentation.

## 10. Rustdoc and Crate Metadata

- Write crate-level documentation for `ryft-core`. It should hold a short overview, a module map grouped by topic,
  and links to the guides. It should not repeat the README example, because `ryft-core` cannot use the `ryft` facade
  paths.
- Write crate-level documentation for `ryft-macros` that lists each macro with a one-line description.
- Decide whether the `ryft` facade uses the main README as its crate documentation
  (i.e., `#![doc = include_str!("../../../README.md")]`). The recommendation is no. A short facade overview with
  links reads better on docs.rs, and the README is doctested separately.
- Add `[package.metadata.docs.rs]`, `documentation`, and `homepage` to every published crate (section 5.6).
- Add a "Guides" line to the module documentation of the main modules that links to the matching guide, once the
  site URL is fixed.
- Run `cargo doc` with warnings denied in CI. Fix the broken links this reveals.

## 11. API Gaps the Documentation Exposes

Writing the examples surfaced rough edges that make first contact harder than it has to be. None of them block the
documentation. Each is a separate decision, listed here because documenting a workaround is more expensive than
fixing its cause, and because the entry page is where they show most.

| Gap                                                                                                   | Effect on the docs                                               | Possible fix |
|-------------------------------------------------------------------------------------------------------|------------------------------------------------------------------|--------------|
| `ryft` does not re-export `ryft-optimizers`, `ryft-checkpoints`, or `ryft-models`.                    | The first example needs two dependencies and two import lines.   | Optional features on `ryft` that re-export them as `ryft::optimizers` and so on. |
| Creating an XLA array from typed host values takes an `ArrayType` and raw bytes.                      | Every XLA example starts with byte conversion, or goes through `place`. | Verify that `Session::place` with host arrays covers this well. If it does, teach that. |
| Backend-independent code that differentiates needs a long `where` clause (see `TrainingDomain` in `mlp.rs`). | Guides cannot show one generic training function for both backends. | A public bound alias in `ryft-core` that bundles those requirements. |
| `ryft-core` has no compilation backend.                                                               | All compilation guides are XLA-only, and the built-in tab has nothing for them. | None needed. State it plainly. |
| The operator sugar takes arrays by value.                                                             | Examples carry `.clone()` calls that readers will ask about.     | Explain it once on the Errors page. Operators on references are a possible later change. |
| There is no general host callback.                                                                    | The JAX "External callbacks" page has no counterpart.            | None for now. Mention `print` and custom calls. |

## 12. Execution Plan

Each phase ends with something that can be reviewed on its own.

### Phase 0: Decisions and spike

- [ ] Confirm the decisions in section 14.
- [ ] Verify the XLA version of the entry page example (section 8.2) on the CPU plugin and on CUDA.
- [ ] Build a three-page mdBook spike with one tabbed example whose code is included from a compiled file. Confirm
      region includes, synchronized tabs, KaTeX, callouts, and the look of the entry page with mdBook 0.5.4.
- [ ] Confirm that `cargo doc --workspace --no-deps` builds without the native artifacts when `DOCS_RS` is set.

### Phase 1: Foundations

- [ ] Create `docs/` with `book.toml` and the full `SUMMARY.md` from section 7. Pages that are not written yet are
      draft chapters (i.e., a title with no file), so the sidebar shows the outline without empty pages.
- [ ] Create `crates/ryft-docs` with the module tree, the feature forwarding, and the entry page example with its
      tests on both backends.
- [ ] Add the README doctest hook to every crate with a README example, and the README synchronization test.
- [ ] Add `.github/workflows/docs.yaml` (section 5.7) and the GitHub Pages deployment.
- [ ] Add the "Guide pages" section to `.agents/documentation-guidelines.md`, and a short documentation section to
      `AGENTS.md` that routes to it.
- [ ] Replace the stale documentation section of `CONTRIBUTING.md` with the new workflow (i.e., how to build the
      book, where guide code lives, and how to add a page).

### Phase 2: Launch set

- [ ] Write the 22 P0 pages. Entry page, Installation, Quickstart, and Ryft for JAX Users come first, because the
      other pages refer to them.
- [ ] Rewrite the main README and the READMEs of `ryft-core` and `ryft-xla`. Bring the other READMEs to the
      template (section 9).
- [ ] Fix every item in the table of section 2.3.
- [ ] Write the crate-level documentation of `ryft-core` and `ryft-macros`, and add the docs.rs metadata.
- [ ] Publish the site.

### Phase 3: Core guides

- [ ] Write the 20 P1 pages, in the order Differentiation, Compilation, Operations, Arrays, References, Sharding,
      XLA Backend, Training, Kernels.
- [ ] Add "Guides" links from module documentation to the published pages.

### Phase 4: Advanced guides

- [ ] Write the 21 P2 pages. The kernel compiler pages and Profile-Guided Optimization need a GPU machine for
      verification.
- [ ] Write the Sharp Edges page last, from the questions the other pages raised.

### Phase 5: Release readiness

- [ ] Run the full guide test suite with `--features cuda-13` on a GPU machine and record the result on the
      Platform Support page.
- [ ] Add versioned builds at the first release that users should depend on, and switch the installation page from a
      git dependency to a version.
- [ ] Check each published crate's docs.rs build.

### How each page gets written

1. Write a page brief of five lines, which are the reader's question, what they will be able to do afterward, the
   examples, the limits to state, and the rustdoc sources to draw from.
2. Write the examples and their tests in `ryft-docs` first, on both backends where both apply. Get them passing.
3. Write the prose around the examples, following section 6.
4. Review against a checklist, which is a complete example at the top, output shown, every Ryft term defined or
   linked, a Limits section, no internal trait names in a beginner page, and working links.
5. Build the book and run the documentation checks.

Pages within a phase are independent once their examples exist, so they can be written in parallel.

## 13. Verification

- **Book:** `mdbook build docs` with no warnings, and the link checker over the assembled site including `/api/`.
- **Guide code:** `cargo test -p ryft-docs`, then the same with `--features xla`, each with a 600-second timeout.
- **READMEs:** `cargo test --doc -p <crate>` for each crate with a README example.
- **Rustdoc:** `cargo doc --workspace --no-deps` with warnings denied.
- **Stale statements:** after phase 2, a search for "Coming Soon", "next few weeks", "should not be dependent", and
  `plan-pallas.md` returns nothing in any README.
- **Rendering:** the entry page, one tabbed page, and one page with math are checked in a browser at desktop and
  mobile widths, in the light and dark themes.
- **GPU:** the guide tests with `--features cuda-13`, by hand, before the site is announced.

## 14. Open Decisions

| Decision                         | Recommendation                                                                | Alternative |
|----------------------------------|-------------------------------------------------------------------------------|-------------|
| Site generator                   | mdBook 0.5 as a single site.                                                  | mdBook plus a separate designed landing page. Docusaurus or Starlight if a marketing page and built-in versioning outweigh compiled snippet includes. |
| Hosting and domain               | GitHub Pages at `ryft.dev`.                                                   | Cloudflare, which adds pull request previews. |
| Backend tabs                     | "Built-in arrays" and "XLA", with XLA code that is the same on CPU and CUDA.   | A third tab with an explicit `Platform::Cuda` session, which CPU CI can compile but not run. |
| Guide code location              | A new unpublished `crates/ryft-docs` library crate.                            | More examples under `crates/ryft/examples`, at the cost of one binary per page. |
| Facade re-exports                | Add optional `ryft` features for the optimizer, checkpoint, and model crates before launch, so examples need one dependency. | Document the separate dependencies as they are. |
| Section naming                   | Plain task names (e.g., "Differentiation").                                    | JAX's numbered levels (i.e., 101 to 601). |
| Unsupported backends             | No pages for Mosaic TPU and ROCm, and a row each in Platform Support.           | Stub pages that say "not supported yet". |
| API reference for `main`         | Self-host `cargo doc` under `/api/` and check links against it.                | Link only to docs.rs, which lags `main` and cannot be link-checked for new APIs. |
| API gaps (section 11)            | Decide the re-exports and the bound alias before phase 2. Leave the rest.       | Document everything as it is. |

## 15. Risks

- **The API is still moving.** Guides written now will need updates. The compiled examples and the checked API links
  turn silent staleness into build failures, which is the main reason for the tooling choices in this plan. The cost
  is that a pull request that changes an API must also update the affected examples.
- **Documentation CI is the first test CI.** The jobs need the native XLA archive for the XLA tests, and that
  download has to be cached. If it proves slow or unreliable on hosted runners, the XLA job can run on `main` only
  while the built-in backend job runs on every pull request.
- **The built-in backend is slow by design.** Examples have to stay small enough to run in seconds on it. Anything
  larger is XLA-only.
- **Published versions lag the documentation.** Until a release is cut, the site describes `main` and must say so
  on the entry page and the installation page.
- **63 pages is a lot of writing.** The priorities exist so the site can launch with 22 pages and grow. A page that
  is not written yet is listed as an mdBook draft chapter, which shows its title grayed out with no link, rather than
  as an empty page.
